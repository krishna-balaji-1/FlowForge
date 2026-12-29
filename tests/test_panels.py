"""Source-panel bodies: boundary conditions, ground effect, and the Joukowski airfoil as a panel body."""

import numpy as np
import pytest

from flowforge.core import E, analytic_bodies, body_geometry, evaluate, jou_setup, solve_panels


def gamma(scene, index=0):
    return analytic_bodies(scene)[index]["gamma"]


def wall_normal_velocity(scene, span=8.0, n=81):
    x = np.linspace(-span, span, n)
    _, _, _, v = evaluate(scene, x, np.zeros_like(x))
    return float(np.abs(v).max())


def test_no_flow_through_the_surface_of_a_panel_body():
    scene = [E("uniform", 1.0), E("panel", 2.0, 0, 0, -6, shape="naca:2412", npan=120)]
    body = solve_panels(scene)["bodies"][0]
    normals = -1j * body["t"]
    pts = body["zc"] + 1e-4 * normals
    _, _, u, v = evaluate(scene, pts.real, pts.imag)
    assert np.abs(u * normals.real + v * normals.imag).max() < 5e-3


def test_airfoil_near_a_wall_obeys_the_wall_and_the_body_condition():
    scene = [E("uniform", 1.0), E("wall", 1, 0, 0, 0), E("panel", 2.0, 0.0, 1.1, -6.0, shape="naca:2412", npan=120)]
    assert wall_normal_velocity(scene) < 1e-10
    body = solve_panels(scene)["bodies"][0]
    assert body["pbi"] is not None
    normals = -1j * body["t"]
    pts = body["zc"] + 1e-4 * normals
    _, _, u, v = evaluate(scene, pts.real, pts.imag)
    assert np.abs(u * normals.real + v * normals.imag).max() < 5e-3


def test_wall_solution_equals_the_two_body_mirror_solution():
    """A body and its mirror image (with opposite circulation) solved together WITHOUT a wall is the same problem."""
    naca = E("panel", 2.0, 0.0, 1.1, -6.0, shape="naca:2412", npan=120)
    with_wall = gamma([E("uniform", 1.0), E("wall", 1, 0, 0, 0), naca])
    z = body_geometry(naca)["z"]
    flat = lambda zz: tuple(c for p in zz for c in (p.real, p.imag))  # noqa: E731
    mirror = [
        E("uniform", 1.0),
        E("panel", 1.0, 0, 0, 0, shape="polygon", pts=flat(z), npan=len(z)),
        E("panel", 1.0, 0, 0, 0, shape="polygon", pts=flat(np.conj(z)), npan=len(z)),
    ]
    g_body, g_mirror = gamma(mirror, 0), gamma(mirror, 1)
    assert with_wall == pytest.approx(g_body, rel=1e-2)
    assert g_body == pytest.approx(-g_mirror, rel=1e-2)


def test_ground_effect_raises_the_lift_and_vanishes_far_away():
    def lift(height):
        scene = [E("uniform", 1.0), E("wall", 1, 0, 0, 0), E("panel", 2.0, 0, height, -6, shape="naca:2412", npan=100)]
        return abs(gamma(scene))

    isolated = abs(gamma([E("uniform", 1.0), E("panel", 2.0, 0, 0, -6, shape="naca:2412", npan=100)]))
    ratios = [lift(h) / isolated for h in (1.1, 2.0, 4.0, 10.0)]
    assert ratios[0] > 1.03 and ratios == sorted(ratios, reverse=True) and ratios[-1] == pytest.approx(1.0, abs=0.01)


def test_a_body_that_crosses_the_wall_is_not_imaged():
    sol = solve_panels(
        [E("uniform", 1.0), E("wall", 1, 0, 0, 0), E("panel", 2.0, 0, 0.0, -6, shape="naca:2412", npan=100)]
    )
    assert sol["blocked"] and sol["bodies"][0]["pbi"] is None


def test_panel_bodies_in_a_wedge_are_left_unimaged():
    sol = solve_panels([E("uniform", 1.0), E("wall", 2, 0, 0, 0), E("panel", 1.0, 3, 3, 0, shape="ellipse")])
    assert sol["blocked"]


def test_two_airfoils_interact():
    one = abs(gamma([E("uniform", 1.0), E("panel", 2.0, 0, 0, -6, shape="naca:2412", npan=100)]))
    two = analytic_bodies(
        [
            E("uniform", 1.0),
            E("panel", 2.0, 0, 0, -6, shape="naca:2412", npan=100),
            E("panel", 2.0, 0.5, 1.5, -6, shape="naca:2412", npan=100),
        ]
    )
    assert abs(two[0]["gamma"]) != pytest.approx(one, rel=1e-3)


# ---------------------------------------------------------------- Joukowski airfoil as a panel body
def joukowski_as_panel(e, stride=2, npan=200):
    p = jou_setup(e)
    z = p["zch"][::stride] / p["chord"]
    pts = tuple(float(c) for zz in z for c in (zz.real, zz.imag))
    return E("panel", float(p["chord"]), e.x, e.y, e.angle, shape="polygon", pts=pts, kutta=e.kutta, npan=npan), p


@pytest.mark.parametrize("thick, camber, angle", [(0.1, 0.06, -8.0), (0.15, 0.0, 5.0), (0.05, 0.1, -3.0)])
def test_joukowski_airfoil_converted_to_a_panel_body_keeps_the_lift(thick, camber, angle):
    jou = E("joukowski", 1.0, 0.3, -0.2, angle, thick=thick, camber=camber)
    exact = analytic_bodies([E("uniform", 1.0), jou])[0]
    panel, _ = joukowski_as_panel(jou)
    approx = analytic_bodies([E("uniform", 1.0), panel])[0]
    assert approx["gamma"] / exact["gamma"] == pytest.approx(1.0, abs=0.05)
    assert approx["chord"] == pytest.approx(exact["chord"], abs=1e-3)
    assert approx["alpha"] == pytest.approx(exact["alpha"], abs=1e-6)


def test_converted_joukowski_airfoil_feels_the_wall():
    jou = E("joukowski", 1.0, 0.0, 0.0, -8.0, thick=0.1, camber=0.06)
    panel, _ = joukowski_as_panel(jou)
    lifts = []
    for h in (0.6, 1.0, 2.0, 4.0):
        scene = [
            E("uniform", 1.0),
            E("wall", 1, 0, 0, 0),
            E("panel", panel.strength, 0, h, -8.0, shape="polygon", pts=panel.pts, npan=200),
        ]
        body = analytic_bodies(scene)[0]
        assert body["imaged"]
        lifts.append(abs(body["gamma"]))
    assert lifts == sorted(lifts, reverse=True) and lifts[0] / lifts[-1] > 1.2
