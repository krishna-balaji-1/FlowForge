"""Contour levels, stagnation points, dividing streamlines, body analysis and masks."""

import math

import numpy as np
import pytest
from matplotlib.path import Path

from flowforge.core import (
    E,
    FlowAnimator,
    analyse_body,
    analytic_bodies,
    common_unit,
    cut_mask,
    evaluate,
    find_bodies,
    find_stagnation,
    is_whole,
    lift_curves,
    make_levels,
    make_scalar_velocity,
    nice_step,
    singular_mask,
    snap_step,
    trace_dividing_streamlines,
    wall_side,
    wedge_mask,
)


# ---------------------------------------------------------------- contour levels
@pytest.mark.parametrize("raw, step", [(0.7, 0.5), (0.12, 0.1), (3.0, 2.5), (23.0, 25.0), (0.034, 0.025)])
def test_nice_step_is_the_nearest_of_1_2_2p5_5_10(raw, step):
    assert nice_step(raw) == pytest.approx(step)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_nice_step_refuses_nonsense(bad):
    assert nice_step(bad) is None


def test_common_unit_of_source_strengths():
    assert common_unit([6.0, 4.0]) == pytest.approx(2.0)
    assert common_unit([5.0, 5.0]) == pytest.approx(5.0)
    assert common_unit([6.0, 3.1415]) is None


def test_levels_are_multiples_of_the_step():
    lv = make_levels(-1.1, 2.3, 0.5)
    assert lv[0] == pytest.approx(-1.0) and lv[-1] == pytest.approx(2.0) and np.allclose(np.diff(lv), 0.5)
    assert len(make_levels(0, 1e6, 0.001)) == 0, "absurdly many levels are refused"
    assert is_whole(3.0) and not is_whole(3.2)
    assert snap_step(0.7, 2.0) == pytest.approx(2.0 / 3)  # a step that divides the unit exactly
    assert snap_step(0.7, None) == nice_step(0.7)


# ---------------------------------------------------------------- flow past a cylinder, found from scratch
@pytest.fixture(scope="module")
def cylinder():
    scene = [E("uniform", 1.0), E("doublet", 1.0, 0, 0, 0)]
    box, span = (-4, 4, -4, 4), 8.0
    xs = np.linspace(-4, 4, 161)
    X, Y = np.meshgrid(xs, xs)
    _, _, u, v = evaluate(scene, X, Y)
    speed = np.where(singular_mask(scene, X, Y, 0.12), np.nan, np.hypot(u, v))
    vel = make_scalar_velocity(scene)
    stags = find_stagnation(vel, speed, X, Y, box, span, [(0.0, 0.0)])
    ext = (-4.2, 4.2, -4.2, 4.2)
    paths = trace_dividing_streamlines(vel, stags, ext, span, span / 110, [(0.0, 0.0)], 900)
    return scene, vel, stags, paths


def test_stagnation_points_of_a_cylinder(cylinder):
    _, _, stags, _ = cylinder
    assert sorted(round(s[0], 3) for s in stags) == [-1.0, 1.0] and all(abs(s[1]) < 1e-3 for s in stags)


def test_dividing_streamlines_enclose_the_cylinder(cylinder):
    _, _, _, paths = cylinder
    bodies = find_bodies(paths)
    assert len(bodies) == 1
    x, y = bodies[0][:, 0], bodies[0][:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    assert area == pytest.approx(math.pi, rel=0.02)


def test_surface_analysis_of_a_cylinder_gives_dalemberts_paradox(cylinder):
    _, vel, _, paths = cylinder
    info = analyse_body(vel, find_bodies(paths)[0], 1.0, 0.0)
    assert info is not None
    assert abs(info["cd"]) < 0.02 and abs(info["cl"]) < 0.02 and abs(info["gamma"]) < 0.02
    assert float(np.min(info["cp"])) == pytest.approx(-3.0, abs=0.1)


# ---------------------------------------------------------------- lift curves
def test_lift_curves_of_a_naca_airfoil():
    scene = [E("uniform", 1.0), E("panel", 2.0, 0, 0, -6, shape="naca:2412", npan=100)]
    alphas = np.arange(-4, 9, 2.0)
    res = lift_curves(scene, 1, alphas)
    panels = res["curves"]["Source panels"]
    slope = np.polyfit(np.radians(alphas), panels, 1)[0]
    assert slope / (2 * math.pi) == pytest.approx(1.09, abs=0.05)
    assert any(k.startswith("Thin-airfoil") for k in res["curves"])
    assert np.all(np.diff(panels) > 0)


def test_the_bodies_of_a_scene_know_their_lift():
    body = analytic_bodies([E("uniform", 1.0), E("panel", 2.0, 0, 0, -6, shape="naca:2412", npan=100)])[0]
    assert body["alpha"] == pytest.approx(6.0) and body["cl_kj"] == pytest.approx(-2 * body["gamma"] / 2.0)
    assert body["kutta"] and body["has_te"]


# ---------------------------------------------------------------- masks
def test_wedge_mask_hides_the_solid_side_of_a_corner_flow():
    scene = [E("corner", 1.0, 0, 0, 0, n=2.0)]  # fluid in the first quadrant
    x = np.array([1.0, -1.0, 1.0, -1.0])
    y = np.array([1.0, 1.0, -1.0, -1.0])
    assert wedge_mask(scene, x, y, 0.0).tolist() == [False, True, True, True]


def test_branch_cut_masks_follow_the_multivalued_functions():
    """psi of a source and phi of a vortex jump across a cut that runs to the left of the element."""
    scene = [E("source", 1, 0, 0), E("vortex", 1, 3, 0)]
    xs = np.linspace(-5, 5, 41)  # spacing 0.25: x = 0 is column 20, x = 3 is column 32
    X, Y = np.meshgrid(xs, xs)
    psi_cut, phi_cut = cut_mask(scene, X, Y, 0.25, "psi"), cut_mask(scene, X, Y, 0.25, "phi")
    assert psi_cut[20, :20].all() and not psi_cut[20, 20:].any()
    assert phi_cut[20, :32].all() and not phi_cut[20, 32:].any()
    assert not psi_cut[30:, :].any() and not phi_cut[30:, :].any(), "only a thin band around y = 0"
    assert not cut_mask([E("uniform", 1.0)], X, Y, 0.25, "psi").any()


# ---------------------------------------------------------------- animation engine
def test_particles_stay_in_the_fluid_outside_bodies_and_in_front_of_a_wall():
    th = np.linspace(0, 2 * math.pi, 120)
    scene = [E("uniform", 1.0), E("wall", 1, 0, -3.0, 0), E("doublet", 1.0, 0, 0, 0)]
    an = FlowAnimator(seed=3)
    an.show_particles = True
    an.set_flow(scene, (-5, 5, -5, 5), [Path(np.column_stack([np.cos(th), np.sin(th)]))])
    for _ in range(80):
        an.step()
    pos = an.pos[np.isfinite(an.pos[:, 0])]
    assert len(pos) > 100
    assert (wall_side(an_wall(scene), pos[:, 0], pos[:, 1]) >= 0).all()
    assert (np.hypot(pos[:, 0], pos[:, 1]) > 0.95).all()


def an_wall(scene):
    from flowforge.core import wall_of

    return wall_of(scene)


def test_dye_filaments_start_at_the_injectors():
    an = FlowAnimator(seed=1)
    an.show_dye = True
    an.set_flow([E("uniform", 1.0)], (-5, 5, -5, 5), [])
    for _ in range(30):
        an.step()
    polylines, colours = an.dye_polylines()
    assert len(polylines) > 0 and colours.shape[1] == 4
