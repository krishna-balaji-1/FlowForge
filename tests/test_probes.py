"""Probes: loop integrals of flux and circulation, and the point read-out."""

import math

import numpy as np
import pytest

from flowforge.core import (
    E,
    Probe,
    analytic_bodies,
    format_probe,
    loop_integrals,
    probe_point,
)


def circle(cx, cy, r):
    return Probe("circle", cx, cy, r).outline()


def square(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


SCENE = [
    E("uniform", 1.0),
    E("source", 5, -1.5, 0),
    E("sink", 3, 1.5, 0.5),
    E("vortex", 4, 0, -1.8),
    E("doublet", 2, 0.5, 1.2, 30),
]


@pytest.mark.parametrize(
    "loop, flux, circulation",
    [
        (circle(-1.5, 0, 0.7), 5.0, 0.0),
        (circle(1.5, 0.5, 1.0), -3.0, 0.0),
        (circle(0, -1.8, 0.9), 0.0, 4.0),
        (circle(0.5, 1.2, 0.6), 0.0, 0.0),
        (square(-3, -3, 3, 3), 2.0, 4.0),
    ],
    ids=["source", "sink", "vortex", "doublet", "everything"],
)
def test_loops_recover_what_they_enclose(loop, flux, circulation):
    r = loop_integrals(SCENE, loop)
    assert r["flux"] == pytest.approx(flux, abs=1e-8) and r["gamma"] == pytest.approx(circulation, abs=1e-8)
    assert r["exp_flux"] == pytest.approx(flux) and r["exp_gamma"] == pytest.approx(circulation)


def test_loops_very_close_to_a_singularity_are_still_accurate():
    around = loop_integrals([E("source", 5, 0, 0)], square(-1, -0.001, 1, 2))
    beside = loop_integrals([E("source", 5, 0, 0)], square(-1, 0.001, 1, 2))
    assert around["flux"] == pytest.approx(5.0, rel=1e-7) and abs(beside["flux"]) < 1e-6


def test_orientation_of_the_input_does_not_matter():
    assert loop_integrals(SCENE, circle(0, -1.8, 0.9)[::-1])["gamma"] == pytest.approx(4.0, abs=1e-8)


def test_loop_around_a_panel_airfoil_finds_its_circulation():
    scene = [E("uniform", 1.0), E("panel", 2.0, 0, 0, -6, shape="naca:2412", npan=160)]
    body = analytic_bodies(scene)[0]
    r = loop_integrals(scene, circle(0, 0, 2.2))
    assert r["gamma"] == pytest.approx(body["gamma"], rel=1e-6)
    assert abs(r["flux"]) < 5e-3, "constant-source panels close only to ~0.1 % of U c"
    assert r["tol"] > 1e-3, "the tolerance of a panel body must be relaxed"


def test_loop_around_a_joukowski_airfoil_finds_its_circulation():
    scene = [E("uniform", 1.0), E("joukowski", 1.0, 0, 0, -8, thick=0.1, camber=0.06)]
    body = analytic_bodies(scene)[0]
    r = loop_integrals(scene, circle(0, 0, 2.8))
    assert r["gamma"] == pytest.approx(body["gamma"], rel=1e-6) and abs(r["flux"]) < 1e-6


def test_loop_in_front_of_a_wall_and_a_loop_that_reaches_behind_it():
    scene = [E("wall", 1, 0, 0, 0), E("source", 5, 0, 1.5), E("uniform", 1, 0, 0, 0)]
    assert loop_integrals(scene, circle(0, 1.5, 1.0))["flux"] == pytest.approx(5.0, abs=1e-8)
    assert any("behind the wall" in f for f in loop_integrals(scene, circle(0, 1.5, 1.9))["flags"])


def test_loop_in_a_wedge():
    scene = [E("wall", 3, 0, 0, 0), E("source", 4.0, 1.5, 0.9), E("vortex", 2.0, 1.2, 0.5)]
    assert loop_integrals(scene, circle(1.5, 0.9, 0.15))["flux"] == pytest.approx(4.0, abs=1e-8)
    assert loop_integrals(scene, circle(1.2, 0.5, 0.1))["gamma"] == pytest.approx(2.0, abs=1e-8)


def test_a_loop_that_cuts_a_body_is_flagged():
    scene = [E("uniform", 1.0), E("panel", 2.0, 0, 0, -6, shape="naca:2412", npan=100)]
    assert any("cuts through a body" in f for f in loop_integrals(scene, circle(0, 0, 0.5))["flags"])


def test_degenerate_loops_give_nothing():
    assert loop_integrals(SCENE, np.array([[0, 0], [1, 1]])) is None  # two corners
    assert loop_integrals(SCENE, np.array([[0, 0], [1, 1], [2, 2]])) is None  # three collinear corners: no area


# ---------------------------------------------------------------- point probes
@pytest.mark.parametrize("theta", [0.0, 45.0, 90.0, 135.0, 180.0])
def test_cylinder_surface_pressure_coefficient(theta):
    scene = [E("uniform", 1.0), E("doublet", 1, 0, 0, 0)]
    r = probe_point(scene, math.cos(math.radians(theta)), math.sin(math.radians(theta)))
    assert r["cp"] == pytest.approx(1 - 4 * math.sin(math.radians(theta)) ** 2, abs=1e-9)


def test_prandtl_glauert_scales_cp_and_pressure():
    scene = [E("uniform", 1.0), E("doublet", 1, 0, 0, 0)]
    r = probe_point(scene, 0, 1.0, mach=0.6, rho=1.2, p_inf=100000.0)
    assert r["cp"] == pytest.approx(-3.0 / 0.8) and r["cp0"] == pytest.approx(-3.0)
    assert r["p"] == pytest.approx(100000.0 + (-3.0 / 0.8) * 0.5 * 1.2)
    assert r["mloc"] > 0.6


def test_without_a_free_stream_pressure_is_relative_to_the_stagnation_pressure():
    r = probe_point([E("source", 5, 0, 0)], 1.0, 0.0, p_inf=1000.0, rho=2.0)
    assert r["cp"] is None and r["ref"] == "stagnation"
    assert r["p"] == pytest.approx(1000.0 - 0.5 * 2.0 * (5 / (2 * math.pi)) ** 2)


def test_point_probe_notes():
    assert "behind the wall" in probe_point([E("wall", 1, 0, 0, 0), E("source", 1, 0, 1)], 0.7, -1)["note"]
    assert "outside the wedge" in probe_point([E("wall", 3, 0, 0, 0), E("source", 1, 1, 0.5)], 1.0, -1.0)["note"]
    assert probe_point([E("uniform", 1.0), E("source", 1, 0, 0)], 0, 0)["note"] == "singular point"


def test_format_probe_mentions_the_values():
    scene = [E("uniform", 1.0), E("source", 5, 0, 0)]
    text = format_probe(Probe("point", 1, 0, name="P1"), probe_point(scene, 1.0, 0.0))
    assert "Point probe P1" in text and "Cp" in text
    loop = Probe("circle", 0, 0, 1.0, name="L1")
    assert "✓" in format_probe(loop, loop_integrals(scene, loop.outline()))


def test_probe_geometry():
    assert Probe("circle", 1, 2, 3).anchor() == (1, 5)
    assert Probe("point", 1, 2).anchor() == (1, 2)
    assert Probe("polygon", pts=(0, 0, 4, 0, 4, 3)).outline().shape == (3, 2)
