"""Drag handles: where they sit and what a drag means must be inverse operations."""

import math

import pytest

from flowforge.core import (
    E,
    doublet_from_handle,
    doublet_handle,
    normalise_angle,
    stream_reference,
    vortex_from_handle,
    vortex_handle,
    wall_from_handle,
    wall_handle,
)

U, CHI = 1.7, math.radians(25)


@pytest.mark.parametrize("strength, angle", [(1.3, 20.0), (-0.8, -70.0), (4.0, 170.0)])
def test_doublet_handle_round_trip(strength, angle):
    e = E("doublet", strength, 1, 2, angle)
    hx, hy = doublet_handle(e, U, 0.4)
    new_angle, new_strength = doublet_from_handle(e, U, 0.4, hx, hy, 1 if strength >= 0 else -1)
    assert normalise_angle(new_angle - angle) == pytest.approx(0, abs=1e-9) and new_strength == pytest.approx(strength)


def test_doublet_handle_sits_at_the_cylinder_radius_plus_the_offset():
    e = E("doublet", 2.0, 1, 2, 0)
    hx, hy = doublet_handle(e, 2.0, 0.3)
    assert (hx - 1, hy - 2) == pytest.approx((1.0 + 0.3, 0.0))


@pytest.mark.parametrize("gamma", [5.0, -3.2, 0.2])
def test_vortex_handle_round_trip(gamma):
    e = E("vortex", gamma, -1, 0.5)
    hx, hy = vortex_handle(e, U, CHI, 0.3)
    assert vortex_from_handle(e, U, CHI, 0.3, hx, hy) == pytest.approx(gamma, abs=1e-9)


def test_vortex_handle_dead_zone_and_sign_change():
    e = E("vortex", 0.0, 0, 0)
    assert vortex_from_handle(e, 1.0, 0.0, 0.3, 0.0, 0.2) == 0.0  # inside the dead zone
    assert vortex_from_handle(e, 1.0, 0.0, 0.3, 0.0, 1.3) == pytest.approx(2 * math.pi * 1.0)
    assert vortex_from_handle(e, 1.0, 0.0, 0.3, 0.0, -1.3) == pytest.approx(-2 * math.pi * 1.0)


def test_wall_handle_round_trip():
    e = E("wall", 1, 0.3, 0.2, 33.0)
    assert wall_from_handle(e, *wall_handle(e, 1.5)) == pytest.approx(33.0)


def test_stream_reference():
    assert stream_reference([E("uniform", 2.0, angle=90.0)]) == pytest.approx((2.0, math.pi / 2))
    assert stream_reference([E("source", 1, 0, 0)]) == (1.0, 0.0)


@pytest.mark.parametrize("angle, expected", [(190.0, -170.0), (-180.0, 180.0), (540.0, 180.0), (0.0, 0.0)])
def test_normalise_angle(angle, expected):
    assert normalise_angle(angle) == pytest.approx(expected)
