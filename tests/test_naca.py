"""NACA 4- and 5-digit airfoils."""

import math

import numpy as np
import pytest

from flowforge.core import (
    NACA5_REFLEX,
    NACA5_STD,
    naca_alpha0,
    naca_camber,
    naca_code_error,
    naca_unit,
    outline_props,
    poly_props,
)

X = np.linspace(0.0, 1.0, 20001)


@pytest.mark.parametrize("p", [1, 2, 3, 4, 5])
def test_standard_5_digit_camber_peaks_at_p_over_20(p):
    """The tabulated r and k1 reproduce the defining property of each series: max camber at P/20 of the chord."""
    yc, dyc, _ = naca_camber(f"2{p}012", X)
    assert X[np.argmax(yc)] == pytest.approx(p / 20, abs=2e-3)
    assert yc[0] == pytest.approx(0, abs=1e-12) and yc[-1] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("p", sorted(NACA5_REFLEX))
def test_reflexed_camber_has_zero_pitching_moment(p):
    """Reflexed lines are built so that the thin-airfoil c_m,c/4 is ~0 (and the slope rises towards the tail)."""
    th = np.linspace(0, math.pi, 20001)
    _, d, _ = naca_camber(f"2{p}112", 0.5 * (1 - np.cos(th)))

    def trap(f):
        return np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(th))

    cm = math.pi / 4 * (2 / math.pi * trap(d * np.cos(2 * th)) - 2 / math.pi * trap(d * np.cos(th)))
    assert abs(cm) < 0.002
    _, dyc, _ = naca_camber(f"2{p}112", X)
    assert dyc[-1] > dyc[int(0.8 * len(X))]


def test_first_digit_scales_the_camber():
    y1, y2, y4 = (naca_camber(c, X)[0] for c in ("13012", "23012", "43012"))
    assert np.allclose(y1, 0.5 * y2) and np.allclose(y4, 2 * y2)


def test_zero_lift_angles_match_published_values():
    assert math.degrees(naca_alpha0("23012")) == pytest.approx(-1.2, abs=0.2)
    assert math.degrees(naca_alpha0("2412")) == pytest.approx(-2.0, abs=0.2)
    assert naca_alpha0("0012") == pytest.approx(0, abs=1e-12)


def test_standard_23012_pitching_moment_matches_the_published_value():
    th = np.linspace(0, math.pi, 20001)
    _, d, _ = naca_camber("23012", 0.5 * (1 - np.cos(th)))

    def trap(f):
        return np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(th))

    cm = math.pi / 4 * (2 / math.pi * trap(d * np.cos(2 * th)) - 2 / math.pi * trap(d * np.cos(th)))
    assert cm == pytest.approx(-0.0127, abs=0.0008)


def test_four_digit_camber_formula():
    yc, _, t = naca_camber("2412", np.array([0.4]))
    assert yc[0] == pytest.approx(0.02 / 0.16 * (0.8 * 0.4 - 0.16))
    assert t == pytest.approx(0.12)


@pytest.mark.parametrize("code, thickness", [("0012", 0.12), ("4412", 0.12), ("23012", 0.12), ("44018", 0.18)])
def test_outline_is_closed_counter_clockwise_with_the_right_thickness(code, thickness):
    u = naca_unit(code, 100)
    assert len(u) == 100 and poly_props(u)[0] > 0
    assert u[0, 0] == pytest.approx(1.0)  # starts at the trailing edge
    tc, _ = outline_props(u - [0.5, 0.0])
    assert tc == pytest.approx(thickness, abs=3e-3)


@pytest.mark.parametrize("code", ["2412", "0012", "23012", "23112", "44015", "25021"])
def test_valid_codes(code):
    assert naca_code_error(code) is None


@pytest.mark.parametrize(
    "code", ["241", "241234", "abcd", "2400", "20012", "06012", "23212", "21112", "23000", "23045"]
)
def test_invalid_codes_give_a_message(code):
    assert naca_code_error(code)


def test_tables_are_consistent():
    assert set(NACA5_STD) == {1, 2, 3, 4, 5} and set(NACA5_REFLEX) == {2, 3, 4, 5}
