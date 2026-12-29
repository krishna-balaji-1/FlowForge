"""Prandtl-Glauert rule, critical Mach number and local Mach number."""

import math

import pytest

from flowforge.core import cp_critical, critical_mach, local_mach, pg_beta, pg_factor


def test_beta_and_factor():
    assert pg_beta(0.6) == pytest.approx(0.8) and pg_factor(0.6) == pytest.approx(1.25)
    assert pg_factor(0.0) == 1.0 and pg_factor(-0.1) == 1.0


def test_critical_pressure_coefficient():
    assert cp_critical(1.0) == pytest.approx(0.0, abs=1e-12)
    expected = 2 / (1.4 * 0.36) * (((1 + 0.2 * 0.36) / 1.2) ** 3.5 - 1)
    assert cp_critical(0.6) == pytest.approx(expected)
    assert cp_critical(0.0) == -math.inf


def test_critical_mach_number_of_a_circular_cylinder():
    """Cp_min = -3 -> M_crit ~ 0.42 with the Prandtl-Glauert rule (the textbook value is about 0.4)."""
    assert 0.40 < critical_mach(-3.0) < 0.43


def test_critical_mach_number_rises_for_a_gentler_pressure_dip():
    assert critical_mach(-0.4) > critical_mach(-1.0) > critical_mach(-3.0)
    assert 0.7 < critical_mach(-0.4) < 0.85


@pytest.mark.parametrize("cp", [0.3, 0.0, math.nan])
def test_no_suction_no_critical_mach_number(cp):
    assert critical_mach(cp) is None


def test_local_mach_number():
    assert float(local_mach(0.0, 0.7)) == pytest.approx(0.7, abs=1e-12)  # free-stream conditions
    stagnation_cp = 2 / (1.4 * 0.49) * ((1 + 0.2 * 0.49) ** 3.5 - 1)
    assert float(local_mach(stagnation_cp, 0.7)) == pytest.approx(0.0, abs=1e-6)
    assert math.isnan(float(local_mach(-1e6, 0.7)))  # negative absolute pressure
