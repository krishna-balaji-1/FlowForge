"""Compressibility: the Prandtl-Glauert rule.

Linearised subsonic flow past a thin body: Cp = Cp0 / beta and Cl = Cl0 / beta with beta = sqrt(1 - M^2) and Cp0, Cl0
the incompressible values for the same body.  The rule is derived for small disturbances (thin bodies, small angle
of attack); it is applied here to the incompressible solution of whatever you built, so it becomes unreliable for
thick bodies and fails altogether once the local flow reaches the speed of sound (M > M_crit).
"""

import math

import numpy as np

GAMMA_GAS = 1.4  # ratio of specific heats (air)


MACH_MAX = 0.95


def pg_beta(mach):
    return math.sqrt(max(1.0 - mach * mach, 1e-9))


def pg_factor(mach):
    """Multiplier 1/beta of the incompressible Cp and Cl (1 at M = 0)."""
    return 1.0 / pg_beta(mach) if mach > 0.0 else 1.0


def cp_critical(mach, g=GAMMA_GAS):
    """Pressure coefficient at which the local flow becomes sonic, for free-stream Mach number `mach`."""
    if mach <= 1e-6:
        return -math.inf
    r = (1.0 + 0.5 * (g - 1.0) * mach * mach) / (0.5 * (g + 1.0))
    return 2.0 / (g * mach * mach) * (r ** (g / (g - 1.0)) - 1.0)


def critical_mach(cp_min0, g=GAMMA_GAS):
    """Free-stream Mach number at which Cp_min0 / beta reaches the sonic value Cp*(M); None if cp_min0 >= 0."""
    if not (cp_min0 < 0.0) or not math.isfinite(cp_min0):
        return None
    lo, hi = 1e-3, 0.99999

    def f(M):
        return cp_min0 * pg_factor(M) - cp_critical(M, g)

    if f(lo) < 0.0:  # (cannot happen: Cp*(0+) = -infinity)
        return lo
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def local_mach(cp, mach, g=GAMMA_GAS):
    """Local Mach number from Cp by the isentropic relations (free-stream Mach number `mach`); NaN where p <= 0."""
    cp = np.asarray(cp, dtype=float)
    ratio = 1.0 + 0.5 * g * mach * mach * cp  # p / p_inf
    with np.errstate(all="ignore"):
        m2 = 2.0 / (g - 1.0) * (ratio ** (-(g - 1.0) / g) * (1.0 + 0.5 * (g - 1.0) * mach * mach) - 1.0)
        out = np.sqrt(np.maximum(m2, 0.0))
    return np.where(ratio > 0.0, out, np.nan)
