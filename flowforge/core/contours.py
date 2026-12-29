"""Helpers that choose contour levels so that streamlines and potential lines are evenly spaced and join across
branch cuts.
"""

import math

import numpy as np


def nice_step(raw):
    if not np.isfinite(raw) or raw <= 0:
        return None
    mag = 10.0 ** math.floor(math.log10(raw))
    cands = [m * mag for m in (1, 2, 2.5, 5, 10)]
    return min(cands, key=lambda c: abs(math.log(c / raw)))


def level_range(arr, n):
    """(lo, hi, raw_step) for roughly n lines, ignoring extreme values near singularities."""
    vals = np.ma.compressed(arr)
    vals = vals[np.isfinite(vals)]
    if vals.size < 20:
        return None
    lo, hi = np.percentile(vals, [3, 97])
    if hi - lo < 1e-9 * (1.0 + abs(lo) + abs(hi)):
        return None
    return lo, hi, (hi - lo) / max(n, 1)


def common_unit(values):
    """Largest u such that every value is a whole multiple of u (None if there is no useful one)."""
    vals = [abs(v) for v in values if abs(v) > 1e-12]
    if not vals:
        return None
    g = vals[0]
    for v in vals[1:]:
        a, b = max(g, v), min(g, v)
        for _ in range(64):
            if b <= 1e-9 * a:
                break
            a, b = b, math.fmod(a, b)
        g = a
    return g if g >= 0.02 * max(vals) else None


def snap_step(raw, unit):
    """Contour step close to `raw` that divides `unit` exactly (unit / k); a 'nice' step otherwise."""
    if unit and raw and np.isfinite(raw) and raw > 0:
        k = int(round(unit / raw))
        if k >= 1:
            return unit / k
    return nice_step(raw)


def is_whole(x):
    return abs(x - round(x)) < 1e-9 * max(1.0, abs(x))


def make_levels(lo, hi, step):
    k0 = math.ceil(lo / step)
    k1 = math.floor(hi / step)
    if k1 - k0 > 200:
        return np.array([])
    return np.round(np.arange(k0, k1 + 1) * step, 12)
