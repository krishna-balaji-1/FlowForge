"""Small numerical helpers shared by the whole package: the constant 2 pi, angle wrapping and polygon geometry."""

import math

import numpy as np

TWO_PI = 2.0 * math.pi


def normalise_angle(a):
    """Angle in degrees wrapped to (-180, 180]."""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def poly_props(P):
    """(signed area, centroid) of a closed polygon (counter-clockwise = positive)."""
    x, y = P[:, 0], P[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y2 - x2 * y
    A = 0.5 * float(cr.sum())
    if abs(A) < 1e-14:
        return A, P.mean(axis=0)
    return A, np.array([((x + x2) * cr).sum() / (6 * A), ((y + y2) * cr).sum() / (6 * A)])


def poly_area(P):
    return 0.5 * abs(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
