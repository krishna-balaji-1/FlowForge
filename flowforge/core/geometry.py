"""Outlines of panel bodies: NACA airfoils, ellipses and polygons (drawn or imported), with trailing-edge detection."""

import cmath
import math

import numpy as np

from .cache import GEOMETRY_CACHE, cache_put
from .elements import panel_shape
from .mathutil import TWO_PI, poly_props
from .naca import naca_unit


def _refine_polygon(P, n):
    """Subdivide the edges of polygon P (K, 2) so that there are about n panels of similar length.
    Returns the refined vertices and, for every original vertex, its index in the refined list."""
    Q = np.roll(P, -1, axis=0)
    L = np.hypot(*(Q - P).T)
    hmax = L.sum() / max(n, len(P))
    out, idx = [], []
    for k in range(len(P)):
        m = max(1, int(math.ceil(L[k] / hmax - 1e-9)))
        idx.append(len(out))
        for s in range(m):
            out.append(P[k] + (Q[k] - P[k]) * s / m)
    return np.array(out), idx


def body_geometry(e):
    """Lab-frame outline of a panel body element, or None if it is degenerate.

    dict(z (complex vertices, counter-clockwise; panel j runs from z[j] to z[j+1]), te (index of the
    trailing-edge vertex or None), kutta (bool), chord, axis (unit complex, leading edge -> trailing edge),
    le (complex), area, centroid (complex))."""
    key = e.key
    g = GEOMETRY_CACHE.get(key)
    if g is not None:
        return g or None
    shape = panel_shape(e)
    c = float(e.strength)
    R = cmath.exp(1j * math.radians(e.angle))
    centre = complex(e.x, e.y)
    n = max(int(e.npan), 20)
    te = None
    if shape.startswith("naca:"):
        loc = naca_unit(shape[5:], n - n % 2)
        z0 = (loc[:, 0] - 0.5) + 1j * loc[:, 1]
        te = 0
        scale = c
    elif shape == "ellipse":
        th = np.linspace(0.0, TWO_PI, n, endpoint=False)
        z0 = 0.5 * (np.cos(th) + 1j * min(max(e.thick, 0.02), 1.0) * np.sin(th))
        scale = c
    else:
        raw = np.array(e.pts, float).reshape(-1, 2)
        if len(raw) < 3:
            return cache_put(GEOMETRY_CACHE, key, False) or None
        A, _ = poly_props(raw)
        if abs(A) < 1e-12:
            return cache_put(GEOMETRY_CACHE, key, False) or None
        if A < 0:
            raw = raw[::-1]
        Pm, idx = _refine_polygon(raw, n)
        if e.kutta:  # trailing edge = sharpest convex corner
            prev = raw - np.roll(raw, 1, axis=0)
            nxt = np.roll(raw, -1, axis=0) - raw
            turn = np.arctan2(prev[:, 0] * nxt[:, 1] - prev[:, 1] * nxt[:, 0], (prev * nxt).sum(axis=1))
            interior = np.where(turn > 0, math.pi - turn, np.inf)
            k = int(np.argmin(interior))
            if interior[k] < math.radians(80.0):
                te = idx[k]
        z0 = Pm[:, 0] + 1j * Pm[:, 1]
        scale = c
    z = centre + scale * R * z0
    P = np.column_stack([z.real, z.imag])
    A, cen = poly_props(P)
    if A <= 0:
        return cache_put(GEOMETRY_CACHE, key, False) or None
    if shape.startswith("naca:") or shape == "ellipse":
        axis, chord = R, c
        le = centre - 0.5 * c * R
    elif te is not None:
        k_le = int(np.argmax(np.abs(z - z[te])))
        chord = float(abs(z[te] - z[k_le]))
        axis = (z[te] - z[k_le]) / chord
        le = z[k_le]
        if abs(cmath.phase(axis * R.conjugate())) < math.radians(1.0):  # chord already along the body's x axis
            proj = (z * R.conjugate()).real  # (imported airfoils): use that axis exactly,
            k_le = int(np.argmin(proj))  # so that alpha = stream angle - rotation
            axis, le, chord = R, z[k_le], float(proj[te] - proj[k_le])
    else:
        axis = R
        proj = (z * np.conj(axis)).real
        chord = float(proj.max() - proj.min())
        le = z[int(np.argmin(proj))]
    return cache_put(
        GEOMETRY_CACHE,
        key,
        dict(
            z=z,
            te=te,
            kutta=bool(e.kutta and te is not None),
            chord=chord,
            axis=axis,
            le=le,
            area=A,
            centroid=complex(cen[0], cen[1]),
        ),
    )
