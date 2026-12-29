"""Boolean masks on a grid: singular points, the solid wedge of a corner flow, and the branch cuts of the multi-valued
stream function / potential.
"""

import math

import numpy as np

from .bodies import analytic_bodies
from .elements import net_uniform
from .images import image_elements, wall_mirror, wall_of
from .joukowski import jou_setup, joukowski_flow
from .mathutil import TWO_PI


def singular_mask(elements, X, Y, radius):
    """True within `radius` of any singular element (source/sink/vortex/doublet)."""
    m = np.zeros(X.shape, dtype=bool)
    for e in elements:
        if e.is_singular:
            m |= (X - e.x) ** 2 + (Y - e.y) ** 2 < radius**2
    return m


def wedge_mask(elements, X, Y, h):
    """True where a corner / power-law element has solid wall (outside its wedge).

    Points closer than ~0.75 grid cells to a wall stay unmasked so that contour
    lines reach the wall.  For n = 1/2 the 'wedge' is the full plane minus a slit
    (a thin plate): phi is two-valued across the slit, so a one-cell band is masked.
    """
    m = np.zeros(X.shape, dtype=bool)
    for e in elements:
        if e.kind != "corner":
            continue
        W = math.pi / e.n
        dx, dy = X - e.x, Y - e.y
        r = np.hypot(dx, dy)
        thc = np.angle(np.exp(1j * (np.arctan2(dy, dx) - math.radians(e.angle) - 0.5 * W)))
        if W >= TWO_PI - 1e-9:
            m |= (math.pi - np.abs(thc)) * r < 0.9 * h
            continue
        over = np.abs(thc) - 0.5 * W  # angle beyond a wall
        m |= (over > 0) & (r * np.sin(np.clip(over, 0.0, 0.5 * math.pi)) > 0.75 * h)
    return m


def cut_mask(elements, X, Y, hy, which):
    """Mask the thin band where a multi-valued function (atan2) jumps.

    psi of a source and phi of a vortex contain the polar angle, which jumps
    along a branch cut.  The jump is a numerical artefact, so we hide it --
    but only where the jumps do not cancel (e.g. a source and sink on the
    same horizontal line cancel to the left of both).
    """
    net = np.zeros(X.shape)
    scale = 0.0
    for e in list(elements) + image_elements(elements):
        if which == "psi" and e.kind in ("source", "sink"):
            w = e.signed
        elif which == "phi" and e.kind == "vortex":
            w = e.strength
        else:
            continue
        band = (np.abs(Y - e.y) <= hy) & (X < e.x)
        net += w * band
        scale = max(scale, abs(w))
    if which == "phi":
        for b in analytic_bodies(elements):
            G = b["gamma"]
            if abs(G) < 1e-9:
                continue
            if b["kind"] == "panel":  # cut leftwards from the body's reference point
                band = (np.abs(Y - b["ref"].imag) <= hy) & (X < b["ref"].real)
                wl = wall_of(elements)
                if wl is not None and b["imaged"]:  # ... and from its image (opposite circulation)
                    xi, yi = wall_mirror(wl, b["ref"].real, b["ref"].imag)
                    net += -G * ((np.abs(Y - yi) <= hy) & (X < xi))
            else:  # image of the negative real axis of the circle plane
                e = elements[b["i"]]
                p = jou_setup(e)
                ux, uy = net_uniform(elements)
                _, _, _, xi, zeta, _ = joukowski_flow(e, (X + 1j * Y).ravel(), ux, uy)
                xi, zeta = xi.reshape(X.shape), zeta.reshape(X.shape)
                h = hy / np.maximum(np.abs(1.0 - p["c"] ** 2 / zeta**2), 1e-3)
                band = (xi.real < 0) & (np.abs(xi.imag) <= h)
            net += G * band
            scale = max(scale, abs(G))
    if scale == 0.0:
        return np.zeros(X.shape, dtype=bool)
    return np.abs(net) > 1e-9 * scale
