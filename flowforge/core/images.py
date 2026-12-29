"""Solid walls and corners: the method of images.

A wall is a straight streamline that no fluid crosses.  For a wall through (x, y) with direction angle a the fluid is
on the LEFT of the direction (a = 0: wall along x, fluid above it).  Every source, sink, vortex and doublet gets a
mirror image behind the wall::

    source / sink : same strength          vortex : opposite circulation
    doublet       : same strength, axis reflected in the wall

The sum of element and image has no velocity component through the wall.  Panel bodies are imaged panel by panel
(inside :func:`~flowforge.core.panels.solve_panels`); a uniform stream must run parallel to the wall.
Joukowski airfoils (exact isolated solution) and corner flows are not imaged.

Corner (wedge): with N >= 2 the fluid fills a wedge of angle pi / N between the wall at angle a and the wall at
a + pi / N.  Reflecting in both walls generates the group of 2N symmetries, so a wedge needs 2N - 1 images (3 for
a right-angle corner): rotations about the apex keep every sign, reflections reverse a vortex.  Only angles pi / N
work -- anything else needs infinitely many images.  The matching background flow is the corner flow
psi = A r^N sin(N theta); a uniform stream cannot be parallel to both walls.  Panel bodies are imaged in a single
wall only.
"""

import cmath
import math
from dataclasses import replace

import numpy as np

from .elements import net_uniform, wall_count
from .mathutil import TWO_PI, normalise_angle

IMAGED_KINDS = ("source", "sink", "vortex", "doublet")


def wall_of(elements):
    """First wall / corner of a scene as (px, py, dx, dy, N): the apex (a point of the wall when N = 1), the unit
    direction of the first wall and the wedge count; None if there is none."""
    for e in elements:
        if e.kind == "wall":
            a = math.radians(e.angle)
            return (e.x, e.y, math.cos(a), math.sin(a), wall_count(e))
    return None


def wall_side(w, X, Y):
    """Clearance from the solid, positive in the fluid; works on arrays.

    N = 1: signed distance to the wall (positive on the left of its direction).  N >= 2: the smaller of the signed
    distances to the two walls of the wedge."""
    s1 = (Y - w[1]) * w[2] - (X - w[0]) * w[3]
    if w[4] == 1:
        return s1
    a2 = math.atan2(w[3], w[2]) + math.pi / w[4]  # second wall; the fluid lies on its right
    s2 = -((Y - w[1]) * math.cos(a2) - (X - w[0]) * math.sin(a2))
    return np.minimum(s1, s2)


def wall_transforms(w):
    """The 2N - 1 symmetries of the wedge other than the identity, as (kind, angle): rotations about the apex by
    2 pi k / N and reflections in the lines at a + j pi / N.  Every image of an element is one of them."""
    a, N = math.atan2(w[3], w[2]), w[4]
    return [("rot", TWO_PI * k / N) for k in range(1, N)] + [("ref", a + math.pi * j / N) for j in range(N)]


def apply_transform(w, tr, x, y):
    """Image of the point(s) (x, y) under a wedge symmetry."""
    z = (x - w[0]) + 1j * (y - w[1])
    z = z * cmath.exp(1j * tr[1]) if tr[0] == "rot" else np.conj(z) * cmath.exp(2j * tr[1])
    return w[0] + np.real(z), w[1] + np.imag(z)


def transform_angle(tr, angle_deg):
    """Direction (degrees) of a vector at angle_deg after the symmetry."""
    return normalise_angle(angle_deg + math.degrees(tr[1]) if tr[0] == "rot" else 2.0 * math.degrees(tr[1]) - angle_deg)


def wall_mirror(w, x, y):
    """Mirror image of the point (x, y) in a single wall (N = 1)."""
    return apply_transform(w, ("ref", math.atan2(w[3], w[2])), x, y)


def image_elements(elements):
    """The images (as ordinary elements) of all sources, sinks, vortices and doublets: 1 for a wall, 2N - 1 for a wedge.
    Sources and sinks keep their strength, a vortex changes sign at every reflection, a doublet's axis is turned or
    reflected with the element."""
    w = wall_of(elements)
    if w is None:
        return []
    trs = wall_transforms(w)
    out = []
    for e in elements:
        if e.kind not in IMAGED_KINDS:
            continue
        for tr in trs:
            x, y = apply_transform(w, tr, e.x, e.y)
            x, y = float(x), float(y)
            if e.kind == "vortex":
                out.append(replace(e, x=x, y=y, strength=-e.strength if tr[0] == "ref" else e.strength))
            elif e.kind == "doublet":
                out.append(replace(e, x=x, y=y, angle=transform_angle(tr, e.angle)))
            else:
                out.append(replace(e, x=x, y=y))
    return out


def wall_leak(elements):
    """Fraction of the free stream that points through a wall (0 = parallel, as it must be).

    For a wedge the larger of the two walls: a uniform stream can never run along both."""
    w = wall_of(elements)
    ux, uy = net_uniform(elements)
    U = math.hypot(ux, uy)
    if w is None or U < 1e-12:
        return 0.0
    leak = abs(-ux * w[3] + uy * w[2]) / U
    if w[4] > 1:
        a2 = math.atan2(w[3], w[2]) + math.pi / w[4]
        leak = max(leak, abs(-ux * math.sin(a2) + uy * math.cos(a2)) / U)
    return leak


def corner_matches_wall(e, w):
    """True if the corner / power-law element e has exactly the walls of the wedge w (same apex, direction, n = N)."""
    da = (e.angle - math.degrees(math.atan2(w[3], w[2])) + 180.0) % 360.0 - 180.0
    return (
        e.kind == "corner"
        and w[4] >= 2
        and abs(e.n - w[4]) < 1e-9
        and math.hypot(e.x - w[0], e.y - w[1]) < 1e-6
        and abs(da) < 1e-6
    )


def wall_mask(elements, X, Y, h):
    """True on the solid side of the wall (one half grid cell of tolerance, so lines reach the wall)."""
    w = wall_of(elements)
    if w is None:
        return np.zeros(np.shape(X), dtype=bool)
    return wall_side(w, X, Y) < -0.5 * h
