"""Drag handles (doublet, vortex, wall): the geometry of where a handle sits and what a drag means.

doublet : a handle on the axis at distance R + r0 from the doublet, R = sqrt(|lambda| / U) -- the radius of the
          cylinder that uniform stream U and this doublet make.  Drag it to turn the axis and to set R.
vortex  : a handle at distance g + g0 (sign of g) along the left normal of the stream, g = Gamma / (2 pi U) -- for
          a vortex in a uniform stream the stagnation point lies at that distance.  Drag through the vortex to
          reverse the circulation.
wall    : a handle on the wall at distance ``reach`` from its anchor; drag to turn the wall.
r0 / g0 (a few % of the view) keep the handle off its element when the strength is zero.
"""

import math

from .elements import net_uniform
from .mathutil import TWO_PI, normalise_angle


def stream_reference(elements):
    """(U, chi): net free-stream speed and direction (radians); (1, 0) when there is no stream."""
    ux, uy = net_uniform(elements)
    U = math.hypot(ux, uy)
    return (U, math.atan2(uy, ux)) if U > 1e-9 else (1.0, 0.0)


def doublet_handle(e, U, r0):
    R = math.sqrt(abs(e.strength) / U)
    a = math.radians(e.angle) + (0.0 if e.strength >= 0 else math.pi)
    return e.x + (R + r0) * math.cos(a), e.y + (R + r0) * math.sin(a)


def doublet_from_handle(e, U, r0, mx, my, sign):
    """(angle in degrees, strength) of doublet e when its handle is dragged to (mx, my)."""
    dx, dy = mx - e.x, my - e.y
    r = math.hypot(dx, dy)
    R = max(r - r0, 0.0)
    ang = math.degrees(math.atan2(dy, dx)) if r > 1e-12 else e.angle
    if sign < 0:
        ang += 180.0
    return normalise_angle(ang), sign * U * R * R


def vortex_handle(e, U, chi, g0):
    g = e.strength / (TWO_PI * U)
    s = g + g0 if g >= 0 else g - g0
    return e.x - s * math.sin(chi), e.y + s * math.cos(chi)


def vortex_from_handle(e, U, chi, g0, mx, my):
    """Circulation of vortex e when its handle is dragged to (mx, my)."""
    s = -(mx - e.x) * math.sin(chi) + (my - e.y) * math.cos(chi)
    g = 0.0 if abs(s) <= g0 else s - math.copysign(g0, s)
    return TWO_PI * U * g


def wall_handle(e, reach):
    a = math.radians(e.angle)
    return e.x + reach * math.cos(a), e.y + reach * math.sin(a)


def wall_from_handle(e, mx, my):
    dx, dy = mx - e.x, my - e.y
    return normalise_angle(math.degrees(math.atan2(dy, dx))) if math.hypot(dx, dy) > 1e-12 else e.angle
