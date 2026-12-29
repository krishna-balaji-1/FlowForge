"""Joukowski airfoils (exact potential flow past an isolated airfoil).

The flow past a circle in the zeta plane is mapped by z = zeta + c^2 / zeta.  The Kutta condition fixes the
circulation  Gamma = -4 pi a U sin(alpha - delta).  The airfoil does not react to other elements (the exact solution
is for an isolated body); convert it to a panel body to put it next to a wall.
"""

import cmath
import math

import numpy as np

from .cache import GEOMETRY_CACHE, cache_put
from .mathutil import TWO_PI


def jou_setup(e):
    """Geometry of a Joukowski airfoil: circle centre zeta0 = c(-eps + i kappa) through zeta = c, mapped by
    z = zeta + c^2/zeta.  The outline is rotated so that the chord (leading -> trailing edge) is horizontal
    with its mid-point at the origin ('chord frame')."""
    key = ("J", float(e.strength), float(e.thick), float(e.camber))
    g = GEOMETRY_CACHE.get(key)
    if g is not None:
        return g
    c, eps, kap = max(float(e.strength), 1e-9), max(float(e.thick), 0.01), float(e.camber)
    zeta0 = c * complex(-eps, kap)
    a = abs(c - zeta0)
    delta = cmath.phase(c - zeta0)
    fine = zeta0 + a * np.exp(1j * (delta + np.linspace(0, TWO_PI, 4000, endpoint=False)))
    zb = fine + c * c / fine
    zle = zb[int(np.argmax(np.abs(zb - 2 * c)))]
    chordv = 2 * c - zle
    th_c, chord = cmath.phase(chordv), abs(chordv)
    zmid = 0.5 * (zle + 2 * c)
    s = delta + np.linspace(0, TWO_PI, 361)  # outline: s[0] = trailing edge
    zeta = zeta0 + a * np.exp(1j * s)
    zbo = zeta + c * c / zeta
    zch = (zbo - zmid) * cmath.exp(-1j * th_c)  # chord frame, 361 points (last = first)
    xs, ys = zch.real, zch.imag
    xr = (xs + 0.5 * chord) / chord
    i_le = int(np.argmin(xs))
    ux, uy = xr[: i_le + 1][::-1], ys[: i_le + 1][::-1]  # upper surface, LE -> TE
    lx, ly = xr[i_le:], ys[i_le:]  # lower surface, LE -> TE
    grid = np.linspace(0.0, 1.0, 201)
    yu, yl = np.interp(grid, ux, uy), np.interp(grid, lx, ly)
    info = dict(
        chord=chord,
        tc=float(np.max(yu - yl)) / chord,
        camber=float(np.max(0.5 * (yu + yl))) / chord,
        alpha0=math.degrees(delta - th_c),
    )
    return cache_put(
        GEOMETRY_CACHE,
        key,
        dict(c=c, zeta0=zeta0, a=a, delta=delta, theta_c=th_c, chord=chord, zmid=zmid, zch=zch[:-1], s=s, info=info),
    )


def jou_gamma(e, p, U, chi):
    """Circulation from the Kutta condition (0 when the Kutta condition is switched off)."""
    if not e.kutta:
        return 0.0
    al = chi - math.radians(e.angle) + p["theta_c"]
    return -4.0 * math.pi * p["a"] * U * math.sin(al - p["delta"])


def jou_zeta(p, zb):
    """Point in the circle plane for body-frame points zb: of the two roots take the one outside the circle."""
    with np.errstate(all="ignore"):
        s = np.sqrt(zb * zb - 4.0 * p["c"] ** 2 + 0j)
        r1, r2 = 0.5 * (zb + s), 0.5 * (zb - s)
        return np.where(np.abs(r1 - p["zeta0"]) >= np.abs(r2 - p["zeta0"]), r1, r2)


def joukowski_flow(e, Z, ux, uy):
    """Joukowski flow at complex points Z.  Returns (dW, w_dist, w_tot, xi, zeta, Gamma):
    dW = disturbance complex potential (total minus uniform stream), w = u - i v (disturbance, total)."""
    p = jou_setup(e)
    U = math.hypot(ux, uy)
    chi = math.atan2(uy, ux) if U > 0 else 0.0
    th = math.radians(e.angle)
    z0 = complex(e.x, e.y)
    zb = (Z - z0) * cmath.exp(1j * (p["theta_c"] - th)) + p["zmid"]
    zeta = jou_zeta(p, zb)
    xi = zeta - p["zeta0"]
    a = p["a"]
    al = chi - th + p["theta_c"]
    G = jou_gamma(e, p, U, chi)
    ea, eb = cmath.exp(-1j * al), cmath.exp(1j * al)
    with np.errstate(all="ignore"):
        Wb = U * ea * xi + U * a * a * eb / xi - 1j * G / TWO_PI * np.log(xi)
        dW = U * ea - U * a * a * eb / xi**2 - 1j * G / (TWO_PI * xi)
        w_tot = dW / (1.0 - p["c"] ** 2 / zeta**2) * cmath.exp(1j * (p["theta_c"] - th))
    w_uni = U * cmath.exp(-1j * chi)
    return Wb - w_uni * (Z - z0), w_tot - w_uni, w_tot, xi, zeta, G


def jou_outline(e):
    """Lab-frame outline (complex, counter-clockwise, index 0 = trailing edge) of a Joukowski element."""
    p = jou_setup(e)
    return complex(e.x, e.y) + p["zch"] * cmath.exp(1j * math.radians(e.angle))
