"""Body analysis: surface pressure, circulation, lift and drag, and lift curves against angle of attack."""

import cmath
import math
from dataclasses import replace

import numpy as np

from .airfoil_files import outline_alpha0
from .bodies import analytic_bodies
from .elements import Element, net_uniform, panel_shape
from .geometry import body_geometry
from .joukowski import jou_setup
from .mathutil import TWO_PI
from .naca import naca_alpha0
from .panels import solve_panels


def analyse_body(vel, poly, ux, uy):
    """Surface Cp, circulation, lift and drag of one closed body outline.

    vel      scalar velocity function (x, y) -> (u, v)
    poly     (N, 2) closed outline of the body (its dividing streamline)
    ux, uy   net free-stream velocity

    Cp = 1 - (V/U)^2 is evaluated at the mid-point of every outline segment.
    Force per unit span, divided by q = rho U^2 / 2:   F/q = - sum(Cp * n * dl)
    (n = outward normal); Cd and Cl divide that by the chord c.
    Circulation G = sum(V . dl), counter-clockwise positive; the Kutta-Joukowski
    lift is L' = -rho U G, i.e. Cl = -2 G / (U c).
    """
    U = math.hypot(ux, uy)
    if U < 1e-12:
        return None
    ex = np.array([ux, uy]) / U  # along the free stream
    ey = np.array([-ex[1], ex[0]])  # 90 deg counter-clockwise from it ("up")
    P = np.asarray(poly, dtype=float)
    P = P[np.concatenate([[True], np.hypot(*np.diff(P, axis=0).T) > 1e-9])]
    if len(P) > 1 and np.hypot(*(P[0] - P[-1])) < 1e-9:
        P = P[:-1]
    if len(P) < 12:
        return None
    if np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) < 0:
        P = P[::-1]  # make the outline counter-clockwise
    Q = np.roll(P, -1, axis=0)
    seg = Q - P
    dl = np.hypot(seg[:, 0], seg[:, 1])
    mid = 0.5 * (P + Q)
    t = seg / dl[:, None]
    vm = np.array([vel(x, y) for x, y in mid])
    cp = 1.0 - (np.hypot(vm[:, 0], vm[:, 1]) / U) ** 2
    gamma = float(np.sum(vm[:, 0] * seg[:, 0] + vm[:, 1] * seg[:, 1]))
    n_out = np.column_stack([t[:, 1], -t[:, 0]])
    force = -np.sum((cp * dl)[:, None] * n_out, axis=0)
    sx, sy = P @ ex, P @ ey
    chord = float(sx.max() - sx.min())
    if chord <= 0:
        return None
    return dict(
        U=U,
        chord=chord,
        gamma=gamma,
        cp=cp,
        xhat=(mid @ ex - sx.min()) / chord,
        upper=(mid @ ey) >= 0.5 * (sy.max() + sy.min()),
        cd=float(force @ ex) / chord,
        cl=float(force @ ey) / chord,
        cl_kj=-2.0 * gamma / (U * chord),
    )


def cylinder_theory(elements):
    """(R, Gamma) when the field is exactly 'uniform + doublet (+ vortex)' with the doublet
    axis along the stream and everything at one point -- the circular cylinder; else None."""
    uni = [e for e in elements if e.kind == "uniform"]
    dbl = [e for e in elements if e.kind == "doublet"]
    vor = [e for e in elements if e.kind == "vortex"]
    if len(uni) != 1 or len(dbl) != 1 or len(vor) > 1 or len(elements) != 2 + len(vor):
        return None
    u0, d0 = uni[0], dbl[0]
    if u0.strength <= 0 or d0.strength <= 0:
        return None
    if abs(math.remainder(math.radians(d0.angle - u0.angle), TWO_PI)) > 1e-9:
        return None
    if vor and math.hypot(vor[0].x - d0.x, vor[0].y - d0.y) > 1e-9:
        return None
    return math.sqrt(d0.strength / u0.strength), (vor[0].strength if vor else 0.0)


def body_summary(poly, mid, vm, ux, uy, le, axis, chord):
    """Cp, circulation, lift and drag of a closed body from the velocity on its surface.

    poly (N, 2) counter-clockwise outline; mid (N, 2) points on the surface (one per outline segment) with
    velocity vm (N, 2).  x/c is measured along the chord axis (leading -> trailing edge), 'upper' means on
    the left of that axis; lift and drag are resolved relative to the free stream and divided by the chord."""
    U = math.hypot(ux, uy)
    ex = np.array([ux, uy]) / U
    ey = np.array([-ex[1], ex[0]])
    Q = np.roll(poly, -1, axis=0)
    seg = Q - poly
    dl = np.hypot(seg[:, 0], seg[:, 1])
    t = seg / dl[:, None]
    n_out = np.column_stack([t[:, 1], -t[:, 0]])
    cp = 1.0 - (np.hypot(vm[:, 0], vm[:, 1]) / U) ** 2
    gamma = float(np.sum(vm[:, 0] * seg[:, 0] + vm[:, 1] * seg[:, 1]))
    force = -np.sum((cp * dl)[:, None] * n_out, axis=0)
    ax_v = np.array([axis.real, axis.imag])
    rel = mid - np.array([le.real, le.imag])
    return dict(
        U=U,
        chord=chord,
        gamma=gamma,
        cp=cp,
        xhat=(rel @ ax_v) / chord,
        upper=(rel @ np.array([-ax_v[1], ax_v[0]])) >= 0.0,
        cd=float(force @ ex) / chord,
        cl=float(force @ ey) / chord,
        cl_kj=-2.0 * gamma / (U * chord),
    )


def surface_stagnation(body):
    """Points on the outline where the tangential speed changes sign (front / rear stagnation points)."""
    P, vm, mid = body["poly"], body["vm"], body["mid"]
    Q = np.roll(P, -1, axis=0)
    t = Q - P
    t /= np.hypot(t[:, 0], t[:, 1])[:, None]
    vt = (vm * t).sum(axis=1)
    out = []
    N = len(vt)
    for k in range(N):
        k2 = (k + 1) % N
        if (
            body["te"] is not None and k2 == body["te"]
        ):  # the trailing-edge corner flips the tangent: not a stagnation point
            continue
        if vt[k] * vt[k2] < 0:
            f = abs(vt[k]) / (abs(vt[k]) + abs(vt[k2]))
            out.append(tuple(mid[k] + f * (mid[k2] - mid[k])))
    return out


def lift_curves(elements, index, alphas_deg, npan=240):
    """Lift coefficient against angle of attack for the body `elements[index]` (a panel or Joukowski
    element) alone in the net uniform stream of the scene.

    Returns dict(alpha, curves={label: array}, alpha_now, cl_now, note).  The body is rotated, so that
    alpha = (stream direction) - (chord direction)."""
    e0 = elements[index]
    ux, uy = net_uniform(elements)
    U = math.hypot(ux, uy)
    if U < 1e-12:
        return None
    chi = math.atan2(uy, ux)
    uni = [Element("uniform", U, angle=math.degrees(chi))]
    al = np.asarray(alphas_deg, float)
    curves = {}
    if e0.kind == "joukowski":
        p = jou_setup(e0)
        if e0.kutta:
            curves["Joukowski, exact (Kutta)"] = np.array(
                [8 * math.pi * p["a"] * math.sin(math.radians(a) + p["theta_c"] - p["delta"]) / p["chord"] for a in al]
            )
        z = p["zch"]
        poly = tuple(v for zz in z for v in (zz.real, zz.imag))
        proto = Element("panel", 1.0, 0.0, 0.0, 0.0, shape="polygon", pts=poly, kutta=bool(e0.kutta), npan=npan)
        a0 = math.radians(p["info"]["alpha0"])
        note = "Joukowski: thin-airfoil line uses the exact zero-lift angle"
    else:
        proto = replace(e0, x=0.0, y=0.0, kutta=e0.kutta, npan=npan)
        shape = panel_shape(e0)
        note = ""
        a0 = None
        if shape.startswith("naca:"):
            a0 = naca_alpha0(shape[5:])
        elif shape == "polygon" and e0.kutta and e0.pts:
            g0 = body_geometry(replace(proto, angle=0.0))
            if g0 is not None and g0["te"] is not None and abs(cmath.phase(g0["axis"])) < 0.02:
                a0 = outline_alpha0(np.array(e0.pts, float).reshape(-1, 2))
                if a0 is not None:
                    note = "thin-airfoil line: mean camber line of the outline"
    cl = []
    for a in al:
        b = replace(proto, angle=math.degrees(chi) - a)
        sol = solve_panels(uni + [b])
        g = sol["bodies"][0]["Gamma"] if sol else float("nan")
        cl.append(-2.0 * g / (U * body_geometry(b)["chord"]))
    curves["Source panels" + (" (same outline)" if e0.kind == "joukowski" else "")] = np.array(cl)
    if a0 is not None and (e0.kind == "joukowski" or e0.kutta):
        curves["Thin-airfoil theory 2π(α − α₀)"] = 2 * math.pi * (np.radians(al) - a0)
    ab = [b for b in analytic_bodies(elements) if b["i"] == index]
    now = (ab[0]["alpha"], ab[0]["cl_kj"]) if ab else (None, None)
    return dict(alpha=al, curves=curves, alpha_now=now[0], cl_now=now[1], note=note)
