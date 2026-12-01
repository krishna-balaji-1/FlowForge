#!/usr/bin/env python3
"""
Potential Flow Lab
==================
An interactive tool for building 2-D incompressible, irrotational flows by
superposition.  Place a uniform stream, sources, sinks, vortices and doublets
anywhere on the plane and watch the streamlines (psi = const) and potential
lines (phi = const) update live.

Classic flows to try (see the "Presets" box):
    uniform + source               -> Rankine half-body
    uniform + source + sink        -> Rankine oval
    uniform + doublet              -> flow around a circular cylinder
    uniform + doublet + vortex     -> cylinder with circulation (lift)
    corner / power-law flow        -> psi = A r^n sin(n theta): flow in a corner
                                      (n = 2 -> 90 deg), round an edge (n = 1/2)

Body analysis (Display tab): for any closed body -- cylinder, Rankine oval, ... --
shows the surface pressure coefficient Cp(x/c) with the exact curve overlaid for
the cylinder, the circulation, lift (Kutta-Joukowski AND pressure integration)
and drag (d'Alembert's paradox: zero).

Animation (Animate tab): tracer particles and dye streaklines carried by the flow.  Right-click
on the plot to release dye from that point.

Scenarios: 'Save scenario...' / 'Load scenario...' (Ctrl+S / Ctrl+O) store the elements, display
settings, view and animation settings in a human-readable JSON file.

Requirements : Python 3.8+, numpy, matplotlib   (tkinter ships with Python)
Run          : python potential_flow_lab.py [scenario.json]

Mouse
    click empty space ........ place a new element (if "click to place" is on)
    drag a marker ............ move that element
    toolbar (below the plot) . zoom / pan (lines are recomputed for the new view)
"""

import json
import math
import os
import sys
import time
import tkinter as tk
from dataclasses import dataclass
from fractions import Fraction
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path

TWO_PI = 2.0 * math.pi

# --------------------------------------------------------------------------
#  Element definitions
# --------------------------------------------------------------------------
KIND_NAMES = {
    "uniform": "Uniform flow",
    "source": "Line source",
    "sink": "Line sink",
    "vortex": "Vortex",
    "doublet": "Doublet",
    "corner": "Corner / power-law flow",
}
NAME_TO_KIND = {v: k for k, v in KIND_NAMES.items()}

STRENGTH_LABEL = {
    "uniform": "Speed U",
    "source": "Strength m (outflow)",
    "sink": "Strength m (inflow, enter >0)",
    "vortex": "Circulation Γ (CCW = +)",
    "doublet": "Strength λ",
    "corner": "Constant A  (ψ = A rⁿ sin nθ)",
}
ANGLE_LABEL = {
    "uniform": "Flow direction (° from +x)",
    "doublet": "Axis direction (° from +x)",
    "corner": "First wall direction (° from +x)",
}
DEFAULT_STRENGTH = {"uniform": 1.0, "source": 5.0, "sink": 5.0, "vortex": 5.0, "doublet": 1.0,
                    "corner": 1.0}
MARKER_COLOR = {"source": "#d62728", "sink": "#1f77b4", "vortex": "#2ca02c", "doublet": "#9467bd",
                "corner": "#ff7f0e"}


@dataclass
class Element:
    kind: str
    strength: float = 1.0
    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0  # degrees
    n: float = 2.0      # exponent (corner / power-law flow only); wedge angle = pi / n

    @property
    def signed(self):
        """Signed volume-flow strength (sink = negative source)."""
        return -self.strength if self.kind == "sink" else self.strength

    @property
    def has_position(self):
        return self.kind != "uniform"


# --------------------------------------------------------------------------
#  Flow physics (vectorised)
# --------------------------------------------------------------------------
def evaluate(elements, X, Y):
    """Return stream function, potential and velocity components on a grid.

    uniform : psi = U (y cos a - x sin a),  phi = U (x cos a + y sin a)
    source  : psi = m/2pi * theta,          phi = m/2pi * ln r
    vortex  : psi = -G/2pi * ln r,          phi = G/2pi * theta      (G>0 CCW)
    doublet : psi = -lam * y'/r^2,          phi = lam * x'/r^2       (x' along axis)
    corner  : psi = A r^n sin(n th),        phi = A r^n cos(n th)    (th from the first wall;
              w = A z^n, so u - i v = n A z^(n-1); the flow fills a wedge of angle pi/n)
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    psi = np.zeros_like(X)
    phi = np.zeros_like(X)
    u = np.zeros_like(X)
    v = np.zeros_like(X)
    with np.errstate(all="ignore"):
        for e in elements:
            if e.kind == "uniform":
                a = math.radians(e.angle)
                c, s = math.cos(a), math.sin(a)
                psi += e.strength * (Y * c - X * s)
                phi += e.strength * (X * c + Y * s)
                u += e.strength * c
                v += e.strength * s
                continue
            dx = X - e.x
            dy = Y - e.y
            r2 = dx * dx + dy * dy
            if e.kind in ("source", "sink"):
                m = e.signed
                psi += m / TWO_PI * np.arctan2(dy, dx)
                phi += m / (2 * TWO_PI) * np.log(r2)
                u += m / TWO_PI * dx / r2
                v += m / TWO_PI * dy / r2
            elif e.kind == "vortex":
                g = e.strength
                psi += -g / (2 * TWO_PI) * np.log(r2)
                phi += g / TWO_PI * np.arctan2(dy, dx)
                u += -g / TWO_PI * dy / r2
                v += g / TWO_PI * dx / r2
            elif e.kind == "doublet":
                lam = e.strength
                b = math.radians(e.angle)
                c, s = math.cos(b), math.sin(b)
                xp = dx * c + dy * s
                yp = -dx * s + dy * c
                psi += -lam * yp / r2
                phi += lam * xp / r2
                up = lam * (yp * yp - xp * xp) / (r2 * r2)
                vp = -2.0 * lam * xp * yp / (r2 * r2)
                u += up * c - vp * s
                v += up * s + vp * c
            elif e.kind == "corner":
                n, A = e.n, e.strength
                W = math.pi / n
                a0 = math.radians(e.angle)
                c, s = math.cos(a0), math.sin(a0)
                # polar angle in the wall frame, wrapped so that the branch cut lies
                # on the far side of the wedge (outside the fluid region)
                th = np.angle(np.exp(1j * (np.arctan2(dy, dx) - a0 - 0.5 * W))) + 0.5 * W
                r = np.sqrt(r2)
                psi += A * r ** n * np.sin(n * th)
                phi += A * r ** n * np.cos(n * th)
                k = n * A * r ** (n - 1.0)
                up = k * np.cos((n - 1.0) * th)
                vp = -k * np.sin((n - 1.0) * th)
                u += up * c - vp * s
                v += up * s + vp * c
    return psi, phi, u, v


def _wrap(a):
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % TWO_PI - math.pi


def make_scalar_velocity(elements):
    """Fast pure-python velocity function (x, y) -> (u, v) for streamline tracing."""
    ux = uy = 0.0
    radial, swirl, dbl, corner = [], [], [], []
    for e in elements:
        if e.kind == "uniform":
            a = math.radians(e.angle)
            ux += e.strength * math.cos(a)
            uy += e.strength * math.sin(a)
        elif e.kind in ("source", "sink"):
            radial.append((e.x, e.y, e.signed / TWO_PI))
        elif e.kind == "vortex":
            swirl.append((e.x, e.y, e.strength / TWO_PI))
        elif e.kind == "doublet":
            a = math.radians(e.angle)
            dbl.append((e.x, e.y, e.strength, math.cos(a), math.sin(a)))
        elif e.kind == "corner":
            corner.append((e.x, e.y, e.strength, e.n, math.radians(e.angle)))

    def vel(x, y):
        u, v = ux, uy
        for x0, y0, k in radial:
            dx, dy = x - x0, y - y0
            r2 = dx * dx + dy * dy
            if r2 < 1e-18:
                return 1e9, 1e9
            u += k * dx / r2
            v += k * dy / r2
        for x0, y0, k in swirl:
            dx, dy = x - x0, y - y0
            r2 = dx * dx + dy * dy
            if r2 < 1e-18:
                return 1e9, 1e9
            u -= k * dy / r2
            v += k * dx / r2
        for x0, y0, lam, c, s in dbl:
            dx, dy = x - x0, y - y0
            r2 = dx * dx + dy * dy
            if r2 < 1e-12:
                return 1e9, 1e9
            xp = dx * c + dy * s
            yp = -dx * s + dy * c
            r4 = r2 * r2
            up = lam * (yp * yp - xp * xp) / r4
            vp = -2.0 * lam * xp * yp / r4
            u += up * c - vp * s
            v += up * s + vp * c
        for x0, y0, A, n, a in corner:
            dx, dy = x - x0, y - y0
            r2 = dx * dx + dy * dy
            if r2 < 1e-18:
                if n < 1.0:
                    return 1e9, 1e9
                continue
            W = math.pi / n
            th = _wrap(math.atan2(dy, dx) - a - 0.5 * W) + 0.5 * W
            k = n * A * r2 ** (0.5 * (n - 1.0))
            up = k * math.cos((n - 1.0) * th)
            vp = -k * math.sin((n - 1.0) * th)
            c, s = math.cos(a), math.sin(a)
            u += up * c - vp * s
            v += up * s + vp * c
        return u, v

    return vel


def singular_mask(elements, X, Y, radius):
    """True within `radius` of any singular element (source/sink/vortex/doublet)."""
    m = np.zeros(X.shape, dtype=bool)
    for e in elements:
        if e.has_position:
            m |= (X - e.x) ** 2 + (Y - e.y) ** 2 < radius ** 2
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
        over = np.abs(thc) - 0.5 * W                      # angle beyond a wall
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
    for e in elements:
        if which == "psi" and e.kind in ("source", "sink"):
            w = e.signed
        elif which == "phi" and e.kind == "vortex":
            w = e.strength
        else:
            continue
        band = (np.abs(Y - e.y) <= hy) & (X < e.x)
        net += w * band
        scale = max(scale, abs(w))
    if scale == 0.0:
        return np.zeros(X.shape, dtype=bool)
    return np.abs(net) > 1e-9 * scale


# --------------------------------------------------------------------------
#  Contour-level helpers
# --------------------------------------------------------------------------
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


# --------------------------------------------------------------------------
#  Stagnation points and dividing streamlines
# --------------------------------------------------------------------------
def find_stagnation(vel, speed, X, Y, box, span, singulars):
    """Locate points where V = 0 (grid minima refined by Newton iteration)."""
    finite = np.isfinite(speed)
    if not finite.any():
        return []
    vscale = float(np.median(speed[finite]))
    if vscale <= 0 or np.ptp(speed[finite]) < 1e-9 * vscale:
        return []
    s = np.where(finite, speed, np.inf)
    c = s[1:-1, 1:-1]
    is_min = np.isfinite(c)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                is_min &= c <= s[1 + di: s.shape[0] - 1 + di, 1 + dj: s.shape[1] - 1 + dj]
    idx = np.argwhere(is_min)
    if idx.size == 0:
        return []
    vals = c[is_min]
    order = np.argsort(vals)[:30]
    x0, x1, y0, y1 = box
    found = []
    h = 1e-6 * span
    for k in order:
        i, j = idx[k][0] + 1, idx[k][1] + 1
        x, y = float(X[i, j]), float(Y[i, j])
        ok = False
        for _ in range(60):
            u, v = vel(x, y)
            if math.hypot(u, v) < 1e-9 * vscale:
                ok = True
                break
            u1, v1 = vel(x + h, y)
            u0, v0 = vel(x - h, y)
            u3, v3 = vel(x, y + h)
            u2, v2 = vel(x, y - h)
            a, b = (u1 - u0) / (2 * h), (u3 - u2) / (2 * h)
            cc, d = (v1 - v0) / (2 * h), (v3 - v2) / (2 * h)
            det = a * d - b * cc
            if abs(det) < 1e-12 * (vscale / span) ** 2:
                break
            dx = -(d * u - b * v) / det
            dy = -(-cc * u + a * v) / det
            n = math.hypot(dx, dy)
            if n > 0.2 * span:
                dx, dy = dx * 0.2 * span / n, dy * 0.2 * span / n
            x, y = x + dx, y + dy
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                break
        else:
            u, v = vel(x, y)
            ok = math.hypot(u, v) < 1e-5 * vscale
        if not ok or not (x0 <= x <= x1 and y0 <= y <= y1):
            continue
        if any(math.hypot(x - sx, y - sy) < 2e-3 * span for sx, sy in singulars):
            continue
        if any(math.hypot(x - f[0], y - f[1]) < 2e-3 * span for f in found):
            continue
        # velocity-gradient matrix (symmetric, trace-free for potential flow)
        u1, v1 = vel(x + h, y)
        u0, v0 = vel(x - h, y)
        u3, v3 = vel(x, y + h)
        u2, v2 = vel(x, y - h)
        a, b = (u1 - u0) / (2 * h), (u3 - u2) / (2 * h)
        cc, d = (v1 - v0) / (2 * h), (v3 - v2) / (2 * h)
        J = np.array([[a, 0.5 * (b + cc)], [0.5 * (b + cc), d]])
        found.append((x, y, J))
    return found


def trace_branch(vel, start, sign, ds, box, singulars, stags, start_idx, max_steps):
    """Follow a streamline (arc-length RK4) until it leaves, hits a singularity or a stagnation point."""
    x, y = start
    pts = [start]
    x0, x1, y0, y1 = box

    def f(px, py):
        u, v = vel(px, py)
        m = math.hypot(u, v)
        if m < 1e-14 or m > 1e8:
            return 0.0, 0.0
        return sign * u / m, sign * v / m

    end = -1
    for step in range(max_steps):
        k1 = f(x, y)
        k2 = f(x + 0.5 * ds * k1[0], y + 0.5 * ds * k1[1])
        k3 = f(x + 0.5 * ds * k2[0], y + 0.5 * ds * k2[1])
        k4 = f(x + ds * k3[0], y + ds * k3[1])
        x += ds / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y += ds / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        pts.append((x, y))
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            break
        if any(math.hypot(x - sx, y - sy) < 0.6 * ds for sx, sy in singulars):
            break
        hit = False
        for k, (sx, sy, _) in enumerate(stags):
            if (k != start_idx or step > 8) and math.hypot(x - sx, y - sy) < 1.5 * ds:
                pts.append((sx, sy))
                end = k
                hit = True
                break
        if hit:
            break
    return np.array(pts), end


def trace_dividing_streamlines(vel, stags, box, span, ds, singulars, max_steps):
    """Trace the four separatrix branches leaving each stagnation point."""
    paths = []
    for i, (sx, sy, J) in enumerate(stags):
        w, V = np.linalg.eigh(J)
        for k in range(2):
            lam = w[k]
            if abs(lam) < 1e-9 * max(1e-12, np.abs(w).max()) or abs(lam) * span < 1e-9:
                continue
            sign = 1.0 if lam > 0 else -1.0   # unstable branch: follow flow; stable: trace backwards
            d = V[:, k]
            for side in (1.0, -1.0):
                p0 = (sx + side * 0.5 * ds * d[0], sy + side * 0.5 * ds * d[1])
                pts, end = trace_branch(vel, p0, sign, ds, box, singulars, stags, i, max_steps)
                pts = np.vstack([[sx, sy], pts])
                paths.append({"start": i, "end": end, "pts": pts})
    return paths


def find_bodies(paths):
    """Closed bodies = pairs of dividing streamlines joining the same two stagnation points."""
    groups = {}
    for p in paths:
        if p["end"] >= 0 and p["end"] != p["start"]:
            groups.setdefault(frozenset((p["start"], p["end"])), []).append(p)
    bodies = []
    for plist in groups.values():
        if len(plist) < 2:
            continue
        p1 = plist[0]["pts"]
        m1 = p1[len(p1) // 2]
        best, bd = None, -1.0
        for q in plist[1:]:
            mq = q["pts"][len(q["pts"]) // 2]
            dist = math.hypot(*(mq - m1))
            if dist > bd:
                best, bd = q["pts"], dist
        p2 = best
        if bd < 1e-9:
            continue
        if np.hypot(*(p1[0] - p2[0])) < np.hypot(*(p1[0] - p2[-1])):
            poly = np.vstack([p1, p2[::-1]])
        else:
            poly = np.vstack([p1, p2])
        bodies.append(poly)
    return bodies


# --------------------------------------------------------------------------
#  Body analysis: surface pressure, circulation, lift and drag
# --------------------------------------------------------------------------
def poly_area(P):
    return 0.5 * abs(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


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
    ex = np.array([ux, uy]) / U                 # along the free stream
    ey = np.array([-ex[1], ex[0]])              # 90 deg counter-clockwise from it ("up")
    P = np.asarray(poly, dtype=float)
    P = P[np.concatenate([[True], np.hypot(*np.diff(P, axis=0).T) > 1e-9])]
    if len(P) > 1 and np.hypot(*(P[0] - P[-1])) < 1e-9:
        P = P[:-1]
    if len(P) < 12:
        return None
    if np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) < 0:
        P = P[::-1]                             # make the outline counter-clockwise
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
    return dict(U=U, chord=chord, gamma=gamma, cp=cp,
                xhat=(mid @ ex - sx.min()) / chord,
                upper=(mid @ ey) >= 0.5 * (sy.max() + sy.min()),
                cd=float(force @ ex) / chord, cl=float(force @ ey) / chord,
                cl_kj=-2.0 * gamma / (U * chord))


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


# --------------------------------------------------------------------------
#  Presets
# --------------------------------------------------------------------------
def E(kind, strength=1.0, x=0.0, y=0.0, angle=0.0, n=2.0):
    return Element(kind, strength, x, y, angle, n)


def fmt_n(n):
    """Show an exponent as a small fraction when it is one (2/3), otherwise as a decimal."""
    f = Fraction(n).limit_denominator(24)
    if f.denominator > 1 and abs(float(f) - n) < 1e-9:
        return f"{f.numerator}/{f.denominator}"
    return f"{n:g}"


PRESETS = {
    "Uniform flow only": (
        5, "A uniform stream: straight streamlines and potential lines at right angles.",
        [E("uniform", 1)]),
    "Rankine half-body  (uniform + source)": (
        5, "Uniform + source. The black dividing streamline is the half-body: fluid from the "
           "source stays inside, the stream flows around it.",
        [E("uniform", 1), E("source", 5, 0, 0)]),
    "Uniform + sink": (
        5, "Uniform + sink. The stagnation point sits downstream of the sink; "
           "only the fluid inside the dividing streamline is swallowed.",
        [E("uniform", 1), E("sink", 5, 0, 0)]),
    "Rankine oval  (uniform + source + sink)": (
        4, "Source and sink of equal strength a distance apart, plus a uniform stream. "
           "The closed dividing streamline is the Rankine oval (shaded body).",
        [E("uniform", 1), E("source", 6, -1, 0), E("sink", 6, 1, 0)]),
    "Flow around a cylinder  (uniform + doublet)": (
        3, "Uniform stream + doublet. The dividing streamline is a circle of radius "
           "R = sqrt(λ / U). Stagnation points at the front and back.",
        [E("uniform", 1), E("doublet", 1, 0, 0, 0)]),
    "Cylinder with circulation  (+ vortex)": (
        3, "Cylinder flow + a clockwise vortex (Γ < 0): faster flow on top, stagnation points "
           "move down, net lift. Try Γ = -12.57 (4πUR) to see them merge.",
        [E("uniform", 1), E("doublet", 1, 0, 0, 0), E("vortex", -4, 0, 0)]),
    "Source–sink pair": (
        5, "A source and a sink of equal strength: all streamlines run from one to the other.",
        [E("source", 5, -1.5, 0), E("sink", 5, 1.5, 0)]),
    "Doublet": (
        3, "A source–sink pair squeezed together: streamlines are circles tangent to the axis.",
        [E("doublet", 2, 0, 0, 0)]),
    "Free vortex": (
        5, "Circular streamlines, radial potential lines (note the branch cut for φ).",
        [E("vortex", 5, 0, 0)]),
    "Vortex pair": (
        5, "Two counter-rotating vortices drive a jet between them.",
        [E("vortex", 5, -1, 0), E("vortex", -5, 1, 0)]),
    "Spiral  (source + vortex)": (
        5, "A source and a vortex at the same point: logarithmic spiral streamlines.",
        [E("source", 5, 0, 0), E("vortex", 5, 0, 0)]),
    "Uniform + vortex": (
        5, "A vortex in a uniform stream: closed streamlines around the vortex "
           "with a stagnation point above (or below) it.",
        [E("uniform", 1), E("vortex", 5, 0, 0)]),
    "Corner flow  90°  (n = 2)": (
        5, "Power-law flow ψ = A rⁿ sin nθ with n = 2 fills a 90° corner: ψ = 2A·x·y, u = 2A·x, "
           "v = −2A·y. Fluid arrives along one wall and leaves along the other; the corner is a "
           "stagnation point. Orange square = corner, hatched = solid wall.",
        [E("corner", 0.5, -3, -3, 0, 2)]),
    "Corner flow  60°  (n = 3)": (
        5, "n = 3 gives a 60° wedge (π/n). A narrower corner means a larger 'dead' region around the "
           "apex: the speed only grows like r².",
        [E("corner", 0.05, -4, -3, 0, 3)]),
    "Flow round a 90° outside corner  (n = 2/3)": (
        5, "n = 2/3 gives a 270° fluid region: flow turning round a convex 90° corner. The speed grows like "
           "r^(−1/3) and is infinite at the tip: potential flow cannot follow a sharp convex corner "
           "(real flow separates).",
        [E("corner", 1, 0, 0, 0, 2 / 3)]),
    "Flow round a plate edge  (n = 1/2)": (
        5, "n = 1/2 gives a full 360° region: flow round the edge of a thin plate (the wall is the ray "
           "along +x from the orange square). Speed ∝ r^(−1/2) at the edge.",
        [E("corner", 1, 0, 0, 0, 0.5)]),
    "Empty canvas": (5, "Start from scratch – choose an element type and click on the plot.", []),
}

HELP_TEXT = (
    "CONVENTIONS\n"
    "• Line source / sink: strength m is the volume flow per unit depth (m²/s). A sink is a "
    "negative source – just enter its strength as a positive number.\n"
    "• Vortex: circulation Γ, positive = counter-clockwise.\n"
    "• Doublet: a source–sink pair merged to a point. The small arrow points from the source "
    "to the sink. With a uniform stream along +x and λ > 0 you get a cylinder of radius "
    "R = √(λ/U).\n"
    "• Uniform flow: speed U at the given angle. It has no position (it fills the plane).\n"
    "• Corner / power-law flow: ψ = A rⁿ sin nθ, φ = A rⁿ cos nθ with θ measured from the first wall. "
    "It fills a wedge of angle π/n (n = 2: 90° corner, n = 1: flat wall, n = ½: flow round a plate "
    "edge). n may be typed as a fraction such as 2/3. Hatching = solid wall. The walls are streamlines "
    "of the corner flow alone; anything you add on top is simply superposed.\n\n"
    "WHAT YOU SEE\n"
    "• Blue lines: streamlines (ψ = const), equally spaced in ψ, so closer lines = faster flow.\n"
    "• Red dashed lines: potential lines (φ = const), always ⟂ to streamlines.\n"
    "• Thick black line: dividing streamlines through the stagnation points (white dots). "
    "Closed ones are shaded as a solid body.\n"
    "• Background: speed or pressure coefficient Cp = 1 − V²/U∞² (Bernoulli).\n"
    "• Line spacing: when all source strengths (and all vortex circulations) are whole multiples of a "
    "common unit, the spacing is chosen so that every streamtube carries exactly m/k of the flow and "
    "the lines join up across the branch cut (e.g. in the spiral).\n\n"
    "MOUSE\n"
    "• Click empty space: place an element.   • Drag a marker: move it.\n"
    "• Select a row in the table, edit the values and press Enter (or use the spin arrows).\n"
    "• Mouse wheel: zoom about the cursor.   • Middle-button drag: pan.\n"
    "• Toolbar: zoom / pan / back / forward / home also work. The lines are recomputed when you let go, "
    "and the view is always kept square so the plot box never changes shape.\n"
    "• Move the mouse over the plot to read u, v, |V| and ψ at the cursor.\n\n"
    "BODY ANALYSIS\n"
    "• Display tab → 'Body analysis…': for a closed body (e.g. uniform + doublet, or uniform + source "
    "+ sink) it plots Cp against x/c, with the exact curve for a cylinder, and gives circulation, lift "
    "(Kutta–Joukowski and pressure integration) and drag (d'Alembert: zero). The body must lie "
    "completely inside the view.\n\n"
    "ANIMATION\n"
    "• Animate tab: tracer particles (small dots with a fading tail) and/or dye. Every point moves "
    "with the local velocity, so it covers more distance per frame where the flow is faster and "
    "lingers near stagnation points. Particles are removed at sinks, inside bodies and at the "
    "edge of the view, and respawn somewhere else.\n"
    "• Dye is released continuously from a rake of points on the upstream side and from any point you "
    "right-click on the plot. In a steady flow a dye filament (streakline) lies exactly on a streamline.\n\n"
    "SCENARIOS\n"
    "• 'Save scenario…' / 'Load scenario…' (Ctrl+S / Ctrl+O) write and read a JSON file with the "
    "elements, display settings, view and animation settings. You can also start the program with "
    "the file name as argument:  python potential_flow_lab.py my_flow.json"
)


# --------------------------------------------------------------------------
#  Animation: tracer particles and dye streaklines
# --------------------------------------------------------------------------
ANIM_MODES = ("Off", "Tracer particles", "Dye streaklines", "Particles + dye")
DYE_COLOURS = ("#e6194b", "#f58231", "#c9a400", "#3cb44b", "#0aa6a6", "#4363d8", "#911eb4", "#d81b8c")


class FlowAnimator:
    """Tracer particles and dye streaklines carried by a steady flow (no Tk, no matplotlib).

    Every frame each point makes one RK2 (mid-point) step  dx = V dt  with a fixed dt, so the
    distance covered per frame is proportional to the local speed, as for real tracers.
    Dye is released at fixed injection points once per frame; a dye filament is the line through
    the successive positions of the fluid released there (a streakline).  In a steady flow
    streaklines, pathlines and streamlines coincide, so the dye doubles as a check of the plot.
    """
    DYE_LEN = 240          # points per dye filament (= frames of history)
    TAIL_CHUNKS = 5        # tails / dye are drawn as a few fading pieces (much faster than per-segment colours)
    DYE_CHUNKS = 5

    def __init__(self, seed=1):
        self.rng = np.random.default_rng(seed)
        self.els, self.bodies = [], []
        self.box, self.span = (-5.0, 5.0, -5.0, 5.0), 10.0
        self.speed, self.n, self.trail = 1.0, 400, 6
        self.rake_on, self.rake_n = True, 9
        self.manual = []                     # dye points added by right-click
        self.show_particles, self.show_dye = False, False
        self.dt0, self.maxstep, self.rs = 0.06, 0.3, 0.12
        self._sing, self._sig = [], None
        self.pos = np.empty((0, 2))
        self.age = self.life = np.zeros(0, dtype=int)
        self.hist = np.empty((1, 0, 2))
        self.inj = np.empty((0, 2))
        self.dye = np.empty((0, self.DYE_LEN, 2))

    # ----------------------------------------------------------- flow set-up
    def set_flow(self, els, box, bodies, reset=True):
        """Give the animator the current flow.  reset=False (used while dragging) only swaps the flow."""
        box = tuple(float(b) for b in box)
        self.els, self.bodies, self.box = list(els), list(bodies), box
        self.span = max(box[1] - box[0], box[3] - box[2])
        self.rs = 0.012 * self.span
        self.maxstep = 0.03 * self.span
        self._sing = [(e.x, e.y) for e in self.els if e.has_position]
        if not self.els:
            return
        self._calibrate()
        if not reset:
            return
        sig = (tuple((e.kind, e.strength, e.x, e.y, e.angle, e.n) for e in self.els), box)
        if sig != self._sig:
            box_changed = self._sig is None or sig[1] != self._sig[1]
            self._sig = sig
            if box_changed:
                self.reset_particles()
            self.reset_dye()

    def _calibrate(self):
        """Pick dt so that a typical particle moves ~0.6 % of the view per frame at speed 1x."""
        P = self._random_valid(300)
        u, v = self.vel(P[:, 0], P[:, 1])
        sp = np.hypot(u, v)
        sp = sp[np.isfinite(sp)]
        ref = float(np.median(sp)) if sp.size else 1.0
        self.dt0 = 0.006 * self.span / (ref if ref > 1e-9 else 1.0)

    def vel(self, x, y):
        with np.errstate(all="ignore"):
            _, _, u, v = evaluate(self.els, x, y)
        return u, v

    def valid(self, x, y):
        """True where a point may live: finite, in the view, outside singularities, bodies and walls."""
        ok = np.isfinite(x) & np.isfinite(y)
        x0, x1, y0, y1 = self.box
        ok &= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        xs, ys = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
        for ex, ey in self._sing:
            ok &= np.hypot(xs - ex, ys - ey) > self.rs
        if any(e.kind == "corner" for e in self.els):
            ok &= ~wedge_mask(self.els, xs, ys, 0.0)
        if self.bodies:
            pts = np.column_stack([xs, ys])
            for p in self.bodies:
                ok &= ~p.contains_points(pts)
        return ok

    def _random_valid(self, m):
        x0, x1, y0, y1 = self.box
        out = np.empty((0, 2))
        for _ in range(12):
            need = m - len(out)
            if need <= 0:
                break
            cand = np.column_stack([self.rng.uniform(x0, x1, 2 * need + 8),
                                    self.rng.uniform(y0, y1, 2 * need + 8)])
            out = np.vstack([out, cand[self.valid(cand[:, 0], cand[:, 1])]])
        if len(out) < m:                     # (almost) no valid area: park the rest, they respawn later
            out = np.vstack([out, np.full((m - len(out), 2), np.nan)])
        return out[:m]

    # ----------------------------------------------------------- state
    def reset_particles(self):
        self.pos = self._random_valid(self.n) if self.els else np.full((self.n, 2), np.nan)
        self.age = self.rng.integers(0, 300, self.n)
        self.life = self.rng.integers(180, 320, self.n)
        self.hist = np.repeat(self.pos[None], self.trail + 1, axis=0)

    def resize_trail(self):
        self.hist = np.repeat(self.pos[None], self.trail + 1, axis=0)

    def _injectors(self):
        pts = []
        if self.rake_on and self.rake_n > 0:
            x0, x1, y0, y1 = self.box
            half = 0.5 * min(x1 - x0, y1 - y0)
            ux = sum(e.strength * math.cos(math.radians(e.angle)) for e in self.els if e.kind == "uniform")
            uy = sum(e.strength * math.sin(math.radians(e.angle)) for e in self.els if e.kind == "uniform")
            U = math.hypot(ux, uy)
            d = np.array([ux, uy]) / U if U > 1e-9 else np.array([1.0, 0.0])
            nrm = np.array([-d[1], d[0]])
            c = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)]) - 0.9 * half * d     # upstream side
            ts = np.linspace(-0.8, 0.8, self.rake_n) if self.rake_n > 1 else np.array([0.0])
            pts += [c + t * half * nrm for t in ts]
        pts += [np.array(p, float) for p in self.manual]
        return np.array(pts, float).reshape(-1, 2)

    def reset_dye(self):
        self.inj = self._injectors()
        self.dye = np.full((len(self.inj), self.DYE_LEN, 2), np.nan)

    def add_injector(self, x, y):
        if len(self.manual) >= 60:
            self.manual.pop(0)
            self.reset_dye()
        self.manual.append((float(x), float(y)))
        self.inj = np.vstack([self.inj, [[float(x), float(y)]]])
        self.dye = np.concatenate([self.dye, np.full((1, self.DYE_LEN, 2), np.nan)])

    # ----------------------------------------------------------- time stepping
    def _advance(self, x, y):
        dt = self.dt0 * self.speed
        u1, v1 = self.vel(x, y)
        with np.errstate(all="ignore"):
            sp = np.hypot(u1, v1)
            h = dt * np.minimum(1.0, self.maxstep / np.maximum(sp * dt, 1e-300))   # cap the step length
        u2, v2 = self.vel(x + 0.5 * h * u1, y + 0.5 * h * v1)
        with np.errstate(all="ignore"):
            return x + h * u2, y + h * v2

    def step(self):
        if not self.els:
            return
        if self.show_particles and self.n:
            nx, ny = self._advance(self.pos[:, 0], self.pos[:, 1])
            self.age += 1
            dead = ~self.valid(nx, ny) | (self.age > self.life)
            k = int(dead.sum())
            if k:
                new = self._random_valid(k)
                nx[dead], ny[dead] = new[:, 0], new[:, 1]
                self.age[dead] = 0
                self.life[dead] = self.rng.integers(180, 320, k)
            self.pos = np.column_stack([nx, ny])
            self.hist[1:] = self.hist[:-1]
            self.hist[0] = self.pos
            if k:
                self.hist[:, dead] = self.pos[dead]
        if self.show_dye and len(self.inj):
            D = self.dye
            flat = D.reshape(-1, 2)                               # a view of D
            ok = np.isfinite(flat[:, 0])
            if ok.any():
                nx, ny = self._advance(flat[ok, 0], flat[ok, 1])
                bad = ~self.valid(nx, ny)
                nx[bad] = ny[bad] = np.nan
                flat[ok, 0], flat[ok, 1] = nx, ny
            D[:, 1:] = D[:, :-1]
            fresh = self.inj.copy()
            fresh[~self.valid(fresh[:, 0], fresh[:, 1])] = np.nan
            D[:, 0] = fresh

    # ----------------------------------------------------------- what to draw
    def trail_chunks(self):
        """Tracer tails as [(x, y, alpha)] -- one NaN-separated polyline set per age band, fading with age."""
        h = self.hist
        K = h.shape[0] - 1
        if K < 1 or h.shape[1] == 0:
            return []
        c = min(self.TAIL_CHUNKS, K)
        edges = np.linspace(0, K, c + 1).round().astype(int)
        out = []
        for j in range(c):
            lo, hi = edges[j], edges[j + 1]
            if hi <= lo:
                continue
            seg = h[lo:hi + 1]                                    # rows lo..hi, shape (rows, N, 2)
            x = np.full((seg.shape[1], seg.shape[0] + 1), np.nan)
            y = np.full_like(x, np.nan)
            x[:, :-1], y[:, :-1] = seg[:, :, 0].T, seg[:, :, 1].T
            out.append((x.ravel(), y.ravel(), 0.8 * (1.0 - j / c) ** 1.3))
        return out

    def dye_polylines(self):
        """Dye filaments as (list of (n, 2) polylines, RGBA array): each filament is cut into age bands
        that fade towards the old (downstream) end."""
        D = self.dye
        I, M = D.shape[0], D.shape[1]
        if I == 0:
            return [], np.empty((0, 4))
        c = self.DYE_CHUNKS
        edges = np.linspace(0, M - 1, c + 1).round().astype(int)
        polys, cols = [], []
        for i in range(I):
            rgb = to_rgba(DYE_COLOURS[i % len(DYE_COLOURS)])[:3]
            for j in range(c):
                P = D[i, edges[j]:edges[j + 1] + 1]
                if np.isfinite(P[:, 0]).sum() < 2:
                    continue
                polys.append(P)
                cols.append((*rgb, 0.05 + 0.95 * (1.0 - j / c) ** 0.9))
        return polys, np.array(cols, float).reshape(-1, 4)


# --------------------------------------------------------------------------
#  Scenario files (JSON)
# --------------------------------------------------------------------------
SCENARIO_FORMAT = "potential-flow-lab"
SCENARIO_VERSION = 1
BG_CHOICES = ("None", "Speed |V|", "Pressure coefficient Cp")
MAX_ELEMENTS = 500


class ScenarioError(ValueError):
    """The scenario file is not valid."""


def _num(v, what, lo=-1e6, hi=1e6):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ScenarioError(f"{what} must be a number (found {v!r})")
    v = float(v)
    if not math.isfinite(v) or not lo <= v <= hi:
        raise ScenarioError(f"{what} must be a finite number between {lo:g} and {hi:g} (found {v!r})")
    return v


def _flag(d, key, where):
    if key not in d:
        return None
    if not isinstance(d[key], bool):
        raise ScenarioError(f"{where}: '{key}' must be true or false")
    return d[key]


def _section(data, key):
    sec = data.get(key)
    if sec is None:
        return {}
    if not isinstance(sec, dict):
        raise ScenarioError(f"'{key}' must be an object")
    return sec


def parse_scenario(data):
    """Validate a decoded JSON scenario and return clean values.

    Returns dict(elements=[Element], display={...}, view=None|((x0,x1),(y0,y1)), animation={...});
    settings that are not in the file are simply absent, so loading keeps the current value.
    Raises ScenarioError with a readable message for anything wrong.
    """
    if not isinstance(data, dict) or data.get("format") != SCENARIO_FORMAT:
        raise ScenarioError("this is not a Potential Flow Lab scenario file")
    ver = data.get("version", 1)
    if isinstance(ver, bool) or not isinstance(ver, int) or not 1 <= ver <= SCENARIO_VERSION:
        raise ScenarioError(f"unsupported scenario version {ver!r} (this program reads version "
                            f"{SCENARIO_VERSION})")
    raw = data.get("elements")
    if not isinstance(raw, list):
        raise ScenarioError("'elements' must be a list")
    if len(raw) > MAX_ELEMENTS:
        raise ScenarioError(f"too many elements ({len(raw)}; the limit is {MAX_ELEMENTS})")
    els = []
    for i, d in enumerate(raw, 1):
        w = f"element {i}"
        if not isinstance(d, dict):
            raise ScenarioError(f"{w} must be an object")
        kind = d.get("kind")
        if kind not in KIND_NAMES:
            raise ScenarioError(f"{w}: unknown kind {kind!r} (use one of: {', '.join(KIND_NAMES)})")
        e = Element(kind, _num(d.get("strength", DEFAULT_STRENGTH[kind]), f"{w}: strength"),
                    _num(d.get("x", 0.0), f"{w}: x"), _num(d.get("y", 0.0), f"{w}: y"),
                    _num(d.get("angle", 0.0), f"{w}: angle"))
        if kind == "corner":
            e.n = _num(d.get("n", 2.0), f"{w}: n", 0.5, 10.0)
        els.append(e)

    disp, out_d = _section(data, "display"), {}
    for key in ("streamlines", "potential_lines", "dividing_streamline", "shade_bodies", "arrows",
                "equal_spacing"):
        f = _flag(disp, key, "display")
        if f is not None:
            out_d[key] = f
    if "background" in disp:
        if disp["background"] not in BG_CHOICES:
            raise ScenarioError(f"display: 'background' must be one of {', '.join(BG_CHOICES)}")
        out_d["background"] = disp["background"]
    for key in ("n_streamlines", "n_potential_lines"):
        if key in disp:
            out_d[key] = int(round(_num(disp[key], f"display: {key}", 5, 80)))
    if "view_half_width" in disp:
        out_d["view_half_width"] = _num(disp["view_half_width"], "display: view_half_width", 1, 30)
    view = None
    if disp.get("view") is not None:
        v = disp["view"]
        if not (isinstance(v, list) and len(v) == 2 and all(isinstance(r, list) and len(r) == 2 for r in v)):
            raise ScenarioError("display: 'view' must look like [[x_min, x_max], [y_min, y_max]]")
        (x0, x1), (y0, y1) = ([_num(a, "display: view", -1e5, 1e5) for a in r] for r in v)
        if not (x1 > x0 and y1 > y0):
            raise ScenarioError("display: 'view' needs x_min < x_max and y_min < y_max")
        view = ((x0, x1), (y0, y1))

    an, out_a = _section(data, "animation"), {}
    if "mode" in an:
        if an["mode"] not in ANIM_MODES:
            raise ScenarioError(f"animation: 'mode' must be one of {', '.join(ANIM_MODES)}")
        out_a["mode"] = an["mode"]
    if "speed" in an:
        out_a["speed"] = _num(an["speed"], "animation: speed", 0.25, 4)
    for key, lo, hi in (("n_particles", 50, 1500), ("trail", 0, 25), ("rake_n", 1, 25)):
        if key in an:
            out_a[key] = int(round(_num(an[key], f"animation: {key}", lo, hi)))
    f = _flag(an, "rake", "animation")
    if f is not None:
        out_a["rake"] = f
    if "dye_points" in an:
        pts = an["dye_points"]
        if not isinstance(pts, list) or len(pts) > 60 or not all(isinstance(p, list) and len(p) == 2 for p in pts):
            raise ScenarioError("animation: 'dye_points' must be a list of up to 60 [x, y] pairs")
        out_a["dye_points"] = [(_num(p[0], "animation: dye point x"), _num(p[1], "animation: dye point y"))
                               for p in pts]
    return dict(elements=els, display=out_d, view=view, animation=out_a)


def scenario_dict(elements, display, animation, title=""):
    """Plain-dict form of a scenario, ready for json.dump."""
    els = []
    for e in elements:
        d = {"kind": e.kind, "strength": e.strength}
        if e.has_position:
            d["x"], d["y"] = e.x, e.y
        if e.kind in ANGLE_LABEL:
            d["angle"] = e.angle
        if e.kind == "corner":
            d["n"] = e.n
        els.append(d)
    out = {"format": SCENARIO_FORMAT, "version": SCENARIO_VERSION}
    if title:
        out["title"] = title
    out.update({"elements": els, "display": display, "animation": animation})
    return out


# --------------------------------------------------------------------------
#  Application
# --------------------------------------------------------------------------
class BodyWindow:
    """Separate window: surface Cp, circulation, lift and drag of the closed body in the plot."""

    def __init__(self, app):
        self.app = app
        self.info = None
        self.top = tk.Toplevel(app.root)
        self.top.title("Body analysis – surface pressure, circulation, lift")
        self.top.geometry("780x640")
        self.fig = Figure(figsize=(7.4, 4.8), dpi=100, constrained_layout=True)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.top)
        bar = ttk.Frame(self.top)
        bar.pack(side="bottom", fill="x")
        ttk.Button(bar, text="Export Cp (CSV)", command=self.export).pack(side="right", padx=8, pady=4)
        self.txt = tk.StringVar()
        ttk.Label(bar, textvariable=self.txt, justify="left", font=("TkFixedFont", 9),
                  padding=(8, 6)).pack(side="left", fill="x", expand=True)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.top.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        self.app.body_win = None
        self.top.destroy()

    def export(self):
        if self.info is None:
            return
        path = filedialog.asksaveasfilename(parent=self.top, defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        i = self.info
        np.savetxt(path, np.column_stack([i["xhat"], i["upper"].astype(int), i["cp"]]), delimiter=",",
                   header="x_over_c,upper_surface(1=upper 0=lower),Cp", comments="")

    def show(self, info, theory, msg):
        ax = self.ax
        ax.clear()
        self.info = info
        ax.grid(True, ls=":", alpha=0.4)
        if info is None:
            ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", fontsize=10,
                    color="#555", wrap=True)
            ax.set_xticks([])
            ax.set_yticks([])
            self.txt.set("")
            self.canvas.draw_idle()
            return
        U, c, g = info["U"], info["chord"], info["gamma"]
        up = info["upper"]
        for mask, col, lab in ((up, "#1f6fd0", "upper surface (left of the stream)"),
                               (~up, "#d9382a", "lower surface")):
            if mask.any():
                i = np.argsort(info["xhat"][mask])
                ax.plot(info["xhat"][mask][i], info["cp"][mask][i], ".-", color=col, ms=3, lw=1.2, label=lab)
        if theory is not None:
            R, G = theory
            th = np.linspace(-math.pi, math.pi, 721)
            ax.plot(0.5 * (1.0 + np.cos(th)), 1.0 - (-2.0 * np.sin(th) + G / (2 * math.pi * R * U)) ** 2,
                    "k--", lw=1.4, label="exact, circular cylinder")
        ax.axhline(0.0, color="0.5", lw=0.8)
        ax.invert_yaxis()                                  # suction (negative Cp) up, as in aerodynamics
        ax.set_xlabel("x / c    (along the free stream; 0 = leading edge)")
        ax.set_ylabel("Cp = 1 − V² / U∞²")
        ax.legend(loc="best", fontsize=8, framealpha=0.9)
        self.txt.set(
            f"U∞ = {U:g}   chord c = {c:.4g}   (analysing the largest of {info['n_bodies']} closed bod"
            f"{'y' if info['n_bodies'] == 1 else 'ies'})\n"
            f"Circulation  Γ = ∮V·dl = {g:+.4f}     Kutta–Joukowski:  L'/ρ = −U∞Γ = {-U * g:+.4f}"
            f"    Cl = −2Γ/(U∞c) = {info['cl_kj']:+.4f}\n"
            f"Pressure integration:  Cl = {info['cl']:+.4f}    Cd = {info['cd']:+.4f}"
            f"    (d'Alembert: Cd = 0;  Cl, Cd are L', D' / (½ρU∞²c))")
        self.canvas.draw_idle()


class PotentialFlowApp:
    N_FULL = 220
    N_FAST = 110

    def __init__(self, root):
        self.root = root
        root.title("Potential Flow Lab – superposition of 2-D potential flows")
        root.geometry("1400x880")
        root.minsize(1100, 700)

        self.elements = []
        self.sel = None
        self.drag_idx = None
        self.cbar = None
        self.L_ref = 5.0
        self.view = ((-5.0, 5.0), (-5.0, 5.0))
        self._busy = False
        self._pending = False
        self._ready = False
        self._last_drag_draw = 0.0
        self.body_win = None
        self.anim = FlowAnimator()
        self._bg = None                      # blit background (captured after every full draw)
        self._art_dots = self._art_dye = None
        self._art_trail = []                 # list of Line2D (fading tail pieces)
        self._anim_job = None
        self._anim_bodies = []
        self._last_dir = None
        self._gesture = False                # a toolbar zoom/pan drag is in progress
        self._mpan = None                    # middle-button pan: (pixel x, pixel y, view at start)
        self._scroll_job = None              # debounce timer for wheel zoom
        self._undo, self._redo = [], []      # (label, snapshot of the element list)
        self._drag_snap = None

        self._build_ui()
        self._ready = True
        self.load_preset("Rankine half-body  (uniform + source)")
        self._undo.clear()                   # Ctrl+Z must not undo the start-up preset
        self._redo.clear()
        self._update_undo_menu()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        menubar = tk.Menu(self.root)
        fm = tk.Menu(menubar, tearoff=0)
        fm.add_command(label="Save scenario…", accelerator="Ctrl+S", command=self.save_scenario)
        fm.add_command(label="Load scenario…", accelerator="Ctrl+O", command=self.load_scenario)
        fm.add_separator()
        fm.add_command(label="Quit", command=self.root.destroy)
        menubar.add_cascade(label="File", menu=fm)
        self._edit_menu = em = tk.Menu(menubar, tearoff=0)
        em.add_command(label="Undo", accelerator="Ctrl+Z", command=self.undo)
        em.add_command(label="Redo", accelerator="Ctrl+Y", command=self.redo)
        menubar.add_cascade(label="Edit", menu=em)
        self.root.config(menu=menubar)
        self.root.bind("<Control-s>", lambda e: self.save_scenario())
        self.root.bind("<Control-o>", lambda e: self.load_scenario())
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.bind("<Control-y>", lambda e: self.redo())
        self.root.bind("<Control-Z>", lambda e: self.redo())          # Ctrl+Shift+Z

        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main, padding=(8, 8, 4, 8))
        left.pack(side="left", fill="y")
        right = ttk.Frame(main)
        right.pack(side="left", fill="both", expand=True)

        # ---- presets
        pf = ttk.LabelFrame(left, text="Presets", padding=6)
        pf.pack(fill="x")
        self.v_preset = tk.StringVar()
        cb = ttk.Combobox(pf, textvariable=self.v_preset, values=list(PRESETS), state="readonly", width=42)
        cb.grid(row=0, column=0, sticky="we")
        cb.bind("<<ComboboxSelected>>", lambda e: self.load_preset(self.v_preset.get()))
        ttk.Button(pf, text="?", width=3, command=self.show_help).grid(row=0, column=1, padx=(4, 0))
        self.lbl_preset = ttk.Label(pf, text="", wraplength=340, justify="left", foreground="#444")
        self.lbl_preset.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        sl = ttk.Frame(pf)
        sl.grid(row=2, column=0, columnspan=2, sticky="we", pady=(6, 0))
        ttk.Button(sl, text="Save scenario…", command=self.save_scenario).pack(side="left", expand=True, fill="x")
        ttk.Button(sl, text="Load scenario…", command=self.load_scenario).pack(side="left", expand=True,
                                                                              fill="x", padx=(3, 0))
        pf.columnconfigure(0, weight=1)

        nb = ttk.Notebook(left)
        nb.pack(fill="both", expand=True, pady=(8, 0))
        tab_el = ttk.Frame(nb, padding=6)
        tab_dp = ttk.Frame(nb, padding=6)
        nb.add(tab_el, text="Elements")
        nb.add(tab_dp, text="Display")

        # ---- element form
        form = ttk.LabelFrame(tab_el, text="Element", padding=6)
        form.pack(fill="x")
        self.v_kind = tk.StringVar(value=KIND_NAMES["source"])
        self.v_strength = tk.StringVar(value="5")
        self.v_x = tk.StringVar(value="0")
        self.v_y = tk.StringVar(value="0")
        self.v_angle = tk.StringVar(value="0")
        self.v_n = tk.StringVar(value="2")

        ttk.Label(form, text="Type").grid(row=0, column=0, sticky="w")
        self.cb_kind = ttk.Combobox(form, textvariable=self.v_kind, values=list(KIND_NAMES.values()),
                                    state="readonly", width=18)
        self.cb_kind.grid(row=0, column=1, sticky="we", pady=2)
        self.cb_kind.bind("<<ComboboxSelected>>", self.on_kind_changed)

        self.lbl_strength = ttk.Label(form, text="")
        self.lbl_strength.grid(row=1, column=0, sticky="w")
        self.sp_strength = self._spin(form, self.v_strength, 0.5, 1)
        ttk.Label(form, text="Position x").grid(row=2, column=0, sticky="w")
        self.sp_x = self._spin(form, self.v_x, 0.25, 2)
        ttk.Label(form, text="Position y").grid(row=3, column=0, sticky="w")
        self.sp_y = self._spin(form, self.v_y, 0.25, 3)
        self.lbl_angle = ttk.Label(form, text="Angle (°)")
        self.lbl_angle.grid(row=4, column=0, sticky="w")
        self.sp_angle = self._spin(form, self.v_angle, 15, 4)
        self.lbl_n = ttk.Label(form, text="Exponent n")
        self.lbl_n.grid(row=5, column=0, sticky="w")
        self.sp_n = self._spin(form, self.v_n, 0.5, 5, lo=0.5, hi=10)
        form.columnconfigure(1, weight=1)

        br = ttk.Frame(tab_el)
        br.pack(fill="x", pady=(6, 0))
        ttk.Button(br, text="Add new", command=self.add_element).pack(side="left", expand=True, fill="x")
        ttk.Button(br, text="Apply to selected", command=self.apply_selected).pack(side="left", expand=True, fill="x", padx=3)
        br2 = ttk.Frame(tab_el)
        br2.pack(fill="x", pady=(3, 0))
        ttk.Button(br2, text="Deselect", command=self.deselect).pack(side="left", expand=True, fill="x")
        ttk.Button(br2, text="Delete selected", command=self.delete_selected).pack(side="left", expand=True, fill="x", padx=3)
        ttk.Button(br2, text="Clear all", command=self.clear_all).pack(side="left", expand=True, fill="x")

        self.v_place = tk.BooleanVar(value=True)
        self.v_snap = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab_el, text="Click on the plot to place a new element", variable=self.v_place).pack(anchor="w", pady=(8, 0))
        ttk.Checkbutton(tab_el, text="Snap positions to a grid", variable=self.v_snap).pack(anchor="w")
        self.lbl_mode = ttk.Label(tab_el, text="", foreground="#0a5", wraplength=340, justify="left")
        self.lbl_mode.pack(anchor="w", pady=(6, 2))

        tf = ttk.Frame(tab_el)
        tf.pack(fill="both", expand=True)
        cols = ("n", "type", "strength", "x", "y", "angle", "expo")
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", height=10, selectmode="browse")
        for c, t, w in (("n", "#", 28), ("type", "Type", 92), ("strength", "Strength", 62),
                        ("x", "x", 46), ("y", "y", 46), ("angle", "Angle°", 48), ("expo", "n", 40)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center" if c != "type" else "w", stretch=(c == "type"))
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self.on_tree_select)
        self.tree.bind("<Delete>", lambda e: self.delete_selected())

        # ---- display tab
        self.v_psi = tk.BooleanVar(value=True)
        self.v_phi = tk.BooleanVar(value=True)
        self.v_div = tk.BooleanVar(value=True)
        self.v_shade = tk.BooleanVar(value=True)
        self.v_arrows = tk.BooleanVar(value=True)
        self.v_sq = tk.BooleanVar(value=False)
        self.v_bg = tk.StringVar(value="None")
        self.v_npsi = tk.IntVar(value=25)
        self.v_nphi = tk.IntVar(value=25)
        self.v_L = tk.DoubleVar(value=5.0)

        def chk(text, var):
            ttk.Checkbutton(tab_dp, text=text, variable=var, command=self.schedule_redraw).pack(anchor="w", pady=1)

        chk("Streamlines  ψ = const  (blue)", self.v_psi)
        self._scale(tab_dp, "Number of streamlines", self.v_npsi, 5, 80)
        chk("Potential lines  φ = const  (red, dashed)", self.v_phi)
        self._scale(tab_dp, "Number of potential lines", self.v_nphi, 5, 80)
        chk("Equal spacing Δφ = Δψ  (flow net of 'squares')", self.v_sq)
        ttk.Separator(tab_dp).pack(fill="x", pady=6)
        chk("Dividing streamline + stagnation points", self.v_div)
        chk("Shade closed bodies (hide flow inside)", self.v_shade)
        chk("Direction arrows", self.v_arrows)
        ttk.Label(tab_dp, text="Background colour").pack(anchor="w", pady=(8, 0))
        bgc = ttk.Combobox(tab_dp, textvariable=self.v_bg, state="readonly",
                           values=["None", "Speed |V|", "Pressure coefficient Cp"])
        bgc.pack(fill="x")
        bgc.bind("<<ComboboxSelected>>", lambda e: self.schedule_redraw())
        ttk.Separator(tab_dp).pack(fill="x", pady=6)
        ttk.Label(tab_dp, text="View half-width L").pack(anchor="w")
        tk.Scale(tab_dp, from_=1, to=30, resolution=0.5, orient="horizontal", variable=self.v_L,
                 command=lambda s: self.on_L_changed()).pack(fill="x")
        ttk.Button(tab_dp, text="Reset view", command=self.reset_view).pack(fill="x", pady=(4, 0))
        ttk.Separator(tab_dp).pack(fill="x", pady=6)
        ttk.Button(tab_dp, text="Body analysis…  (Cp, circulation, lift, drag)",
                   command=self.open_body_window).pack(fill="x")

        # ---- animate tab
        tab_an = ttk.Frame(nb, padding=6)
        nb.add(tab_an, text="Animate")
        self.v_anim = tk.StringVar(value="Off")
        self.v_play = tk.BooleanVar(value=True)
        self.v_aspeed = tk.DoubleVar(value=1.0)
        self.v_apart = tk.IntVar(value=400)
        self.v_atrail = tk.IntVar(value=6)
        self.v_rake = tk.BooleanVar(value=True)
        self.v_rake_n = tk.IntVar(value=9)

        ttk.Label(tab_an, text="Show").pack(anchor="w")
        for mode in ANIM_MODES:
            ttk.Radiobutton(tab_an, text=mode, value=mode, variable=self.v_anim,
                            command=self.on_anim_mode).pack(anchor="w", pady=1)
        prow = ttk.Frame(tab_an)
        prow.pack(fill="x", pady=(6, 0))
        self.btn_play = ttk.Button(prow, text="Pause", command=self.toggle_play)
        self.btn_play.pack(side="left", expand=True, fill="x")
        ttk.Button(prow, text="Restart", command=self.anim_restart).pack(side="left", expand=True, fill="x",
                                                                         padx=(3, 0))
        ttk.Separator(tab_an).pack(fill="x", pady=6)

        def ascale(text, var, lo, hi, res=1):
            ttk.Label(tab_an, text=text).pack(anchor="w")
            tk.Scale(tab_an, from_=lo, to=hi, resolution=res, orient="horizontal", variable=var,
                     command=lambda s: self.anim_params_changed()).pack(fill="x")

        ascale("Speed  (× real-time scale)", self.v_aspeed, 0.25, 4.0, 0.05)
        ascale("Number of tracer particles", self.v_apart, 50, 1500, 10)
        ascale("Tail length (frames, 0 = dots only)", self.v_atrail, 0, 25)
        ttk.Separator(tab_an).pack(fill="x", pady=6)
        ttk.Checkbutton(tab_an, text="Dye rake on the upstream side", variable=self.v_rake,
                        command=self.anim_params_changed).pack(anchor="w")
        ascale("Dye points in the rake", self.v_rake_n, 1, 25)
        ttk.Button(tab_an, text="Clear dye points added by right-click",
                   command=self.anim_clear_dye_points).pack(fill="x", pady=(2, 0))
        ttk.Label(tab_an, text="Right-click on the plot to release dye from that point.",
                  foreground="#444", wraplength=330, justify="left").pack(anchor="w", pady=(6, 0))

        # ---- plot
        self.fig = Figure(figsize=(8, 7), dpi=100, constrained_layout=True)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        tb_frame = ttk.Frame(right)
        tb_frame.pack(side="top", fill="x")
        self.toolbar = NavigationToolbar2Tk(self.canvas, tb_frame)
        self.toolbar.update()
        self.status = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.status, anchor="w", padding=(6, 2),
                  font=("TkFixedFont", 9)).pack(side="bottom", fill="x")

        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.canvas.mpl_connect("button_release_event", self.on_release)
        self.canvas.mpl_connect("draw_event", self.on_draw)
        self.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.canvas.mpl_connect("draw_event", self._anim_on_draw)

        self.update_form_state()

    def _spin(self, parent, var, inc, row, lo=-1000, hi=1000):
        sp = ttk.Spinbox(parent, textvariable=var, from_=lo, to=hi, increment=inc, width=10,
                         command=self.apply_selected_quiet)
        sp.grid(row=row, column=1, sticky="we", pady=2)
        sp.bind("<Return>", lambda e: self.apply_selected_quiet())
        return sp

    def _scale(self, parent, text, var, lo, hi):
        ttk.Label(parent, text=text).pack(anchor="w")
        tk.Scale(parent, from_=lo, to=hi, resolution=1, orient="horizontal", variable=var,
                 command=lambda s: self.schedule_redraw()).pack(fill="x")

    def show_help(self):
        messagebox.showinfo("How to use Potential Flow Lab", HELP_TEXT)

    # ----------------------------------------------------- form handling
    def kind_key(self):
        return NAME_TO_KIND[self.v_kind.get()]

    def update_form_state(self):
        k = self.kind_key()
        self.lbl_strength.config(text=STRENGTH_LABEL[k])
        pos = "normal" if k != "uniform" else "disabled"
        self.sp_x.config(state=pos)
        self.sp_y.config(state=pos)
        ang = k in ANGLE_LABEL
        self.lbl_angle.config(text=ANGLE_LABEL.get(k, "Angle (n/a)"))
        self.sp_angle.config(state="normal" if ang else "disabled")
        self.lbl_n.config(text="Exponent n  (wedge = π/n)" if k == "corner" else "Exponent n (n/a)")
        self.sp_n.config(state="normal" if k == "corner" else "disabled")

    def on_kind_changed(self, _evt=None):
        self.update_form_state()
        if self.sel is None:
            self.v_strength.set(f"{DEFAULT_STRENGTH[self.kind_key()]:g}")
            self.v_angle.set("0")
            self.v_n.set("2")

    def read_form(self):
        try:
            e = Element(self.kind_key(), float(self.v_strength.get()), float(self.v_x.get()),
                        float(self.v_y.get()), float(self.v_angle.get()),
                        float(Fraction(self.v_n.get().strip())))
        except (ValueError, ZeroDivisionError):
            self.status.set("Please enter plain numbers in the element fields (n may be a fraction, e.g. 2/3).")
            return None
        if not all(math.isfinite(val) for val in (e.strength, e.x, e.y, e.angle, e.n)):
            self.status.set("Values must be finite numbers.")
            return None
        if e.kind == "corner" and not 0.5 <= e.n <= 10:
            self.status.set("Exponent n must lie between 0.5 (360° region) and 10 (18° corner).")
            return None
        return e

    def write_form(self, e):
        self.v_kind.set(KIND_NAMES[e.kind])
        self.v_strength.set(f"{e.strength:g}")
        self.v_x.set(f"{e.x:g}")
        self.v_y.set(f"{e.y:g}")
        self.v_angle.set(f"{e.angle:g}")
        self.v_n.set(fmt_n(e.n))
        self.update_form_state()

    def add_element(self, at=None):
        e = self.read_form()
        if e is None:
            return
        if at is not None:
            e.x, e.y = at
        self._push_undo("add element")
        self.elements.append(e)
        self.refresh_tree(select=len(self.elements) - 1)
        self.redraw()
        if at is not None:
            self.status.set(f"Added {KIND_NAMES[e.kind]} at ({e.x:g}, {e.y:g}).  Ctrl+Z to undo.")

    def apply_selected(self):
        if self.sel is None:
            self.status.set("No element selected – use 'Add new' or click a row / marker first.")
            return
        e = self.read_form()
        if e is None:
            return
        if e != self.elements[self.sel]:
            self._push_undo("edit element")
        self.elements[self.sel] = e
        self.refresh_tree(select=self.sel)
        self.redraw()

    def apply_selected_quiet(self):
        if self.sel is not None:
            self.root.after_idle(self.apply_selected)

    def deselect(self):
        self.refresh_tree(select=None)
        self.redraw()

    def delete_selected(self):
        if self.sel is None:
            return
        self._push_undo("delete element")
        del self.elements[self.sel]
        self.refresh_tree(select=None)
        self.redraw()

    def clear_all(self):
        if self.elements:
            self._push_undo("clear all")
        self.elements.clear()
        self.refresh_tree(select=None)
        self.redraw()

    def refresh_tree(self, select=None):
        self.tree.delete(*self.tree.get_children())
        for i, e in enumerate(self.elements):
            pos = e.has_position
            ang = e.kind in ANGLE_LABEL
            self.tree.insert("", "end", iid=str(i), values=(
                i + 1, KIND_NAMES[e.kind], f"{e.strength:g}",
                f"{e.x:.2f}" if pos else "–", f"{e.y:.2f}" if pos else "–",
                f"{e.angle:g}" if ang else "–",
                fmt_n(e.n) if e.kind == "corner" else "–"))
        if select is not None and 0 <= select < len(self.elements):
            self.sel = select
            self.tree.selection_set(str(select))
            self.tree.see(str(select))
        else:
            self.sel = None
            self.tree.selection_remove(*self.tree.selection())
        self.update_mode_label()

    def update_mode_label(self):
        if self.sel is None:
            self.lbl_mode.config(text="Nothing selected: 'Add new' (or a click on the plot) creates the element above.")
        else:
            e = self.elements[self.sel]
            self.lbl_mode.config(text=f"Editing #{self.sel + 1} ({KIND_NAMES[e.kind]}): "
                                      "change a value and press Enter / use the arrows.")

    def on_tree_select(self, _evt=None):
        sel = self.tree.selection()
        if not sel:
            return
        i = int(sel[0])
        if i >= len(self.elements):
            return
        changed = i != self.sel
        self.sel = i
        self.write_form(self.elements[i])
        self.update_mode_label()
        if changed:
            self.schedule_redraw()

    # --------------------------------------------------------- presets/view
    def load_preset(self, name):
        L, desc, els = PRESETS[name]
        self.v_preset.set(name)
        self.lbl_preset.config(text=desc)
        self._push_undo("load preset")
        self.elements = [Element(e.kind, e.strength, e.x, e.y, e.angle, e.n) for e in els]
        self.v_L.set(L)
        self.L_ref = float(L)
        self.view = ((-L, L), (-L, L))
        self.toolbar.update()
        self.refresh_tree(select=None)
        self.redraw()

    def on_L_changed(self):
        if not self._ready:
            return
        L = float(self.v_L.get())
        self.L_ref = L
        self.view = ((-L, L), (-L, L))
        self.toolbar.update()
        self.schedule_redraw()

    def reset_view(self):
        self.on_L_changed()

    def schedule_redraw(self):
        if not self._ready or self._pending:
            return
        self._pending = True
        self.root.after(25, self._deferred_redraw)

    def _deferred_redraw(self):
        self._pending = False
        self.redraw()

    def on_draw(self, _evt):
        """The toolbar (zoom, pan, back, forward, home) may have changed the axes limits: adopt them and
        recompute.  Never in the middle of a drag -- the stale view would make the plot jump back."""
        if self._busy or self._pending or self.drag_idx is not None or self._mpan is not None:
            return
        if self._gesture:
            if self.toolbar_active():
                return
            self._gesture = False
        self._adopt_axes_limits()

    @staticmethod
    def _square_view(xl, yl):
        """Square view with the same centre that contains the given limits, so the plot box keeps its
        shape (equal aspect) however the user zooms."""
        cx, cy = 0.5 * (xl[0] + xl[1]), 0.5 * (yl[0] + yl[1])
        half = min(max(0.5 * max(abs(xl[1] - xl[0]), abs(yl[1] - yl[0])), 1e-4), 1e4)
        return ((cx - half, cx + half), (cy - half, cy + half))

    def _adopt_axes_limits(self):
        xl = tuple(float(v) for v in self.ax.get_xlim())
        yl = tuple(float(v) for v in self.ax.get_ylim())
        (a0, a1), (b0, b1) = self.view
        tol = 1e-9 * max(1.0, abs(a1 - a0), abs(b1 - b0))
        if np.allclose(xl, (a0, a1), rtol=0, atol=tol) and np.allclose(yl, (b0, b1), rtol=0, atol=tol):
            return False
        self.view = self._square_view(xl, yl)
        self.schedule_redraw()
        return True

    def _after_gesture(self):
        self._gesture = False
        self._adopt_axes_limits()

    def _remember_home(self):
        """Make sure the toolbar's Home button returns to the view we had before wheel zoom / middle pan."""
        try:
            if self.toolbar._nav_stack() is None:
                self.toolbar.push_current()
        except Exception:
            pass

    def on_scroll(self, ev):
        """Mouse wheel: zoom about the cursor."""
        if ev.inaxes is not self.ax or ev.xdata is None or self._gesture or self._mpan is not None:
            return
        f = 0.8 if ev.button == "up" else 1.25
        (a0, a1), (b0, b1) = self.view
        x, y = ev.xdata, ev.ydata
        new = ((x - (x - a0) * f, x + (a1 - x) * f), (y - (y - b0) * f, y + (b1 - y) * f))
        if not 1e-4 <= 0.5 * (new[0][1] - new[0][0]) <= 1e4:
            return
        self._remember_home()
        self.view = new
        self.ax.set_xlim(*new[0])
        self.ax.set_ylim(*new[1])
        self.canvas.draw_idle()            # instant (stretched) preview ...
        if self._scroll_job is not None:   # ... and the exact recomputation once the wheel stops
            self.root.after_cancel(self._scroll_job)
        self._scroll_job = self.root.after(90, self._scroll_done)

    def _scroll_done(self):
        self._scroll_job = None
        self.schedule_redraw()

    # ------------------------------------------------------------ mouse
    def toolbar_active(self):
        m = getattr(self.toolbar, "mode", "")
        m = getattr(m, "value", m)
        return bool(str(m))

    def snap_step(self):
        (a0, a1), _ = self.view
        return nice_step(abs(a1 - a0) / 40.0) or 0.25

    def snap(self, val):
        if self.v_snap.get():
            st = self.snap_step()
            return round(val / st) * st
        return round(val, 3)

    def pick(self, ev):
        best, bd = None, 14.0
        for i, e in enumerate(self.elements):
            if not e.has_position:
                continue
            px, py = self.ax.transData.transform((e.x, e.y))
            d = math.hypot(px - ev.x, py - ev.y)
            if d < bd:
                best, bd = i, d
        return best

    def on_press(self, ev):
        if self.toolbar_active() and ev.inaxes is self.ax:
            self._gesture = True
        if (ev.button == 2 and ev.inaxes is self.ax and not self.toolbar_active() and ev.x is not None
                and self.drag_idx is None):
            self._mpan = (ev.x, ev.y, self.view)             # middle button: pan
            self._remember_home()
            return
        if ev.button == 3 and ev.inaxes is self.ax and ev.xdata is not None and not self.toolbar_active():
            self.anim_add_dye_point(ev.xdata, ev.ydata)
            return
        if ev.inaxes is not self.ax or ev.button != 1 or self.toolbar_active() or ev.xdata is None:
            return
        idx = self.pick(ev)
        if idx is not None:
            self.drag_idx = idx
            self._drag_snap = self._copy_elements()
            self.refresh_tree(select=idx)
            self.write_form(self.elements[idx])
            self.redraw(fast=True)
            return
        if self.v_place.get():
            if self.kind_key() == "uniform":
                self.status.set("A uniform flow has no position – press 'Add new' instead.")
                return
            self.add_element(at=(self.snap(ev.xdata), self.snap(ev.ydata)))

    def on_motion(self, ev):
        if self._mpan is not None:
            if ev.x is not None:
                x0p, y0p, ((a0, a1), (b0, b1)) = self._mpan
                dx = -(ev.x - x0p) * (a1 - a0) / self.ax.bbox.width
                dy = -(ev.y - y0p) * (b1 - b0) / self.ax.bbox.height
                self.ax.set_xlim(a0 + dx, a1 + dx)
                self.ax.set_ylim(b0 + dy, b1 + dy)
                self.canvas.draw_idle()
            return
        if self.drag_idx is not None:
            if ev.inaxes is self.ax and ev.xdata is not None and time.time() - self._last_drag_draw > 0.04:
                e = self.elements[self.drag_idx]
                e.x, e.y = self.snap(ev.xdata), self.snap(ev.ydata)
                self.v_x.set(f"{e.x:g}")
                self.v_y.set(f"{e.y:g}")
                self.redraw(fast=True)
                self._last_drag_draw = time.time()
            return
        if ev.inaxes is self.ax and ev.xdata is not None and self.elements:
            psi, _phi, u, v = evaluate(self.elements, np.array([ev.xdata]), np.array([ev.ydata]))
            sp = math.hypot(u[0], v[0])
            if np.isfinite(sp):
                self.status.set(f"x = {ev.xdata:7.3f}   y = {ev.ydata:7.3f}   |   u = {u[0]:8.3f}   "
                                f"v = {v[0]:8.3f}   |V| = {sp:8.3f}   |   ψ = {psi[0]:8.3f}")

    def on_release(self, ev):
        if self._mpan is not None and ev.button == 2:
            self._mpan = None
            self.view = (tuple(float(v) for v in self.ax.get_xlim()), tuple(float(v) for v in self.ax.get_ylim()))
            self.schedule_redraw()
            return
        if self._gesture:
            self.root.after(30, self._after_gesture)         # after the toolbar has finished the gesture
        if self.drag_idx is None:
            return
        i = self.drag_idx
        self.drag_idx = None
        if self._drag_snap is not None and self._drag_snap != self.elements:
            self._push_undo("move element", self._drag_snap)
        self._drag_snap = None
        self.refresh_tree(select=i)
        self.redraw()

    # ------------------------------------------------------------- plot
    def redraw(self, fast=False):
        if self._busy:
            return
        self._busy = True
        try:
            self._redraw(fast)
        except Exception as exc:  # keep the GUI alive whatever the user builds
            import traceback
            traceback.print_exc()
            self.status.set(f"Plot error: {exc}")
        finally:
            self._busy = False
        self.canvas.draw_idle()

    def _reference_levels(self, els):
        """Contour levels from a fixed reference window so lines stay put while zooming."""
        Lr = max(self.L_ref, 1e-3)
        xs = np.linspace(-Lr, Lr, 140)
        Xr, Yr = np.meshgrid(xs, xs)
        hr = xs[1] - xs[0]
        psi, phi, _, _ = evaluate(els, Xr, Yr)
        base = singular_mask(els, Xr, Yr, 1.5 * hr) | wedge_mask(els, Xr, Yr, hr)
        pm = np.ma.masked_where(base | cut_mask(els, Xr, Yr, hr, "psi") | ~np.isfinite(psi), psi)
        fm = np.ma.masked_where(base | cut_mask(els, Xr, Yr, hr, "phi") | ~np.isfinite(phi), phi)
        rp = level_range(pm, self.v_npsi.get())
        rf = level_range(fm, self.v_nphi.get())
        # psi of a source and phi of a vortex are multi-valued: they jump by m (resp. Gamma) across
        # the branch cut.  If the contour step divides those jumps exactly, a line that meets the
        # cut continues on the other side at another contour level, so the lines join up
        # (this is what makes a spiral look continuous).
        jp = [e.signed for e in els if e.kind in ("source", "sink")]
        jf = [e.strength for e in els if e.kind == "vortex"]
        up, uf = common_unit(jp), common_unit(jf)
        square = self.v_sq.get() and rp and rf
        if square:
            sp = sf = snap_step(min(rp[2], rf[2]), common_unit(jp + jf))
        else:
            sp = snap_step(rp[2], up) if rp else None
            sf = snap_step(rf[2], uf) if rf else None
        # widen the range by one jump so that every line has a partner on the other side of the cut
        pad_p = up if (up and sp and is_whole(up / sp)) else 0.0
        pad_f = uf if (uf and sf and is_whole(uf / sf)) else 0.0
        lp = make_levels(rp[0] - pad_p, rp[1] + pad_p, sp) if rp and sp else np.array([])
        lf = make_levels(rf[0] - pad_f, rf[1] + pad_f, sf) if rf and sf else np.array([])

        def clash(vals):
            return len([v for v in vals if abs(v) > 1e-12]) > 1 and common_unit(vals) is None
        if clash(jp) or clash(jf) or (square and clash(jp + jf)):
            self.status.set("Source / vortex strengths share no common unit – contour lines may "
                            "break along the branch cut. Try strengths that are multiples of one another.")
        return lp, lf

    def _redraw(self, fast):
        ax = self.ax
        if self.cbar is not None:
            try:
                self.cbar.remove()
            except Exception:
                pass
            self.cbar = None
        ax.clear()
        self._bg = None                                  # the old blit background is void now
        self._art_dots = self._art_dye = None
        self._art_trail = []
        (xl0, xl1), (yl0, yl1) = self.view
        els = self.elements
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(xl0, xl1)
        ax.set_ylim(yl0, yl1)
        ax.grid(True, ls=":", alpha=0.35)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        if not els:
            ax.set_title("Add an element to begin")
            self._update_body_window(els, None, [], fast)
            return

        N = self.N_FAST if fast else self.N_FULL
        xs = np.linspace(xl0, xl1, N)
        ys = np.linspace(yl0, yl1, N)
        X, Y = np.meshgrid(xs, ys)
        h = max(xs[1] - xs[0], ys[1] - ys[0])
        span = max(xl1 - xl0, yl1 - yl0)
        psi, phi, u, v = evaluate(els, X, Y)
        speed = np.hypot(u, v)
        sing = singular_mask(els, X, Y, 1.5 * h)

        # ---- stagnation points, dividing streamlines, closed bodies
        stags, paths, bodies, all_bodies = [], [], [], []
        vel = None
        if (self.v_div.get() or self.v_shade.get() or (self.body_win is not None and not fast)
                or (self.v_anim.get() != "Off" and not fast)):
            vel = make_scalar_velocity(els)
            box = (xl0, xl1, yl0, yl1)
            singulars = [(e.x, e.y) for e in els if e.has_position]
            stags = find_stagnation(vel, np.where(sing, np.nan, speed), X, Y, box, span, singulars)
            if stags:
                ds = span / (60.0 if fast else 110.0)
                ext = (xl0 - 0.05 * span, xl1 + 0.05 * span, yl0 - 0.05 * span, yl1 + 0.05 * span)
                paths = trace_dividing_streamlines(vel, stags, ext, span, ds, singulars,
                                                   int(6 * span / ds) + 100)
                all_bodies = find_bodies(paths)
                if self.v_shade.get():
                    bodies = all_bodies

        body = np.zeros(X.shape, dtype=bool)
        if bodies:
            pts = np.column_stack([X.ravel(), Y.ravel()])
            for poly in bodies:
                poly = poly[:: max(1, len(poly) // 400)]
                body |= Path(poly).contains_points(pts).reshape(X.shape)
        base = sing | body | wedge_mask(els, X, Y, h) | ~np.isfinite(psi)

        # ---- background colour map
        bg = self.v_bg.get()
        if bg != "None":
            bgv, label, cmap = speed, "|V|", "viridis"
            uinf = 0.0
            if bg.startswith("Pressure"):
                ux = sum(e.strength * math.cos(math.radians(e.angle)) for e in els if e.kind == "uniform")
                uy = sum(e.strength * math.sin(math.radians(e.angle)) for e in els if e.kind == "uniform")
                uinf = math.hypot(ux, uy)
                if uinf > 1e-9:
                    bgv, label, cmap = 1.0 - (speed / uinf) ** 2, "Cp = 1 − V²/U∞²", "coolwarm"
                else:
                    self.status.set("Cp needs a net uniform flow U∞ – showing speed instead.")
            bm = np.ma.masked_where(base | ~np.isfinite(bgv), bgv)
            vals = np.ma.compressed(bm)
            if vals.size > 20:
                lo, hi = np.percentile(vals, [2, 98])
                if label.startswith("Cp"):
                    hi = min(hi, 1.0)
                if label == "|V|":
                    lo = max(0.0, lo)
                if hi - lo > 1e-12:
                    cf = ax.contourf(X, Y, bm, levels=np.linspace(lo, hi, 26), cmap=cmap,
                                     extend="both", alpha=0.75, zorder=1)
                    self.cbar = self.fig.colorbar(cf, ax=ax, shrink=0.8, pad=0.02, label=label)

        # ---- closed bodies
        for poly in bodies:
            ax.fill(poly[:, 0], poly[:, 1], facecolor="0.72", edgecolor="none", zorder=2.5)

        # ---- solid walls of corner / power-law flows
        for e in els:
            if e.kind == "corner":
                self._draw_wedge(ax, e, span)

        # ---- psi and phi lines
        lp, lf = self._reference_levels(els)
        if self.v_psi.get() and len(lp):
            pm = np.ma.masked_where(base | cut_mask(els, X, Y, ys[1] - ys[0], "psi"), psi)
            ax.contour(X, Y, pm, levels=lp, colors="#1f6fd0", linewidths=1.0, linestyles="solid", zorder=2)
        if self.v_phi.get() and len(lf):
            fm = np.ma.masked_where(base | cut_mask(els, X, Y, ys[1] - ys[0], "phi") | ~np.isfinite(phi), phi)
            ax.contour(X, Y, fm, levels=lf, colors="#d9382a", linewidths=0.9, linestyles="dashed", zorder=2)

        # ---- direction arrows
        if self.v_arrows.get():
            q = max(1, N // 22)
            Xq, Yq = X[::q, ::q], Y[::q, ::q]
            uq, vq = u[::q, ::q], v[::q, ::q]
            mag = np.hypot(uq, vq)
            bad = base[::q, ::q] | ~np.isfinite(mag) | (mag < 1e-12)
            mag = np.where(bad, 1.0, mag)
            un = np.ma.masked_where(bad, uq / mag)
            vn = np.ma.masked_where(bad, vq / mag)
            ax.quiver(Xq, Yq, un, vn, color="#333333", alpha=0.65, angles="xy", scale_units="xy",
                      scale=1.0 / (0.55 * q * h), pivot="mid", width=0.0028, headwidth=4,
                      headlength=5, zorder=3)

        # ---- dividing streamlines + stagnation points
        if self.v_div.get():
            for p in paths:
                pts = p["pts"]
                ax.plot(pts[:, 0], pts[:, 1], color="k", lw=2.4, zorder=4, solid_capstyle="round")
            for sx, sy, _ in stags:
                ax.plot(sx, sy, "o", mfc="white", mec="k", mew=1.6, ms=8, zorder=6)

        # ---- element markers
        for i, e in enumerate(els):
            if not e.has_position:
                continue
            if e.kind == "doublet":
                col = MARKER_COLOR["doublet"]
                ax.plot(e.x, e.y, "D", ms=10, mfc=col, mec="k", zorder=7)
                d = 0.07 * span * (1 if e.strength >= 0 else -1)
                a = math.radians(e.angle)
                # a clipped patch (not an annotation): it must not take part in the layout when the
                # element is far outside the zoomed view, or the plot box gets squeezed
                ax.add_patch(FancyArrowPatch((e.x, e.y), (e.x + d * math.cos(a), e.y + d * math.sin(a)),
                                             arrowstyle="-|>", mutation_scale=10, shrinkA=2, shrinkB=2,
                                             color=col, lw=2.2, zorder=7, clip_on=True))
            elif e.kind == "corner":
                ax.plot(e.x, e.y, "s", ms=11, mfc=MARKER_COLOR["corner"], mec="k", zorder=7)
            else:
                if e.kind == "vortex":
                    col, sym = MARKER_COLOR["vortex"], ("↺" if e.strength >= 0 else "↻")
                else:
                    pos = e.signed >= 0
                    col = MARKER_COLOR["source" if pos else "sink"]
                    sym = "+" if pos else "−"
                ax.plot(e.x, e.y, "o", ms=16, mfc=col, mec="k", zorder=7)
                ax.text(e.x, e.y, sym, color="white", ha="center", va="center", fontsize=11,
                        fontweight="bold", zorder=8, clip_on=True)
            if i == self.sel:
                ax.plot(e.x, e.y, "o", ms=25, mfc="none", mec="gold", mew=2.5, zorder=6)

        # ---- uniform-stream indicator
        ux = sum(e.strength * math.cos(math.radians(e.angle)) for e in els if e.kind == "uniform")
        uy = sum(e.strength * math.sin(math.radians(e.angle)) for e in els if e.kind == "uniform")
        if any(e.kind == "uniform" for e in els) and math.hypot(ux, uy) > 0:
            m = math.hypot(ux, uy)
            ax.annotate("", xy=(0.07 + 0.08 * ux / m, 0.93 + 0.08 * uy / m), xytext=(0.07, 0.93),
                        xycoords="axes fraction", textcoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>", lw=3, color="#555"), zorder=9)
            ax.text(0.07, 0.86, f"U∞ = {m:g}", transform=ax.transAxes, ha="center", fontsize=9, color="#333")

        # ---- legend / title
        handles = []
        if self.v_psi.get():
            handles.append(Line2D([], [], color="#1f6fd0", lw=1.2, label="streamlines ψ"))
        if self.v_phi.get():
            handles.append(Line2D([], [], color="#d9382a", lw=1.2, ls="--", label="potential lines φ"))
        if self.v_div.get() and stags:
            handles.append(Line2D([], [], color="k", lw=2.4, label="dividing streamline"))
            handles.append(Line2D([], [], marker="o", mfc="w", mec="k", ls="", label="stagnation point"))
        if handles:
            ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.85)
        names = []
        for k in KIND_NAMES:
            n = sum(1 for e in els if e.kind == k)
            if n:
                names.append(KIND_NAMES[k] + (f" ×{n}" if n > 1 else ""))
        ax.set_title(" + ".join(names), fontsize=11)

        ax.set_xlim(xl0, xl1)
        ax.set_ylim(yl0, yl1)
        self._update_body_window(els, vel, all_bodies, fast)
        if not fast:
            self._anim_bodies = [Path(p[:: max(1, len(p) // 400)]) for p in all_bodies]
        self._anim_hook(els, (xl0, xl1, yl0, yl1), fast)

    @staticmethod
    def _draw_wedge(ax, e, span):
        """Walls (thick lines) and hatched solid region of a corner / power-law flow."""
        W = math.pi / e.n
        a0 = math.radians(e.angle)
        far = 4.0 * span
        walls = [a0]
        if W < TWO_PI - 1e-9:
            walls.append(a0 + W)
            ang = np.linspace(a0 + W, a0 + TWO_PI, 60)
            ax.fill(np.concatenate([[e.x], e.x + far * np.cos(ang)]),
                    np.concatenate([[e.y], e.y + far * np.sin(ang)]),
                    facecolor="0.88", edgecolor="0.55", hatch="//", linewidth=0, zorder=2.4)
        for a in walls:
            ax.plot([e.x, e.x + far * math.cos(a)], [e.y, e.y + far * math.sin(a)],
                    color="0.15", lw=3.2, solid_capstyle="butt", zorder=5)

    # --------------------------------------------------------- undo / redo
    def _copy_elements(self):
        return [Element(e.kind, e.strength, e.x, e.y, e.angle, e.n) for e in self.elements]

    def _push_undo(self, label, snap=None):
        """Remember the element list as it is BEFORE a change (or the given snapshot)."""
        self._undo.append((label, snap if snap is not None else self._copy_elements()))
        del self._undo[:-200]
        self._redo.clear()
        self._update_undo_menu()

    def _update_undo_menu(self):
        self._edit_menu.entryconfig(0, state="normal" if self._undo else "disabled")
        self._edit_menu.entryconfig(1, state="normal" if self._redo else "disabled")

    def _step_history(self, src, dst, verb, hint):
        if self.drag_idx is not None:                    # not while a marker is being dragged
            return
        cur = self._copy_elements()
        while src:
            label, snap = src.pop()
            if snap != cur:                              # skip entries that would change nothing
                dst.append((label, cur))
                self.elements = snap
                self.refresh_tree(select=None)
                self.redraw()
                self._update_undo_menu()
                self.status.set(f"{verb}: {label}.  {hint}")
                return
        self._update_undo_menu()
        self.status.set("Nothing to undo." if verb == "Undid" else "Nothing to redo.")

    def undo(self):
        self._step_history(self._undo, self._redo, "Undid", "Ctrl+Y to redo.")

    def redo(self):
        self._step_history(self._redo, self._undo, "Redid", "Ctrl+Z to undo.")

    # --------------------------------------------------------- animation
    def anim_playing(self):
        return self.v_anim.get() != "Off" and self.v_play.get()

    def _anim_hook(self, els, box, fast):
        """Called at the end of every redraw: hand the flow to the animator and make the artists."""
        if self.v_anim.get() == "Off":
            return
        self.anim.set_flow(els, box, self._anim_bodies, reset=not fast)
        ax = self.ax
        self._art_dye = LineCollection([], linewidths=2.3, zorder=6.1, animated=True)
        ax.add_collection(self._art_dye, autolim=False)
        self._art_trail = [ax.plot([], [], "-", color="#111111", lw=1.25 - 0.15 * j, zorder=6.2, animated=True)[0]
                           for j in range(FlowAnimator.TAIL_CHUNKS)]
        (self._art_dots,) = ax.plot([], [], ".", ms=3.6, color="#111111", zorder=6.3, animated=True)
        self._update_anim_artists()
        self._anim_sync()

    def _update_anim_artists(self):
        if self._art_dots is None:
            return
        an = self.anim
        self._art_dots.set_visible(an.show_particles)
        self._art_dye.set_visible(an.show_dye)
        chunks = an.trail_chunks() if (an.show_particles and an.trail > 0) else []
        for i, line in enumerate(self._art_trail):
            if i < len(chunks):
                x, y, alpha = chunks[i]
                line.set_data(x, y)
                line.set_alpha(alpha)
                line.set_visible(True)
            else:
                line.set_visible(False)
        if an.show_particles:
            self._art_dots.set_data(an.pos[:, 0], an.pos[:, 1])
        if an.show_dye:
            polys, cols = an.dye_polylines()
            self._art_dye.set_segments(polys)
            if len(polys):
                self._art_dye.set_color(cols)

    def _draw_animated(self):
        for a in (self._art_dye, *self._art_trail, self._art_dots):
            if a is not None:
                self.ax.draw_artist(a)

    def _anim_on_draw(self, _evt):
        """After every full draw: keep a clean copy of the figure (without the moving artists) for blitting."""
        if self._art_dots is None:
            return
        self._bg = self.canvas.copy_from_bbox(self.fig.bbox)
        self._draw_animated()

    def _anim_sync(self):
        """Start or stop the frame timer according to mode / play state."""
        if self.anim_playing() and self._anim_job is None:
            self._anim_job = self.root.after(33, self._anim_tick)

    def _anim_tick(self):
        self._anim_job = None
        if not self.anim_playing():
            return
        t0 = time.time()
        try:
            if self._bg is not None and self._art_dots is not None and not self._busy:
                self.anim.step()
                self._update_anim_artists()
                self.canvas.restore_region(self._bg)
                self._draw_animated()
                self.canvas.blit(self.fig.bbox)
            delay = max(5, 33 - int((time.time() - t0) * 1000))
            self._anim_job = self.root.after(delay, self._anim_tick)
        except tk.TclError:                  # window closed
            return
        except Exception:                    # never let a bad frame kill the GUI: fall back to a full draw
            self._bg = None
            self._anim_job = self.root.after(100, self._anim_tick)

    def _anim_from_vars(self):
        """Copy all animation widgets into the animator and restart it."""
        an, mode = self.anim, self.v_anim.get()
        an.show_particles = mode in ("Tracer particles", "Particles + dye")
        an.show_dye = mode in ("Dye streaklines", "Particles + dye")
        an.speed = float(self.v_aspeed.get())
        an.n, an.trail = int(self.v_apart.get()), int(self.v_atrail.get())
        an.rake_on, an.rake_n = bool(self.v_rake.get()), int(self.v_rake_n.get())
        an.reset_particles()
        an.reset_dye()

    def on_anim_mode(self):
        self._anim_from_vars()
        self.redraw()

    def anim_params_changed(self):
        an = self.anim
        an.speed = float(self.v_aspeed.get())
        n, t = int(self.v_apart.get()), int(self.v_atrail.get())
        rn, ro = int(self.v_rake_n.get()), bool(self.v_rake.get())
        if n != an.n:
            an.n = n
            an.reset_particles()
        if t != an.trail:
            an.trail = t
            an.resize_trail()
        if (rn, ro) != (an.rake_n, an.rake_on):
            an.rake_n, an.rake_on = rn, ro
            an.reset_dye()

    def toggle_play(self):
        self.v_play.set(not self.v_play.get())
        self.btn_play.config(text="Pause" if self.v_play.get() else "Play")
        self._anim_sync()

    def anim_restart(self):
        self._anim_from_vars()
        self._anim_sync()

    def anim_add_dye_point(self, x, y):
        if not self.elements:
            return
        mode = self.v_anim.get()
        if mode in ("Off", "Tracer particles"):          # right-click switches dye on
            self.v_anim.set("Dye streaklines" if mode == "Off" else "Particles + dye")
            self._anim_from_vars()
            self.anim.add_injector(x, y)
            self.redraw()
            self.status.set(f"Dye released at ({x:.2f}, {y:.2f}).  Right-click for more.")
            return
        self.anim.add_injector(x, y)
        self.status.set(f"Dye released at ({x:.2f}, {y:.2f}).  Right-click for more.")

    def anim_clear_dye_points(self):
        self.anim.manual = []
        self.anim.reset_dye()

    # --------------------------------------------------------- scenarios (JSON)
    def scenario_data(self):
        display = {
            "streamlines": bool(self.v_psi.get()), "potential_lines": bool(self.v_phi.get()),
            "dividing_streamline": bool(self.v_div.get()), "shade_bodies": bool(self.v_shade.get()),
            "arrows": bool(self.v_arrows.get()), "equal_spacing": bool(self.v_sq.get()),
            "background": self.v_bg.get(), "n_streamlines": int(self.v_npsi.get()),
            "n_potential_lines": int(self.v_nphi.get()), "view_half_width": float(self.v_L.get()),
            "view": [[float(a) for a in self.view[0]], [float(a) for a in self.view[1]]],
        }
        animation = {
            "mode": self.v_anim.get(), "speed": float(self.v_aspeed.get()),
            "n_particles": int(self.v_apart.get()), "trail": int(self.v_atrail.get()),
            "rake": bool(self.v_rake.get()), "rake_n": int(self.v_rake_n.get()),
            "dye_points": [[float(x), float(y)] for x, y in self.anim.manual],
        }
        return scenario_dict(self.elements, display, animation, title=self.v_preset.get())

    def save_scenario(self):
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save scenario", defaultextension=".json", initialdir=self._last_dir,
            initialfile="scenario.json", filetypes=[("Potential Flow Lab scenario", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self.scenario_data(), fh, indent=2, ensure_ascii=False)
                fh.write("\n")
        except OSError as exc:
            messagebox.showerror("Could not save scenario", f"{path}\n\n{exc}")
            return
        self._last_dir = os.path.dirname(path)
        self.status.set(f"Scenario saved to {path}")

    def load_scenario(self, path=None):
        if not path:
            path = filedialog.askopenfilename(
                parent=self.root, title="Load scenario", initialdir=self._last_dir,
                filetypes=[("Potential Flow Lab scenario", "*.json"), ("All files", "*.*")])
            if not path:
                return
        try:
            with open(path, encoding="utf-8") as fh:
                sc = parse_scenario(json.load(fh))
        except (OSError, ValueError) as exc:             # ValueError covers bad JSON and ScenarioError
            messagebox.showerror("Could not load scenario", f"{path}\n\n{exc}")
            return
        self._last_dir = os.path.dirname(path)
        self.apply_scenario(sc, os.path.basename(path))

    def apply_scenario(self, sc, name=""):
        d, a = sc["display"], sc["animation"]
        self._push_undo("load scenario")
        self.elements = sc["elements"]
        for key, var in (("streamlines", self.v_psi), ("potential_lines", self.v_phi),
                         ("dividing_streamline", self.v_div), ("shade_bodies", self.v_shade),
                         ("arrows", self.v_arrows), ("equal_spacing", self.v_sq),
                         ("background", self.v_bg), ("n_streamlines", self.v_npsi),
                         ("n_potential_lines", self.v_nphi)):
            if key in d:
                var.set(d[key])
        view = sc["view"]
        L = d.get("view_half_width")
        if view is None:
            L = L if L is not None else float(self.v_L.get())
            view = ((-L, L), (-L, L))
        elif L is None:
            L = 0.5 * max(view[0][1] - view[0][0], view[1][1] - view[1][0])
        self.v_L.set(min(30.0, max(1.0, L)))
        self.L_ref = float(L)
        self.view = self._square_view(*view)            # a hand-edited, non-square view would reshape the plot box
        for key, var in (("mode", self.v_anim), ("speed", self.v_aspeed), ("n_particles", self.v_apart),
                         ("trail", self.v_atrail), ("rake", self.v_rake), ("rake_n", self.v_rake_n)):
            if key in a:
                var.set(a[key])
        if "dye_points" in a:
            self.anim.manual = list(a["dye_points"])
        self._anim_from_vars()
        self.v_preset.set("")
        self.lbl_preset.config(text=f"Loaded scenario: {name}" if name else "Loaded scenario")
        self.toolbar.update()
        self.refresh_tree(select=None)
        self.redraw()
        self.status.set(f"Loaded {len(self.elements)} element(s) from {name}" if name else "Scenario loaded")

    # --------------------------------------------------------- body analysis
    def open_body_window(self):
        if self.body_win is not None:
            self.body_win.top.lift()
            return
        self.body_win = BodyWindow(self)
        self.redraw()

    def _update_body_window(self, els, vel, bodies, fast):
        if self.body_win is None or fast:
            return
        info, theory, msg = None, None, ""
        ux = sum(e.strength * math.cos(math.radians(e.angle)) for e in els if e.kind == "uniform")
        uy = sum(e.strength * math.sin(math.radians(e.angle)) for e in els if e.kind == "uniform")
        if not els:
            msg = "Add elements to build a body."
        elif math.hypot(ux, uy) < 1e-9:
            msg = "Cp, lift and drag need a net uniform stream U∞."
        elif not bodies or vel is None:
            msg = ("No closed body found.\nBuild one (uniform + doublet, or uniform + source + sink)\n"
                   "and keep all of it inside the view.")
        else:
            info = analyse_body(vel, max(bodies, key=poly_area), ux, uy)
            if info is None:
                msg = "Could not resolve the body outline – zoom out or reset the view."
            else:
                info["n_bodies"] = len(bodies)
                theory = cylinder_theory(els)
        self.body_win.show(info, theory, msg)


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam" if "clam" in ttk.Style().theme_names() else ttk.Style().theme_use())
    except tk.TclError:
        pass
    app = PotentialFlowApp(root)
    if len(sys.argv) > 1:
        app.load_scenario(sys.argv[1])
    root.mainloop()


if __name__ == "__main__":
    main()
