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

Bodies of arbitrary shape (Bodies tab):
    source-panel method  -> NACA 4-digit airfoils, ellipses / circles, or a polygon you draw with the
                            mouse.  Hess-Smith panels with the Kutta condition at the trailing edge,
                            so airfoils lift; several bodies in one scene interact.
    Joukowski airfoil    -> exact conformal map of a circle; the Kutta condition fixes the circulation.
    'Lift vs angle of attack' plots Cl(alpha) for the selected body (panel result, exact Joukowski
    result and thin-airfoil theory).

Solid wall (Elements tab): method of images.  A wall is a straight streamline; every source, sink, vortex and
    doublet gets a mirror image behind it (a vortex's image has the opposite circulation), and every panel body gets
    image panels, so airfoils feel the ground.  Hatched = solid; hollow markers = images.

Probes (Probes tab): click for V, p and Cp at a point (drag to sweep it), or draw a circle / polygon loop to measure the
    flux  closed-integral V.n dl  and the circulation  closed-integral V.dl  -- they recover the m and the Gamma inside.

Prandtl-Glauert (Display tab): the Mach slider applies Cp = Cp0 / beta, Cl = Cl0 / beta (beta = sqrt(1 - M^2)) to the
    pressure colour map, the probes, the body analysis and the lift curve, shows the local Mach number and the sonic
    line, and finds the critical Mach number of the body.

Handles: the square handles on a doublet (turns the axis, sets the radius R = sqrt(lambda / U)), on a vortex (sets Gamma)
    and on a wall (turns it) can be dragged with the mouse.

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
    drag a square handle ..... doublet axis / radius, vortex circulation, wall direction
    probe tool (Probes tab) .. click = point probe, circle / polygon loop = flux and circulation
    toolbar (below the plot) . zoom / pan (lines are recomputed for the new view)
"""

import cmath
import csv
import json
import math
import os
import sys
import time
import tkinter as tk
from dataclasses import dataclass, replace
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
    "panel": "Panel body (source panels)",
    "joukowski": "Joukowski airfoil",
    "wall": "Solid wall (method of images)",
}
NAME_TO_KIND = {v: k for k, v in KIND_NAMES.items()}

STRENGTH_LABEL = {
    "uniform": "Speed U",
    "source": "Strength m (outflow)",
    "sink": "Strength m (inflow, enter >0)",
    "vortex": "Circulation Γ (CCW = +)",
    "doublet": "Strength λ",
    "corner": "Constant A  (ψ = A rⁿ sin nθ)",
    "panel": "Chord / size c",
    "joukowski": "Map parameter c (chord ≈ 4c)",
    "wall": "(not used)",
}
ANGLE_LABEL = {
    "uniform": "Flow direction (° from +x)",
    "doublet": "Axis direction (° from +x)",
    "corner": "First wall direction (° from +x)",
    "panel": "Rotation (° CCW; AoA = stream angle − this)",
    "joukowski": "Rotation (° CCW; AoA = stream angle − this)",
    "wall": "Wall direction (° from +x; fluid on the LEFT)",
}
DEFAULT_STRENGTH = {"uniform": 1.0, "source": 5.0, "sink": 5.0, "vortex": 5.0, "doublet": 1.0,
                    "corner": 1.0, "panel": 2.0, "joukowski": 1.0, "wall": 1.0}
MARKER_COLOR = {"source": "#d62728", "sink": "#1f77b4", "vortex": "#2ca02c", "doublet": "#9467bd",
                "corner": "#ff7f0e", "panel": "#8c564b", "joukowski": "#e377c2", "wall": "#555555"}


@dataclass
class Element:
    kind: str
    strength: float = 1.0
    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0  # degrees
    n: float = 2.0      # exponent (corner / power-law flow only); wedge angle = pi / n
    # --- bodies that bring their own outline (kind "panel" / "joukowski") ---
    shape: str = ""     # panel body: "naca:2412", "ellipse" or "polygon" ("" = NACA 0012)
    pts: tuple = ()     # polygon vertices (x0, y0, x1, y1, ...) in the body frame (drawn bodies)
    kutta: bool = True  # impose the Kutta condition at the trailing edge
    thick: float = 0.1  # ellipse: b/a;  Joukowski: epsilon (thickness)
    camber: float = 0.0  # Joukowski: kappa (camber)
    npan: int = 100     # panel body: number of panels

    @property
    def key(self):
        """Hashable snapshot of every parameter (used as a cache key)."""
        return (self.kind, self.strength, self.x, self.y, self.angle, self.n, self.shape, self.pts,
                self.kutta, self.thick, self.camber, self.npan)

    @property
    def signed(self):
        """Signed volume-flow strength (sink = negative source)."""
        return -self.strength if self.kind == "sink" else self.strength

    @property
    def has_position(self):
        return self.kind != "uniform"

    @property
    def is_singular(self):
        """Has a singular point at (x, y) (everything with a position except the wall's anchor point)."""
        return self.kind not in ("uniform", "wall")


# --------------------------------------------------------------------------
#  Solid wall: the method of images
# --------------------------------------------------------------------------
#  A wall is a straight streamline that no fluid crosses.  For a wall through (x, y) with direction
#  angle a the fluid is on the LEFT of the direction (a = 0: wall along x, fluid above it).  Every
#  source, sink, vortex and doublet gets a mirror image behind the wall:
#      source / sink : same strength          vortex : opposite circulation
#      doublet       : same strength, axis reflected in the wall
#  The sum of element and image has no velocity component through the wall.  Panel bodies are
#  imaged panel by panel (inside solve_panels); a uniform stream must run parallel to the wall.
#  Joukowski airfoils (exact isolated solution) and corner flows are not imaged.
# --------------------------------------------------------------------------
IMAGED_KINDS = ("source", "sink", "vortex", "doublet")


def wall_of(elements):
    """First wall of a scene as (px, py, dx, dy): a point on it and its unit direction; None if there is none."""
    for e in elements:
        if e.kind == "wall":
            a = math.radians(e.angle)
            return (e.x, e.y, math.cos(a), math.sin(a))
    return None


def wall_side(w, X, Y):
    """Signed distance to the wall, positive on the fluid side (left of the direction); works on arrays."""
    return (Y - w[1]) * w[2] - (X - w[0]) * w[3]


def wall_mirror(w, x, y):
    """Mirror image of the point (x, y) in the wall."""
    s = wall_side(w, x, y)
    return x + 2.0 * s * w[3], y - 2.0 * s * w[2]


def wall_mirror_angle(w, angle_deg):
    """Direction (degrees) of the vector at angle_deg after reflection in the wall."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    dot = -c * w[3] + s * w[2]                   # component along the wall normal (-dy, dx)
    return math.degrees(math.atan2(s - 2.0 * dot * w[2], c + 2.0 * dot * w[3]))


def image_elements(elements):
    """The mirror images (as ordinary elements) of all sources, sinks, vortices and doublets."""
    w = wall_of(elements)
    if w is None:
        return []
    out = []
    for e in elements:
        if e.kind not in IMAGED_KINDS:
            continue
        x, y = wall_mirror(w, e.x, e.y)
        if e.kind == "vortex":
            out.append(replace(e, x=x, y=y, strength=-e.strength))
        elif e.kind == "doublet":
            out.append(replace(e, x=x, y=y, angle=wall_mirror_angle(w, e.angle)))
        else:
            out.append(replace(e, x=x, y=y))
    return out


def wall_leak(elements):
    """Fraction of the free stream that points through the wall (0 = parallel, as it must be)."""
    w = wall_of(elements)
    ux = uy = 0.0
    for e in elements:
        if e.kind == "uniform":
            a = math.radians(e.angle)
            ux += e.strength * math.cos(a)
            uy += e.strength * math.sin(a)
    U = math.hypot(ux, uy)
    if w is None or U < 1e-12:
        return 0.0
    return abs(-ux * w[3] + uy * w[2]) / U


def wall_mask(elements, X, Y, h):
    """True on the solid side of the wall (one half grid cell of tolerance, so lines reach the wall)."""
    w = wall_of(elements)
    if w is None:
        return np.zeros(np.shape(X), dtype=bool)
    return wall_side(w, X, Y) < -0.5 * h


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
    panel, joukowski : the disturbance of a body with its own outline (see 'Bodies of arbitrary shape');
              the free stream comes from the uniform elements.  Values inside the body are meaningless.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    psi = np.zeros_like(X)
    phi = np.zeros_like(X)
    u = np.zeros_like(X)
    v = np.zeros_like(X)
    with np.errstate(all="ignore"):
        for e in list(elements) + image_elements(elements):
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
            elif e.kind == "joukowski":
                uxn, uyn = net_uniform(elements)
                if math.hypot(uxn, uyn) > 0:
                    dW, wd, _, _, _, _ = _jou_core(e, (X + 1j * Y).ravel(), uxn, uyn)
                    psi += dW.imag.reshape(X.shape)
                    phi += dW.real.reshape(X.shape)
                    u += wd.real.reshape(X.shape)
                    v += (-wd.imag).reshape(X.shape)
    if any(e.kind == "panel" for e in elements):
        sol = solve_panels(elements)
        if sol:
            Xf, Yf = X.ravel(), Y.ravel()
            for b in sol["bodies"]:
                parts = [(b["pb"], b["ref"])]
                if b["pbi"] is not None:                         # the body's image behind the wall
                    parts.append((b["pbi"], b["refi"]))
                for pb_, ref_ in parts:
                    p_, f_, u_, v_ = _pb_eval(pb_, Xf, Yf, ref_)
                    psi += p_.reshape(X.shape)
                    phi += f_.reshape(X.shape)
                    u += u_.reshape(X.shape)
                    v += v_.reshape(X.shape)
    return psi, phi, u, v


def _wrap(a):
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % TWO_PI - math.pi


def make_scalar_velocity(elements):
    """Fast pure-python velocity function (x, y) -> (u, v) for streamline tracing."""
    ux = uy = 0.0
    radial, swirl, dbl, corner = [], [], [], []
    for e in list(elements) + image_elements(elements):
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

    jous = [e for e in elements if e.kind == "joukowski" and math.hypot(ux, uy) > 0]
    psol = solve_panels(elements) if any(e.kind == "panel" for e in elements) else None
    pbs = psol["bodies"] if psol else []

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
        if jous or pbs:
            zq = np.array([complex(x, y)])
            for e in jous:
                wd = _jou_core(e, zq, ux, uy)[1][0]
                u += wd.real
                v -= wd.imag
            for b in pbs:
                for pb_, ref_ in ((b["pb"], b["ref"]), (b["pbi"], b["refi"])):
                    if pb_ is None:
                        continue
                    _, _, du, dv = _pb_eval(pb_, zq.real, zq.imag, ref_, potentials=False)
                    u += float(du[0])
                    v += float(dv[0])
            if not (math.isfinite(u) and math.isfinite(v)):
                return 1e9, 1e9
        return u, v

    return vel


def singular_mask(elements, X, Y, radius):
    """True within `radius` of any singular element (source/sink/vortex/doublet)."""
    m = np.zeros(X.shape, dtype=bool)
    for e in elements:
        if e.is_singular:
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
            if b["kind"] == "panel":                         # cut leftwards from the body's reference point
                band = (np.abs(Y - b["ref"].imag) <= hy) & (X < b["ref"].real)
                wl = wall_of(elements)
                if wl is not None and b["imaged"]:           # ... and from its image (opposite circulation)
                    xi, yi = wall_mirror(wl, b["ref"].real, b["ref"].imag)
                    net += -G * ((np.abs(Y - yi) <= hy) & (X < xi))
            else:                                            # image of the negative real axis of the circle plane
                e = elements[b["i"]]
                p = jou_setup(e)
                ux, uy = net_uniform(elements)
                _, _, _, xi, zeta, _ = _jou_core(e, (X + 1j * Y).ravel(), ux, uy)
                xi, zeta = xi.reshape(X.shape), zeta.reshape(X.shape)
                h = hy / np.maximum(np.abs(1.0 - p["c"] ** 2 / zeta ** 2), 1e-3)
                band = (xi.real < 0) & (np.abs(xi.imag) <= h)
            net += G * band
            scale = max(scale, abs(G))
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
#  Bodies of arbitrary shape: source-panel method and Joukowski airfoils
# --------------------------------------------------------------------------
#  Both are 'elements' that bring their own closed outline.  They add only the
#  disturbance of the body to the other elements (the net uniform stream is read
#  from the uniform elements), so the usual superposition picture still holds.
#
#  panel      Hess-Smith panel method: constant-strength source panels satisfy
#             'no flow through the wall' at every panel mid-point; one constant vortex
#             strength per body carries the circulation and the Kutta condition
#             (equal and opposite tangential speeds on the two panels at the trailing
#             edge) closes the system.  Everything else in the scene (other uniform
#             streams, sources, vortices, other panel bodies) is part of the boundary
#             condition, so bodies interact.
#  joukowski  Exact: flow past a circle in the zeta plane mapped by z = zeta + c^2/zeta.
#             The Kutta condition fixes the circulation  Gamma = -4 pi a U sin(alpha - delta).
#             The body does not react to other elements (like the corner flow's walls).
# --------------------------------------------------------------------------
_GEOM_CACHE, _SOL_CACHE, _AB_CACHE = {}, {}, {}


def _cache_put(cache, key, val):
    if len(cache) > 24:
        cache.clear()
    cache[key] = val
    return val


def net_uniform(elements):
    """Net free-stream velocity (ux, uy) of all uniform elements."""
    ux = uy = 0.0
    for e in elements:
        if e.kind == "uniform":
            a = math.radians(e.angle)
            ux += e.strength * math.cos(a)
            uy += e.strength * math.sin(a)
    return ux, uy


def panel_shape(e):
    """Normalised geometry spec of a panel body: 'naca:DDDD', 'ellipse' or 'polygon'."""
    s = (e.shape or "").strip().lower()
    if s.startswith("naca:") and len(s) == 9 and s[5:].isdigit():
        return s
    if s in ("ellipse", "polygon"):
        return s
    return "naca:0012"


def naca4_unit(code, n):
    """Closed outline of a NACA 4-digit airfoil (chord 1, leading edge at the origin), counter-clockwise:
    trailing edge -> upper surface -> leading edge -> lower surface.  n (even) vertices, cosine spaced."""
    m, p, t = int(code[0]) / 100.0, int(code[1]) / 10.0, int(code[2:]) / 100.0
    h = n // 2
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, h + 1)))
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    yc, dyc = np.zeros_like(x), np.zeros_like(x)
    if m > 0 and p > 0:
        f = x < p
        yc[f] = m / p ** 2 * (2 * p * x[f] - x[f] ** 2)
        dyc[f] = 2 * m / p ** 2 * (p - x[f])
        g = ~f
        yc[g] = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x[g] - x[g] ** 2)
        dyc[g] = 2 * m / (1 - p) ** 2 * (p - x[g])
    th = np.arctan(dyc)
    up = np.column_stack([x - yt * np.sin(th), yc + yt * np.cos(th)])[::-1]      # TE .. LE
    lo = np.column_stack([x + yt * np.sin(th), yc - yt * np.cos(th)])[1:-1]      # LE .. TE, ends excluded
    return np.vstack([up, lo])


def naca4_alpha0(code):
    """Zero-lift angle (radians) of a NACA 4-digit airfoil from thin-airfoil theory."""
    m, p = int(code[0]) / 100.0, int(code[1]) / 10.0
    if m <= 0 or p <= 0:
        return 0.0
    th = np.linspace(0.0, math.pi, 4001)
    x = 0.5 * (1.0 - np.cos(th))
    dyc = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    f = dyc * (np.cos(th) - 1.0)
    return float(-np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(th)) / math.pi)


def poly_props(P):
    """(signed area, centroid) of a closed polygon (counter-clockwise = positive)."""
    x, y = P[:, 0], P[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y2 - x2 * y
    A = 0.5 * float(cr.sum())
    if abs(A) < 1e-14:
        return A, P.mean(axis=0)
    return A, np.array([((x + x2) * cr).sum() / (6 * A), ((y + y2) * cr).sum() / (6 * A)])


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
    g = _GEOM_CACHE.get(key)
    if g is not None:
        return g or None
    shape = panel_shape(e)
    c = float(e.strength)
    R = cmath.exp(1j * math.radians(e.angle))
    centre = complex(e.x, e.y)
    n = max(int(e.npan), 20)
    te = None
    if shape.startswith("naca:"):
        loc = naca4_unit(shape[5:], n - n % 2)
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
            return _cache_put(_GEOM_CACHE, key, False) or None
        A, _ = poly_props(raw)
        if abs(A) < 1e-12:
            return _cache_put(_GEOM_CACHE, key, False) or None
        if A < 0:
            raw = raw[::-1]
        Pm, idx = _refine_polygon(raw, n)
        if e.kutta:                                           # trailing edge = sharpest convex corner
            prev = raw - np.roll(raw, 1, axis=0)
            nxt = np.roll(raw, -1, axis=0) - raw
            turn = np.arctan2(prev[:, 0] * nxt[:, 1] - prev[:, 1] * nxt[:, 0],
                              (prev * nxt).sum(axis=1))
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
        return _cache_put(_GEOM_CACHE, key, False) or None
    if shape.startswith("naca:") or shape == "ellipse":
        axis, chord = R, c
        le = centre - 0.5 * c * R
    elif te is not None:
        k_le = int(np.argmax(np.abs(z - z[te])))
        chord = float(abs(z[te] - z[k_le]))
        axis = (z[te] - z[k_le]) / chord
        le = z[k_le]
    else:
        axis = R
        proj = (z * np.conj(axis)).real
        chord = float(proj.max() - proj.min())
        le = z[int(np.argmin(proj))]
    return _cache_put(_GEOM_CACHE, key, dict(
        z=z, te=te, kutta=bool(e.kutta and te is not None), chord=chord, axis=axis, le=le, area=A,
        centroid=complex(cen[0], cen[1])))


# ---------------------------------------------------------------- panel field
def _pb_make(z, te, sigma, gamma_b):
    """Pre-compute the coefficients for evaluating the field of one closed panel body.

    Panels are re-ordered so that the last one starts at the trailing-edge vertex (or vertex 0); the
    complex potential is then a sum of S_j = ln((z - z_j)/(z - z_j+1)) terms, which are single valued
    outside the body (a plain sum of vertex logarithms would not be)."""
    N = len(z)
    k0 = ((te + 1) % N) if te is not None else 0
    order = (np.arange(N) + k0) % N
    zo = z[order]
    zz = np.concatenate([zo, zo[:1]])
    seg = zz[1:] - zz[:-1]
    ln = np.abs(seg)
    tt = seg / ln
    s = sigma[order] - 1j * gamma_b                 # source plus (-i) x vortex strength, per panel
    a = s * np.conj(tt)
    q = s * ln
    Q = np.cumsum(q)
    Qm = Q.copy()
    Qm[-1] = 0.0
    beta = Qm - a * zz[1:]
    return dict(xx=zz.real.copy(), yy=zz.imag.copy(),
                C=np.column_stack([a.real, a.imag, beta.real, beta.imag]),
                QN=complex(Q[-1]), zN=complex(zo[-1]), gamma_b=float(gamma_b))


def _pb_eval(pb, X, Y, zref, potentials=True):
    """Field of a panel body at points (X, Y) (1-D arrays): returns (psi, phi, u, v)."""
    P = len(X)
    N = len(pb["xx"]) - 1
    psi = np.zeros(P)
    phi = np.zeros(P)
    u = np.zeros(P)
    v = np.zeros(P)
    rows = max(64, 1_500_000 // (N + 1))
    C = pb["C"]
    with np.errstate(all="ignore"):
        for i0 in range(0, P, rows):
            sl = slice(i0, min(P, i0 + rows))
            xs, ys = X[sl], Y[sl]
            dr = xs[:, None] - pb["xx"][None, :]
            di = ys[:, None] - pb["yy"][None, :]
            lr = 0.5 * np.log(dr * dr + di * di)
            ang = np.arctan2(di[:, :-1] * dr[:, 1:] - dr[:, :-1] * di[:, 1:],
                             dr[:, :-1] * dr[:, 1:] + di[:, :-1] * di[:, 1:])
            Rs = (lr[:, :-1] - lr[:, 1:]) @ C
            Ra = ang @ C
            wr = (Rs[:, 0] - Ra[:, 1]) / TWO_PI                 # w = u - i v = sum a_j S_j / 2 pi
            wi = (Rs[:, 1] + Ra[:, 0]) / TWO_PI
            u[sl], v[sl] = wr, -wi
            if potentials:
                z = xs + 1j * ys
                w = wr + 1j * wi
                beta_sum = ((Rs[:, 2] - Ra[:, 3]) + 1j * (Rs[:, 3] + Ra[:, 2])) / TWO_PI
                W = z * w + beta_sum
                if abs(pb["QN"]) > 0:
                    zr = z - zref
                    W = W + pb["QN"] * (np.log(zr) + np.log((z - pb["zN"]) / zr)) / TWO_PI
                psi[sl], phi[sl] = W.imag, W.real
    return psi, phi, u, v


def solve_panels(elements):
    """Solve all panel bodies of a scene together (Hess-Smith).  Returns None if there are none, else
    dict(bodies=[dict(i, geo, z, sigma, gamma, Gamma, vt, zc, t, pb, ref)]) -- cached."""
    key = tuple(e.key for e in elements)
    sol = _SOL_CACHE.get(key)
    if sol is not None:
        return sol
    ids = [i for i, e in enumerate(elements) if e.kind == "panel"]
    geos, keep = [], []
    for i in ids:
        g = body_geometry(elements[i])
        if g is not None:
            geos.append(g)
            keep.append(i)
    if not geos:
        return None
    ext = [e for e in elements if e.kind != "panel"]          # (incl. the wall: evaluate() adds the images)
    wall = wall_of(elements)
    zs = [g["z"] for g in geos]
    # every panel body gets an image behind the wall: same source strengths, reversed vortex strength.  This
    # only works while all bodies lie completely on the fluid side; otherwise the images are left out.
    imaged = wall is not None and min(float(wall_side(wall, z.real, z.imag).min()) for z in zs) > 1e-9
    offs = np.concatenate([[0], np.cumsum([len(z) for z in zs])])
    Z1 = np.concatenate(zs)
    Z2 = np.concatenate([np.roll(z, -1) for z in zs])
    M, B = len(Z1), len(geos)
    seg = Z2 - Z1
    ln = np.abs(seg)
    t = seg / ln
    zc = 0.5 * (Z1 + Z2)
    nrm = -1j * t                                           # outward normal (outline is counter-clockwise)
    with np.errstate(all="ignore"):
        S = np.log((zc[:, None] - Z1[None, :]) / (zc[:, None] - Z2[None, :]))
    w = np.conj(t)[None, :] * S / TWO_PI                    # u - i v at control point i from a unit source panel j
    wn, wt = w * nrm[:, None], w * t[:, None]
    An, At, Bn, Bt = wn.real.copy(), wt.real.copy(), wn.imag.copy(), wt.imag.copy()
    di = np.arange(M)
    An[di, di], At[di, di], Bn[di, di], Bt[di, di] = 0.5, 0.0, 0.0, 0.5    # self-induced, exterior side
    if imaged:                                              # influence of the mirror-image panels (strengths s* = sigma + i gamma)
        xi1, yi1 = wall_mirror(wall, Z1.real, Z1.imag)
        xi2, yi2 = wall_mirror(wall, Z2.real, Z2.imag)
        Z1i, Z2i = xi1 + 1j * yi1, xi2 + 1j * yi2
        ti = (Z2i - Z1i) / np.abs(Z2i - Z1i)
        with np.errstate(all="ignore"):
            Si = np.log((zc[:, None] - Z1i[None, :]) / (zc[:, None] - Z2i[None, :]))
        wi = np.conj(ti)[None, :] * Si / TWO_PI
        wni, wti = wi * nrm[:, None], wi * t[:, None]
        An += wni.real
        At += wti.real
        Bn -= wni.imag
        Bt -= wti.imag
    body_of = np.repeat(np.arange(B), np.diff(offs))
    Pm = np.zeros((M, B))
    Pm[di, body_of] = 1.0
    BnB, BtB = Bn @ Pm, Bt @ Pm
    ue, ve = evaluate(ext, zc.real, zc.imag)[2:]
    ue, ve = np.nan_to_num(ue), np.nan_to_num(ve)
    Ven = ue * nrm.real + ve * nrm.imag
    Vet = ue * t.real + ve * t.imag
    A = np.zeros((M + B, M + B))
    rhs = np.zeros(M + B)
    A[:M, :M], A[:M, M:], rhs[:M] = An, BnB, -Ven
    for b, g in enumerate(geos):
        r = M + b
        if g["kutta"]:                                      # V_t(last panel) + V_t(first panel) = 0 at the TE
            nb = offs[b + 1] - offs[b]
            p, q = offs[b] + (g["te"] - 1) % nb, offs[b] + g["te"]
            A[r, :M] = At[p] + At[q]
            A[r, M:] = BtB[p] + BtB[q]
            rhs[r] = -(Vet[p] + Vet[q])
        else:
            A[r, r] = 1.0
    try:
        x = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        x = np.linalg.lstsq(A, rhs, rcond=None)[0]
    sigma, gam = x[:M], x[M:]
    vt = Vet + At @ sigma + BtB @ gam                       # tangential speed on the outside of every panel
    bodies = []
    for b, (i, g) in enumerate(zip(keep, geos)):
        sl = slice(offs[b], offs[b + 1])
        pb = _pb_make(g["z"], g["te"], sigma[sl], gam[b])
        pbi = refi = None
        if imaged:
            xm, ym = wall_mirror(wall, g["z"].real, g["z"].imag)
            pbi = _pb_make(xm + 1j * ym, g["te"], sigma[sl], -gam[b])
            cx, cy = wall_mirror(wall, g["centroid"].real, g["centroid"].imag)
            refi = complex(cx, cy)
        bodies.append(dict(i=i, geo=g, z=g["z"], sigma=sigma[sl], gamma=float(gam[b]),
                           Gamma=float(gam[b] * ln[sl].sum()), vt=vt[sl], zc=zc[sl], t=t[sl], pb=pb,
                           ref=g["centroid"], pbi=pbi, refi=refi))
    return _cache_put(_SOL_CACHE, key, dict(bodies=bodies, blocked=(wall is not None and not imaged)))


# -------------------------------------------------------------- Joukowski flow
def jou_setup(e):
    """Geometry of a Joukowski airfoil: circle centre zeta0 = c(-eps + i kappa) through zeta = c, mapped by
    z = zeta + c^2/zeta.  The outline is rotated so that the chord (leading -> trailing edge) is horizontal
    with its mid-point at the origin ('chord frame')."""
    key = ("J", float(e.strength), float(e.thick), float(e.camber))
    g = _GEOM_CACHE.get(key)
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
    s = delta + np.linspace(0, TWO_PI, 361)               # outline: s[0] = trailing edge
    zeta = zeta0 + a * np.exp(1j * s)
    zbo = zeta + c * c / zeta
    zch = (zbo - zmid) * cmath.exp(-1j * th_c)            # chord frame, 361 points (last = first)
    xs, ys = zch.real, zch.imag
    xr = (xs + 0.5 * chord) / chord
    i_le = int(np.argmin(xs))
    ux, uy = xr[:i_le + 1][::-1], ys[:i_le + 1][::-1]     # upper surface, LE -> TE
    lx, ly = xr[i_le:], ys[i_le:]                         # lower surface, LE -> TE
    grid = np.linspace(0.0, 1.0, 201)
    yu, yl = np.interp(grid, ux, uy), np.interp(grid, lx, ly)
    info = dict(chord=chord, tc=float(np.max(yu - yl)) / chord, camber=float(np.max(0.5 * (yu + yl))) / chord,
                alpha0=math.degrees(delta - th_c))
    return _cache_put(_GEOM_CACHE, key, dict(c=c, zeta0=zeta0, a=a, delta=delta, theta_c=th_c, chord=chord,
                                             zmid=zmid, zch=zch[:-1], s=s, info=info))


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


def _jou_core(e, Z, ux, uy):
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
        dW = U * ea - U * a * a * eb / xi ** 2 - 1j * G / (TWO_PI * xi)
        w_tot = dW / (1.0 - p["c"] ** 2 / zeta ** 2) * cmath.exp(1j * (p["theta_c"] - th))
    w_uni = U * cmath.exp(-1j * chi)
    return Wb - w_uni * (Z - z0), w_tot - w_uni, w_tot, xi, zeta, G


def jou_outline(e):
    """Lab-frame outline (complex, counter-clockwise, index 0 = trailing edge) of a Joukowski element."""
    p = jou_setup(e)
    return complex(e.x, e.y) + p["zch"] * cmath.exp(1j * math.radians(e.angle))


# ------------------------------------------------------- bodies, for the app
def analytic_bodies(elements):
    """All panel and Joukowski bodies of a scene, each with its outline and what the analysis needs:
    dict(i, kind, poly (N, 2), area, chord, axis (complex), le (complex), has_te, te, gamma (circulation),
    U, alpha (deg), mid (N, 2) surface points, vm (N, 2) velocity there, ref (complex))."""
    key = tuple(e.key for e in elements)
    hit = _AB_CACHE.get(key)
    if hit is not None:
        return hit
    ux, uy = net_uniform(elements)
    U = math.hypot(ux, uy)
    chi = math.atan2(uy, ux) if U > 0 else 0.0
    out = []
    sol = solve_panels(elements) if any(e.kind == "panel" for e in elements) else None
    if sol:
        for b in sol["bodies"]:
            g = b["geo"]
            z = b["z"]
            vm = b["vt"][:, None] * np.column_stack([b["t"].real, b["t"].imag])
            out.append(dict(i=b["i"], kind="panel", poly=np.column_stack([z.real, z.imag]), area=g["area"],
                            chord=g["chord"], axis=g["axis"], le=g["le"], has_te=g["te"] is not None,
                            te=g["te"], gamma=b["Gamma"], U=U, mid=np.column_stack([b["zc"].real, b["zc"].imag]),
                            vm=vm, ref=b["ref"], kutta=g["kutta"], imaged=b["pbi"] is not None))
    for i, e in enumerate(elements):
        if e.kind != "joukowski":
            continue
        p = jou_setup(e)
        z = jou_outline(e)
        P = np.column_stack([z.real, z.imag])
        A, cen = poly_props(P)
        # exact surface velocity at the mid-angles between outline vertices (the trailing edge itself is singular)
        s = p["s"]
        sm = 0.5 * (s[:-1] + s[1:])
        zeta = p["zeta0"] + p["a"] * np.exp(1j * sm)
        zb = zeta + p["c"] ** 2 / zeta
        zm = complex(e.x, e.y) + (zb - p["zmid"]) * cmath.exp(-1j * p["theta_c"]) * cmath.exp(1j * math.radians(e.angle))
        _, _, w_tot, _, _, G = _jou_core(e, zm, ux, uy)
        V = np.conj(w_tot)
        axis = cmath.exp(1j * math.radians(e.angle))
        out.append(dict(i=i, kind="joukowski", poly=P, area=A, chord=p["chord"], axis=axis,
                        le=complex(e.x, e.y) - 0.5 * p["chord"] * axis, has_te=True, te=0, gamma=G, U=U,
                        mid=np.column_stack([zm.real, zm.imag]), vm=np.column_stack([V.real, V.imag]),
                        ref=complex(cen[0], cen[1]), kutta=bool(e.kutta), imaged=False))
    out.sort(key=lambda b: b["i"])
    for b in out:
        ang = math.degrees(chi - cmath.phase(b["axis"]))
        b["alpha"] = (ang + 180.0) % 360.0 - 180.0
        b["cl_kj"] = -2.0 * b["gamma"] / (U * b["chord"]) if U > 1e-12 else float("nan")
    return _cache_put(_AB_CACHE, key, out)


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
    return dict(U=U, chord=chord, gamma=gamma, cp=cp, xhat=(rel @ ax_v) / chord,
                upper=(rel @ np.array([-ax_v[1], ax_v[0]])) >= 0.0,
                cd=float(force @ ex) / chord, cl=float(force @ ey) / chord,
                cl_kj=-2.0 * gamma / (U * chord))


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
        if body["te"] is not None and k2 == body["te"]:   # the trailing-edge corner flips the tangent: not a stagnation point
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
                [8 * math.pi * p["a"] * math.sin(math.radians(a) + p["theta_c"] - p["delta"]) / p["chord"]
                 for a in al])
        z = p["zch"]
        poly = tuple(v for zz in z for v in (zz.real, zz.imag))
        proto = Element("panel", 1.0, 0.0, 0.0, 0.0, shape="polygon", pts=poly, kutta=bool(e0.kutta),
                        npan=npan)
        a0 = math.radians(p["info"]["alpha0"])
        note = "Joukowski: thin-airfoil line uses the exact zero-lift angle"
    else:
        proto = replace(e0, x=0.0, y=0.0, kutta=e0.kutta, npan=npan)
        shape = panel_shape(e0)
        a0 = naca4_alpha0(shape[5:]) if shape.startswith("naca:") else None
        note = ""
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



# --------------------------------------------------------------------------
#  Scene diagnostics
# --------------------------------------------------------------------------
def scene_warnings(elements):
    """Plain-language notes about things in the scene that the wall cannot (or not exactly) handle."""
    out = []
    walls = [i for i, e in enumerate(elements) if e.kind == "wall"]
    if not walls:
        return out
    if len(walls) > 1:
        out.append("Only the first solid wall is used.")
    w = wall_of(elements)
    leak = wall_leak(elements)
    if leak > 1e-6:
        out.append(f"The free stream is not parallel to the wall ({100 * leak:.1f} % of it points through): "
                   "the wall is not a streamline. Use 'Align with stream'.")
    if any(e.kind == "joukowski" for e in elements):
        out.append("Joukowski airfoils ignore the wall (exact isolated solution) – use a panel body for ground effect.")
    if any(e.kind == "corner" for e in elements):
        out.append("Corner / power-law flows are not imaged by the wall.")
    if any(e.kind == "panel" for e in elements):
        sol = solve_panels(elements)
        if sol and sol.get("blocked"):
            out.append("A panel body touches or crosses the wall (or is behind it): its image is left out. "
                       "Move it clear of the wall.")
    behind = [i + 1 for i, e in enumerate(elements)
              if e.kind in IMAGED_KINDS and wall_side(w, e.x, e.y) < 0]
    if behind:
        out.append("Element(s) " + ", ".join(f"#{i}" for i in behind) + " lie behind the wall: the picture is the "
                   "same as for their mirror images in front of it.")
    return out


# --------------------------------------------------------------------------
#  Compressibility: the Prandtl-Glauert rule
# --------------------------------------------------------------------------
#  Linearised subsonic flow past a thin body: Cp = Cp0 / beta and Cl = Cl0 / beta with
#  beta = sqrt(1 - M^2) and Cp0, Cl0 the incompressible values for the same body.  The rule is
#  derived for small disturbances (thin bodies, small angle of attack); it is applied here to the
#  incompressible solution of whatever you built, so it becomes unreliable for thick bodies and
#  fails altogether once the local flow reaches the speed of sound (M > M_crit).
# --------------------------------------------------------------------------
GAMMA_GAS = 1.4          # ratio of specific heats (air)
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
    f = lambda M: cp_min0 * pg_factor(M) - cp_critical(M, g)
    if f(lo) < 0.0:                      # (cannot happen: Cp*(0+) = -infinity)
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
    ratio = 1.0 + 0.5 * g * mach * mach * cp                            # p / p_inf
    with np.errstate(all="ignore"):
        m2 = 2.0 / (g - 1.0) * (ratio ** (-(g - 1.0) / g) * (1.0 + 0.5 * (g - 1.0) * mach * mach) - 1.0)
        out = np.sqrt(np.maximum(m2, 0.0))
    return np.where(ratio > 0.0, out, np.nan)


# --------------------------------------------------------------------------
#  Probes: point read-out and loop integrals (flux and circulation)
# --------------------------------------------------------------------------
@dataclass
class Probe:
    kind: str                # "point", "circle" or "polygon"
    x: float = 0.0           # point / centre of a circle
    y: float = 0.0
    r: float = 0.0           # radius of a circle
    pts: tuple = ()          # polygon corners (x0, y0, x1, y1, ...)
    name: str = ""

    def outline(self):
        """(N, 2) vertices of a loop probe."""
        if self.kind == "circle":
            th = np.linspace(0.0, TWO_PI, 361)[:-1]
            return np.column_stack([self.x + self.r * np.cos(th), self.y + self.r * np.sin(th)])
        return np.array(self.pts, float).reshape(-1, 2)

    def anchor(self):
        """Where its label is drawn."""
        if self.kind == "point":
            return self.x, self.y
        if self.kind == "circle":
            return self.x, self.y + self.r
        P = self.outline()
        k = int(np.argmax(P[:, 1]))
        return float(P[k, 0]), float(P[k, 1])


def probe_point(elements, x, y, mach=0.0, rho=1.225, p_inf=101325.0, bodies=()):
    """Velocity, pressure coefficient and pressure at (x, y).

    Bernoulli:  p + rho V^2 / 2 = p_inf + rho U_inf^2 / 2   ->   Cp0 = 1 - (V / U_inf)^2.
    With a Mach number the Prandtl-Glauert rule gives Cp = Cp0 / beta and p = p_inf + Cp q_inf,
    q_inf = rho U_inf^2 / 2.  Without a free stream p_inf is taken as the stagnation pressure.
    `bodies` = matplotlib Paths of closed bodies (only used to say whether the point is inside one)."""
    X, Y = np.array([float(x)]), np.array([float(y)])
    psi, _phi, u, v = evaluate(elements, X, Y)
    u, v, psi = float(u[0]), float(v[0]), float(psi[0])
    sp = math.hypot(u, v)
    ux, uy = net_uniform(elements)
    U = math.hypot(ux, uy)
    out = dict(x=float(x), y=float(y), u=u, v=v, speed=sp, angle=math.degrees(math.atan2(v, u)), psi=psi,
               U=U, mach=mach, note="")
    w = wall_of(elements)
    if not (math.isfinite(u) and math.isfinite(v)):
        out["note"] = "singular point"
    elif w is not None and wall_side(w, x, y) < 0.0:
        out["note"] = "behind the wall: mirror image of the fluid side"
    elif any(b.contains_point((x, y)) for b in bodies):
        out["note"] = "inside a body: not fluid"
    elif bool(wedge_mask(elements, X, Y, 0.0)[0]):
        out["note"] = "inside the solid wall of a corner flow"
    if U > 1e-9 and math.isfinite(sp):
        f = pg_factor(mach)
        cp0 = 1.0 - (sp / U) ** 2
        q = 0.5 * rho * U * U
        out.update(cp0=cp0, cp=f * cp0, q=q, dp=f * cp0 * q, p=p_inf + f * cp0 * q, ref="free stream")
        if mach > 0.0:
            out["mloc"] = float(local_mach(f * cp0, mach))
    elif math.isfinite(sp):
        out.update(cp0=None, cp=None, q=None, dp=-0.5 * rho * sp * sp, p=p_inf - 0.5 * rho * sp * sp,
                   ref="stagnation")
    return out


_GL_X, _GL_W = np.polynomial.legendre.leggauss(4)
_GL_X, _GL_W = 0.5 * (_GL_X + 1.0), 0.5 * _GL_W              # 4-point Gauss-Legendre on [0, 1]


def _min_distance(Z, S, chunk=1500):
    """For every point of Z (complex, 1-D) the distance to the nearest point of S (complex, 1-D)."""
    out = np.empty(len(Z))
    for i in range(0, len(Z), chunk):
        out[i:i + chunk] = np.abs(Z[i:i + chunk, None] - S[None, :]).min(axis=1)
    return out


def loop_integrals(elements, P, max_pieces=40000):
    """Circulation and net outward flux of the flow through a closed loop.

        Gamma = closed integral of V . dl      (counter-clockwise positive)
        Q     = closed integral of V . n dl    (n = outward normal; sources inside count positive)

    P (N, 2) = corners of the loop (re-ordered counter-clockwise).  Every edge is cut into pieces that are
    integrated with 4-point Gauss-Legendre; pieces are halved until each is short compared with its distance
    to the nearest singular element or body vertex, so loops may pass close to them.

    Also returns what the loop should find: the sum of the sources and sinks (m) and of the circulation (vortices
    and bodies) completely inside it.  Doublets and closed bodies carry no net flux; a doublet has no circulation."""
    P = np.asarray(P, float).reshape(-1, 2)
    if len(P) > 1 and math.hypot(*(P[0] - P[-1])) < 1e-12:
        P = P[:-1]
    if len(P) < 3:
        return None
    area = poly_props(P)[0]
    if abs(area) < 1e-14:
        return None
    if area < 0.0:
        P = P[::-1]
    z = P[:, 0] + 1j * P[:, 1]
    zn = np.roll(z, -1)
    h0 = float(np.abs(zn - z).sum()) / 240.0
    A, B = [], []
    for k in range(len(z)):
        m = max(2, int(math.ceil(abs(zn[k] - z[k]) / h0)))
        t = np.linspace(0.0, 1.0, m + 1)
        A.append(z[k] + (zn[k] - z[k]) * t[:-1])
        B.append(z[k] + (zn[k] - z[k]) * t[1:])
    a, b = np.concatenate(A), np.concatenate(B)

    sing = [complex(e.x, e.y) for e in list(elements) + image_elements(elements)
            if e.is_singular and e.kind not in ("panel", "joukowski")]
    abod = analytic_bodies(elements)
    wl = wall_of(elements)
    for bd in abod:
        sing += list(bd["poly"][:, 0] + 1j * bd["poly"][:, 1])
        if wl is not None and bd["imaged"]:
            xm, ym = wall_mirror(wl, bd["poly"][:, 0], bd["poly"][:, 1])
            sing += list(xm + 1j * ym)
    flags = []
    if sing:
        S = np.array(sing, complex)
        for _ in range(12):
            mid = 0.5 * (a + b)
            L = np.abs(b - a)
            d = _min_distance(mid, S)
            split = L > 0.5 * d
            if not split.any():
                break
            if len(a) + int(split.sum()) > max_pieces:
                flags.append("the loop runs so close to a singular point that it could not be resolved")
                break
            m_ = 0.5 * (a + b)
            a, b = (np.concatenate([a[~split], a[split], m_[split]]),
                    np.concatenate([b[~split], m_[split], b[split]]))
        if _min_distance(0.5 * (a + b), S).min() < 1e-9:
            flags.append("the loop passes through a singular point")

    tg = ((b - a) / np.abs(b - a))[:, None]
    zg = a[:, None] + (b - a)[:, None] * _GL_X[None, :]
    wg = np.abs(b - a)[:, None] * _GL_W[None, :]
    _, _, u, v = evaluate(elements, zg.real.ravel(), zg.imag.ravel())
    Vc = (u + 1j * v).reshape(zg.shape)
    if not np.isfinite(Vc).all():
        flags.append("the velocity is not finite somewhere on the loop")
        Vc = np.where(np.isfinite(Vc), Vc, 0.0)
    gamma = float(np.sum(wg * (Vc * np.conj(tg)).real))
    flux = float(np.sum(wg * (Vc * np.conj(-1j * tg)).real))

    # ---- what should be inside
    path = Path(P)
    m_in = g_in = 0.0
    n_src = n_vor = n_dbl = n_body = 0
    body_paths = [Path(bd["poly"]) for bd in abod]
    for e in elements:
        if e.kind not in IMAGED_KINDS or not path.contains_point((e.x, e.y)):
            continue
        if any(bp.contains_point((e.x, e.y)) for bp in body_paths):
            continue                                        # swallowed by a solid body
        if e.kind in ("source", "sink"):
            m_in += e.signed
            n_src += 1
        elif e.kind == "vortex":
            g_in += e.strength
            n_vor += 1
        else:
            n_dbl += 1
    tol = 1e-4
    for bd in abod:
        inside = path.contains_points(bd["poly"])
        if inside.all():
            g_in += bd["gamma"]
            n_body += 1
            if bd["kind"] == "panel":                       # collocation panels close only to ~0.1 % of U c
                tol = max(tol, 4e-3 * max(1.0, bd["U"] * bd["chord"]))
        elif inside.any():
            flags.append("the loop cuts through a body: the result is not meaningful")
        elif Path(bd["poly"]).contains_point(tuple(P[0])):
            flags.append("the loop lies inside a body")
    if any(e.kind == "corner" for e in elements):
        flags.append("corner / power-law flows are not counted")
    if wl is not None and (wall_side(wl, P[:, 0], P[:, 1]) < -1e-9).any():
        flags.append("the loop reaches behind the wall")
    return dict(gamma=gamma, flux=flux, exp_gamma=g_in, exp_flux=m_in, area=abs(area), pieces=len(a),
                n_src=n_src, n_vortex=n_vor, n_doublet=n_dbl, n_body=n_body, flags=flags, tol=tol)


def format_probe(p, res, mach=0.0):
    """Multi-line text of one probe result (point probe: dict of probe_point; loop probe: dict of loop_integrals)."""
    if res is None:
        return f"{p.name}: no result"
    if p.kind == "point":
        L = [f"Point probe {p.name} at ({res['x']:.4f}, {res['y']:.4f})"]
        if res["note"]:
            L.append(f"  note: {res['note']}")
        L.append(f"  u = {res['u']:+.5f}   v = {res['v']:+.5f}")
        L.append(f"  |V| = {res['speed']:.5f}   direction = {res['angle']:+.2f}°   ψ = {res['psi']:+.5f}")
        if res.get("cp") is not None:
            if mach > 0.0:
                L.append(f"  Cp = {res['cp']:+.5f}   (Prandtl–Glauert, M∞ = {mach:.2f};")
                L.append(f"       incompressible Cp = {res['cp0']:+.5f})")
                m = res.get("mloc")
                if m is not None and math.isfinite(m):
                    L.append(f"  local Mach number = {m:.3f}" + ("   SUPERSONIC" if m >= 1.0 else ""))
            else:
                L.append(f"  Cp = 1 − (V/U∞)² = {res['cp']:+.5f}")
            L.append(f"  p = {res['p']:.2f}   (p − p∞ = {res['dp']:+.3f},  q∞ = {res['q']:.4g})")
        elif res.get("p") is not None:
            L.append("  no free stream: Cp is not defined; Bernoulli with p∞ = stagnation pressure")
            L.append(f"  p = {res['p']:.2f}   (p − p₀ = {res['dp']:+.3f})")
        return "\n".join(L)
    if p.kind == "circle":
        head = f"Circle loop {p.name}: centre ({p.x:.3f}, {p.y:.3f}), radius {p.r:.3f}"
    else:
        head = f"Polygon loop {p.name}: {len(p.pts) // 2} corners"
    L = [head + "  (counter-clockwise)"]
    def line(label, got, exp, what):
        got, exp = (0.0 if abs(got) < 5e-6 else got), (0.0 if abs(exp) < 5e-6 else exp)          # no "-0.00000"
        ok = abs(got - exp) <= res["tol"] * max(1.0, abs(exp)) + 1e-6
        return (f"  {label} = {got:+.5f}    inside: {what} = {exp:+.5f}   " + ("✓" if ok else f"✗ (Δ = {got - exp:+.2e})"))
    L.append(line("circulation Γ = ∮V·dl ", res["gamma"], res["exp_gamma"], "Σ vortices + bodies"))
    L.append(line("net flux    Q = ∮V·n dl", res["flux"], res["exp_flux"], "Σ sources − sinks   "))
    inside = []
    for k, w_ in (("n_src", "source/sink"), ("n_vortex", "vortex"), ("n_doublet", "doublet"), ("n_body", "body")):
        if res[k]:
            inside.append(f"{res[k]} {w_}")
    L.append("  encloses: " + (", ".join(inside) if inside else "nothing") + f"   ({res['pieces']} integration pieces)")
    if res["tol"] > 1e-3:
        L.append("  (a panel body closes only to about 0.1 % of U·c: that is the panel method's own error)")
    for f in res["flags"]:
        L.append("  ! " + f)
    return "\n".join(L)


# --------------------------------------------------------------------------
#  Drag handles (doublet, vortex, wall)
# --------------------------------------------------------------------------
#  doublet : a handle on the axis at distance R + r0 from the doublet, R = sqrt(|lambda| / U) -- the radius of
#            the cylinder that uniform stream U and this doublet make.  Drag it to turn the axis and to set R.
#  vortex  : a handle at distance g + g0 (sign of g) along the left normal of the stream, g = Gamma / (2 pi U) -- for
#            a vortex in a uniform stream the stagnation point lies at that distance.  Drag through the vortex to
#            reverse the circulation.
#  wall    : a handle on the wall at distance `reach` from its anchor; drag to turn the wall.
#  r0 / g0 (a few % of the view) keep the handle off its element when the strength is zero.
# --------------------------------------------------------------------------
def stream_reference(elements):
    """(U, chi): net free-stream speed and direction (radians); (1, 0) when there is no stream."""
    ux, uy = net_uniform(elements)
    U = math.hypot(ux, uy)
    return (U, math.atan2(uy, ux)) if U > 1e-9 else (1.0, 0.0)


def normalise_angle(a):
    """Angle in degrees wrapped to (-180, 180]."""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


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


# --------------------------------------------------------------------------
#  Presets
# --------------------------------------------------------------------------
def E(kind, strength=1.0, x=0.0, y=0.0, angle=0.0, n=2.0, **kw):
    return Element(kind, strength, x, y, angle, n, **kw)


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
           "move down, net lift. Try Γ = -12.57 (4πUR) to see them merge. Drag the square handles: the "
           "purple one turns the doublet and sets its radius R, the green one sets Γ.",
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
    "Cylinder by source panels  (check against the exact result)": (
        3, "The panel method on a circle: open Display → Body analysis and compare the dots with the "
           "exact Cp = 1 − 4 sin²θ (dashed). Nothing here knows the doublet solution.",
        [E("uniform", 1), E("panel", 2.0, 0, 0, 0, shape="ellipse", thick=1.0, kutta=False, npan=100)]),
    "NACA 2412 airfoil  (source panels + Kutta)": (
        3, "Hess-Smith panels on a NACA 2412. The Kutta condition makes the flow leave the sharp trailing "
           "edge smoothly and fixes Γ. Rotation −6° = 6° angle of attack. Bodies tab → Lift vs angle of attack.",
        [E("uniform", 1), E("panel", 2.0, 0, 0, -6, shape="naca:2412", npan=100)]),
    "Biplane: two NACA 2412 airfoils  (panels interact)": (
        4, "Two panel bodies are solved together, so each one sees the other: the lift of both is changed "
           "compared with an isolated airfoil (compare the Γ in the Bodies tab).",
        [E("uniform", 1), E("panel", 2.0, 0, 0.75, -5, shape="naca:2412", npan=100),
         E("panel", 2.0, 0, -0.75, -5, shape="naca:2412", npan=100)]),
    "Joukowski airfoil  (Kutta condition)": (
        4, "Exact flow past a Joukowski airfoil: a circle in the ζ plane mapped by z = ζ + c²/ζ. The Kutta "
           "condition gives Γ = −4π a U sin(α − δ). Open Bodies → Lift vs angle of attack.",
        [E("uniform", 1), E("joukowski", 1.0, 0, 0, -8, thick=0.1, camber=0.06)]),
    "Joukowski airfoil  (no Kutta condition, Γ = 0)": (
        4, "Same airfoil with Γ = 0: the rear stagnation point sits on the upper surface and the flow whips "
           "round the sharp trailing edge at (theoretically) infinite speed. Real flow cannot do this.",
        [E("uniform", 1), E("joukowski", 1.0, 0, 0, -8, thick=0.1, camber=0.06, kutta=False)]),
    "Source near a wall  (method of images)": (
        4, "A source above a solid wall. The wall is a streamline, so it can be replaced by an image source (hollow "
           "marker) of the same strength behind it: V·n = 0 on the wall. Half of the fluid goes each way along it.",
        [E("wall", 1, 0, 0, 0), E("source", 5, 0, 1.5)]),
    "Vortex near a wall  (opposite image)": (
        4, "A vortex above a wall has an image vortex of OPPOSITE circulation. The pair induces a velocity "
           "Γ/(4πh) along the wall -- the vortex drifts parallel to it. Probe the wall to see V·n = 0.",
        [E("wall", 1, 0, 0, 0), E("vortex", 5, 0, 1.2)]),
    "Cylinder near a wall  (uniform + doublet + wall)": (
        3.5, "Uniform stream along a wall plus a doublet and its image. The cylinder is squeezed by the wall: "
             "faster flow in the gap, lower pressure there. (A doublet and its image are only an approximation of "
             "a circle this close to the wall.)",
        [E("uniform", 1), E("wall", 1, 0, 0, 0), E("doublet", 1, 0, 1.6, 0)]),
    "Airfoil in ground effect  (panels + wall)": (
        3.5, "A NACA 2412 at 6° above a wall. Every panel has an image panel behind the wall (same source strength, "
             "opposite vortex strength) and both are solved together. Compare Γ with the isolated airfoil "
             "(Bodies tab → Lift vs angle of attack): the lift rises near the ground.",
        [E("uniform", 1), E("wall", 1, 0, 0, 0), E("panel", 2.0, 0, 1.1, -6, shape="naca:2412", npan=100)]),
    "Probe loops: source, sink and vortex": (
        5, "Circle and polygon loops measure the flux ∮V·n dl and the circulation ∮V·dl. Each recovers what it "
           "encloses: the source's m, the vortex's Γ, the net m of both. Try the probe tool in the Probes tab.",
        [E("source", 6, -2, 1.5), E("sink", 4, 2, 1.5), E("vortex", 5, 0, -2)],
        dict(probes=[Probe("circle", -2, 1.5, 1.0), Probe("circle", 0, -2, 1.2), Probe("point", 0, 0.5),
                     Probe("polygon", pts=(-4, -4, 4, -4, 4, 4, -4, 4))])),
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
    "SOLID WALL (method of images)\n"
    "• Elements tab → 'Wall on' (or choose the type 'Solid wall' and click). The wall passes through its marker "
    "and runs in the given direction; the fluid is on the LEFT of that direction (0° = wall along x, fluid above). "
    "The hatched side is solid.\n"
    "• A wall is a streamline, so the solid can be replaced by images: source/sink → same sign, vortex → opposite "
    "circulation, doublet → same strength with its axis reflected. Hollow markers show them ('Show the images').\n"
    "• Panel bodies are imaged panel by panel (source strengths copied, vortex strengths reversed) and solved "
    "together with their images, so an airfoil near the wall shows ground effect. A body must lie completely on the "
    "fluid side. Joukowski airfoils and corner flows are not imaged.\n"
    "• A uniform stream must run parallel to the wall ('Align with stream').\n\n"
    "PROBES (Probes tab)\n"
    "• Point probe: click (or drag) for u, v, |V|, ψ, Cp = 1 − V²/U∞² and p = p∞ + Cp·½ρU∞² (Bernoulli). ρ and p∞ are "
    "yours to set. Without a free stream Cp is undefined and p∞ is read as the stagnation pressure.\n"
    "• Circle / polygon loop: the flux ∮V·n dl and the circulation ∮V·dl, integrated numerically (counter-clockwise, "
    "outward normal). They are compared with what the loop encloses: Σ m of its sources and sinks and Σ Γ of its "
    "vortices and bodies. Doublets and closed bodies enclose no net flux. A panel body closes only to about 0.1 %.\n"
    "• Press Esc to cancel a loop being drawn. Probes are saved in scenario files.\n\n"
    "COMPRESSIBILITY (Display tab)\n"
    "• The Mach slider applies the Prandtl–Glauert rule Cp = Cp₀/β, Cl = Cl₀/β, β = √(1−M∞²), to the pressure map, "
    "the probes, the body analysis and the lift curve. The streamlines you see are those of the incompressible "
    "flow. The rule is linearised theory for thin bodies at small angles: it gets worse with thickness and fails "
    "when the local flow becomes sonic. 'Local Mach number' colours the field with the isentropic local Mach "
    "number (and draws the sonic line M = 1); the body analysis gives the critical Mach number M_crit.\n\n"
    "HANDLES\n"
    "• Doublet: the square handle sits on the axis at R = √(|λ|/U∞) (the radius of the cylinder with that stream) "
    "just beyond; drag it to turn the axis and set R. Vortex: the handle sits at Γ/(2πU∞) along the left normal "
    "of the stream (where the stagnation point of stream + vortex lies); drag it through the vortex to reverse Γ. "
    "Wall: drag its handle to turn it. With 'Snap' on, angles go in 5° steps and Γ in steps of 0.5.\n\n"
    "BODY ANALYSIS\n"
    "• Display tab → 'Body analysis…': for a closed body (e.g. uniform + doublet, or uniform + source "
    "+ sink) it plots Cp against x/c, with the exact curve for a cylinder, and gives circulation, lift "
    "(Kutta–Joukowski and pressure integration) and drag (d'Alembert: zero). The body must lie "
    "completely inside the view.\n\n"
    "BODIES OF ARBITRARY SHAPE (Bodies tab)\n"
    "• Source-panel body: the outline is cut into straight panels carrying a constant source strength; "
    "the strengths are solved so that no fluid crosses any panel (Hess–Smith). A NACA 4-digit airfoil, an "
    "ellipse (b/a = 1 is a circle) or a polygon you draw ('Draw polygon…': click corners, double-click or "
    "'Finish'). One vortex strength per body and the Kutta condition at the trailing edge (the sharpest "
    "corner of a drawn shape) give the circulation. All other elements – uniform streams, sources, "
    "vortices and other panel bodies – are part of the boundary condition, so bodies interact. Accuracy "
    "improves with the number of panels (about 0.1 % in surface speed at 100 panels for smooth shapes; "
    "a few % in Cl near sharp trailing edges).\n"
    "• Joukowski airfoil: exact. ζ-plane circle through ζ = c with centre c(−ε + iκ) (ε = thickness, κ = "
    "camber) mapped by z = ζ + c²/ζ. Γ = −4π a U sin(α − δ) from the Kutta condition. It ignores other "
    "elements (they are just superposed).\n"
    "• Rotation is the orientation of the chord. The angle of attack is α = (stream direction) − rotation, "
    "so rotation −8° with a stream along +x is α = +8° (nose up). Positive lift needs clockwise Γ.\n"
    "• Lift vs angle of attack: Cl = −2Γ/(U c) against α for the selected body alone in the net stream "
    "(panel method, exact Joukowski, thin-airfoil theory 2π(α − α₀)). Potential flow has no stall: the "
    "line just keeps going.\n"
    "• φ of a lifting body is multi-valued (it jumps by Γ across a cut running to the left of the body); "
    "that cut is hidden, like a vortex's.\n\n"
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
        self._sing = [(e.x, e.y) for e in self.els if e.is_singular]
        if not self.els:
            return
        self._calibrate()
        if not reset:
            return
        sig = (tuple(e.key for e in self.els), box)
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
        wl = wall_of(self.els)
        if wl is not None:
            ok &= wall_side(wl, xs, ys) >= 0.0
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
SCENARIO_VERSION = 3      # 3: adds 'wall' elements, 'probes', 'fluid' and display.mach (older files still load)
BG_CHOICES = ("None", "Speed |V|", "Pressure coefficient Cp", "Local Mach number (needs M∞ > 0)")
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


def _parse_body(d, e, w):
    """Read the extra fields of a panel / joukowski element into e."""
    if not 1e-3 <= e.strength <= 1e3:
        raise ScenarioError(f"{w}: strength (size c) must lie between 0.001 and 1000")
    k = _flag(d, "kutta", w)
    if k is not None:
        e.kutta = k
    if e.kind == "joukowski":
        e.thick = _num(d.get("thick", 0.1), f"{w}: thick", 0.01, 0.6)
        e.camber = _num(d.get("camber", 0.0), f"{w}: camber", -0.4, 0.4)
        return
    shape = str(d.get("shape", "naca:0012")).strip().lower()
    if not (shape in ("ellipse", "polygon") or (shape.startswith("naca:") and len(shape) == 9
                                                  and shape[5:].isdigit())):
        raise ScenarioError(f"{w}: 'shape' must be 'naca:DDDD' (e.g. 'naca:2412'), 'ellipse' or 'polygon'")
    e.shape = shape
    if shape == "ellipse":
        e.thick = _num(d.get("thick", 1.0), f"{w}: thick", 0.02, 1.0)
    e.npan = int(round(_num(d.get("panels", 100), f"{w}: panels", 40, 400)))
    if shape == "polygon":
        pts = d.get("points")
        if not (isinstance(pts, list) and 3 <= len(pts) <= 500
                and all(isinstance(p, list) and len(p) == 2 for p in pts)):
            raise ScenarioError(f"{w}: 'points' must be a list of 3 to 500 [x, y] pairs")
        flat = tuple(_num(c, f"{w}: points", -1e4, 1e4) for p in pts for c in p)
        if abs(poly_props(np.array(flat).reshape(-1, 2))[0]) < 1e-12:
            raise ScenarioError(f"{w}: the polygon has no area")
        e.pts = flat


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
        elif kind in ("panel", "joukowski"):
            _parse_body(d, e, w)
        els.append(e)
    if sum(1 for e in els if e.kind == "wall") > 1:
        raise ScenarioError("a scene can have only one wall")

    disp, out_d = _section(data, "display"), {}
    for key in ("streamlines", "potential_lines", "dividing_streamline", "shade_bodies", "arrows",
                "equal_spacing", "show_images", "handles"):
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
    if "mach" in disp:
        out_d["mach"] = _num(disp["mach"], "display: mach", 0.0, MACH_MAX)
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
    probes = None
    if data.get("probes") is not None:
        raw_p = data["probes"]
        if not isinstance(raw_p, list) or len(raw_p) > 60:
            raise ScenarioError("'probes' must be a list of at most 60 probes")
        probes = []
        for i, d in enumerate(raw_p, 1):
            w = f"probe {i}"
            if not isinstance(d, dict):
                raise ScenarioError(f"{w} must be an object")
            k = d.get("kind")
            if k == "point":
                probes.append(Probe("point", _num(d.get("x"), f"{w}: x", -1e5, 1e5), _num(d.get("y"), f"{w}: y", -1e5, 1e5)))
            elif k == "circle":
                probes.append(Probe("circle", _num(d.get("x"), f"{w}: x", -1e5, 1e5), _num(d.get("y"), f"{w}: y", -1e5, 1e5),
                                    _num(d.get("r"), f"{w}: r", 1e-6, 1e5)))
            elif k == "polygon":
                pts = d.get("points")
                if not (isinstance(pts, list) and 3 <= len(pts) <= 500 and all(isinstance(q, list) and len(q) == 2 for q in pts)):
                    raise ScenarioError(f"{w}: 'points' must be a list of 3 to 500 [x, y] pairs")
                flat = tuple(_num(c, f"{w}: points", -1e5, 1e5) for q in pts for c in q)
                if abs(poly_props(np.array(flat).reshape(-1, 2))[0]) < 1e-12:
                    raise ScenarioError(f"{w}: the polygon has no area")
                probes.append(Probe("polygon", pts=flat))
            else:
                raise ScenarioError(f"{w}: 'kind' must be 'point', 'circle' or 'polygon'")
    fl, out_f = _section(data, "fluid"), {}
    if "rho" in fl:
        out_f["rho"] = _num(fl["rho"], "fluid: rho", 1e-9, 1e9)
    if "p_inf" in fl:
        out_f["p_inf"] = _num(fl["p_inf"], "fluid: p_inf", -1e12, 1e12)
    return dict(elements=els, display=out_d, view=view, animation=out_a, probes=probes, fluid=out_f)


def scenario_dict(elements, display, animation, title="", probes=(), fluid=None):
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
        elif e.kind in ("panel", "joukowski"):
            d["kutta"] = e.kutta
            if e.kind == "joukowski":
                d["thick"], d["camber"] = e.thick, e.camber
            else:
                d["shape"], d["panels"] = panel_shape(e), e.npan
                if d["shape"] == "ellipse":
                    d["thick"] = e.thick
                if d["shape"] == "polygon":
                    d["points"] = [[e.pts[i], e.pts[i + 1]] for i in range(0, len(e.pts), 2)]
        els.append(d)
    out = {"format": SCENARIO_FORMAT, "version": SCENARIO_VERSION}
    if title:
        out["title"] = title
    out.update({"elements": els, "display": display, "animation": animation})
    pl = []
    for p in probes:
        if p.kind == "point":
            pl.append({"kind": "point", "x": p.x, "y": p.y})
        elif p.kind == "circle":
            pl.append({"kind": "circle", "x": p.x, "y": p.y, "r": p.r})
        else:
            pl.append({"kind": "polygon", "points": [[p.pts[i], p.pts[i + 1]] for i in range(0, len(p.pts), 2)]})
    out["probes"] = pl
    out["fluid"] = fluid or {}
    return out


# --------------------------------------------------------------------------
#  Application
# --------------------------------------------------------------------------
class BodyWindow:
    """Separate window: surface Cp, circulation, lift and drag of the closed body in the plot."""

    def __init__(self, app):
        self.app = app
        self.info = None
        self.mach = 0.0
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
        f = pg_factor(self.mach)
        np.savetxt(path, np.column_stack([i["xhat"], i["upper"].astype(int), i["cp"], i["cp"] * f]), delimiter=",",
                   header=f"x_over_c,upper_surface(1=upper 0=lower),Cp_incompressible,Cp_PG_M{self.mach:.3f}",
                   comments="")

    def show(self, info, theory, msg, mach=0.0):
        ax = self.ax
        ax.clear()
        self.info = info
        self.mach = mach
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
        f = pg_factor(mach)
        for mask, col, lab in ((up, "#1f6fd0", info.get("upper_label", "upper surface (left of the stream)")),
                               (~up, "#d9382a", "lower surface")):
            if mask.any():
                i = np.argsort(info["xhat"][mask])
                if mach > 0:
                    ax.plot(info["xhat"][mask][i], info["cp"][mask][i], "-", color="0.75", lw=1.0,
                            label="incompressible" if col == "#1f6fd0" else None)
                ax.plot(info["xhat"][mask][i], info["cp"][mask][i] * f, ".-", color=col, ms=3, lw=1.2,
                        label=lab + (f"  (P–G, M∞ = {mach:.2f})" if mach > 0 else ""))
        cp_min0 = float(np.min(info["cp"]))
        mcrit = critical_mach(cp_min0)
        if mach > 0:
            cps = cp_critical(mach)
            ax.axhline(cps, color="#8e24aa", ls="-.", lw=1.3, label=f"sonic Cp* = {cps:.3f}")
            if cp_min0 * f < cps:
                ax.axhspan(cp_min0 * f * 1.05, cps, color="#8e24aa", alpha=0.10)
        if theory is not None:
            R, G = theory
            th = np.linspace(-math.pi, math.pi, 721)
            ax.plot(0.5 * (1.0 + np.cos(th)), 1.0 - (-2.0 * np.sin(th) + G / (2 * math.pi * R * U)) ** 2,
                    "k--", lw=1.4, label="exact, circular cylinder (incompressible)")
        ax.axhline(0.0, color="0.5", lw=0.8)
        ax.invert_yaxis()                                  # suction (negative Cp) up, as in aerodynamics
        ax.set_xlabel(info.get("xlabel", "x / c    (along the free stream; 0 = leading edge)"))
        ax.set_ylabel("Cp = 1 − V² / U∞²")
        ax.legend(loc="best", fontsize=8, framealpha=0.9)
        text = (
            f"U∞ = {U:g}   chord c = {c:.4g}   (analysing the largest of {info['n_bodies']} closed bod"
            f"{'y' if info['n_bodies'] == 1 else 'ies'})\n"
            f"Circulation  Γ = ∮V·dl = {g:+.4f}     Kutta–Joukowski:  L'/ρ = −U∞Γ = {-U * g:+.4f}"
            f"    Cl = −2Γ/(U∞c) = {info['cl_kj']:+.4f}\n"
            f"Pressure integration:  Cl = {info['cl']:+.4f}    Cd = {info['cd']:+.4f}"
            f"    (d'Alembert: Cd = 0;  Cl, Cd are L', D' / (½ρU∞²c))")
        if mach > 0:
            text += (f"\nPrandtl–Glauert, M∞ = {mach:.2f}, β = {pg_beta(mach):.3f}:  Cl = {info['cl_kj'] * f:+.4f}"
                     f"  (Cl₀/β),  Cp_min = {cp_min0 * f:+.3f}  (incompressible {cp_min0:+.3f})")
        if mcrit is not None:
            text += f"\nCritical Mach number (Cp_min₀/β = Cp*):  M_crit ≈ {mcrit:.3f}"
            if mach >= mcrit:
                text += "   — M∞ is above it: the flow is supersonic somewhere and the rule no longer holds"
        self.txt.set(text)
        self.canvas.draw_idle()


PANEL_SHAPES = ("NACA 4-digit airfoil", "Ellipse / circle", "Drawn polygon")
PROBE_MODES = ("Off – edit the flow", "Point probe – click for V, p, Cp", "Circle loop – centre, then radius",
               "Polygon loop – click corners")
PROBE_KEYS = ("off", "point", "circle", "polygon")
PROBE_HINTS = {
    "off": "Click places / drags elements. Pick a probe tool above to measure.",
    "point": "Click anywhere to read the flow there; drag the cross to sweep the probe along.",
    "circle": "Click the centre, then click a point on the circle. Flux and circulation are integrated numerically.",
    "polygon": "Click the corners; double-click or 'Finish loop' closes it. Esc cancels.",
}


def analytic_mask(bodies, X, Y):
    """True where (X, Y) is inside one of the analytic bodies (panel / Joukowski outlines)."""
    m = np.zeros(X.shape, dtype=bool)
    if bodies:
        pts = np.column_stack([X.ravel(), Y.ravel()])
        for b in bodies:
            m |= Path(b["poly"]).contains_points(pts).reshape(X.shape)
    return m


def near_body(bodies, x, y, span):
    """True if (x, y) is inside or within 2 % of the view of an analytic body's outline."""
    for b in bodies:
        P = b["poly"]
        if Path(P).contains_point((x, y)) or float(np.min(np.hypot(P[:, 0] - x, P[:, 1] - y))) < 0.02 * span:
            return True
    return False


class LiftWindow:
    """Separate window: lift coefficient against angle of attack of the selected airfoil."""

    def __init__(self, app):
        self.app = app
        self.res = None
        self.title = ""
        self.mach = 0.0
        self.top = tk.Toplevel(app.root)
        self.top.title("Lift vs angle of attack")
        self.top.geometry("780x640")
        self.fig = Figure(figsize=(7.4, 4.8), dpi=100, constrained_layout=True)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.top)
        bar = ttk.Frame(self.top)
        bar.pack(side="bottom", fill="x")
        ttk.Button(bar, text="Export (CSV)", command=self.export).pack(side="right", padx=8, pady=4)
        ttk.Button(bar, text="Recompute", command=app.refresh_lift).pack(side="right", pady=4)
        self.txt = tk.StringVar()
        ttk.Label(bar, textvariable=self.txt, justify="left", font=("TkFixedFont", 9),
                  padding=(8, 6)).pack(side="left", fill="x", expand=True)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.top.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        self.app.lift_win = None
        self.top.destroy()

    def export(self):
        if self.res is None:
            return
        path = filedialog.asksaveasfilename(parent=self.top, defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        names = list(self.res["curves"])
        np.savetxt(path, np.column_stack([self.res["alpha"]] + [self.res["curves"][k] for k in names]),
                   delimiter=",", header="alpha_deg," + ",".join(n.replace(",", ";") for n in names), comments="")

    def set_mach(self, mach):
        """Re-plot the last result with a new Mach number (no recomputation)."""
        self.mach = mach
        if self.res is not None:
            self.show(self.res, "", self.title, mach)

    def show(self, res, msg, title="", mach=None):
        ax = self.ax
        ax.clear()
        self.res = res
        self.title = title
        if mach is None:
            mach = self.mach
        self.mach = mach
        ax.grid(True, ls=":", alpha=0.4)
        if res is None:
            ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", fontsize=10, color="#555")
            ax.set_xticks([])
            ax.set_yticks([])
            self.txt.set("")
            self.canvas.draw_idle()
            return
        al = res["alpha"]
        styles = [("k", "-", None), ("#1f6fd0", "-", "o"), ("0.45", "--", None), ("#e08a00", "--", "s")]
        lines = []
        curves = dict(res["curves"])
        if mach > 0:                                       # Prandtl-Glauert: Cl = Cl0 / beta
            base = next((k for k in curves if k.startswith("Source panels")), next(iter(curves)))
            curves[f"{base.split(' (')[0]} ÷ β  (P–G, M∞ = {mach:.2f})"] = curves[base] * pg_factor(mach)
        plain = [(n, c) for n, c in curves.items() if "P–G" not in n]
        pgc = [(n, c) for n, c in curves.items() if "P–G" in n]
        for (name, cl), (col, ls, mk) in list(zip(plain, styles[:3])) + [(q, styles[3]) for q in pgc]:
            ax.plot(al, cl, color=col, ls=ls, marker=mk, ms=3.5, lw=1.6, label=name)
            ok = np.isfinite(cl)
            if ok.sum() > 2:
                s, c0 = np.polyfit(np.radians(al[ok]), cl[ok], 1)
                lines.append(f"{name[:34]:<34} slope = {s / (2 * math.pi):.3f} · 2π     α₀ = {math.degrees(-c0 / s):+.2f}°")
        if res["alpha_now"] is not None and np.isfinite(res["cl_now"]):
            ax.plot([res["alpha_now"]], [res["cl_now"]], "o", mfc="#e6194b", mec="k", ms=9, zorder=5,
                    label="current scene")
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axvline(0, color="0.5", lw=0.8)
        ax.set_xlabel("angle of attack  α = stream direction − chord direction  (°)")
        ax.set_ylabel("Cl = −2Γ / (U∞ c)")
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
        self.txt.set("\n".join(lines) + "\nPotential flow has no stall: real airfoils leave the line at high α."
                     + (f"\n{res['note']}" if res.get("note") else ""))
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
        self._draw = None              # corners of a polygon being drawn (None = not drawing)
        self._last_poly = None         # last drawn polygon (body-frame coordinates)
        self.lift_win = None
        self._abod = []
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
        self.drag_mode = "move"              # "move": the element's marker is dragged, "handle": its square handle
        self._hsign = 1.0                    # sign of a doublet while its handle is dragged
        self.probes = []                     # Probe objects
        self._presults = []                  # latest measurement of every probe
        self._psel = None                    # selected probe
        self._probe_drag = None              # point probe being dragged
        self._pdraw = None                   # corners of a polygon loop being drawn
        self._pcirc = None                   # centre of a circle loop waiting for its radius
        self._probe_arts = []
        self._last_probe_draw = 0.0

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
        tab_bd = ttk.Frame(nb, padding=6)
        nb.add(tab_bd, text="Bodies")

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

        wf = ttk.LabelFrame(tab_el, text="Solid wall – method of images", padding=6)
        wf.pack(fill="x", pady=(8, 0))
        self.v_wall = tk.BooleanVar(value=False)
        self.v_wimg = tk.BooleanVar(value=True)
        ttk.Checkbutton(wf, text="Wall on  (fluid on the left of its direction)", variable=self.v_wall,
                        command=self.toggle_wall).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(wf, text="Show the images", variable=self.v_wimg,
                        command=self.schedule_redraw).grid(row=1, column=0, sticky="w")
        ttk.Button(wf, text="Align with stream", command=self.align_wall).grid(row=1, column=1, sticky="e")
        wf.columnconfigure(0, weight=1)

        self.v_place = tk.BooleanVar(value=True)
        self.v_snap = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab_el, text="Click on the plot to place a new element", variable=self.v_place).pack(anchor="w", pady=(8, 0))
        ttk.Checkbutton(tab_el, text="Snap positions to a grid", variable=self.v_snap).pack(anchor="w")
        self.lbl_mode = ttk.Label(tab_el, text="", foreground="#0a5", wraplength=340, justify="left")
        self.lbl_mode.pack(anchor="w", pady=(6, 2))
        self.lbl_warn = ttk.Label(tab_el, text="", foreground="#b25b00", wraplength=340, justify="left")
        self.lbl_warn.pack(anchor="w")

        tf = ttk.Frame(tab_el)
        tf.pack(fill="both", expand=True)
        cols = ("n", "type", "strength", "x", "y", "angle", "expo")
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", height=6, selectmode="browse")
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
        self.v_mach = tk.DoubleVar(value=0.0)
        self.v_handles = tk.BooleanVar(value=True)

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
        chk("Drag handles (doublet, vortex, wall)", self.v_handles)
        ttk.Label(tab_dp, text="Background colour").pack(anchor="w", pady=(8, 0))
        bgc = ttk.Combobox(tab_dp, textvariable=self.v_bg, state="readonly",
                           values=list(BG_CHOICES))
        bgc.pack(fill="x")
        bgc.bind("<<ComboboxSelected>>", lambda e: self.schedule_redraw())
        mf = ttk.LabelFrame(tab_dp, text="Compressibility – Prandtl–Glauert", padding=6)
        mf.pack(fill="x", pady=(8, 0))
        ttk.Label(mf, text="Free-stream Mach number  M∞").pack(anchor="w")
        tk.Scale(mf, from_=0.0, to=MACH_MAX, resolution=0.01, orient="horizontal", variable=self.v_mach,
                 command=lambda s: self.on_mach_changed()).pack(fill="x")
        self.lbl_mach = ttk.Label(mf, text="", wraplength=330, justify="left", foreground="#444")
        self.lbl_mach.pack(anchor="w")
        ttk.Separator(tab_dp).pack(fill="x", pady=6)
        ttk.Label(tab_dp, text="View half-width L").pack(anchor="w")
        tk.Scale(tab_dp, from_=1, to=30, resolution=0.5, orient="horizontal", variable=self.v_L,
                 command=lambda s: self.on_L_changed()).pack(fill="x")
        ttk.Button(tab_dp, text="Reset view", command=self.reset_view).pack(fill="x", pady=(4, 0))
        ttk.Separator(tab_dp).pack(fill="x", pady=6)
        ttk.Button(tab_dp, text="Body analysis…  (Cp, circulation, lift, drag)",
                   command=self.open_body_window).pack(fill="x")

        self._build_bodies_tab(tab_bd)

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

        # ---- probes tab
        tab_pr = ttk.Frame(nb, padding=6)
        nb.add(tab_pr, text="Probes")
        self._build_probes_tab(tab_pr)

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
        self.root.bind("<Escape>", lambda e: self.on_escape())

        self.update_form_state()
        self._update_mach_label()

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
        self.sp_strength.config(state="disabled" if k == "wall" else "normal")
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
            kind = self.kind_key()
            e = Element(kind, float(self.v_strength.get()), float(self.v_x.get()),
                        float(self.v_y.get()), float(self.v_angle.get()),
                        float(Fraction(self.v_n.get().strip())))
            if self.sel is not None and self.sel < len(self.elements) and self.elements[self.sel].kind == kind:
                e = replace(self.elements[self.sel], strength=e.strength, x=e.x, y=e.y, angle=e.angle, n=e.n)
        except (ValueError, ZeroDivisionError):
            self.status.set("Please enter plain numbers in the element fields (n may be a fraction, e.g. 2/3).")
            return None
        if not all(math.isfinite(val) for val in (e.strength, e.x, e.y, e.angle, e.n)):
            self.status.set("Values must be finite numbers.")
            return None
        if e.kind in ("panel", "joukowski") and not 1e-3 <= e.strength <= 1e3:
            self.status.set("The size c of a body must lie between 0.001 and 1000.")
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
        self.write_body_form(e)

    def add_element(self, at=None):
        e = self.read_form()
        if e is None:
            return
        if at is not None:
            e.x, e.y = at
        if e.kind == "wall" and any(x.kind == "wall" for x in self.elements):
            self.status.set("A scene can have only one wall – select it in the table to move or turn it.")
            return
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
                i + 1, KIND_NAMES[e.kind], "–" if e.kind == "wall" else f"{e.strength:g}",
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
        self.v_wall.set(any(e.kind == "wall" for e in self.elements))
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
        L, desc, els, *extra = PRESETS[name]
        if extra and "probes" in extra[0]:
            self.probes = [replace(p) for p in extra[0]["probes"]]
            self._name_probes()
            self._psel = None
        self.v_preset.set(name)
        self.lbl_preset.config(text=desc)
        self._push_undo("load preset")
        self.elements = [replace(e) for e in els]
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
        pm = self._pmode()
        if pm != "off" and self._draw is None:                        # probe tool
            self._probe_press(ev, pm)
            return
        if self._draw is not None:                                    # drawing a polygon body
            if getattr(ev, "dblclick", False):
                self.finish_draw()
            else:
                self._draw.append((self.snap(ev.xdata), self.snap(ev.ydata)))
                self.status.set(f"Drawing: {len(self._draw)} corner(s). Double-click or 'Finish' closes the "
                                "shape; make the trailing edge a sharp corner if it should lift.")
                self.schedule_redraw()
            return
        hidx = self.pick_handle(ev)
        if hidx is not None:                                          # a square handle: turn / resize
            self._begin_drag(hidx, "handle")
            return
        idx = self.pick(ev)
        if idx is not None:
            self._begin_drag(idx, "move")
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
        if self._probe_drag is not None:
            if ev.inaxes is self.ax and ev.xdata is not None and time.time() - self._last_probe_draw > 0.03:
                p = self.probes[self._probe_drag]
                p.x, p.y = self.snap(ev.xdata), self.snap(ev.ydata)
                self.update_probes(only=self._probe_drag)
                self.refresh_probe_artists()
                self._last_probe_draw = time.time()
            return
        if self.drag_idx is not None:
            if ev.inaxes is self.ax and ev.xdata is not None and time.time() - self._last_drag_draw > 0.04:
                e = self.elements[self.drag_idx]
                if self.drag_mode == "handle":
                    self._apply_handle(self.drag_idx, e, ev.xdata, ev.ydata)
                else:
                    e.x, e.y = self.snap(ev.xdata), self.snap(ev.ydata)
                    self.v_x.set(f"{e.x:g}")
                    self.v_y.set(f"{e.y:g}")
                    self._sync_body_xy(e)
                self.redraw(fast=True)
                self._last_drag_draw = time.time()
            return
        if self._pcirc is not None and ev.inaxes is self.ax and ev.xdata is not None:
            r = math.hypot(self.snap(ev.xdata) - self._pcirc[0], self.snap(ev.ydata) - self._pcirc[1])
            self.status.set(f"Circle loop: centre ({self._pcirc[0]:g}, {self._pcirc[1]:g}), radius {r:.3f} – click to set.")
            return
        if ev.inaxes is self.ax and ev.xdata is not None and self.elements:
            psi, _phi, u, v = evaluate(self.elements, np.array([ev.xdata]), np.array([ev.ydata]))
            sp = math.hypot(u[0], v[0])
            if np.isfinite(sp):
                cp = ""
                U = math.hypot(*net_uniform(self.elements))
                if U > 1e-9:
                    cp = f"   |   Cp = {pg_factor(self._mach()) * (1.0 - (sp / U) ** 2):7.3f}"
                self.status.set(f"x = {ev.xdata:7.3f}   y = {ev.ydata:7.3f}   |   u = {u[0]:8.3f}   "
                                f"v = {v[0]:8.3f}   |V| = {sp:8.3f}   |   ψ = {psi[0]:8.3f}" + cp)

    def on_release(self, ev):
        if self._probe_drag is not None:
            self._probe_drag = None
            self.update_probes()
            self.refresh_probe_artists()
            return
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
        self.drag_mode = "move"
        if self._drag_snap is not None and self._drag_snap != self.elements:
            self._push_undo("move element", self._drag_snap)
        self._drag_snap = None
        self.refresh_tree(select=i)
        self.redraw()

    # ------------------------------------------------------------- drag handles
    def _handle_geometry(self):
        """(U, chi, r0, g0, reach): stream speed / direction and the handle offsets for the current view."""
        (a0, a1), _ = self.view
        span = a1 - a0
        U, chi = stream_reference(self.elements)
        return U, chi, 0.05 * span, 0.04 * span, 0.18 * span

    def handle_points(self):
        """[(element index, x, y)] of the square handles of the doublets, vortices and the wall."""
        if not self.v_handles.get():
            return []
        U, chi, r0, g0, reach = self._handle_geometry()
        out = []
        for i, e in enumerate(self.elements):
            if e.kind == "doublet":
                out.append((i, *doublet_handle(e, U, r0)))
            elif e.kind == "vortex":
                out.append((i, *vortex_handle(e, U, chi, g0)))
            elif e.kind == "wall":
                out.append((i, *wall_handle(e, reach)))
        return out

    def pick_handle(self, ev):
        """Index of the element whose handle is under the mouse (and nearer than the element's own marker)."""
        best, bd = None, 10.0
        for i, hx, hy in self.handle_points():
            e = self.elements[i]
            hxp, hyp = self.ax.transData.transform((hx, hy))
            exp_, eyp = self.ax.transData.transform((e.x, e.y))
            dh = math.hypot(hxp - ev.x, hyp - ev.y)
            dm = math.hypot(exp_ - ev.x, eyp - ev.y)
            if dh < bd and dh <= dm:
                best, bd = i, dh
        return best

    def _begin_drag(self, idx, mode):
        self.drag_idx, self.drag_mode = idx, mode
        self._drag_snap = self._copy_elements()
        e = self.elements[idx]
        self._hsign = -1.0 if e.strength < 0 else 1.0
        self.refresh_tree(select=idx)
        self.write_form(e)
        self.redraw(fast=True)

    def _apply_handle(self, i, e, mx, my):
        """Move the element's parameters to where its handle was dragged."""
        U, chi, r0, g0, _reach = self._handle_geometry()
        snap = bool(self.v_snap.get())
        if e.kind == "doublet":
            ang, lam = doublet_from_handle(e, U, r0, mx, my, self._hsign)
            ang, lam = (normalise_angle(round(ang / 5.0) * 5.0), round(lam, 2)) if snap else (round(ang, 1), round(lam, 4))
            e.angle, e.strength = ang, lam
            self.status.set(f"Doublet #{i + 1}: axis {ang:g}°,  λ = {lam:.4g}  →  cylinder radius R = √(λ/U∞) = "
                            f"{math.sqrt(abs(lam) / U):.3g}" + ("" if U != 1.0 or net_uniform(self.elements) != (0.0, 0.0)
                                                              else "  (no stream: U∞ taken as 1)"))
        elif e.kind == "vortex":
            G = vortex_from_handle(e, U, chi, g0, mx, my)
            G = round(G * 2.0) / 2.0 if snap else round(G, 3)
            e.strength = G
            self.status.set(f"Vortex #{i + 1}: Γ = {G:g}  →  with the stream, a stagnation point "
                            f"{abs(G) / (TWO_PI * U):.3g} {'left' if G >= 0 else 'right'} of the vortex "
                            "(left/right of the stream direction)")
        elif e.kind == "wall":
            ang = wall_from_handle(e, mx, my)
            e.angle = normalise_angle(round(ang / 5.0) * 5.0) if snap else round(ang, 1)
            self.status.set(f"Wall #{i + 1}: direction {e.angle:g}° (fluid on its left)")
        self.v_strength.set(f"{e.strength:g}")
        self.v_angle.set(f"{e.angle:g}")

    # ------------------------------------------------------------- solid wall
    def toggle_wall(self):
        has = any(e.kind == "wall" for e in self.elements)
        if self.v_wall.get() and not has:
            U, chi = stream_reference(self.elements)
            chi = chi if net_uniform(self.elements) != (0.0, 0.0) else 0.0
            (a0, a1), (b0, b1) = self.view
            half = 0.5 * (a1 - a0)
            nx, ny = -math.sin(chi), math.cos(chi)                   # fluid side, so the wall sits below / right of the centre
            px = 0.5 * (a0 + a1) - 0.55 * half * nx
            py = 0.5 * (b0 + b1) - 0.55 * half * ny
            e = Element("wall", 1.0, self.snap(px), self.snap(py), round(math.degrees(chi), 6))
            self._push_undo("add wall")
            self.elements.append(e)
            self.refresh_tree(select=len(self.elements) - 1)
            self.write_form(e)
            self.status.set("Wall added: drag its marker to move it, its square handle to turn it. "
                            "The hatched side is solid; hollow markers are the images.")
        elif not self.v_wall.get() and has:
            self._push_undo("remove wall")
            self.elements = [e for e in self.elements if e.kind != "wall"]
            self.refresh_tree(select=None)
        self.redraw()

    def align_wall(self):
        wi = next((i for i, e in enumerate(self.elements) if e.kind == "wall"), None)
        if wi is None:
            self.status.set("There is no wall – switch 'Wall on' first.")
            return
        if net_uniform(self.elements) == (0.0, 0.0):
            self.status.set("There is no uniform stream to align the wall with.")
            return
        _, chi = stream_reference(self.elements)
        self._push_undo("align wall")
        self.elements[wi] = replace(self.elements[wi], angle=round(math.degrees(chi), 6))
        self.refresh_tree(select=wi)
        self.write_form(self.elements[wi])
        self.redraw()

    # ------------------------------------------------------------- compressibility
    def _mach(self):
        try:
            return min(max(float(self.v_mach.get()), 0.0), MACH_MAX)
        except (tk.TclError, ValueError):
            return 0.0

    def _update_mach_label(self):
        m = self._mach()
        if m <= 0.0:
            txt = ("Incompressible (M∞ = 0).  Move the slider to scale Cp and Cl by 1/β, β = √(1 − M∞²). "
                   "The streamlines stay those of the incompressible flow.")
        else:
            f = pg_factor(m)
            txt = (f"β = √(1 − M∞²) = {pg_beta(m):.3f}   →   Cp = {f:.3f}·Cp₀,   Cl = {f:.3f}·Cl₀.  "
                   "Applies to the Cp map, the probes, the body analysis and the lift curve.")
            if m >= 0.7:
                txt += "  Above M∞ ≈ 0.7 the rule is only qualitative."
        self.lbl_mach.config(text=txt)

    def on_mach_changed(self):
        if not self._ready:
            return
        m = self._mach()
        self._update_mach_label()
        if m > 0.0 and self.v_bg.get() == "None":
            self.v_bg.set(BG_CHOICES[2])
            self.status.set("Background switched to the pressure coefficient so that the Mach number shows.")
        if self.lift_win is not None:
            self.lift_win.set_mach(m)
        self.schedule_redraw()

    # ------------------------------------------------------------- probes
    def _build_probes_tab(self, tab):
        self.v_pmode = tk.StringVar(value=PROBE_MODES[0])
        self.v_rho = tk.StringVar(value="1.225")
        self.v_pinf = tk.StringVar(value="101325")
        mf = ttk.LabelFrame(tab, text="Probe tool", padding=6)
        mf.pack(fill="x")
        for text in PROBE_MODES:
            ttk.Radiobutton(mf, text=text, value=text, variable=self.v_pmode, command=self.on_pmode).pack(anchor="w")
        self.lbl_phint = ttk.Label(mf, text=PROBE_HINTS["off"], wraplength=330, justify="left", foreground="#0a5")
        self.lbl_phint.pack(anchor="w", pady=(4, 0))
        bf = ttk.Frame(mf)
        bf.pack(fill="x", pady=(4, 0))
        ttk.Button(bf, text="Finish loop", command=self.finish_ploop).pack(side="left", expand=True, fill="x")
        ttk.Button(bf, text="Cancel (Esc)", command=self.on_escape).pack(side="left", expand=True, fill="x", padx=(3, 0))

        ff = ttk.LabelFrame(tab, text="Fluid (for the pressure)", padding=6)
        ff.pack(fill="x", pady=(6, 0))
        ttk.Label(ff, text="Density ρ∞").grid(row=0, column=0, sticky="w")
        ttk.Label(ff, text="Pressure p∞").grid(row=1, column=0, sticky="w")
        for r, var in ((0, self.v_rho), (1, self.v_pinf)):
            en = ttk.Entry(ff, textvariable=var, width=12)
            en.grid(row=r, column=1, sticky="we", pady=1)
            en.bind("<Return>", lambda e: self.update_probes())
            en.bind("<FocusOut>", lambda e: self.update_probes())
        ttk.Label(ff, text="p = p∞ + Cp·½ρU∞²   (kg/m³, Pa for U∞ in m/s)", foreground="#444").grid(
            row=2, column=0, columnspan=2, sticky="w")
        ff.columnconfigure(1, weight=1)

        tf = ttk.Frame(tab)
        tf.pack(fill="x", pady=(6, 0))
        self.ptree = ttk.Treeview(tf, columns=("name", "what"), show="headings", height=5, selectmode="browse")
        self.ptree.heading("name", text="Probe")
        self.ptree.heading("what", text="Result")
        self.ptree.column("name", width=52, stretch=False)
        self.ptree.column("what", width=250, stretch=True)
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.ptree.yview)
        self.ptree.configure(yscrollcommand=sb.set)
        self.ptree.pack(side="left", fill="x", expand=True)
        sb.pack(side="left", fill="y")
        self.ptree.bind("<<TreeviewSelect>>", self.on_ptree_select)
        self.ptree.bind("<Delete>", lambda e: self.delete_probe())
        rb = ttk.Frame(tab)
        rb.pack(fill="x", pady=(3, 0))
        ttk.Button(rb, text="Delete", command=self.delete_probe).pack(side="left", expand=True, fill="x")
        ttk.Button(rb, text="Clear all", command=self.clear_probes).pack(side="left", expand=True, fill="x", padx=3)
        ttk.Button(rb, text="Export CSV…", command=self.export_probes).pack(side="left", expand=True, fill="x")
        self.ptext = tk.Text(tab, height=12, width=44, font=("TkFixedFont", 9), wrap="word", state="disabled",
                             relief="flat", background="#f4f4f4")
        self.ptext.pack(fill="both", expand=True, pady=(6, 0))

    def _pmode(self):
        try:
            return PROBE_KEYS[PROBE_MODES.index(self.v_pmode.get())]
        except ValueError:
            return "off"

    def on_pmode(self):
        mode = self._pmode()
        self._pdraw = None
        self._pcirc = None
        if mode != "off" and self._draw is not None:
            self._draw = None
        self.lbl_phint.config(text=PROBE_HINTS[mode])
        self.status.set(PROBE_HINTS[mode])
        self.refresh_probe_artists()

    def on_escape(self):
        if self._pdraw is not None or self._pcirc is not None:
            self._pdraw = None
            self._pcirc = None
            self.status.set("Loop cancelled.")
            self.refresh_probe_artists()
        elif self._draw is not None:
            self.cancel_draw()
        elif self._pmode() != "off":
            self.v_pmode.set(PROBE_MODES[0])
            self.on_pmode()

    def _next_pname(self, prefix):
        nums = [int(p.name[1:]) for p in self.probes if p.name.startswith(prefix) and p.name[1:].isdigit()]
        return f"{prefix}{max(nums, default=0) + 1}"

    def _name_probes(self):
        for p in self.probes:
            p.name = ""
        for p in self.probes:
            p.name = self._next_pname("P" if p.kind == "point" else "L")

    def _pick_probe(self, ev):
        best, bd = None, 12.0
        for k, p in enumerate(self.probes):
            if p.kind != "point":
                continue
            px, py = self.ax.transData.transform((p.x, p.y))
            d = math.hypot(px - ev.x, py - ev.y)
            if d < bd:
                best, bd = k, d
        return best

    def _probe_press(self, ev, mode):
        x, y = self.snap(ev.xdata), self.snap(ev.ydata)
        if mode == "point":
            k = self._pick_probe(ev)
            if k is None:
                self.probes.append(Probe("point", x, y, name=self._next_pname("P")))
                k = len(self.probes) - 1
                self._presults.append(None)
            self._probe_drag = k
            self._psel = k
            self.update_probes(only=k)
            self.refresh_probe_artists()
        elif mode == "circle":
            if self._pcirc is None:
                self._pcirc = (x, y)
                self.status.set(f"Circle loop: centre ({x:g}, {y:g}) – now click a point on the circle.")
            else:
                r = math.hypot(x - self._pcirc[0], y - self._pcirc[1])
                if r < 1e-9:
                    self.status.set("The radius is zero – click somewhere else.")
                    return
                self.probes.append(Probe("circle", self._pcirc[0], self._pcirc[1], r, name=self._next_pname("L")))
                self._pcirc = None
                self._psel = len(self.probes) - 1
                self.update_probes()
            self.refresh_probe_artists()
        elif mode == "polygon":
            if getattr(ev, "dblclick", False):
                self.finish_ploop()
                return
            if self._pdraw is None:
                self._pdraw = []
            self._pdraw.append((x, y))
            self.status.set(f"Polygon loop: {len(self._pdraw)} corner(s) – double-click or 'Finish loop' to close it.")
            self.refresh_probe_artists()

    def finish_ploop(self):
        if self._pmode() != "polygon" or not self._pdraw:
            self.status.set("Not drawing a polygon loop – choose the polygon tool and click some corners.")
            return
        pts = [self._pdraw[0]]
        for q in self._pdraw[1:]:                                    # a double-click repeats the last corner
            if math.hypot(q[0] - pts[-1][0], q[1] - pts[-1][1]) > 1e-9:
                pts.append(q)
        P = np.array(pts, float)
        if len(P) < 3 or abs(poly_props(P)[0]) < 1e-9:
            self.status.set("A loop needs at least three corners that enclose some area – keep clicking.")
            return
        self.probes.append(Probe("polygon", pts=tuple(float(v) for v in P.ravel()), name=self._next_pname("L")))
        self._pdraw = None
        self._psel = len(self.probes) - 1
        self.update_probes()
        self.refresh_probe_artists()

    def cancel_pdraw(self):
        self.on_escape()

    def delete_probe(self):
        if self._psel is None or self._psel >= len(self.probes):
            return
        del self.probes[self._psel]
        self._presults = []
        self._psel = None
        self.update_probes()
        self.refresh_probe_artists()

    def clear_probes(self):
        self.probes = []
        self._presults = []
        self._psel = None
        self.update_probes()
        self.refresh_probe_artists()

    def on_ptree_select(self, _evt=None):
        sel = self.ptree.selection()
        if not sel:
            return
        k = int(sel[0])
        if k < len(self.probes) and k != self._psel:
            self._psel = k
            self._show_probe_text()
            self.refresh_probe_artists()

    def _fluid(self):
        try:
            rho, pinf = float(self.v_rho.get()), float(self.v_pinf.get())
            if rho > 0 and math.isfinite(rho) and math.isfinite(pinf):
                return rho, pinf
        except ValueError:
            pass
        self.status.set("ρ∞ must be a positive number and p∞ a number – using 1.225 and 101325.")
        return 1.225, 101325.0

    def _measure(self, p, mach, rho, pinf):
        if not self.elements:
            return None
        try:
            if p.kind == "point":
                return probe_point(self.elements, p.x, p.y, mach, rho, pinf, list(self._anim_bodies))
            return loop_integrals(self.elements, p.outline())
        except Exception:                                           # a bad probe must not break the plot
            import traceback
            traceback.print_exc()
            return None

    def update_probes(self, only=None):
        """Measure the probes (all, or just index `only`) and refresh the table and the text."""
        n = len(self.probes)
        if len(self._presults) != n:
            self._presults, only = [None] * n, None
        mach = self._mach()
        rho, pinf = self._fluid()
        for k in (range(n) if only is None else [only]):
            self._presults[k] = self._measure(self.probes[k], mach, rho, pinf)
        self.ptree.delete(*self.ptree.get_children())
        for k, (p, r) in enumerate(zip(self.probes, self._presults)):
            if r is None:
                what = "–"
            elif p.kind == "point":
                what = f"|V| = {r['speed']:.3f}" + (f"   Cp = {r['cp']:+.3f}" if r.get("cp") is not None else "")
            else:
                what = f"Γ = {r['gamma']:+.4f}   Q = {r['flux']:+.4f}"
            self.ptree.insert("", "end", iid=str(k), values=(p.name, what))
        if self._psel is not None and self._psel < n:
            self.ptree.selection_set(str(self._psel))
        self._show_probe_text()

    def _show_probe_text(self):
        k = self._psel if self._psel is not None and self._psel < len(self.probes) else None
        if k is None:
            txt = ("No probe selected." if self.probes else
                   "No probes yet. Choose a tool above and click in the plot.")
        elif k < len(self._presults):
            txt = format_probe(self.probes[k], self._presults[k], self._mach())
        else:
            txt = ""
        self.ptext.config(state="normal")
        self.ptext.delete("1.0", "end")
        self.ptext.insert("1.0", txt)
        self.ptext.config(state="disabled")

    def export_probes(self):
        if not self.probes:
            self.status.set("No probes to export.")
            return
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".csv", initialdir=self._last_dir,
                                            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        rows = []
        for p, r in zip(self.probes, self._presults):
            r = r or {}
            rows.append([p.name, p.kind, p.x if p.kind != "polygon" else "", p.y if p.kind != "polygon" else "",
                         p.r if p.kind == "circle" else "", r.get("u", ""), r.get("v", ""), r.get("speed", ""),
                         r.get("cp", ""), r.get("p", ""), r.get("gamma", ""), r.get("exp_gamma", ""),
                         r.get("flux", ""), r.get("exp_flux", "")])
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["probe", "kind", "x", "y", "r", "u", "v", "speed", "Cp", "p", "circulation",
                            "enclosed_circulation", "flux", "enclosed_flux"])
                w.writerows(rows)
        except OSError as exc:
            messagebox.showerror("Could not export", f"{path}\n\n{exc}")

    def refresh_probe_artists(self):
        """Redraw only the probe overlays (the flow underneath is not recomputed)."""
        for a in self._probe_arts:
            try:
                a.remove()
            except Exception:
                pass
        self._draw_probes(self.ax)
        self.canvas.draw_idle()

    def _draw_probes(self, ax):
        arts = self._probe_arts = []
        col, sel = "#c2185b", "#5e35b1"
        box = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75)
        for k, p in enumerate(self.probes):
            c = sel if k == self._psel else col
            lw = 2.8 if k == self._psel else 1.9
            if p.kind == "point":
                arts += ax.plot([p.x], [p.y], marker="+", ms=15, mew=lw, color=c, ls="", zorder=9)
                arts += ax.plot([p.x], [p.y], marker="o", ms=5, mfc="none", mec=c, mew=1.2, ls="", zorder=9)
            else:
                P = p.outline()
                arts += ax.plot(np.append(P[:, 0], P[0, 0]), np.append(P[:, 1], P[0, 1]), "-", color=c, lw=lw, zorder=9)
            qx, qy = p.anchor()
            arts.append(ax.text(qx, qy, ("  " + p.name) if p.kind == "point" else p.name + " ↺", color=c, fontsize=9,
                                fontweight="bold", ha="left", va="bottom", clip_on=True, zorder=9.5, bbox=box))
        if self._pdraw:
            P = np.array(self._pdraw)
            arts += ax.plot(P[:, 0], P[:, 1], "o--", color=col, ms=4, lw=1.4, zorder=9)
        if self._pcirc is not None:
            arts += ax.plot([self._pcirc[0]], [self._pcirc[1]], "x", color=col, ms=9, mew=2, zorder=9)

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
        abod = analytic_bodies(els)
        base = (singular_mask(els, Xr, Yr, 1.5 * hr) | wedge_mask(els, Xr, Yr, hr) | analytic_mask(abod, Xr, Yr)
                | wall_mask(els, Xr, Yr, hr))
        pm = np.ma.masked_where(base | cut_mask(els, Xr, Yr, hr, "psi") | ~np.isfinite(psi), psi)
        fm = np.ma.masked_where(base | cut_mask(els, Xr, Yr, hr, "phi") | ~np.isfinite(phi), phi)
        rp = level_range(pm, self.v_npsi.get())
        rf = level_range(fm, self.v_nphi.get())
        # psi of a source and phi of a vortex are multi-valued: they jump by m (resp. Gamma) across
        # the branch cut.  If the contour step divides those jumps exactly, a line that meets the
        # cut continues on the other side at another contour level, so the lines join up
        # (this is what makes a spiral look continuous).
        jp = [e.signed for e in els if e.kind in ("source", "sink")]
        jf = [e.strength for e in els if e.kind == "vortex"] + [b["gamma"] for b in abod if abs(b["gamma"]) > 1e-9]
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
        self.lbl_warn.config(text="\n".join(scene_warnings(els)))
        if not els:
            ax.set_title("Add an element to begin")
            self._draw_preview(ax)
            self._draw_probes(ax)
            self.update_probes()
            self._abod = []
            self._update_body_info([])
            self._update_body_window(els, None, [], [], fast)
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
        abod = analytic_bodies(els)                      # panel / Joukowski bodies bring their own outline
        amask = analytic_mask(abod, X, Y)
        wmask = wall_mask(els, X, Y, h)
        wall = wall_of(els)
        self._abod = abod

        # ---- stagnation points, dividing streamlines, closed bodies
        stags, paths, bodies, all_bodies = [], [], [], []
        vel = None
        if (self.v_div.get() or self.v_shade.get() or (self.body_win is not None and not fast)
                or (self.v_anim.get() != "Off" and not fast)):
            vel = make_scalar_velocity(els)
            box = (xl0, xl1, yl0, yl1)
            singulars = [(e.x, e.y) for e in els if e.is_singular]
            stags = find_stagnation(vel, np.where(sing | amask | wmask, np.nan, speed), X, Y, box, span, singulars)
            if abod:
                stags = [s for s in stags if not near_body(abod, s[0], s[1], span)]
            if wall is not None:                             # the mirror-image stagnation points lie behind the wall
                stags = [s for s in stags if wall_side(wall, s[0], s[1]) > -1e-3 * span]
            if stags:
                ds = span / (60.0 if fast else 110.0)
                ext = (xl0 - 0.05 * span, xl1 + 0.05 * span, yl0 - 0.05 * span, yl1 + 0.05 * span)
                paths = trace_dividing_streamlines(vel, stags, ext, span, ds, singulars,
                                                   int(6 * span / ds) + 100)
                all_bodies = find_bodies(paths)
                if self.v_shade.get():
                    bodies = all_bodies

        body = amask.copy()
        if bodies:
            pts = np.column_stack([X.ravel(), Y.ravel()])
            for poly in bodies:
                poly = poly[:: max(1, len(poly) // 400)]
                body |= Path(poly).contains_points(pts).reshape(X.shape)
        base = sing | body | wedge_mask(els, X, Y, h) | wmask | ~np.isfinite(psi)

        # ---- background colour map
        bg = self.v_bg.get()
        mach = self._mach()
        fac = pg_factor(mach)
        sonic_line = False
        if bg != "None":
            bgv, label, cmap = speed, "|V|", "viridis"
            uinf = math.hypot(*net_uniform(els))
            cp_field = fac * (1.0 - (speed / uinf) ** 2) if uinf > 1e-9 else None
            cp_label = "Cp = 1 − V²/U∞²" if mach <= 0.0 else f"Cp  (Prandtl–Glauert, M∞ = {mach:.2f})"
            if bg.startswith("Pressure"):
                if cp_field is not None:
                    bgv, label, cmap = cp_field, cp_label, "coolwarm"
                else:
                    self.status.set("Cp needs a net uniform flow U∞ – showing speed instead.")
            elif bg.startswith("Local Mach"):
                if cp_field is None:
                    self.status.set("The local Mach number needs a net uniform flow U∞ – showing speed instead.")
                elif mach <= 0.0:
                    self.status.set("The local Mach number needs M∞ > 0 (Display tab, Mach slider) – showing Cp instead.")
                    bgv, label, cmap = cp_field, cp_label, "coolwarm"
                else:
                    bgv, label, cmap = local_mach(cp_field, mach), f"local Mach number  (M∞ = {mach:.2f})", "magma"
                    sonic_line = True
            bm = np.ma.masked_where(base | ~np.isfinite(bgv), bgv)
            vals = np.ma.compressed(bm)
            if vals.size > 20:
                lo, hi = np.percentile(vals, [2, 98])
                if label.startswith("Cp"):
                    hi = min(hi, fac)
                if label == "|V|" or label.startswith("local Mach"):
                    lo = max(0.0, lo)
                if hi - lo > 1e-12:
                    cf = ax.contourf(X, Y, bm, levels=np.linspace(lo, hi, 26), cmap=cmap,
                                     extend="both", alpha=0.75, zorder=1)
                    self.cbar = self.fig.colorbar(cf, ax=ax, shrink=0.8, pad=0.02, label=label)
                if sonic_line:
                    if vals.min() < 1.0 < vals.max():
                        ax.contour(X, Y, bm, levels=[1.0], colors="#00e5ff", linewidths=2.4, zorder=3)
                    else:
                        sonic_line = False

        # ---- closed bodies
        for poly in bodies:
            ax.fill(poly[:, 0], poly[:, 1], facecolor="0.72", edgecolor="none", zorder=2.5)
        for b in abod:
            P = b["poly"]
            if self.v_shade.get():
                ax.fill(P[:, 0], P[:, 1], facecolor="0.72", edgecolor="none", zorder=2.5)
            ax.plot(np.append(P[:, 0], P[0, 0]), np.append(P[:, 1], P[0, 1]), color="k", lw=1.8, zorder=4,
                    solid_joinstyle="round")

        # ---- solid walls of corner / power-law flows
        for e in els:
            if e.kind == "corner":
                self._draw_wedge(ax, e, span)

        # ---- solid wall (method of images): hatched solid side, the wall itself, and the images
        if wall is not None:
            px, py, dx, dy = wall
            far = 4.0 * span
            nx, ny = -dy, dx
            ax.fill([px - far * dx, px + far * dx, px + far * dx - far * nx, px - far * dx - far * nx],
                    [py - far * dy, py + far * dy, py + far * dy - far * ny, py - far * dy - far * ny],
                    facecolor="0.88", edgecolor="0.55", hatch="//", linewidth=0, zorder=5.5)
            ax.plot([px - far * dx, px + far * dx], [py - far * dy, py + far * dy], color="0.15", lw=3.2,
                    solid_capstyle="butt", zorder=5.6)
            if self.v_wimg.get():
                for ie in image_elements(els):
                    if ie.kind == "doublet":
                        col = MARKER_COLOR["doublet"]
                        ax.plot(ie.x, ie.y, "D", ms=10, mfc="none", mec=col, mew=1.8, zorder=7.5)
                        d = 0.07 * span * (1 if ie.strength >= 0 else -1)
                        a_ = math.radians(ie.angle)
                        ax.add_patch(FancyArrowPatch((ie.x, ie.y), (ie.x + d * math.cos(a_), ie.y + d * math.sin(a_)),
                                                     arrowstyle="-|>", mutation_scale=10, shrinkA=2, shrinkB=2,
                                                     color=col, lw=1.8, ls="--", zorder=7.5, clip_on=True))
                    else:
                        if ie.kind == "vortex":
                            col, sym = MARKER_COLOR["vortex"], ("↺" if ie.strength >= 0 else "↻")
                        else:
                            col = MARKER_COLOR["source" if ie.signed >= 0 else "sink"]
                            sym = "+" if ie.signed >= 0 else "−"
                        ax.plot(ie.x, ie.y, "o", ms=16, mfc="none", mec=col, mew=2.0, zorder=7.5)
                        ax.text(ie.x, ie.y, sym, color=col, ha="center", va="center", fontsize=11, fontweight="bold",
                                zorder=7.6, clip_on=True)
                for b in abod:
                    if b["imaged"]:
                        xm, ym = wall_mirror(wall, b["poly"][:, 0], b["poly"][:, 1])
                        ax.plot(np.append(xm, xm[0]), np.append(ym, ym[0]), "--", color="0.2", lw=1.3, zorder=7.5)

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
            for b in abod:
                for sx, sy in surface_stagnation(b):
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
            elif e.kind == "wall":
                ax.plot(e.x, e.y, "h", ms=12, mfc=MARKER_COLOR["wall"], mec="k", zorder=7.7)
            elif e.kind in ("panel", "joukowski"):
                ax.plot(e.x, e.y, "P", ms=10, mfc=MARKER_COLOR[e.kind], mec="k", zorder=7)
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

        # ---- drag handles (doublet axis / radius, vortex circulation, wall direction)
        for i, hx, hy in self.handle_points():
            e = els[i]
            col = MARKER_COLOR[e.kind]
            ax.plot([e.x, hx], [e.y, hy], "--", color=col, lw=1.3, alpha=0.75, zorder=7)
            ax.plot(hx, hy, "s", ms=9 if i == self.sel else 8, mfc="white", mec=col, mew=2.2, zorder=8)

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
        if self.v_div.get() and (stags or any(surface_stagnation(b) for b in abod)):
            handles.append(Line2D([], [], marker="o", mfc="w", mec="k", ls="", label="stagnation point"))
        if wall is not None and self.v_wimg.get():
            handles.append(Line2D([], [], marker="o", mfc="none", mec="0.25", mew=1.6, ls="", label="image behind the wall"))
        if sonic_line:
            handles.append(Line2D([], [], color="#00e5ff", lw=2.4, label="sonic line  M = 1"))
        if handles:
            ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.85)
        names = []
        for k in KIND_NAMES:
            n = sum(1 for e in els if e.kind == k)
            if n:
                names.append(KIND_NAMES[k] + (f" ×{n}" if n > 1 else ""))
        ax.set_title(" + ".join(names), fontsize=11)

        self._draw_preview(ax)
        ax.set_xlim(xl0, xl1)
        ax.set_ylim(yl0, yl1)
        self._update_body_info(abod)
        self._update_body_window(els, vel, all_bodies, abod, fast)
        if not fast:
            self._anim_bodies = ([Path(p[:: max(1, len(p) // 400)]) for p in all_bodies]
                                 + [Path(b["poly"]) for b in abod])
        self._draw_probes(ax)
        if not fast:
            self.update_probes()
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
        return [replace(e) for e in self.elements]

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
            "mach": round(self._mach(), 4), "show_images": bool(self.v_wimg.get()), "handles": bool(self.v_handles.get()),
            "view": [[float(a) for a in self.view[0]], [float(a) for a in self.view[1]]],
        }
        animation = {
            "mode": self.v_anim.get(), "speed": float(self.v_aspeed.get()),
            "n_particles": int(self.v_apart.get()), "trail": int(self.v_atrail.get()),
            "rake": bool(self.v_rake.get()), "rake_n": int(self.v_rake_n.get()),
            "dye_points": [[float(x), float(y)] for x, y in self.anim.manual],
        }
        rho, pinf = self._fluid()
        return scenario_dict(self.elements, display, animation, title=self.v_preset.get(), probes=self.probes,
                             fluid={"rho": rho, "p_inf": pinf})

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
                         ("n_potential_lines", self.v_nphi), ("mach", self.v_mach),
                         ("show_images", self.v_wimg), ("handles", self.v_handles)):
            if key in d:
                var.set(d[key])
        self._update_mach_label()
        if sc.get("probes") is not None:
            self.probes = sc["probes"]
            self._name_probes()
            self._psel = None
            self._presults = []
        for key, var in (("rho", self.v_rho), ("p_inf", self.v_pinf)):
            if key in sc.get("fluid", {}):
                var.set(f"{sc['fluid'][key]:g}")
        if self.lift_win is not None:
            self.lift_win.set_mach(self._mach())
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
    # --------------------------------------------------------- Bodies tab
    def _build_bodies_tab(self, tab):
        self.v_pshape = tk.StringVar(value=PANEL_SHAPES[0])
        self.v_pcode = tk.StringVar(value="2412")
        self.v_psize = tk.StringVar(value="2")
        self.v_px, self.v_py = tk.StringVar(value="0"), tk.StringVar(value="0")
        self.v_pang = tk.StringVar(value="-6")
        self.v_pnpan = tk.StringVar(value="100")
        self.v_pkutta = tk.BooleanVar(value=True)
        self.v_jc, self.v_jeps, self.v_jkap = tk.StringVar(value="1"), tk.StringVar(value="0.1"), tk.StringVar(value="0.06")
        self.v_jx, self.v_jy = tk.StringVar(value="0"), tk.StringVar(value="0")
        self.v_jang = tk.StringVar(value="-8")
        self.v_jkutta = tk.BooleanVar(value=True)
        self.v_binfo = tk.StringVar(value="")

        def entry(parent, r, c, var, apply):
            en = ttk.Entry(parent, textvariable=var, width=8)
            en.grid(row=r, column=c, sticky="we", padx=(0, 6), pady=1)
            en.bind("<Return>", lambda ev: apply())
            return en

        pf = ttk.LabelFrame(tab, text="Source-panel body", padding=6)
        pf.pack(fill="x")
        ttk.Label(pf, text="Shape").grid(row=0, column=0, sticky="w")
        cb = ttk.Combobox(pf, textvariable=self.v_pshape, values=PANEL_SHAPES, state="readonly", width=22)
        cb.grid(row=0, column=1, columnspan=3, sticky="we", pady=1)
        cb.bind("<<ComboboxSelected>>", lambda ev: self.on_pshape_changed())
        self.lbl_pcode = ttk.Label(pf, text="NACA code (e.g. 2412)")
        self.lbl_pcode.grid(row=1, column=0, sticky="w")
        entry(pf, 1, 1, self.v_pcode, self.apply_panel_body)
        ttk.Label(pf, text="Chord / size c").grid(row=1, column=2, sticky="w")
        entry(pf, 1, 3, self.v_psize, self.apply_panel_body)
        ttk.Label(pf, text="x").grid(row=2, column=0, sticky="w")
        entry(pf, 2, 1, self.v_px, self.apply_panel_body)
        ttk.Label(pf, text="y").grid(row=2, column=2, sticky="w")
        entry(pf, 2, 3, self.v_py, self.apply_panel_body)
        ttk.Label(pf, text="Rotation (° CCW)").grid(row=3, column=0, sticky="w")
        entry(pf, 3, 1, self.v_pang, self.apply_panel_body)
        ttk.Label(pf, text="Panels").grid(row=3, column=2, sticky="w")
        entry(pf, 3, 3, self.v_pnpan, self.apply_panel_body)
        ttk.Checkbutton(pf, text="Kutta condition (sharp trailing edge → lift)", variable=self.v_pkutta,
                        command=self.apply_panel_body).grid(row=4, column=0, columnspan=4, sticky="w")
        bf = ttk.Frame(pf)
        bf.grid(row=5, column=0, columnspan=4, sticky="we", pady=(4, 0))
        ttk.Button(bf, text="Add body", command=self.add_panel_body).pack(side="left", expand=True, fill="x")
        ttk.Button(bf, text="Apply to selected", command=self.apply_panel_body).pack(side="left", expand=True,
                                                                                     fill="x", padx=(3, 0))
        df = ttk.Frame(pf)
        df.grid(row=6, column=0, columnspan=4, sticky="we", pady=(3, 0))
        ttk.Button(df, text="Draw polygon…", command=self.start_draw).pack(side="left", expand=True, fill="x")
        ttk.Button(df, text="Finish", command=self.finish_draw).pack(side="left", expand=True, fill="x", padx=(3, 0))
        ttk.Button(df, text="Cancel", command=self.cancel_draw).pack(side="left", expand=True, fill="x", padx=(3, 0))
        for c in (1, 3):
            pf.columnconfigure(c, weight=1)

        jf = ttk.LabelFrame(tab, text="Joukowski airfoil (exact)", padding=6)
        jf.pack(fill="x", pady=(8, 0))
        for r, (l1, v1, l2, v2) in enumerate((("c  (chord ≈ 4c)", self.v_jc, "Thickness ε", self.v_jeps),
                                              ("Camber κ", self.v_jkap, "Rotation (° CCW)", self.v_jang),
                                              ("x", self.v_jx, "y", self.v_jy))):
            ttk.Label(jf, text=l1).grid(row=r, column=0, sticky="w")
            entry(jf, r, 1, v1, self.apply_jou_body)
            ttk.Label(jf, text=l2).grid(row=r, column=2, sticky="w")
            entry(jf, r, 3, v2, self.apply_jou_body)
        ttk.Checkbutton(jf, text="Kutta condition (off: Γ = 0, no lift)", variable=self.v_jkutta,
                        command=self.apply_jou_body).grid(row=3, column=0, columnspan=4, sticky="w")
        jb = ttk.Frame(jf)
        jb.grid(row=4, column=0, columnspan=4, sticky="we", pady=(4, 0))
        ttk.Button(jb, text="Add airfoil", command=self.add_jou_body).pack(side="left", expand=True, fill="x")
        ttk.Button(jb, text="Apply to selected", command=self.apply_jou_body).pack(side="left", expand=True,
                                                                                   fill="x", padx=(3, 0))
        for c in (1, 3):
            jf.columnconfigure(c, weight=1)

        ttk.Button(tab, text="Lift vs angle of attack…", command=self.open_lift_window).pack(fill="x", pady=(8, 0))
        ttk.Label(tab, textvariable=self.v_binfo, justify="left", wraplength=340, font=("TkFixedFont", 9),
                  foreground="#222").pack(anchor="w", pady=(6, 0))

    def on_pshape_changed(self):
        k = self.v_pshape.get()
        if k == PANEL_SHAPES[1]:
            self.lbl_pcode.config(text="Thickness b/a (1 = circle)")
            if self.v_pcode.get().strip().isdigit() and len(self.v_pcode.get().strip()) == 4:
                self.v_pcode.set("1")
        elif k == PANEL_SHAPES[0]:
            self.lbl_pcode.config(text="NACA code (e.g. 2412)")
            if "." in self.v_pcode.get() or len(self.v_pcode.get().strip()) != 4:
                self.v_pcode.set("2412")
        else:
            self.lbl_pcode.config(text="(drawn shape)")

    def _num(self, var, name, lo=None, hi=None):
        try:
            val = float(var.get())
        except ValueError:
            raise ValueError(f"{name}: please enter a number.")
        if not math.isfinite(val) or (lo is not None and val < lo) or (hi is not None and val > hi):
            raise ValueError(f"{name} must be a number between {lo} and {hi}." if lo is not None else
                             f"{name} must be a finite number.")
        return val

    def read_panel_form(self, base=None):
        try:
            e = replace(base) if base is not None else Element("panel")
            e.kind = "panel"
            e.strength = self._num(self.v_psize, "Chord / size c", 1e-3, 1e3)
            e.x, e.y = self._num(self.v_px, "x"), self._num(self.v_py, "y")
            e.angle = self._num(self.v_pang, "Rotation")
            npan = int(self._num(self.v_pnpan, "Panels", 40, 400))
            e.npan = npan - npan % 2
            e.kutta = bool(self.v_pkutta.get())
            sh = self.v_pshape.get()
            if sh == PANEL_SHAPES[0]:
                code = self.v_pcode.get().strip()
                if not (len(code) == 4 and code.isdigit()):
                    raise ValueError("NACA code: four digits, e.g. 2412 or 0012.")
                if int(code[2:]) < 1:
                    raise ValueError("NACA code: the last two digits (thickness) must be 01 or more.")
                if int(code[0]) > 0 and int(code[1]) == 0:
                    raise ValueError("NACA code: if there is camber, the second digit (position) must be 1–9.")
                e.shape, e.pts = "naca:" + code, ()
            elif sh == PANEL_SHAPES[1]:
                e.shape, e.pts = "ellipse", ()
                e.thick = self._num(self.v_pcode, "Thickness b/a", 0.02, 1.0)
            else:
                pts = base.pts if (base is not None and base.shape == "polygon" and base.pts) else self._last_poly
                if not pts:
                    raise ValueError("No polygon yet – press 'Draw polygon…' first.")
                e.shape, e.pts = "polygon", pts
            return e
        except ValueError as err:
            self.status.set(str(err))
            return None

    def read_jou_form(self, base=None):
        try:
            e = replace(base) if base is not None else Element("joukowski")
            e.kind = "joukowski"
            e.strength = self._num(self.v_jc, "c", 1e-3, 1e3)
            e.thick = self._num(self.v_jeps, "Thickness ε", 0.01, 0.6)
            e.camber = self._num(self.v_jkap, "Camber κ", -0.4, 0.4)
            e.x, e.y = self._num(self.v_jx, "x"), self._num(self.v_jy, "y")
            e.angle = self._num(self.v_jang, "Rotation")
            e.kutta = bool(self.v_jkutta.get())
            return e
        except ValueError as err:
            self.status.set(str(err))
            return None

    def _body_added(self, e):
        self._push_undo("add body")
        self.elements.append(e)
        self.refresh_tree(select=len(self.elements) - 1)
        self.write_form(e)
        self.redraw()

    def add_panel_body(self):
        e = self.read_panel_form(None)
        if e is not None:
            self._body_added(e)

    def add_jou_body(self):
        e = self.read_jou_form(None)
        if e is not None:
            self._body_added(e)

    def _apply_body(self, kind, reader):
        if self.sel is None or self.elements[self.sel].kind != kind:
            self.status.set("Select a " + KIND_NAMES[kind].lower() + " in the table to edit it – "
                            "or use the 'Add' button to create one.")
            return
        old = self.elements[self.sel]
        e = reader(old)
        if e is None:
            return
        if e != old:
            self._push_undo("edit body")
            self.elements[self.sel] = e
        self.refresh_tree(select=self.sel)
        self.write_form(e)
        self.redraw()

    def apply_panel_body(self):
        self._apply_body("panel", self.read_panel_form)

    def apply_jou_body(self):
        self._apply_body("joukowski", self.read_jou_form)

    def write_body_form(self, e):
        """Show a selected panel / Joukowski element in the Bodies tab."""
        if e.kind == "panel":
            sh = panel_shape(e)
            self.v_pshape.set(PANEL_SHAPES[0] if sh.startswith("naca:") else PANEL_SHAPES[1] if sh == "ellipse"
                              else PANEL_SHAPES[2])
            self.v_pcode.set(sh[5:] if sh.startswith("naca:") else f"{e.thick:g}" if sh == "ellipse" else "")
            self.on_pshape_changed()
            self.v_psize.set(f"{e.strength:g}")
            self.v_px.set(f"{e.x:g}")
            self.v_py.set(f"{e.y:g}")
            self.v_pang.set(f"{e.angle:g}")
            self.v_pnpan.set(str(e.npan))
            self.v_pkutta.set(e.kutta)
        elif e.kind == "joukowski":
            self.v_jc.set(f"{e.strength:g}")
            self.v_jeps.set(f"{e.thick:g}")
            self.v_jkap.set(f"{e.camber:g}")
            self.v_jx.set(f"{e.x:g}")
            self.v_jy.set(f"{e.y:g}")
            self.v_jang.set(f"{e.angle:g}")
            self.v_jkutta.set(e.kutta)

    def _sync_body_xy(self, e):
        if e.kind == "panel":
            self.v_px.set(f"{e.x:g}")
            self.v_py.set(f"{e.y:g}")
        elif e.kind == "joukowski":
            self.v_jx.set(f"{e.x:g}")
            self.v_jy.set(f"{e.y:g}")

    # ---- drawing a polygon body with the mouse
    def start_draw(self):
        self.v_pmode.set(PROBE_MODES[0])
        self._pdraw = self._pcirc = None
        self._draw = []
        self.status.set("Drawing a body: click its corners on the plot, then double-click or press 'Finish'. "
                        "A sharp corner (< 80°) becomes the trailing edge for the Kutta condition.")
        self.redraw(fast=True)

    def cancel_draw(self):
        if self._draw is None:
            return
        self._draw = None
        self.status.set("Drawing cancelled.")
        self.redraw()

    def finish_draw(self):
        if self._draw is None:
            self.status.set("Not drawing – press 'Draw polygon…' first.")
            return
        P = np.array(self._draw, float)
        if len(P) > 1 and np.hypot(*(P[-1] - P[-2])) < 1e-9:           # a double-click repeats the last corner
            P = P[:-1]
        if len(P) < 3 or abs(poly_props(P)[0]) < 1e-9:
            self.status.set("A body needs at least three corners that enclose some area – keep clicking.")
            return
        _, cen = poly_props(P)
        rel = P - cen
        flat = tuple(float(v) for v in rel.ravel())
        try:
            npan = int(float(self.v_pnpan.get()))
        except ValueError:
            npan = 100
        e = Element("panel", 1.0, float(cen[0]), float(cen[1]), 0.0, shape="polygon", pts=flat,
                    kutta=bool(self.v_pkutta.get()), npan=max(40, min(400, npan)))
        self._draw = None
        self._last_poly = flat
        self._body_added(e)
        g = body_geometry(e)
        self.status.set("Added the drawn body." + ("" if g is None or g["te"] is not None or not e.kutta else
                        " No sharp corner found, so there is no Kutta condition (Γ = 0)."))

    def _draw_preview(self, ax):
        if not self._draw:
            return
        P = np.array(self._draw)
        ax.plot(P[:, 0], P[:, 1], "-o", color="#c2185b", ms=5, lw=1.6, zorder=9)
        if len(P) >= 3:
            ax.plot([P[-1, 0], P[0, 0]], [P[-1, 1], P[0, 1]], "--", color="#c2185b", lw=1.2, zorder=9)

    # ---- readout under the Bodies tab
    def _update_body_info(self, abod):
        if not abod:
            self.v_binfo.set("No panel / Joukowski body in the scene.")
            return
        b = next((q for q in abod if q["i"] == self.sel), abod[0])
        e = self.elements[b["i"]]
        lines = [f"Body #{b['i'] + 1}: {KIND_NAMES[e.kind]}"]
        if b["U"] < 1e-12:
            lines.append("Add a uniform flow to get α, Γ and Cl.")
        else:
            lines.append(f"α = {b['alpha']:+.2f}°   chord = {b['chord']:.3f}")
            lines.append(f"Γ = {b['gamma']:+.4f}   Cl = −2Γ/(U c) = {b['cl_kj']:+.4f}")
            if self._mach() > 0:
                lines.append(f"Prandtl–Glauert, M∞ = {self._mach():.2f}:  Cl = Cl₀/β = {b['cl_kj'] * pg_factor(self._mach()):+.4f}")
        if e.kind == "joukowski":
            inf = jou_setup(e)["info"]
            lines.append(f"t/c = {100 * inf['tc']:.1f} %   camber = {100 * inf['camber']:.1f} %   "
                         f"α₀ = {inf['alpha0']:+.2f}°")
        if not b["kutta"]:
            lines.append("No Kutta condition (switched off or no sharp trailing edge): Γ = 0.")
        self.v_binfo.set("\n".join(lines))

    # ---- lift vs angle of attack
    def _lift_target(self):
        if self.sel is not None and self.elements[self.sel].kind in ("panel", "joukowski"):
            return self.sel
        for i, e in enumerate(self.elements):
            if e.kind in ("panel", "joukowski"):
                return i
        return None

    def open_lift_window(self):
        if self.lift_win is None:
            self.lift_win = LiftWindow(self)
        else:
            self.lift_win.top.lift()
        self.refresh_lift()

    def refresh_lift(self):
        if self.lift_win is None:
            return
        i = self._lift_target()
        if i is None:
            self.lift_win.show(None, "Add a panel body or a Joukowski airfoil first (Bodies tab).")
            return
        if net_uniform(self.elements)[0] == 0 and net_uniform(self.elements)[1] == 0:
            self.lift_win.show(None, "Lift needs a net uniform stream.")
            return
        self.status.set("Computing the lift curve…")
        self.root.update_idletasks()
        res = lift_curves(self.elements, i, np.arange(-8.0, 16.5, 1.0))
        e = self.elements[i]
        self.lift_win.show(res, "", f"Body #{i + 1}: {KIND_NAMES[e.kind]} alone in the net stream", self._mach())
        self.status.set("Lift curve updated.")

    def open_body_window(self):
        if self.body_win is not None:
            self.body_win.top.lift()
            return
        self.body_win = BodyWindow(self)
        self.redraw()

    def _update_body_window(self, els, vel, bodies, abod, fast):
        if self.body_win is None or fast:
            return
        info, theory, msg = None, None, ""
        ux = sum(e.strength * math.cos(math.radians(e.angle)) for e in els if e.kind == "uniform")
        uy = sum(e.strength * math.sin(math.radians(e.angle)) for e in els if e.kind == "uniform")
        if not els:
            msg = "Add elements to build a body."
        elif math.hypot(ux, uy) < 1e-9:
            msg = "Cp, lift and drag need a net uniform stream U∞."
        elif abod and (not bodies or max(b["area"] for b in abod) >= poly_area(max(bodies, key=poly_area))):
            b = max(abod, key=lambda q: q["area"])
            info = body_summary(b["poly"], b["mid"], b["vm"], ux, uy, b["le"], b["axis"], b["chord"])
            info["n_bodies"] = len(abod) + len(bodies)
            info["xlabel"] = "x / c    (along the chord line; 0 = leading edge)"
            info["upper_label"] = "upper surface (left of the chord line)"
            e = els[b["i"]]
            if (e.kind == "panel" and panel_shape(e) == "ellipse" and e.thick >= 0.999 and len(abod) == 1
                    and all(q.kind in ("uniform", "panel") for q in els) and abs(b["gamma"]) < 1e-9):
                theory = (0.5 * e.strength, 0.0)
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
        self.body_win.show(info, theory, msg, self._mach())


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
