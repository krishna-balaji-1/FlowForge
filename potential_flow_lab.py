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

Requirements : Python 3.8+, numpy, matplotlib   (tkinter ships with Python)
Run          : python potential_flow_lab.py

Mouse
    click empty space ........ place a new element (if "click to place" is on)
    drag a marker ............ move that element
    toolbar (below the plot) . zoom / pan (lines are recomputed for the new view)
"""

import math
import time
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, ttk

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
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
}
NAME_TO_KIND = {v: k for k, v in KIND_NAMES.items()}

STRENGTH_LABEL = {
    "uniform": "Speed U",
    "source": "Strength m (outflow)",
    "sink": "Strength m (inflow, enter >0)",
    "vortex": "Circulation Γ (CCW = +)",
    "doublet": "Strength λ",
}
ANGLE_LABEL = {
    "uniform": "Flow direction (° from +x)",
    "doublet": "Axis direction (° from +x)",
}
DEFAULT_STRENGTH = {"uniform": 1.0, "source": 5.0, "sink": 5.0, "vortex": 5.0, "doublet": 1.0}
MARKER_COLOR = {"source": "#d62728", "sink": "#1f77b4", "vortex": "#2ca02c", "doublet": "#9467bd"}


@dataclass
class Element:
    kind: str
    strength: float = 1.0
    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0  # degrees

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
    return psi, phi, u, v


def make_scalar_velocity(elements):
    """Fast pure-python velocity function (x, y) -> (u, v) for streamline tracing."""
    ux = uy = 0.0
    radial, swirl, dbl = [], [], []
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
        return u, v

    return vel


def singular_mask(elements, X, Y, radius):
    """True within `radius` of any singular element (source/sink/vortex/doublet)."""
    m = np.zeros(X.shape, dtype=bool)
    for e in elements:
        if e.has_position:
            m |= (X - e.x) ** 2 + (Y - e.y) ** 2 < radius ** 2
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
#  Presets
# --------------------------------------------------------------------------
def E(kind, strength=1.0, x=0.0, y=0.0, angle=0.0):
    return Element(kind, strength, x, y, angle)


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
    "• Uniform flow: speed U at the given angle. It has no position (it fills the plane).\n\n"
    "WHAT YOU SEE\n"
    "• Blue lines: streamlines (ψ = const), equally spaced in ψ, so closer lines = faster flow.\n"
    "• Red dashed lines: potential lines (φ = const), always ⟂ to streamlines.\n"
    "• Thick black line: dividing streamlines through the stagnation points (white dots). "
    "Closed ones are shaded as a solid body.\n"
    "• Background: speed or pressure coefficient Cp = 1 − V²/U∞² (Bernoulli).\n\n"
    "MOUSE\n"
    "• Click empty space: place an element.   • Drag a marker: move it.\n"
    "• Select a row in the table, edit the values and press Enter (or use the spin arrows).\n"
    "• Toolbar: zoom / pan – the lines are recomputed for the new view.\n"
    "• Move the mouse over the plot to read u, v, |V| and ψ at the cursor."
)


# --------------------------------------------------------------------------
#  Application
# --------------------------------------------------------------------------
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

        self._build_ui()
        self._ready = True
        self.load_preset("Rankine half-body  (uniform + source)")

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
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
        cols = ("n", "type", "strength", "x", "y", "angle")
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", height=10, selectmode="browse")
        for c, t, w in (("n", "#", 28), ("type", "Type", 92), ("strength", "Strength", 62),
                        ("x", "x", 50), ("y", "y", 50), ("angle", "Angle°", 52)):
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

        self.update_form_state()

    def _spin(self, parent, var, inc, row):
        sp = ttk.Spinbox(parent, textvariable=var, from_=-1000, to=1000, increment=inc, width=10,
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

    def on_kind_changed(self, _evt=None):
        self.update_form_state()
        if self.sel is None:
            self.v_strength.set(f"{DEFAULT_STRENGTH[self.kind_key()]:g}")
            self.v_angle.set("0")

    def read_form(self):
        try:
            return Element(self.kind_key(), float(self.v_strength.get()), float(self.v_x.get()),
                           float(self.v_y.get()), float(self.v_angle.get()))
        except ValueError:
            self.status.set("Please enter plain numbers in the element fields.")
            return None

    def write_form(self, e):
        self.v_kind.set(KIND_NAMES[e.kind])
        self.v_strength.set(f"{e.strength:g}")
        self.v_x.set(f"{e.x:g}")
        self.v_y.set(f"{e.y:g}")
        self.v_angle.set(f"{e.angle:g}")
        self.update_form_state()

    def add_element(self, at=None):
        e = self.read_form()
        if e is None:
            return
        if at is not None:
            e.x, e.y = at
        self.elements.append(e)
        self.refresh_tree(select=len(self.elements) - 1)
        self.redraw()

    def apply_selected(self):
        if self.sel is None:
            self.status.set("No element selected – use 'Add new' or click a row / marker first.")
            return
        e = self.read_form()
        if e is None:
            return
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
        del self.elements[self.sel]
        self.refresh_tree(select=None)
        self.redraw()

    def clear_all(self):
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
                f"{e.angle:g}" if ang else "–"))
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
        self.elements = [Element(e.kind, e.strength, e.x, e.y, e.angle) for e in els]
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
        """If the toolbar zoomed/panned, adopt the new limits and recompute."""
        if self._busy or self._pending:
            return
        xl, yl = tuple(self.ax.get_xlim()), tuple(self.ax.get_ylim())
        (a0, a1), (b0, b1) = self.view
        tol = 1e-9 * max(1.0, abs(a1 - a0), abs(b1 - b0))
        if not (np.allclose(xl, (a0, a1), rtol=0, atol=tol) and np.allclose(yl, (b0, b1), rtol=0, atol=tol)):
            self.view = (xl, yl)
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
        if ev.inaxes is not self.ax or ev.button != 1 or self.toolbar_active() or ev.xdata is None:
            return
        idx = self.pick(ev)
        if idx is not None:
            self.drag_idx = idx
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
        if self.drag_idx is None:
            return
        i = self.drag_idx
        self.drag_idx = None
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
        base = singular_mask(els, Xr, Yr, 1.5 * hr)
        pm = np.ma.masked_where(base | cut_mask(els, Xr, Yr, hr, "psi") | ~np.isfinite(psi), psi)
        fm = np.ma.masked_where(base | cut_mask(els, Xr, Yr, hr, "phi") | ~np.isfinite(phi), phi)
        rp = level_range(pm, self.v_npsi.get())
        rf = level_range(fm, self.v_nphi.get())
        sp = nice_step(rp[2]) if rp else None
        sf = nice_step(rf[2]) if rf else None
        if self.v_sq.get() and sp and sf:
            sp = sf = min(sp, sf)
        lp = make_levels(rp[0], rp[1], sp) if rp and sp else np.array([])
        lf = make_levels(rf[0], rf[1], sf) if rf and sf else np.array([])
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
        stags, paths, bodies = [], [], []
        if self.v_div.get() or self.v_shade.get():
            vel = make_scalar_velocity(els)
            box = (xl0, xl1, yl0, yl1)
            singulars = [(e.x, e.y) for e in els if e.has_position]
            stags = find_stagnation(vel, np.where(sing, np.nan, speed), X, Y, box, span, singulars)
            if stags:
                ds = span / (60.0 if fast else 110.0)
                ext = (xl0 - 0.05 * span, xl1 + 0.05 * span, yl0 - 0.05 * span, yl1 + 0.05 * span)
                paths = trace_dividing_streamlines(vel, stags, ext, span, ds, singulars,
                                                   int(6 * span / ds) + 100)
                if self.v_shade.get():
                    bodies = find_bodies(paths)

        body = np.zeros(X.shape, dtype=bool)
        if bodies:
            pts = np.column_stack([X.ravel(), Y.ravel()])
            for poly in bodies:
                poly = poly[:: max(1, len(poly) // 400)]
                body |= Path(poly).contains_points(pts).reshape(X.shape)
        base = sing | body | ~np.isfinite(psi)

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
                ax.plot(p[:, 0], p[:, 1], color="k", lw=2.4, zorder=4, solid_capstyle="round")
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
                ax.annotate("", xy=(e.x + d * math.cos(a), e.y + d * math.sin(a)), xytext=(e.x, e.y),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2), zorder=7)
            else:
                if e.kind == "vortex":
                    col, sym = MARKER_COLOR["vortex"], ("↺" if e.strength >= 0 else "↻")
                else:
                    pos = e.signed >= 0
                    col = MARKER_COLOR["source" if pos else "sink"]
                    sym = "+" if pos else "−"
                ax.plot(e.x, e.y, "o", ms=16, mfc=col, mec="k", zorder=7)
                ax.text(e.x, e.y, sym, color="white", ha="center", va="center", fontsize=11,
                        fontweight="bold", zorder=8)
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


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam" if "clam" in ttk.Style().theme_names() else ttk.Style().theme_use())
    except tk.TclError:
        pass
    PotentialFlowApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
