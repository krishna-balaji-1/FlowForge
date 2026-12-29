"""Tracer particles and dye streaklines carried by a steady flow (no Tk; matplotlib only converts colour names)."""

import math

import numpy as np
from matplotlib.colors import to_rgba

from .flow import evaluate
from .images import wall_of, wall_side
from .masks import wedge_mask
from .settings import DYE_COLOURS


class FlowAnimator:
    """Tracer particles and dye streaklines carried by a steady flow (no Tk; matplotlib only converts colour names).

    Every frame each point makes one RK2 (mid-point) step  dx = V dt  with a fixed dt, so the
    distance covered per frame is proportional to the local speed, as for real tracers.
    Dye is released at fixed injection points once per frame; a dye filament is the line through
    the successive positions of the fluid released there (a streakline).  In a steady flow
    streaklines, pathlines and streamlines coincide, so the dye doubles as a check of the plot.
    """

    DYE_LEN = 240  # points per dye filament (= frames of history)
    TAIL_CHUNKS = 5  # tails / dye are drawn as a few fading pieces (much faster than per-segment colours)
    DYE_CHUNKS = 5

    def __init__(self, seed=1):
        self.rng = np.random.default_rng(seed)
        self.els, self.bodies = [], []
        self.box, self.span = (-5.0, 5.0, -5.0, 5.0), 10.0
        self.speed, self.n, self.trail = 1.0, 400, 6
        self.rake_on, self.rake_n = True, 9
        self.manual = []  # dye points added by right-click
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
            cand = np.column_stack([self.rng.uniform(x0, x1, 2 * need + 8), self.rng.uniform(y0, y1, 2 * need + 8)])
            out = np.vstack([out, cand[self.valid(cand[:, 0], cand[:, 1])]])
        if len(out) < m:  # (almost) no valid area: park the rest, they respawn later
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
            c = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)]) - 0.9 * half * d  # upstream side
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
            h = dt * np.minimum(1.0, self.maxstep / np.maximum(sp * dt, 1e-300))  # cap the step length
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
            flat = D.reshape(-1, 2)  # a view of D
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
            seg = h[lo : hi + 1]  # rows lo..hi, shape (rows, N, 2)
            x = np.full((seg.shape[1], seg.shape[0] + 1), np.nan)
            y = np.full_like(x, np.nan)
            x[:, :-1], y[:, :-1] = seg[:, :, 0].T, seg[:, :, 1].T
            out.append((x.ravel(), y.ravel(), 0.8 * (1.0 - j / c) ** 1.3))
        return out

    def dye_polylines(self):
        """Dye filaments as (list of (n, 2) polylines, RGBA array): each filament is cut into age bands
        that fade towards the old (downstream) end."""
        D = self.dye
        n_fil, M = D.shape[0], D.shape[1]
        if n_fil == 0:
            return [], np.empty((0, 4))
        c = self.DYE_CHUNKS
        edges = np.linspace(0, M - 1, c + 1).round().astype(int)
        polys, cols = [], []
        for i in range(n_fil):
            rgb = to_rgba(DYE_COLOURS[i % len(DYE_COLOURS)])[:3]
            for j in range(c):
                P = D[i, edges[j] : edges[j + 1] + 1]
                if np.isfinite(P[:, 0]).sum() < 2:
                    continue
                polys.append(P)
                cols.append((*rgb, 0.05 + 0.95 * (1.0 - j / c) ** 0.9))
        return polys, np.array(cols, float).reshape(-1, 4)
