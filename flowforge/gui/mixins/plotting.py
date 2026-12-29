"""The field plot: sampling the scene, finding stagnation points and bodies, drawing everything."""

import math
from dataclasses import dataclass

import numpy as np
from matplotlib.path import Path
from matplotlib.ticker import MaxNLocator

from ...core import (
    analytic_bodies,
    analytic_mask,
    common_unit,
    cut_mask,
    evaluate,
    find_bodies,
    find_stagnation,
    is_whole,
    level_range,
    local_mach,
    make_levels,
    make_scalar_velocity,
    near_body,
    net_uniform,
    pg_factor,
    scene_warnings,
    singular_mask,
    snap_step,
    trace_dividing_streamlines,
    wall_mask,
    wall_of,
    wall_side,
    wedge_mask,
)
from ..rendering import (
    draw_arrows,
    draw_closed_bodies,
    draw_corner_wedge,
    draw_dividing_streamlines,
    draw_element_markers,
    draw_handles,
    draw_legend_and_title,
    draw_wall,
    draw_wall_images,
)


@dataclass
class FieldSample:
    """The scene sampled on the plot grid, with the masks of everything that is not fluid."""

    X: np.ndarray
    Y: np.ndarray
    ys: np.ndarray
    N: int  # grid points per side
    h: float  # grid spacing
    span: float  # the larger side of the view
    psi: np.ndarray
    phi: np.ndarray
    u: np.ndarray
    v: np.ndarray
    speed: np.ndarray
    sing: np.ndarray  # near a singular point
    abod: list  # panel / Joukowski bodies of the scene
    amask: np.ndarray  # inside one of them
    wmask: np.ndarray  # behind the wall / outside the wedge
    wall: object  # (px, py, dx, dy, N) or None


class PlotMixin:
    """The field plot: sampling the scene, finding stagnation points and bodies, drawing everything."""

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
        base = (
            singular_mask(els, Xr, Yr, 1.5 * hr)
            | wedge_mask(els, Xr, Yr, hr)
            | analytic_mask(abod, Xr, Yr)
            | wall_mask(els, Xr, Yr, hr)
        )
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
            self.status.set(
                "Source / vortex strengths share no common unit – contour lines may "
                "break along the branch cut. Try strengths that are multiples of one another."
            )
        return lp, lf

    def _reset_axes(self):
        """Clear the axes (and the colour bar and animation artists that belong to them) for a new drawing."""
        ax = self.ax
        if self.cbar is not None:
            try:
                self.cbar.remove()
            except Exception:
                pass
            self.cbar = None
        ax.clear()
        self._bg = None  # the old blit background is void now
        self._art_dots = self._art_dye = None
        self._art_trail = []
        (xl0, xl1), (yl0, yl1) = self.view
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(xl0, xl1)
        ax.set_ylim(yl0, yl1)
        ax.grid(True, ls=":", alpha=0.35)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        return ax

    def _redraw(self, fast):
        ax = self._reset_axes()
        els = self.elements
        (xl0, xl1), (yl0, yl1) = self.view
        self.lbl_warn.config(text="\n".join(scene_warnings(els)))
        if not els:
            ax.set_title("Choose a preset or add an element to begin")
            self._draw_preview(ax)
            self._draw_probes(ax)
            self.update_probes()
            self._abod = []
            self._update_body_info([])
            self._update_body_window(els, None, [], [], fast)
            return

        f = self._sample_field(els, fast)
        stags, paths, bodies, all_bodies, vel = self._find_features(f, fast)
        base = self._blocked_mask(f, bodies)
        sonic_line = self._draw_background(ax, f, base)
        draw_closed_bodies(ax, f.abod, bodies, self.v_shade.get())
        for e in els:  # solid walls of corner / power-law flows
            if e.kind == "corner":
                draw_corner_wedge(ax, e, f.span)
        if f.wall is not None:  # solid wall (method of images)
            draw_wall(ax, f.wall, f.span)
            if self.v_wimg.get():
                draw_wall_images(ax, els, f.abod, f.wall, f.span)
        self._draw_level_lines(ax, f, base)
        if self.v_arrows.get():
            draw_arrows(ax, f.X, f.Y, f.u, f.v, base, f.N, f.h)
        if self.v_div.get():
            draw_dividing_streamlines(ax, paths, stags, f.abod)
        draw_element_markers(ax, els, f.span, self.sel)
        draw_handles(ax, els, self.handle_points(), self.sel)
        draw_legend_and_title(
            ax,
            els,
            f.abod,
            stags,
            f.wall,
            sonic_line,
            self.v_psi.get(),
            self.v_phi.get(),
            self.v_div.get(),
            self.v_wimg.get(),
        )

        self._draw_preview(ax)
        ax.set_xlim(xl0, xl1)
        ax.set_ylim(yl0, yl1)
        self._update_body_info(f.abod)
        self._update_body_window(els, vel, all_bodies, f.abod, fast)
        if not fast:
            self._anim_bodies = [Path(p[:: max(1, len(p) // 400)]) for p in all_bodies] + [
                Path(b["poly"]) for b in f.abod
            ]
        self._draw_probes(ax)
        if not fast:
            self.update_probes()
        self._anim_hook(els, (xl0, xl1, yl0, yl1), fast)

    def _sample_field(self, els, fast):
        """Evaluate the scene on the plot grid (coarser while dragging) and build the masks of the non-fluid regions."""
        (xl0, xl1), (yl0, yl1) = self.view
        N = self.N_FAST if fast else self.N_FULL
        xs = np.linspace(xl0, xl1, N)
        ys = np.linspace(yl0, yl1, N)
        X, Y = np.meshgrid(xs, ys)
        h = max(xs[1] - xs[0], ys[1] - ys[0])
        span = max(xl1 - xl0, yl1 - yl0)
        psi, phi, u, v = evaluate(els, X, Y)
        speed = np.hypot(u, v)
        sing = singular_mask(els, X, Y, 1.5 * h)
        abod = analytic_bodies(els)  # panel / Joukowski bodies bring their own outline
        amask = analytic_mask(abod, X, Y)
        wmask = wall_mask(els, X, Y, h)
        wall = wall_of(els)
        self._abod = abod
        return FieldSample(
            X=X,
            Y=Y,
            ys=ys,
            N=N,
            h=h,
            span=span,
            psi=psi,
            phi=phi,
            u=u,
            v=v,
            speed=speed,
            sing=sing,
            abod=abod,
            amask=amask,
            wmask=wmask,
            wall=wall,
        )

    def _find_features(self, f, fast):
        """Stagnation points, dividing streamlines and the closed bodies they enclose (only when something needs them).
        Returns (stagnation points, paths, bodies to shade, all bodies, scalar velocity function or None)."""
        (xl0, xl1), (yl0, yl1) = self.view
        els, span = self.elements, f.span
        stags, paths, bodies, all_bodies = [], [], [], []
        vel = None
        if (
            self.v_div.get()
            or self.v_shade.get()
            or (self.body_win is not None and not fast)
            or (self.v_anim.get() != "Off" and not fast)
        ):
            vel = make_scalar_velocity(els)
            box = (xl0, xl1, yl0, yl1)
            singulars = [(e.x, e.y) for e in els if e.is_singular]
            stags = find_stagnation(
                vel, np.where(f.sing | f.amask | f.wmask, np.nan, f.speed), f.X, f.Y, box, span, singulars
            )
            if f.abod:
                stags = [s for s in stags if not near_body(f.abod, s[0], s[1], span)]
            if f.wall is not None:  # the mirror-image stagnation points lie behind the wall
                stags = [s for s in stags if wall_side(f.wall, s[0], s[1]) > -1e-3 * span]
            if stags:
                ds = span / (60.0 if fast else 110.0)
                ext = (xl0 - 0.05 * span, xl1 + 0.05 * span, yl0 - 0.05 * span, yl1 + 0.05 * span)
                paths = trace_dividing_streamlines(vel, stags, ext, span, ds, singulars, int(6 * span / ds) + 100)
                all_bodies = find_bodies(paths)
                if self.v_shade.get():
                    bodies = all_bodies
        return stags, paths, bodies, all_bodies, vel

    def _blocked_mask(self, f, bodies):
        """Grid points without streamlines / potential lines: near singularities, inside bodies, behind walls."""
        body = f.amask.copy()
        if bodies:
            pts = np.column_stack([f.X.ravel(), f.Y.ravel()])
            for poly in bodies:
                poly = poly[:: max(1, len(poly) // 400)]
                body |= Path(poly).contains_points(pts).reshape(f.X.shape)
        return f.sing | body | wedge_mask(self.elements, f.X, f.Y, f.h) | f.wmask | ~np.isfinite(f.psi)

    def _draw_background(self, ax, f, base):
        """Colour map behind the lines: speed, pressure coefficient (Prandtl-Glauert) or local Mach number.
        Returns True if the sonic line was drawn."""
        els, X, Y, speed = self.elements, f.X, f.Y, f.speed
        bg = self.v_bg.get()
        mach = self._mach()
        fac = pg_factor(mach)
        sonic_line = False
        if bg != "None":
            bgv, label, cmap = speed, "|V|", "viridis"
            uinf = math.hypot(*net_uniform(els))
            cp_field = fac * (1.0 - (speed / uinf) ** 2) if uinf > 1e-9 else None
            cp_label = r"Cp = 1 − V²/$U_\infty^2$" if mach <= 0.0 else f"Cp  (Prandtl–Glauert, $M_\\infty$ = {mach:.2f})"
            if bg.startswith("Pressure"):
                if cp_field is not None:
                    bgv, label, cmap = cp_field, cp_label, "coolwarm"
                else:
                    self.status.set("Cp needs a net uniform flow U∞ – showing speed instead.")
            elif bg.startswith("Local Mach"):
                if cp_field is None:
                    self.status.set("The local Mach number needs a net uniform flow U∞ – showing speed instead.")
                elif mach <= 0.0:
                    self.status.set(
                        "The local Mach number needs M∞ > 0 (Display tab, Mach slider) – showing Cp instead."
                    )
                    bgv, label, cmap = cp_field, cp_label, "coolwarm"
                else:
                    bgv, label, cmap = local_mach(cp_field, mach), f"local Mach number  ($M_\\infty$ = {mach:.2f})", "magma"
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
                    cf = ax.contourf(
                        X, Y, bm, levels=np.linspace(lo, hi, 26), cmap=cmap, extend="both", alpha=0.75, zorder=1
                    )
                    self.cbar = self.fig.colorbar(cf, ax=ax, shrink=0.8, pad=0.02, label=label)
                    self.cbar.locator = MaxNLocator(8)
                    self.cbar.update_ticks()
                    self.cbar.outline.set_linewidth(0.5)
                if sonic_line:
                    if vals.min() < 1.0 < vals.max():
                        ax.contour(X, Y, bm, levels=[1.0], colors="#00e5ff", linewidths=2.4, zorder=3)
                    else:
                        sonic_line = False
        return sonic_line

    def _draw_level_lines(self, ax, f, base):
        """Streamlines (psi) and potential lines (phi), at levels fixed by the reference window."""
        els, X, Y, ys = self.elements, f.X, f.Y, f.ys
        lp, lf = self._reference_levels(els)
        if self.v_psi.get() and len(lp):
            pm = np.ma.masked_where(base | cut_mask(els, X, Y, ys[1] - ys[0], "psi"), f.psi)
            ax.contour(X, Y, pm, levels=lp, colors="#1f6fd0", linewidths=1.0, linestyles="solid", zorder=2)
        if self.v_phi.get() and len(lf):
            fm = np.ma.masked_where(base | cut_mask(els, X, Y, ys[1] - ys[0], "phi") | ~np.isfinite(f.phi), f.phi)
            ax.contour(X, Y, fm, levels=lf, colors="#d9382a", linewidths=0.9, linestyles="dashed", zorder=2)
