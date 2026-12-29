"""Mouse interaction with the plot: placing, picking and dragging elements and their handles."""

import math
import time

import numpy as np

from ...core import (
    TWO_PI,
    doublet_from_handle,
    doublet_handle,
    evaluate,
    net_uniform,
    nice_step,
    normalise_angle,
    pg_factor,
    stream_reference,
    vortex_from_handle,
    vortex_handle,
    wall_from_handle,
    wall_handle,
)


class InteractionMixin:
    """Mouse interaction with the plot: placing, picking and dragging elements and their handles."""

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
        if (
            ev.button == 2
            and ev.inaxes is self.ax
            and not self.toolbar_active()
            and ev.x is not None
            and self.drag_idx is None
        ):
            self._mpan = (ev.x, ev.y, self.view)  # middle button: pan
            self._remember_home()
            return
        if ev.button == 3 and ev.inaxes is self.ax and ev.xdata is not None and not self.toolbar_active():
            self.anim_add_dye_point(ev.xdata, ev.ydata)
            return
        if ev.inaxes is not self.ax or ev.button != 1 or self.toolbar_active() or ev.xdata is None:
            return
        pm = self._pmode()
        if pm != "off" and self._draw is None:  # probe tool
            self._probe_press(ev, pm)
            return
        if self._draw is not None:  # drawing a polygon body
            if getattr(ev, "dblclick", False):
                self.finish_draw()
            else:
                self._draw.append((self.snap(ev.xdata), self.snap(ev.ydata)))
                self.status.set(
                    f"Drawing: {len(self._draw)} corner(s). Double-click or 'Finish' closes the "
                    "shape; make the trailing edge a sharp corner if it should lift."
                )
                self.schedule_redraw()
            return
        hidx = self.pick_handle(ev)
        if hidx is not None:  # a square handle: turn / resize
            self._begin_drag(hidx, "handle")
            return
        idx = self.pick(ev)
        if idx is not None:
            self._begin_drag(idx, "move")
            return
        if self.v_place.get():
            if self.kind_key() == "uniform":
                self.status.set("A uniform flow has no position – use the Add menu instead.")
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
            self.status.set(
                f"Circle loop: centre ({self._pcirc[0]:g}, {self._pcirc[1]:g}), radius {r:.3f} – click to set."
            )
            return
        if ev.inaxes is self.ax and ev.xdata is not None and self.elements:
            psi, _phi, u, v = evaluate(self.elements, np.array([ev.xdata]), np.array([ev.ydata]))
            sp = math.hypot(u[0], v[0])
            if np.isfinite(sp):
                cp = ""
                U = math.hypot(*net_uniform(self.elements))
                if U > 1e-9:
                    cp = f"   |   Cp = {pg_factor(self._mach()) * (1.0 - (sp / U) ** 2):7.3f}"
                self.status.set(
                    f"x = {ev.xdata:7.3f}   y = {ev.ydata:7.3f}   |   u = {u[0]:8.3f}   "
                    f"v = {v[0]:8.3f}   |V| = {sp:8.3f}   |   ψ = {psi[0]:8.3f}" + cp
                )

    def on_release(self, ev):
        if self._probe_drag is not None:
            self._probe_drag = None
            self.update_probes()
            self._sync_probe_fields()
            self.refresh_probe_artists()
            return
        if self._mpan is not None and ev.button == 2:
            self._mpan = None
            self.view = (tuple(float(v) for v in self.ax.get_xlim()), tuple(float(v) for v in self.ax.get_ylim()))
            self.schedule_redraw()
            return
        if self._gesture:
            self.root.after(30, self._after_gesture)  # after the toolbar has finished the gesture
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
            ang, lam = (
                (normalise_angle(round(ang / 5.0) * 5.0), round(lam, 2)) if snap else (round(ang, 1), round(lam, 4))
            )
            e.angle, e.strength = ang, lam
            self.status.set(
                f"Doublet #{i + 1}: axis {ang:g}°,  λ = {lam:.4g}  →  cylinder radius R = √(λ/U∞) = "
                f"{math.sqrt(abs(lam) / U):.3g}"
                + ("" if U != 1.0 or net_uniform(self.elements) != (0.0, 0.0) else "  (no stream: U∞ taken as 1)")
            )
        elif e.kind == "vortex":
            G = vortex_from_handle(e, U, chi, g0, mx, my)
            G = round(G * 2.0) / 2.0 if snap else round(G, 3)
            e.strength = G
            self.status.set(
                f"Vortex #{i + 1}: Γ = {G:g}  →  with the stream, a stagnation point "
                f"{abs(G) / (TWO_PI * U):.3g} {'left' if G >= 0 else 'right'} of the vortex "
                "(left/right of the stream direction)"
            )
        elif e.kind == "wall":
            ang = wall_from_handle(e, mx, my)
            e.angle = normalise_angle(round(ang / 5.0) * 5.0) if snap else round(ang, 1)
            self.status.set(f"Wall #{i + 1}: direction {e.angle:g}° (fluid on its left)")
        self.v_strength.set(f"{e.strength:g}")
        self.v_angle.set(f"{e.angle:g}")
