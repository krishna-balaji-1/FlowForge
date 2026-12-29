"""The view of the plot: size, zooming and panning with the mouse wheel, and (deferred) redrawing."""

import numpy as np


class ViewMixin:
    """The view of the plot: size, zooming and panning with the mouse wheel, and (deferred) redrawing."""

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
        self.canvas.draw_idle()  # instant (stretched) preview ...
        if self._scroll_job is not None:  # ... and the exact recomputation once the wheel stops
            self.root.after_cancel(self._scroll_job)
        self._scroll_job = self.root.after(90, self._scroll_done)

    def _scroll_done(self):
        self._scroll_job = None
        self.schedule_redraw()
