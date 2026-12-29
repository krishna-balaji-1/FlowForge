"""Tracer particles and dye streaklines on the plot (the engine is core.animation.FlowAnimator)."""

import time
import tkinter as tk

from matplotlib.collections import LineCollection

from ...core import FlowAnimator


class AnimationMixin:
    """Tracer particles and dye streaklines on the plot (the engine is core.animation.FlowAnimator)."""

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
        self._art_trail = [
            ax.plot([], [], "-", color="#111111", lw=1.25 - 0.15 * j, zorder=6.2, animated=True)[0]
            for j in range(FlowAnimator.TAIL_CHUNKS)
        ]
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
        except tk.TclError:  # window closed
            return
        except Exception:  # never let a bad frame kill the GUI: fall back to a full draw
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
        if mode in ("Off", "Tracer particles"):  # right-click switches dye on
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
