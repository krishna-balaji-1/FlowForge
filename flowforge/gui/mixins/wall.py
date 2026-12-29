"""The solid wall / corner of the method of images: switching it on and choosing the wedge count."""

import math
import tkinter as tk
from dataclasses import replace

import numpy as np

from ...core import (
    IMAGED_KINDS,
    WALL_MAX_N,
    Element,
    net_uniform,
    stream_reference,
    wall_count,
    wall_of,
    wall_side,
)


class WallMixin:
    """The solid wall / corner of the method of images: switching it on and choosing the wedge count."""

    def toggle_wall(self):
        has = any(e.kind == "wall" for e in self.elements)
        if self.v_wall.get() and not has:
            U, chi = stream_reference(self.elements)
            chi = chi if net_uniform(self.elements) != (0.0, 0.0) else 0.0
            (a0, a1), (b0, b1) = self.view
            half = 0.5 * (a1 - a0)
            nx, ny = -math.sin(chi), math.cos(chi)  # fluid side, so the wall sits below / right of the centre
            px = 0.5 * (a0 + a1) - 0.55 * half * nx
            py = 0.5 * (b0 + b1) - 0.55 * half * ny
            e = Element("wall", 1.0, self.snap(px), self.snap(py), round(math.degrees(chi), 6))
            self._push_undo("add wall")
            self.elements.append(e)
            self.refresh_tree(select=len(self.elements) - 1)
            self.write_form(e)
            self.status.set(
                "Wall added: drag its marker to move it, its square handle to turn it. "
                "The hatched side is solid; hollow markers are the images."
            )
        elif not self.v_wall.get() and has:
            self._push_undo("remove wall")
            self.elements = [e for e in self.elements if e.kind != "wall"]
            self.refresh_tree(select=None)
        self.redraw()

    def _wall_index(self):
        return next((i for i, e in enumerate(self.elements) if e.kind == "wall"), None)

    def _update_wedge_label(self, N=None):
        if N is None:
            self.v_wallN.set(1)
            self.lbl_wedge.config(text="Set N ≥ 2 for a corner of angle 180°/N")
            return
        self.v_wallN.set(N)
        self.lbl_wedge.config(
            text=(
                "single wall: 1 image per element"
                if N == 1
                else f"wedge angle {180 / N:g}°: {2 * N - 1} images per element"
            )
        )

    def on_wall_count(self, _evt=None):
        """Change the wedge count N of the wall (1 = a single wall, N = a corner of angle 180 deg / N)."""
        try:
            N = min(max(int(round(float(self.v_wallN.get()))), 1), WALL_MAX_N)
        except (tk.TclError, ValueError):
            self.status.set(f"The wedge count must be a whole number from 1 to {WALL_MAX_N}.")
            return
        wi = self._wall_index()
        if wi is None:
            self._update_wedge_label(None)
            self.status.set("Switch 'Wall on' first, then choose the wedge count.")
            return
        e = self.elements[wi]
        if wall_count(e) == N and abs(e.strength - N) < 1e-9:
            self._update_wedge_label(N)
            return
        e = replace(e, strength=float(N))
        pts = [(x.x, x.y) for x in self.elements if x.kind in IMAGED_KINDS]
        w = wall_of([e])
        moved = False
        if pts and any(wall_side(w, px, py) < 0 for px, py in pts):  # the elements would fall outside the new wedge:
            cx, cy = np.mean(pts, axis=0)  # put the apex so that their centre lies on the bisector
            (a0, a1), _ = self.view
            bis = math.radians(e.angle) + math.pi / (2 * N)
            r = (0.55 if N == 1 else 0.8) * 0.5 * (a1 - a0)
            e = replace(e, x=self.snap(cx - r * math.cos(bis)), y=self.snap(cy - r * math.sin(bis)))
            moved = True
        self._push_undo("wedge count")
        self.elements[wi] = e
        self.refresh_tree(select=wi)
        self.write_form(e)
        self.redraw()
        self.status.set(
            (f"Wedge of {180 / N:g}° (N = {N}): {2 * N - 1} image(s) per element." if N > 1 else "Single wall.")
            + (
                " The apex was moved so that your elements lie inside the fluid wedge – drag it to adjust."
                if moved
                else ""
            )
        )

    def align_wall(self):
        wi = self._wall_index()
        if wi is None:
            self.status.set("There is no wall – switch 'Wall on' first.")
            return
        if wall_count(self.elements[wi]) > 1:
            self.status.set(
                "A uniform stream cannot be parallel to both walls of a wedge – use a corner flow "
                "(ψ = A rⁿ sin nθ) with n = N and the same apex and direction as the background flow."
            )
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
