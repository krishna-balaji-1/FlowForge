"""The body-analysis window and the lift-versus-angle-of-attack window."""

import math

import numpy as np

from ...core import (
    analyse_body,
    body_summary,
    cylinder_theory,
    lift_curves,
    net_uniform,
    panel_shape,
    poly_area,
)
from ..windows import BodyWindow, LiftWindow


class AnalysisWindowsMixin:
    """The body-analysis window and the lift-versus-angle-of-attack window."""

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
            self.lift_win.show(None, "Add a panel body or a Joukowski airfoil first (Add menu).")
            return
        if net_uniform(self.elements)[0] == 0 and net_uniform(self.elements)[1] == 0:
            self.lift_win.show(None, "Lift needs a net uniform stream.")
            return
        self.status.set("Computing the lift curve…")
        self.root.update_idletasks()
        res = lift_curves(self.elements, i, np.arange(-8.0, 16.5, 1.0))
        e = self.elements[i]
        self.lift_win.show(res, "", f"Body #{i + 1}: {e.title} alone in the net stream", self._mach())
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
            if (
                e.kind == "panel"
                and panel_shape(e) == "ellipse"
                and e.thick >= 0.999
                and len(abod) == 1
                and all(q.kind in ("uniform", "panel") for q in els)
                and abs(b["gamma"]) < 1e-9
            ):
                theory = (0.5 * e.strength, 0.0)
        elif not bodies or vel is None:
            msg = (
                "No closed body found.\nBuild one (uniform + doublet, or uniform + source + sink)\n"
                "and keep all of it inside the view."
            )
        else:
            info = analyse_body(vel, max(bodies, key=poly_area), ux, uy)
            if info is None:
                msg = "Could not resolve the body outline – zoom out or reset the view."
            else:
                info["n_bodies"] = len(bodies)
                theory = cylinder_theory(els)
        self.body_win.show(info, theory, msg, self._mach())
