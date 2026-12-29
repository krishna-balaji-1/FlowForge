"""The Mach-number slider of the Prandtl-Glauert correction."""

import tkinter as tk

from ...core import BG_CHOICES, MACH_MAX, pg_beta, pg_factor


class CompressibilityMixin:
    """The Mach-number slider of the Prandtl-Glauert correction."""

    def _mach(self):
        try:
            return min(max(float(self.v_mach.get()), 0.0), MACH_MAX)
        except (tk.TclError, ValueError):
            return 0.0

    def _update_mach_label(self):
        m = self._mach()
        if m <= 0.0:
            txt = (
                "Incompressible (M∞ = 0).  Move the slider to scale Cp and Cl by 1/β, β = √(1 − M∞²). "
                "The streamlines stay those of the incompressible flow."
            )
        else:
            f = pg_factor(m)
            txt = (
                f"β = √(1 − M∞²) = {pg_beta(m):.3f}   →   Cp = {f:.3f}·Cp₀,   Cl = {f:.3f}·Cl₀.  "
                "Applies to the Cp map, the probes, the body analysis and the lift curve."
            )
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
