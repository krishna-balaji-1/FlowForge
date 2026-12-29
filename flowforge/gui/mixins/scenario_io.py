"""Saving, loading and applying scenario files."""

import json
import os
from tkinter import filedialog, messagebox

from ...core import parse_scenario, scenario_dict


class ScenarioIOMixin:
    """Saving, loading and applying scenario files."""

    def scenario_data(self):
        display = {
            "streamlines": bool(self.v_psi.get()),
            "potential_lines": bool(self.v_phi.get()),
            "dividing_streamline": bool(self.v_div.get()),
            "shade_bodies": bool(self.v_shade.get()),
            "arrows": bool(self.v_arrows.get()),
            "equal_spacing": bool(self.v_sq.get()),
            "background": self.v_bg.get(),
            "n_streamlines": int(self.v_npsi.get()),
            "n_potential_lines": int(self.v_nphi.get()),
            "view_half_width": float(self.v_L.get()),
            "mach": round(self._mach(), 4),
            "show_images": bool(self.v_wimg.get()),
            "handles": bool(self.v_handles.get()),
            "view": [[float(a) for a in self.view[0]], [float(a) for a in self.view[1]]],
        }
        animation = {
            "mode": self.v_anim.get(),
            "speed": float(self.v_aspeed.get()),
            "n_particles": int(self.v_apart.get()),
            "trail": int(self.v_atrail.get()),
            "rake": bool(self.v_rake.get()),
            "rake_n": int(self.v_rake_n.get()),
            "dye_points": [[float(x), float(y)] for x, y in self.anim.manual],
        }
        rho, pinf = self._fluid()
        return scenario_dict(
            self.elements,
            display,
            animation,
            title=self.v_preset.get(),
            probes=self.probes,
            fluid={"rho": rho, "p_inf": pinf},
        )

    def _scene_sig(self):
        """What counts as work worth saving: the elements, the probes and the fluid (not zoom or panning)."""
        return repr((self.elements, self.probes, self.v_rho.get(), self.v_pinf.get()))

    def _mark_clean(self):
        self._clean_sig = self._scene_sig()

    def on_close(self):
        if self._scene_sig() != self._clean_sig:
            answer = messagebox.askyesnocancel(
                "Unsaved changes", "Save your changes before closing?", parent=self.root
            )
            if answer is None or (answer and not self.save_scenario()):
                return
        self.root.destroy()

    def save_scenario(self):
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save scenario",
            defaultextension=".json",
            initialdir=self._last_dir,
            initialfile="scenario.json",
            filetypes=[("FlowForge scenario", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return False
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self.scenario_data(), fh, indent=2, ensure_ascii=False)
                fh.write("\n")
        except OSError as exc:
            messagebox.showerror("Could not save scenario", f"{path}\n\n{exc}")
            return False
        self._last_dir = os.path.dirname(path)
        self._mark_clean()
        self.status.set(f"Scenario saved to {path}")
        return True

    def load_scenario(self, path=None):
        if not path:
            path = filedialog.askopenfilename(
                parent=self.root,
                title="Load scenario",
                initialdir=self._last_dir,
                filetypes=[("FlowForge scenario", "*.json"), ("All files", "*.*")],
            )
            if not path:
                return
        try:
            with open(path, encoding="utf-8") as fh:
                sc = parse_scenario(json.load(fh))
        except (OSError, ValueError) as exc:  # ValueError covers bad JSON and ScenarioError
            messagebox.showerror("Could not load scenario", f"{path}\n\n{exc}")
            return
        self._last_dir = os.path.dirname(path)
        self.apply_scenario(sc, os.path.basename(path))
        self._mark_clean()

    def apply_scenario(self, sc, name=""):
        d, a = sc["display"], sc["animation"]
        self._push_undo("load scenario")
        self.elements = sc["elements"]
        for key, var in (
            ("streamlines", self.v_psi),
            ("potential_lines", self.v_phi),
            ("dividing_streamline", self.v_div),
            ("shade_bodies", self.v_shade),
            ("arrows", self.v_arrows),
            ("equal_spacing", self.v_sq),
            ("background", self.v_bg),
            ("n_streamlines", self.v_npsi),
            ("n_potential_lines", self.v_nphi),
            ("mach", self.v_mach),
            ("show_images", self.v_wimg),
            ("handles", self.v_handles),
        ):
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
        self.view = self._square_view(*view)  # a hand-edited, non-square view would reshape the plot box
        for key, var in (
            ("mode", self.v_anim),
            ("speed", self.v_aspeed),
            ("n_particles", self.v_apart),
            ("trail", self.v_atrail),
            ("rake", self.v_rake),
            ("rake_n", self.v_rake_n),
        ):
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
