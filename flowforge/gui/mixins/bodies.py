"""The Bodies tab: panel bodies, Joukowski airfoils, imported / drawn outlines and the body readout."""

import math
import os
import tkinter as tk
from dataclasses import replace
from tkinter import filedialog, messagebox, ttk

import numpy as np

from ...core import (
    KIND_NAMES,
    AirfoilFileError,
    Element,
    analytic_bodies,
    body_geometry,
    jou_setup,
    naca_code_error,
    panel_shape,
    parse_airfoil_dat,
    pg_factor,
    poly_props,
)
from ..constants import PANEL_SHAPES, PROBE_MODES


class BodiesMixin:
    """The Bodies tab: panel bodies, Joukowski airfoils, imported / drawn outlines and the body readout."""

    def _build_body_forms(self, tab):
        self.v_pshape = tk.StringVar(value=PANEL_SHAPES[0])
        self.v_pcode = tk.StringVar(value="2412")
        self.v_psize = tk.StringVar(value="2")
        self.v_px, self.v_py = tk.StringVar(value="0"), tk.StringVar(value="0")
        self.v_pang = tk.StringVar(value="-6")
        self.v_pnpan = tk.StringVar(value="100")
        self.v_pkutta = tk.BooleanVar(value=True)
        self.v_jc, self.v_jeps, self.v_jkap = (
            tk.StringVar(value="1"),
            tk.StringVar(value="0.1"),
            tk.StringVar(value="0.06"),
        )
        self.v_jx, self.v_jy = tk.StringVar(value="0"), tk.StringVar(value="0")
        self.v_jang = tk.StringVar(value="-8")
        self.v_jkutta = tk.BooleanVar(value=True)

        def entry(parent, r, c, var, apply):
            en = ttk.Entry(parent, textvariable=var, width=8)
            en.grid(row=r, column=c, sticky="we", padx=(0, 6), pady=1)
            self._live(en, apply)
            return en

        self.f_panel = pf = ttk.LabelFrame(tab, text="Source-panel body", padding=6)
        ttk.Label(pf, text="Shape").grid(row=0, column=0, sticky="w")
        cb = ttk.Combobox(pf, textvariable=self.v_pshape, values=PANEL_SHAPES, state="readonly", width=22)
        cb.grid(row=0, column=1, columnspan=3, sticky="we", pady=1)
        cb.bind("<<ComboboxSelected>>", lambda ev: (self.on_pshape_changed(), self.sel is not None and self.apply_panel_body()))
        self.lbl_pcode = ttk.Label(pf, text="NACA code (2412, 23012)")
        self.lbl_pcode.grid(row=1, column=0, sticky="w")
        entry(pf, 1, 1, self.v_pcode, self.apply_panel_body)
        ttk.Label(pf, text="Chord / size c").grid(row=1, column=2, sticky="w")
        entry(pf, 1, 3, self.v_psize, self.apply_panel_body)
        ttk.Label(pf, text="x").grid(row=2, column=0, sticky="w")
        entry(pf, 2, 1, self.v_px, self.apply_panel_body)
        ttk.Label(pf, text="y").grid(row=2, column=2, sticky="w")
        entry(pf, 2, 3, self.v_py, self.apply_panel_body)
        ttk.Label(pf, text="Rotation (° CCW)").grid(row=3, column=0, sticky="w")
        entry(pf, 3, 1, self.v_pang, self.apply_panel_body)
        ttk.Label(pf, text="Panels").grid(row=3, column=2, sticky="w")
        entry(pf, 3, 3, self.v_pnpan, self.apply_panel_body)
        ttk.Checkbutton(
            pf,
            text="Kutta condition (sharp trailing edge → lift)",
            variable=self.v_pkutta,
            command=self.apply_panel_body,
        ).grid(row=4, column=0, columnspan=4, sticky="w")
        for c in (1, 3):
            pf.columnconfigure(c, weight=1)

        self.f_jou = jf = ttk.LabelFrame(tab, text="Joukowski airfoil (exact)", padding=6)
        for r, (l1, v1, l2, v2) in enumerate(
            (
                ("c  (chord ≈ 4c)", self.v_jc, "Thickness ε", self.v_jeps),
                ("Camber κ", self.v_jkap, "Rotation (° CCW)", self.v_jang),
                ("x", self.v_jx, "y", self.v_jy),
            )
        ):
            ttk.Label(jf, text=l1).grid(row=r, column=0, sticky="w")
            entry(jf, r, 1, v1, self.apply_jou_body)
            ttk.Label(jf, text=l2).grid(row=r, column=2, sticky="w")
            entry(jf, r, 3, v2, self.apply_jou_body)
        ttk.Checkbutton(
            jf, text="Kutta condition (off: Γ = 0, no lift)", variable=self.v_jkutta, command=self.apply_jou_body
        ).grid(row=3, column=0, columnspan=4, sticky="w")
        ttk.Button(jf, text="Convert to panel body  (so that it can sit near a wall)", command=self.convert_jou).grid(
            row=5, column=0, columnspan=4, sticky="we", pady=(3, 0)
        )
        for c in (1, 3):
            jf.columnconfigure(c, weight=1)

    def on_pshape_changed(self):
        k = self.v_pshape.get()
        if k == PANEL_SHAPES[1]:
            self.lbl_pcode.config(text="Thickness b/a (1 = circle)")
            if self.v_pcode.get().strip().isdigit() and len(self.v_pcode.get().strip()) in (4, 5):
                self.v_pcode.set("1")
        elif k == PANEL_SHAPES[0]:
            self.lbl_pcode.config(text="NACA code (2412, 23012)")
            code = self.v_pcode.get().strip()
            if not (code.isdigit() and len(code) in (4, 5)):
                self.v_pcode.set("2412")
        else:
            self.lbl_pcode.config(text="Outline name")
            if self.v_pcode.get().strip().replace(".", "", 1).isdigit():  # still a NACA code / ratio from another shape
                self.v_pcode.set(self._last_label)

    def _num(self, var, name, lo=None, hi=None):
        try:
            val = float(var.get())
        except ValueError:
            raise ValueError(f"{name}: please enter a number.") from None
        if not math.isfinite(val) or (lo is not None and val < lo) or (hi is not None and val > hi):
            raise ValueError(
                f"{name} must be a number between {lo} and {hi}."
                if lo is not None
                else f"{name} must be a finite number."
            )
        return val

    def read_panel_form(self, base=None, outline=None):
        try:
            e = replace(base) if base is not None else Element("panel")
            e.kind = "panel"
            e.strength = self._num(self.v_psize, "Chord / size c", 1e-3, 1e3)
            e.x, e.y = self._num(self.v_px, "x"), self._num(self.v_py, "y")
            e.angle = self._num(self.v_pang, "Rotation")
            npan = int(self._num(self.v_pnpan, "Panels", 40, 400))
            e.npan = npan - npan % 2
            e.kutta = bool(self.v_pkutta.get())
            sh = self.v_pshape.get()
            if sh == PANEL_SHAPES[0]:
                code = self.v_pcode.get().strip()
                err = naca_code_error(code)
                if err:
                    raise ValueError(err)
                e.shape, e.pts, e.label = "naca:" + code, (), ""
            elif sh == PANEL_SHAPES[1]:
                e.shape, e.pts, e.label = "ellipse", (), ""
                e.thick = self._num(self.v_pcode, "Thickness b/a", 0.02, 1.0)
            else:
                if outline is not None:  # a freshly imported outline
                    pts, label = outline
                else:  # edit the base, duplicate the selected outline,
                    src = (
                        base
                        if base is not None
                        # or fall back on the last drawn / imported one
                        else (
                            self.elements[self.sel] if self.sel is not None and self.sel < len(self.elements) else None
                        )
                    )
                    same = src is not None and src.kind == "panel" and src.shape == "polygon" and bool(src.pts)
                    pts, label = (src.pts, src.label) if same else (self._last_poly, self._last_label)
                    label = self.v_pcode.get().strip()[:60] or label
                if not pts:
                    raise ValueError("No outline yet – press Add → Draw polygon or import a .dat file first.")
                e.shape, e.pts, e.label = "polygon", pts, label
            return e
        except ValueError as err:
            self.status.set(str(err))
            return None

    def read_jou_form(self, base=None):
        try:
            e = replace(base) if base is not None else Element("joukowski")
            e.kind = "joukowski"
            e.strength = self._num(self.v_jc, "c", 1e-3, 1e3)
            e.thick = self._num(self.v_jeps, "Thickness ε", 0.01, 0.6)
            e.camber = self._num(self.v_jkap, "Camber κ", -0.4, 0.4)
            e.x, e.y = self._num(self.v_jx, "x"), self._num(self.v_jy, "y")
            e.angle = self._num(self.v_jang, "Rotation")
            e.kutta = bool(self.v_jkutta.get())
            return e
        except ValueError as err:
            self.status.set(str(err))
            return None

    def convert_jou(self):
        """Replace the selected Joukowski airfoil by a source-panel body with the same outline, position and rotation.
        The exact solution is only valid for an isolated airfoil; a panel body can be imaged by a wall."""
        i = self.sel
        if i is None or i >= len(self.elements) or self.elements[i].kind != "joukowski":
            self.status.set("Select a Joukowski airfoil in the table first.")
            return
        e = self.elements[i]
        p = jou_setup(e)
        z = p["zch"][::2] / p["chord"]  # chord frame, chord 1, trailing edge first
        pts = tuple(float(v) for zz in z for v in (zz.real, zz.imag))
        new = Element(
            "panel",
            float(p["chord"]),
            e.x,
            e.y,
            e.angle,
            shape="polygon",
            pts=pts,
            kutta=e.kutta,
            npan=200,
            label=f"Joukowski c={e.strength:g}"[:60],
        )

        def gamma_of(el):  # the comparison leaves the wall out
            scene = [x for x in self.elements if x.kind != "wall"]
            scene = [new if x is e else x for x in scene] if el is new else scene
            b = next((b for b in analytic_bodies(scene) if scene[b["i"]] is el), None)
            return None if b is None else b["gamma"]

        g_exact, g_panel = gamma_of(e), gamma_of(new)
        self._push_undo("convert Joukowski airfoil")
        self.elements[i] = new
        self.refresh_tree(select=i)
        self.write_form(new)
        self.redraw()
        msg = "Joukowski airfoil converted to a panel body (same outline, position and rotation)."
        if e.kutta and g_exact and g_panel and abs(g_exact) > 1e-9:
            msg += (
                f"  Γ exact {g_exact:+.4f} → panels {g_panel:+.4f} ({100 * (g_panel / g_exact - 1):+.1f} %, the usual "
                "panel error at a cusped trailing edge)."
            )
        self.status.set(msg)

    def import_dat(self, path=None):
        """Import an airfoil coordinate file (.dat) as a new source-panel body.  Size, position, rotation, number of
        panels and the Kutta switch are taken from the form above the button."""
        if not path:
            path = filedialog.askopenfilename(
                parent=self.root,
                title="Import airfoil coordinates",
                initialdir=self._last_dir,
                filetypes=[("Airfoil coordinates", "*.dat *.txt *.csv *.cor"), ("All files", "*.*")],
            )
            if not path:
                return
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                res = parse_airfoil_dat(fh.read(3_000_000))
        except (OSError, AirfoilFileError) as exc:
            messagebox.showerror("Could not import the airfoil", f"{path}\n\n{exc}")
            return
        self._last_dir = os.path.dirname(path)
        name = (res["name"] or os.path.splitext(os.path.basename(path))[0])[:60]
        flat = tuple(float(v) for v in res["pts"].ravel())
        old_shape = self.v_pshape.get()
        self.v_pshape.set(PANEL_SHAPES[2])
        e = self.read_panel_form(None, outline=(flat, name))
        if e is None:  # a bad number in the form: nothing was added
            self.v_pshape.set(old_shape)
            return
        self._last_poly, self._last_label = flat, name
        self.v_pcode.set(name)
        self.on_pshape_changed()
        self._body_added(e)
        msg = f"Imported '{name}': {res['n']} points ({res['fmt']} format)"
        if res["tc"] is not None:
            msg += f", t/c = {100 * res['tc']:.1f} %, max camber = {100 * res['camber']:.1f} %"
        g = body_geometry(e)
        if e.kutta and (g is None or g["te"] is None) and not any("blunt" in n for n in res["notes"]):
            res["notes"].append("no sharp trailing edge found, so no Kutta condition (Γ = 0)")
        self.status.set(msg + (".  " + "; ".join(res["notes"]) + "." if res["notes"] else "."))

    def _body_added(self, e):
        self._push_undo("add body")
        self.elements.append(e)
        self.refresh_tree(select=len(self.elements) - 1)
        self.write_form(e)
        self.redraw()

    def add_panel_body(self):
        e = self.read_panel_form(None)
        if e is not None:
            self._body_added(e)

    def add_jou_body(self):
        e = self.read_jou_form(None)
        if e is not None:
            self._body_added(e)

    def _apply_body(self, kind, reader):
        if self.sel is None or self.elements[self.sel].kind != kind:
            self.status.set(
                "Select a " + KIND_NAMES[kind].lower() + " in the table to edit it – "
                "or use the 'Add' button to create one."
            )
            return
        old = self.elements[self.sel]
        e = reader(old)
        if e is None:
            return
        if e != old:
            self._push_undo("edit body")
            self.elements[self.sel] = e
        self.refresh_tree(select=self.sel)
        self.write_form(e)
        self.redraw()

    def apply_panel_body(self):
        self._apply_body("panel", self.read_panel_form)

    def apply_jou_body(self):
        self._apply_body("joukowski", self.read_jou_form)

    def write_body_form(self, e):
        """Show a selected panel / Joukowski element in the Bodies tab."""
        if e.kind == "panel":
            sh = panel_shape(e)
            self.v_pshape.set(
                PANEL_SHAPES[0] if sh.startswith("naca:") else PANEL_SHAPES[1] if sh == "ellipse" else PANEL_SHAPES[2]
            )
            self.v_pcode.set(sh[5:] if sh.startswith("naca:") else f"{e.thick:g}" if sh == "ellipse" else e.label)
            self.on_pshape_changed()
            if sh == "polygon":
                self.v_pcode.set(e.label)
            self.v_psize.set(f"{e.strength:g}")
            self.v_px.set(f"{e.x:g}")
            self.v_py.set(f"{e.y:g}")
            self.v_pang.set(f"{e.angle:g}")
            self.v_pnpan.set(str(e.npan))
            self.v_pkutta.set(e.kutta)
        elif e.kind == "joukowski":
            self.v_jc.set(f"{e.strength:g}")
            self.v_jeps.set(f"{e.thick:g}")
            self.v_jkap.set(f"{e.camber:g}")
            self.v_jx.set(f"{e.x:g}")
            self.v_jy.set(f"{e.y:g}")
            self.v_jang.set(f"{e.angle:g}")
            self.v_jkutta.set(e.kutta)

    def _sync_body_xy(self, e):
        if e.kind == "panel":
            self.v_px.set(f"{e.x:g}")
            self.v_py.set(f"{e.y:g}")
        elif e.kind == "joukowski":
            self.v_jx.set(f"{e.x:g}")
            self.v_jy.set(f"{e.y:g}")

    # ---- drawing a polygon body with the mouse
    def start_draw(self):
        self.v_pmode.set(PROBE_MODES[0])
        self._pdraw = self._pcirc = None
        self._draw = []
        self._show_settings()
        self.status.set(
            "Drawing a body: click its corners on the plot, then double-click or press 'Finish drawing'. "
            "A sharp corner (< 80°) becomes the trailing edge for the Kutta condition."
        )
        self.redraw(fast=True)

    def cancel_draw(self):
        if self._draw is None:
            return
        self._draw = None
        self._show_settings()
        self.status.set("Drawing cancelled.")
        self.redraw()

    def finish_draw(self):
        if self._draw is None:
            self.status.set("Not drawing – press Add → Draw polygon first.")
            return
        P = np.array(self._draw, float)
        if len(P) > 1 and np.hypot(*(P[-1] - P[-2])) < 1e-9:  # a double-click repeats the last corner
            P = P[:-1]
        if len(P) < 3 or abs(poly_props(P)[0]) < 1e-9:
            self.status.set("A body needs at least three corners that enclose some area – keep clicking.")
            return
        _, cen = poly_props(P)
        rel = P - cen
        flat = tuple(float(v) for v in rel.ravel())
        try:
            npan = int(float(self.v_pnpan.get()))
        except ValueError:
            npan = 100
        e = Element(
            "panel",
            1.0,
            float(cen[0]),
            float(cen[1]),
            0.0,
            shape="polygon",
            pts=flat,
            kutta=bool(self.v_pkutta.get()),
            npan=max(40, min(400, npan)),
        )
        self._draw = None
        self._last_poly = flat
        self._last_label = ""
        self._body_added(e)
        g = body_geometry(e)
        self.status.set(
            "Added the drawn body."
            + (
                ""
                if g is None or g["te"] is not None or not e.kutta
                else " No sharp corner found, so there is no Kutta condition (Γ = 0)."
            )
        )

    def _draw_preview(self, ax):
        if not self._draw:
            return
        P = np.array(self._draw)
        ax.plot(P[:, 0], P[:, 1], "-o", color="#c2185b", ms=5, lw=1.6, zorder=9)
        if len(P) >= 3:
            ax.plot([P[-1, 0], P[0, 0]], [P[-1, 1], P[0, 1]], "--", color="#c2185b", lw=1.2, zorder=9)

    # ---- readout under the Bodies tab
    def _update_body_info(self, abod):
        self._sync_results()
        if not abod:
            self.v_binfo.set("No panel / Joukowski body in the scene.")
            return
        b = next((q for q in abod if q["i"] == self.sel), abod[0])
        e = self.elements[b["i"]]
        lines = [f"Body #{b['i'] + 1}: {e.title}"]
        if b["U"] < 1e-12:
            lines.append("Add a uniform flow to get α, Γ and Cl.")
        else:
            lines.append(f"α = {b['alpha']:+.2f}°   chord = {b['chord']:.3f}")
            lines.append(f"Γ = {b['gamma']:+.4f}   Cl = −2Γ/(U c) = {b['cl_kj']:+.4f}")
            if self._mach() > 0:
                mach = self._mach()
                lines.append(f"Prandtl–Glauert, M∞ = {mach:.2f}:  Cl = Cl₀/β = {b['cl_kj'] * pg_factor(mach):+.4f}")
        if e.kind == "joukowski":
            inf = jou_setup(e)["info"]
            lines.append(
                f"t/c = {100 * inf['tc']:.1f} %   camber = {100 * inf['camber']:.1f} %   α₀ = {inf['alpha0']:+.2f}°"
            )
        if not b["kutta"]:
            lines.append("No Kutta condition (switched off or no sharp trailing edge): Γ = 0.")
        self.v_binfo.set("\n".join(lines))
