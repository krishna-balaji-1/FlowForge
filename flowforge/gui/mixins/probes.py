"""The Probes tab: point probes and flux / circulation loops, their table and their overlay on the plot."""

import csv
import math
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from ...core import Probe, format_probe, loop_integrals, poly_props, probe_point
from ..constants import PROBE_HINTS, PROBE_KEYS, PROBE_MODES
from ..sublabel import SubLabel, lower_infinities


class ProbesMixin:
    """The Probes tab: point probes and flux / circulation loops, their table and their overlay on the plot."""

    def _build_probes_tab(self, tab):
        self.v_pmode = tk.StringVar(value=PROBE_MODES[0])
        self.v_rho = tk.StringVar(value="1.225")
        self.v_pinf = tk.StringVar(value="101325")
        mf = ttk.LabelFrame(tab, text="Probe tool", padding=6)
        mf.pack(fill="x")
        for text in PROBE_MODES:
            ttk.Radiobutton(mf, text=text, value=text, variable=self.v_pmode, command=self.on_pmode).pack(anchor="w")
        self.lbl_phint = ttk.Label(mf, text=PROBE_HINTS["off"], wraplength=330, justify="left", foreground="#0a5")
        self.lbl_phint.pack(anchor="w", pady=(4, 0))
        bf = ttk.Frame(mf)
        bf.pack(fill="x", pady=(4, 0))
        ttk.Button(bf, text="Finish loop", command=self.finish_ploop).pack(side="left", expand=True, fill="x")
        ttk.Button(bf, text="Cancel (Esc)", command=self.on_escape).pack(
            side="left", expand=True, fill="x", padx=(3, 0)
        )

        self.v_probe_x, self.v_probe_y, self.v_probe_r = (tk.StringVar(value=v) for v in ("0", "0", "1"))
        cf = ttk.LabelFrame(tab, text="Exact coordinates (point probe or circle loop)", padding=6)
        cf.pack(fill="x", pady=(6, 0))
        for column, (label, var) in enumerate((("x", self.v_probe_x), ("y", self.v_probe_y), ("radius", self.v_probe_r))):
            lbl = ttk.Label(cf, text=label)
            lbl.grid(row=0, column=2 * column, padx=(8 if column else 0, 4))
            en = ttk.Entry(cf, textvariable=var, width=7)
            en.grid(row=0, column=2 * column + 1, sticky="we")
            en.bind("<Return>", lambda e: self.update_selected_probe())
            cf.columnconfigure(2 * column + 1, weight=1)
        self._coord_frame, self._radius_widgets = cf, (lbl, en)  # the last pair built is the radius
        cb = ttk.Frame(cf)
        cb.grid(row=1, column=0, columnspan=6, sticky="we", pady=(6, 0))
        buttons = []
        for text, command in (
            ("Add point", self.add_probe_at),
            ("Add circle", self.add_circle_at),
            ("Update selected", self.update_selected_probe),
        ):
            buttons.append(ttk.Button(cb, text=text, command=command))
            buttons[-1].pack(side="left", expand=True, fill="x", padx=(0, 3))
        _, self._btn_add_circle, self._btn_update = buttons

        ff = ttk.LabelFrame(tab, text="Fluid (for the pressure)", padding=6)
        ff.pack(fill="x", pady=(6, 0))
        SubLabel(ff, text="Density ρ∞").grid(row=0, column=0, sticky="w")
        SubLabel(ff, text="Pressure p∞").grid(row=1, column=0, sticky="w")
        for r, var in ((0, self.v_rho), (1, self.v_pinf)):
            en = ttk.Entry(ff, textvariable=var, width=12)
            en.grid(row=r, column=1, sticky="we", pady=1)
            en.bind("<Return>", lambda e: self.update_probes())
            en.bind("<FocusOut>", lambda e: self.update_probes())
        SubLabel(ff, text="p = p∞ + Cp·½ρU∞²   (kg/m³, Pa for U∞ in m/s)", foreground="#444").grid(
            row=2, column=0, columnspan=2, sticky="w"
        )
        ff.columnconfigure(1, weight=1)

        tf = ttk.Frame(tab)
        tf.pack(fill="x", pady=(6, 0))
        self.ptree = ttk.Treeview(tf, columns=("name", "what"), show="headings", height=5, selectmode="browse")
        self.ptree.heading("name", text="Probe")
        self.ptree.heading("what", text="Result")
        self.ptree.column("name", width=52, stretch=False)
        self.ptree.column("what", width=250, stretch=True)
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.ptree.yview)
        self.ptree.configure(yscrollcommand=sb.set)
        self.ptree.pack(side="left", fill="x", expand=True)
        sb.pack(side="left", fill="y")
        self.ptree.bind("<<TreeviewSelect>>", self.on_ptree_select)
        self.ptree.bind("<Delete>", lambda e: self.delete_probe())
        rb = ttk.Frame(tab)
        rb.pack(fill="x", pady=(3, 0))
        ttk.Button(rb, text="Delete", command=self.delete_probe).pack(side="left", expand=True, fill="x")
        ttk.Button(rb, text="Clear all", command=self.clear_probes).pack(side="left", expand=True, fill="x", padx=3)
        ttk.Button(rb, text="Export CSV…", command=self.export_probes).pack(side="left", expand=True, fill="x")
        scroll = ttk.Scrollbar(self.f_probe_results, orient="vertical")
        scroll.pack(side="right", fill="y")
        self.ptext = tk.Text(
            self.f_probe_results,
            height=4,
            width=40,
            yscrollcommand=scroll.set,
            font=("TkFixedFont", 9),
            wrap="word",
            state="disabled",
            relief="flat",
            background="#f4f4f4",
        )
        self.ptext.pack(side="left", fill="both", expand=True)
        scroll.config(command=self.ptext.yview)

    def _pmode(self):
        try:
            return PROBE_KEYS[PROBE_MODES.index(self.v_pmode.get())]
        except ValueError:
            return "off"

    def _show_radius(self, show):
        """Point probes have no radius: hide the box, and the button that reads it, while working with one."""
        for widget in self._radius_widgets:
            if show:
                widget.grid()
            else:
                widget.grid_remove()
        self._coord_frame.columnconfigure(5, weight=int(show))
        if show:
            self._btn_add_circle.pack(side="left", expand=True, fill="x", padx=(0, 3), before=self._btn_update)
        else:
            self._btn_add_circle.pack_forget()

    def on_pmode(self):
        mode = self._pmode()
        self._pdraw = None
        self._pcirc = None
        if mode != "off" and self._draw is not None:
            self._draw = None
        if mode in ("point", "circle"):
            self._show_radius(mode == "circle")
        self.lbl_phint.config(text=PROBE_HINTS[mode])
        self.status.set(PROBE_HINTS[mode])
        self.refresh_probe_artists()

    def on_escape(self):
        if self._pdraw is not None or self._pcirc is not None:
            self._pdraw = None
            self._pcirc = None
            self.status.set("Loop cancelled.")
            self.refresh_probe_artists()
        elif self._draw is not None:
            self.cancel_draw()
        elif self._pmode() != "off":
            self.v_pmode.set(PROBE_MODES[0])
            self.on_pmode()

    def _next_pname(self, prefix):
        nums = [int(p.name[1:]) for p in self.probes if p.name.startswith(prefix) and p.name[1:].isdigit()]
        return f"{prefix}{max(nums, default=0) + 1}"

    def _name_probes(self):
        for p in self.probes:
            p.name = ""
        for p in self.probes:
            p.name = self._next_pname("P" if p.kind == "point" else "L")

    def _pick_probe(self, ev):
        best, bd = None, 12.0
        for k, p in enumerate(self.probes):
            if p.kind != "point":
                continue
            px, py = self.ax.transData.transform((p.x, p.y))
            d = math.hypot(px - ev.x, py - ev.y)
            if d < bd:
                best, bd = k, d
        return best

    def _probe_press(self, ev, mode):
        x, y = self.snap(ev.xdata), self.snap(ev.ydata)
        if mode == "point":
            k = self._pick_probe(ev)
            if k is None:
                self.probes.append(Probe("point", x, y, name=self._next_pname("P")))
                k = len(self.probes) - 1
                self._presults.append(None)
            self._probe_drag = k
            self._psel = k
            self._pick_time["probe"] = time.time()
            self._sync_probe_fields()
            self.update_probes(only=k)
            self.refresh_probe_artists()
        elif mode == "circle":
            if self._pcirc is None:
                self._pcirc = (x, y)
                self.status.set(f"Circle loop: centre ({x:g}, {y:g}) – now click a point on the circle.")
            else:
                r = math.hypot(x - self._pcirc[0], y - self._pcirc[1])
                if r < 1e-9:
                    self.status.set("The radius is zero – click somewhere else.")
                    return
                self.probes.append(Probe("circle", self._pcirc[0], self._pcirc[1], r, name=self._next_pname("L")))
                self._pcirc = None
                self._psel = len(self.probes) - 1
                self._pick_time["probe"] = time.time()
                self.update_probes()
                self._sync_probe_fields()
            self.refresh_probe_artists()
        elif mode == "polygon":
            if getattr(ev, "dblclick", False):
                self.finish_ploop()
                return
            if self._pdraw is None:
                self._pdraw = []
            self._pdraw.append((x, y))
            self.status.set(f"Polygon loop: {len(self._pdraw)} corner(s) – double-click or 'Finish loop' to close it.")
            self.refresh_probe_artists()

    def finish_ploop(self):
        if self._pmode() != "polygon" or not self._pdraw:
            self.status.set("Not drawing a polygon loop – choose the polygon tool and click some corners.")
            return
        pts = [self._pdraw[0]]
        for q in self._pdraw[1:]:  # a double-click repeats the last corner
            if math.hypot(q[0] - pts[-1][0], q[1] - pts[-1][1]) > 1e-9:
                pts.append(q)
        P = np.array(pts, float)
        if len(P) < 3 or abs(poly_props(P)[0]) < 1e-9:
            self.status.set("A loop needs at least three corners that enclose some area – keep clicking.")
            return
        self.probes.append(Probe("polygon", pts=tuple(float(v) for v in P.ravel()), name=self._next_pname("L")))
        self._pdraw = None
        self._psel = len(self.probes) - 1
        self.update_probes()
        self.refresh_probe_artists()

    def cancel_pdraw(self):
        self.on_escape()

    def _typed_numbers(self, *variables):
        try:
            values = [float(v.get()) for v in variables]
            if not all(math.isfinite(v) for v in values):
                raise ValueError
        except ValueError:
            names = "x, y and radius" if len(variables) == 3 else "x and y"
            messagebox.showerror("Probe position", f"{names} must be numbers.")
            return None
        return values

    def _probe_added(self, probe, note=""):
        self.probes.append(probe)
        self._presults.append(None)
        self._psel = len(self.probes) - 1
        self._pick_time["probe"] = time.time()
        self._show_radius(probe.kind != "point")
        self.update_probes()
        self.refresh_probe_artists()
        x0, x1, y0, y1 = *self.view[0], *self.view[1]
        outside = "" if x0 <= probe.x <= x1 and y0 <= probe.y <= y1 else " It is outside the current view."
        self.status.set(f"{probe.name} placed at ({probe.x:g}, {probe.y:g}){note}.{outside}")

    def add_probe_at(self):
        """Point probe at the typed coordinates (never snapped to the grid)."""
        if (xy := self._typed_numbers(self.v_probe_x, self.v_probe_y)) is not None:
            self._probe_added(Probe("point", *xy, name=self._next_pname("P")))

    def add_circle_at(self):
        """Circle loop with the typed centre and radius."""
        if (xyr := self._typed_numbers(self.v_probe_x, self.v_probe_y, self.v_probe_r)) is None:
            return
        if xyr[2] <= 0:
            messagebox.showerror("Probe position", "The radius must be greater than zero.")
            return
        self._probe_added(Probe("circle", *xyr, name=self._next_pname("L")), f", radius {xyr[2]:g}")

    def update_selected_probe(self):
        """Move the selected point probe, or move / resize the selected circle loop, to the typed numbers."""
        if self._psel is None or self._psel >= len(self.probes):
            self.status.set("Select a probe in the list or on the plot first.")
            return
        p = self.probes[self._psel]
        if p.kind == "polygon":
            self.status.set("Polygon loops can only be moved by redrawing them.")
            return
        values = self._typed_numbers(*(self.v_probe_x, self.v_probe_y) + ((self.v_probe_r,) if p.kind == "circle" else ()))
        if values is None or (p.kind == "circle" and values[2] <= 0):
            if values is not None:
                messagebox.showerror("Probe position", "The radius must be greater than zero.")
            return
        p.x, p.y = values[:2]
        if p.kind == "circle":
            p.r = values[2]
        self.update_probes()
        self.refresh_probe_artists()
        self.status.set(f"{p.name} updated.")

    def _sync_probe_fields(self):
        """Show the selected probe's numbers in the boxes, ready to edit."""
        if self._psel is None or self._psel >= len(self.probes) or self.probes[self._psel].kind == "polygon":
            self._show_radius(self._pmode() != "point")
            return
        p = self.probes[self._psel]
        self._show_radius(p.kind != "point")
        self.v_probe_x.set(f"{p.x:g}")
        self.v_probe_y.set(f"{p.y:g}")
        if p.kind == "circle":
            self.v_probe_r.set(f"{p.r:g}")

    def delete_probe(self):
        if self._psel is None or self._psel >= len(self.probes):
            return
        del self.probes[self._psel]
        self._presults = []
        self._psel = None
        self.update_probes()
        self.refresh_probe_artists()

    def clear_probes(self):
        self.probes = []
        self._presults = []
        self._psel = None
        self.update_probes()
        self.refresh_probe_artists()

    def on_ptree_select(self, _evt=None):
        sel = self.ptree.selection()
        if not sel:
            return
        k = int(sel[0])
        if k < len(self.probes) and k != self._psel:
            self._psel = k
            self._pick_time["probe"] = time.time()
            self._sync_probe_fields()
            self._show_probe_text()
            self.refresh_probe_artists()

    def _fluid(self):
        try:
            rho, pinf = float(self.v_rho.get()), float(self.v_pinf.get())
            if rho > 0 and math.isfinite(rho) and math.isfinite(pinf):
                return rho, pinf
        except ValueError:
            pass
        self.status.set("ρ∞ must be a positive number and p∞ a number – using 1.225 and 101325.")
        return 1.225, 101325.0

    def _measure(self, p, mach, rho, pinf):
        if not self.elements:
            return None
        try:
            if p.kind == "point":
                return probe_point(self.elements, p.x, p.y, mach, rho, pinf, list(self._anim_bodies))
            return loop_integrals(self.elements, p.outline())
        except Exception:  # a bad probe must not break the plot
            import traceback

            traceback.print_exc()
            return None

    def update_probes(self, only=None):
        """Measure the probes (all, or just index `only`) and refresh the table and the text."""
        n = len(self.probes)
        if self._psel is None or self._psel >= n:  # nothing selected (deleted, cleared, loaded): follow the tool
            self._show_radius(self._pmode() != "point")
        if len(self._presults) != n:
            self._presults, only = [None] * n, None
        mach = self._mach()
        rho, pinf = self._fluid()
        for k in range(n) if only is None else [only]:
            self._presults[k] = self._measure(self.probes[k], mach, rho, pinf)
        self.ptree.delete(*self.ptree.get_children())
        for k, (p, r) in enumerate(zip(self.probes, self._presults)):
            if r is None:
                what = "–"
            elif p.kind == "point":
                what = f"|V| = {r['speed']:.3f}" + (f"   Cp = {r['cp']:+.3f}" if r.get("cp") is not None else "")
            else:
                what = f"Γ = {r['gamma']:+.4f}   Q = {r['flux']:+.4f}"
            self.ptree.insert("", "end", iid=str(k), values=(p.name, what))
        if self._psel is not None and self._psel < n:
            self.ptree.selection_set(str(self._psel))
        self._show_probe_text()

    def _show_probe_text(self):
        self._sync_results()
        k = self._psel if self._psel is not None and self._psel < len(self.probes) else None
        if k is None:
            txt = "No probe selected." if self.probes else "No probes yet. Choose a tool above and click in the plot."
        elif k < len(self._presults):
            txt = format_probe(self.probes[k], self._presults[k], self._mach())
        else:
            txt = ""
        self.ptext.config(state="normal")
        self.ptext.delete("1.0", "end")
        self.ptext.insert("1.0", txt)
        lower_infinities(self.ptext)
        self.ptext.config(state="disabled")

    def export_probes(self):
        if not self.probes:
            self.status.set("No probes to export.")
            return
        path = filedialog.asksaveasfilename(
            parent=self.root, defaultextension=".csv", initialdir=self._last_dir, filetypes=[("CSV", "*.csv")]
        )
        if not path:
            return
        rows = []
        for p, r in zip(self.probes, self._presults):
            r = r or {}
            rows.append(
                [
                    p.name,
                    p.kind,
                    p.x if p.kind != "polygon" else "",
                    p.y if p.kind != "polygon" else "",
                    p.r if p.kind == "circle" else "",
                    r.get("u", ""),
                    r.get("v", ""),
                    r.get("speed", ""),
                    r.get("cp", ""),
                    r.get("p", ""),
                    r.get("gamma", ""),
                    r.get("exp_gamma", ""),
                    r.get("flux", ""),
                    r.get("exp_flux", ""),
                ]
            )
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(
                    [
                        "probe",
                        "kind",
                        "x",
                        "y",
                        "r",
                        "u",
                        "v",
                        "speed",
                        "Cp",
                        "p",
                        "circulation",
                        "enclosed_circulation",
                        "flux",
                        "enclosed_flux",
                    ]
                )
                w.writerows(rows)
        except OSError as exc:
            messagebox.showerror("Could not export", f"{path}\n\n{exc}")

    def refresh_probe_artists(self):
        """Redraw only the probe overlays (the flow underneath is not recomputed)."""
        for a in self._probe_arts:
            try:
                a.remove()
            except Exception:
                pass
        self._draw_probes(self.ax)
        self.canvas.draw_idle()

    def _draw_probes(self, ax):
        arts = self._probe_arts = []
        col, sel = "#c2185b", "#5e35b1"
        box = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75)
        for k, p in enumerate(self.probes):
            c = sel if k == self._psel else col
            lw = 2.8 if k == self._psel else 1.9
            if p.kind == "point":
                arts += ax.plot([p.x], [p.y], marker="+", ms=15, mew=lw, color=c, ls="", zorder=9)
                arts += ax.plot([p.x], [p.y], marker="o", ms=5, mfc="none", mec=c, mew=1.2, ls="", zorder=9)
            else:
                P = p.outline()
                arts += ax.plot(np.append(P[:, 0], P[0, 0]), np.append(P[:, 1], P[0, 1]), "-", color=c, lw=lw, zorder=9)
            qx, qy = p.anchor()
            arts.append(
                ax.text(
                    qx,
                    qy,
                    ("  " + p.name) if p.kind == "point" else p.name + " ↺",
                    color=c,
                    fontsize=9,
                    fontweight="bold",
                    ha="left",
                    va="bottom",
                    clip_on=True,
                    zorder=9.5,
                    bbox=box,
                )
            )
        if self._pdraw:
            P = np.array(self._pdraw)
            arts += ax.plot(P[:, 0], P[:, 1], "o--", color=col, ms=4, lw=1.4, zorder=9)
        if self._pcirc is not None:
            arts += ax.plot([self._pcirc[0]], [self._pcirc[1]], "x", color=col, ms=9, mew=2, zorder=9)
