"""The two analysis windows: surface pressure / circulation / lift of a body, and the lift curve."""

import math
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..core import cp_critical, critical_mach, pg_beta, pg_factor
from .dpi import px
from .sublabel import SubLabel


class BodyWindow:
    """Separate window: surface Cp, circulation, lift and drag of the closed body in the plot."""

    def __init__(self, app):
        self.app = app
        self.info = None
        self.mach = 0.0
        self.top = tk.Toplevel(app.root)
        self.top.title("Body analysis – surface pressure, circulation, lift")
        self.top.geometry(f"{px(self.top, 780)}x{px(self.top, 640)}")
        self.fig = Figure(figsize=(7.4, 4.8), dpi=100, constrained_layout=True)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.top)
        bar = ttk.Frame(self.top)
        bar.pack(side="bottom", fill="x")
        ttk.Button(bar, text="Export Cp (CSV)", command=self.export).pack(side="right", padx=8, pady=4)
        self.txt = tk.StringVar()
        SubLabel(bar, textvariable=self.txt, wrap=True).pack(
            side="left", fill="x", expand=True, padx=8, pady=6
        )
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.top.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        self.app.body_win = None
        self.top.destroy()

    def export(self):
        if self.info is None:
            return
        path = filedialog.asksaveasfilename(parent=self.top, defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        i = self.info
        f = pg_factor(self.mach)
        np.savetxt(
            path,
            np.column_stack([i["xhat"], i["upper"].astype(int), i["cp"], i["cp"] * f]),
            delimiter=",",
            header=f"x_over_c,upper_surface(1=upper 0=lower),Cp_incompressible,Cp_PG_M{self.mach:.3f}",
            comments="",
        )

    def show(self, info, theory, msg, mach=0.0):
        ax = self.ax
        ax.clear()
        self.info = info
        self.mach = mach
        ax.grid(True, ls=":", alpha=0.4)
        if info is None:
            ax.text(
                0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", fontsize=10, color="#555", wrap=True
            )
            ax.set_xticks([])
            ax.set_yticks([])
            self.txt.set("")
            self.canvas.draw_idle()
            return
        U, c, g = info["U"], info["chord"], info["gamma"]
        up = info["upper"]
        f = pg_factor(mach)
        for mask, col, lab in (
            (up, "#1f6fd0", info.get("upper_label", "upper surface (left of the stream)")),
            (~up, "#d9382a", "lower surface"),
        ):
            if mask.any():
                i = np.argsort(info["xhat"][mask])
                if mach > 0:
                    ax.plot(
                        info["xhat"][mask][i],
                        info["cp"][mask][i],
                        "-",
                        color="0.75",
                        lw=1.0,
                        label="incompressible" if col == "#1f6fd0" else None,
                    )
                ax.plot(
                    info["xhat"][mask][i],
                    info["cp"][mask][i] * f,
                    ".-",
                    color=col,
                    ms=3,
                    lw=1.2,
                    label=lab + (f"  (P–G, $M_\\infty$ = {mach:.2f})" if mach > 0 else ""),
                )
        cp_min0 = float(np.min(info["cp"]))
        mcrit = critical_mach(cp_min0)
        if mach > 0:
            cps = cp_critical(mach)
            ax.axhline(cps, color="#8e24aa", ls="-.", lw=1.3, label=f"sonic Cp* = {cps:.3f}")
            if cp_min0 * f < cps:
                ax.axhspan(cp_min0 * f * 1.05, cps, color="#8e24aa", alpha=0.10)
        if theory is not None:
            R, G = theory
            th = np.linspace(-math.pi, math.pi, 721)
            ax.plot(
                0.5 * (1.0 + np.cos(th)),
                1.0 - (-2.0 * np.sin(th) + G / (2 * math.pi * R * U)) ** 2,
                "k--",
                lw=1.4,
                label="exact, circular cylinder (incompressible)",
            )
        ax.axhline(0.0, color="0.5", lw=0.8)
        ax.invert_yaxis()  # suction (negative Cp) up, as in aerodynamics
        ax.set_xlabel(info.get("xlabel", "x / c    (along the free stream; 0 = leading edge)"))
        ax.set_ylabel(r"Cp = 1 − V² / $U_\infty^2$")
        ax.legend(loc="best", fontsize=8, framealpha=0.9)
        text = (
            f"U∞ = {U:g}   chord c = {c:.4g}   (analysing the largest of {info['n_bodies']} closed bod"
            f"{'y' if info['n_bodies'] == 1 else 'ies'})\n"
            f"Circulation  Γ = ∮V·dl = {g:+.4f}     Kutta–Joukowski:  L'/ρ = −U∞Γ = {-U * g:+.4f}"
            f"    Cl = −2Γ/(U∞c) = {info['cl_kj']:+.4f}\n"
            f"Pressure integration:  Cl = {info['cl']:+.4f}    Cd = {info['cd']:+.4f}"
            f"    (d'Alembert: Cd = 0;  Cl, Cd are L', D' / (½ρU∞²c))"
        )
        if mach > 0:
            text += (
                f"\nPrandtl–Glauert, M∞ = {mach:.2f}, β = {pg_beta(mach):.3f}:  Cl = {info['cl_kj'] * f:+.4f}"
                f"  (Cl₀/β),  Cp_min = {cp_min0 * f:+.3f}  (incompressible {cp_min0:+.3f})"
            )
        if mcrit is not None:
            text += f"\nCritical Mach number (Cp_min₀/β = Cp*):  M_crit ≈ {mcrit:.3f}"
            if mach >= mcrit:
                text += "   — M∞ is above it: the flow is supersonic somewhere and the rule no longer holds"
        self.txt.set(text)
        self.canvas.draw_idle()


class LiftWindow:
    """Separate window: lift coefficient against angle of attack of the selected airfoil."""

    def __init__(self, app):
        self.app = app
        self.res = None
        self.title = ""
        self.mach = 0.0
        self.top = tk.Toplevel(app.root)
        self.top.title("Lift vs angle of attack")
        self.top.geometry(f"{px(self.top, 780)}x{px(self.top, 640)}")
        self.fig = Figure(figsize=(7.4, 4.8), dpi=100, constrained_layout=True)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.top)
        bar = ttk.Frame(self.top)
        bar.pack(side="bottom", fill="x")
        ttk.Button(bar, text="Export (CSV)", command=self.export).pack(side="right", padx=8, pady=4)
        ttk.Button(bar, text="Recompute", command=app.refresh_lift).pack(side="right", pady=4)
        self.txt = tk.StringVar()
        ttk.Label(bar, textvariable=self.txt, justify="left", font=("TkFixedFont", 9), padding=(8, 6)).pack(
            side="left", fill="x", expand=True
        )
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.top.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        self.app.lift_win = None
        self.top.destroy()

    def export(self):
        if self.res is None:
            return
        path = filedialog.asksaveasfilename(parent=self.top, defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        names = list(self.res["curves"])
        np.savetxt(
            path,
            np.column_stack([self.res["alpha"]] + [self.res["curves"][k] for k in names]),
            delimiter=",",
            header="alpha_deg," + ",".join(n.replace(",", ";") for n in names),
            comments="",
        )

    def set_mach(self, mach):
        """Re-plot the last result with a new Mach number (no recomputation)."""
        self.mach = mach
        if self.res is not None:
            self.show(self.res, "", self.title, mach)

    def show(self, res, msg, title="", mach=None):
        ax = self.ax
        ax.clear()
        self.res = res
        self.title = title
        if mach is None:
            mach = self.mach
        self.mach = mach
        ax.grid(True, ls=":", alpha=0.4)
        if res is None:
            ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", fontsize=10, color="#555")
            ax.set_xticks([])
            ax.set_yticks([])
            self.txt.set("")
            self.canvas.draw_idle()
            return
        al = res["alpha"]
        styles = [("k", "-", None), ("#1f6fd0", "-", "o"), ("0.45", "--", None), ("#e08a00", "--", "s")]
        lines = []
        curves = dict(res["curves"])
        if mach > 0:  # Prandtl-Glauert: Cl = Cl0 / beta
            base = next((k for k in curves if k.startswith("Source panels")), next(iter(curves)))
            curves[f"{base.split(' (')[0]} ÷ β  (P–G, $M_\\infty$ = {mach:.2f})"] = curves[base] * pg_factor(mach)
        plain = [(n, c) for n, c in curves.items() if "P–G" not in n]
        pgc = [(n, c) for n, c in curves.items() if "P–G" in n]
        for (name, cl), (col, ls, mk) in list(zip(plain, styles[:3])) + [(q, styles[3]) for q in pgc]:
            ax.plot(al, cl, color=col, ls=ls, marker=mk, ms=3.5, lw=1.6, label=name)
            ok = np.isfinite(cl)
            if ok.sum() > 2:
                s, c0 = np.polyfit(np.radians(al[ok]), cl[ok], 1)
                lines.append(
                    f"{name[:34]:<34} slope = {s / (2 * math.pi):.3f} · 2π     α₀ = {math.degrees(-c0 / s):+.2f}°"
                )
        if res["alpha_now"] is not None and np.isfinite(res["cl_now"]):
            ax.plot(
                [res["alpha_now"]], [res["cl_now"]], "o", mfc="#e6194b", mec="k", ms=9, zorder=5, label="current scene"
            )
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axvline(0, color="0.5", lw=0.8)
        ax.set_xlabel("angle of attack  α = stream direction − chord direction  (°)")
        ax.set_ylabel(r"Cl = −2Γ / ($U_\infty$ c)")
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
        self.txt.set(
            "\n".join(lines)
            + "\nPotential flow has no stall: real airfoils leave the line at high α."
            + (f"\n{res['note']}" if res.get("note") else "")
        )
        self.canvas.draw_idle()
