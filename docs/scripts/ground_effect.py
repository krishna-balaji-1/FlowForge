"""Regenerate the README animation with python docs/scripts/ground_effect.py after installation."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from flowforge.core import E, analytic_bodies, evaluate


def scene(height):
    return [
        E("uniform", 1),
        E("wall", 1, 0, 0, 0),
        E("panel", 2, 0, 2 * height, -6, shape="naca:2412", npan=120),
    ]


def main():
    heights = 0.625 + 0.375 * np.cos(np.linspace(0, np.pi, 31))
    lift = [analytic_bodies(scene(h))[0]["cl_kj"] for h in heights]
    x, y = np.meshgrid(np.linspace(-2.2, 2.2, 180), np.linspace(0, 2.65, 110))
    ink, blue, orange = "#142c43", "#007778", "#cf481b"
    frames = []
    for h, cl in zip(heights, lift):
        fig = Figure(figsize=(10, 4.65), dpi=110, facecolor="#f7fafc")
        canvas = FigureCanvasAgg(fig)
        fig.text(0.035, 0.90, "NACA 2412   /   Ground effect", size=19, weight="bold", color=ink)
        fig.text(
            0.035,
            0.835,
            "Angle of attack  6°     •     120 panels     •     Uniform flow from left to right",
            size=11,
            color=ink,
        )
        ax = fig.add_axes([0.035, 0.14, 0.585, 0.64])
        elements = scene(h)
        psi, _, u, v = evaluate(elements, x, y)
        poly = analytic_bodies(elements)[0]["poly"]
        ax.imshow(
            1 - u**2 - v**2,
            extent=(-2.2, 2.2, 0, 2.65),
            origin="lower",
            cmap="RdBu_r",
            norm=mpl.colors.TwoSlopeNorm(0, -1.5, 1),
            interpolation="bilinear",
        )
        ax.contour(x, y, psi, levels=np.arange(-4, 5, 0.125), colors=ink, linewidths=0.78)
        ax.fill(*poly.T, color=ink, zorder=5)
        ax.axhline(0, color=ink, lw=5)
        ax.set_axis_off()
        fig.text(0.035, 0.075, "Pressure coefficient", size=10, color=ink)
        bar = fig.add_axes([0.22, 0.077, 0.4, 0.022])
        fig.colorbar(ax.images[0], cax=bar, orientation="horizontal", ticks=[-1.5, -0.75, 0, 0.5, 1])
        bar.tick_params(labelsize=8, colors=ink)
        chart = fig.add_axes([0.715, 0.215, 0.25, 0.49], facecolor="#f7fafc")
        chart.plot(heights, lift, color=blue, lw=2.6)
        chart.scatter(h, cl, color=orange, s=100, zorder=4, edgecolor="white")
        chart.set(
            xlim=(0.2, 1.05),
            ylim=(0.975, 1.225),
            xticks=[0.25, 0.5, 0.75, 1],
            xlabel="Height / chord",
            ylabel="Lift coefficient",
        )
        chart.spines[:].set_visible(False)
        chart.grid(color="#dae4ec")
        chart.set_axisbelow(True)
        fig.text(0.71, 0.75, f"h/c = {h:.2f}     $C_L$ = {cl:.3f}", size=13, color=orange, weight="bold")
        canvas.draw()
        frames.append(Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB").quantize(160))
    target = Path(__file__).resolve().parents[1] / "images/ground-effect.gif"
    frames[0].save(
        target,
        save_all=True,
        append_images=frames[1:] + frames[-2:0:-1],
        duration=[600] + [90] * 29 + [600] + [90] * 29,
        loop=0,
    )


if __name__ == "__main__":
    main()
