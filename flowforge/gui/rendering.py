"""Drawing primitives of the plot.

Every function draws on a matplotlib ``Axes`` and holds no application state, so the pictures can be
produced without a window::

    fig = Figure(); ax = fig.add_subplot(111)
    draw_wall(ax, wall_of(scene), span=10.0)
"""

import math

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from ..core import KIND_NAMES, MARKER_COLOR, TWO_PI, image_elements, surface_stagnation, wall_mirror


def draw_corner_wedge(ax, e, span):
    """Walls (thick lines) and hatched solid region of a corner / power-law flow."""
    W = math.pi / e.n
    a0 = math.radians(e.angle)
    far = 4.0 * span
    walls = [a0]
    if W < TWO_PI - 1e-9:
        walls.append(a0 + W)
        ang = np.linspace(a0 + W, a0 + TWO_PI, 60)
        ax.fill(
            np.concatenate([[e.x], e.x + far * np.cos(ang)]),
            np.concatenate([[e.y], e.y + far * np.sin(ang)]),
            facecolor="0.88",
            edgecolor="0.55",
            hatch="//",
            linewidth=0,
            zorder=2.4,
        )
    for a in walls:
        ax.plot(
            [e.x, e.x + far * math.cos(a)],
            [e.y, e.y + far * math.sin(a)],
            color="0.15",
            lw=3.2,
            solid_capstyle="butt",
            zorder=5,
        )


def draw_closed_bodies(ax, abod, bodies, shade):
    """Grey fill of the closed bodies found from the dividing streamlines, and the outline (and fill) of the panel /
    Joukowski bodies."""
    for poly in bodies:
        ax.fill(poly[:, 0], poly[:, 1], facecolor="0.72", edgecolor="none", zorder=2.5)
    for b in abod:
        P = b["poly"]
        if shade:
            ax.fill(P[:, 0], P[:, 1], facecolor="0.72", edgecolor="none", zorder=2.5)
        ax.plot(
            np.append(P[:, 0], P[0, 0]),
            np.append(P[:, 1], P[0, 1]),
            color="k",
            lw=1.8,
            zorder=4,
            solid_joinstyle="round",
        )


def draw_wall(ax, wall, span):
    """Hatched solid side of a wall / wedge and the wall lines themselves."""
    px, py, dx, dy, nw = wall
    far = 4.0 * span
    a0 = math.atan2(dy, dx)
    ang = np.linspace(a0 + math.pi / nw, a0 + TWO_PI, 90)  # solid side: from the second wall round to the first
    ax.fill(
        np.concatenate([[px], px + far * np.cos(ang)]),
        np.concatenate([[py], py + far * np.sin(ang)]),
        facecolor="0.88",
        edgecolor="0.55",
        hatch="//",
        linewidth=0,
        zorder=5.5,
    )
    for aw in (a0, a0 + math.pi) if nw == 1 else (a0, a0 + math.pi / nw):
        ax.plot(
            [px, px + far * math.cos(aw)],
            [py, py + far * math.sin(aw)],
            color="0.15",
            lw=3.2,
            solid_capstyle="butt",
            zorder=5.6,
        )


def draw_wall_images(ax, els, abod, wall, span):
    """The images of a wall / corner as hollow markers (and the dashed outlines of imaged panel bodies)."""
    for ie in image_elements(els):
        if ie.kind == "doublet":
            col = MARKER_COLOR["doublet"]
            ax.plot(ie.x, ie.y, "D", ms=10, mfc="none", mec=col, mew=1.8, zorder=7.5)
            d = 0.07 * span * (1 if ie.strength >= 0 else -1)
            a_ = math.radians(ie.angle)
            ax.add_patch(
                FancyArrowPatch(
                    (ie.x, ie.y),
                    (ie.x + d * math.cos(a_), ie.y + d * math.sin(a_)),
                    arrowstyle="-|>",
                    mutation_scale=10,
                    shrinkA=2,
                    shrinkB=2,
                    color=col,
                    lw=1.8,
                    ls="--",
                    zorder=7.5,
                    clip_on=True,
                )
            )
        else:
            if ie.kind == "vortex":
                col, sym = MARKER_COLOR["vortex"], ("↺" if ie.strength >= 0 else "↻")
            else:
                col = MARKER_COLOR["source" if ie.signed >= 0 else "sink"]
                sym = "+" if ie.signed >= 0 else "−"
            ax.plot(ie.x, ie.y, "o", ms=16, mfc="none", mec=col, mew=2.0, zorder=7.5)
            ax.text(
                ie.x,
                ie.y,
                sym,
                color=col,
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                zorder=7.6,
                clip_on=True,
            )
    for b in abod:
        if b["imaged"]:
            xm, ym = wall_mirror(wall, b["poly"][:, 0], b["poly"][:, 1])
            ax.plot(np.append(xm, xm[0]), np.append(ym, ym[0]), "--", color="0.2", lw=1.3, zorder=7.5)


def draw_arrows(ax, X, Y, u, v, base, N, h):
    """Unit direction arrows of the velocity on a coarse sub-grid (masked where the field is not valid)."""
    q = max(1, N // 22)
    Xq, Yq = X[::q, ::q], Y[::q, ::q]
    uq, vq = u[::q, ::q], v[::q, ::q]
    mag = np.hypot(uq, vq)
    bad = base[::q, ::q] | ~np.isfinite(mag) | (mag < 1e-12)
    mag = np.where(bad, 1.0, mag)
    un = np.ma.masked_where(bad, uq / mag)
    vn = np.ma.masked_where(bad, vq / mag)
    ax.quiver(
        Xq,
        Yq,
        un,
        vn,
        color="#333333",
        alpha=0.65,
        angles="xy",
        scale_units="xy",
        scale=1.0 / (0.55 * q * h),
        pivot="mid",
        width=0.0028,
        headwidth=4,
        headlength=5,
        zorder=3,
    )


def draw_dividing_streamlines(ax, paths, stags, abod):
    """Dividing streamlines (thick black) and stagnation points (white dots, also on the surface of the bodies)."""
    for p in paths:
        pts = p["pts"]
        ax.plot(pts[:, 0], pts[:, 1], color="k", lw=2.4, zorder=4, solid_capstyle="round")
    for sx, sy, _ in stags:
        ax.plot(sx, sy, "o", mfc="white", mec="k", mew=1.6, ms=8, zorder=6)
    for b in abod:
        for sx, sy in surface_stagnation(b):
            ax.plot(sx, sy, "o", mfc="white", mec="k", mew=1.6, ms=8, zorder=6)


def draw_element_markers(ax, els, span, selected):
    """One marker per element with a position; a gold ring around the selected one."""
    for i, e in enumerate(els):
        if not e.has_position:
            continue
        if e.kind == "doublet":
            col = MARKER_COLOR["doublet"]
            ax.plot(e.x, e.y, "D", ms=10, mfc=col, mec="k", zorder=7)
            d = 0.07 * span * (1 if e.strength >= 0 else -1)
            a = math.radians(e.angle)
            # a clipped patch (not an annotation): it must not take part in the layout when the
            # element is far outside the zoomed view, or the plot box gets squeezed
            ax.add_patch(
                FancyArrowPatch(
                    (e.x, e.y),
                    (e.x + d * math.cos(a), e.y + d * math.sin(a)),
                    arrowstyle="-|>",
                    mutation_scale=10,
                    shrinkA=2,
                    shrinkB=2,
                    color=col,
                    lw=2.2,
                    zorder=7,
                    clip_on=True,
                )
            )
        elif e.kind == "corner":
            ax.plot(e.x, e.y, "s", ms=11, mfc=MARKER_COLOR["corner"], mec="k", zorder=7)
        elif e.kind == "wall":
            ax.plot(e.x, e.y, "h", ms=12, mfc=MARKER_COLOR["wall"], mec="k", zorder=7.7)
        elif e.kind in ("panel", "joukowski"):
            ax.plot(e.x, e.y, "P", ms=10, mfc=MARKER_COLOR[e.kind], mec="k", zorder=7)
        else:
            if e.kind == "vortex":
                col, sym = MARKER_COLOR["vortex"], ("↺" if e.strength >= 0 else "↻")
            else:
                pos = e.signed >= 0
                col = MARKER_COLOR["source" if pos else "sink"]
                sym = "+" if pos else "−"
            ax.plot(e.x, e.y, "o", ms=16, mfc=col, mec="k", zorder=7)
            ax.text(
                e.x,
                e.y,
                sym,
                color="white",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                zorder=8,
                clip_on=True,
            )
        if i == selected:
            ax.plot(e.x, e.y, "o", ms=25, mfc="none", mec="gold", mew=2.5, zorder=6)


def draw_handles(ax, els, handle_points, selected):
    """Drag handles (doublet axis / radius, vortex circulation, wall direction): a dashed lever and a square knob."""
    for i, hx, hy in handle_points:
        e = els[i]
        col = MARKER_COLOR[e.kind]
        ax.plot([e.x, hx], [e.y, hy], "--", color=col, lw=1.3, alpha=0.75, zorder=7)
        ax.plot(hx, hy, "s", ms=9 if i == selected else 8, mfc="white", mec=col, mew=2.2, zorder=8)


def draw_legend_and_title(ax, els, abod, stags, wall, sonic_line, show_psi, show_phi, show_div, show_images):
    """Legend of what is drawn and the title that lists the elements."""
    handles = []
    if show_psi:
        handles.append(Line2D([], [], color="#1f6fd0", lw=1.2, label="streamlines ψ"))
    if show_phi:
        handles.append(Line2D([], [], color="#d9382a", lw=1.2, ls="--", label="potential lines φ"))
    if show_div and stags:
        handles.append(Line2D([], [], color="k", lw=2.4, label="dividing streamline"))
    if show_div and (stags or any(surface_stagnation(b) for b in abod)):
        handles.append(Line2D([], [], marker="o", mfc="w", mec="k", ls="", label="stagnation point"))
    if wall is not None and show_images:
        handles.append(
            Line2D([], [], marker="o", mfc="none", mec="0.25", mew=1.6, ls="", label="image (outside the fluid)")
        )
    if sonic_line:
        handles.append(Line2D([], [], color="#00e5ff", lw=2.4, label="sonic line  M = 1"))
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.85)
    names = []
    for k in KIND_NAMES:
        n = sum(1 for e in els if e.kind == k)
        if n:
            names.append(KIND_NAMES[k] + (f" ×{n}" if n > 1 else ""))
    ax.set_title(" + ".join(names), fontsize=11)
