"""The drawing primitives work on a bare matplotlib Axes: no window, no tkinter."""

import math

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from flowforge.core import PRESETS, E, analytic_bodies, wall_of
from flowforge.gui.rendering import (
    draw_arrows,
    draw_closed_bodies,
    draw_corner_wedge,
    draw_element_markers,
    draw_handles,
    draw_legend_and_title,
    draw_wall,
    draw_wall_images,
)


def new_axes():
    fig = Figure()
    FigureCanvasAgg(fig)  # an off-screen canvas: the figure can be laid out and rendered without a window
    return fig.add_subplot(111)


@pytest.fixture
def ax():
    return new_axes()


def n_lines(ax):
    return len(ax.lines)


def test_wall_and_wedge_are_drawn_with_one_line_per_wall(ax):
    draw_wall(ax, wall_of([E("wall", 1, 0, 0, 0)]), 10.0)
    assert n_lines(ax) == 2 and len(ax.patches) == 1  # a wall is a line through the anchor: two rays
    ax2 = new_axes()
    draw_wall(ax2, wall_of([E("wall", 3, 0, 0, 0)]), 10.0)
    assert n_lines(ax2) == 2 and len(ax2.patches) == 1  # a wedge: its two walls


def test_images_of_every_kind_are_marked(ax):
    scene = [E("wall", 2, 0, 0, 0), E("source", 1, 1, 1), E("vortex", 1, 2, 1), E("doublet", 1, 1, 2, 10)]
    draw_wall_images(ax, scene, [], wall_of(scene), 10.0)
    assert len(ax.lines) == 9  # a right-angle corner gives every element 3 images: one hollow marker each
    assert len(ax.patches) == 3  # the arrows of the three doublet images
    assert len(ax.texts) == 6  # the + / ↺ symbols of the source and vortex images


def test_imaged_panel_bodies_get_a_dashed_outline(ax):
    scene = [E("uniform", 1.0), E("wall", 1, 0, 0, 0), E("panel", 2.0, 0, 1.5, -6, shape="naca:2412", npan=100)]
    draw_wall_images(ax, scene, analytic_bodies(scene), wall_of(scene), 10.0)
    assert any(ln.get_linestyle() == "--" for ln in ax.lines)


def test_every_element_kind_gets_a_marker_and_the_selected_one_a_ring(ax):
    scene = [
        E("uniform", 1.0),
        E("source", 1, 0, 0),
        E("sink", 1, 1, 0),
        E("vortex", 1, 2, 0),
        E("doublet", 1, 3, 0),
        E("corner", 1, 4, 0, n=2.0),
        E("wall", 1, 5, 0, 0),
        E("panel", 1.0, 6, 0, 0, shape="ellipse"),
        E("joukowski", 1.0, 7, 0, 0),
    ]
    draw_element_markers(ax, scene, 10.0, selected=3)
    marker_lines = [ln for ln in ax.lines if ln.get_marker() not in ("None", None, "")]
    assert len(marker_lines) == 8 + 1  # one per element with a position + the ring
    assert any(ln.get_markeredgecolor() == "gold" for ln in ax.lines)


def test_handles_are_drawn_as_a_lever_and_a_knob(ax):
    scene = [E("doublet", 1, 0, 0, 0), E("vortex", 1, 2, 0)]
    draw_handles(ax, scene, [(0, 1.5, 0.0), (1, 2.0, 1.0)], selected=0)
    assert n_lines(ax) == 4


def test_arrows_are_not_drawn_where_the_field_is_masked(ax):
    xs = np.linspace(-1, 1, 23)
    X, Y = np.meshgrid(xs, xs)
    base = np.zeros(X.shape, bool)
    base[:, :11] = True  # the left 11 columns are not fluid
    draw_arrows(ax, X, Y, np.ones_like(X), np.zeros_like(X), base, 23, 0.1)
    ax.figure.canvas.draw()
    paths = ax.collections[0].get_paths()
    drawn = sum(1 for p in paths if len(p.vertices) and np.isfinite(p.vertices).all())
    assert drawn == 12 * 23


def test_legend_and_title_describe_the_scene(ax):
    scene = [E("uniform", 1.0), E("source", 1, 0, 0), E("source", 1, 1, 0), E("wall", 1, 0, -2, 0)]
    draw_legend_and_title(ax, scene, [], [(0.0, 0.0, 0)], wall_of(scene), True, True, True, True, True)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "streamlines ψ" in labels and "image (outside the fluid)" in labels and "sonic line  M = 1" in labels
    assert "Line source ×2" in ax.get_title() and "Uniform flow" in ax.get_title()


def test_corner_flow_wedge(ax):
    draw_corner_wedge(ax, E("corner", 1, 0, 0, 0, n=2.0), 10.0)
    assert n_lines(ax) == 2 and len(ax.patches) == 1


def test_closed_bodies_are_filled_only_when_asked(ax):
    scene = [E("uniform", 1.0), E("panel", 2.0, 0, 0, -6, shape="naca:0012", npan=60)]
    bodies = analytic_bodies(scene)
    draw_closed_bodies(ax, bodies, [], shade=False)
    assert n_lines(ax) == 1 and not ax.patches
    ax2 = new_axes()
    draw_closed_bodies(ax2, bodies, [np.array([[0, 0], [1, 0], [1, 1.0]])], shade=True)
    assert len(ax2.patches) == 2


def test_a_scene_can_be_drawn_without_a_window_at_all():
    fig = Figure(figsize=(4, 4))
    ax = fig.add_subplot(111)
    scene = PRESETS["Vortex in a right-angle corner  (3 images)"][2]
    draw_wall(ax, wall_of(scene), 7.0)
    draw_wall_images(ax, scene, [], wall_of(scene), 7.0)
    draw_element_markers(ax, scene, 7.0, selected=None)
    fig.canvas.draw()
    assert math.isfinite(fig.get_figwidth())
