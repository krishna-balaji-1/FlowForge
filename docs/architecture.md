# Architecture

FlowForge is two layers: a **physics core** with no GUI, and a **Tk / matplotlib application** on top of it.
The core never imports the application, so every physical result can be computed (and tested) without a window.

```
flowforge/
├── core/          physics: elements, fields, panel method, images, probes, scenario files   (numpy only*)
└── gui/           the application window, assembled from mixins; drawing primitives          (tkinter + matplotlib)
tests/             pytest suite (physics tests run anywhere; GUI tests need a display)
examples/          airfoil coordinate files and scenario files
docs/              architecture, changelog, figures and scripts to regenerate them
```
\* plus `matplotlib.path.Path` and `matplotlib.colors.to_rgba`, which need no display.

## The central idea: a scene is a list of `Element`s

Everything -- a uniform stream, a source, a vortex, a doublet, a corner flow, a panel body, a Joukowski airfoil, a solid wall --
is an `Element` (`core/elements.py`).  Every physics function takes such a list and returns plain numpy arrays or dicts, so
the interactive application, the tests and your own scripts use exactly the same code:

```python
from flowforge.core import E, evaluate

scene = [E("uniform", 1.0), E("doublet", 1.0, 0.0, 0.0)]  # flow past a cylinder
psi, phi, u, v = evaluate(scene, X, Y)
```

An `Element` is a plain mutable dataclass (the application edits it in place while you drag).  `Element.key` is a hashable
tuple of everything that affects the flow, and the expensive results (panel solutions, body outlines) are memoised on that
key (`core/cache.py`); a changed element is simply a cache miss, and an unchanged body is never solved twice.

## Core modules

The module graph is acyclic.  *Layer* is the longest chain of imports below a module: a module only imports from lower layers.

| Layer | Module | Purpose | Imports |
|---|---|---|---|
| 0 | `core/cache.py` | Bounded memoisation of the expensive geometry / panel-solution / body results. | – |
| 0 | `core/compressibility.py` | Compressibility: the Prandtl-Glauert rule. | – |
| 0 | `core/contours.py` | Helpers that choose contour levels so that streamlines and potential lines are evenly spaced and join across branch cuts. | – |
| 0 | `core/mathutil.py` | Small numerical helpers shared by the whole package: the constant 2 pi, angle wrapping and polygon geometry. | – |
| 0 | `core/naca.py` | NACA 4- and 5-digit airfoils: code validation, mean camber line, closed outline and thin-airfoil zero-lift angle. | – |
| 0 | `core/settings.py` | Display choices that scenario files and the application share. | – |
| 0 | `core/streamlines.py` | Stagnation points, dividing streamlines and the closed bodies they enclose. | – |
| 1 | `core/airfoil_files.py` | Reading airfoil coordinate files (.dat, Selig and Lednicer format) and simple outline diagnostics. | `mathutil` |
| 1 | `core/elements.py` | The elements a flow is built from, and their display names, labels and default values. | `naca` |
| 1 | `core/joukowski.py` | Joukowski airfoils (exact potential flow past an isolated airfoil). | `cache`, `mathutil` |
| 2 | `core/geometry.py` | Outlines of panel bodies: NACA airfoils, ellipses and polygons (drawn or imported), with trailing-edge detection. | `cache`, `elements`, `mathutil`, `naca` |
| 2 | `core/handles.py` | Drag handles (doublet, vortex, wall): the geometry of where a handle sits and what a drag means. | `elements`, `mathutil` |
| 2 | `core/images.py` | Solid walls and corners: the method of images. | `elements`, `mathutil` |
| 3 | `core/singularities.py` | Fields of the point elements: uniform stream, source, sink, vortex, doublet, corner flow and Joukowski airfoils, including the images of a wall or … | `elements`, `images`, `joukowski`, `mathutil` |
| 4 | `core/panels.py` | Hess-Smith source-panel method with the Kutta condition, including the image panels of a wall. | `cache`, `geometry`, `images`, `mathutil`, `singularities` |
| 5 | `core/bodies.py` | The closed bodies of a scene as the application uses them: outline, circulation, lift, angle of attack and trailing edge. | `cache`, `elements`, `joukowski`, `mathutil`, `panels` |
| 5 | `core/diagnostics.py` | Plain-language notes about things in a scene that the wall / wedge cannot (or not exactly) handle. | `images`, `panels` |
| 5 | `core/flow.py` | The velocity field of a whole scene: stream function, potential and velocity on a grid, and a fast scalar version. | `images`, `joukowski`, `mathutil`, `panels`, `singularities` |
| 6 | `core/body_analysis.py` | Body analysis: surface pressure, circulation, lift and drag, and lift curves against angle of attack. | `airfoil_files`, `bodies`, `elements`, `geometry`, `joukowski`, `mathutil`, `naca`, `panels` |
| 6 | `core/masks.py` | Boolean masks on a grid: singular points, the solid wedge of a corner flow, and the branch cuts of the multi-valued stream function / potential. | `bodies`, `elements`, `images`, `joukowski`, `mathutil` |
| 7 | `core/animation.py` | Tracer particles and dye streaklines carried by a steady flow (no Tk; matplotlib only converts colour names). | `flow`, `images`, `masks`, `settings` |
| 7 | `core/probes.py` | Probes: point read-out (velocity, Cp, pressure) and loop integrals of flux and circulation. | `bodies`, `compressibility`, `elements`, `flow`, `images`, `masks`, `mathutil` |
| 8 | `core/presets.py` | The ready-made scenes of the preset menu. | `elements`, `probes` |
| 8 | `core/scenario.py` | Scenario files (JSON): reading with validation, and writing. | `compressibility`, `elements`, `mathutil`, `naca`, `probes`, `settings` |

Two design points worth knowing:

* **`singularities.py` vs `flow.py`.**  `evaluate_singularities` computes everything except panel bodies; `solve_panels`
  needs it (the other elements are part of a panel body's boundary condition), and `evaluate` (in `flow.py`) adds the panel
  bodies on top.  Splitting them is what keeps the dependency graph acyclic.
* **Images are elements.**  A wall or corner never changes the formulas: `image_elements(scene)` returns ordinary
  `Element`s (the mirror / rotated images) and the same code evaluates them.  Only panel bodies need special handling,
  because their *panels* are imaged inside the linear system (`panels.py`).

## Application

`gui/app.py` defines `FlowForgeApp`, which inherits one mixin per concern and creates the state they share
(`__init__`).  A mixin only uses `self` attributes created there, so they combine by plain inheritance.

| Module | Purpose |
|---|---|
| `gui/app.py` | The application: assembles the mixins into the FlowForge window and starts it. |
| `gui/constants.py` | Constants of the user interface: the shape choices of the Bodies tab and the probe tools. |
| `gui/help_text.py` | The text of the help dialog (the '?' button). |
| `gui/helpers.py` | Small formatting helpers of the user interface. |
| `gui/rendering.py` | Drawing primitives of the plot. |
| `gui/windows.py` | The two analysis windows: surface pressure / circulation / lift of a body, and the lift curve. |

| Mixin | Purpose |
|---|---|
| `gui/mixins/analysis_windows.py` | The body-analysis window and the lift-versus-angle-of-attack window. |
| `gui/mixins/animation.py` | Tracer particles and dye streaklines on the plot (the engine is core.animation.FlowAnimator). |
| `gui/mixins/bodies.py` | The Bodies tab: panel bodies, Joukowski airfoils, imported / drawn outlines and the body readout. |
| `gui/mixins/compressibility.py` | The Mach-number slider of the Prandtl-Glauert correction. |
| `gui/mixins/elements_form.py` | The element form and table of the Elements tab, and loading of presets. |
| `gui/mixins/history.py` | Undo and redo of the element list. |
| `gui/mixins/interaction.py` | Mouse interaction with the plot: placing, picking and dragging elements and their handles. |
| `gui/mixins/plotting.py` | The field plot: sampling the scene, finding stagnation points and bodies, drawing everything. |
| `gui/mixins/probes.py` | The Probes tab: point probes and flux / circulation loops, their table and their overlay on the plot. |
| `gui/mixins/scenario_io.py` | Saving, loading and applying scenario files. |
| `gui/mixins/ui_builder.py` | Builds the window: menu, preset box, the five tabs and the plot with its toolbar. |
| `gui/mixins/view.py` | The view of the plot: size, zooming and panning with the mouse wheel, and (deferred) redrawing. |
| `gui/mixins/wall.py` | The solid wall / corner of the method of images: switching it on and choosing the wedge count. |

### What happens on a redraw

`PlotMixin._redraw` is a short sequence of named steps: reset the axes, sample the scene on a grid (`FieldSample`), find
stagnation points / dividing streamlines / bodies, mask what is not fluid, draw the background, the bodies, the wall, the
level lines, arrows, markers, handles, legend; then update the probe table, the analysis windows and the animation.  The
individual drawing steps are plain functions in `gui/rendering.py` that take an `Axes` and data, so they can be tested and
reused without a window.

Dragging uses a coarser grid (`N_FAST`) and skips the expensive steps; a full redraw follows when the mouse is released.

## Adding a new element kind

1. `core/elements.py`: add the kind to `KIND_NAMES`, `STRENGTH_LABEL`, `ANGLE_LABEL`, `DEFAULT_STRENGTH`, `MARKER_COLOR`.
2. `core/singularities.py` (and `core/flow.py::make_scalar_velocity`): add its stream function, potential and velocity.
3. If it can be mirrored by a wall, add it to `IMAGED_KINDS` in `core/images.py`.
4. `core/scenario.py`: validate and write its fields.
5. `gui/rendering.py::draw_element_markers`: give it a marker.
6. Add tests under `tests/` (see `test_images.py` for the pattern: boundary conditions and closed forms).

## Testing

```bash
pytest                      # physics tests run anywhere; GUI tests are skipped without a display
xvfb-run -a pytest          # headless Linux: run everything
```

* `tests/test_*.py` -- physics: closed-form solutions, boundary conditions (nothing flows through a wall), conservation
  (loops recover the enclosed sources and circulation), published values (zero-lift angle, critical Mach number).
* `tests/test_regression_values.py` -- reference values recorded from the original single-file program for every preset.
* `tests/gui/` -- the application driven through its handlers and synthetic mouse events; `rendering` tests run without a window.
