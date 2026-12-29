"""The elements a flow is built from, and their display names, labels and default values.

An :class:`Element` is one entry of a scene: a uniform stream, a line source or sink, a vortex, a doublet, a corner /
power-law flow, a panel body, a Joukowski airfoil or a solid wall.  Scenes are plain lists of elements; every
function of the physics core takes such a list.
"""

import math
from dataclasses import dataclass

from .naca import naca_code_error

KIND_NAMES = {
    "uniform": "Uniform flow",
    "source": "Line source",
    "sink": "Line sink",
    "vortex": "Vortex",
    "doublet": "Doublet",
    "corner": "Corner / power-law flow",
    "panel": "Panel body (source panels)",
    "joukowski": "Joukowski airfoil",
    "wall": "Solid wall / corner (method of images)",
}


NAME_TO_KIND = {v: k for k, v in KIND_NAMES.items()}


STRENGTH_LABEL = {
    "uniform": "Speed U",
    "source": "Strength m (outflow)",
    "sink": "Strength m (inflow, enter >0)",
    "vortex": "Circulation Γ (CCW = +)",
    "doublet": "Strength λ",
    "corner": "Constant A  (ψ = A rⁿ sin nθ)",
    "panel": "Chord / size c",
    "joukowski": "Map parameter c (chord ≈ 4c)",
    "wall": "Wedge count N  (1 = wall, 2 = 90° corner)",
}


ANGLE_LABEL = {
    "uniform": "Flow direction (° from +x)",
    "doublet": "Axis direction (° from +x)",
    "corner": "First wall direction (° from +x)",
    "panel": "Rotation (° CCW; AoA = stream angle − this)",
    "joukowski": "Rotation (° CCW; AoA = stream angle − this)",
    "wall": "First wall direction (° from +x; fluid turns CCW from it)",
}


DEFAULT_STRENGTH = {
    "uniform": 1.0,
    "source": 5.0,
    "sink": 5.0,
    "vortex": 5.0,
    "doublet": 1.0,
    "corner": 1.0,
    "panel": 2.0,
    "joukowski": 1.0,
    "wall": 1.0,
}


MARKER_COLOR = {
    "source": "#d62728",
    "sink": "#1f77b4",
    "vortex": "#2ca02c",
    "doublet": "#9467bd",
    "corner": "#ff7f0e",
    "panel": "#8c564b",
    "joukowski": "#e377c2",
    "wall": "#555555",
}


WALL_MAX_N = 12


def wall_count(e):
    """Wedge count N of a wall element (kept in its strength): the fluid fills a wedge of angle 180 deg / N."""
    return min(max(int(round(e.strength)), 1), WALL_MAX_N)


def panel_shape(e):
    """Normalised geometry spec of a panel body: 'naca:DDDD', 'naca:DDDDD', 'ellipse' or 'polygon'."""
    s = (e.shape or "").strip().lower()
    if s.startswith("naca:") and s[5:].isdigit() and (len(s) == 9 or (len(s) == 10 and naca_code_error(s[5:]) is None)):
        return s
    if s in ("ellipse", "polygon"):
        return s
    return "naca:0012"


@dataclass
class Element:
    kind: str
    strength: float = 1.0
    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0  # degrees
    n: float = 2.0  # exponent (corner / power-law flow only); wedge angle = pi / n
    # --- bodies that bring their own outline (kind "panel" / "joukowski") ---
    shape: str = ""  # panel body: "naca:2412", "ellipse" or "polygon" ("" = NACA 0012)
    pts: tuple = ()  # polygon vertices (x0, y0, x1, y1, ...) in the body frame (drawn bodies)
    kutta: bool = True  # impose the Kutta condition at the trailing edge
    thick: float = 0.1  # ellipse: b/a;  Joukowski: epsilon (thickness)
    camber: float = 0.0  # Joukowski: kappa (camber)
    npan: int = 100  # panel body: number of panels
    label: str = ""  # panel body: name of an imported / drawn outline (display only; not part of `key`)

    @property
    def key(self):
        """Hashable snapshot of every parameter (used as a cache key)."""
        return (
            self.kind,
            self.strength,
            self.x,
            self.y,
            self.angle,
            self.n,
            self.shape,
            self.pts,
            self.kutta,
            self.thick,
            self.camber,
            self.npan,
        )

    @property
    def title(self):
        """Name shown in the element table."""
        if self.kind == "wall":
            N = wall_count(self)
            return "Solid wall" if N == 1 else f"Wedge {180 / N:g}° (N = {N})"
        if self.kind == "panel":
            sh = panel_shape(self)
            if sh.startswith("naca:"):
                return "Panel: NACA " + sh[5:]
            return "Panel: ellipse" if sh == "ellipse" else "Panel: " + (self.label or "outline")
        return KIND_NAMES[self.kind]

    @property
    def signed(self):
        """Signed volume-flow strength (sink = negative source)."""
        return -self.strength if self.kind == "sink" else self.strength

    @property
    def has_position(self):
        return self.kind != "uniform"

    @property
    def is_singular(self):
        """Has a singular point at (x, y) (everything with a position except the wall's anchor point)."""
        return self.kind not in ("uniform", "wall")


def net_uniform(elements):
    """Net free-stream velocity (ux, uy) of all uniform elements."""
    ux = uy = 0.0
    for e in elements:
        if e.kind == "uniform":
            a = math.radians(e.angle)
            ux += e.strength * math.cos(a)
            uy += e.strength * math.sin(a)
    return ux, uy


def E(kind, strength=1.0, x=0.0, y=0.0, angle=0.0, n=2.0, **kw):
    return Element(kind, strength, x, y, angle, n, **kw)
