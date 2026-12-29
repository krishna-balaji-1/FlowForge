"""Constants of the user interface: the shape choices of the Bodies tab and the probe tools."""

PANEL_SHAPES = ("NACA 4/5-digit airfoil", "Ellipse / circle", "Outline (drawn or imported)")
PROBE_MODES = (
    "Off – edit the flow",
    "Point probe – click for V, p, Cp",
    "Circle loop – centre, then radius",
    "Polygon loop – click corners",
)
PROBE_KEYS = ("off", "point", "circle", "polygon")
PROBE_HINTS = {
    "off": "Click places / drags elements. Pick a probe tool above to measure.",
    "point": "Click anywhere to read the flow there; drag the cross to sweep the probe along.",
    "circle": "Click the centre, then click a point on the circle. Flux and circulation are integrated numerically.",
    "polygon": "Click the corners; double-click or 'Finish loop' closes it. Esc cancels.",
}
