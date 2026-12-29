"""The ready-made scenes of the preset menu."""

from .elements import E
from .probes import Probe

PRESETS = {
    "Uniform flow only": (
        5,
        "A uniform stream. Streamlines (blue) are straight and potential lines (red, "
        "dashed) cross them at right angles. Use Add in the Scene tab to put something "
        "in the stream.",
        [E("uniform", 1)],
    ),
    "Rankine half-body  (uniform + source)": (
        5,
        "A uniform stream plus a source. The black dividing streamline outlines a "
        "half-body: fluid from the source stays inside it and the stream flows around "
        "it.",
        [E("uniform", 1), E("source", 5, 0, 0)],
    ),
    "Uniform + sink": (
        5,
        "A uniform stream plus a sink. The stagnation point sits downstream of the "
        "sink, and only the fluid inside the dividing streamline is swallowed.",
        [E("uniform", 1), E("sink", 5, 0, 0)],
    ),
    "Rankine oval  (uniform + source + sink)": (
        4,
        "A source and sink of equal strength a distance apart, in a uniform stream. "
        "The closed dividing streamline is the Rankine oval (shaded body). Move them "
        "apart to lengthen it, or raise their strength to widen it.",
        [E("uniform", 1), E("source", 6, -1, 0), E("sink", 6, 1, 0)],
    ),
    "Flow around a cylinder  (uniform + doublet)": (
        3,
        "A uniform stream plus a doublet: flow past a circular cylinder of radius R = "
        "√(λ/U), with stagnation points at the front and back. Show Cp as the "
        "background in the Display tab.",
        [E("uniform", 1), E("doublet", 1, 0, 0, 0)],
    ),
    "Cylinder with circulation  (+ vortex)": (
        3,
        "Cylinder flow plus a clockwise vortex (Γ < 0): the flow is faster on top, the "
        "stagnation points move down and there is net lift. Type Γ = -4*pi (−4πUR ≈ "
        "−12.566371) to make them merge exactly. "
        "Drag the square handles: purple turns the doublet and sets its radius R, "
        "green sets Γ.",
        [E("uniform", 1), E("doublet", 1, 0, 0, 0), E("vortex", -4, 0, 0)],
    ),
    "Source–sink pair": (
        5,
        "A source and a sink of equal strength. Every streamline runs from one to the "
        "other.",
        [E("source", 5, -1.5, 0), E("sink", 5, 1.5, 0)],
    ),
    "Doublet": (
        3,
        "A source and sink squeezed together. The streamlines become circles tangent "
        "to the axis.",
        [E("doublet", 2, 0, 0, 0)],
    ),
    "Free vortex": (
        5,
        "Circular streamlines and radial potential lines. φ jumps across a branch cut, "
        "because the circulation is not zero.",
        [E("vortex", 5, 0, 0)],
    ),
    "Vortex pair": (
        5,
        "Two vortices of opposite sign drive a jet between them.",
        [E("vortex", 5, -1, 0), E("vortex", -5, 1, 0)],
    ),
    "Spiral  (source + vortex)": (
        5,
        "A source and a vortex at the same point give logarithmic spiral streamlines.",
        [E("source", 5, 0, 0), E("vortex", 5, 0, 0)],
    ),
    "Uniform + vortex": (
        5,
        "A vortex in a uniform stream: closed streamlines circle the vortex, with a "
        "stagnation point above or below it depending on its sign.",
        [E("uniform", 1), E("vortex", 5, 0, 0)],
    ),
    "Corner flow  90°  (n = 2)": (
        5,
        "Power-law flow ψ = A rⁿ sin nθ with n = 2 fills a 90° corner: ψ = 2A·x·y, u = "
        "2A·x, v = −2A·y. Fluid arrives along one wall and leaves along the other, and "
        "the corner is a stagnation point. Orange square = corner, hatching = solid "
        "wall.",
        [E("corner", 0.5, -3, -3, 0, 2)],
    ),
    "Corner flow  60°  (n = 3)": (
        5,
        "n = 3 gives a 60° wedge (π/n). The narrower the corner, the larger the nearly "
        "still region around the apex: the speed grows only like r².",
        [E("corner", 0.05, -4, -3, 0, 3)],
    ),
    "Flow round a 90° outside corner  (n = 2/3)": (
        5,
        "n = 2/3 gives a 270° fluid region: flow turning round a convex 90° corner. "
        "The speed grows like r^(−1/3) and is infinite at the tip, because potential "
        "flow cannot follow a sharp convex corner (real flow separates).",
        [E("corner", 1, 0, 0, 0, 2 / 3)],
    ),
    "Flow round a plate edge  (n = 1/2)": (
        5,
        "n = 1/2 gives a full 360° region: flow round the edge of a thin plate (the "
        "wall is the ray along +x from the orange square). The speed grows like "
        "r^(−1/2) towards the edge.",
        [E("corner", 1, 0, 0, 0, 0.5)],
    ),
    "Cylinder by source panels  (check against the exact result)": (
        3,
        "The panel method on a circle. Open Body analysis in the Display tab and "
        "compare the dots with the exact Cp = 1 − 4 sin²θ (dashed line). Nothing in "
        "this setup knows the doublet solution.",
        [E("uniform", 1), E("panel", 2.0, 0, 0, 0, shape="ellipse", thick=1.0, kutta=False, npan=100)],
    ),
    "NACA 2412 airfoil  (source panels + Kutta)": (
        3,
        "Hess–Smith source panels on a NACA 2412. The Kutta condition makes the flow "
        "leave the sharp trailing edge smoothly and fixes Γ. Rotation −6° means a 6° "
        "angle of attack. Γ and Cl appear in Body results; use Lift vs angle of attack "
        "there for the full curve.",
        [E("uniform", 1), E("panel", 2.0, 0, 0, -6, shape="naca:2412", npan=100)],
    ),
    "NACA 23012 airfoil  (5-digit series, source panels + Kutta)": (
        3,
        "Five-digit code LPSTT: 2 → design Cl = 0.3, 30 → maximum camber at 15% of the "
        "chord, 0 → standard camber line (1 = reflexed), 12 → 12% thick. The camber "
        "sits further forward than on the 2412, so the zero-lift angle is about −1.1° "
        "instead of −2.1°. Try 23112 (reflexed: zero pitching moment) by editing the "
        "NACA code, or import your own coordinates with Add → Import .dat file.",
        [E("uniform", 1), E("panel", 2.0, 0, 0, -6, shape="naca:23012", npan=100)],
    ),
    "Biplane: two NACA 2412 airfoils  (panels interact)": (
        4,
        "Two panel bodies are solved together, so each one sees the other and both "
        "lifts differ from an isolated airfoil. Select each airfoil and compare its Γ "
        "in Body results with a single NACA 2412.",
        [
            E("uniform", 1),
            E("panel", 2.0, 0, 0.75, -5, shape="naca:2412", npan=100),
            E("panel", 2.0, 0, -0.75, -5, shape="naca:2412", npan=100),
        ],
    ),
    "Joukowski airfoil  (Kutta condition)": (
        4,
        "Exact flow past a Joukowski airfoil: a circle in the ζ plane mapped by z = ζ "
        "+ c²/ζ. The Kutta condition gives Γ = −4π a U sin(α − δ). Use Lift vs angle "
        "of attack in Body results.",
        [E("uniform", 1), E("joukowski", 1.0, 0, 0, -8, thick=0.1, camber=0.06)],
    ),
    "Joukowski airfoil  (no Kutta condition, Γ = 0)": (
        4,
        "The same airfoil with Γ = 0: the rear stagnation point sits on the upper "
        "surface and the flow whips round the sharp trailing edge at (theoretically) "
        "infinite speed. Real flow cannot do this.",
        [E("uniform", 1), E("joukowski", 1.0, 0, 0, -8, thick=0.1, camber=0.06, kutta=False)],
    ),
    "Source near a wall  (method of images)": (
        4,
        "A source above a solid wall. The wall is a streamline, so it can be replaced "
        "by an image source (hollow marker) of the same strength behind it: V·n = 0 on "
        "the wall. Half of the fluid goes each way along the wall.",
        [E("wall", 1, 0, 0, 0), E("source", 5, 0, 1.5)],
    ),
    "Vortex near a wall  (opposite image)": (
        4,
        "A vortex above a wall has an image vortex of opposite circulation. The pair "
        "induces a velocity Γ/(4πh) along the wall, so the vortex drifts parallel to "
        "it. Probe the wall to see V·n = 0.",
        [E("wall", 1, 0, 0, 0), E("vortex", 5, 0, 1.2)],
    ),
    "Cylinder near a wall  (uniform + doublet + wall)": (
        3.5,
        "A uniform stream along a wall, plus a doublet and its image. The wall "
        "squeezes the cylinder: the flow in the gap is faster and the pressure lower. "
        "(A doublet and its image only approximate a circle this close to the wall.)",
        [E("uniform", 1), E("wall", 1, 0, 0, 0), E("doublet", 1, 0, 1.6, 0)],
    ),
    "Airfoil in ground effect  (panels + wall)": (
        3.5,
        "A NACA 2412 at 6° above a wall. Every panel has an image panel behind the "
        "wall (same source strength, opposite vortex strength) and both are solved "
        "together. Compare Γ with the isolated airfoil in Body results (Lift vs angle "
        "of attack): lift rises near the ground.",
        [E("uniform", 1), E("wall", 1, 0, 0, 0), E("panel", 2.0, 0, 1.1, -6, shape="naca:2412", npan=100)],
    ),
    "Vortex in a right-angle corner  (3 images)": (
        3.5,
        "Wedge count N = 2: two perpendicular walls. A vortex needs three images: "
        "opposite vortices across each wall and an equal one diagonally opposite. The "
        "images induce a velocity at the vortex itself, so a real vortex would drift "
        "around the corner. Drag the vortex to see the field follow.",
        [E("wall", 2, 0, 0, 0), E("vortex", 5, 1.5, 1.0)],
    ),
    "Source and sink in a 60° wedge  (5 images each)": (
        4.5,
        "N = 3: a wedge of 180°/3 = 60° needs 2N − 1 = 5 images per element. The flow "
        "from the source to the sink never crosses either wall. Select the wall in the "
        "Scene tab to change N (1 = single wall, 2 = right angle, 4 = 45°, …).",
        [E("wall", 3, -3, -2.5, 0), E("source", 4, 1.23, -0.96), E("sink", 4, -0.88, -0.38)],
    ),
    "Corner flow + source in a corner  (n = 2, wedge N = 2)": (
        3.5,
        "The matching background flow of a right-angle corner is ψ = A r² sin 2θ "
        "(corner flow with n = N), because a uniform stream cannot be parallel to both "
        "walls. The source is imaged three times; the corner flow needs no images "
        "because it already satisfies both walls.",
        [E("wall", 2, 0, 0, 0), E("corner", 1.0, 0, 0, 0, n=2.0), E("source", 3, 1.5, 1.0)],
    ),
    "Probe loops: source, sink and vortex": (
        5,
        "Circle and polygon loops measure the flux ∮V·n dl and the circulation ∮V·dl. "
        "Each recovers what it encloses: the source's m, the vortex's Γ, or the net m "
        "of both. Try the probe tools in the Probes tab, or type exact coordinates "
        "there.",
        [E("source", 6, -2, 1.5), E("sink", 4, 2, 1.5), E("vortex", 5, 0, -2)],
        dict(
            probes=[
                Probe("circle", -2, 1.5, 1.0),
                Probe("circle", 0, -2, 1.2),
                Probe("point", 0, 0.5),
                Probe("polygon", pts=(-4, -4, 4, -4, 4, 4, -4, 4)),
            ]
        ),
    ),
    "Empty canvas": (5, "Start from scratch. Use Add in the Scene tab, or click the plot to place an element.", []),
}
