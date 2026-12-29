"""The help window's topics (opened from the Help menu or with F1)."""

HELP = (
    ("Getting started", """1. Pick an example from the Presets menu, or choose "Empty canvas".
2. Add items with Scene → Add, or click an empty spot on the plot.
3. Drag a marker to move it. Select it to see its settings.
4. Edits apply when you press Enter or leave the field. Ctrl+Z undoes, Ctrl+Y redoes.

Results appear on the right once there is a body or a probe."""),
    ("Mouse and view", """Click empty space: place an element
Drag a marker or handle: move or adjust it
Wheel: zoom at the cursor
Middle-button drag: pan
Right-click: release dye (while animating)
Esc: cancel a loop or a drawing
Home button under the plot: re-centre the view"""),
    ("Elements", """Source / sink: strength m is the volume flow per unit depth. Enter a sink's strength as a positive number.
Vortex: circulation Γ, positive counter-clockwise.
Doublet: the arrow points from source to sink. In a stream U along +x, strength λ > 0 gives a cylinder of radius √(λ/U).
Uniform flow: speed and angle; it has no position.
Corner flow: ψ = A rⁿ sin nθ fills a wedge of angle π/n. n may be a fraction such as 2/3. Its walls are not enforced on other elements.

Handles: drag a doublet's handle to turn it and set R, a vortex's to change Γ, a wall's to turn it."""),
    ("Reading the plot", """Blue lines are streamlines: closer lines mean faster flow.
Red dashed lines are potential lines, at right angles to streamlines.
Black lines are dividing streamlines through the stagnation points (white dots).
The background can show speed, Cp = 1 − V²/U∞² or local Mach number (Display tab)."""),
    ("Bodies", """Panel bodies: NACA 4 or 5 digit airfoils, ellipses (b/a = 1 is a circle), drawn polygons or imported .dat files (Selig or Lednicer). They interact with everything else.
Draw polygon: click the corners, then double-click or press Finish drawing.
Kutta condition: sets the circulation from the sharp trailing edge, which gives lift.
Rotation turns the chord. Angle of attack = stream direction − rotation, so −8° in a +x stream is α = +8°.
Joukowski airfoils are exact but ignore other elements. Use Convert to panel body to place one near a wall.
Potential flow has no stall, so the lift line keeps rising.
Body analysis (Display tab) plots Cp for a closed body lying fully inside the view."""),
    ("Walls", """The fluid is on the left of the wall's direction (0° = fluid above).
Walls use the method of images; "Show the images" draws them.
A uniform stream must run along the wall (Align with stream).
Wedge count N makes a corner of angle 180°/N. Panel bodies work with N = 1 only, and Joukowski airfoils and corner flows are not imaged."""),
    ("Probes", """Point probe: velocity, ψ, Cp and pressure (Bernoulli, with your ρ and p∞). Without a free stream, Cp is undefined and p∞ is the stagnation pressure.
Circle or polygon loop: flux and circulation, compared with the strengths enclosed.
Probes are saved with the scenario."""),
    ("Compressibility and animation", """The Mach slider applies Prandtl–Glauert (Cp and Cl divided by √(1 − M∞²)). Streamlines stay incompressible. It suits thin bodies at small angles and fails near sonic flow.

Animate tab: tracer particles move with the local velocity. Dye comes from a rake upstream and from points you right-click."""),
    ("Files", """Ctrl+S saves and Ctrl+O loads a scenario (JSON).
You can also start with one:  python -m flowforge my_flow.json"""),
)
