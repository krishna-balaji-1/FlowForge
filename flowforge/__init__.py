"""FlowForge: an interactive tool for 2-D potential flow.

Superimpose uniform streams, sources, sinks, vortices, doublets and corner flows; add airfoils (NACA 4/5-digit, imported
coordinates, Joukowski) solved with a source-panel method; put them next to a wall or in a corner; probe the flow and
read pressures; and see the Prandtl-Glauert compressibility correction.

* :mod:`flowforge.core` -- the physics, with no GUI (numpy only)
* :mod:`flowforge.gui`  -- the Tk / matplotlib application

Run the application with ``python -m flowforge``.
"""

__version__ = "1.0.1"
