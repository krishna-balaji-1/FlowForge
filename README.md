# FlowForge | Exploring Potential Flow

I started FlowForge while learning potential flow in fluid mechanics. I wanted to see how adding two simple flows could produce a pattern that looked completely different from either one. How does a cylinder appear when all I’ve added is a uniform stream and a doublet? What happens to the stagnation points if I add a vortex?

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge)
![Fluid Mechanics](https://img.shields.io/badge/Field-Fluid%20Mechanics-22855a?style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)

---

## Building a flow from simple elements

FlowForge lets me place flow elements, change their strengths and watch the streamlines move. I can release dye to follow the flow, switch to a pressure map or draw a loop to measure flux and circulation.

![FlowForge showing a source, a sink and a vortex with circular and rectangular measurement loops](docs/images/probes.png)

*The small loops isolate a source and a vortex. The outer loop encloses all three elements. Can you predict what each loop measures?*

## What does superposition look like?

The starting point is that I can add the velocity fields of individual elements. The table shows a few combinations to try in the **Presets** menu.

| Start with | Add | What to look for |
| --- | --- | --- |
| Uniform stream | Source | A stagnation point forms upstream. The dividing streamline outlines a Rankine half-body. |
| Uniform stream and source | Equal-strength sink downstream | The dividing streamline closes to form a Rankine oval. |
| Uniform stream | Aligned doublet | A circular streamline appears, with a stagnation point at each end of the horizontal diameter. |
| Flow around a cylinder | Vortex at the centre | The stagnation points shift and the pressure distribution becomes asymmetric. Reverse the circulation to reverse the lift. |

The [cylinder example](examples/scenarios/cylinder.json) is a good place to start. There’s no cylinder in the input file. The circle emerges because the radial velocities of the stream and doublet cancel along it. Fluid can move tangentially along that circle, but it cannot cross it. That makes the exterior flow a solution for a solid cylinder.

Open the [same case with circulation](examples/scenarios/cylinder_with_circulation.json) and compare the pressure above and below the cylinder.

## Measuring flux and circulation

In the [probe example](examples/scenarios/probe_loops.json) shown above, the source supplies 6 units of flow and the sink removes 4. The vortex has a circulation of 5. I used the velocity field along each loop to calculate how much fluid crosses it and how strongly the flow circulates around it.

| Enclosed elements | Net outward flux | Circulation |
| --- | ---: | ---: |
| Source | 6 | 0 |
| Vortex | 0 | 5 |
| Source, sink and vortex | 2 | 5 |

Try dragging the sink outside the large loop. The net outward flux rises from 2 to 6, while the circulation stays at 5. Changing the shape of the loop leaves both readings unchanged as long as it encloses the same elements and avoids the singularities.

## Walls and corners

How can a flow satisfy a solid boundary without crossing it? The method of images places reflected elements behind the wall so that the normal velocity cancels along it.

[![Streamlines and image elements in a wedge](docs/images/wedge.png)](examples/scenarios/source_sink_in_a_wedge.json)

Try the [vortex in a corner](examples/scenarios/vortex_in_a_corner.json) or the [source and sink in a wedge](examples/scenarios/source_sink_in_a_wedge.json). Follow the streamlines near each wall and check the normal velocity with a point probe.

## Applying the same ideas to airfoils

For a cylinder, a single doublet gives the required boundary shape. For an airfoil, FlowForge uses the Hess–Smith panel method to enforce zero normal velocity at the midpoint of each panel. The Kutta condition determines the circulation at a sharp trailing edge.

I combined the panel solver with the method of images to explore how moving a NACA 2412 closer to the ground changes its lift. At a fixed angle of attack of **6°**, reducing the mid-chord height from one chord to a quarter chord increased the predicted lift coefficient from **0.997 to 1.202**.

![Streamlines, pressure and predicted lift for a NACA 2412 approaching a wall](docs/images/ground-effect.gif)

*Each frame is a separate steady solution using 120 panels. The marker tracks the lift coefficient at the height shown.*

[Ground-effect case](examples/scenarios/airfoil_ground_effect.json) | [Application preview](docs/images/overview.png) | [Compressibility example](docs/images/compressibility.png)

## Getting Started

Use Python 3.9 or newer with Tkinter. On Debian or Ubuntu, install `python3-tk` if needed.

```bash
git clone https://github.com/krishna-balaji-1/FlowForge.git
cd FlowForge
python -m pip install -e .
python -m flowforge examples/scenarios/cylinder.json
```

Run `python -m flowforge` to start with the default preset. Drag elements to move them, scroll to zoom and right-click to release dye. Press **F1** for the controls. Use **Bodies → Import airfoil coordinates** to load Selig or Lednicer files.

### Checking the cylinder solution in Python

For a unit free-stream speed and a unit-radius cylinder, the speed at the front stagnation point should be zero. At the top it should be twice the free-stream speed. The same solver used in the application can check both predictions.

```python
import numpy as np
from flowforge.core import E, evaluate

scene = [E("uniform", 1.0), E("doublet", 1.0, 0.0, 0.0)]
x = np.array([-1.0, 0.0])  # front and top of the cylinder
y = np.array([0.0, 1.0])
psi, phi, u, v = evaluate(scene, x, y)

speed = np.hypot(u, v)
print(speed.round(6))             # [0. 2.]
print((1 - speed**2).round(6))    # Pressure coefficients [1. -3.]
```

## Validation and limitations

The [test suite](tests) checks the cylinder pressure distribution against $C_p = 1 - 4\sin^2\theta$, verifies that flow stays tangent to walls and compares loop integrals with the enclosed source and vortex strengths. It also checks the panel solver against an analytical Joukowski airfoil solution.

The model assumes steady, inviscid, incompressible potential flow away from singularities. It cannot predict skin friction, separation or stall. The optional Prandtl–Glauert correction adjusts pressure and lift while retaining the incompressible streamlines. It loses accuracy near sonic conditions.

### Running the tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -s
```

The window tests need a display. On headless Linux, run `xvfb-run -a python -m pytest`. To regenerate the ground-effect animation, run `python docs/scripts/ground_effect.py`.

## Repository Structure

| Directory | Contents |
| --- | --- |
| [flowforge/core](flowforge/core) | Flow elements, geometry, panel solver, image systems and probe calculations |
| [flowforge/gui](flowforge/gui) | Tkinter controls, Matplotlib rendering and particle animation |
| [examples](examples) | Seven JSON scenarios and three airfoil coordinate files |
| [tests](tests) | Analytical checks, regression cases and interface tests |
| [docs](docs) | [Architecture](docs/architecture.md), figures and [scripts](docs/scripts) to regenerate them |

## License

Copyright 2026 Krishna Balaji Iyengar. Licensed under the [Apache License 2.0](LICENSE).
