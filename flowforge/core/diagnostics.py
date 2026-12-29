"""Plain-language notes about things in a scene that the wall / wedge cannot (or not exactly) handle."""

from .images import IMAGED_KINDS, corner_matches_wall, wall_leak, wall_of, wall_side
from .panels import solve_panels


def scene_warnings(elements):
    """Plain-language notes about things in the scene that the wall / wedge cannot (or not exactly) handle."""
    out = []
    walls = [i for i, e in enumerate(elements) if e.kind == "wall"]
    if not walls:
        return out
    if len(walls) > 1:
        out.append("Only the first wall / corner is used.")
    w = wall_of(elements)
    N = w[4]
    leak = wall_leak(elements)
    if leak > 1e-6:
        if N == 1:
            out.append(
                f"The free stream is not parallel to the wall ({100 * leak:.1f} % of it points through): "
                "the wall is not a streamline. Use 'Align with stream'."
            )
        else:
            out.append(
                "A uniform stream cannot run along both walls of a wedge. Remove it and use a corner flow "
                f"(ψ = A rⁿ sin nθ) with n = {N}, the same apex and direction, as the background flow."
            )
    if any(e.kind == "joukowski" for e in elements):
        out.append(
            "Joukowski airfoils ignore the wall (exact isolated solution) – select one and press "
            "'Convert to panel body' (Add menu) to include the wall."
        )
    if any(e.kind == "corner" and not corner_matches_wall(e, w) for e in elements):
        out.append(
            "Corner / power-law flows are not imaged by the wall (a corner flow with n = N and the wedge's apex "
            "and direction fits it exactly)."
        )
    if any(e.kind == "panel" for e in elements):
        if N > 1:
            out.append("Panel bodies are not imaged in a wedge (N ≥ 2), only in a single wall.")
        else:
            sol = solve_panels(elements)
            if sol and sol.get("blocked"):
                out.append(
                    "A panel body touches or crosses the wall (or is behind it): its image is left out. "
                    "Move it clear of the wall."
                )
    behind = [i + 1 for i, e in enumerate(elements) if e.kind in IMAGED_KINDS and wall_side(w, e.x, e.y) < 0]
    if behind:
        out.append(
            "Element(s) "
            + ", ".join(f"#{i}" for i in behind)
            + (
                " lie behind the wall: the picture is the same as for their mirror images in front of it."
                if N == 1
                else " lie outside the fluid wedge: the picture is the same as for their images inside it."
            )
        )
    return out
