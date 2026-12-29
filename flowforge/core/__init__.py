"""The physics core of FlowForge: no GUI, only numpy (and matplotlib's Path / colour helpers).

Every function takes a *scene*, i.e. a list of :class:`Element`, so the same code runs the interactive application,
the tests and any script::

    from flowforge.core import E, evaluate
    scene = [E("uniform", 1.0), E("doublet", 1.0, 0.0, 0.0)]      # flow past a cylinder
    psi, phi, u, v = evaluate(scene, X, Y)
"""

from .airfoil_files import (
    AirfoilFileError,
    outline_alpha0,
    outline_props,
    parse_airfoil_dat,
)
from .animation import (
    FlowAnimator,
)
from .bodies import (
    analytic_bodies,
    analytic_mask,
    near_body,
)
from .body_analysis import (
    analyse_body,
    body_summary,
    cylinder_theory,
    lift_curves,
    surface_stagnation,
)
from .cache import (
    BODIES_CACHE,
    GEOMETRY_CACHE,
    SOLUTION_CACHE,
    cache_put,
)
from .compressibility import (
    GAMMA_GAS,
    MACH_MAX,
    cp_critical,
    critical_mach,
    local_mach,
    pg_beta,
    pg_factor,
)
from .contours import (
    common_unit,
    is_whole,
    level_range,
    make_levels,
    nice_step,
    snap_step,
)
from .diagnostics import (
    scene_warnings,
)
from .elements import (
    ANGLE_LABEL,
    DEFAULT_STRENGTH,
    KIND_NAMES,
    MARKER_COLOR,
    NAME_TO_KIND,
    STRENGTH_LABEL,
    WALL_MAX_N,
    E,
    Element,
    net_uniform,
    panel_shape,
    wall_count,
)
from .flow import (
    evaluate,
    make_scalar_velocity,
)
from .geometry import (
    body_geometry,
)
from .handles import (
    doublet_from_handle,
    doublet_handle,
    stream_reference,
    vortex_from_handle,
    vortex_handle,
    wall_from_handle,
    wall_handle,
)
from .images import (
    IMAGED_KINDS,
    apply_transform,
    corner_matches_wall,
    image_elements,
    transform_angle,
    wall_leak,
    wall_mask,
    wall_mirror,
    wall_of,
    wall_side,
    wall_transforms,
)
from .joukowski import (
    jou_gamma,
    jou_outline,
    jou_setup,
    jou_zeta,
    joukowski_flow,
)
from .masks import (
    cut_mask,
    singular_mask,
    wedge_mask,
)
from .mathutil import (
    TWO_PI,
    normalise_angle,
    poly_area,
    poly_props,
)
from .naca import (
    NACA5_REFLEX,
    NACA5_STD,
    naca_alpha0,
    naca_camber,
    naca_code_error,
    naca_unit,
)
from .panels import (
    panel_body_eval,
    panel_body_make,
    solve_panels,
)
from .presets import (
    PRESETS,
)
from .probes import (
    Probe,
    format_probe,
    loop_integrals,
    probe_point,
)
from .scenario import (
    MAX_ELEMENTS,
    SCENARIO_FORMAT,
    SCENARIO_VERSION,
    ScenarioError,
    parse_scenario,
    scenario_dict,
)
from .settings import (
    ANIM_MODES,
    BG_CHOICES,
    DYE_COLOURS,
)
from .singularities import (
    evaluate_singularities,
)
from .streamlines import (
    find_bodies,
    find_stagnation,
    trace_branch,
    trace_dividing_streamlines,
)

__all__ = [
    "TWO_PI",
    "normalise_angle",
    "poly_props",
    "poly_area",
    "GEOMETRY_CACHE",
    "SOLUTION_CACHE",
    "BODIES_CACHE",
    "cache_put",
    "NACA5_STD",
    "NACA5_REFLEX",
    "naca_code_error",
    "naca_camber",
    "naca_unit",
    "naca_alpha0",
    "KIND_NAMES",
    "NAME_TO_KIND",
    "STRENGTH_LABEL",
    "ANGLE_LABEL",
    "DEFAULT_STRENGTH",
    "MARKER_COLOR",
    "WALL_MAX_N",
    "wall_count",
    "panel_shape",
    "Element",
    "net_uniform",
    "E",
    "body_geometry",
    "jou_setup",
    "jou_gamma",
    "jou_zeta",
    "joukowski_flow",
    "jou_outline",
    "AirfoilFileError",
    "outline_props",
    "outline_alpha0",
    "parse_airfoil_dat",
    "IMAGED_KINDS",
    "wall_of",
    "wall_side",
    "wall_transforms",
    "apply_transform",
    "transform_angle",
    "wall_mirror",
    "image_elements",
    "wall_leak",
    "corner_matches_wall",
    "wall_mask",
    "evaluate_singularities",
    "panel_body_make",
    "panel_body_eval",
    "solve_panels",
    "analytic_bodies",
    "analytic_mask",
    "near_body",
    "evaluate",
    "make_scalar_velocity",
    "singular_mask",
    "wedge_mask",
    "cut_mask",
    "nice_step",
    "level_range",
    "common_unit",
    "snap_step",
    "is_whole",
    "make_levels",
    "find_stagnation",
    "trace_branch",
    "trace_dividing_streamlines",
    "find_bodies",
    "analyse_body",
    "cylinder_theory",
    "body_summary",
    "surface_stagnation",
    "lift_curves",
    "scene_warnings",
    "GAMMA_GAS",
    "MACH_MAX",
    "pg_beta",
    "pg_factor",
    "cp_critical",
    "critical_mach",
    "local_mach",
    "Probe",
    "probe_point",
    "loop_integrals",
    "format_probe",
    "stream_reference",
    "doublet_handle",
    "doublet_from_handle",
    "vortex_handle",
    "vortex_from_handle",
    "wall_handle",
    "wall_from_handle",
    "ANIM_MODES",
    "DYE_COLOURS",
    "BG_CHOICES",
    "SCENARIO_FORMAT",
    "SCENARIO_VERSION",
    "MAX_ELEMENTS",
    "ScenarioError",
    "parse_scenario",
    "scenario_dict",
    "FlowAnimator",
    "PRESETS",
]
