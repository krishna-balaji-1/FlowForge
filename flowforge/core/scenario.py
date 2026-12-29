"""Scenario files (JSON): reading with validation, and writing."""

import math

import numpy as np

from .compressibility import MACH_MAX
from .elements import ANGLE_LABEL, DEFAULT_STRENGTH, KIND_NAMES, WALL_MAX_N, Element, panel_shape
from .mathutil import poly_props
from .naca import naca_code_error
from .probes import Probe
from .settings import ANIM_MODES, BG_CHOICES

SCENARIO_FORMAT = "flowforge"
LEGACY_SCENARIO_FORMATS = ("potential-flow-lab",)  # files saved before the project was renamed


SCENARIO_VERSION = 3  # 3: adds 'wall' elements, 'probes', 'fluid' and display.mach (older files still load)


MAX_ELEMENTS = 500


class ScenarioError(ValueError):
    """The scenario file is not valid."""


def _num(v, what, lo=-1e6, hi=1e6):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ScenarioError(f"{what} must be a number (found {v!r})")
    v = float(v)
    if not math.isfinite(v) or not lo <= v <= hi:
        raise ScenarioError(f"{what} must be a finite number between {lo:g} and {hi:g} (found {v!r})")
    return v


def _flag(d, key, where):
    if key not in d:
        return None
    if not isinstance(d[key], bool):
        raise ScenarioError(f"{where}: '{key}' must be true or false")
    return d[key]


def _section(data, key):
    sec = data.get(key)
    if sec is None:
        return {}
    if not isinstance(sec, dict):
        raise ScenarioError(f"'{key}' must be an object")
    return sec


def _parse_body(d, e, w):
    """Read the extra fields of a panel / joukowski element into e."""
    if not 1e-3 <= e.strength <= 1e3:
        raise ScenarioError(f"{w}: strength (size c) must lie between 0.001 and 1000")
    k = _flag(d, "kutta", w)
    if k is not None:
        e.kutta = k
    if e.kind == "joukowski":
        e.thick = _num(d.get("thick", 0.1), f"{w}: thick", 0.01, 0.6)
        e.camber = _num(d.get("camber", 0.0), f"{w}: camber", -0.4, 0.4)
        return
    shape = str(d.get("shape", "naca:0012")).strip().lower()
    code = shape[5:] if shape.startswith("naca:") else ""
    if code.isdigit() and len(code) == 5 and naca_code_error(code):
        raise ScenarioError(f"{w}: {naca_code_error(code)}")
    if not (shape in ("ellipse", "polygon") or (code.isdigit() and len(code) in (4, 5))):
        raise ScenarioError(
            f"{w}: 'shape' must be 'naca:DDDD' (e.g. 'naca:2412'), 'naca:DDDDD' (e.g. "
            "'naca:23012'), 'ellipse' or 'polygon'"
        )
    e.shape = shape
    e.label = str(d.get("name", ""))[:60] if shape == "polygon" else ""
    if shape == "ellipse":
        e.thick = _num(d.get("thick", 1.0), f"{w}: thick", 0.02, 1.0)
    e.npan = int(round(_num(d.get("panels", 100), f"{w}: panels", 40, 400)))
    if shape == "polygon":
        pts = d.get("points")
        if not (
            isinstance(pts, list) and 3 <= len(pts) <= 500 and all(isinstance(p, list) and len(p) == 2 for p in pts)
        ):
            raise ScenarioError(f"{w}: 'points' must be a list of 3 to 500 [x, y] pairs")
        flat = tuple(_num(c, f"{w}: points", -1e4, 1e4) for p in pts for c in p)
        if abs(poly_props(np.array(flat).reshape(-1, 2))[0]) < 1e-12:
            raise ScenarioError(f"{w}: the polygon has no area")
        e.pts = flat


def parse_scenario(data):
    """Validate a decoded JSON scenario and return clean values.

    Returns dict(elements=[Element], display={...}, view=None|((x0,x1),(y0,y1)), animation={...});
    settings that are not in the file are simply absent, so loading keeps the current value.
    Raises ScenarioError with a readable message for anything wrong.
    """
    if not isinstance(data, dict) or data.get("format") not in (SCENARIO_FORMAT, *LEGACY_SCENARIO_FORMATS):
        raise ScenarioError("this is not a FlowForge scenario file")
    ver = data.get("version", 1)
    if isinstance(ver, bool) or not isinstance(ver, int) or not 1 <= ver <= SCENARIO_VERSION:
        raise ScenarioError(f"unsupported scenario version {ver!r} (this program reads version {SCENARIO_VERSION})")
    raw = data.get("elements")
    if not isinstance(raw, list):
        raise ScenarioError("'elements' must be a list")
    if len(raw) > MAX_ELEMENTS:
        raise ScenarioError(f"too many elements ({len(raw)}; the limit is {MAX_ELEMENTS})")
    els = []
    for i, d in enumerate(raw, 1):
        w = f"element {i}"
        if not isinstance(d, dict):
            raise ScenarioError(f"{w} must be an object")
        kind = d.get("kind")
        if kind not in KIND_NAMES:
            raise ScenarioError(f"{w}: unknown kind {kind!r} (use one of: {', '.join(KIND_NAMES)})")
        e = Element(
            kind,
            _num(d.get("strength", DEFAULT_STRENGTH[kind]), f"{w}: strength"),
            _num(d.get("x", 0.0), f"{w}: x"),
            _num(d.get("y", 0.0), f"{w}: y"),
            _num(d.get("angle", 0.0), f"{w}: angle"),
        )
        if kind == "corner":
            e.n = _num(d.get("n", 2.0), f"{w}: n", 0.5, 10.0)
        elif kind in ("panel", "joukowski"):
            _parse_body(d, e, w)
        elif kind == "wall" and (abs(e.strength - round(e.strength)) > 1e-9 or not 1 <= e.strength <= WALL_MAX_N):
            raise ScenarioError(
                f"{w}: the strength of a wall is its wedge count N, a whole number from 1 to {WALL_MAX_N}"
            )
        els.append(e)
    if sum(1 for e in els if e.kind == "wall") > 1:
        raise ScenarioError("a scene can have only one wall")

    disp, out_d = _section(data, "display"), {}
    for key in (
        "streamlines",
        "potential_lines",
        "dividing_streamline",
        "shade_bodies",
        "arrows",
        "equal_spacing",
        "show_images",
        "handles",
    ):
        f = _flag(disp, key, "display")
        if f is not None:
            out_d[key] = f
    if "background" in disp:
        if disp["background"] not in BG_CHOICES:
            raise ScenarioError(f"display: 'background' must be one of {', '.join(BG_CHOICES)}")
        out_d["background"] = disp["background"]
    for key in ("n_streamlines", "n_potential_lines"):
        if key in disp:
            out_d[key] = int(round(_num(disp[key], f"display: {key}", 5, 80)))
    if "mach" in disp:
        out_d["mach"] = _num(disp["mach"], "display: mach", 0.0, MACH_MAX)
    if "view_half_width" in disp:
        out_d["view_half_width"] = _num(disp["view_half_width"], "display: view_half_width", 1, 30)
    view = None
    if disp.get("view") is not None:
        v = disp["view"]
        if not (isinstance(v, list) and len(v) == 2 and all(isinstance(r, list) and len(r) == 2 for r in v)):
            raise ScenarioError("display: 'view' must look like [[x_min, x_max], [y_min, y_max]]")
        (x0, x1), (y0, y1) = ([_num(a, "display: view", -1e5, 1e5) for a in r] for r in v)
        if not (x1 > x0 and y1 > y0):
            raise ScenarioError("display: 'view' needs x_min < x_max and y_min < y_max")
        view = ((x0, x1), (y0, y1))

    an, out_a = _section(data, "animation"), {}
    if "mode" in an:
        if an["mode"] not in ANIM_MODES:
            raise ScenarioError(f"animation: 'mode' must be one of {', '.join(ANIM_MODES)}")
        out_a["mode"] = an["mode"]
    if "speed" in an:
        out_a["speed"] = _num(an["speed"], "animation: speed", 0.25, 4)
    for key, lo, hi in (("n_particles", 50, 1500), ("trail", 0, 25), ("rake_n", 1, 25)):
        if key in an:
            out_a[key] = int(round(_num(an[key], f"animation: {key}", lo, hi)))
    f = _flag(an, "rake", "animation")
    if f is not None:
        out_a["rake"] = f
    if "dye_points" in an:
        pts = an["dye_points"]
        if not isinstance(pts, list) or len(pts) > 60 or not all(isinstance(p, list) and len(p) == 2 for p in pts):
            raise ScenarioError("animation: 'dye_points' must be a list of up to 60 [x, y] pairs")
        out_a["dye_points"] = [
            (_num(p[0], "animation: dye point x"), _num(p[1], "animation: dye point y")) for p in pts
        ]
    probes = None
    if data.get("probes") is not None:
        raw_p = data["probes"]
        if not isinstance(raw_p, list) or len(raw_p) > 60:
            raise ScenarioError("'probes' must be a list of at most 60 probes")
        probes = []
        for i, d in enumerate(raw_p, 1):
            w = f"probe {i}"
            if not isinstance(d, dict):
                raise ScenarioError(f"{w} must be an object")
            k = d.get("kind")
            if k == "point":
                probes.append(
                    Probe("point", _num(d.get("x"), f"{w}: x", -1e5, 1e5), _num(d.get("y"), f"{w}: y", -1e5, 1e5))
                )
            elif k == "circle":
                probes.append(
                    Probe(
                        "circle",
                        _num(d.get("x"), f"{w}: x", -1e5, 1e5),
                        _num(d.get("y"), f"{w}: y", -1e5, 1e5),
                        _num(d.get("r"), f"{w}: r", 1e-6, 1e5),
                    )
                )
            elif k == "polygon":
                pts = d.get("points")
                if not (
                    isinstance(pts, list)
                    and 3 <= len(pts) <= 500
                    and all(isinstance(q, list) and len(q) == 2 for q in pts)
                ):
                    raise ScenarioError(f"{w}: 'points' must be a list of 3 to 500 [x, y] pairs")
                flat = tuple(_num(c, f"{w}: points", -1e5, 1e5) for q in pts for c in q)
                if abs(poly_props(np.array(flat).reshape(-1, 2))[0]) < 1e-12:
                    raise ScenarioError(f"{w}: the polygon has no area")
                probes.append(Probe("polygon", pts=flat))
            else:
                raise ScenarioError(f"{w}: 'kind' must be 'point', 'circle' or 'polygon'")
    fl, out_f = _section(data, "fluid"), {}
    if "rho" in fl:
        out_f["rho"] = _num(fl["rho"], "fluid: rho", 1e-9, 1e9)
    if "p_inf" in fl:
        out_f["p_inf"] = _num(fl["p_inf"], "fluid: p_inf", -1e12, 1e12)
    return dict(elements=els, display=out_d, view=view, animation=out_a, probes=probes, fluid=out_f)


def scenario_dict(elements, display, animation, title="", probes=(), fluid=None):
    """Plain-dict form of a scenario, ready for json.dump."""
    els = []
    for e in elements:
        d = {"kind": e.kind, "strength": e.strength}
        if e.has_position:
            d["x"], d["y"] = e.x, e.y
        if e.kind in ANGLE_LABEL:
            d["angle"] = e.angle
        if e.kind == "corner":
            d["n"] = e.n
        elif e.kind in ("panel", "joukowski"):
            d["kutta"] = e.kutta
            if e.kind == "joukowski":
                d["thick"], d["camber"] = e.thick, e.camber
            else:
                d["shape"], d["panels"] = panel_shape(e), e.npan
                if e.label:
                    d["name"] = e.label
                if d["shape"] == "ellipse":
                    d["thick"] = e.thick
                if d["shape"] == "polygon":
                    d["points"] = [[e.pts[i], e.pts[i + 1]] for i in range(0, len(e.pts), 2)]
        els.append(d)
    out = {"format": SCENARIO_FORMAT, "version": SCENARIO_VERSION}
    if title:
        out["title"] = title
    out.update({"elements": els, "display": display, "animation": animation})
    pl = []
    for p in probes:
        if p.kind == "point":
            pl.append({"kind": "point", "x": p.x, "y": p.y})
        elif p.kind == "circle":
            pl.append({"kind": "circle", "x": p.x, "y": p.y, "r": p.r})
        else:
            pl.append({"kind": "polygon", "points": [[p.pts[i], p.pts[i + 1]] for i in range(0, len(p.pts), 2)]})
    out["probes"] = pl
    out["fluid"] = fluid or {}
    return out
