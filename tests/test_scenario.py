"""Scenario files: round trips, old versions, and rejection of bad input."""

import copy
import json

import pytest

from flowforge.core import (
    BG_CHOICES,
    MAX_ELEMENTS,
    PRESETS,
    SCENARIO_FORMAT,
    SCENARIO_VERSION,
    E,
    Probe,
    ScenarioError,
    parse_scenario,
    scenario_dict,
)


def minimal(elements):
    return {"format": SCENARIO_FORMAT, "version": SCENARIO_VERSION, "elements": elements}


def round_trip(elements, **kw):
    return parse_scenario(json.loads(json.dumps(scenario_dict(elements, {}, {}, **kw))))


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_every_preset_survives_a_round_trip(name):
    elements = PRESETS[name][2]
    assert round_trip(elements)["elements"] == elements


def test_probes_fluid_and_display_settings_round_trip():
    probes = [Probe("point", 1.0, 2.0), Probe("circle", 0.5, -0.5, 1.5), Probe("polygon", pts=(0, 0, 2, 0, 2, 2, 0, 2))]
    data = scenario_dict(
        [E("uniform", 1.0)],
        {"mach": 0.5, "background": BG_CHOICES[2]},
        {},
        probes=probes,
        fluid={"rho": 1.1, "p_inf": 90000.0},
    )
    out = parse_scenario(json.loads(json.dumps(data)))
    assert [(p.kind, p.x, p.y, p.r, p.pts) for p in out["probes"]] == [(p.kind, p.x, p.y, p.r, p.pts) for p in probes]
    assert out["fluid"] == {"rho": 1.1, "p_inf": 90000.0}
    assert out["display"]["mach"] == 0.5 and out["display"]["background"] == BG_CHOICES[2]


def test_imported_outline_keeps_its_name():
    pts = (0.5, 0, 0, 0.1, -0.5, 0, 0, -0.1)
    el = E("panel", 2.0, 0, 0, -6, shape="polygon", pts=pts, npan=100, label="My foil")
    assert round_trip([el])["elements"][0].label == "My foil"


def test_older_files_without_new_sections_still_load():
    old = {
        "format": SCENARIO_FORMAT,
        "version": 2,
        "elements": [
            {"kind": "uniform", "strength": 1},
            {"kind": "panel", "shape": "naca:2412", "strength": 2, "angle": -5},
        ],
    }
    out = parse_scenario(old)
    assert out["probes"] is None and out["elements"][1].shape == "naca:2412"
    assert parse_scenario({"format": SCENARIO_FORMAT, "elements": []})["elements"] == []  # version 1: no version key
    assert parse_scenario({"format": "potential-flow-lab", "elements": []})["elements"] == []  # saved before the rename


def test_a_five_digit_shape_loads_and_an_invalid_one_is_refused():
    ok = minimal([{"kind": "panel", "shape": "naca:23012", "strength": 2}])
    assert parse_scenario(ok)["elements"][0].shape == "naca:23012"
    bad = minimal([{"kind": "panel", "shape": "naca:23212", "strength": 2}])
    with pytest.raises(ScenarioError, match="third digit"):
        parse_scenario(bad)


@pytest.mark.parametrize("n_wedge", [1, 2, 3, 12])
def test_wedge_counts(n_wedge):
    assert parse_scenario(minimal([{"kind": "wall", "strength": n_wedge}]))["elements"][0].strength == n_wedge


@pytest.mark.parametrize("n_wedge", [2.5, 0, 13, -1])
def test_invalid_wedge_counts_are_refused(n_wedge):
    with pytest.raises(ScenarioError, match="wedge count"):
        parse_scenario(minimal([{"kind": "wall", "strength": n_wedge}]))


def test_only_one_wall():
    with pytest.raises(ScenarioError, match="only one wall"):
        parse_scenario(minimal([{"kind": "wall"}, {"kind": "wall"}]))


@pytest.mark.parametrize(
    "bad, message",
    [
        ([], "not a FlowForge"),
        ({"format": "something else"}, "not a FlowForge"),
        ({"format": SCENARIO_FORMAT, "version": 99, "elements": []}, "unsupported scenario version"),
        ({"format": SCENARIO_FORMAT, "version": True, "elements": []}, "unsupported scenario version"),
        (minimal("nope"), "'elements' must be a list"),
        (minimal(["x"]), "must be an object"),
        (minimal([{"kind": "banana"}]), "unknown kind"),
        (minimal([{"kind": "source", "strength": "big"}]), "must be a number"),
        (minimal([{"kind": "source", "strength": float("nan")}]), "number"),
        (minimal([{"kind": "corner", "n": 99}]), "n"),
        (minimal([{"kind": "source"}] * (MAX_ELEMENTS + 1)), "too many elements"),
    ],
)
def test_bad_files_are_refused_with_a_message(bad, message):
    with pytest.raises(ScenarioError, match=message):
        parse_scenario(bad)


@pytest.mark.parametrize(
    "probe",
    [
        {"kind": "point", "x": 1},
        {"kind": "circle", "x": 0, "y": 0, "r": 0},
        {"kind": "polygon", "points": [[0, 0], [1, 1]]},
        {"kind": "polygon", "points": [[0, 0], [1, 1], [2, 2]]},
        {"kind": "hexagon"},
    ],
    ids=["no-y", "zero-radius", "two-corners", "no-area", "unknown-kind"],
)
def test_bad_probes_are_refused(probe):
    data = minimal([])
    data["probes"] = [probe]
    with pytest.raises(ScenarioError):
        parse_scenario(data)


def test_parsing_does_not_modify_its_input():
    data = minimal([{"kind": "source", "strength": 2, "x": 1, "y": 2}])
    before = copy.deepcopy(data)
    parse_scenario(data)
    assert data == before
