"""Everything in examples/ must load."""

import json
from pathlib import Path

import pytest

from flowforge.core import evaluate, parse_airfoil_dat, parse_scenario

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
SCENARIOS = sorted((EXAMPLES / "scenarios").glob("*.json"))
AIRFOILS = sorted(EXAMPLES.glob("*.dat"))


def test_examples_exist():
    assert len(SCENARIOS) >= 5 and len(AIRFOILS) >= 3


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.name)
def test_scenario_examples_load_and_evaluate(path):
    scenario = parse_scenario(json.loads(path.read_text(encoding="utf-8")))
    assert scenario["elements"]
    evaluate(scenario["elements"], [0.37], [0.41])


@pytest.mark.parametrize("path", AIRFOILS, ids=lambda p: p.name)
def test_airfoil_examples_parse(path):
    assert parse_airfoil_dat(path.read_text())["n"] >= 100
