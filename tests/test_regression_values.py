"""Reference values recorded from the original single-file program, before it was split into a package."""

import json
from pathlib import Path

import numpy as np
import pytest

from flowforge.core import PRESETS, analytic_bodies, evaluate, image_elements

GOLDEN = json.loads((Path(__file__).parent / "data" / "golden_values.json").read_text())["presets"]


def test_every_preset_has_a_recorded_value():
    assert set(GOLDEN) == set(PRESETS)


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_field_values_are_unchanged(name):
    gold, elements = GOLDEN[name], PRESETS[name][2]
    x = np.array([p[0] for p in gold["points"]])
    y = np.array([p[1] for p in gold["points"]])
    for key, values in zip(("psi", "phi", "u", "v"), evaluate(elements, x, y)):
        expected = np.array([np.nan if g is None else g for g in gold[key]])
        np.testing.assert_allclose(values, expected, rtol=1e-9, atol=1e-12, err_msg=f"{name}: {key}")


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_bodies_and_images_are_unchanged(name):
    gold, elements = GOLDEN[name], PRESETS[name][2]
    assert len(image_elements(elements)) == gold["images"]
    bodies = analytic_bodies(elements)
    assert len(bodies) == len(gold["bodies"])
    for found, expected in zip(bodies, gold["bodies"]):
        assert found["kind"] == expected["kind"] and bool(found["imaged"]) == expected["imaged"]
        for key in ("gamma", "chord", "alpha"):
            assert found[key] == pytest.approx(expected[key], rel=1e-8, abs=1e-12)
