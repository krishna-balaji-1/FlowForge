"""The preset scenes."""

import numpy as np
import pytest

from flowforge.core import PRESETS, E, evaluate, scene_warnings, wall_count, wall_of


def test_preset_structure():
    assert len(PRESETS) >= 30 and len(set(PRESETS)) == len(PRESETS)
    for name, (half_width, description, elements, *extra) in PRESETS.items():
        assert half_width > 0 and description.strip(), name
        assert all(hasattr(e, "kind") for e in elements), name
        if extra:
            assert set(extra[0]) <= {"probes"}, name


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_every_preset_evaluates_to_a_finite_field_away_from_its_singularities(name):
    elements = PRESETS[name][2]
    if not elements:
        return
    x = np.array([0.37, -1.73, 2.52, 1.1])
    y = np.array([0.41, 2.21, -0.93, 1.7])
    out = evaluate(elements, x, y)
    assert all(a.shape == x.shape for a in out)
    assert all(np.isfinite(a).sum() >= 2 for a in out)


@pytest.mark.parametrize("name", sorted(n for n in PRESETS if any(e.kind == "wall" for e in PRESETS[n][2])))
def test_wall_presets_are_consistent(name):
    elements = PRESETS[name][2]
    assert scene_warnings(elements) == [], "a preset must not start with a warning"
    assert wall_of(elements) is not None and 1 <= wall_count(next(e for e in elements if e.kind == "wall")) <= 12


def test_the_factory_builds_elements():
    e = E("source", 3, 1, 2)
    assert (e.kind, e.strength, e.x, e.y) == ("source", 3, 1, 2)
