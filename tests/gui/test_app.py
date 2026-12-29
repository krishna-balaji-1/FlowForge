"""The application window, driven the way a user drives it: through its handlers and mouse events.

These tests need a display; on a headless machine run them with ``xvfb-run -a pytest``."""

import json
import math

import numpy as np
import pytest

from flowforge.core import (
    BG_CHOICES,
    KIND_NAMES,
    PRESETS,
    E,
    Probe,
    analytic_bodies,
    body_geometry,
    image_elements,
    jou_outline,
    parse_scenario,
    scene_warnings,
    wall_of,
    wall_side,
)
from flowforge.gui.constants import PANEL_SHAPES, PROBE_MODES

pytestmark = pytest.mark.gui


def wall_elements(app):
    return [e for e in app.elements if e.kind == "wall"]


def set_scene(app, elements):
    app.elements = list(elements)
    app.refresh_tree()
    app.redraw()


# ------------------------------------------------------------------ presets and basic state
def test_every_preset_loads_and_draws(app):
    for name in PRESETS:
        app.load_preset(name)
        app.redraw()
    assert len(PRESETS) >= 30


def test_the_window_is_assembled_from_its_mixins(app):
    from flowforge.gui.app import FlowForgeApp

    names = [c.__name__ for c in FlowForgeApp.__mro__ if c.__name__.endswith("Mixin")]
    assert len(names) == 13 and app.notebook.index("end") == 4  # Scene, Display, Animate, Probes


def test_undo_and_redo_of_adding_an_element(app):
    set_scene(app, [E("uniform", 1.0)])
    app.v_kind.set(KIND_NAMES["source"])
    app.add_element()
    assert [e.kind for e in app.elements] == ["uniform", "source"]
    app.undo()
    assert [e.kind for e in app.elements] == ["uniform"]
    app.redo()
    assert [e.kind for e in app.elements] == ["uniform", "source"]


# ------------------------------------------------------------------ wall and wedge
def test_wall_switch_adds_and_removes_the_wall_and_undo_restores_it(app):
    set_scene(app, [E("uniform", 1.0)])
    app.v_wall.set(True)
    app.toggle_wall()
    assert len(wall_elements(app)) == 1
    app.v_wall.set(False)
    app.toggle_wall()
    assert not wall_elements(app)
    app.undo()
    assert len(wall_elements(app)) == 1 and app.v_wall.get()


def test_wedge_count_moves_the_apex_so_the_elements_stay_inside_and_undo_restores_everything(app):
    app.load_preset("Source near a wall  (method of images)")
    wall0, source = wall_elements(app)[0], next(e for e in app.elements if e.kind == "source")
    app.v_wallN.set(2)
    app.on_wall_count()
    w = wall_of(app.elements)
    assert w[4] == 2 and wall_side(w, source.x, source.y) > 0
    assert len(image_elements(app.elements)) == 3 and "90" in wall_elements(app)[0].title
    app.v_wallN.set(4)
    app.on_wall_count()
    assert len(image_elements(app.elements)) == 7
    app.undo()
    assert wall_of(app.elements)[4] == 2 and app.v_wallN.get() == 2
    app.undo()
    assert wall_of(app.elements)[4] == 1 and wall_elements(app)[0].y == pytest.approx(wall0.y)


def test_wedge_count_is_clamped(app):
    app.load_preset("Source near a wall  (method of images)")
    app.v_wallN.set(99)
    app.on_wall_count()
    assert wall_of(app.elements)[4] == 12


def test_uniform_stream_in_a_wedge_is_flagged_and_alignment_refused(app):
    app.load_preset("Source near a wall  (method of images)")
    app.elements.append(E("uniform", 1.0))
    app.v_wallN.set(2)
    app.on_wall_count()
    app.redraw()
    assert "cannot run along both walls" in app.lbl_warn.cget("text")
    app.align_wall()
    assert "cannot be parallel to both walls" in app.status.get()


def test_align_with_stream_turns_a_single_wall(app):
    set_scene(app, [E("uniform", 1.0, angle=20.0), E("wall", 1, 0, -2, 0)])
    app.align_wall()
    assert wall_elements(app)[0].angle == pytest.approx(20.0) and not scene_warnings(app.elements)


def test_wall_strength_is_a_whole_wedge_count_in_the_form(app):
    set_scene(app, [E("wall", 2, 0, 0, 0), E("vortex", 3, 1, 1)])
    app.refresh_tree(select=0)
    app.write_form(app.elements[0])
    app.v_strength.set("2.5")
    assert app.read_form() is None and "whole number" in app.status.get()
    app.v_strength.set("3")
    assert app.read_form() is not None


def test_only_one_wall_can_be_added(app):
    set_scene(app, [E("wall", 1, 0, 0, 0)])
    app.v_kind.set(KIND_NAMES["wall"])
    app.add_element()
    assert len(wall_elements(app)) == 1 and "only one wall" in app.status.get()


# ------------------------------------------------------------------ handles
def test_doublet_handle_turns_the_axis_and_sets_the_radius(app, event):
    app.load_preset("Cylinder with circulation  (+ vortex)")
    d = next(i for i, e in enumerate(app.elements) if e.kind == "doublet")
    hx, hy = next((x, y) for i, x, y in app.handle_points() if i == d)
    app.on_press(event(app, hx, hy))
    assert app.drag_idx == d and app.drag_mode == "handle"
    app.on_motion(event(app, 1.6 * math.cos(math.radians(35)), 1.6 * math.sin(math.radians(35))))
    app.on_release(event(app, 1, 1))
    e = app.elements[d]
    assert e.angle == pytest.approx(35) and e.strength > 1.0 and app.drag_idx is None
    app.undo()
    assert app.elements[d].strength == pytest.approx(1.0) and app.elements[d].angle == 0


def test_vortex_handle_dragged_through_the_vortex_reverses_the_circulation(app, event):
    app.load_preset("Cylinder with circulation  (+ vortex)")
    v = next(i for i, e in enumerate(app.elements) if e.kind == "vortex")
    assert app.elements[v].strength < 0
    hx, hy = next((x, y) for i, x, y in app.handle_points() if i == v)
    app.on_press(event(app, hx, hy))
    app.on_motion(event(app, 0.0, 1.5))
    app.on_release(event(app, 0.0, 1.5))
    assert app.elements[v].strength > 0


def test_wall_handle_turns_the_wall_and_the_marker_still_moves_it(app, event):
    set_scene(app, [E("wall", 2, 0, 0, 0), E("vortex", 3, 1.5, 1.0)])
    i, hx, hy = next(h for h in app.handle_points() if app.elements[h[0]].kind == "wall")
    app.on_press(event(app, hx, hy))
    assert app.drag_mode == "handle"
    app.on_motion(event(app, 2.0 * math.cos(math.radians(20)), 2.0 * math.sin(math.radians(20))))
    app.on_release(event(app, 1, 1))
    assert app.elements[i].angle == pytest.approx(20)
    app.on_press(event(app, app.elements[i].x, app.elements[i].y))
    assert app.drag_mode == "move"
    app.on_release(event(app, 0, 0))


# ------------------------------------------------------------------ probes
def test_probe_tools_place_points_circles_and_polygons(app, event):
    app.load_preset("Probe loops: source, sink and vortex")
    assert [p.kind for p in app.probes] == ["circle", "circle", "point", "polygon"]
    assert app._presults[0]["flux"] == pytest.approx(6.0, abs=1e-8) and app._presults[1]["gamma"] == pytest.approx(
        5.0, abs=1e-8
    )
    assert app._presults[3]["flux"] == pytest.approx(2.0, abs=1e-8) and app._presults[3]["gamma"] == pytest.approx(
        5.0, abs=1e-8
    )

    app.v_pmode.set(PROBE_MODES[1])
    app.on_pmode()
    app.on_press(event(app, 1.0, 0.0))
    app.on_motion(event(app, 1.5, 0.5))
    app.on_release(event(app, 1.5, 0.5))
    assert (app.probes[-1].kind, app.probes[-1].x, app.probes[-1].y) == ("point", 1.5, 0.5)

    app.v_pmode.set(PROBE_MODES[2])
    app.on_pmode()
    n = len(app.probes)
    app.on_press(event(app, 2.0, 1.5))
    assert len(app.probes) == n  # the centre alone adds nothing
    app.on_press(event(app, 3.0, 1.5))
    assert app.probes[-1].kind == "circle" and app.probes[-1].r == pytest.approx(1.0)

    app.v_pmode.set(PROBE_MODES[3])
    app.on_pmode()
    for corner in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        app.on_press(event(app, *corner))
    app.on_press(event(app, -1, 1, dblclick=True))
    assert app.probes[-1].kind == "polygon" and len(app.probes[-1].pts) == 8
    assert abs(app._presults[-1]["flux"]) < 1e-9 and abs(app._presults[-1]["gamma"]) < 1e-9  # encloses nothing

    app.v_pmode.set(PROBE_MODES[0])
    app.on_pmode()
    app.delete_probe()
    app.clear_probes()
    assert app.probes == []


def test_escape_cancels_a_loop_that_is_being_drawn(app, event):
    set_scene(app, [E("source", 1, 0, 0)])
    app.v_pmode.set(PROBE_MODES[3])
    app.on_pmode()
    app.on_press(event(app, 1, 1))
    assert app._pdraw
    app.on_escape()
    assert app._pdraw is None and not app.probes


def test_probes_are_remeasured_after_the_flow_changes(app):
    set_scene(app, [E("source", 5, 0, 0)])
    app.probes = [Probe("circle", 0, 0, 1.0, name="L1")]
    app.update_probes()
    assert app._presults[0]["flux"] == pytest.approx(5.0, abs=1e-8)
    app.elements[0].strength = 8.0
    app.redraw()
    assert app._presults[0]["flux"] == pytest.approx(8.0, abs=1e-8)


# ------------------------------------------------------------------ compressibility
def test_mach_slider_scales_probe_cp_and_switches_the_background(app):
    app.load_preset("Flow around a cylinder  (uniform + doublet)")
    app.probes = [Probe("point", 0, 1.0, name="P1")]
    app.v_bg.set("None")
    app.v_mach.set(0.4)
    app.on_mach_changed()
    assert app.v_bg.get() == BG_CHOICES[2], "the effect must be visible"
    app.update_probes()
    assert app._presults[0]["cp"] == pytest.approx(-3 / math.sqrt(1 - 0.16), abs=1e-9)
    app.v_bg.set(BG_CHOICES[3])
    app.v_mach.set(0.6)
    app.on_mach_changed()
    app.redraw()  # local Mach number + sonic line
    app.open_body_window()
    app.redraw()
    assert "M_crit" in app.body_win.txt.get() and "above it" in app.body_win.txt.get()


def test_local_mach_background_without_mach_number_falls_back_to_cp(app):
    app.load_preset("Flow around a cylinder  (uniform + doublet)")
    app.v_bg.set(BG_CHOICES[3])
    app.v_mach.set(0.0)
    app.redraw()
    assert "needs M∞ > 0" in app.status.get()


# ------------------------------------------------------------------ bodies: NACA codes, import, Joukowski
def test_five_digit_codes_in_the_bodies_form(app):
    set_scene(app, [E("uniform", 1.0)])
    app.v_pshape.set(PANEL_SHAPES[0])
    app.on_pshape_changed()
    app.v_pcode.set("23012")
    app.v_psize.set("2")
    app.v_pang.set("-6")
    app.v_py.set("0")
    app.add_panel_body()
    assert app.elements[-1].shape == "naca:23012" and app.elements[-1].title == "Panel: NACA 23012"
    app.v_pcode.set("23212")
    app.apply_panel_body()
    assert app.elements[-1].shape == "naca:23012", "an invalid code must not change the body"
    app.v_pcode.set("23112")
    app.apply_panel_body()
    assert app.elements[-1].shape == "naca:23112"


def test_importing_the_example_files(app, examples_dir):
    set_scene(app, [E("uniform", 1.0)])
    app.v_psize.set("2")
    app.v_pang.set("-6")
    for name in ("naca4412_selig.dat", "naca23012_lednicer.dat", "naca0012_open_te_selig.dat"):
        app.import_dat(str(examples_dir / name))
        e = app.elements[-1]
        assert e.kind == "panel" and e.shape == "polygon" and e.label and len(e.pts) >= 200
        assert body_geometry(e)["te"] is not None
        assert "Imported" in app.status.get()
    assert len(app.elements) == 4


def test_import_errors_are_reported_not_raised(app, tmp_path, monkeypatch):
    from tkinter import messagebox

    shown = []
    monkeypatch.setattr(messagebox, "showerror", lambda *a, **k: shown.append(a))
    set_scene(app, [E("uniform", 1.0)])
    bad = tmp_path / "bad.dat"
    bad.write_text("not an airfoil\nat all\n")
    app.import_dat(str(bad))
    app.import_dat(str(tmp_path / "missing.dat"))
    assert len(shown) == 2 and len(app.elements) == 1


def test_outline_bodies_can_be_renamed_and_duplicated(app, examples_dir):
    set_scene(app, [E("uniform", 1.0)])
    app.import_dat(str(examples_dir / "naca4412_selig.dat"))
    app.refresh_tree(select=1)
    app.write_form(app.elements[1])
    assert app.v_pshape.get() == PANEL_SHAPES[2] and app.v_pcode.get() == app.elements[1].label
    app.v_pcode.set("My foil")
    app.apply_panel_body()
    assert app.elements[1].label == "My foil"
    app.v_psize.set("3")
    app.apply_panel_body()
    assert app.elements[1].strength == 3.0 and app.elements[1].shape == "polygon"
    app.add_panel_body()
    assert app.elements[-1].pts == app.elements[1].pts and app.elements[-1].label == "My foil"


def test_joukowski_airfoil_converts_to_a_panel_body_with_the_same_outline(app):
    name = next(n for n in PRESETS if any(e.kind == "joukowski" for e in PRESETS[n][2]))
    app.load_preset(name)
    i = next(k for k, e in enumerate(app.elements) if e.kind == "joukowski")
    jou = app.elements[i]
    exact = next(b for b in analytic_bodies(app.elements) if b["i"] == i)
    app.refresh_tree(select=i)
    app.write_form(jou)
    app.convert_jou()
    new = app.elements[i]
    assert new.kind == "panel" and (new.x, new.y, new.angle) == (jou.x, jou.y, jou.angle)
    body = next(b for b in analytic_bodies(app.elements) if b["i"] == i)
    assert body["gamma"] / exact["gamma"] == pytest.approx(1.0, abs=0.05) and body["alpha"] == pytest.approx(
        exact["alpha"]
    )
    lab = jou_outline(jou)
    assert max(np.min(np.abs(z - lab)) for z in body_geometry(new)["z"]) < 1e-3
    app.undo()
    assert app.elements[i].kind == "joukowski"


def test_converting_next_to_a_wall_makes_the_airfoil_imaged(app):
    app.load_preset("Airfoil in ground effect  (panels + wall)")
    set_scene(
        app, [E("uniform", 1.0), E("wall", 1, 0, 0, 0), E("joukowski", 1.0, 0.0, 1.4, -6.0, thick=0.1, camber=0.06)]
    )
    assert any("Convert to panel body" in w for w in scene_warnings(app.elements))
    app.refresh_tree(select=2)
    app.convert_jou()
    assert next(b for b in analytic_bodies(app.elements) if b["kind"] == "panel")["imaged"]
    assert not scene_warnings(app.elements)
    app.convert_jou()
    assert "Select a Joukowski" in app.status.get()


# ------------------------------------------------------------------ files and windows
def test_scenario_round_trip_through_the_application(app):
    app.load_preset("Corner flow + source in a corner  (n = 2, wedge N = 2)")
    app.probes = [Probe("circle", 1.5, 1.0, 0.3), Probe("point", 1.0, 0.5)]
    app._name_probes()
    app.v_mach.set(0.5)
    app.v_rho.set("1.1")
    data = parse_scenario(json.loads(json.dumps(app.scenario_data())))
    app.load_preset("Empty canvas")
    app.apply_scenario(data, "x.json")
    assert wall_of(app.elements)[4] == 2 and app.v_wall.get() and app.v_wallN.get() == 2
    assert len(app.probes) == 2 and app._mach() == pytest.approx(0.5) and app.v_rho.get() == "1.1"


def test_lift_window_shows_the_thin_airfoil_line_for_an_imported_airfoil(app, examples_dir):
    set_scene(app, [E("uniform", 1.0)])
    app.import_dat(str(examples_dir / "naca4412_selig.dat"))
    app.refresh_tree(select=1)
    app.open_lift_window()
    text = app.lift_win.txt.get()
    assert "Source panels" in text and "Thin-airfoil" in text


def test_animation_runs_and_survives_a_redraw(app):
    app.load_preset("Flow around a cylinder  (uniform + doublet)")
    app.v_anim.set("Particles + dye")
    app.on_anim_mode()
    app.redraw()
    for _ in range(10):
        app.anim.step()
    assert app.anim.pos.shape[1] == 2 and len(app.anim.pos) > 0


def test_radius_is_offered_only_when_not_working_with_a_point_probe(app):
    def shown():
        app.root.update_idletasks()
        flags = [w.winfo_manager() != "" for w in (*app._radius_widgets, app._btn_add_circle)]
        assert len(set(flags)) == 1
        return flags[0]

    app.clear_probes()
    assert shown()
    app.v_pmode.set(PROBE_MODES[1])
    app.on_pmode()
    assert not shown()
    app.v_pmode.set(PROBE_MODES[2])
    app.on_pmode()
    assert shown()
    app.v_pmode.set(PROBE_MODES[0])
    app.on_pmode()
    app.probes = [Probe("point", 1.0, 0.5), Probe("circle", 0.0, 0.0, 1.0)]
    app._name_probes()
    app.update_probes()
    for k, expected in ((0, False), (1, True), (0, False)):
        app.ptree.selection_set(str(k))
        app.on_ptree_select()
        assert shown() is expected
    app.delete_probe()
    assert shown()
