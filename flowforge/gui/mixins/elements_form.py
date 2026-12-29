"""The element form and table of the Elements tab, and loading of presets."""

import math
import time
from dataclasses import replace
from fractions import Fraction

from ...core import (
    ANGLE_LABEL,
    DEFAULT_STRENGTH,
    KIND_NAMES,
    NAME_TO_KIND,
    PRESETS,
    STRENGTH_LABEL,
    WALL_MAX_N,
    Element,
    wall_count,
)
from ..helpers import fmt_n, parse_number


class ElementFormMixin:
    """The element form and table of the Elements tab, and loading of presets."""

    def kind_key(self):
        return NAME_TO_KIND[self.v_kind.get()]

    def update_form_state(self):
        k = self.kind_key()
        self.lbl_strength.config(text=STRENGTH_LABEL[k])
        pos = "normal" if k != "uniform" else "disabled"
        self.sp_x.config(state=pos)
        self.sp_y.config(state=pos)
        ang = k in ANGLE_LABEL
        self.lbl_angle.config(text=ANGLE_LABEL.get(k, "Angle (n/a)"))
        self.sp_angle.config(state="normal" if ang else "disabled")
        self.lbl_n.config(text="Exponent n  (wedge = π/n)" if k == "corner" else "Exponent n (n/a)")
        self.sp_n.config(state="normal" if k == "corner" else "disabled")

    def on_kind_changed(self, _evt=None):
        self.update_form_state()
        if self.sel is None:
            self.v_strength.set(f"{DEFAULT_STRENGTH[self.kind_key()]:g}")
            self.v_angle.set("0")
            self.v_n.set("2")
        else:
            self.apply_selected()

    def read_form(self):
        try:
            kind = self.kind_key()
            e = Element(
                kind,
                parse_number(self.v_strength.get()),
                parse_number(self.v_x.get()),
                parse_number(self.v_y.get()),
                parse_number(self.v_angle.get()),
                float(Fraction(self.v_n.get().strip())),
            )
            if self.sel is not None and self.sel < len(self.elements) and self.elements[self.sel].kind == kind:
                e = replace(self.elements[self.sel], strength=e.strength, x=e.x, y=e.y, angle=e.angle, n=e.n)
        except (ValueError, ZeroDivisionError):
            self.status.set("Please enter numbers in the element fields (pi and fractions work, e.g. -4*pi or 2/3).")
            return None
        if not all(math.isfinite(val) for val in (e.strength, e.x, e.y, e.angle, e.n)):
            self.status.set("Values must be finite numbers.")
            return None
        if e.kind == "wall" and (abs(e.strength - round(e.strength)) > 1e-9 or not 1 <= e.strength <= WALL_MAX_N):
            self.status.set(f"The wedge count N must be a whole number from 1 to {WALL_MAX_N} (1 = a single wall).")
            return None
        if e.kind in ("panel", "joukowski") and not 1e-3 <= e.strength <= 1e3:
            self.status.set("The size c of a body must lie between 0.001 and 1000.")
            return None
        if e.kind == "corner" and not 0.5 <= e.n <= 10:
            self.status.set("Exponent n must lie between 0.5 (360° region) and 10 (18° corner).")
            return None
        return e

    def write_form(self, e):
        self.v_kind.set(KIND_NAMES[e.kind])
        self.v_strength.set(f"{e.strength:g}")
        self.v_x.set(f"{e.x:g}")
        self.v_y.set(f"{e.y:g}")
        self.v_angle.set(f"{e.angle:g}")
        self.v_n.set(fmt_n(e.n))
        self.update_form_state()
        self.write_body_form(e)

    def add_element(self, at=None):
        e = self.read_form()
        if e is None:
            return
        if at is not None:
            e.x, e.y = at
        if e.kind == "wall" and any(x.kind == "wall" for x in self.elements):
            self.status.set("A scene can have only one wall – select it in the table to move or turn it.")
            return
        self._push_undo("add element")
        self.elements.append(e)
        self.refresh_tree(select=len(self.elements) - 1)
        self.redraw()
        if at is not None:
            self.status.set(f"Added {KIND_NAMES[e.kind]} at ({e.x:g}, {e.y:g}).  Ctrl+Z to undo.")

    def apply_selected(self):
        if self.sel is None:
            self.status.set("No element selected – use Add or click a row / marker first.")
            return
        e = self.read_form()
        if e is None:
            return
        if e != self.elements[self.sel]:
            self._push_undo("edit element")
        self.elements[self.sel] = e
        self.refresh_tree(select=self.sel)
        self.redraw()

    def apply_selected_quiet(self):
        if self.sel is not None:
            self.root.after_idle(self.apply_selected)

    def deselect(self):
        self.refresh_tree(select=None)
        self.redraw()

    def delete_selected(self):
        if self.sel is None:
            return
        self._push_undo("delete element")
        del self.elements[self.sel]
        self.refresh_tree(select=None)
        self.redraw()

    def on_delete_key(self, _event=None):
        """Delete the item last picked on the plot or in a list (text fields keep their own Delete key)."""
        try:
            focus = self.root.focus_get()
        except KeyError:  # focus is in a pop-up list
            focus = None
        if focus is not None and focus.winfo_class() in ("Entry", "TEntry", "Text", "Spinbox", "TSpinbox", "TCombobox", "Treeview", "Listbox"):
            return
        probe_valid = self._psel is not None and self._psel < len(self.probes)
        if self.sel is not None and not (probe_valid and self._pick_time["probe"] > self._pick_time["element"]):
            self.delete_selected()
        elif probe_valid:
            self.delete_probe()

    def duplicate_selected(self):
        if self.sel is None:
            self.status.set("Select an item first, then duplicate it.")
            return
        e = replace(self.elements[self.sel])
        if e.has_position:  # offset, so the copy is not hidden under the original
            (x0, x1), _ = self.view
            e.x, e.y = e.x + round((x1 - x0) / 20, 2), e.y - round((x1 - x0) / 20, 2)
        self._push_undo("duplicate element")
        self.elements.append(e)
        self.refresh_tree(select=len(self.elements) - 1)
        self.redraw()

    def clear_all(self):
        if self.elements:
            self._push_undo("clear all")
        self.elements.clear()
        self.refresh_tree(select=None)
        self.redraw()

    def refresh_tree(self, select=None):
        self.tree.delete(*self.tree.get_children())
        for i, e in enumerate(self.elements):
            pos = e.has_position
            ang = e.kind in ANGLE_LABEL
            self.tree.insert(
                "",
                "end",
                iid=str(i),
                values=(
                    i + 1,
                    e.title,
                    f"N={wall_count(e)}" if e.kind == "wall" else f"{e.strength:g}",
                    f"{e.x:.2f}" if pos else "–",
                    f"{e.y:.2f}" if pos else "–",
                    f"{e.angle:g}" if ang else "–",
                    fmt_n(e.n) if e.kind == "corner" else "–",
                ),
            )
        if select is not None and 0 <= select < len(self.elements):
            self.sel = select
            self._pick_time["element"] = time.time()
            self.tree.selection_set(str(select))
            self.tree.see(str(select))
        else:
            self.sel = None
            self.tree.selection_remove(*self.tree.selection())
        self.v_wall.set(any(e.kind == "wall" for e in self.elements))
        wi = self._wall_index()
        self._update_wedge_label(wall_count(self.elements[wi]) if wi is not None else None)
        self.update_mode_label()

    def update_mode_label(self):
        self._show_settings()
        if self.sel is None:
            self.lbl_mode.config(text="Nothing selected: use Add, or click the plot to place the element below.")
        else:
            e = self.elements[self.sel]
            self.lbl_mode.config(
                text=f"Editing #{self.sel + 1} ({e.title}): change a value and press Enter / use the arrows."
            )

    def on_tree_select(self, _evt=None):
        sel = self.tree.selection()
        if not sel:
            return
        i = int(sel[0])
        if i >= len(self.elements):
            return
        changed = i != self.sel
        self.sel = i
        self._pick_time["element"] = time.time()
        self.write_form(self.elements[i])
        self.update_mode_label()
        if changed:
            self.schedule_redraw()

    def load_preset(self, name):
        L, desc, els, *extra = PRESETS[name]
        if extra and "probes" in extra[0]:
            self.probes = [replace(p) for p in extra[0]["probes"]]
            self._name_probes()
            self._psel = None
        self.v_preset.set(name)
        self.lbl_preset.config(text=desc)
        self._push_undo("load preset")
        self.elements = [replace(e) for e in els]
        self.v_L.set(L)
        self.L_ref = float(L)
        self.view = ((-L, L), (-L, L))
        self.toolbar.update()
        self.refresh_tree(select=None)
        self.redraw()
        self._mark_clean()
