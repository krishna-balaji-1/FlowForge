"""Undo and redo of the element list."""

from dataclasses import replace


class HistoryMixin:
    """Undo and redo of the element list."""

    def _copy_elements(self):
        return [replace(e) for e in self.elements]

    def _push_undo(self, label, snap=None):
        """Remember the element list as it is BEFORE a change (or the given snapshot)."""
        self._undo.append((label, snap if snap is not None else self._copy_elements()))
        del self._undo[:-200]
        self._redo.clear()
        self._update_undo_menu()

    def _update_undo_menu(self):
        self._edit_menu.entryconfig(0, state="normal" if self._undo else "disabled")
        self._edit_menu.entryconfig(1, state="normal" if self._redo else "disabled")

    def _step_history(self, src, dst, verb, hint):
        if self.drag_idx is not None:  # not while a marker is being dragged
            return
        cur = self._copy_elements()
        while src:
            label, snap = src.pop()
            if snap != cur:  # skip entries that would change nothing
                dst.append((label, cur))
                self.elements = snap
                self.refresh_tree(select=None)
                self.redraw()
                self._update_undo_menu()
                self.status.set(f"{verb}: {label}.  {hint}")
                return
        self._update_undo_menu()
        self.status.set("Nothing to undo." if verb == "Undid" else "Nothing to redo.")

    def undo(self):
        self._step_history(self._undo, self._redo, "Undid", "Ctrl+Y to redo.")

    def redo(self):
        self._step_history(self._redo, self._undo, "Redid", "Ctrl+Z to undo.")
