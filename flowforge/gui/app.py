"""The application: assembles the mixins into the FlowForge window and starts it."""

import sys
import tkinter as tk
from tkinter import ttk

from ..core import FlowAnimator
from .dpi import enable_dpi_awareness, px
from .mixins.analysis_windows import AnalysisWindowsMixin
from .mixins.animation import AnimationMixin
from .mixins.bodies import BodiesMixin
from .mixins.compressibility import CompressibilityMixin
from .mixins.elements_form import ElementFormMixin
from .mixins.history import HistoryMixin
from .mixins.interaction import InteractionMixin
from .mixins.plotting import PlotMixin
from .mixins.probes import ProbesMixin
from .mixins.scenario_io import ScenarioIOMixin
from .mixins.ui_builder import UiBuilderMixin
from .mixins.view import ViewMixin
from .mixins.wall import WallMixin


class FlowForgeApp(
    UiBuilderMixin,
    ElementFormMixin,
    ViewMixin,
    InteractionMixin,
    WallMixin,
    CompressibilityMixin,
    ProbesMixin,
    PlotMixin,
    HistoryMixin,
    AnimationMixin,
    ScenarioIOMixin,
    BodiesMixin,
    AnalysisWindowsMixin,
):
    """The FlowForge window.  The behaviour lives in the mixins; this class creates the state they share."""

    N_FULL = 220
    N_FAST = 110

    def __init__(self, root):
        self.root = root
        root.title("FlowForge – superposition of 2-D potential flows")
        max_w, max_h = root.winfo_screenwidth() - 40, root.winfo_screenheight() - 80
        root.geometry(f"{min(px(root, 1400), max_w)}x{min(px(root, 880), max_h)}")
        root.minsize(min(px(root, 1100), max_w), min(px(root, 700), max_h))

        self.elements = []
        self.sel = None
        self.drag_idx = None
        self._draw = None  # corners of a polygon being drawn (None = not drawing)
        self._last_poly = None  # last drawn / imported outline (body-frame coordinates)
        self._last_label = ""  # its name
        self.lift_win = None
        self._abod = []
        self.cbar = None
        self.L_ref = 5.0
        self.view = ((-5.0, 5.0), (-5.0, 5.0))
        self._busy = False
        self._pending = False
        self._ready = False
        self._last_drag_draw = 0.0
        self.body_win = None
        self.anim = FlowAnimator()
        self._bg = None  # blit background (captured after every full draw)
        self._art_dots = self._art_dye = None
        self._art_trail = []  # list of Line2D (fading tail pieces)
        self._anim_job = None
        self._anim_bodies = []
        self._last_dir = None
        self._gesture = False  # a toolbar zoom/pan drag is in progress
        self._mpan = None  # middle-button pan: (pixel x, pixel y, view at start)
        self._scroll_job = None  # debounce timer for wheel zoom
        self._undo, self._redo = [], []  # (label, snapshot of the element list)
        self._drag_snap = None
        self.drag_mode = "move"  # "move": the element's marker is dragged, "handle": its square handle
        self._hsign = 1.0  # sign of a doublet while its handle is dragged
        self.probes = []  # Probe objects
        self._presults = []  # latest measurement of every probe
        self._psel = None  # selected probe
        self._pick_time = {"element": 0.0, "probe": 0.0}  # which kind of item was picked last
        self._clean_sig = None  # what the scene looked like when it was last saved or loaded
        self._probe_drag = None  # point probe being dragged
        self._pdraw = None  # corners of a polygon loop being drawn
        self._pcirc = None  # centre of a circle loop waiting for its radius
        self._probe_arts = []
        self._last_probe_draw = 0.0

        self._build_ui()
        self._ready = True
        self.load_preset("Rankine half-body  (uniform + source)")
        self._undo.clear()  # Ctrl+Z must not undo the start-up preset
        self._redo.clear()
        self._update_undo_menu()


def main():
    enable_dpi_awareness()
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam" if "clam" in ttk.Style().theme_names() else ttk.Style().theme_use())
    except tk.TclError:
        pass
    app = FlowForgeApp(root)
    if len(sys.argv) > 1:
        app.load_scenario(sys.argv[1])
    root.mainloop()
