"""Builds the window: menu, preset description, the tabs and the plot with its toolbar."""

import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ...core import ANIM_MODES, BG_CHOICES, KIND_NAMES, MACH_MAX, PRESETS, WALL_MAX_N
from ..constants import PANEL_SHAPES
from ..dpi import px, scale_widgets
from ..help_text import HELP
from ..slider import Slider
from ..sublabel import SubLabel
from ..theme import BG, SURFACE, apply_theme, scrollable_page
from ..tooltips import add_tooltips


class PlotToolbar(NavigationToolbar2Tk):
    """Matplotlib's toolbar, but Home re-centres the view and history never restores old axes positions."""

    def __init__(self, canvas, window, on_home, **kwargs):
        self._on_home = on_home
        super().__init__(canvas, window, **kwargs)

    def home(self, *args):
        self._on_home()

    def _update_view(self):
        # the stock method also restores the axes box, which is stale once the colour bar or window changes
        views = self._nav_stack()
        if views is None:
            return
        for ax, (view, _position) in list(views.items()):
            ax._set_view(view)
        self.canvas.draw_idle()


class UiBuilderMixin:
    """Builds the window: menu, preset description, the tabs and the plot with its toolbar."""

    def _build_ui(self):
        apply_theme(self.root)
        self._build_menu()
        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main, padding=(8, 8, 4, 8))
        left.pack(side="left", fill="y")
        right = ttk.Frame(main, style="Plot.TFrame")
        ttk.Separator(main, orient="vertical").pack(side="left", fill="y")
        right.pack(side="left", fill="both", expand=True)
        self._build_preset_box(left)

        nb = ttk.Notebook(left)
        nb.pack(fill="both", expand=True, pady=(4, 0))
        self.notebook = nb
        self._build_plot(right)  # first: the tabs write into the results panel under the plot
        for title, build in (
            ("Scene", self._build_scene_tab),
            ("Display", self._build_display_tab),
            ("Animate", self._build_animation_tab),
            ("Probes", self._build_probes_tab),
        ):
            build(scrollable_page(nb, title))

        self.update_form_state()
        scale_widgets(self.root)
        add_tooltips(self.root)
        self._update_mach_label()

    def _build_menu(self):
        """File / Edit menus and their keyboard shortcuts."""
        menubar = tk.Menu(self.root)
        fm = tk.Menu(menubar, tearoff=0)
        fm.add_command(label="Save scenario…", accelerator="Ctrl+S", command=self.save_scenario)
        fm.add_command(label="Load scenario…", accelerator="Ctrl+O", command=self.load_scenario)
        fm.add_separator()
        fm.add_command(label="Quit", command=self.on_close)
        menubar.add_cascade(label="File", menu=fm)
        self._edit_menu = em = tk.Menu(menubar, tearoff=0)
        em.add_command(label="Undo", accelerator="Ctrl+Z", command=self.undo)
        em.add_command(label="Redo", accelerator="Ctrl+Y", command=self.redo)
        em.add_separator()
        em.add_command(label="Duplicate item", accelerator="Ctrl+D", command=self.duplicate_selected)
        menubar.add_cascade(label="Edit", menu=em)
        self._preset_menu = tk.Menu(menubar, tearoff=0)
        self.v_preset = tk.StringVar()
        groups = {t: [] for t in ("Basic flows", "Corner flows", "Airfoils and bodies", "Walls and images", "Other")}
        for name, (_, _, els, *extra) in PRESETS.items():
            kinds = {e.kind for e in els}
            if "wall" in kinds:
                title = "Walls and images"
            elif kinds & {"panel", "joukowski"}:
                title = "Airfoils and bodies"
            elif "corner" in kinds:
                title = "Corner flows"
            else:
                title = "Other" if extra or not kinds else "Basic flows"
            groups[title].append(name)
        for title, names in groups.items():
            sub = tk.Menu(self._preset_menu, tearoff=0)
            for name in names:
                sub.add_radiobutton(
                    label=name, value=name, variable=self.v_preset, command=lambda n=name: self.load_preset(n)
                )
            self._preset_menu.add_cascade(label=title, menu=sub)
        menubar.add_cascade(label="Presets", menu=self._preset_menu)
        hm = tk.Menu(menubar, tearoff=0)
        hm.add_command(label="How to use", accelerator="F1", command=self.show_help)
        menubar.add_cascade(label="Help", menu=hm)
        self.root.bind("<F1>", lambda e: self.show_help())
        # a drawn bar instead of the native one, whose size Windows and macOS do not let Tk change
        bar = ttk.Frame(self.root, padding=(4, 3))
        bar.pack(side="top", fill="x")
        for i in range(menubar.index("end") + 1):
            if menubar.type(i) != "cascade":
                continue  # Windows and Linux put a tear-off line at index 0, which has no menu
            menu = menubar.nametowidget(menubar.entrycget(i, "menu"))
            ttk.Menubutton(bar, text=menubar.entrycget(i, "label"), menu=menu, style="Bar.TMenubutton").pack(side="left", padx=(0, 4))
        ttk.Separator(self.root, orient="horizontal").pack(side="top", fill="x")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind("<Delete>", self.on_delete_key)
        self.root.bind("<Control-d>", lambda e: self.duplicate_selected())
        self.root.bind("<Control-s>", lambda e: self.save_scenario())
        self.root.bind("<Control-o>", lambda e: self.load_scenario())
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.bind("<Control-y>", lambda e: self.redo())
        self.root.bind("<Control-Z>", lambda e: self.redo())  # Ctrl+Shift+Z

    def _build_preset_box(self, left):
        """One foldable 'About' line for the loaded preset; presets, save and load live in the menus."""
        ttk.Frame(left, width=380, height=0).pack()  # keeps the sidebar one width on every tab
        self.f_about = ttk.Frame(left)
        self._about_open = False
        self.btn_about = ttk.Button(self.f_about, command=self.toggle_about)
        self.btn_about.pack(fill="x")
        self.lbl_preset = ttk.Label(self.f_about, text="", wraplength=360, justify="left", foreground="#444")
        self.f_about.bind("<Configure>", lambda e: self.lbl_preset.config(wraplength=max(e.width - 8, 100)))
        self.v_preset.trace_add("write", lambda *_: self._sync_about())

    def toggle_about(self):
        self._about_open = not self._about_open
        self._sync_about()

    def _sync_about(self):
        name = self.v_preset.get()
        if not name:  # a loaded scenario or nothing yet: there is no description to show
            self.f_about.pack_forget()
            return
        self.btn_about.config(text=f"{'▾' if self._about_open else '▸'} About: {name.split('  (')[0]}")
        self.f_about.pack(fill="x", before=self.notebook)
        if self._about_open:
            self.lbl_preset.pack(fill="x", pady=(4, 0))
        else:
            self.lbl_preset.pack_forget()

    def _build_scene_tab(self, tab_el):
        """Scene tab: one list of everything, and the settings of the selected item only."""
        top = ttk.Frame(tab_el)
        top.pack(fill="x")
        add = ttk.Menubutton(top, text="Add")
        menu = tk.Menu(add, tearoff=0)
        add.config(menu=menu)
        for kind, name in KIND_NAMES.items():
            if kind not in ("panel", "joukowski"):
                menu.add_command(label=name, command=lambda k=kind: self.add_kind(k))
        menu.add_separator()
        for label, command in (
            ("NACA airfoil", lambda: self.add_shape(0)),
            ("Ellipse / circle", lambda: self.add_shape(1)),
            ("Joukowski airfoil", self.add_jou_body),
            ("Draw polygon", self.start_draw),
            ("Import .dat file…", self.import_dat),
        ):
            menu.add_command(label=label, command=command)
        add.pack(side="left", expand=True, fill="x")
        for text, command in (
            ("Duplicate", self.duplicate_selected),
            ("Delete", self.delete_selected),
            ("Deselect", self.deselect),
            ("Clear all", self.clear_all),
        ):
            ttk.Button(top, text=text, command=command, width=8).pack(side="left", padx=(3, 0))
        tf = ttk.Frame(tab_el)
        tf.pack(fill="x", pady=(6, 6))
        self.drawbar = ttk.Frame(tab_el)
        ttk.Button(self.drawbar, text="Finish drawing", command=self.finish_draw).pack(side="left", expand=True, fill="x")
        ttk.Button(self.drawbar, text="Cancel", command=self.cancel_draw).pack(side="left", expand=True, fill="x")
        self.f_settings = box = ttk.Frame(tab_el)
        box.pack(fill="x")
        self.f_elem = form = ttk.LabelFrame(box, text="New element", padding=6)
        form.pack(fill="x")
        self.v_kind = tk.StringVar(value=KIND_NAMES["source"])
        self.v_strength = tk.StringVar(value="5")
        self.v_x = tk.StringVar(value="0")
        self.v_y = tk.StringVar(value="0")
        self.v_angle = tk.StringVar(value="0")
        self.v_n = tk.StringVar(value="2")

        type_row = ttk.Frame(form)
        type_row.grid(row=0, column=0, columnspan=2, sticky="we", pady=2)
        ttk.Label(type_row, text="Type").pack(side="left", padx=(0, 8))
        self.cb_kind = ttk.Combobox(
            type_row, textvariable=self.v_kind, values=list(KIND_NAMES.values()), state="readonly", width=36
        )
        self.cb_kind.pack(side="left", fill="x", expand=True)
        self.cb_kind.bind("<<ComboboxSelected>>", self.on_kind_changed)

        self.lbl_strength = ttk.Label(form, text="")
        self.lbl_strength.grid(row=1, column=0, sticky="w")
        self.sp_strength = self._spin(form, self.v_strength, 0.5, 1)
        ttk.Label(form, text="Position x").grid(row=2, column=0, sticky="w")
        self.sp_x = self._spin(form, self.v_x, 0.25, 2)
        ttk.Label(form, text="Position y").grid(row=3, column=0, sticky="w")
        self.sp_y = self._spin(form, self.v_y, 0.25, 3)
        self.lbl_angle = ttk.Label(form, text="Angle (°)")
        self.lbl_angle.grid(row=4, column=0, sticky="w")
        self.sp_angle = self._spin(form, self.v_angle, 15, 4)
        self.lbl_n = ttk.Label(form, text="Exponent n")
        self.lbl_n.grid(row=5, column=0, sticky="w")
        self.sp_n = self._spin(form, self.v_n, 0.5, 5, lo=0.5, hi=10)
        form.columnconfigure(1, weight=1)

        self.f_wall = wf = ttk.LabelFrame(box, text="Solid wall / corner – method of images", padding=6)
        wf.pack(fill="x", pady=(8, 0))
        self.v_wall = tk.BooleanVar(value=False)
        self.v_wimg = tk.BooleanVar(value=True)
        self.v_wallN = tk.IntVar(value=1)
        ttk.Checkbutton(
            wf, text="Wall on  (fluid on the left of its direction)", variable=self.v_wall, command=self.toggle_wall
        ).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(wf, text="Corner: wedge count N").grid(row=1, column=0, sticky="w")
        sbn = ttk.Spinbox(wf, from_=1, to=WALL_MAX_N, width=4, textvariable=self.v_wallN, command=self.on_wall_count)
        sbn.grid(row=1, column=1, sticky="w", padx=4)
        sbn.bind("<Return>", self.on_wall_count)
        sbn.bind("<FocusOut>", self.on_wall_count)
        self.lbl_wedge = ttk.Label(wf, text="", foreground="#444")
        self.lbl_wedge.grid(row=2, column=0, columnspan=3, sticky="w")
        ttk.Checkbutton(wf, text="Show the images", variable=self.v_wimg, command=self.schedule_redraw).grid(
            row=3, column=0, columnspan=2, sticky="w"
        )
        ttk.Button(wf, text="Align with stream", command=self.align_wall).grid(row=3, column=2, sticky="e")
        wf.columnconfigure(2, weight=1)
        self._build_body_forms(box)

        self.v_place = tk.BooleanVar(value=True)
        self.v_snap = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab_el, text="Click on the plot to place a new element", variable=self.v_place).pack(
            anchor="w", pady=(8, 0)
        )
        ttk.Checkbutton(tab_el, text="Snap positions to a grid", variable=self.v_snap).pack(anchor="w")
        self.lbl_mode = ttk.Label(tab_el, text="", foreground="#0a5", wraplength=340, justify="left")
        self.lbl_mode.pack(anchor="w", pady=(6, 2))
        self.lbl_warn = ttk.Label(tab_el, text="", foreground="#b25b00", wraplength=340, justify="left")
        self.lbl_warn.pack(anchor="w")

        cols = ("n", "type", "strength", "x", "y", "angle", "expo")
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", height=6, selectmode="browse")
        self.tree.configure(displaycolumns=("n", "type", "x", "y"))
        for c, t, w in (
            ("n", "#", 28),
            ("type", "Type", 118),
            ("strength", "Strength", 62),
            ("x", "x", 46),
            ("y", "y", 46),
            ("angle", "Angle°", 48),
            ("expo", "n", 40),
        ):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center" if c != "type" else "w", stretch=(c == "type"))
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self.on_tree_select)
        self.tree.bind("<Delete>", lambda e: self.delete_selected())

    def _build_display_tab(self, tab_dp):
        """Display tab: what to draw, the Prandtl-Glauert Mach slider and the view size."""
        self.v_psi = tk.BooleanVar(value=True)
        self.v_phi = tk.BooleanVar(value=True)
        self.v_div = tk.BooleanVar(value=True)
        self.v_shade = tk.BooleanVar(value=True)
        self.v_arrows = tk.BooleanVar(value=True)
        self.v_sq = tk.BooleanVar(value=False)
        self.v_bg = tk.StringVar(value="None")
        self.v_npsi = tk.IntVar(value=25)
        self.v_nphi = tk.IntVar(value=25)
        self.v_L = tk.DoubleVar(value=5.0)
        self.v_mach = tk.DoubleVar(value=0.0)
        self.v_handles = tk.BooleanVar(value=True)

        def chk(text, var):
            ttk.Checkbutton(tab_dp, text=text, variable=var, command=self.schedule_redraw).pack(anchor="w", pady=1)

        chk("Streamlines  ψ = const  (blue)", self.v_psi)
        self._scale(tab_dp, "Number of streamlines", self.v_npsi, 5, 80)
        chk("Potential lines  φ = const  (red, dashed)", self.v_phi)
        self._scale(tab_dp, "Number of potential lines", self.v_nphi, 5, 80)
        chk("Equal spacing Δφ = Δψ  (flow net of 'squares')", self.v_sq)
        ttk.Separator(tab_dp).pack(fill="x", pady=6)
        chk("Dividing streamline + stagnation points", self.v_div)
        chk("Shade closed bodies (hide flow inside)", self.v_shade)
        chk("Direction arrows", self.v_arrows)
        chk("Drag handles (doublet, vortex, wall)", self.v_handles)
        ttk.Label(tab_dp, text="Background colour").pack(anchor="w", pady=(8, 0))
        bgc = ttk.Combobox(tab_dp, textvariable=self.v_bg, state="readonly", values=list(BG_CHOICES))
        bgc.pack(fill="x")
        bgc.bind("<<ComboboxSelected>>", lambda e: self.schedule_redraw())
        mf = ttk.LabelFrame(tab_dp, text="Compressibility – Prandtl–Glauert", padding=6)
        mf.pack(fill="x", pady=(8, 0))
        SubLabel(mf, text="Free-stream Mach number  M∞").pack(anchor="w")
        Slider(
            mf,
            from_=0.0,
            to=MACH_MAX,
            resolution=0.01,
            variable=self.v_mach,
            command=self.on_mach_changed,
        ).pack(fill="x")
        self.lbl_mach = SubLabel(mf, wrap=True, foreground="#444")
        self.lbl_mach.pack(fill="x")
        ttk.Separator(tab_dp).pack(fill="x", pady=6)
        ttk.Label(tab_dp, text="View half-width L").pack(anchor="w")
        Slider(
            tab_dp,
            from_=1,
            to=30,
            resolution=0.5,
            variable=self.v_L,
            command=self.on_L_changed,
        ).pack(fill="x")
        ttk.Button(tab_dp, text="Reset view", command=self.reset_view).pack(fill="x", pady=(4, 0))
        ttk.Separator(tab_dp).pack(fill="x", pady=6)
        ttk.Button(tab_dp, text="Body analysis  (Cp, circulation, lift, drag)", command=self.open_body_window).pack(
            fill="x"
        )

    def _build_animation_tab(self, tab_an):
        """Animate tab: tracer particles and dye."""
        self.v_anim = tk.StringVar(value="Off")
        self.v_play = tk.BooleanVar(value=True)
        self.v_aspeed = tk.DoubleVar(value=1.0)
        self.v_apart = tk.IntVar(value=400)
        self.v_atrail = tk.IntVar(value=6)
        self.v_rake = tk.BooleanVar(value=True)
        self.v_rake_n = tk.IntVar(value=9)

        ttk.Label(tab_an, text="Show").pack(anchor="w")
        for mode in ANIM_MODES:
            ttk.Radiobutton(tab_an, text=mode, value=mode, variable=self.v_anim, command=self.on_anim_mode).pack(
                anchor="w", pady=1
            )
        prow = ttk.Frame(tab_an)
        prow.pack(fill="x", pady=(6, 0))
        self.btn_play = ttk.Button(prow, text="Pause", command=self.toggle_play)
        self.btn_play.pack(side="left", expand=True, fill="x")
        ttk.Button(prow, text="Restart", command=self.anim_restart).pack(
            side="left", expand=True, fill="x", padx=(3, 0)
        )
        ttk.Separator(tab_an).pack(fill="x", pady=6)

        def ascale(text, var, lo, hi, res=1):
            ttk.Label(tab_an, text=text).pack(anchor="w")
            Slider(
                tab_an,
                from_=lo,
                to=hi,
                resolution=res,
                variable=var,
                command=self.anim_params_changed,
            ).pack(fill="x")

        ascale("Speed  (× real-time scale)", self.v_aspeed, 0.25, 4.0, 0.05)
        ascale("Number of tracer particles", self.v_apart, 50, 1500, 10)
        ascale("Tail length (frames, 0 = dots only)", self.v_atrail, 0, 25)
        ttk.Separator(tab_an).pack(fill="x", pady=6)
        ttk.Checkbutton(
            tab_an, text="Dye rake on the upstream side", variable=self.v_rake, command=self.anim_params_changed
        ).pack(anchor="w")
        ascale("Dye points in the rake", self.v_rake_n, 1, 25)
        ttk.Button(tab_an, text="Clear dye points added by right-click", command=self.anim_clear_dye_points).pack(
            fill="x", pady=(2, 0)
        )
        ttk.Label(
            tab_an,
            text="Right-click on the plot to release dye from that point.",
            foreground="#444",
            wraplength=330,
            justify="left",
        ).pack(anchor="w", pady=(6, 0))

    def _build_plot(self, right):
        """The matplotlib canvas with its toolbar, the status line and the mouse / key bindings."""
        self.fig = Figure(figsize=(8, 7), dpi=100, layout="compressed")
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.status = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.status, style="Plot.TLabel", anchor="w", padding=(10, 4), font="TkFixedFont").pack(
            side="bottom", fill="x"
        )
        self._build_results(right)
        tb_frame = ttk.Frame(right, style="Plot.TFrame")
        tb_frame.pack(side="bottom", fill="x")
        self.toolbar = PlotToolbar(self.canvas, tb_frame, self.reset_view, pack_toolbar=False)
        self.toolbar.pack(fill="x")
        self.toolbar.config(background=SURFACE)
        for child in self.toolbar.winfo_children():
            child.config(background=SURFACE)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.canvas.mpl_connect("button_release_event", self.on_release)
        self.canvas.mpl_connect("draw_event", self.on_draw)
        self.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.canvas.mpl_connect("draw_event", self._anim_on_draw)
        self.root.bind("<Escape>", lambda e: self.on_escape())

    def _spin(self, parent, var, inc, row, lo=-1000, hi=1000):
        sp = ttk.Spinbox(
            parent, textvariable=var, from_=lo, to=hi, increment=inc, width=10, command=self.apply_selected_quiet
        )
        sp.grid(row=row, column=1, sticky="we", pady=2)
        self._live(sp, self.apply_selected_quiet)
        return sp

    def _live(self, widget, apply):
        """Apply an edit on Enter, or on leaving the field if its text changed."""
        before = [None]

        def remember(_event=None):
            before[0] = (self.sel, widget.get())

        def commit(event):
            entered = str(event.type) == "KeyPress"
            same_item = before[0] is not None and before[0][0] == self.sel
            if self.sel is not None and (entered or (same_item and before[0][1] != widget.get())):
                apply()
                remember()

        widget.bind("<FocusIn>", remember)
        widget.bind("<FocusOut>", commit)
        widget.bind("<Return>", commit)

    def _show_settings(self):
        e = self.elements[self.sel] if self.sel is not None else None
        kind = e.kind if e else None
        frames = {"panel": [self.f_panel], "joukowski": [self.f_jou], "wall": [self.f_elem, self.f_wall]}
        for f in (self.f_elem, self.f_wall, self.f_panel, self.f_jou):
            f.pack_forget()
        for f in frames.get(kind, [self.f_elem]):
            f.pack(fill="x", pady=(0, 6))
        self.f_elem.config(text=e.title if e else "New element (click the plot to place it)")
        if getattr(self, "_draw", None) is None:
            self.drawbar.pack_forget()
        else:
            self.drawbar.pack(fill="x", before=self.f_settings)

    def add_kind(self, kind):
        self.deselect()
        self.v_kind.set(KIND_NAMES[kind])
        self.on_kind_changed()
        self.add_element()

    def add_shape(self, index):
        self.deselect()
        self.v_pshape.set(PANEL_SHAPES[index])
        self.on_pshape_changed()
        self.add_panel_body()

    def _build_results(self, plot_frame):
        """Right-hand column for body forces and probe readings; hidden while there is nothing to show."""
        self._plot_frame = plot_frame
        self._results_open, self._results_state = True, None
        self.f_results = ttk.Frame(plot_frame.master, padding=4)
        self.btn_results = ttk.Button(self.f_results, text="Results  ▸", command=self.toggle_results)
        self.btn_show = ttk.Button(plot_frame, text="◂ Results", command=self.toggle_results)
        self.f_results_body = ttk.Frame(self.f_results)
        self.f_body_results = ttk.LabelFrame(self.f_results_body, text="Body results", padding=6)
        self.v_binfo = tk.StringVar(value="")
        ttk.Label(
            self.f_body_results, textvariable=self.v_binfo, justify="left", wraplength=290, font="TkFixedFont"
        ).pack(anchor="nw")
        ttk.Button(self.f_body_results, text="Lift vs angle of attack…", command=self.open_lift_window).pack(
            anchor="w", pady=(4, 0)
        )
        self.f_probe_results = ttk.LabelFrame(self.f_results_body, text="Probe readings", padding=6)

    def toggle_results(self):
        self._results_open = not self._results_open
        self._sync_results()

    def _sync_results(self):
        has_body = any(e.kind in ("panel", "joukowski") for e in self.elements)
        state = (has_body, bool(self.probes), self._results_open)
        if state == self._results_state:
            return  # repacking on every redraw would make the window flicker
        self._results_state = state
        has_body, has_probes, is_open = state
        for widget in (self.f_results, self.btn_results, self.f_results_body, self.f_body_results, self.f_probe_results):
            widget.pack_forget()
        self.btn_show.place_forget()
        if not (has_body or has_probes):
            return
        if not is_open:  # float over the plot's corner, so a folded column takes no width
            self.btn_show.place(relx=1.0, x=-8, y=8, anchor="ne")
            self.btn_show.lift()
            return
        self.f_results.pack(side="right", fill="y", before=self._plot_frame)
        self.btn_results.pack(fill="x", pady=(0, 4))
        self.f_results_body.pack(fill="both", expand=True)
        if has_body:
            self.f_body_results.pack(fill="x")
        if has_probes:
            self.f_probe_results.pack(fill="both", expand=True, pady=(6 if has_body else 0, 0))

    def _scale(self, parent, text, var, lo, hi):
        ttk.Label(parent, text=text).pack(anchor="w")
        Slider(
            parent,
            from_=lo,
            to=hi,
            resolution=1,
            variable=var,
            command=self.schedule_redraw,
        ).pack(fill="x")

    def show_help(self):
        """Help window: topics on the left, the chosen one on the right."""
        old = getattr(self, "_help_win", None)
        if old is not None and old.winfo_exists():
            old.lift()
            return
        self._help_win = win = tk.Toplevel(self.root)
        win.title("How to use FlowForge")
        win.geometry(f"{px(win, 760)}x{px(win, 440)}")
        win.configure(background=BG)
        topics = tk.Listbox(win, width=30, activestyle="none", exportselection=False, relief="flat")
        topics.pack(side="left", fill="y", padx=(8, 0), pady=8)
        text = tk.Text(win, wrap="word", relief="flat", padx=14, pady=10, spacing3=6, font="TkDefaultFont")
        text.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        text.tag_configure("title", font="TkHeadingFont", underline=True)
        for title, _ in HELP:
            topics.insert("end", title)

        def show(_event=None):
            if not topics.curselection():
                return
            title, body = HELP[topics.curselection()[0]]
            text.config(state="normal")
            text.delete("1.0", "end")
            text.insert("end", title + "\n", "title")
            text.insert("end", body)
            text.config(state="disabled")

        topics.bind("<<ListboxSelect>>", show)
        win.bind("<Escape>", lambda e: win.destroy())
        topics.selection_set(0)
        show()
        topics.focus_set()
