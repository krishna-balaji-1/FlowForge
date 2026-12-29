"""Hover help, matched on a widget's own label so that labels which change keep the right tip."""

import tkinter as tk

from .sublabel import SubLabel

TIPS = (  # (start of the label, tip)
    ("Kutta condition", "Chooses the circulation so flow leaves the sharp trailing edge smoothly. This creates lift."),
    ("Corner: wedge count", "Makes a corner of angle 180°/N. N = 1 is a flat wall."),
    ("Wedge count", "Makes a corner of angle 180°/N. N = 1 is a flat wall."),
    ("Strength λ", "Doublet strength. In a stream U it makes a cylinder of radius √(λ/U)."),
    ("Strength m", "Volume flow per unit depth."),
    ("Circulation Γ", "Line integral of velocity around the vortex. Positive is counter-clockwise."),
    ("Exponent n", "Corner flow fills a wedge of angle π/n."),
    ("Panels", "Number of straight segments on the surface. More is more accurate but slower."),
    ("Rotation", "Turns the body. In a +x stream, −8° means an angle of attack of +8°."),
    ("NACA code", "4 digits: camber, camber position, thickness. 5-digit codes also work."),
    ("Free-stream Mach", "Prandtl–Glauert correction. Reliable only for thin bodies well below Mach 1."),
    ("View half-width", "The plot spans −L to +L."),
    ("Show the images", "Draws the mirror elements that create the wall."),
    ("Update selected", "Moves the selected point probe, or moves and resizes the selected circle loop, to the numbers typed above."),
    ("Convert to panel", "Panel bodies can interact with walls and other elements."),
)


def add_tooltips(widget):
    """Attach hover help to this widget and everything inside it."""
    for child in widget.winfo_children():
        add_tooltips(child)
    if "text" not in widget.keys() and not isinstance(widget, SubLabel):
        return
    state = {"job": None, "win": None}

    def hide(_event=None):
        if state["job"]:
            widget.after_cancel(state["job"])
        if state["win"]:
            state["win"].destroy()
        state.update(job=None, win=None)

    def show():
        label = str(widget.cget("text"))
        tip = next((t for start, t in TIPS if label.startswith(start)), None)
        state["job"] = None
        if tip is None:
            return
        state["win"] = win = tk.Toplevel(widget)
        win.wm_overrideredirect(True)
        win.wm_geometry(f"+{widget.winfo_rootx() + 12}+{widget.winfo_rooty() + widget.winfo_height() + 4}")
        tk.Label(win, text=tip, background="#ffffe1", foreground="#000000", relief="solid", borderwidth=1,
                 justify="left", wraplength=int(260 * max(1.0, widget.winfo_fpixels("1i") / 96)),
                 padx=6, pady=4).pack()

    def enter(_event=None):
        hide()
        state["job"] = widget.after(500, show)

    widget.bind("<Enter>", enter, add="+")
    widget.bind("<Leave>", hide, add="+")
    widget.bind("<ButtonPress>", hide, add="+")
