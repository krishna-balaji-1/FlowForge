"""Sharp text on scaled Windows displays, and pixel sizes that grow with the display scale."""

import sys
from tkinter import ttk


def enable_dpi_awareness():
    """Call before creating the Tk root, or Windows stretches the window as a blurry bitmap."""
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()


def px(widget, pixels):
    """A size designed at 96 dpi, in this display's pixels."""
    return round(pixels * max(1.0, widget.winfo_fpixels("1i") / 96))


def scale_widgets(widget):
    """Scale the pixel sizes already set inside this widget (fonts scale by themselves)."""
    for child in widget.winfo_children():
        scale_widgets(child)
    if isinstance(widget, ttk.Treeview):
        for column in widget["columns"]:
            widget.column(column, width=px(widget, int(widget.column(column, "width"))))
    elif isinstance(widget, ttk.Label):
        wrap = str(widget.cget("wraplength"))
        if wrap not in ("", "0"):
            widget.config(wraplength=px(widget, float(wrap)))
    elif isinstance(widget, ttk.Frame) and int(str(widget.cget("width")) or 0) > 0:
        widget.config(width=px(widget, int(str(widget.cget("width")))))
