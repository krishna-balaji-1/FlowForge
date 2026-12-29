"""Regenerate the pictures in docs/images (needs a display; on a headless machine run it under xvfb-run).

xvfb-run -a -s "-screen 0 1500x1000x24" python docs/scripts/make_screenshots.py
"""

import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import ImageGrab

from flowforge.core import BG_CHOICES
from flowforge.gui.app import FlowForgeApp

OUT = Path(__file__).resolve().parent.parent / "images"
SIZE = (1440, 900)


def find_notebook(widget):
    for child in widget.winfo_children():
        if isinstance(child, ttk.Notebook):
            return child
        found = find_notebook(child)
        if found:
            return found


def shot(root, name):
    root.update_idletasks()
    root.update()
    ImageGrab.grab(bbox=(0, 0, *SIZE)).save(OUT / name)
    print("wrote", OUT / name)


def main():
    root = tk.Tk()
    root.geometry(f"{SIZE[0]}x{SIZE[1]}+0+0")
    app = FlowForgeApp(root)
    tabs = find_notebook(root)
    root.update()

    app.load_preset("Airfoil in ground effect  (panels + wall)")
    app.clear_probes()
    app.v_bg.set(BG_CHOICES[2])
    app.refresh_tree(select=2)
    app.write_form(app.elements[2])
    tabs.select(0)
    app.redraw()
    shot(root, "overview.png")

    app.load_preset("Flow around a cylinder  (uniform + doublet)")
    app.v_bg.set(BG_CHOICES[3])
    app.v_mach.set(0.6)
    app.on_mach_changed()
    tabs.select(1)
    app.redraw()
    shot(root, "compressibility.png")
    app.v_mach.set(0.0)
    app.v_bg.set(BG_CHOICES[0])

    app.load_preset("Source and sink in a 60° wedge  (5 images each)")
    app.clear_probes()
    tabs.select(0)
    app.redraw()
    shot(root, "wedge.png")

    app.load_preset("Probe loops: source, sink and vortex")
    app._psel = 3
    tabs.select(3)
    app.redraw()
    app.update_probes()
    shot(root, "probes.png")
    root.destroy()


if __name__ == "__main__":
    main()
