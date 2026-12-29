"""Look of the window: one palette, the ttk styles and a vertically scrollable notebook page."""

import tkinter as tk
from tkinter import font, ttk

from .dpi import px

# the greys and slate selection colour of Tk's "clam" theme, the original look of the application
BG, SURFACE, INK = "#dcdad5", "#ffffff", "#000000"
LINE, SELECT, HOVER = "#bab5ab", "#4a6984", "#eeebe7"
BAR, BAR_ACTIVE = "#b4b1aa", "#9f9c95"  # the File / Edit / Presets / Help buttons


def apply_theme(root):
    s = ttk.Style(root)
    s.theme_use("clam")
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        font.nametofont(name).configure(size=10)
    family = font.nametofont("TkDefaultFont").actual("family")
    root.configure(background=BG)
    s.configure(".", background=BG, foreground=INK, bordercolor=LINE, lightcolor=BG, darkcolor=BG,
                troughcolor=LINE, focuscolor=SELECT)
    s.configure("Plot.TFrame", background=SURFACE)
    s.configure("Plot.TLabel", background=SURFACE)
    s.layout("Bar.TMenubutton", [("Menubutton.border", {"sticky": "nswe", "children": [
        ("Menubutton.padding", {"sticky": "nswe", "children": [("Menubutton.label", {"sticky": ""})]})]})])
    installed = set(font.families(root))
    bar_family = next((f for f in ("Segoe UI Semibold", "Helvetica Neue", "DejaVu Sans") if f in installed), family)
    # anchor centres the word: without it the text sits at the left of the button's minimum width
    s.configure("Bar.TMenubutton", font=(bar_family, 10), anchor="center", width=8, padding=(4, 4), relief="flat",
                background=BAR, bordercolor=BAR, lightcolor=BAR, darkcolor=BAR)
    s.map("Bar.TMenubutton", background=[("pressed", BAR_ACTIVE), ("active", BAR_ACTIVE)])
    s.configure("TLabelframe", bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
    s.configure("TLabelframe.Label", foreground=INK, font=(family, 10, "bold"))
    s.configure("TButton", background=BG, padding=(8, 4))
    s.map("TButton", background=[("pressed", LINE), ("active", HOVER)], bordercolor=[("focus", SELECT)])
    for w in ("TEntry", "TSpinbox", "TCombobox"):
        s.configure(w, fieldbackground=SURFACE, padding=3, arrowsize=13)
        s.map(w, bordercolor=[("focus", SELECT)], fieldbackground=[("disabled", BG), ("readonly", SURFACE)])
    for w in ("TCheckbutton", "TRadiobutton"):
        s.configure(w, indicatorbackground=SURFACE, padding=2)
        s.map(w, indicatorbackground=[("selected", SELECT)], indicatorforeground=[("selected", SURFACE)],
              background=[("active", HOVER)])
    s.configure("TNotebook", tabmargins=0)
    s.configure("TNotebook.Tab", padding=(11, 6), background=LINE, foreground=INK)
    s.map("TNotebook.Tab", background=[("selected", BG)], foreground=[("selected", INK)])
    s.configure("Treeview", background=SURFACE, fieldbackground=SURFACE, rowheight=px(root, 24))
    s.map("Treeview", background=[("selected", SELECT)], foreground=[("selected", SURFACE)])
    s.configure("Treeview.Heading", background=BG, relief="flat", padding=3)
    root.option_add("*TCombobox*Listbox.background", SURFACE)
    root.option_add("*TCombobox*Listbox.selectBackground", SELECT)


def scrollable_page(notebook, title):
    """Add a tab that scrolls when the window is too short for it; return the frame to fill."""
    page = ttk.Frame(notebook)
    notebook.add(page, text=title)
    canvas = tk.Canvas(page, background=BG, highlightthickness=0, width=1, height=1)
    bar = ttk.Scrollbar(page, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    inner = ttk.Frame(canvas, padding=8)
    item = canvas.create_window(0, 0, window=inner, anchor="nw")

    def fit(_event=None):
        width = max(canvas.winfo_width(), inner.winfo_reqwidth())
        height = max(canvas.winfo_height(), inner.winfo_reqheight())
        canvas.itemconfigure(item, width=width, height=height)
        canvas.configure(scrollregion=(0, 0, width, height), width=inner.winfo_reqwidth())

    def wheel(event):
        # lists, text boxes and drop-downs keep their own wheel behaviour
        w = event.widget
        if not isinstance(w, tk.Misc) or w.winfo_class() in ("Treeview", "Text", "TCombobox", "TSpinbox"):
            return
        if str(w).startswith(f"{page}.") and inner.winfo_reqheight() > canvas.winfo_height():
            canvas.yview_scroll(-1 if event.num == 4 or event.delta > 0 else 1, "units")

    canvas.bind("<Configure>", fit)
    inner.bind("<Configure>", fit)
    for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        canvas.bind_all(seq, wheel, add="+")
    canvas.configure(yscrollincrement=24)

    def watch(last=None):
        # text that grows does not resize the fixed-size page, so no <Configure> arrives for it
        need = (inner.winfo_reqwidth(), inner.winfo_reqheight())
        if need != last:
            fit()
        page.after(300, watch, need)

    watch()
    return inner
