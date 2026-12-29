"""Text with a true subscript ∞ (Unicode has none, and Tk labels cannot lower a character)."""

import tkinter as tk
from tkinter import font

from .theme import BG, INK


def lower_infinities(text):
    """Draw every ∞ in a tk.Text smaller and below the line."""
    small = font.nametofont("TkDefaultFont").actual()
    text.tag_configure("sub", offset=-3, font=(small["family"], 8))
    start = "1.0"
    while start := text.search("∞", start, "end"):
        text.tag_add("sub", start)
        start = f"{start}+1c"


class SubLabel(tk.Text):
    """A read-only label. With wrap=True it follows its width and grows in height."""

    def __init__(self, parent, text="", textvariable=None, wrap=False, foreground=INK):
        super().__init__(parent, height=1, width=1 if wrap else len(text), wrap="word" if wrap else "none",
                         font="TkDefaultFont", background=BG, foreground=foreground, relief="flat",
                         borderwidth=0, highlightthickness=0, takefocus=0, cursor="arrow")
        self._text = ""
        self.bind("<Configure>", lambda e: self._fit())
        if textvariable is not None:
            textvariable.trace_add("write", lambda *_: self.config(text=textvariable.get()))
            text = textvariable.get()
        self.config(text=text)

    def config(self, **options):
        if "text" in options:
            self._text = options.pop("text")
            super().config(state="normal")
            self.delete("1.0", "end")
            self.insert("1.0", self._text)
            lower_infinities(self)
            super().config(state="disabled")
            self._fit()
        if options:
            super().config(**options)

    configure = config

    def cget(self, key):
        return self._text if key == "text" else super().cget(key)

    def _fit(self):
        lines = self.count("1.0", "end", "update", "displaylines")
        lines = lines[0] if isinstance(lines, tuple) else lines
        if lines and int(super().cget("height")) != lines:
            super().config(height=lines)
