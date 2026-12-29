"""A flat horizontal slider drawn on a canvas; takes the arguments of tk.Scale that the application uses."""

import tkinter as tk

from .dpi import px
from .theme import BG, INK, LINE, SELECT, SURFACE

PAD, VALUE_W, R = 9, 46, 7  # margin, space for the number, knob radius


class Slider(tk.Canvas):
    def __init__(self, parent, from_, to, variable, command, resolution=1):
        super().__init__(parent, width=px(parent, 200), height=px(parent, 26), background=BG, highlightthickness=0, takefocus=1,
                         cursor="hand2")
        self.pad, self.value_w, self.r = px(self, PAD), px(self, VALUE_W), px(self, R)
        self.lo, self.hi, self.res = from_, to, resolution
        self.var, self.command = variable, command
        text = f"{resolution:g}"
        self.digits = len(text.split(".")[1]) if "." in text else 0
        self._last = variable.get()
        self._focused = False
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<Button-1>", lambda e: (self.focus_set(), self._drag(e)))
        self.bind("<B1-Motion>", self._drag)
        self.bind("<Left>", lambda e: self._set(self.var.get() - self.res))
        self.bind("<Right>", lambda e: self._set(self.var.get() + self.res))
        self.bind("<FocusIn>", lambda e: self._focus(True))
        self.bind("<FocusOut>", lambda e: self._focus(False))
        variable.trace_add("write", lambda *_: self._changed())

    def _focus(self, focused):
        self._focused = focused
        self._draw()

    def _end(self):
        return max(self.winfo_width() - self.value_w - self.pad, self.pad + 1)

    def _drag(self, event):
        fraction = (event.x - self.pad) / (self._end() - self.pad)
        self._set(self.lo + fraction * (self.hi - self.lo))

    def _set(self, value):
        value = self.lo + round((value - self.lo) / self.res) * self.res
        value = round(min(max(value, self.lo), self.hi), self.digits)
        if value != self.var.get():
            self.var.set(int(value) if isinstance(self.var, tk.IntVar) else value)

    def _changed(self):
        # like tk.Scale, the command runs for changes made by code as well as by the mouse
        if not self.winfo_exists() or self.var.get() == self._last:
            return
        self._last = self.var.get()
        self._draw()
        self.after_idle(self.command)

    def _draw(self):
        self.delete("all")
        y, end, value = px(self, 13), self._end(), self.var.get()
        fraction = min(max((value - self.lo) / (self.hi - self.lo), 0.0), 1.0)
        x = self.pad + fraction * (end - self.pad)
        self.create_line(self.pad, y, end, y, width=px(self, 4), capstyle="round", fill=LINE)
        self.create_line(self.pad, y, x, y, width=px(self, 4), capstyle="round", fill=SELECT)
        ring = 2 if self._focused else 1
        self.create_oval(x - self.r, y - self.r, x + self.r, y + self.r, fill=SURFACE, outline=SELECT, width=ring)
        self.create_text(self.winfo_width() - 2, y, anchor="e", text=f"{value:.{self.digits}f}", fill=INK,
                         font="TkDefaultFont")
