"""Shared fixtures.  GUI tests need a display: run them under ``xvfb-run -a pytest`` on a headless machine;
without a display they are skipped."""

from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def pytest_configure(config):
    config.addinivalue_line("markers", "gui: needs a display (skipped when none is available)")


@pytest.fixture(scope="session")
def examples_dir():
    return EXAMPLES


@pytest.fixture
def app():
    """A fresh application window; destroyed after the test."""
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available (run the GUI tests under xvfb-run)")
    root.geometry("1300x900+0+0")
    from flowforge.gui.app import FlowForgeApp

    application = FlowForgeApp(root)
    root.update()
    try:
        yield application
    finally:
        # Pending Tk callbacks belong to this window, never to the next test.
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            root.tk.call("after", "cancel", timer)
        root.destroy()


class FakeEvent:
    """A matplotlib-style mouse event at data coordinates (x, y), for driving the app's handlers."""

    def __init__(self, app, x, y, button=1, dblclick=False):
        self.x, self.y = app.ax.transData.transform((x, y))
        self.xdata, self.ydata, self.inaxes = x, y, app.ax
        self.button, self.dblclick = button, dblclick


@pytest.fixture
def event():
    return FakeEvent
