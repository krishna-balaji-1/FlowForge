"""The Tk / matplotlib application.

:class:`~flowforge.gui.app.FlowForgeApp` is assembled from the mixins in
:mod:`flowforge.gui.mixins` (one per concern); the drawing code is in
:mod:`flowforge.gui.rendering`, the physics in :mod:`flowforge.core`.

The application itself needs tkinter; it is imported on first use so that the drawing helpers can be used without it.
"""

__all__ = ["FlowForgeApp", "main"]


def __getattr__(name):
    if name in __all__:
        from . import app

        return getattr(app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
