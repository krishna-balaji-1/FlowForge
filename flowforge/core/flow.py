"""The velocity field of a whole scene: stream function, potential and velocity on a grid, and a fast scalar version."""

import math

import numpy as np

from .images import image_elements
from .joukowski import joukowski_flow
from .mathutil import TWO_PI
from .panels import panel_body_eval, solve_panels
from .singularities import evaluate_singularities


def evaluate(elements, X, Y):
    """Return stream function, potential and velocity components on a grid.

    The point elements (see :func:`~flowforge.core.singularities.evaluate_singularities`) plus the disturbance
    of the panel bodies, which bring their own outline: the free stream comes from the uniform elements and values
    inside a body are meaningless.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    psi, phi, u, v = evaluate_singularities(elements, X, Y)
    if any(e.kind == "panel" for e in elements):
        sol = solve_panels(elements)
        if sol:
            Xf, Yf = X.ravel(), Y.ravel()
            for b in sol["bodies"]:
                parts = [(b["pb"], b["ref"])]
                if b["pbi"] is not None:  # the body's image behind the wall
                    parts.append((b["pbi"], b["refi"]))
                for pb_, ref_ in parts:
                    p_, f_, u_, v_ = panel_body_eval(pb_, Xf, Yf, ref_)
                    psi += p_.reshape(X.shape)
                    phi += f_.reshape(X.shape)
                    u += u_.reshape(X.shape)
                    v += v_.reshape(X.shape)
    return psi, phi, u, v


def _wrap(a):
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % TWO_PI - math.pi


def make_scalar_velocity(elements):
    """Fast pure-python velocity function (x, y) -> (u, v) for streamline tracing."""
    ux = uy = 0.0
    radial, swirl, dbl, corner = [], [], [], []
    for e in list(elements) + image_elements(elements):
        if e.kind == "uniform":
            a = math.radians(e.angle)
            ux += e.strength * math.cos(a)
            uy += e.strength * math.sin(a)
        elif e.kind in ("source", "sink"):
            radial.append((e.x, e.y, e.signed / TWO_PI))
        elif e.kind == "vortex":
            swirl.append((e.x, e.y, e.strength / TWO_PI))
        elif e.kind == "doublet":
            a = math.radians(e.angle)
            dbl.append((e.x, e.y, e.strength, math.cos(a), math.sin(a)))
        elif e.kind == "corner":
            corner.append((e.x, e.y, e.strength, e.n, math.radians(e.angle)))

    jous = [e for e in elements if e.kind == "joukowski" and math.hypot(ux, uy) > 0]
    psol = solve_panels(elements) if any(e.kind == "panel" for e in elements) else None
    pbs = psol["bodies"] if psol else []

    def vel(x, y):
        u, v = ux, uy
        for x0, y0, k in radial:
            dx, dy = x - x0, y - y0
            r2 = dx * dx + dy * dy
            if r2 < 1e-18:
                return 1e9, 1e9
            u += k * dx / r2
            v += k * dy / r2
        for x0, y0, k in swirl:
            dx, dy = x - x0, y - y0
            r2 = dx * dx + dy * dy
            if r2 < 1e-18:
                return 1e9, 1e9
            u -= k * dy / r2
            v += k * dx / r2
        for x0, y0, lam, c, s in dbl:
            dx, dy = x - x0, y - y0
            r2 = dx * dx + dy * dy
            if r2 < 1e-12:
                return 1e9, 1e9
            xp = dx * c + dy * s
            yp = -dx * s + dy * c
            r4 = r2 * r2
            up = lam * (yp * yp - xp * xp) / r4
            vp = -2.0 * lam * xp * yp / r4
            u += up * c - vp * s
            v += up * s + vp * c
        for x0, y0, A, n, a in corner:
            dx, dy = x - x0, y - y0
            r2 = dx * dx + dy * dy
            if r2 < 1e-18:
                if n < 1.0:
                    return 1e9, 1e9
                continue
            W = math.pi / n
            th = _wrap(math.atan2(dy, dx) - a - 0.5 * W) + 0.5 * W
            k = n * A * r2 ** (0.5 * (n - 1.0))
            up = k * math.cos((n - 1.0) * th)
            vp = -k * math.sin((n - 1.0) * th)
            c, s = math.cos(a), math.sin(a)
            u += up * c - vp * s
            v += up * s + vp * c
        if jous or pbs:
            zq = np.array([complex(x, y)])
            for e in jous:
                wd = joukowski_flow(e, zq, ux, uy)[1][0]
                u += wd.real
                v -= wd.imag
            for b in pbs:
                for pb_, ref_ in ((b["pb"], b["ref"]), (b["pbi"], b["refi"])):
                    if pb_ is None:
                        continue
                    _, _, du, dv = panel_body_eval(pb_, zq.real, zq.imag, ref_, potentials=False)
                    u += float(du[0])
                    v += float(dv[0])
            if not (math.isfinite(u) and math.isfinite(v)):
                return 1e9, 1e9
        return u, v

    return vel
