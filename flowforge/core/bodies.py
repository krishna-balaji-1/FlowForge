"""The closed bodies of a scene as the application uses them: outline, circulation, lift, angle of attack and
trailing edge.  Panel bodies and Joukowski airfoils both bring their own outline.
"""

import cmath
import math

import numpy as np
from matplotlib.path import Path

from .cache import BODIES_CACHE, cache_put
from .elements import net_uniform
from .joukowski import jou_outline, jou_setup, joukowski_flow
from .mathutil import poly_props
from .panels import solve_panels


def analytic_bodies(elements):
    """All panel and Joukowski bodies of a scene, each with its outline and what the analysis needs:
    dict(i, kind, poly (N, 2), area, chord, axis (complex), le (complex), has_te, te, gamma (circulation),
    U, alpha (deg), mid (N, 2) surface points, vm (N, 2) velocity there, ref (complex))."""
    key = tuple(e.key for e in elements)
    hit = BODIES_CACHE.get(key)
    if hit is not None:
        return hit
    ux, uy = net_uniform(elements)
    U = math.hypot(ux, uy)
    chi = math.atan2(uy, ux) if U > 0 else 0.0
    out = []
    sol = solve_panels(elements) if any(e.kind == "panel" for e in elements) else None
    if sol:
        for b in sol["bodies"]:
            g = b["geo"]
            z = b["z"]
            vm = b["vt"][:, None] * np.column_stack([b["t"].real, b["t"].imag])
            out.append(
                dict(
                    i=b["i"],
                    kind="panel",
                    poly=np.column_stack([z.real, z.imag]),
                    area=g["area"],
                    chord=g["chord"],
                    axis=g["axis"],
                    le=g["le"],
                    has_te=g["te"] is not None,
                    te=g["te"],
                    gamma=b["Gamma"],
                    U=U,
                    mid=np.column_stack([b["zc"].real, b["zc"].imag]),
                    vm=vm,
                    ref=b["ref"],
                    kutta=g["kutta"],
                    imaged=b["pbi"] is not None,
                )
            )
    for i, e in enumerate(elements):
        if e.kind != "joukowski":
            continue
        p = jou_setup(e)
        z = jou_outline(e)
        P = np.column_stack([z.real, z.imag])
        A, cen = poly_props(P)
        # exact surface velocity at the mid-angles between outline vertices (the trailing edge itself is singular)
        s = p["s"]
        sm = 0.5 * (s[:-1] + s[1:])
        zeta = p["zeta0"] + p["a"] * np.exp(1j * sm)
        zb = zeta + p["c"] ** 2 / zeta
        zm = complex(e.x, e.y) + (zb - p["zmid"]) * cmath.exp(-1j * p["theta_c"]) * cmath.exp(
            1j * math.radians(e.angle)
        )
        _, _, w_tot, _, _, G = joukowski_flow(e, zm, ux, uy)
        V = np.conj(w_tot)
        axis = cmath.exp(1j * math.radians(e.angle))
        out.append(
            dict(
                i=i,
                kind="joukowski",
                poly=P,
                area=A,
                chord=p["chord"],
                axis=axis,
                le=complex(e.x, e.y) - 0.5 * p["chord"] * axis,
                has_te=True,
                te=0,
                gamma=G,
                U=U,
                mid=np.column_stack([zm.real, zm.imag]),
                vm=np.column_stack([V.real, V.imag]),
                ref=complex(cen[0], cen[1]),
                kutta=bool(e.kutta),
                imaged=False,
            )
        )
    out.sort(key=lambda b: b["i"])
    for b in out:
        ang = math.degrees(chi - cmath.phase(b["axis"]))
        b["alpha"] = (ang + 180.0) % 360.0 - 180.0
        b["cl_kj"] = -2.0 * b["gamma"] / (U * b["chord"]) if U > 1e-12 else float("nan")
    return cache_put(BODIES_CACHE, key, out)


def analytic_mask(bodies, X, Y):
    """True where (X, Y) is inside one of the analytic bodies (panel / Joukowski outlines)."""
    m = np.zeros(X.shape, dtype=bool)
    if bodies:
        pts = np.column_stack([X.ravel(), Y.ravel()])
        for b in bodies:
            m |= Path(b["poly"]).contains_points(pts).reshape(X.shape)
    return m


def near_body(bodies, x, y, span):
    """True if (x, y) is inside or within 2 % of the view of an analytic body's outline."""
    for b in bodies:
        P = b["poly"]
        if Path(P).contains_point((x, y)) or float(np.min(np.hypot(P[:, 0] - x, P[:, 1] - y))) < 0.02 * span:
            return True
    return False
