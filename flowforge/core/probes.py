"""Probes: point read-out (velocity, Cp, pressure) and loop integrals of flux and circulation."""

import math
from dataclasses import dataclass

import numpy as np
from matplotlib.path import Path

from .bodies import analytic_bodies
from .compressibility import local_mach, pg_factor
from .elements import net_uniform
from .flow import evaluate
from .images import IMAGED_KINDS, image_elements, wall_mirror, wall_of, wall_side
from .masks import wedge_mask
from .mathutil import TWO_PI, poly_props


@dataclass
class Probe:
    kind: str  # "point", "circle" or "polygon"
    x: float = 0.0  # point / centre of a circle
    y: float = 0.0
    r: float = 0.0  # radius of a circle
    pts: tuple = ()  # polygon corners (x0, y0, x1, y1, ...)
    name: str = ""

    def outline(self):
        """(N, 2) vertices of a loop probe."""
        if self.kind == "circle":
            th = np.linspace(0.0, TWO_PI, 361)[:-1]
            return np.column_stack([self.x + self.r * np.cos(th), self.y + self.r * np.sin(th)])
        return np.array(self.pts, float).reshape(-1, 2)

    def anchor(self):
        """Where its label is drawn."""
        if self.kind == "point":
            return self.x, self.y
        if self.kind == "circle":
            return self.x, self.y + self.r
        P = self.outline()
        k = int(np.argmax(P[:, 1]))
        return float(P[k, 0]), float(P[k, 1])


def probe_point(elements, x, y, mach=0.0, rho=1.225, p_inf=101325.0, bodies=()):
    """Velocity, pressure coefficient and pressure at (x, y).

    Bernoulli:  p + rho V^2 / 2 = p_inf + rho U_inf^2 / 2   ->   Cp0 = 1 - (V / U_inf)^2.
    With a Mach number the Prandtl-Glauert rule gives Cp = Cp0 / beta and p = p_inf + Cp q_inf,
    q_inf = rho U_inf^2 / 2.  Without a free stream p_inf is taken as the stagnation pressure.
    `bodies` = matplotlib Paths of closed bodies (only used to say whether the point is inside one)."""
    X, Y = np.array([float(x)]), np.array([float(y)])
    psi, _phi, u, v = evaluate(elements, X, Y)
    u, v, psi = float(u[0]), float(v[0]), float(psi[0])
    sp = math.hypot(u, v)
    ux, uy = net_uniform(elements)
    U = math.hypot(ux, uy)
    out = dict(
        x=float(x),
        y=float(y),
        u=u,
        v=v,
        speed=sp,
        angle=math.degrees(math.atan2(v, u)),
        psi=psi,
        U=U,
        mach=mach,
        note="",
    )
    w = wall_of(elements)
    if not (math.isfinite(u) and math.isfinite(v)):
        out["note"] = "singular point"
    elif w is not None and wall_side(w, x, y) < 0.0:
        out["note"] = "behind the wall / outside the wedge: an image of the fluid side"
    elif any(b.contains_point((x, y)) for b in bodies):
        out["note"] = "inside a body: not fluid"
    elif bool(wedge_mask(elements, X, Y, 0.0)[0]):
        out["note"] = "inside the solid wall of a corner flow"
    if U > 1e-9 and math.isfinite(sp):
        f = pg_factor(mach)
        cp0 = 1.0 - (sp / U) ** 2
        q = 0.5 * rho * U * U
        out.update(cp0=cp0, cp=f * cp0, q=q, dp=f * cp0 * q, p=p_inf + f * cp0 * q, ref="free stream")
        if mach > 0.0:
            out["mloc"] = float(local_mach(f * cp0, mach))
    elif math.isfinite(sp):
        out.update(cp0=None, cp=None, q=None, dp=-0.5 * rho * sp * sp, p=p_inf - 0.5 * rho * sp * sp, ref="stagnation")
    return out


_GL_X, _GL_W = np.polynomial.legendre.leggauss(4)
_GL_X, _GL_W = 0.5 * (_GL_X + 1.0), 0.5 * _GL_W  # 4-point Gauss-Legendre on [0, 1]


def _min_distance(Z, S, chunk=1500):
    """For every point of Z (complex, 1-D) the distance to the nearest point of S (complex, 1-D)."""
    out = np.empty(len(Z))
    for i in range(0, len(Z), chunk):
        out[i : i + chunk] = np.abs(Z[i : i + chunk, None] - S[None, :]).min(axis=1)
    return out


def loop_integrals(elements, P, max_pieces=40000):
    """Circulation and net outward flux of the flow through a closed loop.

        Gamma = closed integral of V . dl      (counter-clockwise positive)
        Q     = closed integral of V . n dl    (n = outward normal; sources inside count positive)

    P (N, 2) = corners of the loop (re-ordered counter-clockwise).  Every edge is cut into pieces that are
    integrated with 4-point Gauss-Legendre; pieces are halved until each is short compared with its distance
    to the nearest singular element or body vertex, so loops may pass close to them.

    Also returns what the loop should find: the sum of the sources and sinks (m) and of the circulation (vortices
    and bodies) completely inside it.  Doublets and closed bodies carry no net flux; a doublet has no circulation."""
    P = np.asarray(P, float).reshape(-1, 2)
    if len(P) > 1 and math.hypot(*(P[0] - P[-1])) < 1e-12:
        P = P[:-1]
    if len(P) < 3:
        return None
    area = poly_props(P)[0]
    if abs(area) < 1e-14:
        return None
    if area < 0.0:
        P = P[::-1]
    z = P[:, 0] + 1j * P[:, 1]
    zn = np.roll(z, -1)
    h0 = float(np.abs(zn - z).sum()) / 240.0
    A, B = [], []
    for k in range(len(z)):
        m = max(2, int(math.ceil(abs(zn[k] - z[k]) / h0)))
        t = np.linspace(0.0, 1.0, m + 1)
        A.append(z[k] + (zn[k] - z[k]) * t[:-1])
        B.append(z[k] + (zn[k] - z[k]) * t[1:])
    a, b = np.concatenate(A), np.concatenate(B)

    sing = [
        complex(e.x, e.y)
        for e in list(elements) + image_elements(elements)
        if e.is_singular and e.kind not in ("panel", "joukowski")
    ]
    abod = analytic_bodies(elements)
    wl = wall_of(elements)
    for bd in abod:
        sing += list(bd["poly"][:, 0] + 1j * bd["poly"][:, 1])
        if wl is not None and bd["imaged"]:
            xm, ym = wall_mirror(wl, bd["poly"][:, 0], bd["poly"][:, 1])
            sing += list(xm + 1j * ym)
    flags = []
    if sing:
        S = np.array(sing, complex)
        for _ in range(12):
            mid = 0.5 * (a + b)
            L = np.abs(b - a)
            d = _min_distance(mid, S)
            split = L > 0.5 * d
            if not split.any():
                break
            if len(a) + int(split.sum()) > max_pieces:
                flags.append("the loop runs so close to a singular point that it could not be resolved")
                break
            m_ = 0.5 * (a + b)
            a, b = (np.concatenate([a[~split], a[split], m_[split]]), np.concatenate([b[~split], m_[split], b[split]]))
        if _min_distance(0.5 * (a + b), S).min() < 1e-9:
            flags.append("the loop passes through a singular point")

    tg = ((b - a) / np.abs(b - a))[:, None]
    zg = a[:, None] + (b - a)[:, None] * _GL_X[None, :]
    wg = np.abs(b - a)[:, None] * _GL_W[None, :]
    _, _, u, v = evaluate(elements, zg.real.ravel(), zg.imag.ravel())
    Vc = (u + 1j * v).reshape(zg.shape)
    if not np.isfinite(Vc).all():
        flags.append("the velocity is not finite somewhere on the loop")
        Vc = np.where(np.isfinite(Vc), Vc, 0.0)
    gamma = float(np.sum(wg * (Vc * np.conj(tg)).real))
    flux = float(np.sum(wg * (Vc * np.conj(-1j * tg)).real))

    # ---- what should be inside
    path = Path(P)
    m_in = g_in = 0.0
    n_src = n_vor = n_dbl = n_body = 0
    body_paths = [Path(bd["poly"]) for bd in abod]
    for e in elements:
        if e.kind not in IMAGED_KINDS or not path.contains_point((e.x, e.y)):
            continue
        if any(bp.contains_point((e.x, e.y)) for bp in body_paths):
            continue  # swallowed by a solid body
        if e.kind in ("source", "sink"):
            m_in += e.signed
            n_src += 1
        elif e.kind == "vortex":
            g_in += e.strength
            n_vor += 1
        else:
            n_dbl += 1
    tol = 1e-4
    for bd in abod:
        inside = path.contains_points(bd["poly"])
        if inside.all():
            g_in += bd["gamma"]
            n_body += 1
            if bd["kind"] == "panel":  # collocation panels close only to ~0.1 % of U c
                tol = max(tol, 4e-3 * max(1.0, bd["U"] * bd["chord"]))
        elif inside.any():
            flags.append("the loop cuts through a body: the result is not meaningful")
        elif Path(bd["poly"]).contains_point(tuple(P[0])):
            flags.append("the loop lies inside a body")
    if any(e.kind == "corner" for e in elements):
        flags.append("corner / power-law flows are not counted")
    if wl is not None and (wall_side(wl, P[:, 0], P[:, 1]) < -1e-9).any():
        flags.append("the loop reaches behind the wall (outside the fluid)")
    return dict(
        gamma=gamma,
        flux=flux,
        exp_gamma=g_in,
        exp_flux=m_in,
        area=abs(area),
        pieces=len(a),
        n_src=n_src,
        n_vortex=n_vor,
        n_doublet=n_dbl,
        n_body=n_body,
        flags=flags,
        tol=tol,
    )


def format_probe(p, res, mach=0.0):
    """Multi-line text of one probe result (point probe: dict of probe_point; loop probe: dict of loop_integrals)."""
    if res is None:
        return f"{p.name}: no result"
    if p.kind == "point":
        L = [f"Point probe {p.name} at ({res['x']:.4f}, {res['y']:.4f})"]
        if res["note"]:
            L.append(f"  note: {res['note']}")
        L.append(f"  u = {res['u']:+.5f}   v = {res['v']:+.5f}")
        L.append(f"  |V| = {res['speed']:.5f}   direction = {res['angle']:+.2f}°   ψ = {res['psi']:+.5f}")
        if res.get("cp") is not None:
            if mach > 0.0:
                L.append(f"  Cp = {res['cp']:+.5f}   (Prandtl–Glauert, M∞ = {mach:.2f};")
                L.append(f"       incompressible Cp = {res['cp0']:+.5f})")
                m = res.get("mloc")
                if m is not None and math.isfinite(m):
                    L.append(f"  local Mach number = {m:.3f}" + ("   SUPERSONIC" if m >= 1.0 else ""))
            else:
                L.append(f"  Cp = 1 − (V/U∞)² = {res['cp']:+.5f}")
            L.append(f"  p = {res['p']:.2f}   (p − p∞ = {res['dp']:+.3f},  q∞ = {res['q']:.4g})")
        elif res.get("p") is not None:
            L.append("  no free stream: Cp is not defined; Bernoulli with p∞ = stagnation pressure")
            L.append(f"  p = {res['p']:.2f}   (p − p₀ = {res['dp']:+.3f})")
        return "\n".join(L)
    if p.kind == "circle":
        head = f"Circle loop {p.name}: centre ({p.x:.3f}, {p.y:.3f}), radius {p.r:.3f}"
    else:
        head = f"Polygon loop {p.name}: {len(p.pts) // 2} corners"
    L = [head + "  (counter-clockwise)"]

    def line(label, got, exp, what):
        got, exp = (0.0 if abs(got) < 5e-6 else got), (0.0 if abs(exp) < 5e-6 else exp)  # no "-0.00000"
        ok = abs(got - exp) <= res["tol"] * max(1.0, abs(exp)) + 1e-6
        return f"  {label} = {got:+.5f}    inside: {what} = {exp:+.5f}   " + (
            "✓" if ok else f"✗ (Δ = {got - exp:+.2e})"
        )

    L.append(line("circulation Γ = ∮V·dl ", res["gamma"], res["exp_gamma"], "Σ vortices + bodies"))
    L.append(line("net flux    Q = ∮V·n dl", res["flux"], res["exp_flux"], "Σ sources − sinks   "))
    inside = []
    for k, w_ in (("n_src", "source/sink"), ("n_vortex", "vortex"), ("n_doublet", "doublet"), ("n_body", "body")):
        if res[k]:
            inside.append(f"{res[k]} {w_}")
    L.append("  encloses: " + (", ".join(inside) if inside else "nothing") + f"   ({res['pieces']} integration pieces)")
    if res["tol"] > 1e-3:
        L.append("  (a panel body closes only to about 0.1 % of U·c: that is the panel method's own error)")
    for f in res["flags"]:
        L.append("  ! " + f)
    return "\n".join(L)
