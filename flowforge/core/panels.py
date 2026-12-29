"""Hess-Smith source-panel method with the Kutta condition, including the image panels of a wall.

Constant-strength source panels satisfy 'no flow through the wall' at every panel mid-point; one constant vortex
strength per body carries the circulation, and the Kutta condition (equal and opposite tangential speeds on the two
panels at the trailing edge) closes the system.  Everything else in the scene (other uniform streams, sources,
vortices, other panel bodies) is part of the boundary condition, so bodies interact.
"""

import numpy as np

from .cache import SOLUTION_CACHE, cache_put
from .geometry import body_geometry
from .images import wall_mirror, wall_of, wall_side
from .mathutil import TWO_PI
from .singularities import evaluate_singularities


def panel_body_make(z, te, sigma, gamma_b):
    """Pre-compute the coefficients for evaluating the field of one closed panel body.

    Panels are re-ordered so that the last one starts at the trailing-edge vertex (or vertex 0); the
    complex potential is then a sum of S_j = ln((z - z_j)/(z - z_j+1)) terms, which are single valued
    outside the body (a plain sum of vertex logarithms would not be)."""
    N = len(z)
    k0 = ((te + 1) % N) if te is not None else 0
    order = (np.arange(N) + k0) % N
    zo = z[order]
    zz = np.concatenate([zo, zo[:1]])
    seg = zz[1:] - zz[:-1]
    ln = np.abs(seg)
    tt = seg / ln
    s = sigma[order] - 1j * gamma_b  # source plus (-i) x vortex strength, per panel
    a = s * np.conj(tt)
    q = s * ln
    Q = np.cumsum(q)
    Qm = Q.copy()
    Qm[-1] = 0.0
    beta = Qm - a * zz[1:]
    return dict(
        xx=zz.real.copy(),
        yy=zz.imag.copy(),
        C=np.column_stack([a.real, a.imag, beta.real, beta.imag]),
        QN=complex(Q[-1]),
        zN=complex(zo[-1]),
        gamma_b=float(gamma_b),
    )


def panel_body_eval(pb, X, Y, zref, potentials=True):
    """Field of a panel body at points (X, Y) (1-D arrays): returns (psi, phi, u, v)."""
    P = len(X)
    N = len(pb["xx"]) - 1
    psi = np.zeros(P)
    phi = np.zeros(P)
    u = np.zeros(P)
    v = np.zeros(P)
    rows = max(64, 1_500_000 // (N + 1))
    C = pb["C"]
    with np.errstate(all="ignore"):
        for i0 in range(0, P, rows):
            sl = slice(i0, min(P, i0 + rows))
            xs, ys = X[sl], Y[sl]
            dr = xs[:, None] - pb["xx"][None, :]
            di = ys[:, None] - pb["yy"][None, :]
            lr = 0.5 * np.log(dr * dr + di * di)
            ang = np.arctan2(
                di[:, :-1] * dr[:, 1:] - dr[:, :-1] * di[:, 1:], dr[:, :-1] * dr[:, 1:] + di[:, :-1] * di[:, 1:]
            )
            Rs = (lr[:, :-1] - lr[:, 1:]) @ C
            Ra = ang @ C
            wr = (Rs[:, 0] - Ra[:, 1]) / TWO_PI  # w = u - i v = sum a_j S_j / 2 pi
            wi = (Rs[:, 1] + Ra[:, 0]) / TWO_PI
            u[sl], v[sl] = wr, -wi
            if potentials:
                z = xs + 1j * ys
                w = wr + 1j * wi
                beta_sum = ((Rs[:, 2] - Ra[:, 3]) + 1j * (Rs[:, 3] + Ra[:, 2])) / TWO_PI
                W = z * w + beta_sum
                if abs(pb["QN"]) > 0:
                    zr = z - zref
                    W = W + pb["QN"] * (np.log(zr) + np.log((z - pb["zN"]) / zr)) / TWO_PI
                psi[sl], phi[sl] = W.imag, W.real
    return psi, phi, u, v


def solve_panels(elements):
    """Solve all panel bodies of a scene together (Hess-Smith).  Returns None if there are none, else
    dict(bodies=[dict(i, geo, z, sigma, gamma, Gamma, vt, zc, t, pb, ref)]) -- cached."""
    key = tuple(e.key for e in elements)
    sol = SOLUTION_CACHE.get(key)
    if sol is not None:
        return sol
    ids = [i for i, e in enumerate(elements) if e.kind == "panel"]
    geos, keep = [], []
    for i in ids:
        g = body_geometry(elements[i])
        if g is not None:
            geos.append(g)
            keep.append(i)
    if not geos:
        return None
    ext = [e for e in elements if e.kind != "panel"]  # (incl. the wall: evaluate() adds the images)
    wall = wall_of(elements)
    zs = [g["z"] for g in geos]
    # every panel body gets an image behind the wall: same source strengths, reversed vortex strength.  This
    # only works while all bodies lie completely on the fluid side; otherwise the images are left out.
    imaged = wall is not None and wall[4] == 1 and min(float(wall_side(wall, z.real, z.imag).min()) for z in zs) > 1e-9
    offs = np.concatenate([[0], np.cumsum([len(z) for z in zs])])
    Z1 = np.concatenate(zs)
    Z2 = np.concatenate([np.roll(z, -1) for z in zs])
    M, B = len(Z1), len(geos)
    seg = Z2 - Z1
    ln = np.abs(seg)
    t = seg / ln
    zc = 0.5 * (Z1 + Z2)
    nrm = -1j * t  # outward normal (outline is counter-clockwise)
    with np.errstate(all="ignore"):
        S = np.log((zc[:, None] - Z1[None, :]) / (zc[:, None] - Z2[None, :]))
    w = np.conj(t)[None, :] * S / TWO_PI  # u - i v at control point i from a unit source panel j
    wn, wt = w * nrm[:, None], w * t[:, None]
    An, At, Bn, Bt = wn.real.copy(), wt.real.copy(), wn.imag.copy(), wt.imag.copy()
    di = np.arange(M)
    An[di, di], At[di, di], Bn[di, di], Bt[di, di] = 0.5, 0.0, 0.0, 0.5  # self-induced, exterior side
    if imaged:  # influence of the mirror-image panels (strengths s* = sigma + i gamma)
        xi1, yi1 = wall_mirror(wall, Z1.real, Z1.imag)
        xi2, yi2 = wall_mirror(wall, Z2.real, Z2.imag)
        Z1i, Z2i = xi1 + 1j * yi1, xi2 + 1j * yi2
        ti = (Z2i - Z1i) / np.abs(Z2i - Z1i)
        with np.errstate(all="ignore"):
            Si = np.log((zc[:, None] - Z1i[None, :]) / (zc[:, None] - Z2i[None, :]))
        wi = np.conj(ti)[None, :] * Si / TWO_PI
        wni, wti = wi * nrm[:, None], wi * t[:, None]
        An += wni.real
        At += wti.real
        Bn -= wni.imag
        Bt -= wti.imag
    body_of = np.repeat(np.arange(B), np.diff(offs))
    Pm = np.zeros((M, B))
    Pm[di, body_of] = 1.0
    BnB, BtB = Bn @ Pm, Bt @ Pm
    ue, ve = evaluate_singularities(ext, zc.real, zc.imag)[2:]
    ue, ve = np.nan_to_num(ue), np.nan_to_num(ve)
    Ven = ue * nrm.real + ve * nrm.imag
    Vet = ue * t.real + ve * t.imag
    A = np.zeros((M + B, M + B))
    rhs = np.zeros(M + B)
    A[:M, :M], A[:M, M:], rhs[:M] = An, BnB, -Ven
    for b, g in enumerate(geos):
        r = M + b
        if g["kutta"]:  # V_t(last panel) + V_t(first panel) = 0 at the TE
            nb = offs[b + 1] - offs[b]
            p, q = offs[b] + (g["te"] - 1) % nb, offs[b] + g["te"]
            A[r, :M] = At[p] + At[q]
            A[r, M:] = BtB[p] + BtB[q]
            rhs[r] = -(Vet[p] + Vet[q])
        else:
            A[r, r] = 1.0
    try:
        x = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        x = np.linalg.lstsq(A, rhs, rcond=None)[0]
    sigma, gam = x[:M], x[M:]
    vt = Vet + At @ sigma + BtB @ gam  # tangential speed on the outside of every panel
    bodies = []
    for b, (i, g) in enumerate(zip(keep, geos)):
        sl = slice(offs[b], offs[b + 1])
        pb = panel_body_make(g["z"], g["te"], sigma[sl], gam[b])
        pbi = refi = None
        if imaged:
            xm, ym = wall_mirror(wall, g["z"].real, g["z"].imag)
            pbi = panel_body_make(xm + 1j * ym, g["te"], sigma[sl], -gam[b])
            cx, cy = wall_mirror(wall, g["centroid"].real, g["centroid"].imag)
            refi = complex(cx, cy)
        bodies.append(
            dict(
                i=i,
                geo=g,
                z=g["z"],
                sigma=sigma[sl],
                gamma=float(gam[b]),
                Gamma=float(gam[b] * ln[sl].sum()),
                vt=vt[sl],
                zc=zc[sl],
                t=t[sl],
                pb=pb,
                ref=g["centroid"],
                pbi=pbi,
                refi=refi,
            )
        )
    return cache_put(SOLUTION_CACHE, key, dict(bodies=bodies, blocked=(wall is not None and not imaged)))
