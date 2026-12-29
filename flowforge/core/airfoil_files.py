"""Reading airfoil coordinate files (.dat, Selig and Lednicer format) and simple outline diagnostics.

The parser rescales any chord length, orientation and offset to chord 1, closes a slightly open trailing edge, thins
large files and rejects outlines that cross themselves or visit a point twice.
"""

import cmath
import math

import numpy as np

from .mathutil import poly_props


class AirfoilFileError(ValueError):
    """The coordinate file could not be understood."""


def _num_pair(line):
    """(x, y) if the line is two (or three) numbers, else None."""
    tok = line.replace(",", " ").replace(";", " ").split()
    if len(tok) not in (2, 3):
        return None
    try:
        v = [float(t) for t in tok]
    except ValueError:
        return None
    return (v[0], v[1]) if all(math.isfinite(a) for a in v) else None


def _airfoil_branches(P, n=401):
    """Upper and lower surface of an airfoil-like outline (chord roughly along x) on a cosine grid:
    (x, y_upper, y_lower, chord, theta) or None if the outline does not look like an airfoil."""
    P = np.asarray(P, float).reshape(-1, 2)
    N = len(P)
    if N < 8:
        return None
    x0, x1 = float(P[:, 0].min()), float(P[:, 0].max())
    c = x1 - x0
    i_le, i_te = int(np.argmin(P[:, 0])), int(np.argmax(P[:, 0]))
    if c <= 0 or i_le == i_te:
        return None

    def walk(step):
        idx = [i_le]
        while idx[-1] != i_te:
            idx.append((idx[-1] + step) % N)
            if len(idx) > N + 1:
                return None
        return P[idx]

    A, B = walk(1), walk(-1)
    if A is None or B is None:
        return None
    if A[:, 1].mean() < B[:, 1].mean():
        A, B = B, A  # A = upper surface
    th = np.linspace(0.0, math.pi, n)
    xs = x0 + c * 0.5 * (1.0 - np.cos(th))

    def branch(Q):
        Q = Q[np.argsort(Q[:, 0], kind="stable")]
        return np.interp(xs, Q[:, 0], Q[:, 1])

    return xs, branch(A), branch(B), c, th


def _sharpest_corner(P):
    """(index, interior angle in degrees) of the sharpest convex corner of the closed polygon P."""
    P = np.asarray(P, float)
    ccw = poly_props(P)[0] > 0
    Q = P if ccw else P[::-1]
    prev, nxt = Q - np.roll(Q, 1, axis=0), np.roll(Q, -1, axis=0) - Q
    turn = np.arctan2(prev[:, 0] * nxt[:, 1] - prev[:, 1] * nxt[:, 0], (prev * nxt).sum(axis=1))
    interior = np.where(turn > 0, math.pi - turn, np.inf)
    k = int(np.argmin(interior))
    return (k if ccw else len(P) - 1 - k), math.degrees(float(interior[k]))


def _revisited_point(P, tol=1e-5):
    """Position of the first point that the closed polygon P passes through twice (two vertices, not neighbours, closer
    than tol), or None."""
    P = np.asarray(P, float)
    n = len(P)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    gap = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    bad = (D < tol) & (np.minimum(gap, n - gap) > 1)
    if not bad.any():
        return None
    return P[int(np.argwhere(bad)[0][0])]


def _first_self_crossing(P):
    """Position of the first crossing between two non-adjacent edges of the closed polygon P, or None."""
    P = np.asarray(P, float)
    n = len(P)
    A, d = P, np.roll(P, -1, axis=0) - P
    for i in range(n - 2):
        js = np.arange(i + 2, n if i > 0 else n - 1)  # edges that neither touch edge i nor wrap around to it
        if not len(js):
            continue
        r, s, qp = d[i], d[js], A[js] - A[i]
        rxs = r[0] * s[:, 1] - r[1] * s[:, 0]
        with np.errstate(all="ignore"):
            t = (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / rxs
            u = (qp[:, 0] * r[1] - qp[:, 1] * r[0]) / rxs
        hit = (np.abs(rxs) > 1e-14) & (t > 1e-9) & (t < 1 - 1e-9) & (u > 1e-9) & (u < 1 - 1e-9)
        if hit.any():
            k = int(np.argmax(hit))
            return A[i] + t[k] * r
    return None


def _close_open_te(P, max_ext):
    """Close the open trailing edge of an outline whose first and last point are the two ends of a small base: the
    last edge of each surface is extended until the two lines meet (surface slopes are kept).  Returns
    (outline with the new trailing-edge vertex first, True); if they do not meet within max_ext, the mid-point of the
    base is used instead and the flag is False."""
    d1, d2 = P[0] - P[1], P[-1] - P[-2]
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) > 1e-9 * float(np.linalg.norm(d1) * np.linalg.norm(d2)):
        w = P[-1] - P[0]
        s = (w[0] * d2[1] - w[1] * d2[0]) / den
        t = (w[0] * d1[1] - w[1] * d1[0]) / den
        if s > 0 and t > 0 and s * float(np.linalg.norm(d1)) <= max_ext and t * float(np.linalg.norm(d2)) <= max_ext:
            return np.vstack([P[0] + s * d1, P[1:-1]]), True
    return np.vstack([0.5 * (P[0] + P[-1]), P[1:-1]]), False


def outline_props(P):
    """(thickness ratio, max camber ratio) of an airfoil-like outline, or None."""
    br = _airfoil_branches(P)
    if br is None:
        return None
    _, yu, yl, c, _ = br
    return float(np.max(yu - yl)) / c, float(np.max(np.abs(0.5 * (yu + yl)))) / c


def outline_alpha0(P):
    """Zero-lift angle (radians) from thin-airfoil theory applied to the mean camber line of an airfoil-like
    outline (chord along x); None if the outline is not airfoil-like."""
    br = _airfoil_branches(P)
    if br is None:
        return None
    xs, yu, yl, c, th = br
    if float(np.max(yu - yl)) > 0.6 * c:
        return None
    yc = 0.5 * (yu + yl) / c
    dyc = np.gradient(yc, (xs - xs[0]) / c)
    f = dyc * (np.cos(th) - 1.0)
    return float(-np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(th)) / math.pi)


def parse_airfoil_dat(text, max_points=400, max_gap=0.05):
    """Read airfoil coordinates in Selig or Lednicer format (or a bare list of x y pairs).

    Selig    : an optional name line, then x y pairs from the trailing edge over the upper surface to the leading edge
               and back along the lower surface to the trailing edge (either direction is accepted).
    Lednicer : a name line, a line with the two point counts, the upper surface from leading to trailing edge, then
               the lower surface from leading to trailing edge.

    Any chord length, orientation and offset is accepted.  The outline is cleaned (repeated points removed, an open
    trailing edge narrower than `max_gap` of the chord closed, files with more than `max_points` points thinned out),
    rotated so that the chord runs along +x, and scaled to chord 1 with the mid-chord at the origin.

    Returns dict(name, fmt, pts (N, 2), n, chord, gap, tc, camber, notes)."""
    raw_lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in raw_lines if ln]
    if not lines:
        raise AirfoilFileError("the file is empty")
    blocks, cur = [], []  # blank-line separated runs of numeric pairs
    for ln in raw_lines:
        p = _num_pair(ln) if ln else None
        if p is not None:
            cur.append(p)
        elif not ln and cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    name, body = "", lines
    if _num_pair(lines[0]) is None:
        name, body = lines[0].split(" (")[0].strip()[:40], lines[1:]
    pairs, skipped = [], 0
    for ln in body:
        p = _num_pair(ln)
        if p is None:
            skipped += 1
        else:
            pairs.append(p)
    if skipped > 3 or len(pairs) < 10:
        raise AirfoilFileError("this does not look like a list of x y coordinates (need at least 10 points)")
    notes = []
    a, b = pairs[0]
    if a >= 3 and b >= 3 and a == int(a) and b == int(b) and len(pairs) - 1 == int(a) + int(b):
        na = int(a)
        up, lo = np.array(pairs[1 : 1 + na], float), np.array(pairs[1 + na :], float)
        if math.hypot(*(up[0] - lo[0])) < 1e-6 * max(1.0, float(np.ptp(up[:, 0]))):
            lo = lo[1:]  # both surfaces start at the same leading-edge point
        P = np.vstack([up[::-1], lo])
        fmt = "Lednicer"
    elif (
        len(blocks) == 2
        and len(blocks[0]) >= 5
        and len(blocks[1]) >= 5
        and math.hypot(blocks[0][0][0] - blocks[1][0][0], blocks[0][0][1] - blocks[1][0][1])
        < 1e-3 * max(1e-12, max(abs(v) for p in blocks[0] for v in p))
    ):
        up, lo = np.array(blocks[0], float), np.array(blocks[1], float)  # Lednicer without the counts line
        P = np.vstack([up[::-1], lo[1:]])
        fmt = "Lednicer"
    else:
        P = np.array(pairs, float)
        fmt = "Selig"
    ext = float(max(np.ptp(P[:, 0]), np.ptp(P[:, 1])))
    if ext <= 0:
        raise AirfoilFileError("all points are the same")
    keep = [0]
    for i in range(1, len(P)):  # drop (nearly) repeated points: zero-length panels
        if math.hypot(*(P[i] - P[keep[-1]])) > 1e-6 * ext:
            keep.append(i)
    P = P[keep]
    if len(P) < 10:
        raise AirfoilFileError("fewer than 10 distinct points")
    gap = math.hypot(*(P[0] - P[-1]))
    if gap <= 1e-6 * ext:  # closed outline: first point repeated at the end
        P = P[:-1]
        te = P[0].copy()
        gap, merged = 0.0, True
    else:
        k_sharp, deg_sharp = _sharpest_corner(P)
        if deg_sharp < 80.0:  # a sharp trailing edge is there already; the gap
            te = P[k_sharp].copy()  # is just the closing panel -- leave it alone
            gap, merged = 0.0, True
        elif gap <= max_gap * ext:  # open trailing edge: close it
            P, by_lines = _close_open_te(P, 0.05 * ext)
            te = P[0].copy()
            merged = True
            notes.append(
                f"open trailing edge ({100 * gap / ext:.2f} % of the chord) closed by "
                + ("extending both surfaces until they meet" if by_lines else "joining it at the middle of its base")
            )
        else:
            te = 0.5 * (P[0] + P[-1])
            merged = False
    # Chord line.  A file whose own axes already run along the chord (every normalised Selig / Lednicer file: leading
    # edge near (0, 0), trailing edge near (1, 0)) keeps them.  Otherwise the chord goes from the trailing edge to the
    # point farthest from it, and the outline is rotated onto the x axis.
    le_x = P[int(np.argmin(P[:, 0]))]
    aligned = te[0] > le_x[0] and abs(math.atan2(te[1] - le_x[1], te[0] - le_x[0])) < math.radians(1.0)
    if aligned:
        le, chord, ang = le_x, float(te[0] - le_x[0]), 0.0
    else:
        le = P[int(np.argmax(np.hypot(P[:, 0] - te[0], P[:, 1] - te[1])))]
        chord = math.hypot(*(te - le))
        ang = math.atan2(te[1] - le[1], te[0] - le[0])
    if chord <= 0:
        raise AirfoilFileError("the outline has no extent")
    rel_gap = gap / chord if not merged else 0.0
    if not merged:
        notes.append(
            f"blunt trailing edge ({100 * rel_gap:.1f} % of the chord): no sharp corner, so no Kutta condition"
        )
    z = (P[:, 0] - le[0] + 1j * (P[:, 1] - (te[1] if aligned else le[1]))) * cmath.exp(-1j * ang) / chord
    Q = np.column_stack([z.real - 0.5, z.imag])
    if not aligned:
        notes.append(
            f"rotated by {-math.degrees(ang):+.1f}° so that the chord (trailing edge to farthest point) lies along x"
        )
    if len(Q) > max_points:
        idx = np.union1d(
            np.unique(np.round(np.linspace(0, len(Q) - 1, max_points)).astype(int)), [0, int(np.argmin(Q[:, 0]))]
        )
        notes.append(f"thinned from {len(Q)} to {len(idx)} points")
        Q = Q[idx]
    if abs(poly_props(Q)[0]) < 1e-9:
        raise AirfoilFileError("the outline encloses no area")
    X = _revisited_point(Q)
    if X is not None:
        raise AirfoilFileError(
            f"the outline passes through the same point twice (near x/c = {X[0] + 0.5:.3f}, "
            f"y/c = {X[1]:+.3f}): check the order of the points and any repeated leading-edge or "
            "trailing-edge line"
        )
    X = _first_self_crossing(Q)
    if X is not None:
        raise AirfoilFileError(
            f"the outline crosses itself (near x/c = {X[0] + 0.5:.3f}, y/c = {X[1]:+.3f}): the points are "
            "probably not in order along the contour (Selig: trailing edge → leading edge → "
            "trailing edge; Lednicer: upper then lower surface, both leading → trailing edge)"
        )
    props = outline_props(Q)
    return dict(
        name=name,
        fmt=fmt,
        pts=Q,
        n=len(Q),
        chord=chord,
        gap=rel_gap,
        tc=props[0] if props else None,
        camber=props[1] if props else None,
        notes=notes,
    )
