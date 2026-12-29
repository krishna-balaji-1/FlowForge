"""Stagnation points, dividing streamlines and the closed bodies they enclose."""

import math

import numpy as np


def find_stagnation(vel, speed, X, Y, box, span, singulars):
    """Locate points where V = 0 (grid minima refined by Newton iteration)."""
    finite = np.isfinite(speed)
    if not finite.any():
        return []
    vscale = float(np.median(speed[finite]))
    if vscale <= 0 or np.ptp(speed[finite]) < 1e-9 * vscale:
        return []
    s = np.where(finite, speed, np.inf)
    c = s[1:-1, 1:-1]
    is_min = np.isfinite(c)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                is_min &= c <= s[1 + di : s.shape[0] - 1 + di, 1 + dj : s.shape[1] - 1 + dj]
    idx = np.argwhere(is_min)
    if idx.size == 0:
        return []
    vals = c[is_min]
    order = np.argsort(vals)[:30]
    x0, x1, y0, y1 = box
    found = []
    h = 1e-6 * span
    for k in order:
        i, j = idx[k][0] + 1, idx[k][1] + 1
        x, y = float(X[i, j]), float(Y[i, j])
        ok = False
        for _ in range(60):
            u, v = vel(x, y)
            if math.hypot(u, v) < 1e-9 * vscale:
                ok = True
                break
            u1, v1 = vel(x + h, y)
            u0, v0 = vel(x - h, y)
            u3, v3 = vel(x, y + h)
            u2, v2 = vel(x, y - h)
            a, b = (u1 - u0) / (2 * h), (u3 - u2) / (2 * h)
            cc, d = (v1 - v0) / (2 * h), (v3 - v2) / (2 * h)
            det = a * d - b * cc
            if abs(det) < 1e-12 * (vscale / span) ** 2:
                break
            dx = -(d * u - b * v) / det
            dy = -(-cc * u + a * v) / det
            n = math.hypot(dx, dy)
            if n > 0.2 * span:
                dx, dy = dx * 0.2 * span / n, dy * 0.2 * span / n
            x, y = x + dx, y + dy
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                break
        else:
            u, v = vel(x, y)
            ok = math.hypot(u, v) < 1e-5 * vscale
        if not ok or not (x0 <= x <= x1 and y0 <= y <= y1):
            continue
        if any(math.hypot(x - sx, y - sy) < 2e-3 * span for sx, sy in singulars):
            continue
        if any(math.hypot(x - f[0], y - f[1]) < 2e-3 * span for f in found):
            continue
        # velocity-gradient matrix (symmetric, trace-free for potential flow)
        u1, v1 = vel(x + h, y)
        u0, v0 = vel(x - h, y)
        u3, v3 = vel(x, y + h)
        u2, v2 = vel(x, y - h)
        a, b = (u1 - u0) / (2 * h), (u3 - u2) / (2 * h)
        cc, d = (v1 - v0) / (2 * h), (v3 - v2) / (2 * h)
        J = np.array([[a, 0.5 * (b + cc)], [0.5 * (b + cc), d]])
        found.append((x, y, J))
    return found


def trace_branch(vel, start, sign, ds, box, singulars, stags, start_idx, max_steps):
    """Follow a streamline (arc-length RK4) until it leaves, hits a singularity or a stagnation point."""
    x, y = start
    pts = [start]
    x0, x1, y0, y1 = box

    def f(px, py):
        u, v = vel(px, py)
        m = math.hypot(u, v)
        if m < 1e-14 or m > 1e8:
            return 0.0, 0.0
        return sign * u / m, sign * v / m

    end = -1
    for step in range(max_steps):
        k1 = f(x, y)
        k2 = f(x + 0.5 * ds * k1[0], y + 0.5 * ds * k1[1])
        k3 = f(x + 0.5 * ds * k2[0], y + 0.5 * ds * k2[1])
        k4 = f(x + ds * k3[0], y + ds * k3[1])
        x += ds / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y += ds / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        pts.append((x, y))
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            break
        if any(math.hypot(x - sx, y - sy) < 0.6 * ds for sx, sy in singulars):
            break
        hit = False
        for k, (sx, sy, _) in enumerate(stags):
            if (k != start_idx or step > 8) and math.hypot(x - sx, y - sy) < 1.5 * ds:
                pts.append((sx, sy))
                end = k
                hit = True
                break
        if hit:
            break
    return np.array(pts), end


def trace_dividing_streamlines(vel, stags, box, span, ds, singulars, max_steps):
    """Trace the four separatrix branches leaving each stagnation point."""
    paths = []
    for i, (sx, sy, J) in enumerate(stags):
        w, V = np.linalg.eigh(J)
        for k in range(2):
            lam = w[k]
            if abs(lam) < 1e-9 * max(1e-12, np.abs(w).max()) or abs(lam) * span < 1e-9:
                continue
            sign = 1.0 if lam > 0 else -1.0  # unstable branch: follow flow; stable: trace backwards
            d = V[:, k]
            for side in (1.0, -1.0):
                p0 = (sx + side * 0.5 * ds * d[0], sy + side * 0.5 * ds * d[1])
                pts, end = trace_branch(vel, p0, sign, ds, box, singulars, stags, i, max_steps)
                pts = np.vstack([[sx, sy], pts])
                paths.append({"start": i, "end": end, "pts": pts})
    return paths


def find_bodies(paths):
    """Closed bodies = pairs of dividing streamlines joining the same two stagnation points."""
    groups = {}
    for p in paths:
        if p["end"] >= 0 and p["end"] != p["start"]:
            groups.setdefault(frozenset((p["start"], p["end"])), []).append(p)
    bodies = []
    for plist in groups.values():
        if len(plist) < 2:
            continue
        p1 = plist[0]["pts"]
        m1 = p1[len(p1) // 2]
        best, bd = None, -1.0
        for q in plist[1:]:
            mq = q["pts"][len(q["pts"]) // 2]
            dist = math.hypot(*(mq - m1))
            if dist > bd:
                best, bd = q["pts"], dist
        p2 = best
        if bd < 1e-9:
            continue
        if np.hypot(*(p1[0] - p2[0])) < np.hypot(*(p1[0] - p2[-1])):
            poly = np.vstack([p1, p2[::-1]])
        else:
            poly = np.vstack([p1, p2])
        bodies.append(poly)
    return bodies
