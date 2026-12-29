"""NACA 4- and 5-digit airfoils: code validation, mean camber line, closed outline and thin-airfoil zero-lift angle.

4-digit  MPTT   max camber M % of the chord at P/10 chord, thickness TT %.
5-digit  LPSTT  design lift coefficient 0.15 L, max camber at P/20 chord, S = 0 standard / 1 reflexed camber line.
"""

import math

import numpy as np

# NACA 5-digit mean camber lines (design lift coefficient 0.3, i.e. first digit L = 2; other L scale the
# camber by L/2).  r and k1 define the line, k2/k1 the reflexed ones.   {P: (r, k1)} and {P: (r, k1, k2/k1)}
NACA5_STD = {1: (0.0580, 361.400), 2: (0.1260, 51.640), 3: (0.2025, 15.957), 4: (0.2900, 6.643), 5: (0.3910, 3.230)}


NACA5_REFLEX = {
    2: (0.1300, 51.990, 0.000764),
    3: (0.2170, 15.793, 0.00677),
    4: (0.3180, 6.520, 0.0303),
    5: (0.4410, 3.191, 0.1355),
}


def naca_code_error(code):
    """None if `code` is a usable NACA 4-digit (MPTT) or 5-digit (LPSTT) designation, else a message."""
    if not (code.isdigit() and len(code) in (4, 5)):
        return "NACA code: four digits (e.g. 2412, 0012) or five digits (e.g. 23012)."
    if len(code) == 4:
        if int(code[2:]) < 1:
            return "NACA code: the last two digits (thickness) must be 01 or more."
        if int(code[0]) > 0 and int(code[1]) == 0:
            return "NACA code: if there is camber, the second digit (position) must be 1–9."
        return None
    L, P, S, tt = int(code[0]), int(code[1]), int(code[2]), int(code[3:])
    if L < 1:
        return "NACA 5-digit code: the first digit (design lift Cl = 0.15 × digit) must be 1–9."
    if not 1 <= P <= 5:
        return "NACA 5-digit code: the second digit (max camber at 5 % × digit of the chord) must be 1–5."
    if S not in (0, 1):
        return "NACA 5-digit code: the third digit is 0 (standard camber line) or 1 (reflexed)."
    if S == 1 and P == 1:
        return "NACA 5-digit code: there is no reflexed line for position digit 1 (use 221 … 251)."
    if not 1 <= tt <= 40:
        return "NACA code: the last two digits (thickness in % of the chord) must be 01 – 40."
    return None


def naca_camber(code, x):
    """Mean camber line of a NACA 4- or 5-digit airfoil (chord 1): (y_c(x), dy_c/dx, thickness ratio t)."""
    x = np.asarray(x, dtype=float)
    yc, dyc = np.zeros_like(x), np.zeros_like(x)
    if len(code) == 4:
        m, p, t = int(code[0]) / 100.0, int(code[1]) / 10.0, int(code[2:]) / 100.0
        if m > 0 and p > 0:
            f = x < p
            yc[f] = m / p**2 * (2 * p * x[f] - x[f] ** 2)
            dyc[f] = 2 * m / p**2 * (p - x[f])
            g = ~f
            yc[g] = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x[g] - x[g] ** 2)
            dyc[g] = 2 * m / (1 - p) ** 2 * (p - x[g])
        return yc, dyc, t
    L, P, S, t = int(code[0]), int(code[1]), int(code[2]), int(code[3:]) / 100.0
    sc = L / 2.0
    f = x < (NACA5_REFLEX[P][0] if S else NACA5_STD[P][0])
    g = ~f
    if S == 0:
        r, k1 = NACA5_STD[P]
        k1 *= sc
        yc[f] = k1 / 6.0 * (x[f] ** 3 - 3 * r * x[f] ** 2 + r * r * (3 - r) * x[f])
        dyc[f] = k1 / 6.0 * (3 * x[f] ** 2 - 6 * r * x[f] + r * r * (3 - r))
        yc[g] = k1 / 6.0 * r**3 * (1 - x[g])
        dyc[g] = -k1 / 6.0 * r**3
    else:
        r, k1, kr = NACA5_REFLEX[P]
        k1 *= sc
        yc[f] = k1 / 6.0 * ((x[f] - r) ** 3 - kr * (1 - r) ** 3 * x[f] - r**3 * x[f] + r**3)
        dyc[f] = k1 / 6.0 * (3 * (x[f] - r) ** 2 - kr * (1 - r) ** 3 - r**3)
        yc[g] = k1 / 6.0 * (kr * (x[g] - r) ** 3 - kr * (1 - r) ** 3 * x[g] - r**3 * x[g] + r**3)
        dyc[g] = k1 / 6.0 * (3 * kr * (x[g] - r) ** 2 - kr * (1 - r) ** 3 - r**3)
    return yc, dyc, t


def naca_unit(code, n):
    """Closed outline of a NACA 4- or 5-digit airfoil (chord 1, leading edge at the origin), counter-clockwise:
    trailing edge -> upper surface -> leading edge -> lower surface.  n (even) vertices, cosine spaced."""
    h = n // 2
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, h + 1)))
    yc, dyc, t = naca_camber(code, x)
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    th = np.arctan(dyc)
    up = np.column_stack([x - yt * np.sin(th), yc + yt * np.cos(th)])[::-1]  # TE .. LE
    lo = np.column_stack([x + yt * np.sin(th), yc - yt * np.cos(th)])[1:-1]  # LE .. TE, ends excluded
    return np.vstack([up, lo])


def naca_alpha0(code):
    """Zero-lift angle (radians) of a NACA 4- or 5-digit airfoil from thin-airfoil theory."""
    th = np.linspace(0.0, math.pi, 4001)
    _, dyc, _ = naca_camber(code, 0.5 * (1.0 - np.cos(th)))
    f = dyc * (np.cos(th) - 1.0)
    return float(-np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(th)) / math.pi)
