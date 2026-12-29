"""Fields of the point elements: uniform stream, source, sink, vortex, doublet, corner flow and Joukowski airfoils,
including the images of a wall or corner.  Panel bodies are added in :mod:`flowforge.core.flow`.
"""

import math

import numpy as np

from .elements import net_uniform
from .images import image_elements
from .joukowski import joukowski_flow
from .mathutil import TWO_PI


def evaluate_singularities(elements, X, Y):
    """Stream function, potential and velocity components of the point elements on a grid
    (panel bodies are added by ``evaluate``).

    uniform : psi = U (y cos a - x sin a),  phi = U (x cos a + y sin a)
    source  : psi = m/2pi * theta,          phi = m/2pi * ln r
    vortex  : psi = -G/2pi * ln r,          phi = G/2pi * theta      (G>0 CCW)
    doublet : psi = -lam * y'/r^2,          phi = lam * x'/r^2       (x' along axis)
    corner  : psi = A r^n sin(n th),        phi = A r^n cos(n th)    (th from the first wall;
              w = A z^n, so u - i v = n A z^(n-1); the flow fills a wedge of angle pi/n)
    panel, joukowski : the disturbance of a body with its own outline (see 'Bodies of arbitrary shape');
              the free stream comes from the uniform elements.  Values inside the body are meaningless.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    psi = np.zeros_like(X)
    phi = np.zeros_like(X)
    u = np.zeros_like(X)
    v = np.zeros_like(X)
    with np.errstate(all="ignore"):
        for e in list(elements) + image_elements(elements):
            if e.kind == "uniform":
                a = math.radians(e.angle)
                c, s = math.cos(a), math.sin(a)
                psi += e.strength * (Y * c - X * s)
                phi += e.strength * (X * c + Y * s)
                u += e.strength * c
                v += e.strength * s
                continue
            dx = X - e.x
            dy = Y - e.y
            r2 = dx * dx + dy * dy
            if e.kind in ("source", "sink"):
                m = e.signed
                psi += m / TWO_PI * np.arctan2(dy, dx)
                phi += m / (2 * TWO_PI) * np.log(r2)
                u += m / TWO_PI * dx / r2
                v += m / TWO_PI * dy / r2
            elif e.kind == "vortex":
                g = e.strength
                psi += -g / (2 * TWO_PI) * np.log(r2)
                phi += g / TWO_PI * np.arctan2(dy, dx)
                u += -g / TWO_PI * dy / r2
                v += g / TWO_PI * dx / r2
            elif e.kind == "doublet":
                lam = e.strength
                b = math.radians(e.angle)
                c, s = math.cos(b), math.sin(b)
                xp = dx * c + dy * s
                yp = -dx * s + dy * c
                psi += -lam * yp / r2
                phi += lam * xp / r2
                up = lam * (yp * yp - xp * xp) / (r2 * r2)
                vp = -2.0 * lam * xp * yp / (r2 * r2)
                u += up * c - vp * s
                v += up * s + vp * c
            elif e.kind == "corner":
                n, A = e.n, e.strength
                W = math.pi / n
                a0 = math.radians(e.angle)
                c, s = math.cos(a0), math.sin(a0)
                # polar angle in the wall frame, wrapped so that the branch cut lies
                # on the far side of the wedge (outside the fluid region)
                th = np.angle(np.exp(1j * (np.arctan2(dy, dx) - a0 - 0.5 * W))) + 0.5 * W
                r = np.sqrt(r2)
                psi += A * r**n * np.sin(n * th)
                phi += A * r**n * np.cos(n * th)
                k = n * A * r ** (n - 1.0)
                up = k * np.cos((n - 1.0) * th)
                vp = -k * np.sin((n - 1.0) * th)
                u += up * c - vp * s
                v += up * s + vp * c
            elif e.kind == "joukowski":
                uxn, uyn = net_uniform(elements)
                if math.hypot(uxn, uyn) > 0:
                    dW, wd, _, _, _, _ = joukowski_flow(e, (X + 1j * Y).ravel(), uxn, uyn)
                    psi += dW.imag.reshape(X.shape)
                    phi += dW.real.reshape(X.shape)
                    u += wd.real.reshape(X.shape)
                    v += (-wd.imag).reshape(X.shape)
    return psi, phi, u, v
