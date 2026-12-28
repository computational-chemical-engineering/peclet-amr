"""Pressure error of a steady Stokes flow in a triply periodic box with a refined patch, 3D (gate S-G12 of
docs/amr_seam_tangential_split.md).

The normal velocity on the x sides of the patch has u_yz != 0 of one sign, which the 2D driver
(amr_seam_pressure_steady.py) cannot have. The steady state is found with Anderson acceleration of the time step.

The march starts from the exact fields; it stops when the pressure moves less than TOL (L2) per step.

args: PATCH(box|ball|none) N(coarse cells per side) maxsteps [TOL]
"""
import sys
import time

import numpy as np
from peclet import amr

patch, N, smax = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dt, DEPTH, TOL = 0.1, 20, float(sys.argv[4]) if len(sys.argv) > 4 else 1e-7
m = 1 if patch == "none" else 2
o = amr.Octree([m * N] * 3, lmax=m - 1, extent=[1.0] * 3)


def todo():
    c = o.centers()
    if patch == "box":
        inside = (c[:, 0] > 0.375) & (c[:, 0] < 0.625) & np.all((c[:, 1:] > 0.25) & (c[:, 1:] < 0.75), axis=1)
    else:
        inside = ((c - 0.5) ** 2).sum(axis=1) < 0.25**2
    return np.where((o.levels() == 1) & inside)[0]


if patch != "none":  # one pass: the children of a refined leaf are at level 0
    for i in todo()[::-1]:
        o.refine_leaf(int(i))
    o.balance()
c = o.centers()
n = len(c)
k = 2 * np.pi
X, Y, Z = k * c[:, 0], k * (c[:, 1] - 0.125), k * (c[:, 2] - 0.125)
ue = [np.sin(X) * np.cos(Y) * np.cos(Z), -np.cos(X) * np.sin(Y) * np.cos(Z), 0 * X]
P = [k * c[:, d] + 0.4 + 0.3 * d for d in range(3)]
s, q = [np.sin(a) for a in P], [np.cos(a) for a in P]
pe = s[0] * s[1] * s[2]
dp = [k * q[0] * s[1] * s[2], k * s[0] * q[1] * s[2], k * s[0] * s[1] * q[2]]
F = [3 * k * k * ue[d] + dp[d] for d in range(3)]
V = 8.0 ** o.levels()
V /= V.sum()

f = amr.Flow(o, density=1.0, viscosity=1.0, dt=dt)
f.set_advection(False)
f.set_momentum_tolerance(1e-11)
f.set_pressure_tolerance(1e-11)
if patch != "none":
    f.set_outer_iterations(30, 1e-8)
f.set_solid(lambda x, y, z: 1e3)


def l2(e):
    return np.sqrt((V * e * e).sum())


def step(w):
    for d in range(3):
        f.set_velocity(d, w[d * n : (d + 1) * n] + dt * F[d])
    f.set_pressure(w[3 * n :])
    f.step(500, 500)
    r = [np.asarray(f.velocity(d)) for d in range(3)] + [np.asarray(f.pressure())]
    return np.concatenate([a - (V * a).sum() for a in r])


t0 = time.time()
W = np.tile(np.sqrt(V), 4)
x, dG, dR, last = np.concatenate([a - (V * a).sum() for a in ue + [pe]]), [], [], None
for it in range(1, smax + 1):
    g = step(x)
    r = g - x
    if last is not None:
        dG.append(g - last[0])
        dR.append((r - last[1]) * W)
        dG, dR = dG[-DEPTH:], dR[-DEPTH:]
    last = g, r
    x = g
    if dG:
        A = np.array(dR)
        a = np.linalg.lstsq(A.T, r * W, rcond=1e-10)[0]
        x = g - a @ np.array(dG)
    change = l2(r[3 * n :])
    if it % 10 == 0 or it == smax or change < TOL:
        e = g[3 * n :] - pe
        e -= (V * e).sum()
        u = [g[d * n : (d + 1) * n] - ue[d] for d in range(3)]
        print(
            f"{patch} N={N} n={n} s={it} dp/step {change:.1e} u {np.sqrt(sum(l2(a) ** 2 for a in u)):.4e} "
            f"umax {max(abs(a).max() for a in u):.3e} p {l2(e):.4e} pmax {abs(e).max():.3e} {time.time() - t0:.0f}s",
            flush=True,
        )
    if change < TOL:
        break
