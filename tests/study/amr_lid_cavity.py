#!/usr/bin/env python3
"""Lid-driven cavity at Re = 100 on 64 x 64 x 4 cells against Ghia, Ghia & Shin (J. Comput. Phys. 48,
1982, 387-411, Tables I and II): the closed domain faces with advection (docs/amr_domain_bc.md, G2).

Marches to a steady state and compares u on the vertical and v on the horizontal centre line.
Gates: rms difference < 0.02 U on each line, div(uf) <= 1e-9.

Run: PYTHONPATH=<build> python tests/study/amr_lid_cavity.py [--n 64] [--wall-pressure linear|copy]
"""
import argparse
import sys

import numpy as np

from peclet import amr

Y = [0.0, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5, 0.6172, 0.7344, 0.8516, 0.9531,
     0.9609, 0.9688, 0.9766, 1.0]
U = [0.0, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662, -0.21090, -0.20581, -0.13641,
     0.00332, 0.23151, 0.68717, 0.73722, 0.78871, 0.84123, 1.0]
X = [0.0, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344, 0.5, 0.8047, 0.8594, 0.9063, 0.9453,
     0.9531, 0.9609, 0.9688, 1.0]
V = [0.0, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507, 0.17527, 0.05454, -0.24533, -0.22445,
     -0.16914, -0.10313, -0.08864, -0.07391, -0.05906, 0.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--wall-pressure", default="linear", choices=("linear", "copy"))
    a = ap.parse_args()
    n = a.n
    octree = amr.Octree([n, n, 4], lmax=0, spacing=1.0 / n)
    f = amr.Flow(octree, density=1.0, viscosity=0.01, dt=0.1)
    f.set_advection(True)
    f.set_pressure_tolerance(1e-12)
    f.diagnostics.set_wall_pressure(a.wall_pressure)
    for face in ("-x", "+x", "-y"):
        f.set_domain_bc(face, "wall")
    f.set_domain_bc("+y", "inflow", velocity=(1.0, 0.0, 0.0))
    f.set_solid(lambda x, y, z: 1.0)
    old = f.velocities()
    for step in range(1, 1001):
        f.step(mom_iters=200, pres_iters=200)
        new = f.velocities()
        change = np.abs(new - old).max()
        old = new
        if change < 1e-6:
            break
    c = octree.centers()
    ij = np.rint(c[:, :2] * n - 0.5).astype(int)
    grid = np.zeros((n, n, 2))
    k = c[:, 2] < 1.0 / n
    grid[ij[k, 0], ij[k, 1]] = old[k, :2]
    s = np.concatenate([[0.0], (np.arange(n) + 0.5) / n, [1.0]])
    mid = 0.5 * (grid[n // 2 - 1] + grid[n // 2])[:, 0]
    u = np.interp(Y, s, np.concatenate([[0.0], mid, [1.0]]))
    mid = 0.5 * (grid[:, n // 2 - 1] + grid[:, n // 2])[:, 1]
    v = np.interp(X, s, np.concatenate([[0.0], mid, [0.0]]))
    rms = [float(np.sqrt(np.mean((q - np.array(r)) ** 2))) for q, r in ((u, U), (v, V))]
    div = f.diagnostics.divergence_norm_face()
    ok = max(rms) < 0.02 and div <= 1e-9 and change < 1e-6
    print(f"{'OK' if ok else 'FAILED'}: lid cavity Re 100, n = {n}, wall pressure {a.wall_pressure}: "
          f"rms u {rms[0]:.5f}, v {rms[1]:.5f} (tol 0.02), div(uf) {div:.2e} (tol 1e-9), "
          f"{step} steps, last change {change:.1e}, u min {u.min():.5f} (Ghia {min(U):.5f})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
