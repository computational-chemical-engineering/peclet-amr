#!/usr/bin/env python3
"""Momentum budget of a graded, solid-free periodic box, term by term.

With no solid and no body force the box momentum M = sum_i V_i u_i is an exact invariant of the
Navier-Stokes equations, so any change of M is a discretization leak at the 2:1 faces. Three arms
separate the terms that can leak:

  pressure   Stokes, mu ~ 0, a seeded pressure field and u = 0     -> only -G p acts
  viscous    Stokes, a smooth divergence-free velocity, p = 0      -> mu lap u (and the G phi it drives)
  full       advection on, Taylor-Green velocity and pressure      -> everything

Reported: |dM| / (V U0) after the run, for the cf schemes 0 (standard) and 1 (quadratic, default).
The Taylor-Green shell is centred OFF the symmetry points of the vortex; centred on them the leak
cancels by symmetry and the probe reads zero for any scheme.

Usage: PYTHONPATH=<build> python tests/study/amr_seam_momentum.py [--n 16 32 64] [--steps 32]
           [--arms full] [--cf 1]   (one arm per process runs them side by side)
"""
import argparse

import numpy as np

from peclet import amr

SHIFT = np.array([0.37, 0.21, 0.13])  # vortex phase relative to the refined shell


def tg(c, N):
    k = 2 * np.pi / N
    x, y, z = (k * c + 2 * np.pi * SHIFT).T
    u = np.sin(x) * np.cos(y) * np.cos(z)
    v = -np.cos(x) * np.sin(y) * np.cos(z)
    p = (np.cos(2 * x) + np.cos(2 * y)) * (np.cos(2 * z) + 2) / 16
    return u, v, 0 * u, p


def run(arm, N, cf, steps):
    o = amr.Octree(cells=[N] * 3, lmax=1, origin=[0.0] * 3, spacing=1.0)
    o.refine_to_sphere([N / 2.0] * 3, N / 4.0, 0, 1.0)
    o.balance()
    mu, dt = {"pressure": (1e-12, 0.5), "viscous": (1.0, 0.5), "full": (0.05, 0.5)}[arm]
    f = amr.Flow(o, density=1.0, viscosity=mu, dt=dt)
    f.set_advection(arm == "full")
    f.set_cf_scheme(cf)
    f.set_solid(lambda x, y, z: 1e3)
    f.set_pressure_tolerance(1e-12)
    f.set_momentum_tolerance(1e-12)
    c, vol = o.centers(), o.sizes(0) ** 3
    u, v, w, p = tg(c, N)
    if arm == "pressure":
        u = v = w
    if arm == "viscous":
        p = 0 * p
    vel0 = np.stack([u, v, w], 1)
    for a in range(3):
        f.set_velocity(a, vel0[:, a].copy())
    f.set_pressure(p)
    for _ in range(steps):
        f.step(300, 300)
    vel = np.stack([np.asarray(f.velocity(a)) for a in range(3)], 1)
    dM = (vol[:, None] * (vel - vel0)).sum(0) / vol.sum()
    return np.abs(dM).max(), steps * dt, len(vol), np.abs(vel).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--arms", nargs="+", default=["pressure", "viscous", "full"])
    ap.add_argument("--cf", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    print(f"{'arm':>9} {'cf':>3} {'N':>4} {'leaves':>8} {'T':>6} {'|dM|/(V U0)':>12} {'max|u|':>9}")
    for arm in a.arms:
        for cf in a.cf:
            for N in a.n:
                d, T, n, um = run(arm, N, cf, a.steps)
                print(f"{arm:>9} {cf:>3} {N:>4} {n:>8} {T:>6g} {d:>12.3e} {um:>9.2e}", flush=True)


if __name__ == "__main__":
    main()
