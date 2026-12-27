#!/usr/bin/env python3
"""Long signed march of the stability guard's refined/sphere case (test_amr_stability_guard.cpp G2).

G2 gates |A_P|, the absolute checkerboard projection of the pressure perturbation, at steps 50 and
100 only. This prints the SIGNED projection and the full norms of the perturbation, so a zero
crossing of a decaying field can be told from a growing mode. Stokes is linear, so the perturbation
is marched directly with zero body force (no twin run needed).

Usage: PYTHONPATH=<build> python tests/study/amr_guard_long_march.py [dt] [steps]
"""
import sys

import numpy as np

from peclet import amr

dt = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 800
C, R = (8.0, 8.0, 8.0), 3.3


def sdf(x, y, z):
    return ((x - C[0]) ** 2 + (y - C[1]) ** 2 + (z - C[2]) ** 2) ** 0.5 - R


o = amr.Octree(cells=[16] * 3, lmax=1, origin=[0.0] * 3, spacing=1.0)
o.refine_to_sdf(sdf, 0, 2.0)
f = amr.Flow(o, density=1.0, viscosity=1.0, dt=dt)
f.set_advection(False)
f.set_pressure_tolerance(1e-13)
f.set_momentum_tolerance(1e-13)
f.set_solid(sdf)
c, s = o.centers(), o.sizes(0)
vol, fl = s ** 3, np.asarray(f.is_fluid(), bool)
chk = 1.0 - 2.0 * (np.floor(c / s[:, None]).sum(1) % 2)
rng = np.random.default_rng(1)
f.set_pressure(1e-3 * fl * (chk + rng.uniform(-1, 1, len(s))))
for a in range(3):
    f.set_velocity(a, 1e-3 * fl * (chk + rng.uniform(-1, 1, len(s))))
print(f"# dt={dt:g} leaves={len(s)} fluid={fl.sum()}")
print(f"{'step':>5} {'signed A_P':>12} {'|p|_2':>11} {'max|p|':>11} {'|u|_2':>11} {'max|u|':>11}")
w = vol[fl] / vol[fl].sum()
for n in range(steps + 1):
    if n % max(steps // 32, 1) == 0:
        p = np.asarray(f.pressure())[fl]
        p = p - (w * p).sum()
        u = np.stack([np.asarray(f.velocity(a))[fl] for a in range(3)], 1)
        print(f"{n:>5} {(w * chk[fl] * p).sum():>12.4e} {np.sqrt((w * p * p).sum()):>11.4e} "
              f"{np.abs(p).max():>11.4e} {np.sqrt((w * (u * u).sum(1)).sum()):>11.4e} "
              f"{np.abs(u).max():>11.4e}", flush=True)
    if n < steps:
        f.step(200, 200)
