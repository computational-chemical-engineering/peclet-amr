#!/usr/bin/env python3
"""Where the graded Taylor-Green error sits: cell and face errors against distance from the 2:1 faces.

Runs the G arm of amr_tg_graded.py and saves the error fields, so the largest local error can be located and the
norms split into layers of cells beside the seam. Prints one line per layer.

The recorded ladder of amr_tg_graded.py keeps mu fixed in cell units, so Re = U0 N / mu doubles with N and it is not a
convergence study of one flow. Give RE to hold it fixed. The history shows how the largest error of each velocity
component grows: the vertical stagnation lines of the vortex stretch any disturbance at the rate k U0.

Usage: PYTHONPATH=<build> python tests/study/amr_tg_error_map.py N OUT.npz [cfl] [Re]
"""
import sys

import numpy as np

import amr_tg_graded as tg

N, out = int(sys.argv[1]), sys.argv[2]
cfl = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
if len(sys.argv) > 4:
    tg.MU = tg.RHO * tg.U0 * N / float(sys.argv[4])
o, f = tg.build("G", N, cfl, "quadratic")
T = 2.0 * N
c, lev, wid = o.centers(), np.asarray(o.levels()), o.sizes(0)
steps = int(round(T / cfl))
for s in range(1, steps + 1):
    f.step()
    if s % (steps // 8) == 0:
        ex = tg.exact(c, s * cfl, N)
        print(f"N={N} Re={tg.U0 * N / tg.MU:.0f} t/L={s * cfl / N:.2f} max error u v w "
              + " ".join(f"{np.abs(f.velocity(a) - ex[a]).max():.3e}" for a in range(3)), flush=True)
u = np.stack([f.velocity(a) for a in range(3)], 1)
err = u - np.stack(tg.exact(c, T, N), 1)
perr = np.asarray(f.pressure()) - tg.pexact(c, T, N)
vol = wid ** 3
perr -= (vol * perr).sum() / vol.sum()
top = f.diagnostics.face_topology()
start, nbr = np.asarray(top["start"]), np.asarray(top["nbr"])
own = np.repeat(np.arange(o.num_leaves), np.diff(start))
layer = np.full(o.num_leaves, 99)
layer[own[lev[own] != lev[nbr]]] = 0
for k in range(1, 5):  # graph distance in cells from the seam, on each side separately
    hit = own[(layer[nbr] == k - 1) & (lev[own] == lev[nbr])]
    layer[hit[layer[hit] > k]] = k
np.savez_compressed(out, c=c, lev=lev, err=err, perr=perr, layer=layer, vol=vol)
e = np.abs(err).max(1)
print(f"N={N} cfl={cfl} leaves={o.num_leaves} "
      f"L2={np.sqrt((vol * (err ** 2).sum(1)).sum() / vol.sum()):.4e} max={e.max():.4e} "
      f"p L2={np.sqrt((vol * perr ** 2).sum() / vol.sum()):.4e} p max={np.abs(perr).max():.4e}")
for lv in (0, 1):
    for k in (0, 1, 2, 3, 4, 99):
        m = (lev == lv) & (layer == k)
        if m.any():
            print(f"  level {lv} layer {k:>2}: cells {m.sum():>7} u rms "
                  f"{np.sqrt((err[m] ** 2).sum(1).mean()):.3e} u max {e[m].max():.3e} "
                  f"p rms {np.sqrt((perr[m] ** 2).mean()):.3e} p max {np.abs(perr[m]).max():.3e}")
