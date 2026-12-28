"""The octree and the solid shifted together give the same flow: every operator samples the solid at
the world position of its cells, on every rank count.

A body force drives a periodic box past a sphere, ten steps with advection. Each shifted run is
compared with the run at origin 0 on the same number of ranks (same blocks, so slot by slot). The
shifts are a multiple of the cell width in x, whole box lengths, and no multiple at all. On one rank
also with walls on the y faces, which a DistributedOctree does not take.

Run: PYTHONPATH=<build> python python/test_origin_shift.py (ctest python_origin_shift, _np2).
"""
import os
import sys

import numpy as np
from mpi4py import MPI

from peclet import amr

N, STEPS, TOL = 16, 10, 1e-8
SHIFTS = ((0.25, 0.0, 0.0), (4.0, -8.0, 2.0), (0.013, 0.57, -1.1))
comm = MPI.COMM_WORLD


def run(origin, scheme, walls):
    """Velocity and pressure of this rank's cells."""
    cls = amr.Octree if comm.size == 1 else amr.DistributedOctree
    f = amr.Flow(cls([N, N, N], lmax=0, extent=[1.0, 1.0, 1.0], origin=list(origin)), density=1.0,
                 viscosity=0.1, dt=0.1)
    f.set_ghost_projection(scheme != "aperture")
    if scheme == "sampled":
        f.set_ghost_sampled(True)
    f.set_pressure_tolerance(1e-11)
    f.set_momentum_tolerance(1e-12)
    f.set_body_force(1.0, 0.0, 0.0)
    if walls:
        f.set_domain_bc("-y", "wall")
        f.set_domain_bc("+y", "wall")
    c = np.array(origin) + (0.45, 0.5, 0.5)
    f.set_solid(lambda x, y, z: np.sqrt((x - c[0])**2 + (y - c[1])**2 + (z - c[2])**2) - 0.25)
    for _ in range(STEPS):
        f.step(300, 300)
    return np.asarray(f.velocities()), np.asarray(f.pressure())


def largest(a):
    """Largest magnitude over all ranks; inf if any value is not finite."""
    m = float(np.abs(a).max()) if np.isfinite(a).all() else np.inf
    return comm.allreduce(m, op=MPI.MAX)


def main():
    want = int(os.environ.get("PECLET_AMR_TEST_NP", comm.size))
    if comm.size != want:
        sys.exit(f"launched on {want} ranks, but comm.size is {comm.size}")
    bad = 0
    # set_domain_bc: closed domain faces, one rank only.
    boxes = [False, True] if comm.size == 1 and hasattr(amr.Flow, "set_domain_bc") else [False]
    for walls in boxes:
        for scheme in ("ghost", "sampled", "aperture"):
            u0, p0 = run((0.0, 0.0, 0.0), scheme, walls)
            for origin in SHIFTS:
                u, p = run(origin, scheme, walls)
                du, dp = largest(u - u0) / largest(u0), largest(p - p0) / largest(p0)
                ok = du <= TOL and dp <= TOL
                bad += not ok
                if comm.rank == 0:
                    print(f"np {comm.size} {'walls' if walls else 'periodic':8s} {scheme:8s} "
                          f"origin {str(origin):19s} du {du:.1e} dp {dp:.1e} "
                          f"{'ok' if ok else 'FAIL'}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
