"""Cells of unequal width with a solid: a rotated problem must give the rotated answer.

One sphere in a periodic box, 12 cells per side, one cell width W times the other two, the force
along that long axis. The long axis is x, then y, then z; velocity and pressure must be the same
after the rotation. A length of the wrong axis anywhere in the treatment of the wall breaks this:
until 2026-12-31 the pressure gradient of the cells cut by a solid was divided by the x width on
every axis, which at W = 1.5 changed the mean velocity by 0.4 % and at W = 3 made it blow up.
"""

import numpy as np
import pytest
from peclet import amr

CELLS = 12
RADIUS = 0.3


def solve(axis, width, mesh, steps):
    """Speed along `axis`, largest speed and pressure per leaf, leaves sorted by rotated centre."""
    extent = [1.0, 1.0, 1.0]
    extent[axis] = width
    centre = np.array(extent) / 2

    def sdf(x, y, z):
        return float(np.linalg.norm(np.array([x, y, z]) - centre) - RADIUS)

    tree = amr.Octree([CELLS] * 3, lmax=0 if mesh == "uniform" else 1, extent=extent)
    if mesh == "wall at two levels":
        # fine in the lower half along the long axis, coarse in the upper half
        tree.refine_to_sdf_graded(
            sdf, lambda *x: 0 if x[axis] < centre[axis] else 1, 2.0, True
        )
    elif mesh == "refined":
        tree.refine_to_sdf(sdf, 0, 2.0)
    flow = amr.Flow(tree, density=1.0, viscosity=0.05, dt=0.05)
    flow.set_advection(False)
    if mesh == "wall at two levels":
        flow.set_ghost_sampled(True, accept_unstable=True)
    elif mesh == "refined":
        flow.set_ghost_projection(False)  # the fine layer is too thin for the default scheme
    flow.set_body_force(*np.eye(3)[axis])
    flow.set_solid(sdf)
    for _ in range(steps):
        flow.step(300, 300)
    order = [axis, (axis + 1) % 3, (axis + 2) % 3]
    x = np.asarray(tree.centers()).reshape(-1, 3)[:, order]
    rank = np.lexsort(np.round(x, 9).T)
    u = np.asarray(flow.velocities()).reshape(-1, 3)
    return u[rank][:, order], np.asarray(flow.pressure())[rank], np.asarray(tree.levels())


@pytest.mark.parametrize("mesh", ["uniform", "refined", "wall at two levels"])
@pytest.mark.parametrize("width", [1.0, 1.5, 2.0, 3.0])
def test_rotated_problem_gives_the_rotated_answer(width, mesh):
    steps = 60
    u, p, levels = solve(0, width, mesh, steps)
    if mesh != "uniform":
        assert set(levels) == {0, 1}
    assert np.abs(u).max() < 10.0
    for axis in (1, 2):
        v, q, _ = solve(axis, width, mesh, steps)
        assert np.abs(v - u).max() <= 1e-7 * np.abs(u).max()
        assert np.abs(q - p).max() <= 1e-6 * np.abs(p).max()
