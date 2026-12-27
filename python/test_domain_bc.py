"""Contract of Flow.set_domain_bc and diagnostics.set_wall_pressure (docs/amr_domain_bc.md §4.3, §4.9).

What the binding refuses by itself is a ValueError naming the face; what needs the geometry is a
RuntimeError from set_solid (each such case is exercised in tests/test_amr_domain_bc.cpp).

Run: PYTHONPATH=<build> python -m pytest -q python/test_domain_bc.py (ctest python_domain_bc).
"""
import math

import numpy as np
import pytest
from mpi4py import MPI  # noqa: F401  (MPI_Init before the distributed classes are built)

from peclet import amr

N = 8


def _flow():
    return amr.Flow(amr.Octree([N, N, 4], lmax=0, spacing=1.0 / N), density=1.0, viscosity=0.1,
                    dt=0.1)


def _fluid(x, y, z):
    return 1.0


@pytest.mark.parametrize("args,kwargs,says", [
    (("x", "wall"), {}, "face must be one of"),
    (("-w", "wall"), {}, "face must be one of"),
    (("-x", "dirichlet"), {}, "face '-x': type must be one of"),
    (("+y", "outflow"), {}, "face '+y': type 'outflow' is not available yet"),
    (("-z", "pressure"), {"pressure": 1.0}, "face '-z': type 'pressure' is not available yet"),
    (("-x", "wall"), {"velocity": (0.0, 1.0, 0.0)}, "face '-x': type 'wall' takes no velocity"),
    (("+x", "slip"), {"velocity": (1.0, 0.0, 0.0)}, "face '+x': type 'slip' takes no velocity"),
    (("+z", "periodic"), {"velocity": (1.0, 0.0, 0.0)}, "type 'periodic' takes no velocity"),
    (("+z", "inflow"), {"pressure": 2.0}, "face '+z': type 'inflow' takes no pressure"),
    (("+z", "wall"), {"pressure": 2.0}, "face '+z': type 'wall' takes no pressure"),
    (("-y", "inflow"), {"velocity": (math.nan, 0.0, 0.0)}, "velocity[0] must be finite"),
    (("-y", "wall"), {"pressure": math.inf}, "pressure must be finite"),
])
def test_binding_refusals(args, kwargs, says):
    with pytest.raises(ValueError, match="^set_domain_bc: ") as e:
        _flow().set_domain_bc(*args, **kwargs)
    assert says in str(e.value)


def test_unpaired_periodic_face_names_both():
    f = _flow()
    f.set_domain_bc("-x", "wall")
    with pytest.raises(RuntimeError, match=r"face '\+x' is periodic and face '-x' is not"):
        f.set_solid(_fluid)


def test_distributed_flow_is_periodic_only():
    """More than one rank is not supported yet, so a DistributedOctree is refused at any size."""
    f = amr.Flow(amr.DistributedOctree([N, N, N], lmax=0, extent=[1.0, 1.0, 1.0]))
    f.set_domain_bc("-y", "wall")
    f.set_domain_bc("+y", "wall")
    with pytest.raises(RuntimeError, match="face '-y' is not periodic.*DistributedOctree"):
        f.set_solid(_fluid)


def test_velocity_profile_is_not_available_yet():
    assert not hasattr(amr.Flow, "set_domain_bc_profile")


def test_wall_pressure_rule_names():
    d = _flow().diagnostics
    d.set_wall_pressure("copy")
    d.set_wall_pressure("linear")
    with pytest.raises(RuntimeError, match="expected 'linear' or 'copy'"):
        d.set_wall_pressure("neumann")


def test_lid_cavity_runs_and_type_is_fixed_after_set_solid():
    f = _flow()
    for face in ("-x", "+x", "-y"):
        f.set_domain_bc(face, "wall")
    f.set_domain_bc("+y", "inflow", velocity=(1.0, 0.0, 0.0))
    f.set_solid(_fluid)
    for _ in range(5):
        f.step(200, 200)
    u = f.velocities()
    assert np.isfinite(u).all() and 0.05 < u[:, 0].max() < 1.0 and u[:, 0].min() < 0.0
    assert f.diagnostics.divergence_norm_face() < 1e-8
    f.set_domain_bc("+y", "inflow", velocity=(2.0, 0.0, 0.0))
    with pytest.raises(RuntimeError, match=r"face '\+y' cannot change its type"):
        f.set_domain_bc("+y", "wall")
