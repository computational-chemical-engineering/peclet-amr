# Design brief: boundary conditions on the domain faces of the AMR flow solver (ROADMAP E2)

Written 2026-12-27 by session peclet-amr for the `architect`. Answer: `docs/amr_domain_bc.md` (design note).
Anchors are at `38c4991` of this worktree (`suite/amr-momentum`) and `suite/flow` main; from a read-only survey, spot-check
the ones you build on.

## 1. The question

How should `peclet.amr.Flow` carry inflow, outflow, a prescribed pressure drop, no-slip and slip walls on its six domain
faces, in every operator (single rank, distributed, host OpenMP and GPU), and in which order do we build and gate it?

## 2. Why an architect

Today the solver is triply periodic in every operator. The choice of HOW a domain face is represented (ghost leaves,
boundary face records in the face CSR, or something else) touches the octree probes, momentum, constraint, pressure matrix
and multigrid, both projection schemes, advection, the mixed-level band, MPI and the null-space treatment. It is hard to
change later.

## 3. Current state

Reference, `peclet.flow` (collocated solver, same scheme at lmax = 0; parity is gated to 4e-11):
- `set_domain_bc(face, type, velocity=(0,0,0))`, face '-x'..'+z', type 'periodic' | 'wall' | 'inflow' | 'outflow' | 'slip';
  `set_domain_bc_profile(face, profile)` with a (Nb, Nc, 3) array; type fixed before the geometry, value changeable later
  (`flow/src/flow_bindings_geometry.hpp:21-57`, `flow_ibm_bc.hpp:14-30`). `set_backflow_stabilization(beta=0.2)`.
- outflow: zero-gradient velocity and phi = 0 (hard-coded value 0); `removeMean_ = !hasOutflow_` (`mac_cutcell_mg.hpp:2120`).
- collocated ghosts: wall and inflow by reflection (`mac_bc.hpp:200`), slip mirror (`:169`), outflow Neumann (`:265`);
  outflow face field correction `flow_ibm_project.hpp:1900-1912, 1964-1980`; pressure ghost copy = Neumann
  (`flow_ibm_bc.hpp:139-160`).
- on the collocated grid with domain conditions flow REFUSES its velocity multigrid (falls back to Gauss-Seidel,
  `flow_ibm_core.hpp:517-540`) and its ghost projection (`flow_ibm_core.hpp:712`, `flow_ibm_geometry.hpp:872`).
- flow has NO prescribed pressure drop and no pressure value at an outlet (searched src and stub). On a periodic axis the
  mean pressure gradient is `set_body_force`; `set_superficial_velocity` holds a mean velocity on a periodic axis.
- evidence to mirror: ctests `freeslip`, `outflow_backflow`, `openbc_solid`, `poiseuille`; scripts
  `verify_colocated_{channel,bfs,lid_cavity}.py`.

amr:
- `AmrPoisson::probeSlot` wraps modulo the domain on one rank REGARDLESS of `periodic_` (`poisson.hpp:120-139`). `periodic_` is
  honoured only in `forEachFaceNeighbor` (`:274-290`) and `boundaryDiag` (`:229-250`, a Dirichlet half-cell wall).
- everything built on `periodicNeighbor` / `probeSlot` therefore wraps: `cf_scheme.hpp`, `seam_recon.hpp:192-200`,
  `cut_cell.hpp:125-139, 755-759`, `ghost_projection*.hpp`, `facegeom_assembly.hpp:41-52`, `momentum_assembly.hpp`,
  `flow.hpp:102, 2128, 2241, 2297, 2506`, `flow_oracle.hpp:601, 758`. The non-periodic branch in `velocity_mg.hpp:230` is dead on
  one rank.
- distributed: `distributed_octree.hpp:818-830` and `leaf_halo.hpp:95-150` honour a non-periodic axis (DomainNone / kNone);
  `distributed_flow_mg.hpp:757-771` and `mg_stage.hpp:157-173` throw on one.
- pressure multigrid: `Multigrid::build(periodic=false)` exists and is tested with Dirichlet (`amr_kappa_dirichlet`); the
  bottom infers singularity (`multigrid.hpp:448-455`), but `flow.hpp:889-931` hard-codes periodic = true and mean removal.
  Krylov projection: `pcg.hpp:135` `setSingular`; the ghost BiCGStab projection `flow.hpp:2321`.
- the serial `Octree` has no periodic argument; `DistributedOctree(periodic=...)` has. Drive: `set_body_force(fx, fy, fz)`.
- workaround today: a wall as an immersed solid.

Since `440e93a` the quadratic C/F pressure gradient is in shared-face form, V_i (G p)_i = sum_f A dir p_f, which gives a domain
face a natural place: one face pressure p_f there too. D uses the same interpolation.

## 4. Constraints and invariants

- A box with all faces periodic stays BYTE-IDENTICAL (`python/state_hash.py`), and at lmax = 0 every condition that flow
  has agrees with `flow.SolverColocated` to solver tolerance (extend `tests/study/flow_parity/parity_gate.py`), except where you
  show flow's choice cannot be carried and say why.
- Interior faces keep one shared flux: mass (div uf at solver tolerance) and momentum (V G in shared-face form). With
  domain faces the box momentum balance must close with the boundary fluxes; make that a gate.
- Runs on device, distributed at np = 1, 2, 4, 8; 2:1 seams and cut cells may touch a domain face (say what is refused,
  loudly, in the first step). No environment variables; physical units only; no host path in production.
- GPU cost: no measurable cost for periodic runs.

## 5. Decided, not open

- Spelling follows flow: `set_domain_bc(face, type, velocity)`, same strings, before `set_solid`.
- Almgren-Bell-Colella approximate projection, never Rhie-Chow; pressure and forces inside the implicit predictor, never a
  face acceleration after it (`amr/CLAUDE.md`, "Settled decisions"); quadratic C/F default; pressure matrix L = D_std G_face
  stays standard order; the C/F delta is gated per face.
- `flow` is the reference for shared methods. "Auto" agglomerated bottom only for the singular operator in flow
  (`docs/decisions/flow.md:199`): say whether that carries over.

## 6. Open: what we want decided

a. Representation of a domain face, and what the +-2 probes (advection, quadratic C/F, ghost projection, least-squares
   clouds) read beyond it.
b. Discrete conditions per type at the boundary cell for: viscous flux, advection, D, G (face pressure), matrix L, uf, the
   rotational pressure update. Order of accuracy at the wall and in the solution.
c. Prescribed pressure drop: a pressure value at 'outflow'-type faces on both ends, a jump on a periodic axis (equal to a
   body force; then what does it add?), or both; the API, which flow could adopt later.
d. Null space: when singular, per connected fluid component, and compatibility of the inflow flux without an outlet.
e. Ghost projection with domain faces (flow refuses it): allow, or fall back to the aperture projection; cost in accuracy.
f. Velocity multigrid preconditioner with domain faces (rank-local Galerkin): anything to change?
g. Backflow at an outlet: flow's treatment or simpler, for the first version.
h. The distributed multigrid stages that throw today: needed in the first landing?

## 7. Known dead ends and evidence

- Pressure outlet and mean removal do not mix: flow saw the divergence rise from 8e-8 to 2e-5 with a singular bottom
  treatment on an outflow operator.
- A gate that belongs to a cell instead of a face breaks conservation (`docs/amr_cf_flux_gate.md`).
- The dense model in `docs/briefs/seam_momentum_verdict.md` shows odd-even pressure caused by the O(h) truncation of D
  beside a 2:1 face. The same mechanism may act at a domain face where D is one-sided. Check it in the design.

## 8. How it will be verified

Lid cavity (Ghia, Re 100), developing channel and Poiseuille with 'wall' faces, a slip half-domain against the full
symmetric problem, a pressure-driven channel against the body-force one, inflow/outflow with an immersed sphere and
refinement around it, parity with flow at lmax = 0, orders on uniform and graded meshes, np = 1, 2, 4, 8, CUDA. Give pass
numbers per gate.

## 9. Deliverable

`docs/amr_domain_bc.md`, at most about 400 lines: the decision per open item with its rejected alternative, the discrete formulas,
what changes per file, commit-sized work orders in order (each with model role, gates with numbers, rough hours), what the
first landing refuses, risks. Order the work so that something useful lands early. Mark every claim you did not derive or
measure. Flag any question that is the user's preference.

## 10. Out of scope

Heat and mass transfer, multiphase, moving walls inside the domain, turbulence inflow, code, changes in `flow` or `core` (name
them if needed; each needs its own approval).
