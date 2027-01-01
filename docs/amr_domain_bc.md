# Boundary conditions on the domain faces (ROADMAP E2): design

Architect note, 2026-12-27, for branch `momentum`. Brief: `docs/briefs/domain_bc_design.md`. Code is quoted at `65d09dc`.
Marks: **[M]** measured for this note, **[D]** derived here, **[R]** read in code or docs, **[U]** not verified.
The measurements come from small numpy models (2D, direct solves) written for this note and from the real
`flow.SolverColocated`; no amr code was changed. §8 lists what they do not cover.

**Decided by the user, 27 Dec 2026 (Desk cards, both verified). They override the defaults below:**
- **Q1 = A** (`amr-pressure-face-name`): a new public type `'pressure'` beside `'outflow'`.
- **Q2 = B** (`amr-wall-pressure-rule`): **linear extrapolation of the wall pressure is the default** in amr (§4.4: predictor only,
  `φ` still copied); `diagnostics.set_wall_pressure('copy')` keeps flow's rule for the parity tests until flow changes, which
  needs its own card. Consequences: WO2 implements both rules with `'linear'` as default; G1 and every parity case run with
  `'copy'`; G5 and G6 run with both, and with `'linear'` G5 asks `p` L2 order >= 1.8 on uniform meshes.
- `flow` takes the rule over later (trs2-peclet, own card), so WO2 also delivers, in this note: the rule as built (faces, corners,
  what each multigrid level sees); results with advection and with a cut cell at a wall; a test of the first step from `p = 0`
  and of a restart through `set_pressure` (`p_1` and `p_2` always of one time level, the ghosts refilled before the first gradient).
- One switch name for both packages: `set_wall_pressure('linear' | 'copy')`. New public name: it goes on the landing card.

## 1. Problem and scope

`Flow` is triply periodic. This note adds, per domain face, the types `periodic`, `wall`, `inflow`, `outflow`, `slip` with
flow's spelling, plus a prescribed pressure value on open faces, on uniform and graded octrees, with immersed solids,
single-rank and distributed, on host and device.

In scope: representation, discrete formulas, null space, preconditioners, API, refusals, work orders, gates.
Out of scope: heat and mass transfer, multiphase, walls moving inside the domain, turbulent inflow, convective outlets,
changes in `flow` or `core` (§7 names the one wanted in `flow`).

## 2. Constraints and invariants

1. **A periodic run stays byte-identical**: `python/state_hash.py --check` unchanged, and no measurable GPU cost.
2. **ABC approximate projection, never Rhie–Chow. Pressure and forces stay inside the implicit predictor.**
3. One shared flux per interior face; `L = D_std·G_face`; quadratic C/F scheme is the default, its delta gated per face.
4. With the R1 gradient `V_i (Gp)_i = Σ_faces A dir p_f`, the box momentum balance must close with the boundary fluxes.
5. At `lmax = 0` every condition agrees with `flow.SolverColocated` to solver tolerance. The one exception is the outlet (§4.3).
6. No environment variable changes a result; physical units only; the step runs on the device. Host builders at setup are
   allowed (the distributed path uses them today).
7. The sum in 4 needs `Σ_faces A dir = 0` over all six sides, so a domain face contributes to `G` like any other face.

Notation: cell `i` touches domain face `F` with outward normal `n`, width `h` normal to `F`, area `A`, openness `α`, volume `V`.
`g` is the ghost of `i` behind `F`. `u_b`, `p_b` are the prescribed values. `s`, `c` define a fill `f_g = s·f_m + c`.

## 3. The decisions in one table

| Item | Decision | Rejected, and why |
|---|---|---|
| a. Representation | Extra **domain ghost slots** after the MPI ghosts, served by the existing resolver seam; filled by a surface kernel | Face records with neighbor −1: a branch in every hot kernel and a second set of ±2 closures. Folding everything into coefficients: constants differ per field and component |
| b. Conditions | flow's formulas for wall, inflow, slip. `φ` and `p` copied at them | Linear pressure extrapolation at walls: more accurate, but breaks parity with flow (§4.4, question Q2) |
| c. Pressure drop | Pressure **value on the open faces**, held at the face plane, both ends | Jump on a periodic axis: identical to `set_body_force(Δp/L)`, so it adds nothing |
| d. Null space | Singular only when no face is open. Components checked one by one | One global switch: wrong when a pocket has no open face |
| e. Ghost projection | Allowed when its ±2 reach stays clear of domain faces, else the aperture projection with a notice | New one-sided closures at domain faces: a separate derivation, not needed for the first uses |
| f. Velocity MG | Galerkin `MomentumMG` on the folded operator, unchanged. Staircase variant refused | Rediscretized levels with domain faces: more code for the ablation path only |
| g. Backflow | flow's implicit damping, `β = 0.2`, on `outflow` faces, all three components | Normal component only (flow): needs three operators; no difference measured |
| h. MG stages | Pass the per-face types through and remove the two throws, in the distributed work order | Leaving the throw: the stage policy is ON by default, so larger np would fail |

## 4. Design

### 4.1 Representation: `DomainGhosts`

New header `domain_ghosts.hpp`. Slot layout of every extended field: `[0, n)` local, `[n, n+nMpi)` MPI ghosts,
`[n+nMpi, nExt)` domain ghosts. With no non-periodic axis the class is not constructed and no resolver is installed, so the
single-rank periodic path is the code of today.

**Resolver.** It wraps the existing one (`LeafHalo` when distributed, the local `find` otherwise). For a probe at global
fine coordinate `p` with domain size `E`:

1. Wrap `p` on periodic axes as today.
2. Count the non-periodic axes on which `p` is outside. None: pass on. Two or more: return −1.
3. One, on face `F`: reflect, `p' = −1 − p` (low face) or `p' = 2E − 1 − p` (high face). Resolve `p'` to a leaf slot `m`.
   `kPending` propagates unchanged.
4. Return the slot registered under the key `(m, F)`, or −1 if there is none.

**Registered slots.** For each leaf `i` (local or MPI ghost) touching `F`, in slot order, then face order `-x,+x,-y,+y,-z,+z`:
- *layer 1*, key `(i, F)`: the mirror image of `i` itself;
- *layer 2*, key `(m2, F)`: `m2` is the leaf that the upstream probe from layer 1 reaches, i.e. the point one fine cell
  beyond `i` going inward, at the lower transverse corner of `i`. It is needed for the second-order upwind value at inflow.

Duplicate keys share one slot. Registration is repeated after each round of the `prepareDistributed` fixpoint (surface cost).
An MPI-ghost leaf needs its own domain ghosts, because a local cell reads the upstream value beyond that neighbor.

**Metadata.** `level(g) = level(m)` and `lo(g)` is the mirrored `lo(m)`. The SDF value, fluid flag and regular flag are
copied from `m`; `α` rows are copied with the two sides of the normal axis swapped. A layer-1 ghost always has the level of
its cell, so **a domain face is never a coarse/fine face** [D].

**SDF samplers** (`faceFrac`, `makeBinaryOpenFn`) sample beside the face centre. They get the user function wrapped as
`sdf(reflect(x))`. At a domain face both sides then see the inner cell's sample, as in flow [R], and the user function is
never evaluated outside the box. The wrapper is installed only when an axis is non-periodic.

**Fill.** `syncVel` and `syncScalar` do the MPI exchange, then `fillDomain(field, rule)`: one `parallel_for` over the domain
slots, `f(g) = s(g)·f(m(g)) + c(g)`. There are three rules with their own `s, c`: velocity component, pressure `p`, increment `φ`.
`syncScalar` takes the rule as an argument, because `p` and `φ` differ at open faces.

**Coarse/fine closure at a wall.** `cfAppendStencil` must not use a domain ghost as a tangential sample. One test,
`isDomainGhost(nb)`, treats it as a refused side, and the existing one-sided closure takes over. `D` and `G` share the
emitter, so `G` remains the matching transpose. In the dense quadtree model a refined patch against a wall gives `u` in L2 at
order 1.95 and 1.89 (N = 32→64→128); the same patch away from walls gives 2.05 and 1.91 [M]. The pressure error stalls in
both cases (L2 0.66 against a wall, 1.49 away from it, at N = 128). That is the known seam defect of `D`
(`docs/briefs/seam_momentum_verdict.md`), not a wall effect [M].

**Seam terms of the quadratic scheme at a wall** (`amr_seam_tangential_split.md`, 30 Dec 2026). No sample of them lies behind a closed
face, and the seam split is left out ON a closed face: its flux is prescribed. With the split there, one coarse layer between a wall and
refined cells let a velocity of 0.10 through the wall (random field of size 1, after one projection). Gate: `test_seam_beside_wall` in `amr_domain_bc`.
Rejected: a mirrored split. Consequence, not measured: such a layer keeps the part of the odd-even source that the split would carry to the wall face.

**Seam upstream records** (`seam_recon.hpp`) that would read a domain ghost are withheld; the raw upstream value is used.

**Builders.** Device assembly cannot resolve ghosts, so runs with a non-periodic axis use the host builders. In `flow.hpp`,
replace the tests on `dist_` that mean "extended slots exist" by `extended()` = `dist_ || domain ghosts exist`. Tests that
mean "communicate" stay `dist_`. Go through all 47 occurrences and list each choice in the commit message.

### 4.2 Discrete conditions

Ghost fills (layer 1 and layer 2 alike unless stated; `m` is the mirrored leaf):

| Type | normal velocity | tangential velocity | `p` | `φ` |
|---|---|---|---|---|
| `wall`, `inflow` | `2u_b − u_m` | `2u_b − u_m` | `p_m` | `φ_m` |
| `slip` | `−u_m` | `u_m` | `p_m` | `φ_m` |
| `outflow`, `pressure` | `u_i`, both layers | `u_i`, both layers | `2p_b − p_m` | `−φ_m` |

`wall` is `inflow` with `u_b = 0`. A moving lid is `inflow` with a tangential velocity, as in flow.

**Viscous term.** Eliminate the ghost column at assembly. For the stored signed coefficient `a_g` (it already contains
`rscale` in cut rows): `diag += s·a_g`, then `rhs −= a_g·c` each step, and drop the column. This is the two-point flux over
`h/2` at walls and inflow, and zero flux for zero-gradient components.
`slip` has `s = −1` for the normal and `+1` for the tangential components, so the diagonal differs per component. Only then
build `diag_[c]`, one per distinct axis; `momOp_` is copied as a struct with its `diag` View replaced (no change in core).

**Advection.** The kernels stay as they are and read filled ghosts. After `buildFou`, a surface kernel folds the entry `k` of
each domain face: `advDiag(i) += s·advCoef(k)`, `rhs −= advCoef(k)·c`, `advCoef(k) = 0`. At wall and slip faces `uf = 0`, so
the entry is zero and the fold is the same for all components. `deferredSou` reads both ghost layers.

**Divergence.** `u_f = ½(u_i + u_g)`: gives `u_b·n` at wall and inflow, 0 at slip, `u_i·n` at open faces.

**Laplacian.** Wall, inflow, slip: the face is skipped. Open: Dirichlet at the face plane, `bcDiag += αA/(h/2)`.

**Advecting field.** `uf = ½(u_i + u_g) − (φ_g − φ_i)/h` from the same fills. At an open face this is `u_i + 2φ_i/h`, so
`D(uf) = D(u*) − Lφ` holds exactly and `div(uf)` drops to the solver residual [D]. Advect with this projected value on the
open face too, so that mass is conserved.

**Pressure gradient.** `p_f = ½(p_i + p_g)`: `p_i` at closed faces, `p_b` at open faces.
With `φ_f = φ_i` closed and `0` open, `G` is the negative transpose of `D`, and `‖Gφ‖² ≤ ⟨φ, −Lφ⟩` still holds, so the
projection does not increase the kinetic energy [D].

**Rotational update.** `p += (ρ/dt)φ − μ D(u*)` in every cell, unchanged; then refill the ghosts.

**Order.** Steady manufactured Stokes flow in a closed no-slip box, uniform grids up to N = 128 [M]:

| Wall rule for `p` | `u` max / L2 at 128 | order | `p` max / L2 at 128 | order |
|---|---|---|---|---|
| copy (flow's, chosen) | 6.15e-4 / 3.95e-4 | 2.0 / 2.0 | 1.50e-1 / (see text) | 1.0 / 1.0 |
| linear extrapolation in the predictor only | 6.12e-4 / 3.95e-4 | 2.0 / 2.0 | 6.40e-3 / 1.75e-3 | 1.9 / 2.0 |

L2 of `p` with copy is 5.29e-2 at N = 128 and 7.95e-2 at N = 129. Its error is an odd-even staircase of size `O(h ∂p/∂n)`.
If `∂p/∂n = 0` at the wall, `p` is second order with copy as well [M].

### 4.3 Open faces, and why flow's outlet is not carried

flow sets `φ = 0` at the ghost centre, half a cell beyond the face, and copies `p` into the ghost [R]. Two reasons against it:

- Its steady state depends on `p` only through a gradient that is unchanged by `p → p + const`, so **no outlet pressure can be
  held** [D]. In a developing channel at Re = 100 the outlet cell read 0.159 with flow's form and 0.0039 with the face value at step 120 [M].
  Item c needs a held value.
- On a graded mesh `h/2` differs per leaf, so the plane `φ = 0` would be stepped [D].

Consequence for parity, steady channel, Re = 100, length 3H [M]:

| H (cells) | max Δu, whole channel | max Δu, first half | max Δp, first half |
|---|---|---|---|
| 8 | 1.9e-3 | 6.6e-5 | 3.5e-4 |
| 16 | 3.8e-3 | 1.7e-6 | 1.0e-5 |
| 32 | 5.0e-3 | 6.1e-7 | 7.7e-7 |

The difference sits in the last H before the outlet. Outflow parity is therefore gated on the first half only.

flow replaces the advecting velocity on the outlet face by a copy of the inner face, because the raw value had blown up. The
model stays stable with the raw projected value at Re = 100 and 1000, dt from 0.5 to 20 cell units, and in a backward-step
flow with reverse flow of up to 0.73 through the outlet [M]. flow's register mentions a fill that wrapped the inlet plane onto
the outlet; that this caused the blow-up is a guess [U]. WO4 carries a gate on it.

**Pressure-driven flow.** Give both ends a pressure. Starting from `p = 0` the pressure field needs hundreds of steps to
appear: after 400 steps it was still off by 0.5 on a drop of 16 [M]. So add the **pressure lift**: before the first step, and
whenever `p_b` changes on a face, solve `L q = 0` with `q = Δp_b` on the open faces and add `q` to `p`. The right-hand side
is `−αA/(h/2)·Δp_b/V` in the open cells; operator and solver are those of the active projection. Skip the lift when the user
has called `set_pressure`. With the lift, pressure-driven and body-force channel agree to 2.0e-14 at each of 400 steps [M].

**API.**
```
set_domain_bc(face, type, velocity=(0, 0, 0), pressure=0.0)
face: '-x' '+x' '-y' '+y' '-z' '+z'      type: 'periodic' 'wall' 'inflow' 'outflow' 'slip' 'pressure'
```
- `pressure` = zero-gradient velocity with `p` held, flow allowed in either direction, no backflow damping.
- `outflow` = the same condition with backflow damping, `p_b` default 0. Damping on a pressure inlet would be a spurious drag,
  hence two types. The name `pressure` is question Q1.
- Before `set_solid`. Afterwards a value may change on a face of unchanged type; a type change raises (NAMING canon).
- `velocity` with `outflow`, `pressure`, `slip` or `periodic`, and `pressure` with a closed type, raise if non-zero.

### 4.4 Wall pressure: the default and the alternative

Default: copy, which is flow's rule and keeps parity. The cost is first-order wall pressure where `∂p/∂n ≠ 0`, for example a
body force normal to a wall: a fluid at rest then shows a staircase of 1.6e-2 at N = 32 and, for odd N, a spurious velocity of 7e-6 at N = 33 [M].

The alternative is linear extrapolation in the predictor only, `p_f = 1.5 p_i − 0.5 p_inner`, with `φ` still copied. It is
exact for the fluid at rest and second order. It also passed the stability test: spectra of the full linear step
map without advection, `ν dt/h²` from 0.1 to 1e4; walls, slip, channel and pressure ends on uniform grids, walls on meshes refined
at random up to three levels. For both rules all eigenvalues are below 1, the largest 0.9962, except neutral modes at exactly 1 [M]:
the pressure constant, an odd-even pressure that `G` does not see (risk 9), and plug flow between open ends and slip sides.

Provide it as `diagnostics.set_wall_pressure('copy' | 'linear')`, default `'copy'`. If the inner neighbor is missing or on
another level, use copy for that cell. Extrapolating `φ` too is rejected: it breaks the energy bound of §4.2 [D].

### 4.5 Null space

- **No open face**: singular, mean removal per connected part (below). Also check the net prescribed flux and raise, with the numbers, if
  `|Σ Q| > 1e-10 Σ|Q|`, using openness-weighted areas.
- **At least one open face**: `pcg_.setSingular(false)`; `setRemoveMean(false)` on all levels; `gpProject` becomes a no-op.
- **Connected parts of the fluid**, i.e. cells joined through faces of openness > 0 (`fluid_parts.hpp`). A part without an open
  face has its own free pressure constant, also in a box without any open face, periodic or closed. As built, for the aperture
  projection on a single `Octree`: with two or more parts the pressure solve removes the volume mean of each part instead of one mean over
  all fluid cells, on level 0 only: in MG-PCG from the right-hand side, the residuals and the iterate, in the plain V-cycles from
  the iterate (they never removed a mean from the right-hand side). The coarse levels keep their one mean. One mean for all parts
  is not a projection onto the range of the operator, and the run diverged. With one part the code path is the old one, bit for
  bit. A part whose prescribed fluxes do not balance is rejected ("sealed inlet pocket", flow's rule).
  - Not built: open faces (WO4). A part that touches one has no free constant and must be left out of the labels.
  - Not covered: a `DistributedOctree`, at one rank too. The labels are not joined across blocks, and its solve still removes one
    mean. With two or more parts the aperture projection diverges there (two wavy slabs, 16³: max u 1.9e13 after the first step at
    np 1), and `step` throws on every rank. The limit: the solve ended with a residual norm above 1e3 times the one it started from
    and above 1e-10 |u*|/h (`divergence_guard.hpp`), or the velocity is not finite. A healthy solve never raised its
    residual in the ctests; the diverging one raises it by 3e4 to 1e16. With a limit of 5 to 10 pressure iterations the rise stays
    smaller, and the run ends at the velocity instead, within 10 steps in the cases tried. The plain V-cycles do not diverge there.
  - Accuracy, each part against itself alone after 200 steps (`tests/test_amr_fluid_parts.cpp`): with MG-PCG u and p to 1e-13 or
    better; with the plain V-cycles u to 2e-13 and p to 2.4e-12 (not 1e-12), the wavy slabs in both.
  - **Open fault of the aperture path, older than this branch: two parts joined by a pore smaller than a cell.** It needs cells with
    a solid center and open faces beside the pore, and a force across the plate. 16³, walls on y, a plate from y = 0.30 to 0.62 with
    a hole of radius 0.0015 (openness 1.15e-3, one part), force (1, 0.5, 0): max u 321 after the first step and 69 after 60, against
    0.02 and 0.35 with the plate sealed. The divergence of cells with a solid center is dropped, so each side has a net source.
    Sealed, the mean of each part removes it; joined, the solve drives it through the pore. With the plate sides on cell faces there
    are no such cells and the same pore gives 0.02 at the first step. A periodic box on main does the same (349 at the first step).
    The ghost projection (AUTO) gives 0.35. The solve converges, so the check of the solve in `step` does not see it. Not repaired; since 30 Dec 2026 `step` also bounds the velocity (§4.6).
  - The ghost projection solves one part only, see §4.6.
- **Bottom solver**: flow allows the automatic agglomerated bottom only for the singular operator, since its divergence floor
  rose from 8e-8 to 2e-5 on a 128×32×32 inflow/outflow channel, "suspected float round-off" [R]. amr's operators are FP64 and
  `AmgBottom` handles an anchored operator [R]. **Allow it here**, subject to gate G9. If G9 fails, take flow's rule.

### 4.6 Ghost projection

Allowed if no overlay row of a cut cell reaches a domain ghost within ±2 cells. `buildGhostOverlay` reports such a row as a
band violation; an explicit request throws, and since 30 Dec 2026 AUTO throws too (below). On a sphere at finite Re the two projections differ by 0.24 % [R]. The mixed-level sampled band refuses any
chain or cloud that touches a domain face. `findPocketCells` must skip neighbors `j ≥ n`.

**Two or more parts.** The ghost projection solves the pressure of every component of the BINARY graph (a face joins two cells if
both centers are fluid) with more than 64 cells (`PocketCells::kMaxPinned`, about 4 × 4 × 4 cells, a region the grid resolves), each
with a constant of its own (`gpProject`), and pins the smaller ones (`findPocketCells`; if none is larger, all but the largest). A
component that wraps around the box along the periodic axes counts as one of more than 64 cells, whatever its size. Until
31 Dec 2026 it solved only the largest one (on a `DistributedOctree` all of them, with one constant together): in a periodic box a separate channel flowed without a pressure, and between closed faces
such a solid was refused. The refusal stands, as several large parts between closed faces have not been validated:

- With a closed face, two components have more than 64 cells or wrap around the periodic axes: AUTO and an explicit request throw, and name `set_ghost_projection(False)`.
  This refuses more than until 31 Dec 2026 in a box that is thin and periodic along z: every closed void of the plane then wraps through z,
  so three touching cylinders between walls, which enclose a void of 10 cells, are refused at 32 cells across (they ran before, with that void pinned). At 64 cells across the void has
  more than 64 cells and was refused before too. Where such a void does not matter, fill it as solid in the SDF, with the single cells left at
  the contacts: at 32 cells across the mean velocity outside the void is then the former one in all 9 printed digits.
- Otherwise the ghost projection is used. This holds also for two real parts of the fluid of
  which the smaller one is that small and closed, e.g. a sealed cavity of 4 × 4 × 4 cells: it has no pressure of its own, and a body force
  drives a slow creep in it. Take the aperture projection where such a cavity matters.

The count is in cells (leaves), not volume. The components are not the parts of §4.5: a plate thinner than one cell, centered in a layer
of cells, leaves one part of the aperture geometry but two components.

Measured with such a plate (half thickness 0.3 h, centered in a layer of cells, walls on y):

| Case | Ghost projection (AUTO before the size rule) | Aperture projection (AUTO until 30 Dec 2026, now by name) |
|---|---|---|
| 24×24×4, cylinder in the smaller channel, advection, 150 steps: mean u of that channel | 4.75e-2 | 6.289e-2 |
| the same channel alone | 6.56e-2 | 6.288e-2 |
| 16³, force (1, 0.5, 0): pinned cells; `div(uf)` | 1792 of 4096; 2.2 | none; 4e-9 |

The smaller channel lost 28 % of its velocity. The former rule, which counted the parts of the aperture geometry, was also too strict:
in one of six packings of 100 spheres (48³) a single trapped cell of 59611 made an explicit request throw.

**AUTO does not choose the aperture projection with closed faces (30 Dec 2026).** Until then it did, with a notice, and this note called that
safe. It is not: where solids touch or leave narrow gaps the aperture projection can diverge, or give a wrong velocity without an error.
Beds of 60 touching spheres with walls on y, 12, 16 and 24 cells across, 3 beds each, dt 0.01, 600 steps: 8 of 9 runs grow, one of them with
a steady mean velocity while max u goes from 0.058 to 0.197. Two faults are known: the flux from a fluid cell into a solid-centered one is
counted on one side only, and the ghost gradient reads a neighbor through a closed face. Until they are repaired:
- With any closed face, `setSolid` throws under AUTO where the ghost projection cannot be used. This refuses valid cases too: every solid
  within two cells of a closed face, e.g. one sphere near a wall or a solid that touches it, and two regions that each have more than
  64 cells or wrap around the periodic axes.
  `set_ghost_projection(False)` still runs them; check the result under refinement.
- In a periodic box AUTO took the aperture projection with a notice when the finest band was too thin. Since 31 Dec 2026 `setSolid` throws
  there too, and asks for a wider layer of finest cells. With closed faces the same message is given where a level boundary is the cause.
- `set_ghost_projection(False)` writes one line about this limit to stderr at every `setSolid`.
- The mixed-level cut band can blow up on such beds as well: with cut cells of several levels `setSolid` throws unless
  `set_ghost_sampled(True, accept_unstable=True)` was called (31 Dec 2026).
- Each refusal is lifted when the repair of that scheme has passed its gates.
- `step` throws when the norm of the velocity exceeds 100 times ‖u at the start‖ + (Σ dt |f|/ρ + U) √V, U the largest speed prescribed
  at a domain face so far (`VelocityBound`). The former check saw only the pressure solve of one step and non-finite values; in these runs every
  pressure solve converges, so it did not act even at max u 1e143. A wrong velocity below the bound is not detected.

### 4.7 Preconditioners and distributed stages

- `AmrPoisson`, `FvFaceEmit`, `AmrMultigrid`, `DistributedFlowMultigrid`, `DistributedStage`, `ReplicatedTailStage`: replace the single `bool periodic` by
  `DomainFaces{type[6]}` with values `Periodic`, `Neumann`, `Dirichlet`. The test for a domain face uses **global** fine coordinates
  (`frameShift` and global size), on every level. Keep the `bool` overloads: `true` maps to all periodic, `false` to today's Dirichlet.
- Remove the throws in `distributed_flow_mg.hpp` (769-771) and `mg_stage.hpp` (170-173); `mg_stage.hpp` 234 passes the types on.
- `MomentumMG` is built from the folded operator. With slip, build one hierarchy per distinct diagonal, at most three. Ghost columns are dropped as when distributed.
- `Flow`'s types decide. `Flow` periodic on an axis where the `DistributedOctree` is not: raise. The opposite is allowed
  (balance then refines a little more than needed).

### 4.8 Backflow and momentum balance

`set_backflow_stabilization(beta=0.2)`. In each cell at an `outflow` face, all components:
`advDiag += β ρ |min(uf·n, 0)| αA/V`. An energy bound needs `β ≥ ½` [D]; 0.2 is flow's value. In the backward-step runs
`β` = 0, 0.2 and 0.5 were all stable, and normal-only against all components changed `max|u|` by less than 1e-3 [M].

`diagnostics.boundary_fluxes()` returns per face the mass flux and the force vectors: pressure, viscous, convective,
backflow. They are taken in the step, at the states the equations use. With all-fluid cells they satisfy
```
ρ Σ V (u^{n+1} − u^n)/dt = V_box f + Σ_F αA [ −n (p_f^n + (ρ/dt) φ_f) + μ (u*_g − u*_i)/h − ρ (uf·n) u_adv ] − backflow
```
where `u_adv` is the FOU value of `u*` plus the lagged second-order correction. With solids, the remainder is the force on them.

### 4.9 What is refused, with a message naming the face

One face of an axis periodic and the other not; fewer than two leaves across a non-periodic axis; unbalanced net inflow without
an open face; sealed inlet pocket; explicit ghost projection or sampled band reaching a domain face; staircase velocity MG with
domain faces; `set_domain_bc_profile` until WO6; more than one rank until WO5.

### 4.10 As built (WO2): the wall pressure rule, and what it gives

**The rule.** At a `wall` or `inflow` face the predictor's `−∇pⁿ` uses a ghost value `p_g = 2 p_1 − p_2` (`p_1` the cell at the face,
`p_2` the next one inward), so that the face value `½(p_1 + p_g)` is `1.5 p_1 − 0.5 p_2`. `diagnostics.set_wall_pressure('copy')` takes
`p_g = p_1`. The switch acts at the next step; no operator depends on it.

- **Faces.** `p_g = p_1` under both rules where `p_2` is solid, decoupled (a pocket cell) or of another octree level, and at `slip`
  faces, where the mirror image is exact. An `inflow` face, a lid included, follows the wall rule.
- **Second ghost layer.** It holds a copy of its mirror cell. No pressure gradient reads it.
- **Cut cells.** Their one-sided gradient (`1.5 p_i − 2 p_j + 0.5 p_k`, away from the solid) reaches the ghost when the cut cell is the
  second one from the wall. With `linear` it reduces to `p_i − p_1`, exact for a linear pressure. With `copy` it gives
  `1.5 (p_i − p_1)`, half too large where `∂p/∂n ≠ 0` [D]. flow should check this case when it takes the rule over.
- **`φ`** is copied under both rules. The projection and its energy bound (§4.2) do not change.
- **Edges and corners.** There is no ghost behind an edge or a corner of the box. A cell there has one ghost per closed face, each
  extrapolated along its own normal.
- **Time level.** The ghosts are filled at the start of each step, just before the gradient, from the pressure of that moment:
  after a step, a `set_pressure` or an adaptation alike, `p_1` and `p_2` belong to the same time level.
- **Multigrid.** No level sees the rule. The pressure hierarchy has zero flux at every closed face on every level, the levels below
  the root brick included. The momentum hierarchy starts from the viscous operator with the ghost columns folded into the diagonal
  (velocity rule only), and its coarse levels are Galerkin products of that. The upwind entry of an `inflow` face is folded into the
  operator each step, but the preconditioner does not contain it, as it contains no advection elsewhere.

**Results** (`tests/test_amr_domain_bc.cpp`, `tests/study/amr_lid_cavity.py`, `tests/study/flow_parity`; one rank, one thread, double):

| Check | `linear` | `copy` |
|---|---|---|
| G1, parity with flow, 20 steps, advection on: lid / slip side / plug flow, max Δu; max Δ(p − mean) | not comparable | 1.7e-13 / 3.2e-13 / 1.2e-13; at most 4.0e-13 |
| G2, lid cavity Re 100, 64²×4, against Ghia et al.: rms u, v | 0.00203, 0.00444 | 0.00203, 0.00444 |
| the same, steps until the largest change per step is below 1e-6 | 188 | 364 |
| the same, `div(uf)` | 1.5e-13 | 1.6e-13 |
| G3, Poiseuille, deviation / (GH²/μ) | 2.9e-16 | 2.9e-16 |
| G4, half channel against full, plug flow in and out, advection on, max Δu/U | 8.8e-15 | 1.1e-14 |
| G4 with a sphere cut by the slip face (21 cut cells there), max Δu/U | 9.3e-15 | 9.4e-15 |
| Fluid at rest under a force normal to the walls, 15 cells, max abs(v) after 10 steps | 1.0e-17 | 1.9e-3 |
| Lid on each of the six faces in turn, largest difference in u | 2.2e-16 | 2.2e-16 |
| Graded cavity, refined during the run against from the start, max Δu; `div(uf)` | 2.5e-6; 1e-14 | 1.1e-5; 1e-14 |

- **Cut cell at a wall, advection on.** A sphere sticks out of the lower wall of a body-force channel; reference: the same walls made
  part of the solid in a taller periodic box, both with the aperture projection. Mean velocity after 40 steps differs from the
  reference by 4.41e-3 at N = 16 and 1.15e-3 at N = 32 (order 1.9) with either rule. The rules differ from each other by 2.2e-5
  and 2.2e-7 (relative). The reference has its own error, so this shows consistency and not the error of either.
- **First step from `p = 0`.** Both rules give the same bits, since every ghost is 0. From the second step on they differ
  (3.4e-2 in u in a lid cavity with a body force).
- **Restart** (`set_velocity` + `set_pressure`, linear rule). Without advection the run continues bit for bit. With advection it does
  not (7.4e-4 in u three steps later in the test case): the projected face velocity `uf` is not part of the saved state, so the first
  step advects with `½(u_i + u_j)`. This has nothing to do with the walls.

**Other points of the build.**

- `div(uf)` is at solver tolerance only without cut cells. With them `diagnostics.divergence_norm_face()` also reads large on a fully
  periodic box: 0.10 for a sphere on 16³ with the aperture projection, against 0.14 for the cell divergence. Not examined further.
- The balance of the prescribed velocities is checked per connected part of the fluid: in `set_solid`, and before the next step after
  a velocity has changed. A part with unbalanced flux in a closed box is refused even if the total balances.
- `set_solid_spheres(periodic=True)`, the default, applies the minimum image along the axes whose two domain faces are periodic
  only (WO3): a sphere that sticks out through a closed face leaves no solid at the opposite one. `periodic=False` never wraps.
- `outflow` and `pressure` raise until WO4. A `Flow` on a `DistributedOctree` with a closed face raises at any rank count until WO5.
- Parts of the fluid: the accuracy per part and an open fault of the aperture projection at a pore smaller than a cell are in §4.5.
- Not covered here: orders of accuracy, large time steps and graded meshes with a manufactured solution (G5, G6 in WO3); GPU (WO7).

### 4.11 As built (WO3): orders, stability, a refined lid corner

One rank, one thread. **G5** (`tests/test_amr_domain_orders.cpp`): `u = sin²πx sin 2πy`, `v = −sin 2πx sin²πy`,
`p = cos(πx+0.4) cos(πy+0.7)`, walls on ±x, ±y, periodic along z, `μ = ρ = 1`, N = 32, 64, 128. `Flow` has a uniform body force
only, so the force per cell goes in through the state, `uⁿ + (dt/ρ) f` before each step, which is the same right-hand side. The
C/F correction of the viscous operator also reads `uⁿ`, so the patched mesh runs outer iterations. The two routes agree for a
uniform force (du/U 5e-13 uniform, 3e-8 patch).

| mesh, wall rule | order of `u` (L2) | order of `p` (L2) |
|---|---|---|
| uniform, `linear` | 2.001, 2.000 (≥ 1.9) | 1.995, 1.998 (≥ 1.8) |
| uniform, `copy` | 2.001, 2.000 (≥ 1.9) | 1.59, 1.55 (≥ 0.9) |
| patch at a wall, `linear` | 1.977, 1.982 (≥ 1.8) | not gated, not steady |
| patch at a wall, `copy` | 1.975, 1.981 (≥ 1.8) | not gated, not steady |

The pressure keeps a slow algebraic tail on every mesh. With `copy` on the uniform mesh it moves the orders (1.52, 1.79 after up to
330 steps instead of 100). On the patched mesh it is large: at N = 32 the `p` error rose from 0.092 after 500 steps to 0.133 after
2800, against 0.008 on the uniform mesh, while `u` moved by 1 %. This is the seam defect of the pressure §4.1 names. The ctest runs
the uniform meshes; the patched one takes hours and is run by hand.

**G6** (`amr_stability_guard_domain`): walls and slip, both rules, five meshes (one with the refined patch against a wall),
`ν dt/h²` from 0.1 to 1e4. All 120 perturbation runs decay: after 100 steps at most 0.097 of the initial pressure norm and 0.047 of
the initial velocity, and the mean factor per step over steps 50-100 is at most 0.990. The steady states for `ν dt/h²` = 1, 100,
1e4 differ by at most 3.4e-12 of `max |u|` (limit 1e-8). A walled box under a uniform force alone is at rest, so the wall cases are
driven by the lid. With a sphere close to the walls AUTO throws (§4.6).

**Cavity with a refined lid corner** (`tests/study_amr_domain_cavity.cpp`, Re = 100, `linear`): 32 cells with the corner
x, y > 3/4 one level finer against uniform 64. In the corner the difference in (u, v)/U is 3.1e-3 (L2), 6.1e-3 (max), against
2.5e-2 and 8.2e-2 for uniform 32; in the rest of the box both give 5.1e-3 (L2) and 5.3e-2 (max).

## 5. Changes per file

| File (`include/peclet/amr/`) | Change |
|---|---|
| `domain_ghosts.hpp` (new) | `DomainFaces`, resolver wrapper, registry, metadata, fill records, `reflect` |
| `poisson.hpp`, `assembly.hpp` | per-face types in `boundaryDiag`, `forEachFaceNeighbor`, `FvFaceEmit` |
| `multigrid.hpp`, `distributed_flow_mg.hpp`, `mg_stage.hpp` | types passed to every level and stage |
| `cf_scheme.hpp`, `seam_recon.hpp` | refuse domain ghosts as samples |
| `cut_cell.hpp` | ghost metadata from the mirror; hand out the domain columns for folding |
| `ghost_projection.hpp` | band violation at domain ghosts; `j < n` in the pocket search |
| `flow.hpp` | registry in `setSolid` / `prepareDistributed`; fills in `syncVel`, `syncScalar`; fold kernels; null space; lift; diagnostics |
| `python/amr_bindings.cpp`, `packaging/_amr.pyi` | `set_domain_bc`, `set_backflow_stabilization`, diagnostics |

Cost [D]: periodic runs gain one test on an empty registry per sync. Non-periodic runs gain surface kernels of `O(N²)` in an
`O(N³)` step. `set_solid` uses the host builders, so setup is slower than periodic on a GPU; by how much is [U].

## 6. Work orders

Hours are elapsed time for an agent, including builds and gates but no queue waits. Basis: writing takes minutes per order;
a Python-module build took 129-149 s on 2-4 cores and a 101-test battery 604 s on 12 cores [M, job logs]. The full test build
has no measured time yet (its job was started with a 40 min estimate), and debugging time is a judgment. Total **10-15 h**, against 25-40 h in `AMR_STATE.md`.

**WO1. Per-face types in the pressure operators and multigrid** (engineer, 1-1.5 h). `DomainFaces` through `AmrPoisson`,
assembly and the serial multigrid. No caller uses them yet.
Accept: G0; new ctest `amr_domain_poisson`: manufactured Poisson with mixed Neumann/Dirichlet faces, order ≥ 1.9 uniform and
graded; host and device operators identical; MG-PCG iterations within 1.5× of the periodic case at 64³.

**WO2. Closed boxes, one rank** (engineer, 2-3 h). `DomainGhosts`; wall, inflow (lid), slip in all operators; reflect wrapper;
ghost-projection rule; refusals of §4.9; `set_domain_bc` binding and stub.
Accept: G0, G1, G2, G3, G4, and one test per refusal.

**WO3. Tests of the closed boxes on graded meshes** (spec-implementer, 1 h). Orders, stability, cavity with a refined lid corner.
Accept: G5, G6, registered in ctest. **→ First landing: WO1-WO3, 4-5.5 h.**

**WO4. Open faces** (engineer, 2-2.5 h). `outflow`, `pressure`, lift, null space per component, backflow, `boundary_fluxes`.
Accept: G7, G8, G9, G10, and G0 again.

**WO5. Distributed** (engineer, 2-2.5 h). Resolver around `LeafHalo`, fixpoint, stages, label propagation, rebalance and adapt.
Accept: G11; the `np8` label last.

**WO6. Velocity profile on a face** (spec-implementer, 0.5-1 h). `set_domain_bc_profile(face, array)`, flow's shape on the finest grid,
area-averaged over each leaf face; fills `c(g)` per record.
Accept: averaged flux equals the array's flux to 1e-13; Poiseuille profile at the inlet, `u` order ≥ 1.8.

**WO7. CUDA and cost** (engineer, 1-1.5 h). Accept: G12.

**WO8. Independent review and fixes** (reviewer, then engineer, 1-1.5 h). Scope: §4.1, folding, null space, the diff of WO2, WO4 and WO5.

**WO9. Documentation** (spec-implementer, 0.5 h). `CLAUDE.md`, `ROADMAP.md` E2, `README`, register entries: outlet value at the face plane;
no jump on a periodic axis; the wall-pressure rule as decided in Q2.

## 7. Verification gates

Solver tolerances 1e-12 unless stated. Lengths are in units of the channel height or box width.

| Gate | Test | Pass |
|---|---|---|
| G0 | Periodic runs: `state_hash.py --check`; whole battery | all hashes identical; no new failure |
| G1 | Parity at `lmax = 0` with flow, 20 steps, advection on: lid cavity 16², slip side, plug flow in and out (24×16) | max Δu ≤ 1e-9 U; max Δ(p − mean) ≤ 1e-8 ρU² |
| G2 | Lid cavity, Re 100, 64² × 4: Ghia centre lines | rms < 0.02; `div(uf)` ≤ 1e-9 |
| G3 | Poiseuille between walls, body force `G`. The discrete solution is `u_exact + G h²/(8μ)` in each cell [D] | max deviation from it ≤ 1e-10 GH²/μ |
| G4 | Half channel with slip against the full channel, advection on, developing | max Δu ≤ 1e-10 U |
| G5 | Manufactured Stokes in a no-slip box, N = 32, 64, 128 | `u` L2 order ≥ 1.9 uniform, ≥ 1.8 refined at a wall; `p` L2 order ≥ 0.9 uniform |
| G6 | `amr_stability_guard` with walls and slip, `ν dt/h²` up to 1e4, uniform and graded | perturbation decays; steady state independent of dt to 1e-8 |
| G7 | Pressure-driven against body-force channel, 400 steps, uniform, and graded away from the ends | max Δu ≤ 1e-10 U and `p` linear to 1e-10 Δp uniform; Δu ≤ 1e-8 U graded |
| G8 | Developing channel, Re 100, H = 16. Against flow at L = 3H, steady, first half; and L = 7H, dt = 0.5, 500 steps with the raw outlet face | Δu ≤ 1e-5 U; bounded, `u_max/U` in 1.45-1.55, in/out mass equal to 1e-10 |
| G9 | 128×32×32 inflow/outflow, automatic bottom | `div(uf)` ≤ 1e-9; else flow's rule |
| G10 | Momentum balance of §4.8, all-fluid, all face types, graded, advection on, every step | residual ≤ 1e-10 of the largest term |
| G11 | np = 1, 2, 4, 8: G2, G7, and inflow/outflow past a sphere with two levels, Re 20, 50 steps | np = 1 bitwise equal to single-rank; others Δu ≤ 1e-9 U; mass balance ≤ 1e-10 |
| G12 | CUDA against host for G2, G7, G11; periodic step time before and after, 128³ | Δu ≤ 1e-9 U; time within 1 % or the run-to-run spread |

What supports the numbers: the 2D model that uses exactly the formulas of §4.2 agrees with the real flow solver to 1.7e-13 (lid),
3.2e-13 (slip) and 6.3e-13 (plug flow in and out) in `u` over 20 steps [M], so G1 is reachable. With flow's outlet form it also
matches flow's channel to 7.3e-13 over 60 steps with advection [M]. The model also meets G3 (5e-16) and G4 (4e-14 over 40 steps) [M]. G7 on graded meshes and G11's bounds are expectations [U].

**Wanted in flow (not done here):** the outlet value at the face plane, a `pressure=` argument, and the lift. Then outflow
parity could be gated to solver tolerance too.

## 8. Risks and claims not verified

1. All models are 2D with direct solves. The 3D graded case, cut cells touching a domain face, and slip inside `MomentumMG` were not run.
2. Graded stability was tested without advection.
3. The spectra cover small grids (49 to 120 leaves graded, spot-checked on nine meshes at three time steps; up to 8×8 uniform).
4. That the serial octree balance does not wrap across the box was read from `faceNeighbor`, not tested.
5. No existing test was found that runs `Flow` on a non-periodic `DistributedOctree` (grep over `tests/*.cpp` and `python/test_amr.py`; the
   two non-periodic uses are octree and adapt tests). If one turns up, WO5 stops and reports.
6. A body force along an open face makes a constant `p_b` wrong by the hydrostatic part. Document it; no handling.
7. Outlet differences near the corner cells grow slowly with N (§4.3 table, whole channel). Keep objects at least one H upstream.
8. Host-builder setup time for large non-periodic GPU runs. If it hurts, device assembly for domain ghosts is a later order.
9. With pressure faces at both ends of an axis on a uniform mesh, the pressure `(−1)^i` along that axis is invisible to `G` and is
   neither damped nor amplified [M]. The periodic box with an even cell count has the same mode. It does not touch the velocity, and the
   lift avoids seeding it from a cold start. G7 therefore also gates the pressure.

## 9. Open questions

| | Question | Needs | Default until answered |
|---|---|---|---|
| Q1 (decided: A) | Public API: a sixth type `'pressure'`, or only `'outflow'` with `pressure=`, where damping must then be switched off for an inlet? | user preference (public name) | `'pressure'` |
| Q2 (decided: B) | Wall pressure rule: keep flow's copy (first-order wall pressure), or make linear extrapolation the default in **both** codes? Velocity order is the same; wall pressure and hydrostatics improve. | user preference (it changes flow's results) | copy, with the switch |
| Q3 | Should flow adopt the outlet value at the face plane and the `pressure=` argument? | user preference (scope) | no; parity on the first half |
| Q4 | Does the automatic bottom hold its divergence floor with open faces? | fact: G9 | allow it |
| Q5 | Is flow's outlet blow-up reproduced in amr with the raw face? | fact: G8 | raw face; if it blows up, copy the inner face for advection only and report |
