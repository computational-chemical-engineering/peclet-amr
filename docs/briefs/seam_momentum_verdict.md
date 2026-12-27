# Verdict: a momentum-conserving pressure gradient at 2:1 faces

Checks `seam_momentum_derivation.md`. Script: `tests/study/amr_seam_gradient_dense.py` (S below), an independent numpy
implementation. Its cf=0 and cf=1 step equals one step of the real solver from random (u, p) on a 16^3 asymmetric box to
4e-14 at nu dt/h^2 = 1e-9, 6e-13 at 1 and 4e-11 at 100 (`S code`, module `amr-health/build_health_host`, same
`cf_scheme.hpp` and `flow.hpp`). R1 is not in the solver yet, so its numbers are from S only.
Tags: [D] derived, [M] measured. Regular cells, isotropic, single rank. beta = nu dt/h^2.

| claim | verdict |
|---|---|
| C1 shared face value of G_std | CONFIRMED, on any 2:1 mesh |
| C2 the shipped gradient leaks | CONFIRMED; leak formula below |
| C3 R1 conserves momentum | CONFIRMED, also in every fallback branch |
| C4 truncation of R1 | CONFIRMED UNDER ADDED ASSUMPTIONS: tangential terms and one fallback branch are missing |
| C5 global second order | WRONG as stated. True for the error that R1 itself causes; the solution is not second order |
| C6 stability | no growing mode found; not proved |

**C1.** [D] One side of cell i contributes A_side (h_i/2) g = A_side (q - p_i), with q = p_i + (h_i/2)(p_j - p_i)/d the linear
interpolation to the face, symmetric in i and j. The two p_i terms cancel because both sides have equal area. This holds
for any number of 2:1 sides per cell. [M] Largest entry of sum_i V_i G_std: 2e-15 on 10 meshes (2 to 6 levels).
It needs all sub-faces open: grad3 averages over the open sub-faces only, so a closed sub-face changes the areas.

**C2.** [D] Both reasons are right. With equal weights 1/2, the second one alone leaks h^2 (p_C* - p_C) per sub-face.
Per sub-face, with s = +1 if the coarse cell is on the + side of the fine cell:
  leak = s h^2 (p_C* - p_C) + O(h^4), where the first part is O(h^3) and cancels over the four sub-faces of a coarse face.
  Mean over the four: s h^4 [ (p_t1t1 + p_t2t2)/8 - (3/8) p_nn ]; -1/8 instead of -3/8 if the coarse cell has fine cells
  on both sides of this axis. So a smooth p leaks O(h^2) per unit seam area.
[M] Total leak / formula: 0.92, 0.98, 0.995, 0.999 (2D, x, N = 16 to 128); 0.95, 0.99 (3D, x, N = 16, 32); -3/8 and -1/8 exact for
p = x^2. Largest entry of sum_i V_i G_ship: 0.17 to 2.7 h^2.
The formula is NOT the size seen in practice: see C5, the leak acts on odd-even pressure and then does not vanish with h.

**C3.** [D] cfAppendStencil depends on (coarse, fine, axis) only, so both cells get the same p_C* in every branch
(two-sided, one-sided, raw, finer-neighbour average). Stronger: G_R1 along axis a IS the matrix of D_quad acting on component a.
[M] max |G_R1 - D_quad| = 1.2e-16; momentum entries <= 6e-15, on meshes with one-sided and raw branches too.
"Same interpolation as D" fails at a withheld face (cut neighbour): D uses 1/2, 1/2 there and G 2/3, 1/3. Momentum stays exact.
For R1 the gate must stay per face: the per-row skip at `cf_scheme.hpp:430-431` (one side closed) would drop one book of a face.

**C4.** [D, M: `S moments`] Normal part: +-h/8 p_nn in both cells, sign + if the coarse cell is on the + side. Exact. Missing:
- coarse cell: -+(h/16)(p_t1t1 + p_t2t2). Fine cell: +-(h/12) p_t1t2, sign alternating over the four sub-faces.
- a cell with a finer AND a coarser neighbour on one axis (3 levels): 3/16 of its own width instead of 1/8. A coarse cell with
  fine cells on both sides: 0.
- linear exactness fails where both tangential samples are refused (raw branch, possible from 3 levels on): error p_t/6, O(1). The shipped
  gradient has the same hole (0.133). One-sided branch: linear exact, O(h).
- the shipped gradient is not O(h^2) either: it has (h/15) p_t1t2 in the fine cells.
No-go part: [D] p = x^2/2 needs a face excess h^2/8 for the fine cell and h^2/2 for the coarse cell, so no shared value of any
stencil serves both. It needs a same-level face opposite the seam. 1/4 (R1) minimises the larger of the two errors.

**C5.** Proved [D]: V_i (G_R1 p - <grad p>_i) = sum_f A dir eps_f with eps_f = O(h^2) on every face (raw branch excepted). By
summation by parts |sum_i V_i v_i tau_i| <= C h^2 |v|_1h for every grid function v: the gradient error is second order in the
discrete H^-1 norm. Not proved: that the inverse of the collocated (u, p) system is bounded. It is not, for the constraint.
Measured, steady state of the step, 2D, |u| = 1, |p| = 10, error split by its source (order N = 128 -> 256):

| source | shipped u max | R1 u max | R1 u L2 | R1 p max | R1 p L2 |
|---|---|---|---|---|---|
| gradient | 8.1e-5 (2.00) | 4.0e-5 (2.00) | 2.2e-5 (2.00) | 4.1e-3 (2.00) | 1.8e-3 (2.00) |
| viscous | 4.1e-4 (1.41) | 2.3e-4 (1.97) | 1.3e-4 (2.00) | 1.1e-1 (0.87) | 1.0e-2 (1.04) |
| divergence | 2.8e-3 (0.15) | 6.3e-4 (0.97) | 9.9e-5 (1.38) | 7.1e-1 (0.09) | 2.2e-1 (0.34) |
| total | 3.2e-3 (0.39) | 7.5e-4 (1.13) | 1.6e-4 (1.78) | 7.3e-1 (0.13) | 2.2e-1 (0.35) |
- The gradient truncation is harmless, as the session expected, and half as large in u as the shipped one.
- The counterexample is the constraint. D_quad has the same O(h) truncation (+-h/8 u_nn) in the seam cells [D]. My reading: D u = 0
  can absorb it only through odd-even pressure, which the central gradient hardly sees. [M] The pressure error is 0.20 rms in the
  fine block and 2.8e-3 after a [1 2 1] average over each axis. It does not converge; the velocity then drops to first order in
  max norm. This is in the shipped scheme today and R1 does not cure it.
- For the shipped gradient this odd-even pressure also feeds the leak: the steady state needs a constant body force of 0.049,
  0.040 (N = 128, 256; units nu |u|/L^2; divergence part), which hardly falls. With R1 it is 1e-16.
- Time accurate (dt = 0.8 h^2, N = 64 -> 128): driven by p, order 2.00 in u and p, both schemes. Driven by u, u max 0.59 shipped,
  1.11 R1; u L2 0.78 shipped, 1.83 R1; p max about 0 for both.
- 3D steady (N = 24 -> 32): R1 gradient part 1.9 (u max), 2.0 (u L2), 2.0 (p); divergence part 1.7 (u max), -0.1 (p max).
- N = 32 -> 64 does not show it (R1 total 2.11, shipped 1.62 in u max). A gate on this needs N = 128.

**C6.** [M] beta in {0.1, 1, 10, 100, 1e4}, constants removed; `S spectrum`, `S search`:
- 247 random meshes (2D with 2, 3 and 4 levels, 3D with 2 levels) and 8 named ones up to 624 leaves: no eigenvalue outside the unit
  circle for G_std, the shipped G or G_R1. Largest |lambda| other than 1: std 0.99842, shipped 0.99883, R1 0.99844. The random
  meshes were also run without the lag of the Laplacian correction: the same. The 624-leaf box ran at beta = 1 and 100 only.
- On the named meshes, eigenvalues equal to 1 occur only for "one root cell": 4, for all three gradients. |T^(2^20)| stays below 2
  on every mesh, so there is no Jordan block.
- Projection alone: the eigenvalues q of L^-1 D G lie in Re q = [0, 0.974], |Im q| <= 0.022; max |1 - q| = 1 for all three.
- G_R1 is not the volume-weighted transpose of -D: largest entry of V G + (V D)^T is 1.67 h^2 (shipped 1.79, std 0.67).
No growing mode for R1 only, so C6 gives no reason to reject the repair. It is evidence on small boxes, not a proof.
**Not checked:** advection, cut cells and walls, anisotropic spacing, MPI, R1 in the real solver, other flows than one Taylor-Green field.
