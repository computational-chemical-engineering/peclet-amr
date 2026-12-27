# Derivation to check: a momentum-conserving quadratic pressure gradient at 2:1 faces

Asked of an independent `derivation-checker`. Re-derive; do not trust the statements below. Code is at this commit:
`include/peclet/amr/cf_scheme.hpp` (`buildCfGradDelta`, `buildCfDivDelta`, `cfAppendFaceValueDelta`,
`cfAppendStencil`), the standard gradient `grad3` / `gradOf` and the step in `flow.hpp`.

## Setting

Collocated cell values on a 2:1-balanced octree. Fine width h, coarse H = 2h, face area A of a sub-face = h^2,
centre distance 1.5 h, V_F = h^3, V_C = 8 h^3. Regular cells only (no cut, all openness 1), periodic box.
Step: implicit momentum predictor containing -G p^n; divergence D of the face values of u*; the standard compact
pressure matrix L = D_std G_face solves for phi; then u = u* - G phi, and a rotational pressure update.
G_std per axis = half the mean face gradient on the + side plus half the mean face gradient on the - side.

## Claims

C1. For every pressure field, V_i (G_std p)_i = sum_f A_f dir p_f, with ONE p_f per face shared by both cells:
    p_f = (p_i + p_j)/2 at a same-level face and p_f = (2/3) p_F + (1/3) p_C at a 2:1 sub-face.
    Hence sum_i V_i (G_std p)_i = 0 on a periodic box, exactly.
C2. The shipped overlay (cf = 1) has no such shared p_f, for two reasons: the side weights w+ = d-/(d+ + d-) are
    chosen per cell, and p_C* is substituted in the coarse cell's face gradient while its own p_C stays raw.
    Hence sum_i V_i (G p)_i != 0 in general. Give the leak per 2:1 sub-face to leading order in h.
C3. Repair R1: G_R1 = G_std + Delta with, for BOTH cells of each gated sub-face,
    Delta_i = (1/V_i) A dir (1/3) (p_C* - p_C). Then p_f = (2/3) p_F + (1/3) p_C* is shared, and momentum is exact.
    It is the same face interpolation that D uses for the normal velocity.
C4. G_R1 is exact for linear p. For smooth p its truncation in a cell beside the seam is O(h):
    normal part +-(1/8) h p'' in both the fine and the coarse cell. No shared p_f can make both cells O(h^2) as
    long as the same-level faces use the two-point average.
C5. The global error of the steady and of the time-accurate solution stays second order (codimension-1 O(h)
    truncation in divergence form). Say precisely what is proved and what is only expected.
C6. Stability is NOT claimed. G_R1 is not the volume-weighted transpose of D at the seam (neither is the shipped G).
    Question: is the projection update P = I - G_R1 L^-1 D, and the full Stokes step (u, p) -> (u, p) with the
    rotational update, free of eigenvalues of modulus > 1 on small graded periodic boxes?

## Falsifier wanted

Dense matrices in numpy on a small graded periodic box (for example 8^3 fine cells with a refined block, and one
without mirror symmetry), for G_std, the shipped G and G_R1: the momentum functional sum_i V_i G (as a row vector; its
largest entry), and the spectral radius of the full Stokes step at nu dt/h^2 in {0.1, 1, 10, 100}, on the subspace
without the constant modes. Report the numbers; a growing mode for G_R1 only would reject the repair.

## Deliver

`docs/briefs/seam_momentum_verdict.md`: per claim CONFIRMED / WRONG / UNDECIDED with the reason and the numbers, at most
80 lines, and the script as `tests/study/amr_seam_gradient_dense.py`. At most 4 threads. Do not edit any other file, do
not commit, do not push. Python: `source ../.venv/bin/activate`.
