# S1 repair: the tangential truncation of the constraint at 2:1 seams (28 Dec 2026)

Status: IMPLEMENTED in `cf_scheme.hpp` (28 Dec 2026), reviewed; see "Known limits" at the end. Sources: session analysis; independent check `docs/briefs/seam_pressure_verdict.md` (2D confirmed, 3D
needed the cross term, staircases needed term B's fallback); numbers below from the checker's own model (`tests/study/seam_check/`).
The verdict, the review (`docs/briefs/seam_pressure_review_result.md`) and the checker's model are on branch `momentum`, not here.

## Why
D weighs odd-even pressure modes only with ~h^2/(4 nu), so an O(h) error in the cell row at a seam gives an O(1) pressure error if its odd-even sum
does not vanish. Fed separately, the u_nn part of the face error and the remainder converge on box, disc, staircase and slope; only the
TANGENTIAL part does not (box, disc, staircase): a face samples the velocity at one point, -w^2/24 u_tt, and w jumps at the seam. In 3D the
tangential interpolation of the coarse value also misses its cross term, -+h^2/12 u_t1t2, a checkerboard on the fine side.

## Term A: cross term in the coarse value
u_C* += dt1 dt2 (u_{++} - u_{+-} - u_{-+} + u_{--}) / (4 H1 H2), from the four diagonal coarse neighbours in the face plane, each sampled as in
`cfAppendStencil` (same level, or the mean of the 8 children of one finer level). If one of the four fails the gates: no cross term at that sub-face.
In the face VALUE only (D, uf and G); NOT in `buildCfLapDelta`.

## Term B: half of the step on the next face
For every cell i with a FINER neighbour on side -d of axis a, look at its face(s) on side +d, neighbour j:
- j same level: v_f += (1/2)(1/32) sum_t delta_tt v_i;   j coarser (i is the fine cell of a 2:1 face): v_f += (2/3)(1/32) sum_t delta_tt v_i;
- j finer: nothing.
The factor 1/2 or 2/3 is the weight that v_f gives to v_i (wF for a 2:1 face): then, by the null-vector equation of D in cell i, the added terms carry exactly the missing sum.
v = component along a; t runs over the two axes other than a; delta_tt per axis t, first rule that applies:
1. v_{i+t} - 2 v_i + v_{i-t}, both at the level of i;
2. v_i - 2 v_{i+e} + v_{i+2e}, e = +t, else e = -t, both at the level of i;
3. rule 1 with the mean of the 8 children for a finer neighbour;
4. none.
If j has a finer neighbour on ITS far side, its term adds as well. In D and uf only, NOT in G: same accuracy, and G stays second order in the next row.
The factors are pure numbers, also for anisotropic cells.

Not a Rhie-Chow term: velocity only, no pressure in the face value. Nothing is added after the viscous solve. One value per face: mass is conserved.

## Evidence (p L2, steady, all error sources; r1 = today)
| case | N | r1 | new |
|---|---|---|---|
| 2D box | 128 / 256 | 0.700 / 0.601 | 0.751 / 0.336 |
| 2D disc | 128 / 256 | 0.379 / 0.269 | 0.239 / 0.093 |
| 2D staircase, steps of one cell | 128 / 256 | 2.41 / 2.02 | 1.09 / 0.728 (order 0.58, the slowest case) |
| 2D three-level box, middle level one cell | 128 / 256 | 0.973 / 0.435 | 0.889 / 0.275 |
| 3D slab, u_t1t2 = 0 | 64 / 128 | 0.333 / 0.263 | 0.225 / 0.114 |
| 3D slab, u_t1t2 != 0 | 128 / 256 | 1.86 / 1.90 | 0.080 / 0.040 |
Time-step spectra (`spectrum_w.py`): no growing mode, 7 named meshes and 43 random ones (2D, 3D, up to 3 levels), beta 0.1 to 1e4.
Known and not repaired: a refined patch one coarse cell wide along two or three axes makes the steady matrix singular, today as well.

## Where it goes
1. `cf_scheme.hpp`. Term A: in `cfAppendFaceValueDelta` and `buildCfGradDelta` through one helper. Term B: one emitter `cfAppendSeamSplit` for a directed face
   (i, axis, dir, j), called for each row of the uf overlay (`buildCfUfDelta`), on same-level faces too. `buildCfDivDelta` takes its rows from that overlay.
2. Rule (I) of `docs/amr_cf_flux_gate.md` section 4: every term of F is in both the right-hand side and uf.
3. Gate per FACE, the same answer from both sides: both cells regular; all samples fluid; openness on the way >= 0.5 as in `cfAppendStencil`. Withheld = today's value.
   Diagonal samples of term A (decided 28 Dec): strict, all FOUR faces on the two routes C-t1-D and C-t2-D must have openness >= 0.5. First legs from C's side;
   second legs from D's side (every child of D that touches the face, if D is finer). Rejected: one open route is enough; only C's own faces.
   Same rule for term B's one-sided samples: both faces on the way to v_{i+2e}. Term B is in D and not in G, so the check "G = D" of `amr_cf_vector` becomes
   G = D minus an independently assembled term B, at the same tolerance.
4. Only for `CfScheme::quadratic`; `standard` and uniform meshes stay bit-identical. No new public switch.
5. MPI: all queries through `ap` (`loOf`, `levelOf`, `probeSlot`); `LeafHalo` resolves any coordinate during the discovery fixpoint, so the new probes (2 cells away) must
   run inside it, and the regular/fluid flags of the ghosts must be the owner's.
6. The oracle uses the same builders. `domain-bc` (separate branch) must later refuse samples through a closed domain face.

## Gates (written before the code)
| # | gate | pass |
|---|---|---|
| S-G1 | steady manufactured Stokes, real solver (`amr_seam_pressure_steady.py`), N 16/32/64; today p L2 0.2425/0.1246/0.0910 | p L2(64) <= 0.055 and order 32->64 >= 1.0 |
| S-G2 | same runs, u L2; today 7.53e-3/1.85e-3/4.72e-4 | not more than 5 % larger; order >= 1.9 |
| S-G3 | momentum sum on the periodic box, all pressure fields of `amr_cf_vector` | round-off, as today |
| S-G4 | flux identity: D(uf) against the solver residual | <= 1e-12, as today |
| S-G5 | uniform meshes and `set_cf_scheme(0)`: state hash | bit-identical |
| S-G6 | np 1, 2, 4, 8 | agree to 1e-12 with tight tolerances |
| S-G7 | `amr_stability_guard`, all arms; dense spectra | no growing mode |
| S-G8 | graded Taylor-Green (`amr_tg_graded.py`) N 64: u L2, p L2 | u not worse by > 2 %, p lower |
| S-G9 | cost per step, 8 threads, quiet slot | <= +2 % |
| S-G10 | new ctest: D and the uf overlay of the C++ builders equal an independent assembly of the rules below, entry by entry, on a box, a staircase, a one-cell middle level and a 3-level mesh | <= 1e-13 |
| S-G11 | new ctest, odd-even source: y^T D U with y the null vector of a straight seam (+2 fine, -1 coarse) and with the fine tangential checkerboard, U with u_t1t1, u_t1t2 != 0 at the seam | both fall at least 1.8 orders faster than h^1 per seam area relative to today's operator, or <= 5 % of today's value at N = 64 |
| S-G12 | S-G1 with a field that has u_t1t2 != 0 at the seam, and with a refined ball instead of a box | p L2(64) at most half of today's value; report the numbers |

S-G10 and S-G11 do what the order gate of `amr_cf_vector` cannot (its velocity has u_nn = 0 on the seam planes).

## Known limits (review of 28 Dec 2026)
- **Term B where the seam face behind the cell is withheld is a measured choice, not a consequence of the null vector.** The gate of term B is that of its own
  face only, so a cell takes it also when the 2:1 face behind it has fallen back to the two-point value. If all four sub-faces are withheld (weights 1/2, 1/2),
  the tangential part already sums to zero over the odd-even mode and term B puts a source back: y^T D U per seam area with u(y,z) is 3.7e-3 / 1.1e-3
  (N = 32 / 64) with it and 1.1e-4 / 6.8e-6 without. A withheld face has an O(h) error of its own, so for a full field the sum changes by 10 % and 6 % only.
  In the solver, where usually some of the four are withheld, the code as written is slightly better: p L2 0.1137 against 0.1149 with term B only where the face
  behind passes (manufactured flow around a body cut by the seam, aperture projection, N = 32), 0.3365 against 0.3443 (N = 16), 0.2566 against 0.2607 (sampled
  band, N = 16).
- **One case is worse than without the repair**: a refined octant whose corner lies inside the body. p L2 +0.4 %, +3 % and +3.5 % at N = 16, 24, 32 (p max +5 %),
  u unchanged. It comes from term A: at N = 24 the old operator gives 0.1225, term B alone 0.1215, term A alone 0.1274, both 0.1263. The likely cause, not tested,
  is that the diagonal samples next to the wall are cut cells, whose pressure has the largest error. In all other cases with a solid p is better.
- **Walls that cross a seam remain the largest error.** 2:1 faces with a cut cell keep the two-point value: Poiseuille flow in an elliptic pipe through two seams
  loses 17 % of its flux at N = 16 (33 % before the repair).
- Terms A and B assume 2:1 faces. A jump of two levels can remain at a periodic face, where `balance2to1` does not look; term A is left out there.
