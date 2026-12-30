// core — pluggable coarse/fine (2:1) interface schemes for the collocated AMR flow solver.
//
// The graded-accuracy limiter measured in docs/amr_collocated_projection.md (addendum): the
// standard two-point C/F flux is 1st-order at level boundaries, and BOTH the aperture and the
// ghost projection inherit it identically (+9% graded drag offset on the dilute sphere,
// scheme-independent). This header makes the C/F treatment a pluggable SCHEME and provides the
// Martin–Cartwright/Martin–Colella tangential-quadratic closure (CfScheme::quadratic — the same
// coarseStar substitution AmrPoisson::applyLaplacianQuad uses) for every operator the STEADY
// solution feels:
//
//   D  — the ½/½ face-average divergence constraint      (buildCfDivDelta,  vector → scalar),
//        with half of the seam's tangential truncation moved to the next face (cfAppendSeamSplit)
//   G  — the ABC cell gradient (−∇pⁿ predictor + cell correction)  (buildCfGradDelta, scalar → 3)
//   ∇² — the momentum (velocity) diffusion at regular fluid rows    (buildCfLapDelta,  scalar →
//   scalar)
//
// Everything is the LINEAR substitution "coarse-side value → coarse*", where coarse* is the
// scheme's interpolation of the coarse cell at the fine cell's tangential position. So each
// operator's (quad − standard) difference is a precomputed CSR overlay over the level-boundary
// rows: built ONCE on the host (shared verbatim by the host oracle and the device — parity by
// construction), applied as one extra SpMV.
//
// STEADY-STATE PLACEMENT (the (1,2)-mixed philosophy, flow-validated): at the projection's fixed
// point φ→0, so the pressure MATRIX C/F order does not move the steady solution — the matrix (and
// the whole MG hierarchy / PCG / ghost BiCGStab) stays on the standard consistent operator, and
// the scheme enters through (a) the RHS divergence, (b) the pressure gradients, (c) the momentum
// operator (as a lagged deferred-correction RHS term, the same pattern as the implicit-FOU/SOU
// split and Multigrid::solveQuad). The per-step operator mismatch converges through the
// pseudo-transient stepping; the steady equations carry the 2nd-order C/F closure exactly.
//
// EXTENDING: add a value to CfScheme and a branch in cfAppendStencil — every operator delta picks
// it up. A scheme is fully described by the linear stencil it substitutes for the coarse-side
// value of one directed C/F sub-face.
//
// GATING — one predicate, per FACE, never per row (docs/amr_cf_flux_gate.md). The quadratic face
// value applies on a 2:1 sub-face IFF BOTH incident cells are REGULAR FLUID:
//
//     cfFace(i, j) := level(j) != level(i) && regular(i) && regular(j),   regular = fluid && !cut
//
// and that ONE predicate drives D, the G substitution and uf alike. The seam split of the
// neighbouring same-level face has the same gate, regular(i) && regular(j). D and uf share the one
// emitter cfAppendFaceDelta, so that D_std(Δuf) ≡ Δ_cfDiv holds entry by entry on every mesh. A
// face flux is a single number shared by two cells, so a gate that is a property of a CELL cannot
// be conservative: the old row gate let the regular cell book the correction in its constraint
// while the cut cell did not and uf carried it for both — a mass source proportional to the
// velocity, not to φ, so it did not decay at steady state. Withholding reverts the face to the
// standard two-point value (the cf=0 scheme), which is an O(h) face value on the set where a level
// boundary meets the wall — a curve, i.e. codimension 2, on the production graded meshes.
// `AmrFlow::numCfCutFaces()` counts that set, so the cost is measured rather than silent.
//
// The per-tangential-axis robustness fallbacks INSIDE the stencil are unchanged and independent
// of the above: the tangential coarse neighbours must exist, be same-level, be FLUID (the
// caller's `fluidOk` — never lean on a decoupled/held solid value), and the tangential faces must
// be sufficiently open (openness ≥ 0.5, matching applyLaplacianQuad's gate); one surviving side
// gives the linear closure, neither gives the raw coarse value. Reading a CUT cell as a
// tangential sample is fine — its velocity is a solved fluid value; the instability the row gate
// was added for is about which ROW owns a constraint, not which cells it reads.
#ifndef PECLET_AMR_CF_SCHEME_HPP
#define PECLET_AMR_CF_SCHEME_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/common.hpp"
#include "peclet/amr/poisson.hpp"
#include "peclet/core/common/host_parallel.hpp"
#include "peclet/core/common/types.hpp"

namespace peclet::amr {

/// Coarse/fine interface scheme for the collocated flow operators.
enum class CfScheme : int {
  standard = 0,   ///< raw coarse value (two-point flux; 1st-order at 2:1 faces)
  quadratic = 1,  ///< Martin–Cartwright tangential quadratic (2nd-order at 2:1 faces)
};

/// Scalar-input CSR overlay: out(i) += Σ_k coef·f(slot) over rows with C/F faces.
struct CfCsr {
  std::vector<Index> start;  ///< size n+1
  std::vector<Index> slot;
  std::vector<double> coef;
};

/// Component-tagged CSR overlay (the divergence delta): out(i) += Σ_k coef·u[comp](slot).
struct CfCompCsr {
  std::vector<Index> start;
  std::vector<Index> slot;
  std::vector<double> coef;
  std::vector<int8_t> comp;
};

namespace detail {

/// A sample of the field on one cube of level L: the leaf itself, or the volume average of the
/// 2^3 leaves of level L−1 that cover it (in octant order), a 2nd-order sample of the centre value.
struct CfSample {
  std::array<Index, 8> cell{};
  int n = 0;  ///< 1 or 8 cells, 0 = no sample
  bool ok() const { return n > 0; }
  double weight() const { return 1.0 / static_cast<double>(n); }
};

/// The sample on the cube of level L with lower corner `lo`. None where the cube lies in a coarser
/// leaf, where its cover is irregular, where a cell of it is not fluid, or behind a closed domain
/// face, which has no cell (docs/amr_domain_bc.md §4.1).
///
/// The probes go through ap.probeSlot, NOT a hand-wrapped BlockOctree::find, which is what this did
/// until 2026-09-21. probeSlot wraps in-block coordinates itself and hands out-of-block ones to the
/// LeafHalo resolver, so a child owned by another rank resolves to its ghost slot. The hand wrap
/// used the BLOCK period, which is the domain period only single-rank; multi-rank it folded a
/// neighbour rank's child back into this block and `find` returned a real but unrelated leaf.
/// Measured cost of that, np = 2 on tests/test_amr_distributed_cf_mpi: 131 % error. Every
/// coordinate probed here must also be probed in AmrFlow::probeCfScheme.
template <unsigned Bits, class FluidFn>
inline CfSample cfSampleCube(const AmrPoisson<3, Bits>& ap, const std::array<long, 3>& lo,
                             unsigned L, FluidFn&& fluidOk) {
  CfSample sm;
  const auto [c, Lc] = ap.probeSlot(lo);
  if (c < 0 || ap.isDomainGhost(c))
    return sm;
  if (Lc == L) {
    if (fluidOk(c)) {
      sm.cell[0] = c;
      sm.n = 1;
    }
    return sm;
  }
  if (Lc + 1 != L)
    return sm;
  const long half = (1L << L) >> 1;
  for (int oct = 0; oct < 8; ++oct) {
    std::array<long, 3> q = lo;
    for (int d = 0; d < 3; ++d)
      if ((oct >> d) & 1)
        q[d] += half;
    const auto [ch, Lch] = ap.probeSlot(q);
    if (ch < 0 || ap.isDomainGhost(ch) || Lch + 1 != L || !fluidOk(ch))
      return sm;
    sm.cell[static_cast<std::size_t>(oct)] = ch;
  }
  sm.n = 8;
  return sm;
}

/// A row under construction: entries of the component (if any) of `proto`.
template <class Ent>
struct CfRow {
  std::vector<Ent>& out;
  Ent proto;
  void cell(Index c, double w) {
    proto.cell = c;
    proto.w = w;
    out.push_back(proto);
  }
  void sample(const CfSample& s, double w) {
    for (int k = 0; k < s.n; ++k)
      cell(s.cell[static_cast<std::size_t>(k)], w * s.weight());
  }
};

/// The sample `k` widths of `cell` away from it.
template <unsigned Bits, class FluidFn>
inline CfSample cfSampleShifted(const AmrPoisson<3, Bits>& ap, Index cell,
                                const std::array<int, 3>& k, FluidFn&& fluidOk) {
  const unsigned L = ap.levelOf(cell);
  std::array<long, 3> lo = ap.loOf(cell);
  for (std::size_t d = 0; d < 3; ++d)
    lo[d] += k[d] * (1L << L);
  return cfSampleCube(ap, lo, L, fluidOk);
}

/// Append the scheme's (coarse* − coarse_raw) substitution stencil for ONE directed C/F sub-face
/// to `out`, scaled. `coarse` is interpolated at `fine`'s tangential position across the face
/// normal `axis`. CfScheme::standard appends nothing (no substitution). CfScheme::quadratic is
/// the Martin–Cartwright per-tangential-axis quadratic — the same arithmetic as
/// AmrPoisson::coarseStar / Multigrid::addCoarseStarStencil, plus the fluid gate.
template <unsigned Bits, class Ent, class FluidFn>
inline void cfAppendStencil(const AmrPoisson<3, Bits>& ap, std::vector<Ent>& out, Index coarse,
                            Index fine, int axis, double scale, FluidFn&& fluidOk, CfScheme scheme,
                            const Ent& proto = Ent{}) {
  if (scheme != CfScheme::quadratic)
    return;
  // DISTRIBUTED (2026-09-21): every geometric query here goes through `ap`, never through the
  // block octree. `coarse`/`fine` may be GHOST slots (loOf/levelOf serve those transparently) and
  // the tangential probes may leave the block (probeSlot routes them through the LeafHalo
  // resolver). Single-rank both spellings are the same lookup on the same coordinate — block ==
  // domain and probeSlot's periodic wrap is the one this function used to do by hand — so the
  // built CSRs are bit-identical there.
  const std::array<long, 3> bc = ap.loOf(coarse);
  const std::array<long, 3> bf = ap.loOf(fine);
  const unsigned Lc = ap.levelOf(coarse);
  const double sc = static_cast<double>(Index(1) << Lc);
  const double sf = static_cast<double>(Index(1) << ap.levelOf(fine));
  CfRow<Ent> row{out, proto};
  for (int tt = 0; tt < 3; ++tt) {
    if (tt == axis)
      continue;
    // Phase 3: BOTH the tangential offset and the differencing width belong to the TANGENTIAL
    // axis `tt` — they were one `H` when the cells were cubes (`docs/amr_anisotropic.md` §3).
    const double H = ap.cellWidth(coarse, tt);
    // Phase 3: the tangential offset is a length along axis `tt` (`docs/amr_anisotropic.md` §3).
    const double dt =
        ((static_cast<double>(bf[tt]) + 0.5 * sf) - (static_cast<double>(bc[tt]) + 0.5 * sc)) *
        ap.h0()[tt];
    // Tangential samples at the coarse cell's ± neighbours. Same-level neighbours contribute
    // directly. A FINER neighbour (an island corner/edge: the region across the tangential face
    // is refined — by 2:1 exactly one level finer) is sampled by the volume average of the 2^Dim
    // leaves covering the coarse-size region, so the corner rows keep the quadratic closure instead
    // of falling back to the raw coarse value (the old P5b-style skip, which left them locally
    // 1st-order). A COARSER neighbour (or any non-fluid / irregular cover) still falls back to the
    // skip (robust).
    auto sampleTangential = [&](int dir) {
      std::array<long, 3> lo = bc;
      lo[tt] += dir * (1L << Lc);
      return cfSampleCube(ap, lo, Lc, fluidOk);
    };
    const CfSample sp = sampleTangential(+1);
    const CfSample smi = sampleTangential(-1);
    const bool okP = sp.ok() && ap.faceOpenness(coarse, tt, +1) >= 0.5;
    const bool okM = smi.ok() && ap.faceOpenness(coarse, tt, -1) >= 0.5;
    if (okP && okM) {
      // Two-sided (the original path, bit-identical): tangential quadratic.
      const double cUp = dt / (2.0 * H) + 0.5 * dt * dt / (H * H);
      const double cUm = -dt / (2.0 * H) + 0.5 * dt * dt / (H * H);
      const double cUc = -dt * dt / (H * H);
      row.cell(coarse, scale * cUc);
      row.sample(sp, scale * cUp);
      row.sample(smi, scale * cUm);
      continue;
    }
    // Wall-aware one-sided fallback (mixed-level cut-band plan §6.1): when exactly one
    // tangential side survives the gates (the other is solid / closed / irregular — the
    // near-wall seam case), substitute the one-sided LINEAR interpolation dt·u' instead of
    // falling all the way back to the raw coarse value: O(H²) tangential sample error vs the
    // raw fallback's O(H) offset. Both sides gated ⇒ raw fallback (unchanged).
    if (okP != okM) {
      const double sgn = okP ? 1.0 : -1.0;
      row.cell(coarse, -scale * sgn * dt / H);
      row.sample(okP ? sp : smi, scale * sgn * (dt / H));
    }
  }
}

/// Whether the face of a sampled cube on side `dir` of axis `t` is open (≥ 0.5), seen from inside
/// the cube: every child that touches the face, where the sample is the mean of the children.
template <unsigned Bits>
inline bool cfSampleFaceOpen(const AmrPoisson<3, Bits>& ap, const CfSample& s, int t, int dir) {
  if (s.n == 1)
    return ap.faceOpenness(s.cell[0], t, dir) >= 0.5;
  for (int oct = 0; oct < 8; ++oct)
    if (((oct >> t) & 1) == (dir > 0 ? 1 : 0) &&
        ap.faceOpenness(s.cell[static_cast<std::size_t>(oct)], t, dir) < 0.5)
      return false;
  return true;
}

/// The diagonal sample of cfAppendCrossTerm at `k` coarse widths (one component is 0). None where a
/// face of it on the way from C is closed.
template <unsigned Bits, class FluidFn>
inline CfSample cfSampleDiagonal(const AmrPoisson<3, Bits>& ap, Index coarse,
                                 const std::array<int, 3>& k, FluidFn&& fluidOk) {
  const CfSample d = cfSampleShifted(ap, coarse, k, fluidOk);
  for (int t = 0; t < 3; ++t)
    if (d.ok() && k[static_cast<std::size_t>(t)] != 0 &&
        !cfSampleFaceOpen(ap, d, t, -k[static_cast<std::size_t>(t)]))
      return CfSample{};
  return d;
}

/// Whether both faces of `cell` along t are open (≥ 0.5).
template <unsigned Bits>
inline bool cfBothFacesOpen(const AmrPoisson<3, Bits>& ap, Index cell, int t) {
  return ap.faceOpenness(cell, t, -1) >= 0.5 && ap.faceOpenness(cell, t, +1) >= 0.5;
}

/// The cross term of the coarse value at the fine cell's tangential position (t1, t2 the two axes
/// other than `axis`, dt1 and dt2 the offsets of cfAppendStencil), ×`scale`:
///
///     u_C* += dt1·dt2·(u_{++} − u_{+−} − u_{−+} + u_{−−}) / (4·H1·H2)
///
/// WHY. cfAppendStencil is quadratic along each axis but has no u_{t1t2}. dt1·dt2 has the sign of a
/// checkerboard over the four sub-faces, D^T has a null vector with that pattern, and D weighs such
/// a pressure mode with h² only: the missing h² term gave an O(1) pressure error
/// (docs/amr_seam_tangential_split.md). In the FACE VALUE only (D, uf, G), not in the diffusion
/// (buildCfLapDelta) and not in the advected value (seam_recon.hpp), which use cfAppendStencil.
///
/// The four diagonal samples are taken like the tangential ones. Two routes of two faces lead from
/// C to a diagonal D; ALL FOUR faces must have openness ≥ 0.5 (the first of each route seen from C,
/// the second from D). One missing sample or closed face: no cross term, the value without it.
///
/// At a 2:1 face only: the weight dt1·dt2/(4·H1·H2) = ±1/64 and its sign hold for no other jump. A
/// jump of two levels can remain at a periodic face, where balance2to1 does not look.
template <unsigned Bits, class Ent, class FluidFn>
inline void cfAppendCrossTerm(const AmrPoisson<3, Bits>& ap, CfRow<Ent>& row, Index coarse,
                              Index fine, int axis, double scale, FluidFn&& fluidOk) {
  const int t1 = axis == 0 ? 1 : 0, t2 = axis == 2 ? 1 : 2;
  if (ap.levelOf(fine) + 1 != ap.levelOf(coarse) || !cfBothFacesOpen(ap, coarse, t1) ||
      !cfBothFacesOpen(ap, coarse, t2))
    return;
  std::array<CfSample, 4> diag;
  for (std::size_t q = 0; q < 4; ++q) {
    std::array<int, 3> k{};
    k[static_cast<std::size_t>(t1)] = (q & 1) ? 1 : -1;
    k[static_cast<std::size_t>(t2)] = (q & 2) ? 1 : -1;
    diag[q] = cfSampleDiagonal(ap, coarse, k, fluidOk);
    if (!diag[q].ok())
      return;
  }
  // dt/H = ±1/4 on each axis: the fine cell is one of the two halves of the coarse one.
  const std::array<long, 3> bc = ap.loOf(coarse), bf = ap.loOf(fine);
  const bool same = (bf[t1] > bc[t1]) == (bf[t2] > bc[t2]);
  const double w = (same ? scale : -scale) / 64.0;
  for (std::size_t q = 0; q < 4; ++q)
    row.sample(diag[q], (q == 0 || q == 3) ? w : -w);
}

/// (u_C* − u_C) of the FACE VALUE at a 2:1 sub-face, ×`scale`: what D, uf and G substitute.
template <unsigned Bits, class Ent, class FluidFn>
inline void cfAppendFaceStencil(const AmrPoisson<3, Bits>& ap, CfRow<Ent>& row, Index coarse,
                                Index fine, int axis, double scale, FluidFn&& fluidOk,
                                CfScheme scheme) {
  cfAppendStencil(ap, row.out, coarse, fine, axis, scale, fluidOk, scheme, row.proto);
  if (scheme == CfScheme::quadratic)
    cfAppendCrossTerm(ap, row, coarse, fine, axis, scale, fluidOk);
}

/// One sweep over the faces of the local cells: how many forEachFaceFull slots each has, and on
/// which of its six sides the neighbour is FINER. The seam split asks for the latter at every face
/// of the mesh, and each answer costs a search in the tree.
struct CfFaceSweep {
  std::vector<Index> numSlots;
  std::vector<std::uint8_t> finer;  ///< bit 2·axis + (dir > 0)
};
template <unsigned Bits>
inline CfFaceSweep cfSweepFaces(const AmrPoisson<3, Bits>& ap, const BlockOctree<3, Bits>& t) {
  const Index n = t.numLeaves();
  CfFaceSweep sw;
  sw.numSlots.assign(static_cast<std::size_t>(n), 0);
  sw.finer.assign(static_cast<std::size_t>(n), 0);
  hostParFor(n, [&](Index i) {
    const unsigned Li = t.level(i);
    Index slots = 0;
    unsigned finer = 0;
    ap.forEachFaceFull(i, [&](Index j, int axis, int dir, double, double, double) {
      ++slots;
      if (ap.levelOf(j) < Li)
        finer |= 1u << (2 * axis + (dir > 0 ? 1 : 0));
    });
    sw.numSlots[static_cast<std::size_t>(i)] = slots;
    sw.finer[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(finer);
  });
  return sw;
}

/// Whether the neighbour of `cell` on side `dir` of `axis` is finer. A ghost cell is not in the
/// sweep and asks the halo (AmrFlow::probeSeamSplit registers the coordinate).
template <unsigned Bits>
inline bool cfFinerOnSide(const AmrPoisson<3, Bits>& ap, const CfFaceSweep& sw, Index cell,
                          int axis, int dir) {
  if (cell < static_cast<Index>(sw.finer.size()))
    return (sw.finer[static_cast<std::size_t>(cell)] >> (2 * axis + (dir > 0 ? 1 : 0))) & 1;
  const Index j = ap.periodicNeighbor(cell, axis, dir);
  return j >= 0 && ap.levelOf(j) < ap.levelOf(cell);
}

/// w·δ_tt v_i, by the first rule that applies, all samples fluid and every face on the way with
/// openness ≥ 0.5:
///   1. v_{i+t} − 2 v_i + v_{i−t}, both at the level of i;
///   2. v_i − 2 v_{i+e} + v_{i+2e}, e = +t, else e = −t, both at the level of i;
///   3. rule 1 with the mean of the 8 children for a finer neighbour;
///   4. nothing.
template <unsigned Bits, class Ent, class FluidFn>
inline void cfAppendSecondDifference(const AmrPoisson<3, Bits>& ap, CfRow<Ent>& row, Index i, int t,
                                     double w, FluidFn&& fluidOk) {
  auto sample = [&](int k) {
    std::array<int, 3> off{};
    off[static_cast<std::size_t>(t)] = k;
    return cfSampleShifted(ap, i, off, fluidOk);
  };
  auto neighbour = [&](int e) { return ap.faceOpenness(i, t, e) >= 0.5 ? sample(e) : CfSample{}; };
  // Rule 2 on side e, `next` the sample beside i there. False: a gate fails.
  auto oneSided = [&](const CfSample& next, int e) {
    if (next.n != 1 || ap.faceOpenness(next.cell[0], t, e) < 0.5)
      return false;
    const CfSample far = sample(2 * e);
    if (far.n != 1)
      return false;
    row.cell(i, w);
    row.cell(next.cell[0], -2.0 * w);
    row.cell(far.cell[0], w);
    return true;
  };
  const CfSample up = neighbour(+1), dn = neighbour(-1);
  const bool sameLevel = up.n == 1 && dn.n == 1;
  if (!sameLevel && (oneSided(up, +1) || oneSided(dn, -1)))
    return;
  if (!up.ok() || !dn.ok())
    return;
  row.cell(i, -2.0 * w);
  row.sample(up, w);
  row.sample(dn, w);
}

/// A directed face: cell i, its neighbour j on side `dir` of `axis`, centre distance `dist`.
struct CfFace {
  Index i, j;
  int axis, dir;
  double dist;
  /// The same face seen from j.
  CfFace reversed() const { return {j, i, axis, -dir, dist}; }
};

/// The SEAM SPLIT of the directed face `f` = (i, j, axis, dir): nothing unless
/// i has a FINER neighbour on the opposite side and j is not finer than i; then
///
///     v_f += (c/32)·Σ_t δ_tt v_i,   c = 1/2 (j same level) or 2/3 (j coarser),   v = u_axis.
///
/// WHY. A face value samples the velocity at one point, which leaves −w²/24·u_tt per tangential
/// axis against the face mean (w = face width). w jumps at a seam, so the constraint of the cells
/// beside it has an O(h) error whose odd-even sum is not zero, and D weighs the odd-even pressure
/// mode with h² only: an O(1) pressure error. c is the weight that v_f gives to v_i, so by the
/// null-vector equation of D^T in cell i these terms carry exactly the missing sum: half of the
/// step goes to the next face. The value changes by O(h²), the order of a face value.
///
/// δ_tt per tangential axis t: cfAppendSecondDifference.
///
/// Velocity only, no pressure in it: NOT a Rhie–Chow term. In D and uf, NOT in G: G keeps its
/// second order one row away from the seam and the accuracy is the same. The coefficients are
/// ratios of lengths along one axis each, so they hold for anisotropic cells. The caller gates the
/// face (both cells regular). docs/amr_seam_tangential_split.md.
template <unsigned Bits, class Ent, class FluidFn>
inline void cfAppendSeamSplit(const AmrPoisson<3, Bits>& ap, const CfFaceSweep& sw, CfRow<Ent>& row,
                              const CfFace& f, FluidFn&& fluidOk) {
  const unsigned L = ap.levelOf(f.i), Lj = ap.levelOf(f.j);
  if (L == 0 || Lj < L || !cfFinerOnSide(ap, sw, f.i, f.axis, -f.dir))
    return;
  const double w = ((Lj == L) ? 0.5 : 2.0 / 3.0) / 32.0;
  for (int t = 0; t < 3; ++t)
    if (t != f.axis)
      cfAppendSecondDifference(ap, row, f.i, t, w, fluidOk);
}

struct ScalarEnt {
  Index cell = 0;
  double w = 0.0;
  bool sameColumn(const ScalarEnt& o) const { return cell == o.cell; }
};
struct CompEnt {
  Index cell = 0;
  double w = 0.0;
  int8_t comp = 0;
  bool sameColumn(const CompEnt& o) const { return cell == o.cell && comp == o.comp; }
};

/// Sum the entries of equal column in row[begin, end) into the first of them, and drop the exact
/// zeros: in a coarse row the cross term cancels over the four sub-faces.
template <class Ent>
inline void cfMergeColumns(std::vector<Ent>& row, std::size_t begin = 0) {
  const auto first = row.begin() + static_cast<std::ptrdiff_t>(begin);
  auto end = first;
  for (auto e = first; e != row.end(); ++e) {
    const auto same = std::find_if(first, end, [&](const Ent& o) { return o.sameColumn(*e); });
    if (same != end)
      same->w += e->w;
    else
      *end++ = *e;
  }
  row.erase(std::remove_if(first, end, [](const Ent& e) { return e.w == 0.0; }), row.end());
}

/// The face-value delta for ONE directed 2:1 sub-face, without the seam split.
///
///     wF = (H/2)/dist,  wC = (h/2)/dist          (dist = the face's centre-to-centre distance)
///     Δ = (wF−½)·u_F + (wC−½)·u_C + wC·(u_C* − u_C)
///
/// with `u_C*` the scheme's tangential substitution (cfAppendFaceStencil). Entries are pushed in
/// the order fine, coarse, stencil — the order both builders used before they shared this code, so
/// an inert mesh stays bit-identical.
///
/// ANISOTROPIC OCTREES (a live bug fixed here as a side effect; docs/amr_cf_flux_gate.md §6.2):
/// the widths are taken on the FACE NORMAL axis and the distance is `forEachFaceFull`'s `dist`,
/// which is that same axis.
///
/// THE CULPRIT WAS THE FACE BUILDER. Until 2026-09-22 `buildCfUfDelta` took both widths on axis 0
/// (`cellWidth(i)`, the cubic spelling) and divided them by the face-axis `dist`, mixing two
/// axes: on `h0 = (1, ½, 2)` a y-directed 2:1 sub-face got `wF = 4/3`, `wC = 2/3`, i.e.
/// `wF + wC = 2` — roughly DOUBLE the velocity on every off-axis C/F sub-face of an anisotropic
/// graded mesh. `buildCfDivDelta` was dimensionally right: it took `H`, `h` AND `d = ½(H+h)` all
/// on axis 0, so only their (axis-free) ratios entered and its weights were correct on any mesh.
/// The two books therefore disagreed on EVERY C/F sub-face of an anisotropic octree, cut or not
/// — an O(1) violation of rule (I) with no cut cell in sight. Gated since 2026-09-22 by
/// `test_amr_cf_vector` section 7, which reads 7.447e+02 (ref 7.766e+01) with the old builders
/// and 4.399e-15 with this one.
///
/// BIT-IDENTITY OF THE REFACTOR IS AN ISOTROPIC STATEMENT. On an isotropic octree the two
/// spellings of `d` are bitwise equal: `cellWidth` scales `h0` by an exact power of two, and
/// `½·(h0·2^Lc + h0·2^Lf)` and `(½·(2^Lc+2^Lf))·h0` are the same correctly-rounded value of
/// `1.5·2^Lf·h0` (rounding commutes with an exact factor of 2). On an ANISOTROPIC octree
/// `Δ_cfDiv` moves at ULP level wherever `h0[axis]/h0[0]` is not itself a power of two —
/// `fl(½·h0_a·2^Lc) / fl(1.5·h0_a·2^Lf)` against the axis-0 quotient: measured, `wF` and `wC`
/// differ in the last bit at aspect 0.3 and 0.7 and are bitwise equal at 0.5, 2 and 1/3. So the
/// byte gate's "no hash moves" acceptance covers the isotropic case, which is every scenario it
/// runs (all `extent=[1,1,1]`); an anisotropic recording would have moved in the last digits.
template <unsigned Bits, class Ent, class FluidFn>
inline void cfAppendFaceValueDelta(const AmrPoisson<3, Bits>& ap, CfRow<Ent>& row, const CfFace& f,
                                   FluidFn&& fluidOk, CfScheme scheme) {
  const bool jCoarser = ap.levelOf(f.j) > ap.levelOf(f.i);
  const Index coarse = jCoarser ? f.j : f.i, fine = jCoarser ? f.i : f.j;
  const double H = ap.cellWidth(coarse, f.axis), h = ap.cellWidth(fine, f.axis);
  const double wF = (0.5 * H) / f.dist, wC = (0.5 * h) / f.dist;
  row.cell(fine, wF - 0.5);
  row.cell(coarse, wC - 0.5);
  cfAppendFaceStencil(ap, row, coarse, fine, f.axis, wC, fluidOk, scheme);
}

/// THE velocity face-value delta of the directed face `f` — one row of the uf overlay
/// (buildCfUfDelta), from which buildCfDivDelta takes the divergence rows as well, so that
/// `D_std(Δuf) ≡ Δ_cfDiv` holds by construction (docs/amr_cf_flux_gate.md §4, rule (I)).
///
/// The 2:1 value where the levels differ, and the seam split of either cell. The entries come in
/// the same order from both cells of the face (the cell on the − side first), so that both slots of
/// a face hold the same number to the last bit. The caller gates the face: both cells regular.
template <unsigned Bits, class Ent, class FluidFn>
inline void cfAppendFaceDelta(const AmrPoisson<3, Bits>& ap, const CfFaceSweep& sw, CfRow<Ent>& row,
                              const CfFace& f, FluidFn&& fluidOk, CfScheme scheme) {
  if (ap.levelOf(f.i) != ap.levelOf(f.j))
    cfAppendFaceValueDelta(ap, row, f, fluidOk, scheme);
  // A closed domain face has no split: its flux is prescribed (docs/amr_domain_bc.md §4.1).
  if (scheme != CfScheme::quadratic || ap.isDomainGhost(f.i) || ap.isDomainGhost(f.j))
    return;
  const CfFace up = (f.dir > 0) ? f : f.reversed();
  cfAppendSeamSplit(ap, sw, row, up, fluidOk);
  cfAppendSeamSplit(ap, sw, row, up.reversed(), fluidOk);
}

template <class Ent, class Csr>
inline void compactCsr(const std::vector<std::vector<Ent>>& per, Csr& out, Index n) {
  out.start.assign(static_cast<std::size_t>(n) + 1, 0);
  for (Index i = 0; i < n; ++i)
    out.start[static_cast<std::size_t>(i) + 1] =
        out.start[static_cast<std::size_t>(i)] +
        static_cast<Index>(per[static_cast<std::size_t>(i)].size());
  const Index nz = out.start[static_cast<std::size_t>(n)];
  out.slot.resize(static_cast<std::size_t>(nz));
  out.coef.resize(static_cast<std::size_t>(nz));
  Index k = 0;
  for (Index i = 0; i < n; ++i)
    for (const auto& e : per[static_cast<std::size_t>(i)]) {
      out.slot[static_cast<std::size_t>(k)] = e.cell;
      out.coef[static_cast<std::size_t>(k)] = e.w;
      ++k;
    }
}

}  // namespace detail

/// (∇²_scheme − ∇²_std) as a scalar CSR, ×`factor` (pass μ for the momentum deferred-correction
/// RHS, 1 for a pressure-matrix delta): row i gains scale = factor·invV·(αA/d)·(±1) per directed
/// C/F face (+ for a coarser neighbour's substituted value, − for our own value substituted at a
/// finer sub-face) — the same construction as Multigrid's quad CSR. Rows gated by `rowOk`
/// (e.g. regular fluid cells for the momentum operator).
template <unsigned Bits, class RowFn, class FluidFn>
inline CfCsr buildCfLapDelta(const AmrPoisson<3, Bits>& ap, const BlockOctree<3, Bits>& t,
                             double factor, RowFn&& rowOk, FluidFn&& fluidOk, CfScheme scheme) {
  const Index n = t.numLeaves();
  std::vector<std::vector<detail::ScalarEnt>> per(static_cast<std::size_t>(n));
  // Host-parallel (setup-parallel plan rung 1): row i writes ONLY per[i] and reads only the frozen
  // octree/openness — disjoint writes, so the staged rows are bitwise identical under any schedule
  // and compactCsr below still concatenates them in leaf order.
  hostParFor(n, [&](Index i) {
    if (!rowOk(i))
      return;
    const unsigned Li = t.level(i);
    const double invV = 1.0 / ap.cellVolume(i);
    ap.forEachFaceNeighbor(i, [&](Index j, Real c, int axis, double a) {
      const unsigned Lj = ap.levelOf(j);  // ghost-safe (j may be a ghost slot)
      if (Lj == Li)
        return;
      const Index coarse = (Lj > Li) ? j : i;
      const Index fine = (Lj > Li) ? i : j;
      const double scale = factor * invV * (a * c) * ((Lj > Li) ? 1.0 : -1.0);
      detail::cfAppendStencil(ap, per[static_cast<std::size_t>(i)], coarse, fine, axis, scale,
                              fluidOk, scheme);
    });
  });
  CfCsr csr;
  detail::compactCsr(per, csr, n);
  return csr;
}

/// (G_scheme − G_std) for the ABC cell gradient gradOf/grad3: ONE face pressure per 2:1 sub-face,
/// shared by both cells, so the pressure force conserves momentum exactly.
///
/// The standard gradient (half the mean face gradient on the + side plus half the one on the −
/// side) is already in shared-face form on any 2:1 mesh with open faces:
///     V_i (G_std p)_i = Σ_f A·dir·p_f,   p_f = ½(p_i+p_j) at a same-level face,
///                                        p_f = wF·p_F + wC·p_C at a 2:1 sub-face,
/// wF = (H/2)/dist = 2/3, wC = (h/2)/dist = 1/3. The scheme only replaces p_C by the tangentially
/// interpolated p_C* there, in BOTH cells:
///     Δ_i = invV·A·dir·wC·(p_C* − p_C).
/// Hence Σ_i V_i (G p)_i = 0 on a periodic box for every p when every face is open, with or without
/// faces the gate withholds,
/// and on a mesh without withheld faces G along axis a IS the divergence matrix (buildCfDivDelta)
/// acting on component a, without the seam split of that matrix (cfAppendSeamSplit).
///
/// That is a statement about THIS operator. At cut rows the solver's G is the ghost gradient, which
/// replaces grad3 + Δ there. And a coarse cell that counts as regular can still have a few closed
/// sub-faces (a solid that just touches the seam): grad3 averages over the open ones while Δ keeps
/// the full-side weight, so a linear p is then not exact (0.076 relative in one of twelve cap
/// placements; none on the throat meshes).
///
/// The price is an O(h) truncation in the cells beside the seam (h = fine width, n the face axis,
/// t1, t2 the tangential ones): ±h/8·p_nn in both cells, ∓h/16·(p_t1t1 + p_t2t2) in the coarse
/// cell (and ±h/12·p_t1t2 in the fine cells where cfAppendCrossTerm is withheld). No shared face
/// value removes the first from both cells while same-level faces use the two-point average, and in
/// divergence form it is second order in the solution. Until 2026-12-27 each cell re-weighted its
/// own two sides to centre its gradient, so the two cells of a sub-face used DIFFERENT face
/// pressures and the box gained momentum. Do not restore the re-weighting:
/// docs/briefs/seam_momentum_verdict.md.
///
/// Gated per FACE like D (docs/amr_cf_flux_gate.md §6.3), never per row or per side: a row-wise
/// skip would book one half of a shared face value. One scalar CSR per output axis.
template <unsigned Bits, class RegularFn, class FluidFn>
inline std::array<CfCsr, 3> buildCfGradDelta(const AmrPoisson<3, Bits>& ap,
                                             const BlockOctree<3, Bits>& t, RegularFn&& regularOk,
                                             FluidFn&& fluidOk, CfScheme scheme) {
  const Index n = t.numLeaves();
  std::array<std::vector<std::vector<detail::ScalarEnt>>, 3> per;
  for (int a = 0; a < 3; ++a)
    per[static_cast<std::size_t>(a)].resize(static_cast<std::size_t>(n));
  if (scheme != CfScheme::standard) {
    hostParFor(n, [&](Index i) {  // per[axis][i]-disjoint (rung 1)
      if (!regularOk(i))
        return;
      const unsigned Li = t.level(i);
      const double invV = 1.0 / ap.cellVolume(i);
      ap.forEachFaceFull(
          i, [&](Index j, int axis, int dir, double area, double dist, double alpha) {
            const unsigned Lj = ap.levelOf(j);  // ghost-safe
            // cfFace(i, j); regularOk(i) by the early-out. A closed face carries no
            // gradient.
            if (alpha <= 1e-12 || Lj == Li || !regularOk(j))
              return;
            const Index coarse = (Lj > Li) ? j : i;
            const Index fine = (Lj > Li) ? i : j;
            const double wC = (0.5 * ap.cellWidth(fine, axis)) / dist;
            const double scale = invV * area * static_cast<double>(dir) * wC;
            detail::CfRow<detail::ScalarEnt> row{
                per[static_cast<std::size_t>(axis)][static_cast<std::size_t>(i)], {}};
            detail::cfAppendFaceStencil(ap, row, coarse, fine, axis, scale, fluidOk, scheme);
          });
      for (auto& rows : per)
        detail::cfMergeColumns(rows[static_cast<std::size_t>(i)]);
    });
  }
  std::array<CfCsr, 3> out;
  for (int a = 0; a < 3; ++a)
    detail::compactCsr(per[static_cast<std::size_t>(a)], out[static_cast<std::size_t>(a)], n);
  return out;
}

/// (uf_scheme − uf_std) for the div-free FACE field uf_k = ½(u_i+u_j) − (φ₊−φ₋)/d, one delta row
/// per forEachFaceFull SLOT (cell-major enumeration — the FaceGeom / oracle faceStart CSR order,
/// identical on both engines). At a 2:1 sub-face the FACE AVERAGE becomes the distance-weighted
/// {u_fine, u_coarse*} interpolation — buildCfDivDelta reads its rows from this overlay, so the
/// advecting flux matches the divergence constraint:
///       Δvel = (wF−½)·u_F + (wC−½)·u_C + wC·(u_C* − u_C)      [face-normal component]
/// A same-level face (or the next 2:1 face) on the far side of a cell beside a seam gets the seam
/// split (cfAppendSeamSplit), so the overlay is NOT confined to 2:1 slots. Both incident slots of a
/// face produce the identical value (conservative). Emitted only where both cells are regular.
///
/// THE FACE GRADIENT GETS NO DELTA, and that is rule (I) of docs/amr_cf_flux_gate.md §4, not an
/// omission: with `uf = F(u*) − Gf φ`, `rhs = D_std F(u*)` and `L = D_std Gf`, the flux property
/// `D_std uf = rhs − Lφ` (the solver residual) holds iff every term of `F` is in both `rhs` and
/// `uf` AND every term of `Gf` is in `L`. A quadratic coarse* substituted into uf's compact
/// (φ₊−φ₋)/d is a term the standard pressure matrix never inverts. It WAS built and applied
/// until 1b0d5b5 and was the whole of uf's flux imbalance (‖D(Δφ)‖ 6.7e-03 against a 1.3e-12
/// solve residual on a graded sphere); it was then left built but unapplied, and the CSR was
/// deleted outright on 2026-09-22 (§6.7) once its last reader went — a CSR that must never be
/// applied is a trap for the next session. If a quadratic face gradient in uf is ever wanted,
/// the pressure matrix has to invert the same operator; §6.8 of the note records the deferred
/// `L_std φ^{k+1} = rhs − (L_quad − L_std) φ^k` deferred-correction path that would buy it
/// without giving up MG-PCG.
struct CfUfDelta {
  CfCompCsr vel;  ///< reads the velocity components, rows = face slots
  /// The slots of leaf i are [firstSlot[i], firstSlot[i+1]); size n+1.
  std::vector<Index> firstSlot;
};

template <unsigned Bits, class RegularFn, class FluidFn>
inline CfUfDelta buildCfUfDelta(const AmrPoisson<3, Bits>& ap, const BlockOctree<3, Bits>& t,
                                RegularFn&& regularOk, FluidFn&& fluidOk, CfScheme scheme) {
  const Index n = t.numLeaves();
  // Rung 1, two-pass. forEachFaceFull is CELL-MAJOR, so leaf i owns the contiguous slot range
  // [slotBase[i], slotBase[i+1]): count the slots per leaf in parallel, then an INTEGER exclusive
  // scan (exact under any combination order) reproduces today's serial slot numbering exactly.
  const detail::CfFaceSweep sw = detail::cfSweepFaces(ap, t);
  const std::vector<Index>& slotCnt = sw.numSlots;
  CfUfDelta d;
  std::vector<Index>& slotBase = d.firstSlot;
  slotBase.assign(static_cast<std::size_t>(n) + 1, 0);
  hostParScan(n, [&](Index i, Index& acc, bool final) {
    if (final)
      slotBase[static_cast<std::size_t>(i)] = acc;
    acc += slotCnt[static_cast<std::size_t>(i)];
  });
  const Index nSlots =
      (n > 0) ? slotBase[static_cast<std::size_t>(n) - 1] + slotCnt[static_cast<std::size_t>(n) - 1]
              : 0;
  slotBase[static_cast<std::size_t>(n)] = nSlots;
  d.vel.start.assign(static_cast<std::size_t>(nSlots) + 1, 0);
  if (scheme == CfScheme::standard)
    return d;
  // Pass 1 (parallel): each leaf stages its own entries in its own slot order, and writes its
  // slots' ROW WIDTHS into start[slot+1] (disjoint: one leaf owns each slot). The prefix sum is
  // taken serially below, exactly as the single-pass version accumulated it.
  std::vector<std::vector<detail::CompEnt>> velPer(static_cast<std::size_t>(n));
  hostParFor(n, [&](Index i) {
    Index slot = slotBase[static_cast<std::size_t>(i)];
    auto& vrow = velPer[static_cast<std::size_t>(i)];
    ap.forEachFaceFull(i, [&](Index j, int axis, int dir, double, double dist, double) {
      if (regularOk(i) && regularOk(j)) {  // the face gate; regular ⇒ fluid
        const std::size_t before = vrow.size();
        detail::CfRow<detail::CompEnt> row{vrow, {0, 0.0, static_cast<int8_t>(axis)}};
        detail::cfAppendFaceDelta(ap, sw, row, {i, j, axis, dir, dist}, fluidOk, scheme);
        detail::cfMergeColumns(vrow, before);
        d.vel.start[static_cast<std::size_t>(slot) + 1] = static_cast<Index>(vrow.size() - before);
      }
      ++slot;
    });
  });
  // Pass 2 (serial, order-preserving): widths → offsets, then concatenate leaf-major. Identical to
  // the single pass's append order (leaf-major, slot-major within a leaf, entry order within slot).
  for (Index s = 0; s < nSlots; ++s)
    d.vel.start[static_cast<std::size_t>(s) + 1] += d.vel.start[static_cast<std::size_t>(s)];
  d.vel.slot.reserve(static_cast<std::size_t>(d.vel.start[static_cast<std::size_t>(nSlots)]));
  d.vel.coef.reserve(static_cast<std::size_t>(d.vel.start[static_cast<std::size_t>(nSlots)]));
  d.vel.comp.reserve(static_cast<std::size_t>(d.vel.start[static_cast<std::size_t>(nSlots)]));
  for (Index i = 0; i < n; ++i)
    for (const auto& e : velPer[static_cast<std::size_t>(i)]) {
      d.vel.slot.push_back(e.cell);
      d.vel.coef.push_back(e.w);
      d.vel.comp.push_back(e.comp);
    }
  return d;
}

/// (D_scheme − D_std) for the face-average divergence div_i = invV·Σ α·A·dir·(face value).
/// The standard face value is the pinned ½(u_i+u_j) — at a 2:1 sub-face that average is offset
/// from the face in the NORMAL direction (fine center at h/2, coarse at H/2 — an O(h) value
/// error the tangential fix alone cannot remove). The scheme's face value is the
/// distance-weighted interpolation of the two O(h²)-accurate point values,
///     v = wF·u_fine + wC·u_coarse*,  wF = (H/2)/d, wC = (h/2)/d, d = (H+h)/2,
/// with u_coarse* the tangential coarse* substitution. Both incident cells use the identical
/// value (conservative telescoping). Delta emitted per C/F sub-face:
///     Δ = scale·[(wF−½)·u_F + (wC−½)·u_C + wC·(u_C* − u_C)],  scale = invV·α·A·dir,
/// i.e. scale times the row of that face in the uf overlay, which is where it is read from.
/// A cell beside a seam also changes the value of its face on the far side, which is a same-level
/// face or, for a level that is one cell thick, the next 2:1 face (cfAppendSeamSplit).
/// Component-tagged: the substituted value is the face-normal velocity component.
template <unsigned Bits>
inline CfCompCsr buildCfDivDelta(const AmrPoisson<3, Bits>& ap, const BlockOctree<3, Bits>& t,
                                 const CfUfDelta& uf) {
  const Index n = t.numLeaves();
  const CfCompCsr& v = uf.vel;
  std::vector<std::vector<detail::CompEnt>> per(static_cast<std::size_t>(n));
  hostParFor(n, [&](Index i) {  // per[i]-disjoint (rung 1)
    const auto ki = static_cast<std::size_t>(i);
    auto slot = static_cast<std::size_t>(uf.firstSlot[ki]);
    if (v.start[slot] == v.start[static_cast<std::size_t>(uf.firstSlot[ki + 1])])
      return;  // no face of i carries a delta
    const double invV = 1.0 / ap.cellVolume(i);
    ap.forEachFaceFull(i, [&](Index, int, int dir, double area, double, double alpha) {
      const double scale = invV * alpha * area * static_cast<double>(dir);
      for (auto k = static_cast<std::size_t>(v.start[slot]);
           k < static_cast<std::size_t>(v.start[slot + 1]); ++k)
        per[ki].push_back({v.slot[k], scale * v.coef[k], v.comp[k]});
      ++slot;
    });
    detail::cfMergeColumns(per[ki]);
  });
  CfCompCsr csr;
  detail::compactCsr(per, csr, n);
  csr.comp.reserve(csr.slot.size());
  for (const auto& row : per)
    for (const auto& e : row)
      csr.comp.push_back(e.comp);
  return csr;
}

/// The C/F CENSUS (docs/amr_cf_flux_gate.md §6.5): how many OWNED `forEachFaceFull` slots `(i, j)`
/// are a 2:1 sub-face between two FLUID cells on which the per-face gate WITHHOLDS the quadratic
/// value, i.e. at least one of the two incident cells is CUT. `regularOk` must be valid over
/// `[0, nExt)` (the ghost tail carries the OWNER's flag — §6.4).
///
/// It is `0` on every uniform or finest-band mesh (cut cells there have no C/F face), so it is
/// also the observable that says whether §7's O(h) face-value cost applies to a given mesh at
/// all. Each 2:1 sub-face contributes TWO slots (it is enumerated from both incident cells), and
/// under MPI the mirror slot of a seam sub-face is owned by the other rank, so `Σ_ranks` is
/// exactly the single-rank count — an integer decomposition-invariance gate.
template <unsigned Bits, class RegularFn, class FluidFn>
inline Index countCfCutFaces(const AmrPoisson<3, Bits>& ap, const BlockOctree<3, Bits>& t,
                             RegularFn&& regularOk, FluidFn&& fluidOk) {
  const Index n = t.numLeaves();
  // Per-leaf counts then a serial sum: disjoint writes (rung 1), and the total is an exact
  // integer under any schedule. One face traversal, the same shape as the CSR builders beside it.
  std::vector<Index> per(static_cast<std::size_t>(n), 0);
  hostParFor(n, [&](Index i) {
    if (!fluidOk(i))
      return;
    const unsigned Li = t.level(i);
    Index c = 0;
    ap.forEachFaceFull(i, [&](Index j, int, int, double, double, double) {
      if (ap.levelOf(j) == Li || !fluidOk(j))
        return;
      if (regularOk(i) && regularOk(j))
        return;
      ++c;
    });
    per[static_cast<std::size_t>(i)] = c;
  });
  Index cnt = 0;
  for (Index i = 0; i < n; ++i)
    cnt += per[static_cast<std::size_t>(i)];
  return cnt;
}

// ---- host applies (the oracle path; the device uses the same CSRs uploaded + SpMV kernels) ----

/// out(i) += Σ coef·f(slot) (the scalar overlay: momentum ∇² delta, gradient delta per axis).
inline void cfApplyHost(const CfCsr& c, const std::vector<double>& f, std::vector<double>& out) {
  const Index n = static_cast<Index>(c.start.size()) - 1;
  for (Index i = 0; i < n; ++i) {
    double acc = 0.0;
    for (Index k = c.start[static_cast<std::size_t>(i)];
         k < c.start[static_cast<std::size_t>(i) + 1]; ++k)
      acc += c.coef[static_cast<std::size_t>(k)] *
             f[static_cast<std::size_t>(c.slot[static_cast<std::size_t>(k)])];
    out[static_cast<std::size_t>(i)] += acc;
  }
}

/// out(i) += Σ coef·u[comp](slot) (the divergence overlay).
inline void cfApplyCompHost(const CfCompCsr& c, const std::array<std::vector<double>, 3>& u,
                            std::vector<double>& out) {
  const Index n = static_cast<Index>(c.start.size()) - 1;
  for (Index i = 0; i < n; ++i) {
    double acc = 0.0;
    for (Index k = c.start[static_cast<std::size_t>(i)];
         k < c.start[static_cast<std::size_t>(i) + 1]; ++k)
      acc += c.coef[static_cast<std::size_t>(k)] *
             u[static_cast<std::size_t>(c.comp[static_cast<std::size_t>(k)])]
              [static_cast<std::size_t>(c.slot[static_cast<std::size_t>(k)])];
    out[static_cast<std::size_t>(i)] += acc;
  }
}

// ---- device mirrors (Kokkos TUs only; include after a Kokkos-carrying header) ------------------
#ifdef KOKKOS_INLINE_FUNCTION

/// Device mirror of a CfCsr (empty when the scheme is standard / no C/F rows).
struct CfCsrDev {
  Index n = 0, nz = 0;
  View<Index> start, slot;
  View<double> coef;
};
struct CfCompCsrDev {
  Index n = 0, nz = 0;
  View<Index> start, slot;
  View<double> coef;
  View<int8_t> comp;
};

inline CfCsrDev uploadCfCsr(const CfCsr& h, const char* name) {
  CfCsrDev d;
  d.n = static_cast<Index>(h.start.size()) - 1;
  d.nz = static_cast<Index>(h.slot.size());
  if (d.nz == 0) {
    d.n = 0;
    return d;
  }
  d.start = toDevice(h.start, name);
  d.slot = toDevice(h.slot, name);
  d.coef = toDevice(h.coef, name);
  return d;
}
inline CfCompCsrDev uploadCfCompCsr(const CfCompCsr& h, const char* name) {
  CfCompCsrDev d;
  d.n = static_cast<Index>(h.start.size()) - 1;
  d.nz = static_cast<Index>(h.slot.size());
  if (d.nz == 0) {
    d.n = 0;
    return d;
  }
  d.start = toDevice(h.start, name);
  d.slot = toDevice(h.slot, name);
  d.coef = toDevice(h.coef, name);
  d.comp = toDevice(h.comp, name);
  return d;
}

/// out(i) += Σ coef·f(slot).
inline void cfApply(const CfCsrDev& c, View<const double> f, View<double> out) {
  if (c.n == 0)
    return;
  auto st = c.start;
  auto sl = c.slot;
  auto w = c.coef;
  Kokkos::parallel_for(
      "amr::cf_apply", c.n, KOKKOS_LAMBDA(const Index i) {
        double acc = 0.0;
        for (Index k = st(i); k < st(i + 1); ++k)
          acc += w(k) * f(sl(k));
        out(i) += acc;
      });
}

/// out(i) += Σ coef·u[comp](slot).
inline void cfApplyComp(const CfCompCsrDev& c, View<const double> u0, View<const double> u1,
                        View<const double> u2, View<double> out) {
  if (c.n == 0)
    return;
  auto st = c.start;
  auto sl = c.slot;
  auto w = c.coef;
  auto cp = c.comp;
  Kokkos::parallel_for(
      "amr::cf_apply_comp", c.n, KOKKOS_LAMBDA(const Index i) {
        double acc = 0.0;
        for (Index k = st(i); k < st(i + 1); ++k) {
          const int a = cp(k);
          const double v = (a == 0) ? u0(sl(k)) : (a == 1) ? u1(sl(k)) : u2(sl(k));
          acc += w(k) * v;
        }
        out(i) += acc;
      });
}

#endif  // KOKKOS_INLINE_FUNCTION

}  // namespace peclet::amr

#endif  // PECLET_AMR_CF_SCHEME_HPP
