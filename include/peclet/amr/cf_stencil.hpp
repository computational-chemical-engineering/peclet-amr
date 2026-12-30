// The stencils of the coarse/fine schemes: the value of ONE directed face as weighted cells. The
// operators that sum them into rows, the gate and the reasons for the schemes are in cf_scheme.hpp;
// every coordinate read here is announced to the leaf halo in cf_probe.hpp.
#ifndef PECLET_AMR_CF_STENCIL_HPP
#define PECLET_AMR_CF_STENCIL_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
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
/// coordinate probed here must also be probed in probeCfScheme (cf_probe.hpp).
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
/// sweep and asks the halo (probeSeamSplit, cf_probe.hpp, registers the coordinate).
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

}  // namespace detail
}  // namespace peclet::amr

#endif  // PECLET_AMR_CF_STENCIL_HPP
