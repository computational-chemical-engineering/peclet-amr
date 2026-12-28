// core — SAMPLED ghost-projection overlay: cut cells at MULTIPLE octree levels.
//
// The D1 machinery of docs/amr_mixed_level_cut_band_plan.md: the ghost overlay's ±2
// same-level chain entries become SAMPLE SLOTS — precomputed linear functionals of nearby
// fluid leaves. A same-level entry is the identity (today's behaviour, bit-identical on a
// uniform band); an entry across a 2:1 level boundary is a VIRTUAL SAMPLE at the uniform-grid
// position, reconstructed by DEGREE-2 least squares over fluid leaf point values (the M2
// verdict, tests/study_amr_seam_sample_order.cpp: degree-1 is an O(1) non-decaying matrix
// perturbation at 53% of the physical scale; degree-2 decays ~O(h) to 0.4%). Fallback cascade
// (fluid-only, M1-measured 0.1–0.5%): LS2 -> LS1 -> covering-leaf identity.
//
// CLASSIFICATION CONSISTENCY (the invariant that prevents double-counted fluxes): a face is
// closed in the overlay iff it is closed in the binary operator. Both derive from the SAME
// primitive — a (sub)face is open iff BOTH adjacent ACTUAL leaf centers are fluid and the
// float mean of their center samples is >= 0 (`sampledFaceOpen`; use `makeBinaryOpenFnMixed`
// for AmrPoisson::buildOpenness / AmrMultigrid::setOpenness). A row's own-face state takes
// its SIGN from this canonical rule (any-sub-face-open for a finer-across face — the closed
// sub-faces of a mixed face are then Neumann-zero, a counted Design-A-like local defect) and
// its MAGNITUDE (theta, closure weights) from the row's virtual uniform-position samples (the
// plan's D2 route, level-independent — identical to the classic builder on a uniform band).
//
// Everything is a pure function of (octree, sdf): deterministic under adaptivity (D6).
//
// LAYOUT. The builder and the `*Host` appliers are plain host C++ — they are the oracle path
// (flow_oracle.hpp `setGhostSampled`) and they also BUILD the weights the device consumes, so
// oracle==device parity holds by construction rather than by a second implementation. The
// device mirror (`GhostOverlaySampledDev`, `ghostApplyDeltaSampled`, `ghostDivergDeltaSampled`,
// `GhostGradCsrDev`) lives in the `#ifdef KOKKOS_INLINE_FUNCTION` section at the bottom, so a
// non-Kokkos TU can include this header and get the host half only. Driven from the device
// solver by `AmrFlow::setGhostSampled` (flow.hpp), single-rank AND distributed.
//
// STATUS (2026-08-30, plans §Phase 2 + amr_march_perf_and_distributed_plan.md): Phase-1 rungs 1–4
// and Phase 2 are done — momentum ξ-row seam correction, wall-aware C/F gates, the device mirror,
// the graded refinement policy API (refine.hpp `refineToSdfGraded`), family-free on a seamed mesh,
// and a seam offset converging at ~1.7–1.9 so seams do not set the order. DISTRIBUTED since rungs
// D0–D2: the cloud candidates are a deterministic `probeSlot` set (never a search over the local
// leaf array — that would make a cloud depend on what this rank owns), the builder probes inside
// prepareDistributed's discovery fixpoint, and the clouds read GHOST slots. Two frames meet here
// and coincide only single-rank: geometry is sampled at GLOBAL world points, `probeSlot` takes
// BLOCK-LOCAL fine coords — `frameShift`/`globalFine` carry that, and every default reduces the
// expressions to their single-rank form bit for bit. Anything reached through a probe is an
// EXTENDED slot: use `pres.levelOf`/`loOf`, never `t.level`/`t.bounds`, or a ghost reads past the
// end of the local arrays.
// KNOWN GAPS, in the plan's risk register: sub-face closures are unimplemented (the closed
// sub-faces of a mixed face are Neumann-zero — counted by `nMixedFace`, measured non-vanishing)
// and pocket cells are not excluded from LS clouds.
#ifndef PECLET_AMR_GHOST_PROJECTION_SAMPLED_HPP
#define PECLET_AMR_GHOST_PROJECTION_SAMPLED_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/cf_scheme.hpp"  // CfCsr + detail::{ScalarEnt, compactCsr} (mom seam delta)
#include "peclet/amr/common.hpp"
#include "peclet/amr/ghost_projection.hpp"
#include "peclet/amr/poisson.hpp"
#include "peclet/core/common/host_parallel.hpp"
#include "peclet/core/common/types.hpp"
#include "peclet/core/scheme/ghost_closure.hpp"

namespace peclet::amr {

/// Sampled overlay: the classic per-row fields (weights, states, rescale — `base`; base.nbr is
/// UNUSED) plus one linear functional per chain slot (r*15 + a*5 + (q+2)) in CSR form. An empty
/// functional reads 0 (a solid virtual position — the masked value, as in the classic appliers).
struct GhostOverlaySampled {
  GhostOverlay base;
  std::vector<Index> sampStart;  ///< [base.n*15 + 1]
  std::vector<Index> sampIdx;
  std::vector<double> sampW;
  std::vector<int8_t> sampFluid;  ///< [base.n*15] virtual position is fluid (gradient cascade)
  std::vector<Index> rowOf;       ///< [numLeaves] row index of a leaf, -1 if none
  /// A closed domain face (0..5) that a chain or a sample cloud reaches, −1 if none does. Such an
  /// overlay must not be used (docs/amr_domain_bc.md §4.6).
  int domainFace = -1;
  // build census (printed by the builder):
  long nIdentity = 0, nLS2 = 0, nLS1 = 0, nDegraded = 0, nSolidSlot = 0, nMixedFace = 0,
       nSignForced = 0;
};

namespace detail {

/// Gaussian elimination with partial pivoting (small dense normal equations).
inline bool gpsSolveDense(int n, double* A, double* b) {
  for (int k = 0; k < n; ++k) {
    int piv = k;
    for (int r = k + 1; r < n; ++r)
      if (std::fabs(A[r * n + k]) > std::fabs(A[piv * n + k]))
        piv = r;
    if (std::fabs(A[piv * n + k]) < 1e-14)
      return false;
    if (piv != k) {
      for (int c = k; c < n; ++c) {
        const double tmp = A[k * n + c];
        A[k * n + c] = A[piv * n + c];
        A[piv * n + c] = tmp;
      }
      const double tb = b[k];
      b[k] = b[piv];
      b[piv] = tb;
    }
    for (int r = k + 1; r < n; ++r) {
      const double f = A[r * n + k] / A[k * n + k];
      for (int c = k; c < n; ++c)
        A[r * n + c] -= f * A[k * n + c];
      b[r] -= f * b[k];
    }
  }
  for (int k = n - 1; k >= 0; --k) {
    for (int c = k + 1; c < n; ++c)
      b[k] -= A[k * n + c] * b[c];
    b[k] /= A[k * n + k];
  }
  return true;
}

/// DD1 (docs/amr_march_perf_and_distributed_plan.md) — the LS cloud's probe descent.
///
/// Enumerate the DISTINCT covering slots of every fine cell in the inclusive, unwrapped,
/// block-local fine-coord box [lo, hi], reaching the octree through `pres.probeSlot` ALONE — never
/// through a search over the local leaf array — so the enumerated set is a pure function of the
/// octree and identical under any decomposition (the D6 discipline). Probe a region's lo corner;
/// if the covering leaf contains the whole region, emit it; otherwise split the longest axis at
/// the COARSEST power-of-two boundary inside it (so regions stay octree-aligned) and recurse.
/// Terminal regions partition the box and each lies inside one leaf, so every leaf overlapping the
/// box is emitted at least once — and a leaf straddling a split is emitted several times, so
/// callers must dedup. Cost is O(#leaves overlapping the box) probes.
///
/// `wrapLocal(p)` returns the block-local coord of p's canonical (domain-wrapped) image — the
/// probe frame's offset from the frame `pres.loOf` answers in.
///
/// A negative slot (LeafHalo::kPending during the distributed discovery fixpoint, or a
/// non-periodic exit) is emitted as-is; by default its region is NOT descended (the leaf's extent
/// is unknown), so the fixpoint learns one octree level per round. `descendPending` (discovery
/// rounds ONLY — never the final build, whose enumeration must stay exact) splits a pending
/// region anyway, down to 4 fine cells per axis: every lo-corner probe registers a miss, so the
/// pending part of a box resolves at 4-cell granularity in ONE collective round and leaves finer
/// than 4 cells take at most two more — the D3 fix for the 5–9-round setup fixpoint. The extra
/// probes stay inside the box, and any leaf covering a coord in the box overlaps the box, which
/// the final enumeration visits anyway — so discovery resolves a superset of nothing: the ghost
/// set is unchanged.
template <unsigned Bits, class WrapFn, class EmitFn>
inline void forEachCoveringSlot(const AmrPoisson<3, Bits>& pres, const long lo[3], const long hi[3],
                                WrapFn&& wrapLocal, EmitFn&& emit, bool descendPending = false) {
  struct Box {
    long lo[3], hi[3];
  };
  constexpr int kMaxDepth = 192;
  Box stack[kMaxDepth];
  int top = 0;
  for (int d = 0; d < 3; ++d) {
    stack[0].lo[d] = lo[d];
    stack[0].hi[d] = hi[d];
  }
  ++top;
  while (top > 0) {
    const Box r = stack[--top];
    const std::array<long, 3> q{r.lo[0], r.lo[1], r.lo[2]};
    const auto [slot, L] = pres.probeSlot(q);
    if (slot < 0) {
      emit(slot);
      if (descendPending) {
        // Discovery: probe an ALIGNED lattice inside the pending region instead of splitting it.
        // Stride = a power of two chosen so the lattice is at most ~9 points per axis, floored at
        // 4: a leaf of size >= stride is stride-aligned (octree) and so is caught this round;
        // finer leaves surface next round as pending sub-regions a stride smaller — the unknown
        // shrinks geometrically, so the fixpoint needs O(log span) CHEAP rounds. Both properties
        // were learnt the hard way on the lmax=6 seam mesh: a recursive blind split's terminal
        // corners inherit each box's own offset and defeat the miss map's dedup (560184 distinct
        // pending coords, 8.5 s round 1), and a FIXED stride of 4 turns a coarse background
        // row's cloud — rho = 2.2·h(L) is domain-sized for a level-6 row — into a lattice over
        // the whole remote domain (263876 coords). Power-of-two alignment makes coords SHARED
        // between overlapping boxes; blocks are root-aligned, so local alignment IS global.
        long ext = 0;
        for (int d = 0; d < 3; ++d)
          ext = std::max(ext, r.hi[d] - r.lo[d] + 1);
        int k = 2;
        while ((1L << (k + 3)) < ext)
          ++k;  // stride*8 >= ext ⇒ <= 9 lattice points per axis
        const long st = 1L << k;
        auto alignUp = [k, st](long v) { return ((v + st - 1) >> k) << k; };
        for (long z = alignUp(r.lo[2]); z <= r.hi[2]; z += st)
          for (long y = alignUp(r.lo[1]); y <= r.hi[1]; y += st)
            for (long x = alignUp(r.lo[0]); x <= r.hi[0]; x += st)
              (void)pres.probeSlot(std::array<long, 3>{x, y, z});
      }
      continue;
    } else {
      const std::array<long, 3> wq = wrapLocal(q);
      const std::array<long, 3> llo = pres.loOf(slot);
      const long s = static_cast<long>(1) << L;
      bool covers = true;
      for (int d = 0; d < 3; ++d) {
        const long u = llo[d] + (r.lo[d] - wq[d]);  // the leaf's lo in the probe's frame
        if (u + s - 1 < r.hi[d]) {
          covers = false;
          break;
        }
      }
      if (covers) {
        emit(slot);
        continue;
      }
    }
    int ax = 0;
    for (int d = 1; d < 3; ++d)
      if (r.hi[d] - r.lo[d] > r.hi[ax] - r.lo[ax])
        ax = d;
    // Coarsest 2^k boundary in (lo, hi]: the highest bit where lo and hi differ.
    unsigned long long x = static_cast<unsigned long long>(r.lo[ax] ^ r.hi[ax]);
    int k = 0;
    while (x >>= 1)
      ++k;
    const long cut = ((r.lo[ax] >> k) + 1) << k;
    if (top + 2 > kMaxDepth)
      throw std::runtime_error("amr::forEachCoveringSlot: descent stack overflow");
    stack[top] = r;
    stack[top].hi[ax] = cut - 1;
    ++top;
    stack[top] = r;
    stack[top].lo[ax] = cut;
    ++top;
  }
}

inline void gpsMonomials(const double d[3], int deg, double* m, int& nm) {
  m[0] = 1.0;
  m[1] = d[0];
  m[2] = d[1];
  m[3] = d[2];
  nm = 4;
  if (deg >= 2) {
    m[4] = d[0] * d[0];
    m[5] = d[1] * d[1];
    m[6] = d[2] * d[2];
    m[7] = d[0] * d[1];
    m[8] = d[0] * d[2];
    m[9] = d[1] * d[2];
    nm = 10;
  }
}

}  // namespace detail

/// The canonical (sub)face openness for mixed-level cut bands: open iff both adjacent ACTUAL
/// leaf centers are fluid AND the float mean of the center samples is >= 0. Reduces to
/// makeBinaryOpenFn on a uniform finest band (centers at ±h0/2). Level-aware by construction —
/// the adjacent leaves are located through the octree, whatever their levels.
/// `origin` is the world origin of the octree's fine units (AmrFlow's origin). `frameShift` is
/// this block's global fine origin (D1): the face centroid `fc` arrives in GLOBAL world
/// coordinates — `buildOpenness` evaluates it there so every rank agrees bit for bit — while
/// `probeSlot` wants block-local coords. Zero single-rank, where the two frames coincide.
/// The adjacent slot is read through `pres.loOf`/`levelOf`, not `t.bounds`, so a GHOST slot
/// answers as well as a local leaf.
template <unsigned Bits, class SdfFn>
inline auto makeBinaryOpenFnMixed(const BlockOctree<3, Bits>& t, const AmrPoisson<3, Bits>& pres,
                                  SdfFn sdfFn, const Vec<3>& h0, Vec<3> origin,
                                  std::array<long, 3> frameShift = {}) {
  return [&t, &pres, sdfFn, h0, origin, frameShift](const Vec<3>& fc, int axis) -> double {
    (void)t;
    auto centerSample = [&](int side) -> std::pair<bool, float> {
      Vec<3> probe = fc;
      probe[axis] += side * 0.25 * h0[axis];  // strictly inside the adjacent leaf (per axis)
      std::array<long, 3> q{};
      for (int d = 0; d < 3; ++d)
        q[d] = static_cast<long>(std::floor((probe[d] - origin[d]) / h0[d])) - frameShift[d];
      const Index j = pres.probeSlot(q).first;
      if (j < 0)
        return {false, -1.0f};
      const auto lo = pres.loOf(j);
      const double s = static_cast<double>(Index(1) << pres.levelOf(j));
      Vec<3> c{};
      for (int d = 0; d < 3; ++d)
        c[d] = origin[d] + (static_cast<double>(lo[d] + frameShift[d]) + 0.5 * s) * h0[d];
      const double sd = sdfFn(c);
      return {sd > 0.0, static_cast<float>(sd)};
    };
    const auto [flM, sM] = centerSample(-1);
    const auto [flP, sP] = centerSample(+1);
    return (flM && flP && 0.5f * (sM + sP) >= 0.0f) ? 1.0 : 0.0;
  };
}

namespace detail {

/// The frames of the sampled builder (see `buildGhostOverlaySampled`): geometry at GLOBAL world
/// points, `probeSlot` at BLOCK-LOCAL fine coords (`shiftG` = this block's global fine origin,
/// `gfine` = the whole domain's fine extent), plus the cloud's per-axis order-key bins and
/// minimum-image period.
///
/// ---- DD1 (docs/amr_march_perf_and_distributed_plan.md): the LS cloud candidates are a
/// DETERMINISTIC PROBE SET, not a search over the local leaf array.
///
/// The set a cloud must contain is "every fluid leaf whose CENTER lies within rho of the sample
/// position" — a pure function of (octree, geometry). The old hash-bin search enumerated it by
/// walking THIS RANK's leaf array, which would make the cloud decomposition-DEPENDENT near a
/// block boundary (D6 forbids that). It is now enumerated by `detail::forEachCoveringSlot`, a
/// coordinate-space descent through `pres.probeSlot` — the route every other builder already uses
/// to reach across ranks.
///
/// ORDER is contractual: it fixes the floating-point value of the normal-matrix sums and hence
/// the weights. The enumeration is therefore re-sorted into the OLD bin traversal order — bins of
/// 4*h0 in (bx, by, bz) loop order, and within a bin ascending Morton code of the leaf's global
/// lo corner. That is bit-for-bit the old order (the leaf array is Z-order sorted, so ascending
/// code == ascending leaf index) and, unlike the leaf index, it is the same under any
/// decomposition.
///
/// The bins survive DD1 only as that order key, but `domain` below is also the minimum-image
/// PERIOD of the cloud metric, so it has to be the true one: F2 (§Findings, fixed on main before
/// this rung) derived it from the max leaf bound, which is INCLUSIVE, and the truncating /4 then
/// lost a whole bin — 4 fine cells short at every power-of-two domain. It is the octree's fine
/// extent, the period probeSlot and every other wrap already use. Single-rank the block IS the
/// domain; distributed (D1) it is `gfine`, the GLOBAL fine extent — a per-rank period would be
/// F2 all over again, in a decomposition-dependent coat.
/// AM4 (`docs/amr_anisotropic.md` §5): the ORDER-KEY bins and the minimum-image PERIOD both
/// become per-axis. `hb[d] = 4*h0[d]` keeps a bin four fine cells wide on every axis (so the
/// traversal order is the old one on a cubic grid, bit for bit), and the period is the true
/// world extent of each axis. NOTE the old single `domain` was the LONGEST axis's period, which
/// is wrong for the shorter axes of a NON-CUBIC brick whenever a cloud straddles the periodic
/// boundary there — pre-announced in the design note as the one place a bit can legitimately
/// move, and it moves toward the correct value.
struct GpsFrame {
  Vec<3> origin;
  Vec<3> h0;
  std::array<long, 3> shiftG;
  std::array<long, 3> gfine;
  double hb[3];
  double domain[3];
  long nbx;  ///< bin-index stride (order key only)

  GpsFrame(const Vec<3>& origin_, const Vec<3>& h0_, const std::array<long, 3>& shiftG_,
           const std::array<long, 3>& gfine_)
      : origin(origin_), h0(h0_), shiftG(shiftG_), gfine(gfine_) {
    long nb[3];
    for (int d = 0; d < 3; ++d) {
      hb[d] = 4.0 * h0[d];
      nb[d] = std::max<long>(1, gfine[d] / 4);
      domain[d] = static_cast<double>(gfine[d]) * h0[d];
    }
    nbx = std::max(std::max(nb[0], nb[1]), nb[2]);
  }

  /// World position -> block-local fine coord (the probe frame). Single-rank the shift is 0.
  void probeCoord(const Vec<3>& p, long q[3]) const {
    for (int d = 0; d < 3; ++d)
      q[d] = static_cast<long>(std::floor((p[d] - origin[d]) / h0[d])) - shiftG[d];
  }

  /// The block-local coord of p's canonical (domain-wrapped) image (`forEachCoveringSlot`'s wrap).
  std::array<long, 3> wrapLocal(const std::array<long, 3>& p) const {
    std::array<long, 3> q{};
    for (int d = 0; d < 3; ++d) {
      const long g = p[d] + shiftG[d];
      q[d] = ((g % gfine[d]) + gfine[d]) % gfine[d] - shiftG[d];
    }
    return q;
  }

  /// Minimum image of the axis-d offset `del` under the domain period.
  double minImage(double del, int d) const {
    if (del > 0.5 * domain[d])
      del -= domain[d];
    if (del < -0.5 * domain[d])
      del += domain[d];
    return del;
  }
};

/// Leaf centers + fluid flags of every slot a cloud can reach: the local leaves [0, n) and the
/// GHOST tail [n, n+nGhost) (empty single-rank).
struct GpsLeafGeometry {
  Index n = 0;
  std::vector<Vec<3>> cen;
  std::vector<char> fluid;
  std::vector<Vec<3>> cenG;
  std::vector<char> fluidG;

  const Vec<3>& centerOf(Index j) const {
    return j < n ? cen[static_cast<std::size_t>(j)] : cenG[static_cast<std::size_t>(j - n)];
  }
  char fluidOf(Index j) const {
    return j < n ? fluid[static_cast<std::size_t>(j)] : fluidG[static_cast<std::size_t>(j - n)];
  }
};

template <unsigned Bits, class SdfFn>
inline GpsLeafGeometry gpsLeafGeometry(const BlockOctree<3, Bits>& t,
                                       const AmrPoisson<3, Bits>& pres, SdfFn& sdf,
                                       const GpsFrame& fr) {
  const Index n = t.numLeaves();
  const Vec<3>& origin = fr.origin;
  const Vec<3>& h0 = fr.h0;
  const std::array<long, 3>& shiftG = fr.shiftG;
  // Leaf centers + fluid flags. Host-parallel (rung 4): per-leaf disjoint writes.
  std::vector<Vec<3>> cen(static_cast<std::size_t>(n));
  std::vector<char> fluid(static_cast<std::size_t>(n));
  hostParFor(n, [&](Index i) {
    auto b = t.bounds(i);
    const double s = static_cast<double>(Index(1) << t.level(i));
    Vec<3> c{};
    for (int d = 0; d < 3; ++d)
      c[d] = origin[d] +
             (static_cast<double>(b[0][d]) + static_cast<double>(shiftG[d]) + 0.5 * s) * h0[d];
    cen[static_cast<std::size_t>(i)] = c;
    fluid[static_cast<std::size_t>(i)] = sdf(c) > 0.0 ? 1 : 0;
  });

  // D2: the same two per-slot facts for the GHOST tail [n, n+nGhost). A ghost's geometry is
  // recomputed here rather than exchanged: `loOf` is the covering leaf's global anchor and the
  // level is the owner's, so `sdf(centre)` reproduces the owner's own value bit for bit (the same
  // argument buildOpenness's ghost rows rest on). Empty single-rank — there are no ghosts.
  const Index ng = pres.numGhosts();
  std::vector<Vec<3>> cenG(static_cast<std::size_t>(ng));
  std::vector<char> fluidG(static_cast<std::size_t>(ng));
  for (Index g = 0; g < ng; ++g) {
    const auto lo = pres.loOf(n + g);
    const double s = static_cast<double>(Index(1) << pres.levelOf(n + g));
    Vec<3> c{};
    for (int d = 0; d < 3; ++d)
      c[d] = origin[d] + (static_cast<double>(lo[d] + shiftG[d]) + 0.5 * s) * h0[d];
    cenG[static_cast<std::size_t>(g)] = c;
    fluidG[static_cast<std::size_t>(g)] = sdf(c) > 0.0 ? 1 : 0;
  }
  return GpsLeafGeometry{n, std::move(cen), std::move(fluid), std::move(cenG), std::move(fluidG)};
}

/// One accepted row of PASS 1, staged per leaf (see `buildGhostOverlaySampled`, rung 4).
struct GpsRowStage {
  Index cell = 0;
  float rescale = 0.0f;
  int8_t coupled = 0;
  int8_t state[6] = {};
  float th[6] = {};
  float w_bc[6] = {};
  float w_n1[6] = {};
  float w_n2[6] = {};
  float wm_n1[6] = {};
  float wm_n2[6] = {};
  double invh[3] = {0.0, 0.0, 0.0};  ///< Phase 3: 1/cellWidth per axis
  int8_t sampFluid[15] = {};
  Index sampCnt[15] = {};
  std::vector<Index> sIdx;
  std::vector<double> sW;
  long nIdentity = 0;
  long nLS2 = 0;
  long nLS1 = 0;
  long nDegraded = 0;
  long nSolidSlot = 0;
};

/// The least-squares sample cloud: candidates in the canonical (bin, Morton) order of `GpsFrame`,
/// the LS weights, and the LS2 -> LS1 -> degraded cascade of one chain slot.
///
/// ---- M2a cloud-economy knobs (both default to the shipped behaviour exactly; see
/// `buildGhostOverlaySampled`): `rhoFactor` the radius factor (rho = factor * max(h, H)),
/// `maxN` keep only the N nearest candidates (0 = no cap). `discovery`: probe-only mode.
template <unsigned Bits>
struct GpsCloud {
  using Oct = BlockOctree<3, Bits>;
  using Code = typename Oct::Code;
  struct Cand {
    long bin;
    Code key;
    Index slot;
    double d2;
  };

  const AmrPoisson<3, Bits>& pres;
  const GpsLeafGeometry& geo;
  const GpsFrame& fr;
  double rhoFactor;
  long maxN;
  bool discovery;
  std::atomic<int>& domainFace;  ///< GhostOverlaySampled::domainFace, set by any leaf's cloud

  /// Record a closed domain face that the box [qlo, qhi] of finest cells reaches past.
  void noteClosedFaces(const long (&qlo)[3], const long (&qhi)[3]) const {
    for (int d = 0; d < 3; ++d) {
      if (pres.closedDomainFace(2 * d) && qlo[d] + fr.shiftG[d] < 0)
        domainFace = 2 * d;
      if (pres.closedDomainFace(2 * d + 1) && qhi[d] + fr.shiftG[d] >= fr.gfine[d])
        domainFace = 2 * d + 1;
    }
  }

  // The order key: the Morton code of the slot's GLOBAL lo corner. `loOf` serves local leaves and
  // ghosts alike (a ghost's lo IS its owner's, in this block's frame), so the key of a leaf is the
  // same number on every rank that can see it — which is what makes the cloud's accumulation order
  // decomposition-independent (D6) rather than merely deterministic.
  Code keyOf(Index j) const {
    const auto lo = pres.loOf(j);
    std::array<typename Oct::Coord, 3> q{};
    for (int d = 0; d < 3; ++d)
      q[d] = static_cast<typename Oct::Coord>(lo[d] + fr.shiftG[d]);
    return Oct::M::encode(q).code();
  }

  /// Cloud candidates at world position p, radius rho: every fluid slot whose center is inside
  /// the axis-scaled ball, capped to the nearest maxN, sorted by (bin, Morton key). False in a
  /// discovery round (the misses are registered, nothing is collected).
  bool candidates(const Vec<3>& p, const double rho[3], std::vector<Cand>& cand) const {
    const Vec<3>& origin = fr.origin;
    const Vec<3>& h0 = fr.h0;
    // (1) every leaf overlapping the fine-cell box that contains the ball (a leaf whose center is
    //     in the ball contains that center, so it overlaps the box).
    long qlo[3];
    long qhi[3];
    for (int d = 0; d < 3; ++d) {
      qlo[d] = static_cast<long>(std::floor((p[d] - origin[d] - rho[d]) / h0[d])) - fr.shiftG[d];
      qhi[d] = static_cast<long>(std::floor((p[d] - origin[d] + rho[d]) / h0[d])) - fr.shiftG[d];
    }
    noteClosedFaces(qlo, qhi);
    std::vector<Index> slots;
    detail::forEachCoveringSlot(
        pres, qlo, qhi, [&](const std::array<long, 3>& q) { return fr.wrapLocal(q); },
        [&](Index s) {
          if (!discovery)
            slots.push_back(s);
        },
        /*descendPending=*/discovery);
    if (discovery)
      return false;  // probe-only: the misses are registered, the weights are never consumed
    std::sort(slots.begin(), slots.end());
    slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
    // (2) keep the fluid ones whose center is inside the ball (the old predicate, verbatim).
    cand.reserve(slots.size());
    for (Index j : slots) {
      if (j < 0)
        continue;  // kPending: a discovery round; this pass's result is discarded anyway
      if (!geo.fluidOf(j))
        continue;
      double r2 = 0;
      double q2 = 0;
      for (int d = 0; d < 3; ++d) {
        const double del = fr.minImage(geo.centerOf(j)[d] - p[d], d);
        r2 += del * del;  // the (distance^2) tie-break key of the nearest-N cap
        const double u = del / rho[d];
        q2 += u * u;  // the axis-scaled ball predicate
      }
      if (q2 > 1.0)
        continue;
      const Vec<3>& cj = geo.centerOf(j);
      const long bx = static_cast<long>((cj[0] - origin[0]) / fr.hb[0]) % fr.nbx;
      const long by = static_cast<long>((cj[1] - origin[1]) / fr.hb[1]) % fr.nbx;
      const long bz = static_cast<long>((cj[2] - origin[2]) / fr.hb[2]) % fr.nbx;
      cand.push_back(Cand{(bz * fr.nbx + by) * fr.nbx + bx, keyOf(j), j, r2});
    }
    if (maxN > 0 && static_cast<long>(cand.size()) > maxN) {
      // nearest-N by (distance^2, global Morton key): a strict, geometry-only total order.
      std::nth_element(
          cand.begin(), cand.begin() + maxN, cand.end(),
          [](const Cand& a, const Cand& b) { return a.d2 != b.d2 ? a.d2 < b.d2 : a.key < b.key; });
      cand.resize(static_cast<std::size_t>(maxN));
    }
    std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
      return a.bin != b.bin ? a.bin < b.bin : a.key < b.key;
    });
    return true;
  }

  /// (3) the candidates' slots in the canonical bin traversal order.
  void canonicalOrder(const Vec<3>& p, const double rho[3], const std::vector<Cand>& cand,
                      std::vector<Index>& pts) const {
    const long nbx = fr.nbx;
    pts.reserve(cand.size());
    long lo[3];
    long hi[3];
    for (int d = 0; d < 3; ++d) {
      lo[d] = static_cast<long>(std::floor((p[d] - fr.origin[d] - rho[d]) / fr.hb[d]));
      hi[d] = static_cast<long>(std::floor((p[d] - fr.origin[d] + rho[d]) / fr.hb[d]));
    }
    for (long bx = lo[0]; bx <= hi[0]; ++bx)
      for (long by = lo[1]; by <= hi[1]; ++by)
        for (long bz = lo[2]; bz <= hi[2]; ++bz) {
          const long wx = (bx % nbx + nbx) % nbx;
          const long wy = (by % nbx + nbx) % nbx;
          const long wz = (bz % nbx + nbx) % nbx;
          const long bl = (wz * nbx + wy) * nbx + wx;
          auto it = std::lower_bound(cand.begin(), cand.end(), bl,
                                     [](const Cand& c, long v) { return c.bin < v; });
          for (; it != cand.end() && it->bin == bl; ++it)
            pts.push_back(it->slot);
        }
  }

  /// The monomials of slot j's minimum-image offset from p, scaled per axis by H; returns their
  /// count.
  int monomials(Index j, const Vec<3>& p, const double H[3], int deg, double* mono) const {
    double d[3];
    for (int dd = 0; dd < 3; ++dd) {
      const double del = fr.minImage(geo.centerOf(j)[dd] - p[dd], dd);
      d[dd] = del / H[dd];
    }
    int nm = 0;
    detail::gpsMonomials(d, deg, mono, nm);
    return nm;
  }

  /// LS functional at world position p, degree deg, radius rho, scale H: returns the (idx, w)
  /// list. Weight vector w_j = mono(d_j) . M^{-1} e0 with M the normal matrix.
  /// AM3 (`docs/amr_anisotropic.md` §5): the cloud metric is the INDEX-SPACE one — the ball
  /// `sum_d (del_d/rho_d)^2 <= 1` with `rho_d` the radius factor times the coarser of the two
  /// widths ON AXIS d, and the monomials built on `del_d/H_d`. The degree-2 polynomial space is
  /// closed under a per-axis scaling, so this is the SAME least-squares functional as the cubic
  /// one up to round-off, and bitwise identical when the three spacings agree.
  bool functional(const Vec<3>& p, const double rho[3], const double H[3], int deg,
                  std::vector<Index>& idx, std::vector<double>& w) const {
    idx.clear();
    w.clear();
    std::vector<Cand> cand;
    if (!candidates(p, rho, cand))
      return false;
    std::vector<Index> pts;
    canonicalOrder(p, rho, cand, pts);
    const int need = deg >= 2 ? 12 : 5;
    if (static_cast<long>(pts.size()) < need)
      return false;
    double A[100] = {};
    double e0[10] = {};
    int nm = 0;
    double mono[10];
    for (Index j : pts) {
      nm = monomials(j, p, H, deg, mono);
      for (int r = 0; r < nm; ++r)
        for (int c = 0; c < nm; ++c)
          A[r * nm + c] += mono[r] * mono[c];
    }
    e0[0] = 1.0;
    if (!detail::gpsSolveDense(nm, A, e0))
      return false;
    for (Index j : pts) {
      nm = monomials(j, p, H, deg, mono);
      double wj = 0;
      for (int k = 0; k < nm; ++k)
        wj += mono[k] * e0[k];
      idx.push_back(j);
      w.push_back(wj);
    }
    return true;
  }

  /// The LS2 -> LS1 -> covering-leaf identity cascade of a fluid virtual position p of row i,
  /// covered by slot j, appended to the row's stage. False in a discovery round.
  bool slotCascade(Index i, Index j, const Vec<3>& p, GpsRowStage& st) const {
    // AM3: the scale and the cloud radius are PER AXIS — the coarser of the two widths on
    // each axis. On a cubic octree all three are the same double, so the cloud, its
    // accumulation order and its weights are the pre-Phase-3 ones bit for bit.
    double H[3];
    double rho[3];
    for (int d = 0; d < 3; ++d) {
      const double hd = pres.cellWidth(i, d);
      H[d] = (j >= 0) ? pres.cellWidth(j, d) : hd;
      rho[d] = rhoFactor * std::max(hd, H[d]);
    }
    std::vector<Index> idx;
    std::vector<double> w;
    if (discovery) {
      // Probe-only: one descent registers the box's misses; the degree-1 retry would descend
      // the SAME box, so it is skipped along with everything below that reads the weights.
      (void)functional(p, rho, H, 2, idx, w);
      return false;
    }
    if (functional(p, rho, H, 2, idx, w)) {
      ++st.nLS2;
    } else if (functional(p, rho, H, 1, idx, w)) {
      ++st.nLS1;
    } else if (j >= 0 && geo.fluidOf(j)) {
      idx.assign(1, j);
      w.assign(1, 1.0);
      ++st.nDegraded;
    } else {
      ++st.nDegraded;  // no support at all: reads 0 (fluid-only cascade floor)
    }
    for (std::size_t k = 0; k < idx.size(); ++k) {
      st.sIdx.push_back(idx[k]);
      st.sW.push_back(w[k]);
    }
    return true;
  }
};

/// A fluid leaf's virtual uniform-position float samples (theta / closure magnitudes — the D2
/// route) with the own-face signs forced to the canonical rule, and the two per-leaf census
/// counts of that forcing.
struct GpsLeafFaces {
  float Cq[3][5];
  float F[3][4];
  uint8_t signForced = 0;
  uint8_t mixedFace = 0;

  /// Non-clean test (canonical own faces + virtual +/-1 centers), as the classic builder.
  bool clean() const {
    bool clean = true;
    for (int a = 0; a < 3; ++a)
      clean = clean && Cq[a][1] >= 0.0f && Cq[a][3] >= 0.0f && F[a][1] >= 0.0f && F[a][2] >= 0.0f;
    return clean;
  }
};

template <unsigned Bits, class SdfFn>
inline GpsLeafFaces gpsLeafFaces(const AmrPoisson<3, Bits>& pres, const GpsLeafGeometry& geo,
                                 SdfFn& sdf, Index i) {
  GpsLeafFaces lf;
  float(&Cq)[3][5] = lf.Cq;
  float(&F)[3][4] = lf.F;
  const Vec<3>& c = geo.cen[static_cast<std::size_t>(i)];
  // AM2 (`docs/amr_anisotropic.md` §5): a virtual sample sits `q` cells out along axis `a`, so
  // it steps by THAT axis's cell width. Identical to the single `h` on a cubic octree.
  for (int a = 0; a < 3; ++a) {
    const double ha = pres.cellWidth(i, a);
    for (int q = -2; q <= 2; ++q) {
      Vec<3> p = c;
      p[a] += static_cast<double>(q) * ha;
      Cq[a][q + 2] = static_cast<float>(sdf(p));
    }
    for (int m = 0; m < 4; ++m)
      F[a][m] = 0.5f * (Cq[a][m] + Cq[a][m + 1]);
  }
  // Canonical own-face openness (any-sub-face-open across finer neighbours): force the SIGN
  // of the own-face F entries to the canonical rule so overlay-closed <=> binary-closed.
  bool anyOpen[6] = {};  // slot k = 2*axis + (0 plus, 1 minus)
  int nSub[6] = {};
  const float si0 = static_cast<float>(sdf(c));
  pres.forEachFaceFull(i, [&](Index j, int axis, int dir, double, double, double) {
    const int face = 2 * axis + (dir > 0 ? 0 : 1);
    ++nSub[face];
    if (j >= 0 && geo.fluidOf(j)) {
      const float sj = static_cast<float>(sdf(geo.centerOf(j)));
      if (0.5f * (si0 + sj) >= 0.0f)
        anyOpen[face] = true;
    }
  });
  for (int k = 0; k < 6; ++k) {
    const int a = k / 2;
    const int m = (k & 1) ? 1 : 2;  // minus own face = F[a][1], plus own face = F[a][2]
    const bool virtOpen = F[a][m] >= 0.0f && Cq[a][(k & 1) ? 1 : 3] > 0.0f && Cq[a][2] > 0.0f;
    if (virtOpen != anyOpen[k]) {
      // Marginal face where the virtual and canonical classifications disagree: force the
      // canonical sign (overlay-closed <=> binary-closed), keep the (small) magnitude.
      ++lf.signForced;
      const float mag = std::fabs(F[a][m]) > 0.0f ? std::fabs(F[a][m]) : 1e-6f;
      F[a][m] = anyOpen[k] ? mag : -mag;
    }
    if (nSub[k] > 1 && !anyOpen[k])
      ++lf.mixedFace;  // coarse face fully closed against finer neighbours
  }
  return lf;
}

/// Fill row i's classic per-row fields into a stage, or null for a rejected row.
template <unsigned Bits>
inline std::unique_ptr<GpsRowStage> gpsStageRow(const AmrPoisson<3, Bits>& pres, Index i,
                                                const GpsLeafFaces& lf, int matrixOrder,
                                                int rhsOrder) {
  // Fill the row into a scratch ONE-row overlay (gpFillRow writes ov.field(slot), so it needs a
  // GhostOverlayRef; slot 0 of a private overlay gives the identical arithmetic).
  GhostOverlay one;
  one.cell.resize(1);
  one.rescale.resize(1);
  one.coupled.resize(1);
  one.state.resize(6);
  one.th.resize(6);
  one.w_bc.resize(6);
  one.w_n1.resize(6);
  one.w_n2.resize(6);
  one.wm_n1.resize(6);
  one.wm_n2.resize(6);
  detail::GhostOverlayRef ref{one};
  if (!scheme::gpFillRow(ref, 0, i, lf.F, lf.Cq, matrixOrder, rhsOrder))
    return nullptr;  // rejected row: nothing staged (the old code's resize(slot) rollback)

  auto st = std::make_unique<GpsRowStage>();
  st->cell = one.cell[0];
  st->rescale = one.rescale[0];
  st->coupled = one.coupled[0];
  for (int k = 0; k < 6; ++k) {
    st->state[k] = one.state[static_cast<std::size_t>(k)];
    st->th[k] = one.th[static_cast<std::size_t>(k)];
    st->w_bc[k] = one.w_bc[static_cast<std::size_t>(k)];
    st->w_n1[k] = one.w_n1[static_cast<std::size_t>(k)];
    st->w_n2[k] = one.w_n2[static_cast<std::size_t>(k)];
    st->wm_n1[k] = one.wm_n1[static_cast<std::size_t>(k)];
    st->wm_n2[k] = one.wm_n2[static_cast<std::size_t>(k)];
  }
  for (int a = 0; a < 3; ++a)  // Phase 3: per axis
    st->invh[a] = 1.0 / pres.cellWidth(i, a);
  return st;
}

/// Sample functionals for the 15 chain slots of row i (level Li) into its stage.
template <unsigned Bits, class SdfFn>
inline void gpsChainSlots(const GpsCloud<Bits>& cloud, SdfFn& sdf, Index i, unsigned Li,
                          GpsRowStage& st) {
  const AmrPoisson<3, Bits>& pres = cloud.pres;
  const Vec<3>& c = cloud.geo.cen[static_cast<std::size_t>(i)];
  for (int a = 0; a < 3; ++a)
    for (int q = -2; q <= 2; ++q) {
      const int sl = a * 5 + (q + 2);
      const Index nBefore = static_cast<Index>(st.sIdx.size());
      Vec<3> p = c;
      p[a] += static_cast<double>(q) * pres.cellWidth(i, a);  // AM2: per-axis step
      // Recover the covering leaf: floor the world position to fine units (a level-L cell
      // center is lo + 0.5*2^L in fine units, so the floor lands inside the cell), then into
      // the block-local probe frame.
      long lcq[3];
      cloud.fr.probeCoord(p, lcq);
      const std::array<long, 3> lc{lcq[0], lcq[1], lcq[2]};
      const Index j = pres.probeSlot(lc).first;
      const bool fluidP = sdf(p) > 0.0;
      st.sampFluid[sl] = fluidP ? 1 : 0;
      // `pres.levelOf`, never `t.level`: D2 made `j` an EXTENDED slot, and a ghost index
      // read out of the local level array — silently reporting a wrong level, which sent
      // same-level covers down the least-squares branch instead of the identity one.
      if (q == 0 || (j >= 0 && pres.levelOf(j) == Li)) {
        // own cell or same-level cover: identity (the classic chain; bit-identical band).
        if (j >= 0 && cloud.geo.fluidOf(j) == (fluidP ? 1 : 0)) {
          st.sIdx.push_back(j);
          st.sW.push_back(1.0);
          ++st.nIdentity;
        } else if (j >= 0) {
          st.sIdx.push_back(j);  // marginal float disagreement: still the covering value
          st.sW.push_back(1.0);
          ++st.nIdentity;
        }
        st.sampCnt[sl] = static_cast<Index>(st.sIdx.size()) - nBefore;
        continue;
      }
      if (!fluidP) {
        // solid virtual position: empty functional (reads the masked 0).
        ++st.nSolidSlot;
        st.sampCnt[sl] = 0;
        continue;
      }
      if (!cloud.slotCascade(i, j, p, st))
        continue;  // discovery round
      st.sampCnt[sl] = static_cast<Index>(st.sIdx.size()) - nBefore;
    }
}

/// PASS 2 (serial, order-preserving): append the staged rows in LEAF order — the row order, the
/// 15-slot order and the sampStart/sampIdx/sampW concatenation are exactly what the old single
/// pass produced.
inline void gpsAppendStages(GhostOverlaySampled& ov,
                            const std::vector<std::unique_ptr<GpsRowStage>>& stages,
                            const std::vector<uint8_t>& sfPer, const std::vector<uint8_t>& mfPer) {
  const Index n = static_cast<Index>(stages.size());
  std::vector<Index> sIdx;
  std::vector<double> sW;
  for (Index i = 0; i < n; ++i) {
    ov.nSignForced += sfPer[static_cast<std::size_t>(i)];
    ov.nMixedFace += mfPer[static_cast<std::size_t>(i)];
    const GpsRowStage* st = stages[static_cast<std::size_t>(i)].get();
    if (!st)
      continue;
    ov.base.cell.push_back(st->cell);
    ov.base.rescale.push_back(st->rescale);
    ov.base.coupled.push_back(st->coupled);
    for (int k = 0; k < 6; ++k) {
      ov.base.state.push_back(st->state[k]);
      ov.base.th.push_back(st->th[k]);
      ov.base.w_bc.push_back(st->w_bc[k]);
      ov.base.w_n1.push_back(st->w_n1[k]);
      ov.base.w_n2.push_back(st->w_n2[k]);
      ov.base.wm_n1.push_back(st->wm_n1[k]);
      ov.base.wm_n2.push_back(st->wm_n2[k]);
    }
    Index acc = static_cast<Index>(sIdx.size());
    for (int sl = 0; sl < 15; ++sl) {
      ov.sampFluid.push_back(st->sampFluid[sl]);
      acc += st->sampCnt[sl];
      ov.sampStart.push_back(acc);
    }
    sIdx.insert(sIdx.end(), st->sIdx.begin(), st->sIdx.end());
    sW.insert(sW.end(), st->sW.begin(), st->sW.end());
    ov.nIdentity += st->nIdentity;
    ov.nLS2 += st->nLS2;
    ov.nLS1 += st->nLS1;
    ov.nDegraded += st->nDegraded;
    ov.nSolidSlot += st->nSolidSlot;
    for (int a = 0; a < 3; ++a)
      ov.base.invh.push_back(st->invh[a]);
    ov.rowOf[static_cast<std::size_t>(i)] = ov.base.n;
    ++ov.base.n;
  }
  ov.sampIdx = std::move(sIdx);
  ov.sampW = std::move(sW);
}

}  // namespace detail

/// Build the sampled overlay. Rows: fluid-centered leaves that are non-clean under the
/// canonical/virtual classification (see header). Requires pres.init done; does NOT require
/// openness built (the canonical rule is self-computed from the SDF).
///
/// DISTRIBUTED (rung D1). Two frames meet in this builder and they only coincide single-rank:
/// geometry is evaluated at GLOBAL world points (so every rank samples the SDF at bit-identical
/// coordinates — `AmrPoisson::setFrameShift`'s contract), while `probeSlot` takes BLOCK-LOCAL fine
/// coords. `frameShift` is this block's global fine origin and `globalFine` the whole domain's
/// fine extent; both default to the single-rank values (zero shift, the block's own extent), which
/// makes every expression below reduce to what it was, bit for bit.
///
/// `discovery` (D3 setup-cost fix; prepareDistributed's fixpoint rounds ONLY, never the real
/// build): probe-only mode. The control flow — every SDF evaluation, every gate, every probe —
/// is IDENTICAL to a real build, so the miss set registered through the resolver seam is a
/// superset of what the real build needs (the descent additionally splits pending regions), but
/// the least-squares work whose results a discovery round discards is skipped: no candidate
/// collection, no sort, no normal matrix, no solve, no second (degree-1) descent of the same box,
/// no pass 2, no census print. If discovery ever under-probed, the real build would hit
/// `LeafHalo::resolve: unknown coord after finalize()` — a throw, never silent corruption.
///
/// Stages (`detail::Gps*`): the frames and cloud bins (`GpsFrame`), leaf/ghost centers and fluid
/// flags (`gpsLeafGeometry`), the LS cloud (`GpsCloud`); per fluid leaf in PASS 1 the canonical
/// face samples (`gpsLeafFaces`), the classic row fields (`gpsStageRow`) and the 15 chain-slot
/// functionals (`gpsChainSlots`); PASS 2 the in-order append (`gpsAppendStages`).
template <unsigned Bits, class SdfFn>
inline GhostOverlaySampled buildGhostOverlaySampled(
    const BlockOctree<3, Bits>& t, const AmrPoisson<3, Bits>& pres, SdfFn&& sdf, int matrixOrder,
    int rhsOrder, Vec<3> origin = Vec<3>{}, const std::array<long, 3>* globalFine = nullptr,
    std::array<long, 3> frameShift = {}, bool discovery = false, double rhoFactor = 2.2,
    long maxSamples = 0) {
  GhostOverlaySampled ov;
  const Index n = t.numLeaves();
  // Phase 3 (`docs/amr_anisotropic.md` §5): the ROOT spacing per axis. `pres.h0()` already is
  // it; recovering it from `cellWidth(0)` (as this line did) only ever worked because the cells
  // were cubes.
  const Vec<3> h0 = pres.h0();
  const auto fe = pres.fineExt();
  const std::array<long, 3> shiftG = frameShift;
  const std::array<long, 3> gfine =
      globalFine ? *globalFine
                 : std::array<long, 3>{static_cast<long>(fe[0]), static_cast<long>(fe[1]),
                                       static_cast<long>(fe[2])};
  const detail::GpsFrame fr(origin, h0, shiftG, gfine);
  const detail::GpsLeafGeometry geo = detail::gpsLeafGeometry(t, pres, sdf, fr);

  // ---- M2a cloud-economy knobs (both default to the shipped behaviour exactly) -----------------
  // A degree-2 least squares needs 12 points; the shipped radius gathers 95-162 (M1). The two
  // arguments let the cloud-economy study vary the sampling without touching production defaults:
  //   rhoFactor   radius factor, default 2.2  (rho = factor * max(h, H))
  //   maxSamples  keep only the N nearest candidates, default 0 = no cap
  // (AmrFlow::setGhostSampled(on, rho, maxSamples) / Python set_ghost_sampled(on, rho=,
  // max_samples=); until 2026-09-10 these were the PECLET_CORE_GPS_RHO / _MAXN environment
  // variables — QUALITY_PLAN D3 makes every result-changing knob an explicit argument.)
  // The cap selects by (distance^2, then global Morton key) — a total order that is a pure
  // function of geometry, so the kept SET is decomposition-independent like everything else here;
  // the kept candidates are then emitted in the unchanged canonical (bin, Morton) order, so the
  // accumulation discipline is untouched. Capping changes the WEIGHTS, which is exactly what the
  // study measures — it is never on by default.
  const double gpsRhoFactor = rhoFactor > 0.0 ? rhoFactor : 2.2;
  const long gpsMaxN = maxSamples > 0 ? maxSamples : 0;
  std::atomic<int> domainFace{-1};
  const detail::GpsCloud<Bits> cloud{pres, geo, fr, gpsRhoFactor, gpsMaxN, discovery, domainFace};

  ov.rowOf.assign(static_cast<std::size_t>(n), -1);
  ov.sampStart.assign(1, 0);

  // ---- Rung 4 (setup-parallel plan, D2's third pattern): the single sequential-append pass is
  // split in two. PASS 1 (below, host-parallel) does ALL the geometry per leaf and stages an
  // accepted row into that leaf's OWN heap-allocated RowStage — nothing is appended to `ov`, so
  // there is no `slot = ov.base.n` cursor to serialize on. PASS 2 (serial, after) walks the
  // leaves IN ORDER and appends the staged rows, which reproduces today's row order and CSR slot
  // order EXACTLY: row order = leaf order, and within a row the 15 chain slots in (a, q) order
  // with each slot's entries in the order GpsCloud::functional produced them. Nothing is classified
  // twice — the plan permits it (row state is a pure function of geometry) but staging is
  // cheaper.
  //
  // Only ~13% of leaves become rows, so stages are allocated per accepted row (a null pointer for
  // every clean/solid leaf) rather than as a dense array.
  //
  // NOTE the cloud's candidate ORDER sets the order the LS normal-matrix sums are accumulated,
  // i.e. the floating-point value of the weights; DD1's canonical (bin, Morton) sort above pins it
  // independently of both the thread schedule and the decomposition.
  std::vector<std::unique_ptr<detail::GpsRowStage>> stages(static_cast<std::size_t>(n));
  // Per-leaf census slots for the two counters that are tallied over EVERY fluid leaf (clean rows
  // included), summed in leaf order in pass 2 — integers, so the total is order-independent.
  std::vector<uint8_t> sfPer(static_cast<std::size_t>(n), 0);
  std::vector<uint8_t> mfPer(static_cast<std::size_t>(n), 0);

  hostParFor(n, [&](Index i) {
    if (!geo.fluid[static_cast<std::size_t>(i)])
      return;
    const detail::GpsLeafFaces lf = detail::gpsLeafFaces(pres, geo, sdf, i);
    sfPer[static_cast<std::size_t>(i)] = lf.signForced;
    mfPer[static_cast<std::size_t>(i)] = lf.mixedFace;
    if (lf.clean())
      return;
    auto st = detail::gpsStageRow(pres, i, lf, matrixOrder, rhsOrder);
    if (!st)
      return;
    detail::gpsChainSlots(cloud, sdf, i, t.level(i), *st);
    stages[static_cast<std::size_t>(i)] = std::move(st);
  });

  if (discovery) {
    // A discovery round consumes nothing staged: the misses are in the resolver, which is the
    // whole point. Return the empty overlay without pass 2 or the census line.
    return ov;
  }

  detail::gpsAppendStages(ov, stages, sfPer, mfPer);
  ov.domainFace = domainFace;
  for (const Index s : ov.sampIdx)
    if (const int f = pres.domainFaceOf(s); f >= 0)
      ov.domainFace = f;
  std::fprintf(stderr,
               "[peclet.amr] sampled ghost overlay: %lld rows | slots identity %ld, LS2 %ld, "
               "LS1 %ld, degraded %ld, solid %ld | csr %lld | sign-forced faces %ld, closed mixed "
               "faces %ld\n",
               static_cast<long long>(ov.base.n), ov.nIdentity, ov.nLS2, ov.nLS1, ov.nDegraded,
               ov.nSolidSlot, static_cast<long long>(ov.sampIdx.size()), ov.nSignForced,
               ov.nMixedFace);
  return ov;
}

/// Evaluate slot (r, a, q) of a scalar leaf field. Empty functional reads 0.
inline double gpsSample(const GhostOverlaySampled& ov, Index r, int a, int q,
                        const std::vector<double>& x) {
  const std::size_t s = static_cast<std::size_t>(r * 15 + a * 5 + (q + 2));
  double v = 0.0;
  for (Index k = ov.sampStart[s]; k < ov.sampStart[s + 1]; ++k)
    v += ov.sampW[static_cast<std::size_t>(k)] *
         x[static_cast<std::size_t>(ov.sampIdx[static_cast<std::size_t>(k)])];
  return v;
}

/// Matrix overlay (sampled): y currently holds the BINARY L matvec; overwrite overlay rows with
/// y = rho·(y + invh²·Delta) — the sampled analog of ghostApplyDeltaHost.
inline void ghostApplyDeltaSampledHost(const GhostOverlaySampled& ov, const std::vector<double>& x,
                                       std::vector<double>& y) {
  const GhostOverlay& g = ov.base;
  for (Index r = 0; r < g.n; ++r) {
    const std::size_t rr = static_cast<std::size_t>(r);
    const Index c = g.cell[rr];
    if (!g.coupled[rr]) {
      y[static_cast<std::size_t>(c)] = 0.0;
      continue;
    }
    auto X = [&](int a, int q) { return gpsSample(ov, r, a, q, x); };
    // Phase 3: the ratio form (see ghostApplyDeltaHost) — exactly 1.0 on a cubic octree.
    const double ih = g.invh[rr * 3];
    const double rx = g.invh[rr * 3 + 1] / ih, ry = g.invh[rr * 3 + 2] / ih;
    const double r2[3] = {1.0, rx * rx, ry * ry};
    double delta = 0.0;
    for (int k = 0; k < 6; ++k) {
      const int8_t st = g.state[rr * 6 + static_cast<std::size_t>(k)];
      if (st != scheme::GP_QUAD && st != scheme::GP_LIN)
        continue;
      const int a = k / 2;
      const int sgn = (k & 1) ? -1 : 1;
      const int mn = (k & 1) ? 1 : 0;
      const int mf = (k & 1) ? 2 : -1;
      const double w1 = g.wm_n1[rr * 6 + static_cast<std::size_t>(k)];
      const double w2 = g.wm_n2[rr * 6 + static_cast<std::size_t>(k)];
      delta += r2[a] * (sgn * w1 * (X(a, mn) - X(a, mn - 1)));
      if (st == scheme::GP_QUAD && w2 != 0.0)
        delta += r2[a] * (sgn * w2 * (X(a, mf) - X(a, mf - 1)));
    }
    y[static_cast<std::size_t>(c)] =
        g.rescale[rr] * (y[static_cast<std::size_t>(c)] + ih * ih * delta);
  }
}

/// Divergence overlay (sampled): the sampled analog of ghostDivergDeltaHost (u_bc = 0).
inline void ghostDivergDeltaSampledHost(const GhostOverlaySampled& ov,
                                        const std::array<std::vector<double>, 3>& u,
                                        std::vector<double>& d) {
  const GhostOverlay& g = ov.base;
  for (Index r = 0; r < g.n; ++r) {
    const std::size_t rr = static_cast<std::size_t>(r);
    const Index c = g.cell[rr];
    if (!g.coupled[rr]) {
      d[static_cast<std::size_t>(c)] = 0.0;
      continue;
    }
    auto U = [&](int a, int m) {  // face-averaged value at face index i+m along axis a
      return 0.5 * (gpsSample(ov, r, a, m - 1, u[static_cast<std::size_t>(a)]) +
                    gpsSample(ov, r, a, m, u[static_cast<std::size_t>(a)]));
    };
    // Phase 3: the ratio form (see ghostDivergDeltaHost).
    const double ihd = g.invh[rr * 3];
    const double r1[3] = {1.0, g.invh[rr * 3 + 1] / ihd, g.invh[rr * 3 + 2] / ihd};
    double dd = 0.0;
    for (int k = 0; k < 6; ++k) {
      const int8_t st = g.state[rr * 6 + static_cast<std::size_t>(k)];
      if (st == scheme::GP_COUPLED)
        continue;
      const int a = k / 2;
      const int sgn = (k & 1) ? -1 : 1;
      const int mg = (k & 1) ? 0 : 1;
      const int mn = (k & 1) ? 1 : 0;
      const int mf = (k & 1) ? 2 : -1;
      if (st == scheme::GP_EXPLICIT) {
        dd += r1[a] * (sgn * U(a, mg));
        continue;
      }
      if (st == scheme::GP_BC_ONLY)
        continue;
      double val = g.w_n1[rr * 6 + static_cast<std::size_t>(k)] * U(a, mn);
      if (st == scheme::GP_QUAD)
        val += g.w_n2[rr * 6 + static_cast<std::size_t>(k)] * U(a, mf);
      dd += r1[a] * (sgn * val);
    }
    d[static_cast<std::size_t>(c)] = g.rescale[rr] * (d[static_cast<std::size_t>(c)] + ihd * dd);
  }
}

namespace detail {

/// One overlay row of buildMomSeamDelta: the seam test and the three row parts (raw row, virtual
/// xi row, virtually-clean regular row), appended to the row's entries.
template <unsigned Bits, class Mom>
struct MomSeamRows {
  const BlockOctree<3, Bits>& t;
  const AmrPoisson<3, Bits>& pres;
  const GhostOverlaySampled& ov;
  const Mom& mom;
  double idiag;
  double mu;

  static void push(std::vector<ScalarEnt>& e, Index cell, double w) {
    if (w != 0.0)
      e.push_back(ScalarEnt{cell, w});
  }

  /// A row with a different-level (or missing) +-1 neighbour.
  bool isSeam(Index i) const {
    const unsigned Li = t.level(i);
    bool seam = false;
    for (int k = 0; k < 6; ++k) {
      const Index nb = mom.neighborOf(i, k);
      if (nb < 0 || pres.levelOf(nb) != Li)  // extended slot: ghost-safe (D2)
        seam = true;
    }
    return seam;
  }

  /// + raw row / rscale_r (the assembled xi row verbatim).
  void rawRow(Index i, std::vector<ScalarEnt>& ent) const {
    const double rsr = mom.rhsScale(i);
    push(ent, i, mom.acRaw()[static_cast<std::size_t>(i)] / rsr);
    for (int k = 0; k < 6; ++k) {
      const double a = mom.offRaw()[static_cast<std::size_t>(i) * 6 + k];
      const Index nb = mom.neighborOf(i, k);
      if (a != 0.0 && nb >= 0)
        push(ent, nb, a / rsr);
    }
  }

  /// - virtual row / rscale_v: the row-local xi stencil on the overlay's virtual +-1 samples.
  void virtualRow(Index i, Index r, double sdfC, double sdfNv[6],
                  std::vector<ScalarEnt>& ent) const {
    // Phase 3: the ROW-LOCAL beta per axis (`docs/amr_anisotropic.md` §3). `h` is the row's
    // cellWidth on axis 0; the other two come from the same leaf.
    double beta[3];
    for (int d = 0; d < 3; ++d) {
      const double hd = pres.cellWidth(i, d);
      beta[d] = mu / (hd * hd);
    }
    const double AC0v = idiag + ((2.0 * beta[0] + 2.0 * beta[1]) + 2.0 * beta[2]);
    double ACv, offv[6], rsv = 1.0, inhomv = 0.0;
    Mom::buildCutStencil(sdfC, sdfNv, beta, AC0v, ACv, offv, rsv, inhomv);
    push(ent, i, -ACv / rsv);
    for (int k = 0; k < 6; ++k) {
      if (offv[k] == 0.0)
        continue;
      const int q = (k % 2 == 0) ? +1 : -1;
      const std::size_t sl = static_cast<std::size_t>(r * 15 + (k / 2) * 5 + (q + 2));
      for (Index e = ov.sampStart[sl]; e < ov.sampStart[sl + 1]; ++e)
        push(ent, ov.sampIdx[static_cast<std::size_t>(e)],
             -offv[k] / rsv * ov.sampW[static_cast<std::size_t>(e)]);
    }
  }

  /// - the target row of a virtually clean row.
  void cleanRow(Index i, std::vector<ScalarEnt>& ent) const {
    // Virtually clean: target = the level-aware conservative regular row (assembleOperator's
    // regular branch, reproduced coefficient-for-coefficient).
    const double invV = 1.0 / mom.lap().cellVolume(i);
    double dsum = 0.0;
    mom.lap().forEachFaceNeighbor(i, [&](Index j, Real cf, int, double a) {
      push(ent, j, -(-mu * invV * (a * cf)));  // minus the target's off-diagonal
      dsum += a * cf;
    });
    push(ent, i, -(idiag + mu * invV * dsum));
  }
};

}  // namespace detail

/// Momentum ξ-overlay seam correction (plan §6.2, rung 1): at overlay rows with a
/// different-level ±1 neighbour, the raw AmrCutCell row is wrong twice over — it classifies
/// and anchors the wall from the COVERING neighbour's center sample (position-inconsistent),
/// and its ξ branch was built with the GLOBAL β = μ/h0² (dimensionally off by 4^ΔL at a
/// coarser row). The corrected target row is the row-local ξ stencil (buildCutStencil with
/// β = μ/h_row², AC0 = idiag + 6β) evaluated on the overlay's VIRTUAL ±1 sample functionals —
/// i.e. exactly the uniform-band momentum closure on virtual samples (D1) — or, when the row
/// is virtually clean, the level-aware conservative regular row. Delivered as a lagged
/// deferred-correction CSR on the momentum source (the cfMom_ pattern): at the fixed point the
/// steady operator carries the corrected row exactly. Assumes u_bc = 0 (stationary walls — the
/// inhomogeneous ξ term is not corrected). Rows that are raw-regular AND virtually clean, or
/// raw-regular with a virtually-ghost face (rare marginal), are skipped and counted.
///
/// Application (oracle step): src += cfApplyHost(csr, u^n) BEFORE makeRhs — the coefficients
/// fold in 1/rscale so makeRhs's rscale multiply lands the correction at unit row scale.
/// `frameShift` (D2) is this block's global fine origin: the row's centre and its virtual +-1
/// probe positions are WORLD coordinates, so on a rank whose block does not start at the origin
/// they must carry the shift, or the whole stencil is built from the geometry of the wrong place.
/// Zero single-rank.
template <unsigned Bits, class Mom, class SdfFn>
inline CfCsr buildMomSeamDelta(const GhostOverlaySampled& ov, const BlockOctree<3, Bits>& t,
                               const AmrPoisson<3, Bits>& pres, const Mom& mom, SdfFn&& sdf,
                               Vec<3> origin, double idiag, double mu, long* nSkipped = nullptr,
                               std::array<long, 3> frameShift = {}) {
  const Index n = t.numLeaves();
  const double h0 = pres.cellWidth(0) / static_cast<double>(Index(1) << t.level(0));
  std::vector<std::vector<detail::ScalarEnt>> per(static_cast<std::size_t>(n));
  long skipped = 0;
  const detail::MomSeamRows<Bits, Mom> rows{t, pres, ov, mom, idiag, mu};
  for (Index i = 0; i < n; ++i) {
    const Index r = ov.rowOf[static_cast<std::size_t>(i)];
    if (r < 0)
      continue;
    if (!rows.isSeam(i))
      continue;
    const unsigned Li = t.level(i);
    // Virtual classification + row-local ξ stencil.
    auto b = t.bounds(i);
    const double s = static_cast<double>(Index(1) << Li);
    Vec<3> c{};
    for (int d = 0; d < 3; ++d)
      c[d] = origin[d] +
             (static_cast<double>(b[0][d]) + static_cast<double>(frameShift[d]) + 0.5 * s) * h0;
    const double h = pres.cellWidth(i);
    const double sdfC = sdf(c);
    double sdfNv[6];
    bool anyGhost = false;
    for (int k = 0; k < 6; ++k) {
      Vec<3> p = c;
      p[k / 2] += ((k % 2 == 0) ? +1.0 : -1.0) * h;  // k even = plus side (AmrCutCell::neighbor)
      sdfNv[k] = sdf(p);
      if (sdfNv[k] < 0.0)
        anyGhost = true;
    }
    if (!mom.isCut(i) && !anyGhost)
      continue;  // regular both ways: the C/F-aware raw row is already the target
    if (!mom.isCut(i) && anyGhost) {
      ++skipped;  // raw-regular but virtually ghost (marginal): out of rung-1 scope
      continue;
    }
    std::vector<detail::ScalarEnt>& e = per[static_cast<std::size_t>(i)];
    rows.rawRow(i, e);
    if (anyGhost)
      rows.virtualRow(i, r, sdfC, sdfNv, e);
    else
      rows.cleanRow(i, e);
  }
  CfCsr out;
  detail::compactCsr(per, out, n);
  if (nSkipped)
    *nSkipped = skipped;
  return out;
}

/// Directional ghost cell-gradient on a sampled row (the mixed-level gradOfDir): the same
/// cascade — central where both axis virtual neighbours are fluid, 2nd-order one-sided toward
/// the fluid else (2-point fallback), 0 sandwiched — on the row's sample functionals, so the
/// gradient reads virtual uniform-position values across a seam instead of degrading. Pairing:
/// the SAME functionals feed the constraint and the gradient.
inline double gpsDirGrad(const GhostOverlaySampled& ov, Index r, const std::vector<double>& fld,
                         int c, double invh) {
  auto fl = [&](int q) {
    return ov.sampFluid[static_cast<std::size_t>(r * 15 + c * 5 + (q + 2))] != 0;
  };
  auto F = [&](int q) { return gpsSample(ov, r, c, q, fld); };
  const bool ap = fl(+1), am = fl(-1);
  if (am && ap)
    return (F(+1) - F(-1)) * 0.5 * invh;
  if (ap)
    return fl(+2) ? (-3.0 * F(0) + 4.0 * F(+1) - F(+2)) * 0.5 * invh : (F(+1) - F(0)) * invh;
  if (am)
    return fl(-2) ? (3.0 * F(0) - 4.0 * F(-1) + F(-2)) * 0.5 * invh : (F(0) - F(-1)) * invh;
  return 0.0;
}

/// Host CSR form of the SAMPLED directional gradient overlay (variable-length stencils — a
/// seam row's cascade composes with its LS sample functionals, so the fixed 9-entry
/// GhostGradOverlay cannot hold it). Covers ALL cut cells: overlay rows get the cascade over
/// sample functionals (== oracle gpsDirGrad); cut cells WITHOUT a row get the classic
/// same-level 3-point cascade (== oracle gradOfDir — the same split the oracle's gradP makes,
/// so oracle/device parity holds row-by-row). `classicOk(j, i)` is the fallback's neighbour
/// gate (fluid + same-level + not pocket).
struct GhostGradCsrHost {
  std::vector<Index> cell;   ///< [m] cut leaf
  std::vector<Index> start;  ///< [m*3 + 1] per (cell, axis)
  std::vector<Index> idx;
  std::vector<double> w;
};

template <unsigned Bits, class IsCutFn, class OkFn>
inline GhostGradCsrHost buildSampledGradCsr(const GhostOverlaySampled& ov,
                                            const BlockOctree<3, Bits>& t,
                                            const AmrPoisson<3, Bits>& pres, IsCutFn&& isCut,
                                            OkFn&& classicOk) {
  GhostGradCsrHost g;
  g.start.assign(1, 0);
  const Index n = t.numLeaves();
  auto pushSlot = [&](Index r, int a, int q, double wgt) {
    const std::size_t s = static_cast<std::size_t>(r * 15 + a * 5 + (q + 2));
    for (Index e = ov.sampStart[s]; e < ov.sampStart[s + 1]; ++e) {
      g.idx.push_back(ov.sampIdx[static_cast<std::size_t>(e)]);
      g.w.push_back(wgt * ov.sampW[static_cast<std::size_t>(e)]);
    }
  };
  auto pushCell = [&](Index j, double wgt) {
    g.idx.push_back(j);
    g.w.push_back(wgt);
  };
  for (Index i = 0; i < n; ++i) {
    if (!isCut(i))
      continue;
    g.cell.push_back(i);
    const double h = pres.cellWidth(i);
    const Index r = ov.rowOf[static_cast<std::size_t>(i)];
    for (int a = 0; a < 3; ++a) {
      if (r >= 0) {
        auto fl = [&](int q) {
          return ov.sampFluid[static_cast<std::size_t>(r * 15 + a * 5 + (q + 2))] != 0;
        };
        const bool ap = fl(+1), am = fl(-1);
        if (am && ap) {
          pushSlot(r, a, +1, 0.5 / h);
          pushSlot(r, a, -1, -0.5 / h);
        } else if (ap) {
          if (fl(+2)) {
            pushSlot(r, a, 0, -1.5 / h);
            pushSlot(r, a, +1, 2.0 / h);
            pushSlot(r, a, +2, -0.5 / h);
          } else {
            pushSlot(r, a, +1, 1.0 / h);
            pushSlot(r, a, 0, -1.0 / h);
          }
        } else if (am) {
          if (fl(-2)) {
            pushSlot(r, a, 0, 1.5 / h);
            pushSlot(r, a, -1, -2.0 / h);
            pushSlot(r, a, -2, 0.5 / h);
          } else {
            pushSlot(r, a, 0, 1.0 / h);
            pushSlot(r, a, -1, -1.0 / h);
          }
        }  // sandwiched: no entries (gradient 0)
      } else {
        // Classic same-level cascade (buildGhostGradOverlay's per-cell body).
        const Index jp = pres.periodicNeighbor(i, a, +1);
        const Index jm = pres.periodicNeighbor(i, a, -1);
        const bool ap = classicOk(jp, i), am = classicOk(jm, i);
        if (am && ap) {
          pushCell(jp, 0.5 / h);
          pushCell(jm, -0.5 / h);
        } else if (ap) {
          const Index jpp = pres.periodicNeighbor(jp, a, +1);
          if (classicOk(jpp, i)) {
            pushCell(i, -1.5 / h);
            pushCell(jp, 2.0 / h);
            pushCell(jpp, -0.5 / h);
          } else {
            pushCell(jp, 1.0 / h);
            pushCell(i, -1.0 / h);
          }
        } else if (am) {
          const Index jmm = pres.periodicNeighbor(jm, a, -1);
          if (classicOk(jmm, i)) {
            pushCell(i, 1.5 / h);
            pushCell(jm, -2.0 / h);
            pushCell(jmm, 0.5 / h);
          } else {
            pushCell(i, 1.0 / h);
            pushCell(jm, -1.0 / h);
          }
        }
      }
      g.start.push_back(static_cast<Index>(g.idx.size()));
    }
  }
  return g;
}

// ---- device mirror + kernels (Kokkos TUs only; include after a Kokkos-carrying header) ---------
#ifdef KOKKOS_INLINE_FUNCTION

/// Device mirror of GhostOverlaySampled (uploaded once per setSolid). base.nbr is not uploaded
/// (unused in sampled mode — the sample-slot CSR replaces it).
struct GhostOverlaySampledDev {
  Index n = 0;
  View<Index> cell;
  View<float> rescale;
  View<int8_t> coupled, state;
  View<float> w_n1, w_n2, wm_n1, wm_n2;
  View<double> invh;
  View<Index> sampStart, sampIdx;
  View<double> sampW;
};

inline GhostOverlaySampledDev uploadGhostOverlaySampled(const GhostOverlaySampled& h) {
  GhostOverlaySampledDev d;
  d.n = h.base.n;
  if (h.base.n == 0)
    return d;
  d.cell = toDevice(h.base.cell, "gps_cell");
  d.rescale = toDevice(h.base.rescale, "gps_rescale");
  d.coupled = toDevice(h.base.coupled, "gps_coupled");
  d.state = toDevice(h.base.state, "gps_state");
  d.w_n1 = toDevice(h.base.w_n1, "gps_wn1");
  d.w_n2 = toDevice(h.base.w_n2, "gps_wn2");
  d.wm_n1 = toDevice(h.base.wm_n1, "gps_wmn1");
  d.wm_n2 = toDevice(h.base.wm_n2, "gps_wmn2");
  d.invh = toDevice(h.base.invh, "gps_invh");
  d.sampStart = toDevice(h.sampStart, "gps_sstart");
  d.sampIdx = toDevice(h.sampIdx, "gps_sidx");
  d.sampW = toDevice(h.sampW, "gps_sw");
  return d;
}

/// Device matrix overlay (== ghostApplyDeltaSampledHost). Distinct rows per thread: no atomics.
inline void ghostApplyDeltaSampled(const GhostOverlaySampledDev& ov, View<const double> x,
                                   View<double> y) {
  if (ov.n == 0)
    return;
  auto cell = ov.cell;
  auto resc = ov.rescale;
  auto cpl = ov.coupled;
  auto st = ov.state;
  auto wm1 = ov.wm_n1;
  auto wm2 = ov.wm_n2;
  auto invh = ov.invh;
  auto ss = ov.sampStart;
  auto si = ov.sampIdx;
  auto sw = ov.sampW;
  Kokkos::parallel_for(
      "amr::gps_apply_delta", ov.n, KOKKOS_LAMBDA(const Index r) {
        const Index c = cell(r);
        if (!cpl(r)) {
          y(c) = 0.0;
          return;
        }
        // M2c: the +/- faces of an axis read overlapping slots, so a row re-gathered the same
        // slot's CSR sum up to twice. k = 2a and 2a+1 are consecutive, so a FIVE-entry cache for
        // the current axis, invalidated when the axis changes, catches every repeat at negligible
        // register cost. Each slot is still summed in its own CSR order, exactly once, and delta
        // still accumulates over k in the same sequence ⇒ pure read-dedup, bit-identical.
        double Sv[5];
        bool Sh[5] = {false, false, false, false, false};
        int aCur = -1;
        auto X = [&](int a, int q) {
          if (a != aCur) {
            aCur = a;
            for (int m = 0; m < 5; ++m)
              Sh[m] = false;
          }
          const int idx = q + 2;
          if (!Sh[idx]) {
            const Index s = r * 15 + a * 5 + idx;
            double v = 0.0;
            for (Index e = ss(s); e < ss(s + 1); ++e)
              v += sw(e) * x(si(e));
            Sv[idx] = v;
            Sh[idx] = true;
          }
          return Sv[idx];
        };
        // Phase 3: the ratio form (per-axis weights, exactly 1.0 on a cubic octree).
        const double ih = invh(r * 3);
        const double rx = invh(r * 3 + 1) / ih, ry = invh(r * 3 + 2) / ih;
        const double r2[3] = {1.0, rx * rx, ry * ry};
        double delta = 0.0;
        for (int k = 0; k < 6; ++k) {
          const int8_t s = st(r * 6 + k);
          if (s != scheme::GP_QUAD && s != scheme::GP_LIN)
            continue;
          const int a = k / 2;
          const int sgn = (k & 1) ? -1 : 1;
          const int mn = (k & 1) ? 1 : 0;
          const int mf = (k & 1) ? 2 : -1;
          const double w1 = wm1(r * 6 + k), w2 = wm2(r * 6 + k);
          delta += r2[a] * (sgn * w1 * (X(a, mn) - X(a, mn - 1)));
          if (s == scheme::GP_QUAD && w2 != 0.0)
            delta += r2[a] * (sgn * w2 * (X(a, mf) - X(a, mf - 1)));
        }
        y(c) = resc(r) * (y(c) + ih * ih * delta);
      });
}

/// Device divergence overlay (== ghostDivergDeltaSampledHost).
inline void ghostDivergDeltaSampled(const GhostOverlaySampledDev& ov, View<const double> u0,
                                    View<const double> u1, View<const double> u2, View<double> d) {
  if (ov.n == 0)
    return;
  auto cell = ov.cell;
  auto resc = ov.rescale;
  auto cpl = ov.coupled;
  auto st = ov.state;
  auto w1v = ov.w_n1;
  auto w2v = ov.w_n2;
  auto invh = ov.invh;
  auto ss = ov.sampStart;
  auto si = ov.sampIdx;
  auto sw = ov.sampW;
  Kokkos::parallel_for(
      "amr::gps_diverg_delta", ov.n, KOKKOS_LAMBDA(const Index r) {
        const Index c = cell(r);
        if (!cpl(r)) {
          d(c) = 0.0;
          return;
        }
        // M2c (see ghostApplyDeltaSampled): per-axis five-slot cache. Here the sharing is even
        // heavier — every U() straddles two slots and consecutive faces overlap — so the same
        // dedup applies verbatim, and each slot keeps its own CSR summation order.
        double Sv[5];
        bool Sh[5] = {false, false, false, false, false};
        int aCur = -1;
        auto S = [&](int a, int q) {
          if (a != aCur) {
            aCur = a;
            for (int m = 0; m < 5; ++m)
              Sh[m] = false;
          }
          const int idx = q + 2;
          if (!Sh[idx]) {
            const Index s = r * 15 + a * 5 + idx;
            double v = 0.0;
            for (Index e = ss(s); e < ss(s + 1); ++e) {
              const Index j = si(e);
              v += sw(e) * ((a == 0) ? u0(j) : (a == 1) ? u1(j) : u2(j));
            }
            Sv[idx] = v;
            Sh[idx] = true;
          }
          return Sv[idx];
        };
        auto U = [&](int a, int m) { return 0.5 * (S(a, m - 1) + S(a, m)); };
        // Phase 3: the ratio form (see ghostDivergDeltaSampledHost).
        const double ih = invh(r * 3);
        const double r1[3] = {1.0, invh(r * 3 + 1) / ih, invh(r * 3 + 2) / ih};
        double dd = 0.0;
        for (int k = 0; k < 6; ++k) {
          const int8_t s = st(r * 6 + k);
          if (s == scheme::GP_COUPLED)
            continue;
          const int a = k / 2;
          const int sgn = (k & 1) ? -1 : 1;
          const int mg = (k & 1) ? 0 : 1;
          const int mn = (k & 1) ? 1 : 0;
          const int mf = (k & 1) ? 2 : -1;
          if (s == scheme::GP_EXPLICIT) {
            dd += r1[a] * (sgn * U(a, mg));
            continue;
          }
          if (s == scheme::GP_BC_ONLY)
            continue;
          double val = w1v(r * 6 + k) * U(a, mn);
          if (s == scheme::GP_QUAD)
            val += w2v(r * 6 + k) * U(a, mf);
          dd += r1[a] * (sgn * val);
        }
        d(c) = resc(r) * (d(c) + ih * dd);
      });
}

/// Device CSR gradient overlay (sampled mode) + upload + apply (the variable-length analog of
/// GhostGradOverlay / applyGhostGrad; overwrites gx/gy/gz on the overlay cells).
struct GhostGradCsrDev {
  Index n = 0;
  View<Index> cell, start, idx;
  View<double> w;
};

inline GhostGradCsrDev uploadGhostGradCsr(const GhostGradCsrHost& h) {
  GhostGradCsrDev d;
  d.n = static_cast<Index>(h.cell.size());
  if (d.n == 0)
    return d;
  d.cell = toDevice(h.cell, "gcs_cell");
  d.start = toDevice(h.start, "gcs_start");
  d.idx = toDevice(h.idx, "gcs_idx");
  d.w = toDevice(h.w, "gcs_w");
  return d;
}

inline void applyGhostGradCsr(const GhostGradCsrDev& ov, View<const double> f, View<double> gx,
                              View<double> gy, View<double> gz) {
  if (ov.n == 0)
    return;
  auto cell = ov.cell;
  auto start = ov.start;
  auto idx = ov.idx;
  auto w = ov.w;
  Kokkos::parallel_for(
      "amr::flow_ghostgrad_csr", ov.n, KOKKOS_LAMBDA(const Index s) {
        const Index i = cell(s);
        double g[3];
        for (int a = 0; a < 3; ++a) {
          double acc = 0.0;
          for (Index e = start(s * 3 + a); e < start(s * 3 + a + 1); ++e)
            acc += w(e) * f(idx(e));
          g[a] = acc;
        }
        gx(i) = g[0];
        gy(i) = g[1];
        gz(i) = g[2];
      });
}

#endif  // KOKKOS_INLINE_FUNCTION

}  // namespace peclet::amr

#endif  // PECLET_AMR_GHOST_PROJECTION_SAMPLED_HPP
