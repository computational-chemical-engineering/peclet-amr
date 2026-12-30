// The coordinates the stencils of cf_stencil.hpp read, announced to the leaf halo before the
// operators are built, so that a cell of another rank has a ghost slot by then.
#ifndef PECLET_AMR_CF_PROBE_HPP
#define PECLET_AMR_CF_PROBE_HPP

#include <array>

#include "peclet/amr/common.hpp"
#include "peclet/amr/poisson.hpp"
#include "peclet/core/common/host_parallel.hpp"
#include "peclet/core/common/types.hpp"

namespace peclet::amr {

namespace detail {

/// The coordinates of cfSampleCube for the cube that lies `k` widths of `cell` away from it.
template <unsigned Bits>
inline void probeCube(const AmrPoisson<3, Bits>& ap, Index cell, const std::array<long, 3>& k) {
  const long s = 1L << ap.levelOf(cell), half = s >> 1;
  std::array<long, 3> lo = ap.loOf(cell);
  for (int d = 0; d < 3; ++d)
    lo[d] += k[d] * s;
  for (int oct = 0; oct < (half > 0 ? 8 : 1); ++oct) {
    std::array<long, 3> q = lo;
    for (int d = 0; d < 3; ++d)
      if ((oct >> d) & 1)
        q[d] += half;
    (void)ap.probeSlot(q);
  }
}

/// Every coordinate cfAppendSeamSplit can probe for the directed face (cell, axis, dir).
template <unsigned Bits>
inline void probeSeamSplit(const AmrPoisson<3, Bits>& ap, Index cell, int axis, int dir) {
  const Index behind = ap.periodicNeighbor(cell, axis, -dir);
  if (behind < 0 || ap.levelOf(behind) >= ap.levelOf(cell))
    return;
  for (int t = 0; t < 3; ++t)
    for (long k : {-2L, -1L, 1L, 2L}) {
      if (t == axis)
        continue;
      std::array<long, 3> off{};
      off[t] = k;
      probeCube(ap, cell, off);
    }
}

/// Every coordinate cfAppendStencil can probe from the coarse cell of one C/F face: the
/// tangential ± neighbours on the two tangential axes, plus the 2^Dim children covering each
/// coarse-size tangential region (the finer-neighbour branch).
template <unsigned Bits>
inline void probeCfTangential(const AmrPoisson<3, Bits>& ap, Index coarse, int axis) {
  const unsigned Lc = ap.levelOf(coarse);
  const std::array<long, 3> bc = ap.loOf(coarse);
  const long sc = 1L << Lc, sh = sc >> 1;
  for (int tt = 0; tt < 3; ++tt) {
    if (tt == axis)
      continue;
    for (int dir = -1; dir <= 1; dir += 2) {
      (void)ap.periodicNeighbor(coarse, tt, dir);
      std::array<long, 3> lo = bc;
      lo[tt] += (dir > 0) ? sc : -sc;
      for (int oct = 0; oct < (1 << 3); ++oct) {
        std::array<long, 3> q = lo;
        for (int d = 0; d < 3; ++d)
          if ((oct >> d) & 1)
            q[d] += sh;
        (void)ap.probeSlot(q);
      }
    }
  }
}

}  // namespace detail

/// Discovery arm for the C/F quadratic scheme (cf_scheme.hpp), run inside
/// prepareDistributed's miss-collect fixpoint so the REAL build in setSolid — after the
/// fixpoint, with every ghost resolved — finds every coordinate already in the registry.
///
/// It is a LIGHT, GATE-FREE traversal, not the builders in a probe mode, for two reasons.
/// (a) The builders' row/fluid predicates come from mom_, and mom_ is mid-build during the
/// fixpoint (on the sampled path it is not built at all until after it) — a probe sequence
/// short-circuited by a gate that is not yet valid would leave a coordinate undiscovered, and
/// LeafHalo::resolve THROWS on an unknown coord after finalize(). Issuing the full set
/// unconditionally is a strict superset of what any gating can ask for. (b) It is far cheaper
/// than four CSR builds per round.
///
/// The extra probes cost no ghosts: a child coordinate that lands inside a same-level or
/// coarser neighbour canonicalizes to that neighbour's own leaf anchor in
/// LeafHalo::resolveMisses, so the registry gains map entries, never slots.
///
/// One traversal covers all four builders: buildCfLapDelta walks mom_.lap() and the other
/// three walk the pressure operator, but both are AmrPoisson over the SAME octree with the same
/// resolver and the same ghost list, their face enumerations visit the identical neighbour set, and
/// the probe pattern of the stencils depends only on the levels and the face axis.
///
/// The seam split (cfAppendSeamSplit) reads around either cell of ANY face, two cells along the
/// tangential axes, but only where that cell has a finer neighbour on its far side. That
/// neighbour is registered by the face sweep; while it is pending the fixpoint runs another
/// round.
///
/// Host-parallel, like the FaceGeom face sweep of AmrFlow::prepareDistributed: LeafHalo::resolve's
/// miss registration is mutex-guarded and the miss SET is coord-keyed, so ghost-slot numbering
/// stays canonical under any schedule (docs/amr_setup_parallel_plan.md, F1).
template <unsigned Bits>
inline void probeCfScheme(const AmrPoisson<3, Bits>& ap) {
  const Index n = ap.numLeaves();
  hostParFor(n, [&](Index i) {
    const unsigned Li = ap.levelOf(i);
    ap.forEachFaceFull(i, [&](Index j, int axis, int dir, double, double, double) {
      const unsigned Lj = ap.levelOf(j);
      if (Lj >= Li)
        detail::probeSeamSplit(ap, i, axis, dir);
      if (Li >= Lj)
        detail::probeSeamSplit(ap, j, axis, -dir);
      if (Lj == Li)
        return;
      const Index coarse = (Lj > Li) ? j : i;
      detail::probeCfTangential(ap, coarse, axis);
      // The four diagonal samples of cfAppendCrossTerm.
      const int t1 = (axis == 0) ? 1 : 0, t2 = (axis == 2) ? 1 : 2;
      for (int s1 = -1; s1 <= 1; s1 += 2)
        for (int s2 = -1; s2 <= 1; s2 += 2) {
          std::array<long, 3> k{};
          k[t1] = s1;
          k[t2] = s2;
          detail::probeCube(ap, coarse, k);
        }
    });
  });
}

}  // namespace peclet::amr

#endif  // PECLET_AMR_CF_PROBE_HPP
