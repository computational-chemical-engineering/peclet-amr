// peclet::amr — what setSolid refuses, or says, about a projection scheme that can blow up.
//
// Each limit goes when the repair of its scheme has passed its gates (docs/amr_domain_bc.md §4.6).
#pragma once

#include <atomic>
#include <cstdio>
#include <stdexcept>

#include "peclet/amr/common.hpp"
#include "peclet/core/common/host_parallel.hpp"

namespace peclet::amr {

/// The default scheme cannot be used: the closure of a cut cell crosses a 2:1 level boundary.
[[noreturn]] inline void throwThinFineLayer() {
  throw std::runtime_error(
      "amr projection scheme: the layer of finest cells at the solids is too thin for the default "
      "scheme. Make it wider: refine_to_sdf(..., band=4), more if set_solid still refuses. The "
      "other scheme can be chosen with set_ghost_projection(False), but it can blow up with "
      "touching or nearly touching solids");
}

/// One line when the aperture projection was asked for by name.
inline void noteApertureByHand() {
  std::fprintf(stderr,
               "peclet.amr: aperture projection chosen by hand: with touching or nearly touching "
               "solids the velocity can blow up\n");
}

/// The octree levels of the cut cells, bit L for level L. A cut cell is a fluid leaf that shares a
/// face with a solid leaf. `fluidOf(j)` also answers for the ghost slots `pres` can return.
template <class Octree, class Poisson, class FluidOf>
unsigned cutCellLevels(const Octree& t, const Poisson& pres, FluidOf&& fluidOf) {
  std::atomic<unsigned> levels{0};
  hostParFor(t.numLeaves(), [&](Index i) {
    if (!fluidOf(i))
      return;
    bool cut = false;
    pres.forEachFaceFull(i, [&](Index j, int, int, double, double, double) {
      cut = cut || (j >= 0 && !fluidOf(j));
    });
    if (cut)
      levels.fetch_or(1u << t.level(i), std::memory_order_relaxed);
  });
  return levels;
}

/// Refuse the mixed-level cut band on cut cells of more than one level.
inline void requireOneCutLevel(unsigned levels) {
  if ((levels & (levels - 1)) == 0)
    return;
  throw std::runtime_error(
      "amr projection scheme: set_ghost_sampled(True) with solid surfaces in cells of several "
      "sizes: the velocity can blow up with touching or nearly touching solids. Refine all solid "
      "surfaces to the finest level, or accept this with set_ghost_sampled(True, "
      "accept_unstable=True)");
}

}  // namespace peclet::amr
