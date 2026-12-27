// Boundary conditions on the faces of the domain box (docs/amr_domain_bc.md). This header holds
// the per-face type of the scalar (pressure) operators; the domain ghost slots of §4.1 follow in a
// later work order.
#ifndef PECLET_AMR_DOMAIN_GHOSTS_HPP
#define PECLET_AMR_DOMAIN_GHOSTS_HPP

#include "peclet/core/common/portable.hpp"

namespace peclet::amr {

/// What the cell-centred FV Laplacian does at one face of the domain box.
enum class DomainFace : unsigned char {
  Periodic,   ///< the neighbour is the cell at the opposite side of the box
  Neumann,    ///< zero flux: the face is skipped (wall, inflow and slip faces of the pressure)
  Dirichlet,  ///< u = 0 at the face plane: α·A/(h/2) on the diagonal (open faces of the pressure)
};

/// The types of the six domain faces, in the order −x, +x, −y, +y, −z, +z (in 2D the last two are
/// unused). That order is NOT the openness layout: `AmrPoisson::faceIndex` puts the + side first,
/// so index this one through `at(axis, dir)`. Trivially copyable: device kernels capture it.
struct DomainFaces {
  DomainFace type[6] = {DomainFace::Periodic, DomainFace::Periodic, DomainFace::Periodic,
                        DomainFace::Periodic, DomainFace::Periodic, DomainFace::Periodic};

  /// All six faces of one type.
  static DomainFaces uniform(DomainFace t) { return {{t, t, t, t, t, t}}; }
  /// The `bool periodic` spelling: true = all periodic, false = all homogeneous Dirichlet.
  static DomainFaces fromPeriodic(bool periodic) {
    return uniform(periodic ? DomainFace::Periodic : DomainFace::Dirichlet);
  }

  PECLET_HD DomainFace at(int axis, int dir) const { return type[2 * axis + (dir > 0 ? 1 : 0)]; }

  PECLET_HD bool allPeriodic() const {
    for (int f = 0; f < 6; ++f)
      if (type[f] != DomainFace::Periodic)
        return false;
    return true;
  }
  /// Whether some face holds u = 0.
  PECLET_HD bool anyDirichlet() const {
    for (int f = 0; f < 6; ++f)
      if (type[f] == DomainFace::Dirichlet)
        return true;
    return false;
  }
};

}  // namespace peclet::amr

#endif  // PECLET_AMR_DOMAIN_GHOSTS_HPP
