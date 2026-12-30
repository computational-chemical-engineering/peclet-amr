// Boundary conditions on the faces of the domain box (docs/amr_domain_bc.md): the per-face type of
// the scalar (pressure) operators, and the domain ghost slots through which the collocated flow
// reads its walls, inflow and slip faces (§4.1, §4.2).
#ifndef PECLET_AMR_DOMAIN_GHOSTS_HPP
#define PECLET_AMR_DOMAIN_GHOSTS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/common.hpp"
#include "peclet/core/common/portable.hpp"
#include "peclet/core/common/types.hpp"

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

/// The condition of the flow at one domain face (docs/amr_domain_bc.md §4.2).
enum class DomainBcType : unsigned char {
  Periodic,
  Wall,    ///< no slip: velocity 0 at the face plane
  Inflow,  ///< prescribed velocity at the face plane (an inlet, or a moving lid)
  Slip,    ///< normal velocity 0, tangential velocity with zero normal gradient
};

/// '-x', '+x', '-y', '+y', '-z' or '+z' for face index 0..5.
inline std::string domainFaceName(int face) {
  return std::string(face % 2 ? "+" : "-") + "xyz"[face / 2];
}

/// Refuse a ghost projection whose closures reach a closed domain face (docs/amr_domain_bc.md
/// §4.6); `what` reads "<part of the scheme> reaches".
[[noreturn]] inline void throwGhostAtDomainFace(const std::string& what, int face) {
  throw std::runtime_error("amr ghost projection: " + what + " domain face '" +
                           domainFaceName(face) +
                           "'; keep the solid clear of it or use set_ghost_projection(False)");
}

/// AUTO cannot use the ghost projection because of `why`. In a periodic box it takes the aperture
/// projection (`how`) with a notice. With closed faces it refuses: that scheme can diverge, or
/// settle on a wrong velocity, where solids touch or leave a narrow gap (docs/amr_domain_bc.md
/// §4.6), so it must be selected by name.
inline void takeApertureScheme(const char* how, const std::string& why, bool closedFaces) {
  if (closedFaces)
    throw std::runtime_error(
        "amr projection scheme: the ghost projection cannot be used (" + why +
        "), and the aperture projection is not chosen automatically with closed domain faces: it "
        "can diverge or give a wrong velocity where solids touch or leave gaps narrower than about "
        "two cells. Keep the solid more than two cells clear of the domain faces, or select it by "
        "name, set_ghost_projection(False), and check the result under refinement");
  std::fprintf(stderr,
               "peclet::core AmrFlow: AUTO scheme %s the aperture projection (%s). Select "
               "explicitly with setGhostProjection to silence this notice.\n",
               how, why.c_str());
}

/// Reflect a world point that lies outside the box on a closed axis back into it.
struct DomainReflect {
  std::array<bool, 3> closed{};
  Vec<3> lo{}, hi{};

  Vec<3> operator()(Vec<3> x) const {
    for (int d = 0; d < 3; ++d) {
      if (!closed[static_cast<std::size_t>(d)])
        continue;
      if (x[d] < lo[d])
        x[d] = 2.0 * lo[d] - x[d];
      else if (x[d] > hi[d])
        x[d] = 2.0 * hi[d] - x[d];
    }
    return x;
  }
};

/// The type and the prescribed velocity of each domain face, in the order −x, +x, −y, +y, −z, +z.
struct DomainConditions {
  std::array<DomainBcType, 6> type{};  // all periodic
  std::array<Vec<3>, 6> velocity{};    // used by Inflow only

  bool allPeriodic() const {
    for (const DomainBcType t : type)
      if (t != DomainBcType::Periodic)
        return false;
    return true;
  }
  /// The largest prescribed speed of a face.
  double maxSpeed() const {
    double m = 0.0;
    for (std::size_t f = 0; f < 6; ++f)
      if (type[f] == DomainBcType::Inflow)
        m = std::max(m, std::hypot(velocity[f][0], velocity[f][1], velocity[f][2]));
    return m;
  }
  /// The faces of the pressure operator: zero flux at every closed face.
  DomainFaces pressureFaces() const {
    DomainFaces f;
    for (int k = 0; k < 6; ++k)
      f.type[k] = type[static_cast<std::size_t>(k)] == DomainBcType::Periodic ? DomainFace::Periodic
                                                                              : DomainFace::Neumann;
    return f;
  }
  /// Whether both faces normal to axis `d` are periodic.
  bool axisPeriodic(int d) const {
    return type[static_cast<std::size_t>(2 * d)] == DomainBcType::Periodic &&
           type[static_cast<std::size_t>(2 * d + 1)] == DomainBcType::Periodic;
  }
  /// The quoted name of the first closed face, for messages. One must be closed.
  std::string firstClosedFace() const {
    int f = 0;
    while (type[static_cast<std::size_t>(f)] == DomainBcType::Periodic)
      ++f;
    return "'" + domainFaceName(f) + "'";
  }
  /// The reflection at the closed faces of the box of octree `t`.
  template <unsigned Bits>
  DomainReflect reflection(const BlockOctree<3, Bits>& t, const Vec<3>& origin,
                           const Vec<3>& h0) const {
    DomainReflect r;
    for (int d = 0; d < 3; ++d) {
      r.closed[static_cast<std::size_t>(d)] =
          type[static_cast<std::size_t>(2 * d)] != DomainBcType::Periodic;
      r.lo[d] = origin[d];
      r.hi[d] = origin[d] + static_cast<double>(t.brick()[d] * (Index(1) << t.lmax())) * h0[d];
    }
    return r;
  }
  /// @throws std::runtime_error if one face of an axis is periodic and the other is not.
  void requirePairs() const {
    for (int a = 0; a < 3; ++a) {
      const bool lo = type[static_cast<std::size_t>(2 * a)] == DomainBcType::Periodic;
      const bool hi = type[static_cast<std::size_t>(2 * a + 1)] == DomainBcType::Periodic;
      if (lo != hi)
        throw std::runtime_error("amr domain BC: face '" + domainFaceName(2 * a + (lo ? 0 : 1)) +
                                 "' is periodic and face '" + domainFaceName(2 * a + (lo ? 1 : 0)) +
                                 "' is not; a periodic axis needs both");
    }
  }
};

/// The cell a domain ghost slot mirrors, and the face behind which it lies. `cell` is −1 for a
/// ghost slot that is another rank's leaf.
struct DomainMirror {
  Index cell = -1;
  int face = -1;
};

/// The ghost slots behind the closed domain faces, numbered [n, n + size()) after the leaves
/// (docs/amr_domain_bc.md §4.1; one rank: the ghosts of other ranks come between them in WO5).
///
/// Each leaf that touches a closed face has a LAYER-1 ghost, its own mirror image, and a LAYER-2
/// ghost, the image of the leaf one step further inward, which the second-order upwind value reads
/// through an inflow face. A slot has one key, (mirrored cell, face), so leaves share layer-2
/// slots. A layer-1 ghost has the level of its cell: a closed domain face is never a coarse/fine
/// face. There are no ghosts behind an edge or a corner of the box.
template <unsigned Bits = 21u>
class DomainGhosts {
 public:
  using Octree = BlockOctree<3, Bits>;
  using Coord = typename Octree::Coord;

  struct Slot {
    DomainMirror mirror;
    /// Layer 1: the leaf one step inward if it has the level of `mirror.cell`, else −1. Layer 2:
    /// −1.
    Index inner = -1;
    int layer = 1;
  };

  /// Forget every slot (an all-periodic box).
  void clear() {
    t_ = nullptr;
    slots_.clear();
    slotOf_.clear();
  }

  /// Register the slots, in leaf order, then in face order −x, +x, −y, +y, −z, +z.
  /// @throws std::runtime_error if a leaf spans the box along a closed axis.
  void build(const Octree& t, const DomainConditions& bc) {
    clear();
    t_ = &t;
    for (int d = 0; d < 3; ++d) {
      closed_[static_cast<std::size_t>(d)] =
          bc.type[static_cast<std::size_t>(2 * d)] != DomainBcType::Periodic;
      ext_[static_cast<std::size_t>(d)] = static_cast<long>(t.brick()[d]) * (1L << t.lmax());
    }
    for (Index i = 0; i < t.numLeaves(); ++i) {
      const auto b = t.bounds(i);
      const long s = 1L << t.level(i);
      for (int f = 0; f < 6; ++f) {
        const int a = f / 2;
        if (!closed_[static_cast<std::size_t>(a)])
          continue;
        const long lo = static_cast<long>(b[0][a]), E = ext_[static_cast<std::size_t>(a)];
        if (f % 2 ? lo + s == E : lo == 0)
          addLeafFace(i, f, b[0], s);
      }
    }
  }

  /// Whether some domain face is closed.
  bool active() const { return t_ != nullptr; }
  Index size() const { return static_cast<Index>(slots_.size()); }
  const std::vector<Slot>& slots() const { return slots_; }

  /// The slot that covers a fine-cell probe outside the box: a leaf after the wrap on a periodic
  /// axis; the ghost with key (mirror leaf, face) behind one closed face; −1 behind two or three,
  /// or where no ghost is registered. Thread-safe.
  Index resolve(std::array<long, 3> p) const {
    int face = -1;
    for (int d = 0; d < 3; ++d) {
      const long E = ext_[static_cast<std::size_t>(d)];
      long& x = p[static_cast<std::size_t>(d)];
      if (!closed_[static_cast<std::size_t>(d)]) {
        x = ((x % E) + E) % E;
      } else if (!inside(x, E)) {
        if (face >= 0)
          return -1;
        face = 2 * d + (x < 0 ? 0 : 1);
        x = x < 0 ? -1 - x : 2 * E - 1 - x;
        if (!inside(x, E))
          return -1;
      }
    }
    const Index m = t_->find(std::array<Coord, 3>{
        static_cast<Coord>(p[0]), static_cast<Coord>(p[1]), static_cast<Coord>(p[2])});
    if (face < 0 || m < 0)
      return m;
    const auto it = slotOf_.find(key(m, face));
    return it == slotOf_.end() ? Index(-1) : it->second;
  }

  /// Level and mirrored lower corner of every slot, and what it mirrors, in slot order.
  void metadata(std::vector<std::array<long, 3>>& lo, std::vector<unsigned>& level,
                std::vector<DomainMirror>& mirror) const {
    for (const Slot& g : slots_) {
      const auto b = t_->bounds(g.mirror.cell);
      const unsigned L = t_->level(g.mirror.cell);
      std::array<long, 3> c{static_cast<long>(b[0][0]), static_cast<long>(b[0][1]),
                            static_cast<long>(b[0][2])};
      const auto a = static_cast<std::size_t>(g.mirror.face / 2);
      c[a] = (g.mirror.face % 2 ? 2 * ext_[a] : 0L) - c[a] - (1L << L);
      lo.push_back(c);
      level.push_back(L);
      mirror.push_back(g.mirror);
    }
  }

 private:
  static bool inside(long x, long extent) { return x >= 0 && x < extent; }
  static std::uint64_t key(Index m, int face) {
    return static_cast<std::uint64_t>(m) * 6u + static_cast<std::uint64_t>(face);
  }
  /// The two slots of leaf `i` (lower corner `lo`, width `s`) behind the closed face `f` it
  /// touches.
  void addLeafFace(Index i, int f, const std::array<Coord, 3>& lo, long s) {
    const auto a = static_cast<std::size_t>(f / 2);
    if (s == ext_[a])
      throw std::runtime_error(
          "amr domain BC: only one leaf between faces '" + domainFaceName(f - f % 2) + "' and '" +
          domainFaceName(f - f % 2 + 1) + "'; a closed axis needs at least two");
    std::array<Coord, 3> q = lo;
    q[a] = static_cast<Coord>(f % 2 ? static_cast<long>(lo[a]) - 1 : static_cast<long>(lo[a]) + s);
    const Index in = t_->find(q);
    add(Slot{{i, f}, t_->level(in) == t_->level(i) ? in : Index(-1), 1});
    if (!slotOf_.count(key(in, f)))
      add(Slot{{in, f}, -1, 2});
  }
  void add(const Slot& s) {
    slotOf_.emplace(key(s.mirror.cell, s.mirror.face), t_->numLeaves() + size());
    slots_.push_back(s);
  }

  const Octree* t_ = nullptr;
  std::array<bool, 3> closed_{};
  std::array<long, 3> ext_{};
  std::vector<Slot> slots_;
  std::unordered_map<std::uint64_t, Index> slotOf_;
};

}  // namespace peclet::amr

#endif  // PECLET_AMR_DOMAIN_GHOSTS_HPP
