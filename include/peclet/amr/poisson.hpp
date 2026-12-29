// core — cell-centered finite-volume Poisson on a BlockOctree, with a
// geometric multigrid built from the octree's own levels.
//
// This is the "grid + multigrid" use of the AMR octree (serial, host; the device
// and distributed paths build on the same operator later). The operator is a
// conservative two-point finite-volume Laplacian: for a leaf i,
//
//     (L u)_i = (1/V_i) * sum_faces  A_f / d_f * (u_j - u_i),
//
// with V_i the cell volume, A_f the shared face area, d_f the centre-to-centre
// normal distance. At a 2:1 interface the coarse side sums the flux over all
// 2^(Dim-1) fine neighbours (each with the fine face area), so the discretisation
// is conservative (the global integral of L u is zero on a periodic domain). The
// two-point gradient ignores the tangential centre offset, so the interface flux
// is first-order there — a documented limitation; a tangential-gradient
// correction (full 2nd-order AMR flux) is a follow-up.
//
// Multigrid: the hierarchy is the octree coarsened uniformly one level at a time
// (coarsenIf over all sibling groups). Restriction averages children -> parent;
// prolongation is piecewise-constant (correction scheme). Smoother is
// lexicographic Gauss-Seidel over the Z-order leaf slots. Each domain face is periodic,
// zero-flux or u = 0 (`setDomainFaces`); a singular operator is fixed by mean removal.
//
#ifndef PECLET_AMR_POISSON_HPP
#define PECLET_AMR_POISSON_HPP

#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/common.hpp"
#include "peclet/amr/domain_ghosts.hpp"
#include "peclet/amr/face_csr.hpp"  // shared host+device FV (weight-CSR) row kernels
#include "peclet/amr/leaf_field.hpp"
#include "peclet/core/common/host_parallel.hpp"
#include "peclet/core/common/types.hpp"

namespace peclet::amr {

/// Cell-centered FV Poisson operator on one (periodic) block octree.
template <int Dim, unsigned Bits = (Dim == 2 ? 32u : (Dim == 3 ? 21u : 16u))>
class AmrPoisson {
 public:
  using Octree = BlockOctree<Dim, Bits>;
  using M = typename Octree::M;
  using Code = typename Octree::Code;
  using Coord = typename Octree::Coord;

  AmrPoisson() = default;
  AmrPoisson(const Octree& t, Real h0) { init(t, h0); }
  AmrPoisson(const Octree& t, const Vec<Dim>& h0) { init(t, h0); }

  /// Cubic-cell overload — the pre-Phase-3 spelling, and exactly the per-axis one with all three
  /// spacings equal (`docs/amr_anisotropic.md` §2).
  void init(const Octree& t, Real h0) { init(t, detail::filledVec<Dim>(h0)); }

  void init(const Octree& t, const Vec<Dim>& h0) {
    t_ = &t;
    h0_ = h0;
    alpha_.clear();
    hasOpen_ = false;
    extResolve_ = nullptr;  // distributed seam re-installed by the owner after every init
    ghostLo_.clear();
    ghostLv_.clear();
    ghostMirror_.clear();
    closedFaces_ = 0;
    frameShift_ = {};
    for (int d = 0; d < Dim; ++d)
      fineExt_[d] = static_cast<Coord>(t.brick()[d] * (Index(1) << t.lmax()));
  }

  void setOrigin(const Vec<Dim>& o) { origin_ = o; }

  // ---- distributed seam (docs/amr_distributed_flow.md) ---------------------------------------
  /// Route probes that exit the block through an external resolver (the LeafHalo registry):
  /// fn(blockLocalProbe as longs, possibly negative / beyond the block) → covering extended slot
  /// (local leaf or ghost in [n, n+nGhost)), LeafHalo::kPending (−2) during the discovery
  /// fixpoint, or −1 past a non-periodic edge. Unset (default) = periodic BLOCK wrap — the
  /// single-rank behaviour, bit-identical (block == domain). Distributed use is periodic-domain
  /// only for now (AmrFlow is periodic-only).
  using ExtResolver = std::function<Index(const std::array<long, Dim>&)>;
  void setResolver(ExtResolver r) { extResolve_ = std::move(r); }
  /// Declare the ghost slots [n, n+nGhost): block-local lo corner (longs — ghosts lie outside
  /// the block) and covering-leaf level. buildOpenness then fills ghost α rows from the same
  /// world-coord openFn (evaluated in the GLOBAL frame, see setFrameShift, so the value matches
  /// the owner's bit-for-bit); levelOf / loOf / periodicNeighbor serve ghost slots transparently.
  ///
  /// `mirror` (empty, or one entry per ghost) names the DOMAIN ghosts (docs/amr_domain_bc.md §4.1):
  /// a ghost with `mirror.cell >= 0` is that cell's image behind `mirror.face`, and its α row is
  /// the cell's with the two sides of the normal axis swapped.
  void setGhosts(std::vector<std::array<long, Dim>> lo, std::vector<unsigned> lv,
                 std::vector<DomainMirror> mirror = {}) {
    ghostLo_ = std::move(lo);
    ghostLv_ = std::move(lv);
    ghostMirror_ = std::move(mirror);
    closedFaces_ = 0;
    for (const DomainMirror& m : ghostMirror_)
      if (m.cell >= 0)
        closedFaces_ |= 1u << m.face;
  }
  /// The domain face behind which `slot` lies (0..5 = −x, +x, −y, +y, −z, +z); −1 for a leaf, for
  /// another rank's leaf and for a negative slot.
  int domainFaceOf(Index slot) const {
    if (slot < numLeaves() || ghostMirror_.empty())
      return -1;
    const DomainMirror& m = ghostMirror_[static_cast<std::size_t>(slot - numLeaves())];
    return m.cell >= 0 ? m.face : -1;
  }
  bool isDomainGhost(Index slot) const { return domainFaceOf(slot) >= 0; }
  /// Whether the declared ghosts include one behind domain face `face` (0..5).
  bool closedDomainFace(int face) const { return ((closedFaces_ >> face) & 1u) != 0; }
  Index numGhosts() const { return static_cast<Index>(ghostLv_.size()); }
  /// Distributed frame shift: this block's global fine origin. Every world-coordinate
  /// evaluation (openness face centroids) computes origin_ + (localCoord + shift)·h0 with
  /// origin_ the GLOBAL origin, so all ranks evaluate the geometry at bit-identical points
  /// (float non-associativity would otherwise break the symmetric-openFn contract at cut
  /// faces). Default 0 = single-rank (local coords are global).
  void setFrameShift(const std::array<long, Dim>& s) { frameShift_ = s; }
  /// Octree level of an extended slot (local leaf or declared ghost).
  unsigned levelOf(Index slot) const {
    return slot < numLeaves() ? t_->level(slot)
                              : ghostLv_[static_cast<std::size_t>(slot - numLeaves())];
  }
  /// Block-local lo corner of an extended slot as longs (ghosts may lie outside the block).
  std::array<long, Dim> loOf(Index slot) const {
    std::array<long, Dim> lo{};
    if (slot < numLeaves()) {
      auto b = t_->bounds(slot);
      for (int d = 0; d < Dim; ++d)
        lo[d] = static_cast<long>(b[0][d]);
    } else {
      lo = ghostLo_[static_cast<std::size_t>(slot - numLeaves())];
    }
    return lo;
  }

  /// Covering slot + level of a block-local probe (longs, possibly outside the block).
  /// In-block: local find (the fast path, unchanged). Out-of-block: periodic block wrap when no
  /// resolver is set (single-rank: block == domain), else the external resolver. Without a resolver
  /// there is no cell behind a non-periodic domain face, so a probe there returns slot −1. A
  /// negative slot (that, or kPending/kNone during the distributed discovery fixpoint) carries
  /// level 0; callers skip those entries.
  std::pair<Index, unsigned> probeSlot(const std::array<long, Dim>& p) const {
    const bool in = inBlock(p);
    if (!in && extResolve_) {
      const Index s = extResolve_(p);
      return {s, s >= 0 ? levelOf(s) : 0u};
    }
    std::array<Coord, Dim> q{};
    if (!in && !wrapPeriodic(p, q))
      return {Index(-1), 0u};
    if (in)
      for (int d = 0; d < Dim; ++d)
        q[d] = static_cast<Coord>(p[d]);
    const Index j = t_->find(M::encode(q).code());
    return {j, j >= 0 ? t_->level(j) : 0u};
  }

  // ---- cut-cell openness (per-leaf per-face fluid fraction in [0,1]) -------
  static constexpr int kFaces = 2 * Dim;
  static int faceIndex(int axis, int dir) { return 2 * axis + (dir > 0 ? 0 : 1); }

  /// Openness of leaf `i`'s face on (axis,dir); 1 if no openness has been set.
  double faceOpenness(Index i, int axis, int dir) const {
    if (!hasOpen_)
      return 1.0;
    return alpha_[static_cast<std::size_t>(i) * kFaces + faceIndex(axis, dir)];
  }

  bool hasOpenness() const { return hasOpen_; }
  const std::vector<double>& opennessRaw() const { return alpha_; }
  /// The rows of the leaves alone, without those of ghosts.
  std::vector<double> leafOpenness() const {
    return {alpha_.begin(), alpha_.begin() + static_cast<std::ptrdiff_t>(numLeaves()) * kFaces};
  }
  void setOpennessRaw(std::vector<double> a) {
    alpha_ = std::move(a);
    hasOpen_ = true;
  }

  /// Build face openness from a geometry callable openFn(faceCentreWorld, axis) ->
  /// [0,1] (1 = fully fluid, 0 = fully solid). Evaluated at each face centroid, so
  /// same-level neighbours see an identical value (consistent shared faces).
  template <class OpenFn>
  void buildOpenness(OpenFn&& openFn) {
    const Index n = numLeaves();
    const Index ng = numGhosts();
    alpha_.assign(static_cast<std::size_t>(n + ng) * kFaces, 1.0);
    hasOpen_ = true;
    // Face centroids in the GLOBAL frame (localCoord + frameShift_): every rank evaluates the
    // world-coord openFn at bit-identical points, so ghost rows match the owner's exactly (the
    // symmetric-openFn contract). Single-rank: frameShift_ = 0, unchanged.
    auto fillRow = [&](Index row, const std::array<long, Dim>& lo, long s) {
      for (int axis = 0; axis < Dim; ++axis)
        for (int dir = -1; dir <= 1; dir += 2) {
          const long plane =
              (dir > 0) ? lo[axis] + frameShift_[axis] + s : lo[axis] + frameShift_[axis];
          Vec<Dim> fc{};
          for (int d = 0; d < Dim; ++d)
            fc[d] = (d == axis) ? origin_[d] + static_cast<Real>(plane) * h0_[d]
                                : origin_[d] + (static_cast<Real>(lo[d] + frameShift_[d]) +
                                                0.5 * static_cast<Real>(s)) *
                                                   h0_[d];
          double a = static_cast<double>(openFn(fc, axis));
          a = a < 0.0 ? 0.0 : (a > 1.0 ? 1.0 : a);
          alpha_[static_cast<std::size_t>(row) * kFaces + faceIndex(axis, dir)] = a;
        }
    };
    // Host-parallel (setup-parallel plan rung 2): leaf i writes only its own kFaces α slots and
    // `openFn` is a pure function of the face centroid — disjoint writes, so α is bitwise
    // identical under any thread count. Rank-local: the distributed contract is untouched.
    hostParFor(n, [&](Index i) {
      auto b = t_->bounds(i);
      std::array<long, Dim> lo{};
      for (int d = 0; d < Dim; ++d)
        lo[d] = static_cast<long>(b[0][d]);
      fillRow(i, lo, 1L << t_->level(i));
    });
    for (Index g = 0; g < ng; ++g)  // ghost α rows
      if (isDomainGhost(n + g))
        mirrorOpenness(g);
      else
        fillRow(n + g, ghostLo_[static_cast<std::size_t>(g)],
                1L << ghostLv_[static_cast<std::size_t>(g)]);
  }

  Index numLeaves() const { return t_->numLeaves(); }

  /// Boundary condition per domain face (docs/amr_domain_bc.md §4.2). Periodic (the default) wraps
  /// the face. Neumann and Dirichlet faces have no neighbour cell, so `forEachFaceNeighbor` skips
  /// them; a Dirichlet face adds its homogeneous value at half a cell through `boundaryDiag`.
  /// @throws std::invalid_argument if one face of an axis is periodic and the other is not.
  void setDomainFaces(const DomainFaces& faces) {
    static_assert(Dim <= 3, "DomainFaces holds the faces of at most three axes");
    for (int d = 0; d < Dim; ++d)
      if ((faces.at(d, -1) == DomainFace::Periodic) != (faces.at(d, +1) == DomainFace::Periodic))
        throw std::invalid_argument(
            std::string("amr::AmrPoisson::setDomainFaces: only one face of the ") + "xyz"[d] +
            " axis is periodic; a periodic axis needs both");
    faces_ = faces;
  }
  const DomainFaces& domainFaces() const { return faces_; }
  /// All faces periodic (true) or all homogeneous Dirichlet (false).
  void setPeriodic(bool p) { setDomainFaces(DomainFaces::fromPeriodic(p)); }
  /// Whether every domain face is periodic.
  bool periodic() const { return faces_.allPeriodic(); }

  /// Immersed no-slip (Dirichlet) wall mode. OFF (default) ⇒ the Neumann/openness operator
  /// (the pressure Poisson): a solid-adjacent face just loses its flux (α<1). ON ⇒ the
  /// *velocity* operator: the solid fraction (1−α) of every interior face is a u=0 wall at
  /// half a cell, folded into the diagonal (`boundaryDiag`). This is the one difference
  /// between the pressure and velocity discretisations on the same openness geometry, and it
  /// makes the velocity operator strongly diagonally dominant (the wall pins u) — the basis
  /// for the velocity multigrid (Multigrid built with immersedWall + Helmholtz mass).
  void setImmersedWall(bool w) { immersedWall_ = w; }
  bool immersedWall() const { return immersedWall_; }

  /// Σ over leaf `i`'s Dirichlet-wall faces of the wall weight A_f/(½·cellWidth), folded
  /// into the operator diagonal so a wall cell sees a u=0 wall at half a cell (making the
  /// operator non-singular). Two contributions: Dirichlet domain faces weighted by α
  /// (a Neumann domain face adds nothing), and — when `immersedWall_` — the solid fraction (1−α) of
  /// every interior face (the immersed no-slip wall of the velocity operator).
  double boundaryDiag(Index i) const {
    if (faces_.allPeriodic() && !immersedWall_)
      return 0.0;
    auto b = t_->bounds(i);
    const auto& lo = b[0];
    const Coord si = Coord(Coord(1) << t_->level(i));
    double s = 0.0;
    for (int axis = 0; axis < Dim; ++axis) {
      // Phase 3: A_f/d_f of a BOX cell — the face area normal to `axis` over the half width along
      // `axis`. Identical to the old single `wall` when the three spacings are equal.
      const double wall = areaOf(si, axis) / (0.5 * static_cast<Real>(si) * h0_[axis]);
      for (int dir = -1; dir <= 1; dir += 2) {
        const long pc = (dir > 0) ? static_cast<long>(lo[axis]) + static_cast<long>(si)
                                  : static_cast<long>(lo[axis]) - 1;
        const DomainFace type = faceType(pc, axis, dir);
        if (type == DomainFace::Dirichlet)
          s += faceOpenness(i, axis, dir) * wall;  // domain Dirichlet wall (open part)
        else if (type == DomainFace::Periodic && immersedWall_)
          s += (1.0 - faceOpenness(i, axis, dir)) * wall;  // immersed no-slip wall (solid part)
      }
    }
    return s;
  }

  /// Whether the constant is a null vector of the operator: no cell has a wall term
  /// (`boundaryDiag`), so neither a Dirichlet domain face nor an immersed no-slip wall fixes the
  /// level.
  bool singular() const {
    if (!immersedWall_ && !faces_.anyDirichlet())
      return true;
    for (Index i = 0; i < numLeaves(); ++i)
      if (boundaryDiag(i) != 0.0)
        return false;
    return true;
  }

  /// Cell width along `axis` (Phase 3: per axis).
  Real cellWidth(Index i, int axis) const {
    return h0_[axis] * static_cast<Real>(Index(1) << levelOf(i));
  }
  /// The cell width when the octree is CUBIC. Kept because the whole ghost-projection /
  /// cut-cell / cf-scheme family is written on "the" cell width; on an anisotropic octree the
  /// per-axis form above is the one to use, and the callers that must were converted with it.
  Real cellWidth(Index i) const { return h0_[0] * static_cast<Real>(Index(1) << levelOf(i)); }
  Real cellVolume(Index i) const {
    const Real f = static_cast<Real>(Index(1) << levelOf(i));
    Real v = 1;
    for (int d = 0; d < Dim; ++d)
      v *= h0_[d] * f;
    return v;
  }

  /// Visit each face neighbour of leaf `i`: fn(neighbourSlot, coeff, axis, alpha)
  /// where coeff = A_f / d_f (physical) and alpha is the face openness (fluid
  /// fraction, from the finer side). Periodic wrap; 2:1 interfaces enumerated.
  template <class Fn>
  void forEachFaceNeighbor(Index i, Fn&& fn) const {
    auto b = t_->bounds(i);
    const auto& lo = b[0];
    const unsigned Li = t_->level(i);
    const Coord si = Coord(Coord(1) << Li);
    for (int axis = 0; axis < Dim; ++axis)
      for (int dir = -1; dir <= 1; dir += 2) {
        const long pc = (dir > 0) ? static_cast<long>(lo[axis]) + static_cast<long>(si)
                                  : static_cast<long>(lo[axis]) - 1;
        // A non-periodic domain face has no neighbour cell (Neumann: no flux; Dirichlet: a wall
        // handled by boundaryDiag) — skip it.
        if (faceType(pc, axis, dir) != DomainFace::Periodic)
          continue;
        std::array<long, Dim> p{};
        for (int d = 0; d < Dim; ++d)
          p[d] = static_cast<long>(lo[d]);
        p[axis] = pc;
        const auto [j, Lj] = probeSlot(p);
        if (j < 0)
          continue;  // unresolved during the distributed discovery fixpoint only
        if (Lj >= Li) {
          // same level or coarser: one neighbour, shared face = this cell's face.
          // Openness lives on the finer side (here, this cell i).
          fn(j, coeff(si, Coord(Coord(1) << Lj), axis), axis, faceOpenness(i, axis, dir));
        } else {
          // finer neighbour: 2^(Dim-1) sub-faces, each the fine face area.
          const Coord sj = Coord(si >> 1);
          const int nsub = 1 << (Dim - 1);
          for (int k = 0; k < nsub; ++k) {
            std::array<long, Dim> q = p;
            int bit = 0;
            for (int t = 0; t < Dim; ++t) {
              if (t == axis)
                continue;
              q[t] = static_cast<long>(lo[t]) + (((k >> bit) & 1) ? static_cast<long>(sj) : 0L);
              ++bit;
            }
            const Index jj = probeSlot(q).first;
            if (jj < 0)
              continue;
            // Fine face area (min = sj) but the true centre-to-centre distance
            // (si+sj)/2 — same value the fine side computes, so the operator is
            // symmetric / conservative across the 2:1 interface. Openness lives on
            // the finer side (the neighbour jj), its face toward i is -dir.
            fn(jj, coeff(si, sj, axis), axis, faceOpenness(jj, axis, -dir));
          }
        }
      }
  }

  /// Like forEachFaceNeighbor but exposes geometry for a consistent FV
  /// divergence/gradient: fn(neighbour, axis, dir, areaPhys, distPhys, alpha).
  /// Same face enumeration (2:1 sub-faces) and openness as the operator, so a
  /// collocated projection built on it stays consistent with the pressure Poisson.
  template <class Fn>
  void forEachFaceFull(Index i, Fn&& fn) const {
    auto b = t_->bounds(i);
    const auto& lo = b[0];
    const unsigned Li = t_->level(i);
    const Coord si = Coord(Coord(1) << Li);
    for (int axis = 0; axis < Dim; ++axis)
      for (int dir = -1; dir <= 1; dir += 2) {
        const long pc = (dir > 0) ? static_cast<long>(lo[axis]) + static_cast<long>(si)
                                  : static_cast<long>(lo[axis]) - 1;
        std::array<long, Dim> p{};
        for (int d = 0; d < Dim; ++d)
          p[d] = static_cast<long>(lo[d]);
        p[axis] = pc;
        const auto [j, Lj] = probeSlot(p);
        if (j < 0)
          continue;  // unresolved during the distributed discovery fixpoint only
        if (Lj >= Li) {
          const Coord sj = Coord(Coord(1) << Lj);
          fn(j, axis, dir, areaOf(si, axis),
             0.5 * (static_cast<Real>(si) + static_cast<Real>(sj)) * h0_[axis],
             faceOpenness(i, axis, dir));
        } else {
          const Coord sj = Coord(si >> 1);
          const int nsub = 1 << (Dim - 1);
          for (int k = 0; k < nsub; ++k) {
            std::array<long, Dim> q = p;
            int bit = 0;
            for (int t = 0; t < Dim; ++t) {
              if (t == axis)
                continue;
              q[t] = static_cast<long>(lo[t]) + (((k >> bit) & 1) ? static_cast<long>(sj) : 0L);
              ++bit;
            }
            const Index jj = probeSlot(q).first;
            if (jj < 0)
              continue;
            fn(jj, axis, dir, areaOf(sj, axis),
               0.5 * (static_cast<Real>(si) + static_cast<Real>(sj)) * h0_[axis],
               faceOpenness(jj, axis, -dir));
          }
        }
      }
  }

  /// Periodic face neighbour leaf (covering the cell just across the face). Works for ghost
  /// slots too (the ±2 overlay chains hop from ghosts), via loOf/levelOf.
  Index periodicNeighbor(Index i, int axis, int dir) const {
    std::array<long, Dim> p = loOf(i);
    const long si = 1L << levelOf(i);
    p[axis] = (dir > 0) ? p[axis] + si : p[axis] - 1;
    return probeSlot(p).first;
  }

  /// Quadratic coarse-fine value: the coarse leaf `coarse`'s field, evaluated by
  /// tangential quadratic interpolation at the tangential position of fine leaf
  /// `fine` (Martin–Cartwright). Replacing the raw coarse value with this in the
  /// two-point flux makes the C/F flux 2nd-order; both sides of the face use the
  /// identical value, so the operator stays symmetric/conservative (refluxing is
  /// automatic). Falls back to the raw value on any tangential axis whose coarse
  /// neighbours aren't both same-level, or where the coarse cell touches a closed domain face.
  double coarseStar(const std::vector<double>& u, Index coarse, Index fine, int axis) const {
    const double uc = u[static_cast<std::size_t>(coarse)];
    const std::array<long, Dim> bc = loOf(coarse);  // ghost-safe (block-local longs)
    const std::array<long, Dim> bf = loOf(fine);
    const double sc = static_cast<double>(Index(1) << levelOf(coarse));
    const double sf = static_cast<double>(Index(1) << levelOf(fine));
    double val = uc;
    for (int t = 0; t < Dim; ++t) {
      if (t == axis)
        continue;
      // Phase 3: the tangential offset AND the differencing width are the spacings of the
      // TANGENTIAL axis `t` (they were one `H` when the cells were cubes).
      const double H = cellWidth(coarse, t);
      const double dt =
          ((static_cast<double>(bf[t]) + 0.5 * sf) - (static_cast<double>(bc[t]) + 0.5 * sc)) *
          h0_[t];
      Index cp = periodicNeighbor(coarse, t, +1);
      Index cm = periodicNeighbor(coarse, t, -1);
      if (cp < 0 || cm < 0)
        continue;
      if (levelOf(cp) != levelOf(coarse) || levelOf(cm) != levelOf(coarse))
        continue;
      // Skip the correction near a solid: a nearly-closed tangential face means
      // the quadratic stencil would lean on a solid-side value. Drop to the raw
      // coarse value on this axis (locally lower order, but robust).
      if (faceOpenness(coarse, t, +1) < 0.5 || faceOpenness(coarse, t, -1) < 0.5)
        continue;
      const double up = u[static_cast<std::size_t>(cp)];
      const double um = u[static_cast<std::size_t>(cm)];
      const double Dt = (up - um) / (2.0 * H);
      const double Dtt = (up - 2.0 * uc + um) / (H * H);
      val += dt * Dt + 0.5 * dt * dt * Dtt;
    }
    return val;
  }

  /// out = L u with the quadratic coarse-fine flux (2nd-order at 2:1 interfaces).
  void applyLaplacianQuad(const std::vector<double>& u, std::vector<double>& out) const {
    const Index n = numLeaves();
    out.assign(static_cast<std::size_t>(n), 0.0);
    for (Index i = 0; i < n; ++i) {
      const double ui = u[static_cast<std::size_t>(i)];
      const unsigned Li = t_->level(i);
      double acc = 0.0;
      forEachFaceNeighbor(i, [&](Index j, Real c, int axis, double a) {
        const unsigned Lj = levelOf(j);  // ghost-safe
        double uj = u[static_cast<std::size_t>(j)];
        double uii = ui;
        if (Lj > Li)
          uj = coarseStar(u, j, i, axis);  // j coarser: correct its value
        else if (Lj < Li)
          uii = coarseStar(u, i, j, axis);  // i coarser: correct our value for this sub-face
        acc += a * c * (uj - uii);
      });
      acc = addWallFlux(i, ui, acc);
      out[static_cast<std::size_t>(i)] = acc / cellVolume(i);
    }
  }

  /// L2 norm of rhs - L_quad u.
  double residualQuad(const std::vector<double>& u, const std::vector<double>& rhs,
                      std::vector<double>& res) const {
    std::vector<double> lu;
    applyLaplacianQuad(u, lu);
    const Index n = numLeaves();
    res.assign(static_cast<std::size_t>(n), 0.0);
    double s = 0.0;
    for (Index i = 0; i < n; ++i) {
      double r = rhs[static_cast<std::size_t>(i)] - lu[static_cast<std::size_t>(i)];
      res[static_cast<std::size_t>(i)] = r;
      s += cellVolume(i) * r * r;
    }
    return std::sqrt(s);
  }

  /// The assembled FV (weight-CSR) operator: per-face conductance w = A_f/d_f·openness, per-cell
  /// invVol and Dirichlet boundary diagonal, in the exact face order forEachFaceNeighbor emits.
  /// This is the single host assembler the device MG build (multigrid.hpp) and the host shared-FV
  /// apply both consume — and the form the shared face_csr.hpp kernels run.
  struct FvAssembled {
    std::vector<double> invVol;  ///< 1/V_i, size n
    std::vector<Index> start;    ///< CSR row offsets, size n+1
    std::vector<Index> nbr;      ///< neighbour leaf per face, size nFaces
    std::vector<double> coef;    ///< w = A_f/d_f·openness per face, size nFaces
    std::vector<double> bcDiag;  ///< Dirichlet boundary diagonal per cell (0 if periodic)
  };
  FvAssembled assembleFv() const {
    const Index n = numLeaves();
    FvAssembled A;
    A.start.assign(static_cast<std::size_t>(n) + 1, 0);
    for (Index i = 0; i < n; ++i) {
      Index cnt = 0;
      forEachFaceNeighbor(i, [&](Index, Real, int, double) { ++cnt; });
      A.start[static_cast<std::size_t>(i) + 1] = A.start[static_cast<std::size_t>(i)] + cnt;
    }
    const Index nf = A.start[static_cast<std::size_t>(n)];
    A.nbr.resize(static_cast<std::size_t>(nf));
    A.coef.resize(static_cast<std::size_t>(nf));
    A.invVol.resize(static_cast<std::size_t>(n));
    A.bcDiag.resize(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i) {
      A.invVol[static_cast<std::size_t>(i)] = 1.0 / cellVolume(i);
      A.bcDiag[static_cast<std::size_t>(i)] = boundaryDiag(i);
      Index k = A.start[static_cast<std::size_t>(i)];
      forEachFaceNeighbor(i, [&](Index j, Real c, int, double a) {
        A.nbr[static_cast<std::size_t>(k)] = j;
        A.coef[static_cast<std::size_t>(k)] = a * c;
        ++k;
      });
    }
    return A;
  }
  /// View an FvAssembled as the backend-agnostic FvCsrOpT (c0=0,cD=1 ⇒ pure FV Laplacian).
  FvCsrOpT<HostArr<double>, HostArr<Index>> hostFvOp(const FvAssembled& A) const {
    FvCsrOpT<HostArr<double>, HostArr<Index>> v;
    v.n = numLeaves();
    v.invVol = HostArr<double>(A.invVol.data());
    v.coef = HostArr<double>(A.coef.data());
    v.start = HostArr<Index>(A.start.data());
    v.nbr = HostArr<Index>(A.nbr.data());
    v.bcDiag = HostArr<double>(A.bcDiag.data());
    return v;
  }
  /// out = L u via the SHARED face_csr.hpp FV kernel over the assembled CSR — the same arithmetic
  /// the device applyFv runs, executed serially. The geometric applyLaplacian below is the oracle;
  /// test_amr_poisson asserts the two agree (anti-drift lock, no-Kokkos build).
  void applyFvShared(const std::vector<double>& u, std::vector<double>& out) const {
    const FvAssembled A = assembleFv();
    const auto op = hostFvOp(A);
    const Index n = numLeaves();
    out.assign(static_cast<std::size_t>(n), 0.0);
    const HostArr<double> uacc(u.data());
    for (Index i = 0; i < n; ++i)
      out[static_cast<std::size_t>(i)] = fvApplyRow(op, i, uacc);
  }

  /// out = L u, matrix-free: face fluxes plus the Dirichlet wall term of `boundaryDiag`.
  void applyLaplacian(const std::vector<double>& u, std::vector<double>& out) const {
    const Index n = numLeaves();
    out.assign(static_cast<std::size_t>(n), 0.0);
    for (Index i = 0; i < n; ++i) {
      const double ui = u[static_cast<std::size_t>(i)];
      double acc = 0.0;
      forEachFaceNeighbor(i, [&](Index j, Real c, int, double a) {
        acc += a * c * (u[static_cast<std::size_t>(j)] - ui);
      });
      acc = addWallFlux(i, ui, acc);
      out[static_cast<std::size_t>(i)] = acc / cellVolume(i);
    }
  }

  /// res = rhs - L u, returns its L2 norm (sqrt(sum V_i res_i^2)).
  double residual(const std::vector<double>& u, const std::vector<double>& rhs,
                  std::vector<double>& res) const {
    const Index n = numLeaves();
    res.assign(static_cast<std::size_t>(n), 0.0);
    double s = 0.0;
    for (Index i = 0; i < n; ++i) {
      const double ui = u[static_cast<std::size_t>(i)];
      double acc = 0.0;
      forEachFaceNeighbor(i, [&](Index j, Real c, int, double a) {
        acc += a * c * (u[static_cast<std::size_t>(j)] - ui);
      });
      acc = addWallFlux(i, ui, acc);
      double r = rhs[static_cast<std::size_t>(i)] - acc / cellVolume(i);
      res[static_cast<std::size_t>(i)] = r;
      s += cellVolume(i) * r * r;
    }
    return std::sqrt(s);
  }

  /// `sweeps` lexicographic Gauss-Seidel relaxations of L u = rhs (in place).
  void gaussSeidel(std::vector<double>& u, const std::vector<double>& rhs, int sweeps) const {
    const Index n = numLeaves();
    for (int s = 0; s < sweeps; ++s)
      for (Index i = 0; i < n; ++i) {
        double sumOff = 0.0, diag = boundaryDiag(i);
        forEachFaceNeighbor(i, [&](Index j, Real c, int, double a) {
          sumOff += a * c * u[static_cast<std::size_t>(j)];
          diag += a * c;
        });
        if (diag != 0.0)
          u[static_cast<std::size_t>(i)] =
              (sumOff - cellVolume(i) * rhs[static_cast<std::size_t>(i)]) / diag;
      }
  }

  /// Subtract the volume-weighted mean (fixes the periodic null space).
  void removeMean(std::vector<double>& u) const {
    const Index n = numLeaves();
    double sum = 0.0, vol = 0.0;
    for (Index i = 0; i < n; ++i) {
      sum += cellVolume(i) * u[static_cast<std::size_t>(i)];
      vol += cellVolume(i);
    }
    double m = sum / vol;
    for (Index i = 0; i < n; ++i)
      u[static_cast<std::size_t>(i)] -= m;
  }

  const Octree& octree() const { return *t_; }
  const Vec<Dim>& h0() const { return h0_; }
  /// The single spacing of a CUBIC octree (`h0()[0]`); every anisotropic path uses `h0()`.
  Real h0Scalar() const { return h0_[0]; }
  /// Per-axis fine-grid extent (brick·2^lmax) — the periodic wrap modulus. Needed by the device
  /// assembler to reproduce `wrap()` / the domain-boundary test on device.
  const std::array<Coord, Dim>& fineExt() const { return fineExt_; }
  const Vec<Dim>& origin() const { return origin_; }

 private:
  bool inBlock(const std::array<long, Dim>& p) const {
    for (int d = 0; d < Dim; ++d)
      if (p[d] < 0 || p[d] >= static_cast<long>(fineExt_[d]))
        return false;
    return true;
  }
  /// `q` = the in-block image of the probe `p` under the periodic wrap; false if `p` lies behind a
  /// domain face that is not periodic.
  bool wrapPeriodic(const std::array<long, Dim>& p, std::array<Coord, Dim>& q) const {
    for (int d = 0; d < Dim; ++d) {
      const long e = static_cast<long>(fineExt_[d]);
      if ((p[d] < 0 || p[d] >= e) && faces_.at(d, p[d] < 0 ? -1 : +1) != DomainFace::Periodic)
        return false;
      q[d] = static_cast<Coord>(((p[d] % e) + e) % e);
    }
    return true;
  }
  /// The openness row of domain ghost `g`: that of its mirror cell, reflected at the face.
  void mirrorOpenness(Index g) {
    const DomainMirror& m = ghostMirror_[static_cast<std::size_t>(g)];
    for (int axis = 0; axis < Dim; ++axis)
      for (int dir = -1; dir <= 1; dir += 2)
        alpha_[static_cast<std::size_t>(numLeaves() + g) * kFaces + faceIndex(axis, dir)] =
            faceOpenness(m.cell, axis, axis == m.face / 2 ? -dir : dir);
  }
  /// `acc` plus the flux through leaf `i`'s Dirichlet walls (u = 0 at half a cell). A cell without
  /// such a wall returns `acc` itself, so periodic results keep every bit.
  double addWallFlux(Index i, double ui, double acc) const {
    const double wall = boundaryDiag(i);
    return wall != 0.0 ? acc - wall * ui : acc;
  }
  /// Type of the face behind which the fine coordinate `pc` lies; Periodic for an interior face.
  DomainFace faceType(long pc, int axis, int dir) const {
    return (pc < 0 || pc >= static_cast<long>(fineExt_[axis])) ? faces_.at(axis, dir)
                                                               : DomainFace::Periodic;
  }
  Coord wrap(long c, int axis) const {
    long e = static_cast<long>(fineExt_[axis]);
    return static_cast<Coord>(((c % e) + e) % e);
  }
  // A_f / d_f (physical) for a cell of width-units `si` next to one of `sj`.
  /// A_f/d_f across a face normal to `axis` between cells of width-units `si`, `sj`.
  Real coeff(Coord si, Coord sj, int axis) const {
    Real dist = 0.5 * (static_cast<Real>(si) + static_cast<Real>(sj)) * h0_[axis];
    return areaOf(si < sj ? si : sj, axis) / dist;
  }
  Real coeff(Coord si, Coord sj) const { return coeff(si, sj, 0); }
  // Physical area of a face NORMAL TO `axis` of a cell of width-units `s`: prod_{d != axis} s*h0_d.
  Real areaOf(Coord s, int axis) const {
    Real area = 1;
    for (int d = 0; d < Dim; ++d)
      if (d != axis)
        area *= static_cast<Real>(s) * h0_[d];
    return area;
  }
  /// Cubic-octree face area (`areaOf(s, 0)`); anisotropic callers pass the axis.
  Real areaOf(Coord s) const { return areaOf(s, 0); }

  const Octree* t_ = nullptr;
  Vec<Dim> h0_ = detail::filledVec<Dim>(1.0);
  std::array<Coord, Dim> fineExt_{};
  Vec<Dim> origin_{};
  ExtResolver extResolve_;                      // distributed seam: out-of-block probe resolver
  std::vector<std::array<long, Dim>> ghostLo_;  // ghost slot → block-local lo (longs)
  std::vector<unsigned> ghostLv_;               // ghost slot → covering-leaf level
  std::vector<DomainMirror> ghostMirror_;       // ghost slot → mirrored cell (domain ghosts only)
  unsigned closedFaces_ = 0;                    // bit f: a domain ghost lies behind face f
  std::array<long, Dim> frameShift_{};          // block global fine origin (0 single-rank)
  std::vector<double> alpha_;  // per-(leaf+ghost) per-face openness (kFaces per row), or empty
  bool hasOpen_ = false;
  DomainFaces faces_;          // per-face domain boundary condition (default: periodic)
  bool immersedWall_ = false;  // true ⇒ velocity operator: (1−α) interior faces are no-slip walls
};

/// Geometric multigrid for AmrPoisson over a uniformly-coarsened octree hierarchy.
template <int Dim, unsigned Bits = (Dim == 2 ? 32u : (Dim == 3 ? 21u : 16u))>
class AmrMultigrid {
 public:
  using Octree = BlockOctree<Dim, Bits>;
  using M = typename Octree::M;
  using Code = typename Octree::Code;

  /// The single-rank lift rule of docs/amr_mg_depth.md §6.2, evaluated on one level: may the
  /// hierarchy continue BELOW this level by lifting its root? `G` is the level's root brick.
  /// Stops when the level is already small enough for the bottom smoother to be exact
  /// (max extent <= bottomExtent), when the grid cannot halve into a cube level
  /// (odd extent, or fewer than two cells left on an axis), or when the block itself cannot
  /// lift (odd brick or odd global origin — trivially satisfied single-rank, origin 0).
  static bool canLiftLevel(const Octree& t, Index bottomExtent) {
    const IVec<Dim>& G = t.brick();
    Index mx = 0;
    for (int d = 0; d < Dim; ++d)
      mx = std::max(mx, G[d]);
    if (mx <= bottomExtent)
      return false;
    for (int d = 0; d < Dim; ++d)
      if ((G[d] % 2) != 0 || (G[d] / 2) < 2)
        return false;
    return t.canLiftRoot();
  }

  /// Build the hierarchy from a finest octree by uniform coarsening until a single
  /// leaf remains (or no full sibling group can be merged), then — with `liftRoot` —
  /// CONTINUE BELOW THE ROOT BRICK by lifting the root (docs/amr_mg_depth.md §6.1–§6.2):
  /// each further level is the level above with its brick halved and `lmax` incremented, so
  /// every former root cell acquires siblings and `coarsenIf` merges one octet more. The leaf
  /// codes are untouched by a lift, so a lifted level is bit-for-bit the level a deeper tree
  /// on the same mesh would have produced. `bottomExtent` is where the ladder stops because
  /// the bottom smoother is exact there (§6.6).
  void build(const Octree& finest, Real h0, bool liftRoot = true, Index bottomExtent = 4) {
    build(finest, detail::filledVec<Dim>(h0), liftRoot, bottomExtent);
  }
  /// Phase 3: every level shares the same PER-AXIS finest spacing — a coarse leaf carries a
  /// higher `level`, and `cellWidth = h0[d]*2^level` already encodes its width on each axis, so
  /// the root aspect ratio is inherited by the whole hierarchy (`docs/amr_anisotropic.md` AM1).
  void build(const Octree& finest, const Vec<Dim>& h0, bool liftRoot = true,
             Index bottomExtent = 4) {
    levels_.clear();
    levels_.push_back(finest);
    for (;;) {
      Octree c = levels_.back();
      Index merged = c.coarsenIf([](Code, unsigned) { return true; });
      if (merged == 0 || c.numLeaves() == levels_.back().numLeaves())
        break;
      levels_.push_back(c);
      if (c.numLeaves() == 1)
        break;
    }
    // Below the root brick: lift and merge while §6.2 allows it. Every leaf is a root cell here
    // (the octree loop ran to exhaustion), and an even brick with an even origin tiles complete
    // octets, so the coarsenIf after a lift merges ALL of them.
    if (liftRoot) {
      while (canLiftLevel(levels_.back(), bottomExtent)) {
        Octree c = levels_.back();
        c.liftRoot();
        const Index merged = c.coarsenIf([](Code, unsigned) { return true; });
        if (merged == 0 || c.numLeaves() == levels_.back().numLeaves())
          break;  // defensive: a level that did not shrink would stall the ladder
        levels_.push_back(std::move(c));
      }
    }
    ops_.resize(levels_.size());
    // All levels share the finest h0: a coarse octree's leaves carry a higher
    // `level`, and cellWidth = h0 * 2^level already encodes the doubled width.
    for (std::size_t L = 0; L < levels_.size(); ++L)
      ops_[L].init(levels_[L], h0);
    // child(fine slot) -> parent(coarse slot) for each fine/coarse pair.
    c2p_.assign(levels_.size() ? levels_.size() - 1 : 0, {});
    for (std::size_t L = 0; L + 1 < levels_.size(); ++L) {
      const Octree& f = levels_[L];
      const Octree& c = levels_[L + 1];
      c2p_[L].resize(static_cast<std::size_t>(f.numLeaves()));
      // Host-parallel (rung 2): `find` is a pure binary search over the frozen coarse octree and
      // each fine row owns one c2p slot — disjoint writes.
      hostParFor(f.numLeaves(), [&](Index i) {
        // Covering-leaf c2p (see multigrid.hpp): == ancestor+find for merged children, correct
        // (identity) for root-level rows in mixed-depth ladders, block-alignment-independent.
        c2p_[L][static_cast<std::size_t>(i)] = c.find(f.code(i));
      });
    }
  }

  /// World position of the box's lower corner, on every level: `setOpenness` samples its geometry
  /// callable there. Call between build() and setOpenness().
  void setOrigin(const Vec<Dim>& o) {
    for (auto& op : ops_)
      op.setOrigin(o);
  }

  std::size_t numLevels() const { return levels_.size(); }
  const AmrPoisson<Dim, Bits>& op(std::size_t L = 0) const { return ops_[L]; }

  /// Apply the per-face boundary conditions to every level (`AmrPoisson::setDomainFaces`). Call
  /// after build().
  void setDomainFaces(const DomainFaces& faces) {
    for (auto& o : ops_)
      o.setDomainFaces(faces);
  }
  /// All faces periodic (true) or all homogeneous Dirichlet (false). Call after build().
  void setPeriodic(bool p) { setDomainFaces(DomainFaces::fromPeriodic(p)); }

  /// Enable the immersed no-slip (Dirichlet) wall on every level — the velocity operator.
  /// Call after setOpenness() (the wall is derived per level from that level's coarsened
  /// aperture, so it is consistent down the hierarchy). Call after build().
  void setImmersedWall(bool w) {
    for (auto& o : ops_)
      o.setImmersedWall(w);
  }

  /// One V-cycle on level L solving L u = rhs (correction scheme). The mean is removed on every
  /// level of a singular operator (`AmrPoisson::singular`).
  void vcycle(std::size_t L, std::vector<double>& u, const std::vector<double>& rhs, int pre = 2,
              int post = 2) {
    if (L + 1 == levels_.size()) {
      ops_[L].gaussSeidel(u, rhs, 40);  // coarsest: solve hard
      if (ops_[L].singular())
        ops_[L].removeMean(u);
      return;
    }
    ops_[L].gaussSeidel(u, rhs, pre);
    std::vector<double> res;
    ops_[L].residual(u, rhs, res);

    // Restrict residual: volume-weighted average of children -> parent.
    const Octree& f = levels_[L];
    const Octree& c = levels_[L + 1];
    std::vector<double> crhs(static_cast<std::size_t>(c.numLeaves()), 0.0);
    std::vector<double> cvol(static_cast<std::size_t>(c.numLeaves()), 0.0);
    for (Index i = 0; i < f.numLeaves(); ++i) {
      Index p = c2p_[L][static_cast<std::size_t>(i)];
      if (p < 0)
        continue;
      Real v = ops_[L].cellVolume(i);
      crhs[static_cast<std::size_t>(p)] += v * res[static_cast<std::size_t>(i)];
      cvol[static_cast<std::size_t>(p)] += v;
    }
    for (Index p = 0; p < c.numLeaves(); ++p)
      if (cvol[static_cast<std::size_t>(p)] > 0)
        crhs[static_cast<std::size_t>(p)] /= cvol[static_cast<std::size_t>(p)];

    std::vector<double> ccorr(static_cast<std::size_t>(c.numLeaves()), 0.0);
    vcycle(L + 1, ccorr, crhs, pre, post);

    // Prolong correction (piecewise constant) and add.
    for (Index i = 0; i < f.numLeaves(); ++i) {
      Index p = c2p_[L][static_cast<std::size_t>(i)];
      if (p >= 0)
        u[static_cast<std::size_t>(i)] += ccorr[static_cast<std::size_t>(p)];
    }
    ops_[L].gaussSeidel(u, rhs, post);
    if (ops_[L].singular())
      ops_[L].removeMean(u);
  }

  /// Solve the *quadratic* C/F operator L_quad u = rhs by deferred correction: the
  /// standard-operator V-cycle solves L_std u = rhs - (L_quad - L_std) u, with the
  /// cheap-to-evaluate quadratic correction lagged. Returns the final L_quad
  /// residual norm. `cyclesPerOuter` V-cycles per correction update.
  double solveQuad(std::vector<double>& u, const std::vector<double>& rhs, int outer = 30,
                   int cyclesPerOuter = 1) {
    AmrPoisson<Dim, Bits>& P = ops_[0];
    const std::size_t n = u.size();
    std::vector<double> lq, ls, rhsp(n), res;
    double r = 0.0;
    for (int o = 0; o < outer; ++o) {
      P.applyLaplacianQuad(u, lq);
      P.applyLaplacian(u, ls);
      for (std::size_t i = 0; i < n; ++i)
        rhsp[i] = rhs[i] - (lq[i] - ls[i]);
      for (int c = 0; c < cyclesPerOuter; ++c)
        vcycle(0, u, rhsp);
      r = P.residualQuad(u, rhs, res);
    }
    return r;
  }

  /// Set cut-cell face openness on the finest level from a geometry callable
  /// openFn(faceCentreWorld, axis) -> [0,1], then coarsen it to every coarser
  /// level by **area-averaging** the fine sub-faces (flow's coarsenOpenAvg). The
  /// per-level operators are thereby rediscretized with consistent openness, and
  /// the openness-weighted quadratic C/F flux applies on every level. Call after
  /// build().
  template <class OpenFn>
  void setOpenness(OpenFn&& openFn) {
    if (levels_.empty())
      return;
    ops_[0].buildOpenness(openFn);
    for (std::size_t L = 0; L + 1 < levels_.size(); ++L)
      coarsenOpenness(L);
  }

  /// Same, but the finest level's openness is handed over ALREADY EVALUATED (`alpha` is the
  /// `AmrPoisson::opennessRaw()` layout: `numLeaves()·2·Dim` doubles, face-major per leaf) instead
  /// of being sampled from a geometry callable. The ladder below it is the identical
  /// area-averaging. This is what the redundant tail needs (docs/amr_mg_depth.md §6.5): the tail's
  /// level 0 is a gathered copy of a distributed level whose α rows were computed by the
  /// distributed openness ladder — re-sampling the geometry there would be both wasteful and, at a
  /// coarsened cut face, not the same number.
  void setOpennessRaw(std::vector<double> alpha) {
    if (levels_.empty())
      return;
    ops_[0].setOpennessRaw(std::move(alpha));
    for (std::size_t L = 0; L + 1 < levels_.size(); ++L)
      coarsenOpenness(L);
  }

 private:
  static int faceIdx(int axis, int dir) { return 2 * axis + (dir > 0 ? 0 : 1); }

  // Area-average the level-L face openness onto level L+1 (each coarse face is the
  // mean of the 2^(Dim-1) fine sub-faces covering it; equal areas => plain mean).
  void coarsenOpenness(std::size_t L) {
    const Octree& f = levels_[L];
    const Octree& c = levels_[L + 1];
    const int F = 2 * Dim;
    std::vector<double> ca(static_cast<std::size_t>(c.numLeaves()) * F, 0.0);
    std::vector<int> cnt(static_cast<std::size_t>(c.numLeaves()) * F, 0);
    for (Index i = 0; i < f.numLeaves(); ++i) {
      Index p = c2p_[L][static_cast<std::size_t>(i)];
      if (p < 0)
        continue;
      const std::size_t base = static_cast<std::size_t>(p) * F;
      if (c.level(p) == f.level(i)) {
        // identity (cell not coarsened this round): copy every face.
        for (int axis = 0; axis < Dim; ++axis)
          for (int dir = -1; dir <= 1; dir += 2) {
            int fi = faceIdx(axis, dir);
            ca[base + fi] += ops_[L].faceOpenness(i, axis, dir);
            cnt[base + fi] += 1;
          }
      } else {
        // merged child: each axis contributes its outward face to the parent face.
        unsigned oct = M::from_code(f.code(i)).child_index(f.level(i));
        for (int axis = 0; axis < Dim; ++axis) {
          int dir = ((oct >> axis) & 1) ? +1 : -1;
          int fi = faceIdx(axis, dir);
          ca[base + fi] += ops_[L].faceOpenness(i, axis, dir);
          cnt[base + fi] += 1;
        }
      }
    }
    for (std::size_t k = 0; k < ca.size(); ++k)
      ca[k] = cnt[k] ? ca[k] / cnt[k] : 1.0;
    ops_[L + 1].setOpennessRaw(std::move(ca));
  }

  std::vector<Octree> levels_;
  std::vector<AmrPoisson<Dim, Bits>> ops_;
  std::vector<std::vector<Index>> c2p_;
};

}  // namespace peclet::amr

#endif  // PECLET_AMR_POISSON_HPP
