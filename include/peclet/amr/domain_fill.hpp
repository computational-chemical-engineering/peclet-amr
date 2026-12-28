// What the collocated flow does with its domain ghost slots (docs/amr_domain_bc.md §4.1, §4.2): the
// ghost fills, and the fold of the momentum operator's ghost columns into its diagonal and
// right-hand side (host build, surface kernels on the device), and the check that the prescribed
// normal velocities balance.
#ifndef PECLET_AMR_DOMAIN_FILL_HPP
#define PECLET_AMR_DOMAIN_FILL_HPP

#include <array>
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "peclet/amr/common.hpp"
#include "peclet/amr/cut_cell.hpp"
#include "peclet/amr/domain_ghosts.hpp"
#include "peclet/amr/face_geom.hpp"
#include "peclet/amr/fluid_parts.hpp"
#include "peclet/amr/momentum.hpp"
#include "peclet/amr/poisson.hpp"
#include "peclet/core/common/view.hpp"

namespace peclet::amr {

/// Which fill rule a cell scalar takes in its domain ghosts.
enum class ScalarFill {
  None,       ///< not filled: Krylov scratch, whose operator has no ghost column
  Pressure,   ///< p: the wall-pressure rule
  Increment,  ///< φ: copied at every closed face
};

/// Fill records of the domain ghosts [first, first + n): f(g) = s·f(cell) + c for a velocity
/// component; the mirror cell's value for φ and, but for `inner`, for p.
struct DomainFill {
  Index first = 0, n = 0;
  View<Index> cell;   ///< the mirrored leaf
  View<Index> inner;  ///< the leaf p is extrapolated from under the linear rule; −1 = copy
  std::array<View<double>, 3> s, c;
};

inline void fillDomainVelocity(const DomainFill& d, View<double> u0, View<double> u1,
                               View<double> u2) {
  const Index g0 = d.first;
  auto cell = d.cell;
  auto s0 = d.s[0], s1 = d.s[1], s2 = d.s[2], c0 = d.c[0], c1 = d.c[1], c2 = d.c[2];
  Kokkos::parallel_for(
      "amr::domain_fill_velocity", d.n, KOKKOS_LAMBDA(const Index q) {
        const Index m = cell(q);
        u0(g0 + q) = s0(q) * u0(m) + c0(q);
        u1(g0 + q) = s1(q) * u1(m) + c1(q);
        u2(g0 + q) = s2(q) * u2(m) + c2(q);
      });
}

/// `linear` extrapolates p through the last two cells: the face value ½(p_m + p_g) is then
/// 1.5·p_m − 0.5·p_inner.
inline void fillDomainScalar(const DomainFill& d, View<double> f, bool linear) {
  const Index g0 = d.first;
  auto cell = d.cell, inner = d.inner;
  Kokkos::parallel_for(
      "amr::domain_fill_scalar", d.n, KOKKOS_LAMBDA(const Index q) {
        const double fm = f(cell(q));
        const Index in = inner(q);
        f(g0 + q) = (linear && in >= 0) ? 2.0 * fm - f(in) : fm;
      });
}

/// The ghost columns of the momentum rows at the boundary, as two CSRs over the same rows: the
/// static viscous coefficients, and the first-order-upwind entries of the face geometry, whose
/// coefficients change every step (`advIn` keeps them between the fold and the right-hand side).
struct DomainFold {
  Index n = 0;      ///< boundary rows
  Index first = 0;  ///< first domain ghost slot
  View<Index> row;  ///< leaf of each boundary row
  View<Index> viscStart, viscSlot, advStart, advFace, advSlot;
  View<double> viscCoef, advIn;
};

/// Fold the inflow entries of the upwind operator (just built) into its diagonal. An entry is
/// non-zero only where fluid enters through a domain face, an inflow face, whose fill has the same
/// s for the three components: one diagonal serves all three.
inline void foldDomainAdvection(const DomainFold& d, const DomainFill& fill, View<double> advDiag,
                                View<double> advCoef) {
  const Index g0 = d.first;
  auto row = d.row, st = d.advStart, face = d.advFace, slot = d.advSlot;
  auto in = d.advIn;
  auto s = fill.s[0];
  Kokkos::parallel_for(
      "amr::domain_fold_adv", d.n, KOKKOS_LAMBDA(const Index r) {
        double acc = 0.0;
        for (Index e = st(r); e < st(r + 1); ++e) {
          const double w = advCoef(face(e));
          in(e) = w;
          acc += s(slot(e) - g0) * w;
          advCoef(face(e)) = 0.0;
        }
        advDiag(row(r)) += acc;
      });
}

/// b −= Σ a_g·c over the folded columns of component `comp`; the upwind part only if `advection`.
inline void foldDomainRhs(const DomainFold& d, const DomainFill& fill, int comp, bool advection,
                          View<double> b) {
  const Index g0 = d.first;
  auto row = d.row, vs = d.viscStart, vg = d.viscSlot, as = d.advStart, ag = d.advSlot;
  auto vc = d.viscCoef, in = d.advIn;
  auto c = fill.c[static_cast<std::size_t>(comp)];
  Kokkos::parallel_for(
      "amr::domain_fold_rhs", d.n, KOKKOS_LAMBDA(const Index r) {
        double acc = 0.0;
        for (Index e = vs(r); e < vs(r + 1); ++e)
          acc += vc(e) * c(vg(e) - g0);
        if (advection)
          for (Index e = as(r); e < as(r + 1); ++e)
            acc += in(e)*c(ag(e) - g0);
        b(row(r)) -= acc;
      });
}

/// The s of f(g) = s·f(cell) + c: −1 where the face holds the component's value (wall, inflow, and
/// the normal component at a slip face), +1 for the tangential components at a slip face.
inline double domainFillSign(DomainBcType type, int face, int comp) {
  return type == DomainBcType::Slip && comp != face / 2 ? 1.0 : -1.0;
}

/// The velocity constants c = 2·u_b of every slot (0 but at an inflow face); re-uploaded when a
/// prescribed velocity changes.
template <unsigned Bits>
void uploadDomainVelocity(DomainFill& d, const DomainGhosts<Bits>& ghosts,
                          const DomainConditions& bc) {
  for (int comp = 0; comp < 3; ++comp) {
    std::vector<double> c;
    for (const auto& g : ghosts.slots()) {
      const auto f = static_cast<std::size_t>(g.mirror.face);
      c.push_back(bc.type[f] == DomainBcType::Inflow ? 2.0 * bc.velocity[f][comp] : 0.0);
    }
    d.c[static_cast<std::size_t>(comp)] = toDevice(c, "dom_c");
  }
}

/// The fill records. `usable(i)` says whether leaf `i` carries a pressure of its own (fluid and not
/// decoupled); where the cell one step inward does not, or is of another level, p is copied. A slip
/// face is a symmetry plane, so p is always its mirror image there.
template <unsigned Bits, class UsableFn>
DomainFill buildDomainFill(const DomainGhosts<Bits>& ghosts, const DomainConditions& bc,
                           Index first, UsableFn&& usable) {
  DomainFill d;
  d.first = first;
  d.n = ghosts.size();
  std::vector<Index> cell, inner;
  std::array<std::vector<double>, 3> s;
  for (const auto& g : ghosts.slots()) {
    const DomainBcType type = bc.type[static_cast<std::size_t>(g.mirror.face)];
    cell.push_back(g.mirror.cell);
    inner.push_back(g.inner >= 0 && type != DomainBcType::Slip && usable(g.inner) ? g.inner
                                                                                  : Index(-1));
    for (int comp = 0; comp < 3; ++comp)
      s[static_cast<std::size_t>(comp)].push_back(domainFillSign(type, g.mirror.face, comp));
  }
  d.cell = toDevice(cell, "dom_cell");
  d.inner = toDevice(inner, "dom_inner");
  for (std::size_t comp = 0; comp < 3; ++comp)
    d.s[comp] = toDevice(s[comp], "dom_s");
  uploadDomainVelocity(d, ghosts, bc);
  return d;
}

/// The assembled momentum operator without its ghost columns: `A` keeps the leaf columns, `diag[c]`
/// is its diagonal with component c's ghosts folded in (`diag += s·a_g`), and the dropped columns
/// are kept per row for the right-hand side.
template <unsigned Bits>
struct FoldedMomentum {
  typename AmrCutCell<Bits>::Assembled A;
  std::array<std::vector<double>, 3> diag;
  std::vector<std::vector<std::pair<Index, double>>> ghostCols;  ///< per leaf: (ghost slot, a_g)
};

template <unsigned Bits>
FoldedMomentum<Bits> foldDomainMomentum(const typename AmrCutCell<Bits>::Assembled& A,
                                        const DomainGhosts<Bits>& ghosts,
                                        const DomainConditions& bc, Index first) {
  FoldedMomentum<Bits> out;
  const std::size_t n = A.diag.size();
  out.diag = {A.diag, A.diag, A.diag};
  out.ghostCols.resize(n);
  out.A.diag = A.diag;
  out.A.start.assign(1, 0);
  for (std::size_t i = 0; i < n; ++i) {
    for (auto k = static_cast<std::size_t>(A.start[i]);
         k < static_cast<std::size_t>(A.start[i + 1]); ++k) {
      if (A.nbr[k] < first) {
        out.A.nbr.push_back(A.nbr[k]);
        out.A.coef.push_back(A.coef[k]);
        continue;
      }
      const int face = ghosts.slots()[static_cast<std::size_t>(A.nbr[k] - first)].mirror.face;
      for (int c = 0; c < 3; ++c)
        out.diag[static_cast<std::size_t>(c)][i] +=
            domainFillSign(bc.type[static_cast<std::size_t>(face)], face, c) * A.coef[k];
      out.ghostCols[i].emplace_back(A.nbr[k], A.coef[k]);
    }
    out.A.start.push_back(static_cast<Index>(out.A.nbr.size()));
  }
  return out;
}

/// The boundary rows of `foldDomainAdvection` / `foldDomainRhs`: every leaf with a ghost neighbour
/// in the face geometry `geom` (upwind entries) or in `ghostCols` (viscous ones).
inline DomainFold buildDomainFold(
    const std::vector<std::vector<std::pair<Index, double>>>& ghostCols, const FaceGeom& geom,
    Index first) {
  const std::vector<Index> start = toVector(geom.start), nbr = toVector(geom.nbr);
  std::vector<Index> row, vs(1, 0), vg, as(1, 0), af, ag;
  std::vector<double> vc;
  for (std::size_t i = 0; i < ghostCols.size(); ++i) {
    const std::size_t before = af.size();
    for (Index k = start[i]; k < start[i + 1]; ++k)
      if (nbr[static_cast<std::size_t>(k)] >= first) {
        af.push_back(k);
        ag.push_back(nbr[static_cast<std::size_t>(k)]);
      }
    if (af.size() == before && ghostCols[i].empty())
      continue;
    for (const auto& [slot, a] : ghostCols[i]) {
      vg.push_back(slot);
      vc.push_back(a);
    }
    row.push_back(static_cast<Index>(i));
    vs.push_back(static_cast<Index>(vg.size()));
    as.push_back(static_cast<Index>(af.size()));
  }
  DomainFold d;
  d.n = static_cast<Index>(row.size());
  d.first = first;
  d.row = toDevice(row, "domf_row");
  d.viscStart = toDevice(vs, "domf_vstart");
  d.viscSlot = toDevice(vg, "domf_vslot");
  d.viscCoef = toDevice(vc, "domf_vcoef");
  d.advStart = toDevice(as, "domf_astart");
  d.advFace = toDevice(af, "domf_aface");
  d.advSlot = toDevice(ag, "domf_aslot");
  d.advIn = View<double>("domf_ain", af.size());
  return d;
}

/// The prescribed volume flux into each connected part of the fluid (docs/amr_domain_bc.md §4.5).
/// With every face closed each part must balance by itself, or its pressure equation has no
/// solution.
class DomainInflow {
 public:
  /// Collect the open area of the inflow faces per part, parts being joined through faces of
  /// openness > 0. `isFluid(i)` selects the cells whose divergence the projection constrains.
  template <unsigned Bits, class FluidFn>
  void build(const AmrPoisson<3, Bits>& ap, const DomainConditions& bc, FluidFn&& isFluid) {
    area_.clear();
    bool any = false;
    for (const DomainBcType t : bc.type)
      any = any || t == DomainBcType::Inflow;
    if (!any)
      return;
    const Index n = ap.numLeaves();
    const FluidParts parts = labelFluidParts(ap, isFluid);
    area_.resize(static_cast<std::size_t>(parts.count));
    for (Index i = 0; i < n; ++i) {
      if (!isFluid(i))
        continue;
      auto& area = area_[static_cast<std::size_t>(parts.label[static_cast<std::size_t>(i)])];
      ap.forEachFaceFull(i, [&](Index j, int, int, double a, double, double alpha) {
        if (const int f = ap.domainFaceOf(j); f >= 0 && alpha > 0.0)
          area[static_cast<std::size_t>(f)] += alpha * a;
      });
    }
  }

  /// @throws std::runtime_error if the prescribed flux into some part is not zero to 1e-10 of the
  /// sum of the magnitudes, naming the faces and their fluxes.
  void requireBalance(const DomainConditions& bc) const {
    double scale = 0.0, total = 0.0;
    std::array<double, 6> all{};
    std::vector<double> net(area_.size(), 0.0);
    std::vector<std::array<double, 6>> flux(area_.size());
    for (std::size_t k = 0; k < area_.size(); ++k)
      for (std::size_t f = 0; f < 6; ++f) {
        if (bc.type[f] != DomainBcType::Inflow)
          continue;
        const double q =
            area_[k][f] * bc.velocity[f][static_cast<int>(f / 2)] * (f % 2 ? -1.0 : 1.0);
        flux[k][f] = q;
        all[f] += q;
        net[k] += q;
        total += q;
        scale += std::fabs(q);
      }
    if (std::fabs(total) > 1e-10 * scale)
      throw std::runtime_error(
          "amr domain BC: the prescribed velocities do not balance and no face "
          "is open; volume flux into the box" +
          list(all) + ", net " + number(total));
    for (std::size_t k = 0; k < area_.size(); ++k)
      if (std::fabs(net[k]) > 1e-10 * scale)
        throw std::runtime_error(
            "amr domain BC: sealed inlet pocket; the solid cuts off a part of "
            "the fluid with volume flux" +
            list(flux[k]) + ", net " + number(net[k]));
  }

 private:
  /// All 17 digits: the user balances the velocities with these fluxes, to 1e-10.
  static std::string number(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
  }
  static std::string list(const std::array<double, 6>& q) {
    std::string s;
    for (int f = 0; f < 6; ++f)
      if (q[static_cast<std::size_t>(f)] != 0.0)
        s += " '" + domainFaceName(f) + "' " + number(q[static_cast<std::size_t>(f)]);
    return s;
  }
  std::vector<std::array<double, 6>> area_;  // open inflow area per part and face
};

/// The domain faces of one flow: the conditions asked for, the ghost slots behind the closed faces,
/// and what the step does with them. While every face is periodic (`active()` is false) the calls
/// of the step do nothing.
template <unsigned Bits>
class DomainBoundary {
 public:
  using Assembled = typename AmrCutCell<Bits>::Assembled;

  // ---- conditions ------------------------------------------------------------------------------
  const DomainConditions& conditions() const { return bc_; }
  /// Set the condition of `face`. `built` says that the operators exist: the type is folded into
  /// them, so then only the velocity may change.
  /// @throws std::runtime_error if it would change a type with `built`.
  void setCondition(int face, DomainBcType type, const Vec<3>& velocity, bool built) {
    const auto f = static_cast<std::size_t>(face);
    if (built && bc_.type[f] != type)
      throw std::runtime_error("amr domain BC: face '" + domainFaceName(face) +
                               "' cannot change its type after set_solid; only its velocity can");
    bc_.type[f] = type;
    bc_.velocity[f] = velocity;
    stale_ = true;
  }
  /// The pressure rule at wall and inflow faces, "linear" or "copy" (AmrFlow::setWallPressure).
  /// @throws std::runtime_error on any other string.
  void setWallPressure(const std::string& rule) {
    if (rule != "linear" && rule != "copy")
      throw std::runtime_error("amr::AmrFlow::setWallPressure: expected 'linear' or 'copy'");
    linearPressure_ = rule == "linear";
  }
  /// Refuse what closed faces do not support (docs/amr_domain_bc.md §4.9).
  void requireSupport(bool distributed, bool staircaseMG) const {
    bc_.requirePairs();
    if (distributed)
      throw std::runtime_error("amr domain BC: face " + bc_.firstClosedFace() +
                               " is not periodic; a Flow on a DistributedOctree is periodic only");
    if (staircaseMG)
      throw std::runtime_error(
          "amr domain BC: face " + bc_.firstClosedFace() +
          " is not periodic; the staircase velocity multigrid is periodic only");
  }

  // ---- setup, in call order --------------------------------------------------------------------
  /// Whether some domain face is closed and its ghosts are registered.
  bool active() const { return ghosts_.active(); }
  /// Number of ghost slots.
  Index size() const { return ghosts_.size(); }

  /// Register the ghosts, if a face is closed, and point both geometry builders at them. The
  /// operators see a closed face as an ordinary face towards a ghost slot; only the pressure
  /// multigrid, which has no ghosts, gets the face types (`DomainConditions::pressureFaces`).
  void install(const BlockOctree<3, Bits>& t, AmrCutCell<Bits>& mom, AmrPoisson<3, Bits>& pres) {
    ghosts_.clear();
    if (bc_.allPeriodic())
      return;
    ghosts_.build(t, bc_);
    std::vector<std::array<long, 3>> lo;
    std::vector<unsigned> lv;
    std::vector<DomainMirror> mirror;
    ghosts_.metadata(lo, lv, mirror);
    auto resolve = [g = &ghosts_](const std::array<long, 3>& p) { return g->resolve(p); };
    mom.setResolver(resolve);
    mom.setGhosts(lo, lv, mirror);
    pres.setResolver(resolve);
    pres.setGhosts(std::move(lo), std::move(lv), std::move(mirror));
  }

  /// The momentum operator without its ghost columns; what they contribute is kept here
  /// (`diagonal`, `foldRhs`). `A` itself when no face is closed.
  Assembled foldMomentum(Assembled A) {
    if (!active())
      return A;
    auto folded = foldDomainMomentum<Bits>(A, ghosts_, bc_, static_cast<Index>(A.diag.size()));
    diagHost_ = std::move(folded.diag);
    ghostCols_ = std::move(folded.ghostCols);
    for (std::size_t c = 0; c < 3; ++c)
      diag_[c] = toDevice(diagHost_[c], "mo_diag_c");
    return std::move(folded.A);
  }
  /// The folded momentum diagonal of component `c`.
  const std::vector<double>& diagonal(std::size_t c) const { return diagHost_[c]; }
  /// The first component with the same diagonal, for each component: a slip face holds one
  /// component and not the others. All 0 when no face is closed.
  std::array<std::size_t, 3> sameDiagonal() const {
    std::array<std::size_t, 3> first{};
    for (std::size_t c = 0; active() && c < 3; ++c)
      while (first[c] < c && diagHost_[first[c]] != diagHost_[c])
        ++first[c];
    return first;
  }

  /// Give the ghost entries of a per-cell flag the value of their mirror cells.
  void mirrorFlags(std::vector<char>& flag) const {
    const std::size_t first = flag.size() - ghosts_.slots().size();
    for (std::size_t g = 0; g < ghosts_.slots().size(); ++g)
      flag[first + g] = flag[static_cast<std::size_t>(ghosts_.slots()[g].mirror.cell)];
  }

  /// The fills, the folds and the flux balance, once every operator is built. `pocket` flags the
  /// cells the ghost projection decouples (may be empty).
  /// @throws std::runtime_error if the prescribed velocities do not balance.
  void finish(const AmrCutCell<Bits>& mom, const AmrPoisson<3, Bits>& pres, const FaceGeom& geom,
              const std::vector<char>& pocket) {
    if (!active())
      return;
    const Index n = mom.numLeaves();
    fill_ = buildDomainFill(ghosts_, bc_, n, [&](Index i) {
      return mom.isFluid(i) && !(!pocket.empty() && pocket[static_cast<std::size_t>(i)]);
    });
    fold_ = buildDomainFold(ghostCols_, geom, n);
    ghostCols_ = {};
    inflow_.build(pres, bc_, [&](Index i) { return mom.isFluid(i); });
    inflow_.requireBalance(bc_);
    stale_ = false;
  }

  // ---- step ------------------------------------------------------------------------------------
  /// Take over prescribed velocities changed since the last step.
  /// @throws std::runtime_error if they do not balance.
  void refresh() {
    if (!stale_ || !active())
      return;
    inflow_.requireBalance(bc_);
    uploadDomainVelocity(fill_, ghosts_, bc_);
    stale_ = false;
  }
  void fillVelocity(const std::array<View<double>, 3>& u) const {
    if (active())
      fillDomainVelocity(fill_, u[0], u[1], u[2]);
  }
  void fillScalar(View<double> v, ScalarFill rule) const {
    if (active() && rule != ScalarFill::None)
      fillDomainScalar(fill_, v, linearPressure_ && rule == ScalarFill::Pressure);
  }
  /// `foldDomainAdvection` on the upwind operator just built.
  void foldAdvection(View<double> advDiag, View<double> advCoef) const {
    if (active())
      foldDomainAdvection(fold_, fill_, advDiag, advCoef);
  }
  /// `foldDomainRhs` for component `c`.
  void foldRhs(int c, bool advection, View<double> b) const {
    if (active())
      foldDomainRhs(fold_, fill_, c, advection, b);
  }
  /// `op` with the diagonal of component `c`.
  MomentumOp componentOperator(MomentumOp op, int c) const {
    if (active())
      op.diag = diag_[static_cast<std::size_t>(c)];
    return op;
  }

 private:
  DomainConditions bc_;               // what setCondition asked for
  bool stale_ = false;                // a prescribed velocity changed since the last step
  bool linearPressure_ = true;        // setWallPressure
  DomainGhosts<Bits> ghosts_;         // the ghost slots (host registry)
  DomainFill fill_;                   // their values
  DomainFold fold_;                   // the ghost columns taken out of the momentum operator
  DomainInflow inflow_;               // the flux balance of the prescribed velocities
  std::array<View<double>, 3> diag_;  // momentum diagonal per component, ghosts folded in
  std::array<std::vector<double>, 3> diagHost_;
  std::vector<std::vector<std::pair<Index, double>>> ghostCols_;  // between foldMomentum and finish
};

}  // namespace peclet::amr

#endif  // PECLET_AMR_DOMAIN_FILL_HPP
