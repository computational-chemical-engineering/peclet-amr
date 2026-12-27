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
#include <vector>

#include "peclet/amr/common.hpp"
#include "peclet/amr/cut_cell.hpp"
#include "peclet/amr/domain_ghosts.hpp"
#include "peclet/amr/face_geom.hpp"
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
    std::vector<int> part(static_cast<std::size_t>(n), -1);
    std::vector<Index> stack;
    for (Index s = 0; s < n; ++s) {
      if (part[static_cast<std::size_t>(s)] >= 0 || !isFluid(s))
        continue;
      const auto id = static_cast<int>(area_.size());
      std::array<double, 6> area{};
      part[static_cast<std::size_t>(s)] = id;
      stack.assign(1, s);
      while (!stack.empty()) {
        const Index i = stack.back();
        stack.pop_back();
        ap.forEachFaceFull(i, [&](Index j, int, int, double a, double, double alpha) {
          if (alpha <= 0.0)
            return;
          if (const int f = ap.domainFaceOf(j); f >= 0) {
            if (isFluid(i))
              area[static_cast<std::size_t>(f)] += alpha * a;
          } else if (part[static_cast<std::size_t>(j)] < 0) {
            part[static_cast<std::size_t>(j)] = id;
            stack.push_back(j);
          }
        });
      }
      area_.push_back(area);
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
  static std::string number(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.6g", v);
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

}  // namespace peclet::amr

#endif  // PECLET_AMR_DOMAIN_FILL_HPP
