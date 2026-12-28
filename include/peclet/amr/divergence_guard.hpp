// What AmrFlow::step judges to throw instead of returning a diverged state: the residual of the
// pressure solve and the norm of the velocity (docs/amr_domain_bc.md §4.5). Every decision is taken
// on reduced values, so all ranks throw together.
#ifndef PECLET_AMR_DIVERGENCE_GUARD_HPP
#define PECLET_AMR_DIVERGENCE_GUARD_HPP

#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>

#include "peclet/amr/common.hpp"
#include "peclet/amr/fv_op.hpp"
#include "peclet/amr/momentum.hpp"
#include "peclet/amr/pcg.hpp"
#include "peclet/core/common/view.hpp"

namespace peclet::amr {

/// Folds a sum over the leaves of this rank into the one over all ranks; unset = one rank.
using SumReduce = std::function<double(double)>;

/// Norm of a residual before and after a pressure solve: volume-weighted, or plain under the ghost
/// projection, as in the Krylov solver used.
struct SolveResidual {
  double start = 0.0, end = 0.0;

  /// A solve that raised its residual by more than this has diverged. Healthy solves never raised
  /// it at all (ctests up to 4 ranks, 2500 steps at a steady state); the diverging ones raise it by
  /// 3e4 to 1e16 at the default iteration limit. With a limit of 5 to 10 iterations the rise can
  /// stay below this value, and the run is then stopped where the velocity overflows.
  static constexpr double kMaxGrowth = 1e3;
  /// Residuals below this fraction of |u*|/h are not judged: near a steady state the solve starts
  /// from round-off.
  static constexpr double kFloor = 1e-10;

  /// `velocityOverH()` = |u*|/h in the same norm; asked for only when the residual has grown.
  template <class VelocityOverH>
  bool diverged(VelocityOverH&& velocityOverH) const {
    // Written so that NaN counts as diverged.
    return !(end <= kMaxGrowth * start) && !(end <= kFloor * velocityOverH());
  }

  std::string describe() const {
    if (!std::isfinite(end))
      return "the residual of the pressure solve is not finite";
    char s[128];
    std::snprintf(s, sizeof s, "the pressure solve diverged (norm of the residual %.3e -> %.3e)",
                  start, end);
    return s;
  }
};

/// The residual the V-cycles on `mg` left (x and its ghost tail are current). `res` is scratch.
template <class MGT>
SolveResidual vcycleResidual(MGT& mg, View<double> res, const SumReduce& reduce) {
  const FvOp& op = mg.op(0);
  const View<const double> b(mg.b(0)), invVol(op.invVol), r(res);
  residualFv(op, View<const double>(mg.x(0)), b, res);
  const double bb = dotVol(b, b, invVol, op.n), rr = dotVol(r, r, invVol, op.n);
  return {std::sqrt(reduce ? reduce(bb) : bb), std::sqrt(reduce ? reduce(rr) : rr)};
}

/// Norm of the velocity over the first `n` cells of all ranks: weighted with the cell volumes, or
/// plain if `invVol` is empty. Not finite if any component is not.
inline double velocityNorm(const std::array<View<double>, 3>& velocity, View<const double> invVol,
                           Index n, const SumReduce& reduce) {
  double s = 0.0;
  for (const View<double>& c : velocity) {
    const View<const double> u(c);
    s += invVol.extent(0) > 0 ? dotVol(u, u, invVol, n) : dotPlain(u, u, n);
  }
  return std::sqrt(reduce ? reduce(s) : s);
}

/// `what` happened; the likely cause and the way out depend on the octree and the projection.
[[noreturn]] inline void throwDiverged(const std::string& what, bool distributedOctree,
                                       bool ghostProjection) {
  std::string cause = "Check dt, the solver tolerances and the iteration limits";
  if (distributedOctree) {
    cause =
        "Likely cause: the solid cuts the fluid into several parts, and on a DistributedOctree "
        "(any number of ranks) the pressure solve does not treat each part on its own. Use a "
        "single Octree";
    if (!ghostProjection)
      cause += ", or the ghost projection: set_ghost_projection(True)";
  }
  throw std::runtime_error("amr::AmrFlow::step: " + what + ". " + cause +
                           ". The fields are not usable; start again from set_solid");
}

}  // namespace peclet::amr

#endif  // PECLET_AMR_DIVERGENCE_GUARD_HPP
