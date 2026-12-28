// A solid that cuts the fluid into parts (docs/amr_domain_bc.md §4.5): the pressure of each part
// has its own constant, and every part flows as it does alone. Aperture projection, one rank.
//   plate    a plate along a channel, its sides on cell faces or through cells, plug flow
//   cup      a sealed half-cylinder shell on a wall of a channel, body force or plug flow
//   slabs    a periodic box with two wavy solid slabs, unequal gaps, force along and across them
//   graded    a plate in a box with cells of two sizes; the limit on the iterations is there for
//             the volume weights of the part means
// 200 steps with advection, MG-PCG and plain V-cycles. Each run is compared with two runs in which
// the solid also fills one of the parts, so that the solver sees one part and takes its usual path.
// The mean pressure of each part must be the one it has alone: u does not show a constant that is
// left in p.
//
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <Kokkos_Core.hpp>
#include <limits>
#include <vector>

#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/flow.hpp"
#include "peclet/core/common/types.hpp"
#include "test_util.hpp"

using namespace peclet::core;
using namespace peclet::amr;

namespace {

using BO = BlockOctree<3, 21>;
using Sdf = std::function<double(const Vec<3>&)>;
constexpr int N = 16;

struct Case {
  const char* name;
  std::array<Sdf, 3> solid;  ///< both parts open; only the first; only the second
  bool walls, plug;          ///< walls on ±y; plug flow through ±x
  Vec<3> force;
  bool graded = false;  ///< cells of two sizes
  bool cut = true;      ///< cells partly open: div(uf) then has a remainder in one part alone, too
};

struct Result {
  std::array<std::vector<double>, 4> f;  // u, v, w, p
  std::vector<char> fluid;
  std::vector<double> volume;
  double divFace = 0.0, umax = 0.0;
  int iters = 0;  // largest number of pressure iterations of a step
};

/// N x N x 4 cells of 1/N, or a cube with such cells around the cut plate and in half of the upper
/// part, and cells twice as large elsewhere.
BO mesh(bool graded) {
  if (!graded)
    return BO(IVec<3>{N, N, 4}, 0);
  BO t(IVec<3>{N / 2, N / 2, N / 2}, 1);
  t.refineIf([](BO::Code c, unsigned) {
    const auto b = BO::M::from_code(c).decode();
    const double x = (b[0] + 1.0) / N, y = (b[1] + 1.0) / N;
    return std::fabs(y - 0.45) < 0.25 || (y > 0.7 && x < 0.5);
  });
  t.balance2to1();
  return t;
}

Result run(const Case& c, const Sdf& solid, bool pcg) {
  const BO t = mesh(c.graded);
  AmrFlow<21> f;
  f.init(t, 1.0 / N);
  f.setDensity(1.0);
  f.setViscosity(0.05);
  f.setDt(0.02);
  f.setMomentumTol(1e-12);
  f.setMomentumMG(false);  // nu dt/h^2 = 0.26: plain BiCGStab is much faster
  f.setPressureTol(1e-12);
  f.setPressurePCG(pcg);
  f.setGhostProjection(false);
  f.setBodyForce(c.force[0], c.force[1], c.force[2]);
  if (c.walls)
    for (const int face : {2, 3})
      f.setDomainBc(face, DomainBcType::Wall);
  if (c.plug)
    for (const int face : {0, 1})
      f.setDomainBc(face, DomainBcType::Inflow, Vec<3>{1.0, 0.0, 0.0});
  f.setSolid(solid);
  Result r;
  for (int s = 0; s < 200; ++s) {
    f.step(/*momIters=*/200, /*presIters=*/pcg ? 60 : 10);
    r.iters = std::max(r.iters, f.lastPresIters());
    if (s % 20 == 19 && !(f.divNormFace() < 1e6))
      break;  // diverged
  }
  r.f = {f.velocity(0), f.velocity(1), f.velocity(2), f.pressure()};
  r.divFace = f.divNormFace();
  for (Index i = 0; i < t.numLeaves(); ++i) {
    const auto b = t.bounds(i);
    const double size = 1 << t.level(i);
    Vec<3> x{};
    for (int d = 0; d < 3; ++d)
      x[d] = (static_cast<double>(b[0][d]) + 0.5 * size) / N;
    r.volume.push_back(size * size * size);
    r.fluid.push_back(solid(x) > 0.0);
    for (int d = 0; d < 3; ++d) {
      const double u = std::fabs(r.f[static_cast<std::size_t>(d)][static_cast<std::size_t>(i)]);
      r.umax = u <= r.umax ? r.umax : (std::isfinite(u) ? u : 1e300);
    }
  }
  return r;
}

/// Largest difference between `a` and `b` over the fluid of `b`, in u and in p up to a constant.
std::array<double, 2> difference(const Result& a, const Result& b) {
  double du = 0.0, lo = std::numeric_limits<double>::max(), hi = -lo;
  for (std::size_t i = 0; i < b.fluid.size(); ++i) {
    if (!b.fluid[i])
      continue;
    for (std::size_t d = 0; d < 3; ++d)
      du = std::max(du, std::fabs(a.f[d][i] - b.f[d][i]));
    lo = std::min(lo, a.f[3][i] - b.f[3][i]);
    hi = std::max(hi, a.f[3][i] - b.f[3][i]);
  }
  return {du, hi - lo};
}

/// Mean pressure of `a` over the fluid of `b`.
double meanPressure(const Result& a, const Result& b) {
  double sum = 0.0, volume = 0.0;
  for (std::size_t i = 0; i < b.fluid.size(); ++i)
    if (b.fluid[i]) {
      sum += a.volume[i] * a.f[3][i];
      volume += a.volume[i];
    }
  return sum / volume;
}

void check(const Case& c, bool pcg, int maxIters = 60) {
  const Result both = run(c, c.solid[0], pcg);
  std::printf("[fluid_parts] %-18s %-7s %d its max|u| %.3e div(uf) %.1e", c.name,
              pcg ? "PCG" : "V-cycle", both.iters, both.umax, both.divFace);
  PECLET_AMR_CHECK(both.umax < 5.0);
  PECLET_AMR_CHECK(both.iters <= maxIters);
  if (!(both.umax < 5.0)) {
    std::printf("  DIVERGED\n");
    return;
  }
  double div = 0.0;
  for (const std::size_t part : {1, 2}) {
    const Result alone = run(c, c.solid[part], pcg);
    const auto [du, dp] = difference(both, alone);
    const double p = meanPressure(both, alone), pAlone = meanPressure(alone, alone);
    std::printf(
        " | part %d alone: %d its max|u| %.3e div(uf) %.1e du %.1e dp %.1e, mean p %+.1e (%+.1e)",
        static_cast<int>(part), alone.iters, alone.umax, alone.divFace, du, dp, p, pAlone);
    PECLET_AMR_CHECK(du <= 1e-9 && dp <= 1e-8);
    PECLET_AMR_CHECK(std::fabs(p - pAlone) <= 1e-8);
    div = std::hypot(div, alone.divFace);
  }
  std::printf("\n");
  PECLET_AMR_CHECK(both.divFace <= 1e-9 + (c.cut ? (1.0 + 1e-6) * div : 0.0));
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  const auto r = [](const Vec<3>& x) { return std::hypot(x[0] - 0.5, x[1]); };
  // Its sides are cell faces, so every face is open or closed and div(uf) is the solver residual.
  const std::array<Sdf, 3> plate{
      [](const Vec<3>& x) { return std::fabs(x[1] - 7.5 / N) - 2.5 / N; },
      [](const Vec<3>& x) { return 5.0 / N - x[1]; },
      [](const Vec<3>& x) { return x[1] - 10.0 / N; }};
  const std::array<Sdf, 3> cutPlate{[](const Vec<3>& x) { return std::fabs(x[1] - 0.45) - 0.1; },
                                    [](const Vec<3>& x) { return 0.35 - x[1]; },
                                    [](const Vec<3>& x) { return x[1] - 0.55; }};
  const std::array<Sdf, 3> cup{[r](const Vec<3>& x) { return std::fabs(r(x) - 0.3) - 0.09; },
                               [r](const Vec<3>& x) { return r(x) - 0.39; },
                               [r](const Vec<3>& x) { return 0.21 - r(x); }};
  const auto y = [](const Vec<3>& x) {  // distance from the wavy middle of the first part
    return std::fabs(x[1] - 0.53 - 0.04 * std::sin(6.283185307179586 * x[0]));
  };
  const std::array<Sdf, 3> slabs{[y](const Vec<3>& x) { return std::fabs(y(x) - 0.23) - 0.1; },
                                 [y](const Vec<3>& x) { return 0.13 - y(x); },
                                 [y](const Vec<3>& x) { return y(x) - 0.33; }};
  check({"plate, plug flow", plate, true, true, {}, false, false}, true);
  check({"cup, plug flow", cup, true, true, {}}, true);
  check({"cut plate, plug", cutPlate, true, true, {}}, true);
  for (const bool pcg : {true, false}) {
    check({"slabs, body force", slabs, false, false, {1.0, 0.5, 0.0}}, pcg);
    check({"cup, body force", cup, true, false, {1.0, 0.0, 0.0}}, pcg);
  }
  // 16 iterations; 21 when the part means are taken over cells instead of volumes.
  check({"graded, body force", cutPlate, true, false, {1.0, 0.5, 0.0}, true}, true, 18);
  Kokkos::finalize();
  PECLET_AMR_RETURN_TEST_RESULT();
}
