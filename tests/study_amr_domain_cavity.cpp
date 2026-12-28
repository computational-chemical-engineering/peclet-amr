// Lid-driven cavity at Re = 100 with the downstream lid corner refined (docs/amr_domain_bc.md WO3):
// 32 root cells per side, the corner x > 3/4, y > 3/4 one level finer, against the uniform 64-cell
// run. The 32-cell uniform run is printed beside it. Periodic along z, four root cells across.
// Each leaf is compared with the mean of the fine cells it covers.
//
// Checked: every run reaches a steady state with a divergence-free face field. The differences are
// a report, not a gate. Not a ctest: it takes about four minutes on one core.
//
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <vector>

#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/flow.hpp"
#include "peclet/core/common/types.hpp"
#include "test_util.hpp"

using namespace peclet::core;
using namespace peclet::amr;

namespace {

using BO = BlockOctree<3, 21>;
using Flow = AmrFlow<21>;

struct Run {
  BO tree;
  std::array<std::vector<double>, 2> u;
};

Run cavity(const char* name, int N, bool corner) {
  BO t(IVec<3>{N, N, 4}, corner ? 1 : 0);
  if (corner) {
    const auto n = static_cast<unsigned>(2 * N);
    t.refineIf([n](BO::Code c, unsigned) {
      const auto b = BO::M::from_code(c).decode();
      return b[0] >= 3 * n / 4 && b[1] >= 3 * n / 4;
    });
    t.balance2to1();
  }
  const double h = 1.0 / (corner ? 2 * N : N);  // the finest cell
  Flow f;
  f.init(t, h);
  f.setDensity(1.0);
  f.setViscosity(0.01);
  f.setDt(1.0 / 64);
  f.setMomentumTol(1e-10);
  f.setPressureTol(1e-10);
  for (int k = 0; k < 4; ++k)
    f.setDomainBc(k, DomainBcType::Wall);
  f.setDomainBc(3, DomainBcType::Inflow, Vec<3>{1.0, 0.0, 0.0});  // the lid, +y
  f.setSolid([](const Vec<3>&) { return 1e3; });
  std::array<std::vector<double>, 2> u{f.velocity(0), f.velocity(1)};
  int steps = 0;
  double change = 1e300;
  while (steps < 6000 && change > 1e-7) {
    f.step(400, 200);
    ++steps;
    const std::array<std::vector<double>, 2> next{f.velocity(0), f.velocity(1)};
    change = 0.0;
    for (std::size_t c = 0; c < 2; ++c)
      for (std::size_t i = 0; i < next[c].size(); ++i)
        change = std::max(change, std::fabs(next[c][i] - u[c][i]));
    u = next;
  }
  const double div = f.divNormFace();
  std::printf("[cavity] %-10s leaves %-6lld steps %-5d change %.2e  div(uf) %.2e\n", name,
              static_cast<long long>(t.numLeaves()), steps, change, div);
  PECLET_AMR_CHECK(change <= 1e-7);
  PECLET_AMR_CHECK(div <= 1e-9);
  return Run{t, u};
}

/// L2 and max difference of (u, v) from the fine run, inside and outside the refined corner.
void compare(const char* name, const Run& r, double h, const Run& fine) {
  std::array<double, 2> sum{}, vol{}, big{};
  for (Index i = 0; i < r.tree.numLeaves(); ++i) {
    const auto lo = r.tree.bounds(i)[0];
    const long s = 1L << r.tree.level(i);
    // This leaf's extent in cells of the fine run (h = 1/64).
    const long w = std::lround(static_cast<double>(s) * h * 64);
    const long x0 = std::lround(static_cast<double>(lo[0]) * h * 64);
    const long y0 = std::lround(static_cast<double>(lo[1]) * h * 64);
    std::array<double, 2> ref{};
    for (long a = 0; a < w; ++a)
      for (long b = 0; b < w; ++b) {
        const auto m = static_cast<std::size_t>(
            fine.tree.find({static_cast<BO::Coord>(x0 + a), static_cast<BO::Coord>(y0 + b), 0}));
        for (std::size_t c = 0; c < 2; ++c)
          ref[c] += fine.u[c][m] / static_cast<double>(w * w);
      }
    const std::size_t where = (x0 >= 48 && y0 >= 48) ? 0 : 1;
    const double v = static_cast<double>(s) * s * s;
    for (std::size_t c = 0; c < 2; ++c) {
      const double d = r.u[c][static_cast<std::size_t>(i)] - ref[c];
      sum[where] += v * d * d;
      big[where] = std::max(big[where], std::fabs(d));
    }
    vol[where] += v;
  }
  std::printf(
      "[cavity] %-10s against uniform 64, (u, v) / U: corner L2 %.3e max %.3e; rest L2 %.3e max "
      "%.3e\n",
      name, std::sqrt(sum[0] / vol[0]), big[0], std::sqrt(sum[1] / vol[1]), big[1]);
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    const Run fine = cavity("uniform 64", 64, false);
    const Run coarse = cavity("uniform 32", 32, false);
    const Run corner = cavity("corner", 32, true);
    compare("corner", corner, 1.0 / 64, fine);
    compare("uniform 32", coarse, 1.0 / 32, fine);
  }
  Kokkos::finalize();
  PECLET_AMR_RETURN_TEST_RESULT();
}
