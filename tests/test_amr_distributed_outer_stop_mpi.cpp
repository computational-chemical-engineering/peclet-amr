// The Picard outer loop of AmrFlow::step (setOuterIterations(n > 1, tol)) must stop at the same
// iteration on every rank. The stop test compares max |u^k - u^(k-1)| with `tol`; until 2026-12-28
// it used the maximum of the rank's own cells, so ranks could leave the loop at different
// iterations and then wait for each other in different collectives (one in the pressure solve, one
// in the momentum halo exchange). That failure is a HANG, hence the ctest TIMEOUT on this test.
//
// The case makes the ranks disagree on purpose: a small vortex blob inside the block of one rank,
// so the iterates of the other ranks change by far less. The test first MEASURES the local maxima
// (runs with tol = 0 and n = k outer iterations; presIters = 0 keeps the pressure correction zero,
// so velocity() is the predictor iterate itself), then puts the tolerance between the smallest and
// the largest of them, and asserts that a rank-local stop test would indeed have split the ranks.
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <vector>

#include "peclet/amr/distributed_octree.hpp"
#include "peclet/amr/flow.hpp"
#include "peclet/core/common/types.hpp"
#include "test_util.hpp"

using namespace peclet::core;
using namespace peclet::amr;

namespace {

constexpr unsigned kBits = 21;
using DO = DistributedOctree<3, kBits>;
using Velocity = std::array<std::vector<double>, 3>;

constexpr int kN = 16;  // uniform kN^3 periodic unit box
constexpr double kH0 = 1.0 / kN;
constexpr int kMaxOuter = 8;

/// Swirl about the z axis through (1/4, 1/4, 1/4), Gaussian in all directions.
void seedBlob(AmrFlow<kBits>& f) {
  const std::vector<double> x = f.slotCenters();
  const auto n = static_cast<std::size_t>(f.numLeaves());
  Velocity u{std::vector<double>(n), std::vector<double>(n), std::vector<double>(n, 0.0)};
  for (std::size_t i = 0; i < n; ++i) {
    const double dx = x[3 * i] - 0.25, dy = x[3 * i + 1] - 0.25, dz = x[3 * i + 2] - 0.25;
    const double g = std::exp(-(dx * dx + dy * dy + dz * dz) / (0.1 * 0.1));
    u[0][i] = -10.0 * dy * g;
    u[1][i] = 10.0 * dx * g;
  }
  for (int c = 0; c < 3; ++c)
    f.setVelocity(c, u[static_cast<std::size_t>(c)]);
}

/// One step from the blob, on a solver that `init` attaches to its octree.
template <class Init>
Velocity oneStep(Init&& init, int outer, double tol, int presIters, int& iters) {
  AmrFlow<kBits> f;
  init(f);
  f.setDensity(1.0);
  f.setViscosity(0.01);
  f.setDt(0.05);
  f.setGhostProjection(false);
  f.setMomentumTol(1e-13);
  f.setOuterIterations(outer, tol);
  f.setSolid([](const Vec<3>&) { return 1e3; });  // all fluid
  seedBlob(f);
  f.step(200, presIters);
  iters = f.lastOuterIters();
  return {f.velocity(0), f.velocity(1), f.velocity(2)};
}

double maxDiff(const Velocity& a, const Velocity& b) {
  double d = 0.0;
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t i = 0; i < a[c].size(); ++i)
      d = std::max(d, std::fabs(a[c][i] - b[c][i]));
  return d;
}

double reduced(double v, MPI_Op op) {
  double g = 0.0;
  MPI_Allreduce(&v, &g, 1, MPI_DOUBLE, op, MPI_COMM_WORLD);
  return g;
}

/// The iteration at which a maximum d[k] = max|u^k - u^(k-1)|, k = 2.., ends the loop.
int stopIteration(const std::vector<double>& d, double tol) {
  for (int k = 2; k < kMaxOuter; ++k)
    if (d[static_cast<std::size_t>(k)] < tol)
      return k;
  return kMaxOuter;
}

void run() {
  int size = 1, rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  AmrGeometry<3> geo;
  geo.setIsotropic(kH0);
  const std::array<bool, 3> periodic{true, true, true};
  DO world, self;
  world.init(IVec<3>{kN, kN, kN}, 0, geo, periodic, MPI_COMM_WORLD);
  self.init(IVec<3>{kN, kN, kN}, 0, geo, periodic, MPI_COMM_SELF);
  const auto onWorld = [&](AmrFlow<kBits>& f) { f.initMpi(world); };
  const auto onSelf = [&](AmrFlow<kBits>& f) { f.init(self.local(), kH0, Vec<3>{0.0, 0.0, 0.0}); };

  int iters = 0;
  std::vector<double> local(kMaxOuter, 0.0), global(kMaxOuter, 0.0);
  Velocity prev = oneStep(onWorld, 1, 0.0, 0, iters);
  for (int k = 2; k < kMaxOuter; ++k) {
    const Velocity cur = oneStep(onWorld, k, 0.0, 0, iters);
    PECLET_AMR_CHECK_EQ(iters, k);  // tol = 0 never stops early
    const auto kk = static_cast<std::size_t>(k);
    local[kk] = maxDiff(cur, prev);
    global[kk] = reduced(local[kk], MPI_MAX);
    prev = cur;
  }
  // Between the ranks' maxima of the second iterate (at most two decades below the largest, to stop
  // within kMaxOuter); on one rank between those of iterates 2 and 3.
  const double low = size > 1 ? reduced(local[2], MPI_MIN) : global[3];
  const double tol = std::max(std::sqrt(low * global[2]), 1e-2 * global[2]);
  const int expected = stopIteration(global, tol);
  const int alone = stopIteration(local, tol);  // what a rank-local stop test would do
  const int aloneMin = static_cast<int>(reduced(alone, MPI_MIN));
  const int aloneMax = static_cast<int>(reduced(alone, MPI_MAX));
  PECLET_AMR_CHECK(expected > 2 && expected < kMaxOuter);
  if (size > 1)
    PECLET_AMR_CHECK(aloneMin < aloneMax);  // non-vacuity

  int itSelf = 0, itWorld = 0;
  oneStep(onSelf, kMaxOuter, tol, 60, itSelf);
  const double smallest = reduced(local[2], MPI_MIN);
  if (rank == 0) {
    std::printf(
        "[outer-stop] np=%d |du| of iterate 2: %.3e (largest rank) %.3e (smallest), tol %.3e;"
        " stop at %d, alone the ranks would stop at %d..%d\n",
        size, global[2], smallest, tol, expected, aloneMin, aloneMax);
    std::fflush(stdout);
  }
  oneStep(onWorld, kMaxOuter, tol, 60, itWorld);  // hangs when the ranks disagree
  PECLET_AMR_CHECK_EQ(itSelf, expected);
  PECLET_AMR_CHECK_EQ(itWorld, expected);  // on every rank
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  run();
  Kokkos::finalize();
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int fails = peclet::amr::test::g_failures, total = 0;
  MPI_Allreduce(&fails, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Finalize();
  if (rank == 0 && total == 0)
    std::printf("OK\n");
  return total == 0 ? 0 : 1;
}
