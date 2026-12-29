// A diverged step must throw, on every rank alike (AmrFlow::step). Until 2026-12-29 it returned
// normally, and the run went on with velocities of 1e13 and then NaN.
//   two parts   two wavy slabs in a periodic box cut the fluid into two parts. On a
//               DistributedOctree the aperture projection still removes one pressure constant for
//               both (docs/amr_domain_bc.md §4.5), and the pressure solve diverges, at np = 1 too
//   one NaN     a velocity that is not finite in one cell of one rank
//   steady      channel flow, 2000 steps (400 with several ranks on a GPU), most of
//               them at the steady state, where the pressure solve starts from round-off: no throw
// A rank that throws alone would leave the others in a collective, hence the ctest TIMEOUT.
#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <limits>
#include <stdexcept>
#include <string>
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

int g_rank = 0;

double reduced(double v, MPI_Op op) {
  double g = 0.0;
  MPI_Allreduce(&v, &g, 1, MPI_DOUBLE, op, MPI_COMM_WORLD);
  return g;
}

/// A periodic unit box of n^3 cells.
void initBox(DO& t, int n) {
  AmrGeometry<3> geo;
  geo.setIsotropic(1.0 / n);
  t.init(IVec<3>{n, n, n}, 0, geo, {true, true, true}, MPI_COMM_WORLD);
}

template <class SdfFn>
void setUp(AmrFlow<kBits>& f, DO& t, double dt, SdfFn&& solid) {
  f.initMpi(t);
  f.setDensity(1.0);
  f.setViscosity(0.05);
  f.setDt(dt);
  f.setMomentumMG(false);
  f.setGhostProjection(false);
  f.setBodyForce(1.0, 0.5, 0.0);
  f.setSolid(solid);
}

/// Distance from the wavy middle of the first part, as in test_amr_fluid_parts.cpp.
double fromMiddle(const Vec<3>& x) {
  return std::fabs(x[1] - 0.53 - 0.04 * std::sin(6.283185307179586 * x[0]));
}

/// The step at which `f` throws, 0 if it does not within `steps`; `message` is this rank's own.
int stepOfThrow(AmrFlow<kBits>& f, int steps, int presIters, std::string& message) {
  for (int s = 1; s <= steps; ++s)
    try {
      f.step(200, presIters);
    } catch (const std::runtime_error& e) {
      message = e.what();
      return s;
    }
  return 0;
}

void checkThrow(const char* what, int step, const std::string& message, int latest,
                const std::vector<std::string>& says) {
  bool ok = step > 0 && step <= latest;
  for (const std::string& s : says)
    ok = ok && message.find(s) != std::string::npos;
  const int first = static_cast<int>(reduced(step, MPI_MIN));
  const int last = static_cast<int>(reduced(step, MPI_MAX));
  if (g_rank == 0) {
    std::printf("[divergence] %s: throws at step %d..%d of the ranks: %s\n", what, first, last,
                message.c_str());
    std::fflush(stdout);
  }
  PECLET_AMR_CHECK(ok);
  PECLET_AMR_CHECK_EQ(first, last);
}

void run() {
  DO box;
  initBox(box, 16);
  {
    AmrFlow<kBits> f;
    setUp(f, box, 0.02, [](const Vec<3>& x) { return std::fabs(fromMiddle(x) - 0.23) - 0.1; });
    std::string message;
    const int step = stepOfThrow(f, 10, 60, message);
    checkThrow("two parts", step, message, 1, {"residual", "DistributedOctree", "single Octree"});
  }
  {
    AmrFlow<kBits> f;
    setUp(f, box, 0.02, [](const Vec<3>& x) { return 0.13 - fromMiddle(x); });
    std::string message;
    PECLET_AMR_CHECK_EQ(stepOfThrow(f, 3, 60, message), 0);
    if (g_rank == 0) {
      std::vector<double> u = f.velocity(0);
      for (std::size_t i = 0; i < u.size(); ++i)
        if (f.isFluid(static_cast<Index>(i))) {
          u[i] = std::numeric_limits<double>::quiet_NaN();
          break;
        }
      f.setVelocity(0, u);
    } else {
      f.setVelocity(0, f.velocity(0));
    }
    checkThrow("one NaN", stepOfThrow(f, 1, 60, message), message, 1, {"not finite"});
  }
  DO small;
  initBox(small, 8);
  AmrFlow<kBits> f;
  f.setMomentumTol(1e-14);
  setUp(f, small, 0.2, [](const Vec<3>& x) { return 0.3 - std::fabs(x[1] - 0.53); });
  std::string message;
  // Steady after about 100 steps. Several ranks on one GPU march less: with 2000 steps the test
  // takes 325 s at np = 2, against 14 s at np = 1.
  const bool gpu =
      !Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, Kokkos::HostSpace>::accessible;
  int ranks = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  const int half = gpu && ranks > 1 ? 200 : 1000;  // steps
  const int early = stepOfThrow(f, half, 60, message);
  const std::vector<double> before = f.velocity(0);
  const int late = early > 0 ? early : stepOfThrow(f, half, 60, message);
  const std::vector<double> after = f.velocity(0);
  double du = 0.0, umax = 0.0;
  for (std::size_t i = 0; i < before.size(); ++i) {
    du = std::max(du, std::fabs(after[i] - before[i]));
    umax = std::max(umax, std::fabs(before[i]));
  }
  du = reduced(du, MPI_MAX);
  umax = reduced(umax, MPI_MAX);
  if (g_rank == 0)
    std::printf(
        "[divergence] steady: threw at step %d (0 = never) %s; max u %.3e, change over the "
        "last %d steps %.1e\n",
        late, message.c_str(), umax, half, du);
  PECLET_AMR_CHECK_EQ(late, 0);
  PECLET_AMR_CHECK(umax > 0.0 && du <= 1e-10 * umax);
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
  run();
  Kokkos::finalize();
  int fails = peclet::amr::test::g_failures, total = 0;
  MPI_Allreduce(&fails, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Finalize();
  if (g_rank == 0 && total == 0)
    std::printf("OK\n");
  return total == 0 ? 0 : 1;
}
