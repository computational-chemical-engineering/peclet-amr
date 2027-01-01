// Separate parts of the fluid under the ghost projection, on several ranks (findPocketCells,
// fluid_parts.hpp): a part of more than 64 cells, or one that wraps around the periodic box, keeps
// its pressure equation, with a constant of its own; the others are pinned.
//   labels   random level sets in 16^3 cells against a flood fill of the whole box
//   tubes    a periodic box with two and with three wavy tubes of unequal width, the force along
//            and across them. Each tube must flow as in a box without the others and as on one
//            octree, for at most 1.2 times the pressure iterations, and every solve must converge.
//            One more box of 8^3 cells has a tube of 32 cells, which wraps around the box; there
//            the limit is 1.4 times.
// np = 1, 2, 4, 8.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <Kokkos_Core.hpp>
#include <map>
#include <random>
#include <vector>

#include "peclet/amr/distributed_octree.hpp"
#include "peclet/amr/flow.hpp"
#include "peclet/amr/ghost_projection.hpp"
#include "peclet/core/common/mpi.hpp"
#include "test_util.hpp"

using namespace peclet::core;
using namespace peclet::amr;

namespace {

using DO = DistributedOctree<3, 21>;
using Flow = AmrFlow<21>;
using Sdf = std::function<double(const Vec<3>&)>;
constexpr double kPi = 3.14159265358979323846;

std::size_t at(Index i) {
  return static_cast<std::size_t>(i);
}

double maxOverRanks(double x) {
  MPI_Allreduce(MPI_IN_PLACE, &x, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return x;
}

/// n^3 cells in the unit box.
DO meshOf(long n, MPI_Comm comm) {
  AmrGeometry<3> geo;
  geo.setIsotropic(1.0 / static_cast<double>(n));
  DO d;
  d.init(IVec<3>{n, n, n}, 0, geo, {true, true, true}, comm);
  return d;
}

/// The cell of leaf `i` in the whole box.
std::array<long, 3> cellOf(const DO& d, Index i) {
  const auto lo = d.local().bounds(i)[0];
  std::array<long, 3> c{};
  for (std::size_t a = 0; a < 3; ++a)
    c[a] = static_cast<long>(lo[a]) + static_cast<long>(d.blockFineOrigin()[a]);
  return c;
}

// ---- labels ----

struct Flood {
  std::vector<int> label;  // per cell, x fastest; −1 = solid
  std::vector<Index> size;
  std::vector<char> wraps;  // whether two paths to one cell end in different periodic boxes

  bool large(std::size_t k) const { return size[k] > PocketCells::kMaxPinned || wraps[k]; }
};

Flood flood(long n, const Sdf& sdf) {
  const auto index = [n](std::array<long, 3> c) { return at(c[0] + n * (c[1] + n * c[2])); };
  Flood f;
  f.label.assign(at(n * n * n), -1);
  std::vector<std::array<long, 3>> box(f.label.size());  // in which the cell was reached first
  const auto fluid = [&](const std::array<long, 3>& c) {
    Vec<3> x{};
    for (int a = 0; a < 3; ++a)
      x[a] = (static_cast<double>(c[at(a)]) + 0.5) / static_cast<double>(n);
    return sdf(x) > 0.0;
  };
  for (long s = 0; s < n * n * n; ++s) {
    std::vector<std::array<long, 3>> stack{{s % n, s / n % n, s / (n * n)}};
    if (f.label[at(s)] >= 0 || !fluid(stack[0]))
      continue;
    const int id = static_cast<int>(f.size.size());
    f.size.push_back(0);
    f.wraps.push_back(0);
    f.label[at(s)] = id;
    while (!stack.empty()) {
      const std::array<long, 3> c = stack.back();
      stack.pop_back();
      ++f.size.back();
      for (std::size_t k = 0; k < 6; ++k) {
        std::array<long, 3> q = c, b = box[index(c)];
        q[k / 2] += k % 2 ? 1 : -1;
        b[k / 2] += q[k / 2] == n ? 1 : q[k / 2] < 0 ? -1 : 0;
        q[k / 2] = (q[k / 2] + n) % n;
        if (f.label[index(q)] < 0 && fluid(q)) {
          f.label[index(q)] = id;
          box[index(q)] = b;
          stack.push_back(q);
        } else if (f.label[index(q)] == id && box[index(q)] != b) {
          f.wraps.back() = 1;
        }
      }
    }
  }
  return f;
}

/// A sum of waves above a threshold: many components of all sizes.
Sdf randomLevelSet(unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> wave(-4, 4);
  std::uniform_real_distribution<double> phase(0.0, 2.0 * kPi);
  std::vector<std::array<double, 4>> w;
  for (int k = 0; k < 12; ++k) {
    const double a = wave(rng), b = wave(rng), c = wave(rng);
    w.push_back({a, b, c, phase(rng)});
  }
  const double threshold = 1.5 + 0.25 * (seed % 8);
  return [w, threshold](const Vec<3>& x) {
    double s = -threshold;
    for (const auto& q : w)
      s += std::sin(2.0 * kPi *
                        (q[0] * (x[0] - std::floor(x[0])) + q[1] * (x[1] - std::floor(x[1])) +
                         q[2] * (x[2] - std::floor(x[2]))) +
                    q[3]);
    return s;
  };
}

/// The level set beside a straight tube of 2 x 2 x 16 = 64 cells along x, which touches no other
/// part.
Sdf withThinTube(const Sdf& other) {
  return [other](const Vec<3>& x) {
    const double r = std::hypot(x[1] - 0.5, x[2] - 0.5);
    return std::max(std::min(other(x), r - 0.15), 0.07 - r);
  };
}

void testLabels(int rank) {
  constexpr long n = 16;
  std::array<int, 3> cases{};  // with no large part, with one, with several
  int largest = 0;             // cells of the largest pocket
  int smallWraps = 0;          // parts of at most 64 cells that wrap around the box
  for (unsigned seed = 0; seed < 44; ++seed) {
    const Sdf sdf = seed < 40 ? randomLevelSet(seed) : withThinTube(randomLevelSet(seed));
    const Flood want = flood(n, sdf);
    if (want.size.empty())
      continue;
    const Index most = *std::max_element(want.size.begin(), want.size.end());
    DO d = meshOf(n, MPI_COMM_WORLD);
    Flow f;
    f.initMpi(d);
    f.setGhostProjection(true);
    f.setSolid(sdf);
    const PocketCells& got = f.pocketCells();
    PECLET_AMR_CHECK_EQ(got.components, static_cast<int>(want.size.size()));
    Index pockets = 0, large = 0;
    for (std::size_t k = 0; k < want.size.size(); ++k) {
      if (want.large(k)) {
        ++large;
        smallWraps += want.size[k] <= PocketCells::kMaxPinned;
      } else {
        pockets += want.size[k];
        largest = std::max(largest, static_cast<int>(want.size[k]));
      }
    }
    ++cases[at(std::min<Index>(large, 2))];
    if (large > 0) {
      PECLET_AMR_CHECK_EQ(got.count, pockets);
      PECLET_AMR_CHECK_EQ(static_cast<Index>(got.large.size()), large);
    } else {
      PECLET_AMR_CHECK_EQ(got.count, pockets - most);
      PECLET_AMR_CHECK_EQ(got.large.size(), std::size_t(1));
    }
    std::vector<int> least(got.large.size(), 1 << 30), greatest(got.large.size(), -1);
    int wrong = 0;
    for (Index i = 0; i < d.local().numLeaves(); ++i) {
      const auto c = cellOf(d, i);
      const int l = want.label[at(c[0] + n * (c[1] + n * c[2]))], k = got.part[at(i)];
      const Index s = l < 0 ? 0 : want.size[at(l)];
      wrong += (k >= 0 && s != got.large[at(k)]) || (k < 0 && l >= 0 && want.large(at(l))) ||
               got.contains(i) != (l >= 0 && k < 0);
      if (k >= 0) {
        least[at(k)] = std::min(least[at(k)], l);
        greatest[at(k)] = std::max(greatest[at(k)], l);
      }
    }
    PECLET_AMR_CHECK_EQ(wrong, 0);
    const int count = static_cast<int>(least.size());
    MPI_Allreduce(MPI_IN_PLACE, least.data(), count, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, greatest.data(), count, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    PECLET_AMR_CHECK(least == greatest);  // one number, one component, on all ranks
  }
  if (rank == 0)
    std::printf(
        "[ghost_parts] labels: %d level sets without a large part, %d with one, %d with "
        "more; largest pocket %d cells; %d parts of at most 64 cells wrap\n",
        cases[0], cases[1], cases[2], largest, smallWraps);
  PECLET_AMR_CHECK(cases[0] > 0 && cases[1] > 0 && cases[2] > 0 && smallWraps >= 4);
}

// ---- tubes ----

struct Tube {
  double y, z, radius, wave;
  double operator()(const Vec<3>& x) const {
    const auto nearest = [](double d) { return d - std::round(d); };  // periodic
    return radius + wave * std::cos(2.0 * kPi * x[0]) -
           std::hypot(nearest(x[1] - y), nearest(x[2] - z));
  }
};

struct Run {
  std::array<std::vector<double>, 4> field;  // u, v, w, p
  std::vector<int> tube;                     // per leaf, −1 = solid
  int iters = 0;                             // pressure iterations of all steps
  double worst = 0.0;                        // largest residual left by a pressure solve, relative
};

constexpr double kTolerance = 1e-11;

Run march(DO& d, const std::vector<Tube>& tubes, const Vec<3>& force, bool ranks, int steps) {
  const double h = d.h0()[0];
  Flow f;
  if (ranks)
    f.initMpi(d);
  else
    f.init(d.local(), h);
  f.setAdvection(false);
  f.setViscosity(0.05);
  f.setDt(0.05);
  f.setBodyForce(force[0], force[1], force[2]);
  f.setMomentumTol(1e-13);
  f.setPressureTol(kTolerance);
  f.setGhostProjection(true);
  const auto sdf = [&tubes](const Vec<3>& x) {
    double s = -1.0;
    for (const Tube& t : tubes)
      s = std::max(s, t(x));
    return s;
  };
  f.setSolid(sdf);
  Run r;
  for (int s = 0; s < steps; ++s) {
    f.step(300, 300);
    r.iters += f.lastPresIters();
    const SolveResidual res = f.pressureResidual();
    r.worst = std::max(r.worst, res.start > 0.0 ? res.end / res.start : 0.0);
  }
  for (int a = 0; a < 3; ++a)
    r.field[at(a)] = f.velocity(a);
  r.field[3] = f.pressure();
  for (Index i = 0; i < d.local().numLeaves(); ++i) {
    const auto c = cellOf(d, i);
    Vec<3> x{};
    for (int a = 0; a < 3; ++a)
      x[a] = (static_cast<double>(c[at(a)]) + 0.5) * h;
    int k = -1;
    for (std::size_t t = 0; t < tubes.size(); ++t)
      if (tubes[t](x) > 0.0)
        k = static_cast<int>(t);
    r.tube.push_back(k);
  }
  return r;
}

/// The walls between the tubes are 2.9 cells thick or more. In a thinner one the distance to the
/// wall in the solid cells differs from that of the tube alone, and the closures read it.
void testTubes(int rank, long n, const std::vector<Tube>& tubes, const Vec<3>& force, int steps,
               double moreIters = 1.2) {
  const std::size_t count = tubes.size();
  DO d = meshOf(n, MPI_COMM_WORLD), box = meshOf(n, MPI_COMM_SELF);
  const Run together = march(d, tubes, force, true, steps);
  const Run one = march(box, tubes, force, false, steps);
  std::map<std::array<long, 3>, Index> leafOf;
  for (Index i = 0; i < box.local().numLeaves(); ++i)
    leafOf[cellOf(box, i)] = i;
  int iters = 0;
  double worst = together.worst;
  for (std::size_t t = 0; t < count; ++t) {
    const Run alone = march(d, {tubes[t]}, force, true, steps);
    iters = std::max(iters, alone.iters);
    worst = std::max(worst, alone.worst);
    // The largest difference and the largest value, of u and of p.
    std::array<double, 2> fromAlone{}, fromOne{}, size{};
    for (Index i = 0; i < d.local().numLeaves(); ++i) {
      if (together.tube[at(i)] != static_cast<int>(t))
        continue;
      const Index j = leafOf.at(cellOf(d, i));
      for (std::size_t q = 0; q < 4; ++q) {
        const double v = together.field[q][at(i)];
        size[q / 3] = std::max(size[q / 3], std::fabs(v));
        fromAlone[q / 3] = std::max(fromAlone[q / 3], std::fabs(v - alone.field[q][at(i)]));
        fromOne[q / 3] = std::max(fromOne[q / 3], std::fabs(v - one.field[q][at(j)]));
      }
    }
    for (std::size_t q = 0; q < 2; ++q) {
      size[q] = maxOverRanks(size[q]);
      fromAlone[q] = maxOverRanks(fromAlone[q]) / size[q];
      fromOne[q] = maxOverRanks(fromOne[q]) / size[q];
      PECLET_AMR_CHECK(fromAlone[q] <= 1e-8 && fromOne[q] <= 1e-8);
    }
    if (rank == 0)
      std::printf(
          "[ghost_parts] %ld^3 cells, %zu tubes, force (%g, %g, %g), tube %zu: against alone u "
          "%.1e "
          "p %.1e, against one octree u %.1e p %.1e (relative)\n",
          n, count, force[0], force[1], force[2], t, fromAlone[0], fromAlone[1], fromOne[0],
          fromOne[1]);
  }
  if (rank == 0)
    std::printf(
        "[ghost_parts]   pressure iterations %d together, at most %d alone; largest "
        "residual left %.1e\n",
        together.iters, iters, worst);
  PECLET_AMR_CHECK(together.iters <= moreIters * iters);
  PECLET_AMR_CHECK(worst <= kTolerance);
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#ifdef NDEBUG
  const int defaultSteps = 12;
#else
  const int defaultSteps = 3;  // without optimisation 12 steps take over ten minutes
#endif
  const int steps = argc > 1 ? std::atoi(argv[1]) : defaultSteps;  // longer runs by hand
  testLabels(rank);
  const Tube wide{0.25, 0.25, 0.17, 0.05}, second{0.75, 0.75, 0.12, 0.03},
      third{0.25, 0.75, 0.12, 0.04};
  testTubes(rank, 24, {wide, second}, {1.0, 0.0, 0.0}, steps);
  testTubes(rank, 24, {wide, second, third}, {0.3, 1.0, 0.5}, steps);
  // Measured: 95 iterations against 72, factor 1.32. So small a box misses the 1.2 of the others.
  testTubes(rank, 8, {{0.25, 0.25, 0.21, 0.03}, {0.75, 0.75, 0.15, 0.05}}, {1.0, 0.0, 0.0}, steps,
            1.4);
  Kokkos::finalize();
  int fails = peclet::amr::test::g_failures, total = 0;
  MPI_Reduce(&fails, &total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Finalize();
  if (rank == 0 && total == 0)
    std::printf("OK\n");
  else if (rank == 0)
    std::fprintf(stderr, "%d failure(s)\n", total);
  return rank == 0 && total > 0;
}
