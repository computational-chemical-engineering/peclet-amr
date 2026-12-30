// What keeps a diverged aperture projection from being taken for a result (docs/amr_domain_bc.md
// §4.6): with closed domain faces AUTO refuses to choose that scheme, and `step` throws when the
// velocity grows far beyond what the body force can give it, also when every pressure solve
// converged. One bed of 60 touching spheres between walls, 16^3 cells, max|u| about 0.06.
//
// The bed diverges because of two open faults of the aperture projection. Once they are repaired
// the second case must become: the run ends steady, with that max|u|.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "bed_60_spheres.hpp"
#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/flow.hpp"
#include "peclet/core/common/types.hpp"
#include "test_util.hpp"

using namespace peclet::core;
using namespace peclet::amr;

namespace {

using BO = BlockOctree<3, 21>;
constexpr int N = 16;

void prepare(AmrFlow<21>& f, const BO& t, bool walls) {
  f.init(t, 1.0 / N);
  f.setDensity(1.0);
  f.setViscosity(0.05);
  f.setDt(0.01);
  f.setAdvection(false);
  f.setBodyForce(1.0, 0.0, 0.0);
  if (walls)
    for (const int face : {2, 3})
      f.setDomainBc(face, DomainBcType::Wall);
}

/// The message `action` throws, empty if it does not.
std::string messageOf(const std::function<void()>& action) {
  try {
    action();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return {};
}

bool contains(const std::string& s, const char* part) {
  return s.find(part) != std::string::npos;
}

void autoRefuses() {
  const BO t(IVec<3>{N, N, N}, 0);
  AmrFlow<21> f;
  prepare(f, t, true);
  const std::string m = messageOf([&] { f.setSolid(test::bedSdf); });
  std::printf("[divergence_stop] AUTO, walls: %s\n", m.c_str());
  PECLET_AMR_CHECK(contains(m, "aperture projection is not chosen automatically"));
  PECLET_AMR_CHECK(contains(m, "set_ghost_projection(False)"));
}

void stepStops() {
  const BO t(IVec<3>{N, N, N}, 0);
  AmrFlow<21> f;
  prepare(f, t, true);
  f.setGhostProjection(false);
  f.setSolid(test::bedSdf);
  int s = 0;
  const std::string m = messageOf([&] {
    for (; s < 600; ++s)
      f.step(300, 300);
  });
  std::printf("[divergence_stop] aperture, walls: step %d: %s\n", s, m.c_str());
  PECLET_AMR_CHECK(contains(m, "far larger than the forces and the domain faces can make it"));
}

/// A healthy run from a velocity it did not make itself, and from rest: no throw.
void healthyRuns() {
  const BO t(IVec<3>{N, N, N}, 0);
  const auto sphere = [](const Vec<3>& x) {
    return std::sqrt((x[0] - 0.5) * (x[0] - 0.5) + (x[1] - 0.5) * (x[1] - 0.5) +
                     (x[2] - 0.5) * (x[2] - 0.5)) -
           0.2;
  };
  AmrFlow<21> f;
  prepare(f, t, true);
  PECLET_AMR_CHECK(messageOf([&] {
                     f.setSolid(sphere);
                     for (int s = 0; s < 20; ++s)
                       f.step();
                     f.setVelocity(
                         0, std::vector<double>(static_cast<std::size_t>(t.numLeaves()), 1e4));
                     for (int s = 0; s < 5; ++s)
                       f.step();
                   }).empty());
}

/// A lid that drives the flow and then stands still: the flow decays, no throw.
void stoppedLid() {
  const BO t(IVec<3>{N, N, N}, 0);
  AmrFlow<21> f;
  f.init(t, 1.0 / N);
  f.setDensity(1.0);
  f.setViscosity(0.05);
  f.setDt(0.01);
  f.setDomainBc(2, DomainBcType::Wall);
  f.setDomainBc(3, DomainBcType::Inflow, Vec<3>{1.0, 0.0, 0.0});
  f.setSolid([](const Vec<3>&) { return 1.0; });
  PECLET_AMR_CHECK(messageOf([&] {
                     for (int s = 0; s < 20; ++s)
                       f.step();
                     f.setDomainBc(3, DomainBcType::Inflow, Vec<3>{0.0, 0.0, 0.0});
                     for (int s = 0; s < 20; ++s)
                       f.step();
                   }).empty());
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  autoRefuses();
  stepStops();
  healthyRuns();
  stoppedLid();
  Kokkos::finalize();
  PECLET_AMR_RETURN_TEST_RESULT();
}
