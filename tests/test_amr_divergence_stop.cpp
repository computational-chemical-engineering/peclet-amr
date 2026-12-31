// What keeps a diverged velocity from being taken for a result (docs/amr_domain_bc.md §4.6).
//   the refusals of setSolid (projection_limits.hpp), device solver and host reference: AUTO does
//   not take the aperture projection, neither between closed domain faces nor where the layer of
//   finest cells is too thin; the mixed-level cut band needs `acceptUnstable` when cut cells have
//   several levels. After a refusal and a repair of the mesh the same object works
//   `step` throws when the velocity grows far beyond what the body force can give it, also when
//   every pressure solve converged. One bed of 60 touching spheres between walls, 16^3 cells,
//   max|u| about 0.06.
//
// The bed diverges because of two open faults of the aperture projection. Once they are repaired
// the second case must become: the run ends steady, with that max|u|.
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <Kokkos_Core.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bed_60_spheres.hpp"
#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/flow.hpp"
#include "peclet/amr/flow_oracle.hpp"
#include "peclet/amr/refine.hpp"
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

/// What `action` writes to stderr.
std::string stderrOf(const std::function<void()>& action) {
  const std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(std::tmpfile(), &std::fclose);
  std::fflush(stderr);
  const int saved = dup(STDERR_FILENO);
  dup2(fileno(file.get()), STDERR_FILENO);
  action();
  std::fflush(stderr);
  dup2(saved, STDERR_FILENO);
  close(saved);
  std::string text(static_cast<std::size_t>(std::ftell(file.get())), '\0');
  std::rewind(file.get());
  text.resize(std::fread(text.data(), 1, text.size(), file.get()));
  return text;
}

int count(const std::string& s, const std::string& part) {
  int n = 0;
  for (std::size_t at = s.find(part); at != std::string::npos; at = s.find(part, at + 1))
    ++n;
  return n;
}

double oneSphere(const Vec<3>& x) {
  return std::sqrt((x[0] - 0.5) * (x[0] - 0.5) + (x[1] - 0.5) * (x[1] - 0.5) +
                   (x[2] - 0.5) * (x[2] - 0.5)) -
         0.25;
}

/// 32^3 finest cells in a periodic box, refined within `band` finest cells of the sphere; with
/// `half` only its part at x < 0.5, so that the cut cells have two sizes.
void refineAtSphere(BO& t, double band, bool half = false) {
  const auto geo = AmrGeometry<3>::isotropicAt(Vec<3>{}, 1.0 / 32);
  refineToSdf(
      t, geo, [half](const Vec<3>& x) { return half && x[0] > 0.5 ? 1.0 : oneSphere(x); }, 0, band);
}

template <class Flow>
void prepareSphere(Flow& f, const BO& t) {
  f.init(t, 1.0 / 32, Vec<3>{});
  f.setDensity(1.0);
  f.setViscosity(0.05);
  f.setDt(0.01);
  f.setAdvection(false);
  f.setBodyForce(1.0, 0.0, 0.0);
}

const char* const kThin = "layer of finest cells at the solids is too thin";
const char* const kByHand = "aperture projection chosen by hand";

/// AUTO on a thin layer of finest cells: refused, then accepted by the same object on a wider one.
template <class Flow>
void thinFineLayer(const char* solver) {
  BO t(IVec<3>{16, 16, 16}, 1);
  refineAtSphere(t, 0.0);
  Flow f;
  prepareSphere(f, t);
  const std::string m = messageOf([&] { f.setSolid(oneSphere); });
  std::printf("[divergence_stop] %s, AUTO, thin layer: %s\n", solver, m.c_str());
  const std::size_t cause = m.find(kThin), cure = m.find("refine_to_sdf(..., band=4)"),
                    byHand = m.find("set_ghost_projection(False)"),
                    limit = m.find("can blow up with touching or nearly touching solids");
  PECLET_AMR_CHECK(cause < cure && cure < byHand && byHand < limit && limit != std::string::npos);

  refineAtSphere(t, 4.0);
  const std::string said = stderrOf([&] { f.setSolid(oneSphere); });
  PECLET_AMR_CHECK(!contains(said, "aperture"));
  f.step();
  PECLET_AMR_CHECK(f.velocity(0).size() == static_cast<std::size_t>(t.numLeaves()));

  BO thin(IVec<3>{16, 16, 16}, 1);
  refineAtSphere(thin, 0.0);
  Flow g;
  prepareSphere(g, thin);
  g.setGhostProjection(false);
  for (int call = 0; call < 2; ++call)
    PECLET_AMR_CHECK_EQ(count(stderrOf([&] { g.setSolid(oneSphere); }), kByHand), 1);
}

/// The mixed-level cut band: refused on cut cells of two sizes unless accepted by name.
template <class Flow>
void mixedCutLevels(const char* solver, const std::function<void(Flow&, bool)>& sampled) {
  BO t(IVec<3>{16, 16, 16}, 1);
  refineAtSphere(t, 2.0, /*half=*/true);
  Flow f;
  prepareSphere(f, t);
  sampled(f, false);
  const std::string m = messageOf([&] { f.setSolid(oneSphere); });
  std::printf("[divergence_stop] %s, cut cells of two sizes: %s\n", solver, m.c_str());
  PECLET_AMR_CHECK(contains(m, "can blow up with touching or nearly touching solids"));
  PECLET_AMR_CHECK(contains(m, "Refine all solid surfaces to the finest level"));
  PECLET_AMR_CHECK(contains(m, "accept_unstable=True"));
  sampled(f, true);
  PECLET_AMR_CHECK(messageOf([&] { f.setSolid(oneSphere); }).empty());

  // One size, also without a wide layer: accepted without the argument.
  sampled(f, false);
  BO coarse(IVec<3>{16, 16, 16}, 1), fine(IVec<3>{16, 16, 16}, 1);
  refineAtSphere(fine, 2.0);
  for (const BO* one : {&coarse, &fine}) {
    prepareSphere(f, *one);
    PECLET_AMR_CHECK(messageOf([&] { f.setSolid(oneSphere); }).empty());
  }
}

/// The velocity after a mesh change during a run; with `refused` the first new mesh has too thin a
/// layer of finest cells, finishAdapt throws and is called again on the repaired mesh.
std::vector<double> adapted(bool refused) {
  BO t(IVec<3>{16, 16, 16}, 1);
  refineAtSphere(t, 4.0);
  AmrFlow<21> f;
  prepareSphere(f, t);
  f.setSolid(oneSphere);
  for (int s = 0; s < 3; ++s)
    f.step();
  f.beginAdapt();
  t = BO(IVec<3>{16, 16, 16}, 1);
  if (refused) {
    refineAtSphere(t, 0.0);
    PECLET_AMR_CHECK(contains(messageOf([&] { f.finishAdapt(oneSphere); }), kThin));
    PECLET_AMR_CHECK(contains(messageOf([&] { f.step(); }), "no cut-cell operator"));
  }
  refineAtSphere(t, 5.0);
  PECLET_AMR_CHECK(messageOf([&] { f.finishAdapt(oneSphere); }).empty());
  f.step();
  return f.velocity(0);
}

void refusedAdapt() {
  const std::vector<double> u = adapted(false);
  PECLET_AMR_CHECK(*std::max_element(u.begin(), u.end()) > 0.0);
  PECLET_AMR_CHECK(u == adapted(true));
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
  thinFineLayer<AmrFlow<21>>("device");
  thinFineLayer<oracle::AmrFlow<21>>("host reference");
  mixedCutLevels<AmrFlow<21>>(
      "device", [](auto& f, bool accept) { f.setGhostSampled(true, 2.2, 0, accept); });
  mixedCutLevels<oracle::AmrFlow<21>>(
      "host reference", [](auto& f, bool accept) { f.setGhostSampled(true, accept); });
  refusedAdapt();
  autoRefuses();
  stepStops();
  healthyRuns();
  stoppedLid();
  Kokkos::finalize();
  PECLET_AMR_RETURN_TEST_RESULT();
}
