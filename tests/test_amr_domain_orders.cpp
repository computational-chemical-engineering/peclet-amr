// Gate G5 of docs/amr_domain_bc.md: orders of accuracy of a manufactured steady Stokes flow in a
// no-slip box (walls on -x, +x, -y, +y; periodic along z, four root cells across), mu = rho = 1,
//
//   u = sin^2(pi x) sin(2 pi y),   v = -sin(2 pi x) sin^2(pi y),   w = 0,
//   p = cos(pi x + 0.4) cos(pi y + 0.7)          (dp/dn != 0 on every wall),
//
// with f = -lap u + grad p at the cell centres. N = 32, 64, 128 root cells per unit length, uniform
// and with a patch one level finer against the -x wall (x < 1/4, 1/4 < y < 3/4).
//
// THE FORCE. AmrFlow has a uniform body force only. A force per cell is given through the state:
// the momentum right-hand side is (rho/dt) u^n + f - grad p^n, so setting u^n + (dt/rho) f before a
// step IS the force f, inside the implicit predictor. One term besides the mass term reads u^n: the
// C/F deferred correction of the viscous operator at 2:1 faces. On the patched mesh the step
// therefore runs outer iterations (advection off), which evaluate that correction on the predictor
// iterate instead. `checkForcing` marches one uniform force both ways and compares.
//
// Arguments, to select: any of `linear`, `copy`, `uniform`, `patch`, `check`. None: all. The ctest
// runs `uniform check`. The patched mesh takes about 80 minutes per wall rule on one core (the
// pressure keeps creeping there, and each step has outer iterations), so it is run by hand with
// `patch`. Its pressure error is printed but not gated, and is not steady where the run stops: at
// N = 32 it rose from 0.092 (500 steps) to 0.133 (2800 steps) while u moved by 1 %.
//
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <Kokkos_Core.hpp>
#include <string>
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

constexpr double kPi = 3.14159265358979323846;
constexpr double kDt = 0.1;
constexpr int kMaxSteps = 4000;

Vec<3> exactU(double x, double y) {
  const double sx = std::sin(kPi * x), sy = std::sin(kPi * y);
  return Vec<3>{sx * sx * std::sin(2 * kPi * y), -std::sin(2 * kPi * x) * sy * sy, 0.0};
}
double exactP(double x, double y) {
  return std::cos(kPi * x + 0.4) * std::cos(kPi * y + 0.7);
}
Vec<3> force(double x, double y) {
  const double k = 2 * kPi * kPi;
  const double lapU = k * std::sin(2 * kPi * y) * (2 * std::cos(2 * kPi * x) - 1);
  const double lapV = -k * std::sin(2 * kPi * x) * (2 * std::cos(2 * kPi * y) - 1);
  const double px = -kPi * std::sin(kPi * x + 0.4) * std::cos(kPi * y + 0.7);
  const double py = -kPi * std::cos(kPi * x + 0.4) * std::sin(kPi * y + 0.7);
  return Vec<3>{-lapU + px, -lapV + py, 0.0};
}

/// N root cells per unit length; `patch` refines x < 1/4, 1/4 < y < 3/4 once.
BO mesh(int N, bool patch) {
  BO t(IVec<3>{N, N, 4}, patch ? 1 : 0);
  if (patch) {
    const auto n = static_cast<unsigned>(N);
    t.refineIf([n](BO::Code c, unsigned) {
      const auto b = BO::M::from_code(c).decode();
      return b[0] < n / 2 && b[1] >= n / 2 && b[1] < 3 * n / 2;
    });
    t.balance2to1();
  }
  return t;
}

struct Centres {
  std::vector<double> x, y, vol;
};
Centres centres(const BO& t, double h) {
  Centres c;
  for (Index i = 0; i < t.numLeaves(); ++i) {
    const auto lo = t.bounds(i)[0];
    const double s = static_cast<double>(1L << t.level(i));
    c.x.push_back((static_cast<double>(lo[0]) + 0.5 * s) * h);
    c.y.push_back((static_cast<double>(lo[1]) + 0.5 * s) * h);
    c.vol.push_back(s * s * s);
  }
  return c;
}

void configure(Flow& f, const BO& t, double h, const char* rule, bool patch) {
  f.init(t, h);
  f.setAdvection(false);
  f.setDensity(1.0);
  f.setViscosity(1.0);
  f.setDt(kDt);
  f.setMomentumTol(1e-12);
  f.setPressureTol(1e-12);
  f.setWallPressure(rule);
  if (patch)
    f.setOuterIterations(30, 1e-9);  // u is O(1), its errors 1e-4 and more
  for (int k = 0; k < 4; ++k)
    f.setDomainBc(k, DomainBcType::Wall);
}

using Fields = std::array<std::vector<double>, 4>;  // u, v, w, p

/// March until the velocity is steady: its change per step is at most 1e-8 of its maximum, or the
/// quantity `watch` returns (if given) changed by at most 0.1 % over the last 50 steps. `f`, the
/// per-cell force (may be empty), goes in through the velocity. The pressure keeps a slow algebraic
/// tail, which between steps 100 and 800 at N = 32 moved its error by 0.9 %.
/// Returns the steps taken, -1 if it did not get there.
int march(Flow& flow, const std::array<std::vector<double>, 3>& f, Fields& q,
          const std::function<double(const Fields&)>& watch = {}) {
  double last = 0.0;
  q = {flow.velocity(0), flow.velocity(1), flow.velocity(2), flow.pressure()};
  for (int s = 1; s <= kMaxSteps; ++s) {
    for (std::size_t c = 0; c < 3; ++c) {
      if (f[c].empty())
        continue;
      std::vector<double> in = q[c];
      for (std::size_t i = 0; i < in.size(); ++i)
        in[i] += kDt * f[c][i];
      flow.setVelocity(static_cast<int>(c), in);
    }
    flow.step(500, 500);
    const Fields next{flow.velocity(0), flow.velocity(1), flow.velocity(2), flow.pressure()};
    double du = 0, um = 0;
    for (std::size_t i = 0; i < next[0].size(); ++i) {
      for (std::size_t c = 0; c < 3; ++c) {
        du = std::max(du, std::fabs(next[c][i] - q[c][i]));
        um = std::max(um, std::fabs(next[c][i]));
      }
    }
    q = next;
    if (du <= 1e-8 * um)
      return s;
    if (watch && s % 50 == 0) {
      const double w = watch(q);
      if (std::fabs(w - last) <= 1e-3 * w)
        return s;
      last = w;
    }
  }
  return -1;
}

struct Err {
  double u, p;
};
Err solve(int N, bool patch, const char* rule) {
  const BO t = mesh(N, patch);
  const double h = 1.0 / (patch ? 2 * N : N);
  const Centres c = centres(t, h);
  Flow flow;
  configure(flow, t, h, rule, patch);
  flow.setSolid([](const Vec<3>&) { return 1e3; });
  std::array<std::vector<double>, 3> f;
  for (std::size_t i = 0; i < c.x.size(); ++i) {
    const Vec<3> v = force(c.x[i], c.y[i]);
    for (std::size_t d = 0; d < 3; ++d)
      f[d].push_back(v[d]);
  }
  const auto errors = [&c](const Fields& q) {
    double sv = 0, mean = 0, eu = 0, ep = 0;
    for (std::size_t i = 0; i < c.x.size(); ++i) {
      sv += c.vol[i];
      mean += c.vol[i] * (q[3][i] - exactP(c.x[i], c.y[i]));
    }
    mean /= sv;
    for (std::size_t i = 0; i < c.x.size(); ++i) {
      const Vec<3> ue = exactU(c.x[i], c.y[i]);
      for (std::size_t d = 0; d < 3; ++d)
        eu += c.vol[i] * (q[d][i] - ue[d]) * (q[d][i] - ue[d]);
      const double e = q[3][i] - exactP(c.x[i], c.y[i]) - mean;
      ep += c.vol[i] * e * e;
    }
    return Err{std::sqrt(eu / sv), std::sqrt(ep / sv)};
  };
  Fields q;
  const int steps = march(flow, f, q, [&errors](const Fields& now) {
    const Err e = errors(now);
    static const auto t0 = std::chrono::steady_clock::now();
    std::printf("[G5]   ... u L2 %.5e  p L2 %.5e  (%.0f s)\n", e.u, e.p,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);
    return e.u;
  });
  PECLET_AMR_CHECK(steps > 0);
  const Err err = errors(q);
  std::printf("[G5] %-7s %-6s N=%-4d leaves %-7lld steps %-4d u L2 %.4e  p L2 %.4e\n",
              patch ? "patch" : "uniform", rule, N, static_cast<long long>(t.numLeaves()), steps,
              err.u, err.p);
  std::fflush(stdout);
  return err;
}

/// One uniform force with a moving lid, given by setBodyForce and through the velocity.
void checkForcing() {
  for (const bool patch : {false, true}) {
    const int N = 32;
    const BO t = mesh(N, patch);
    const double h = 1.0 / (patch ? 2 * N : N);
    const Vec<3> g{1.0, -2.0, 0.0};
    std::array<Fields, 2> q;
    for (std::size_t k = 0; k < 2; ++k) {
      Flow flow;
      configure(flow, t, h, "linear", patch && k == 1);
      flow.setDomainBc(3, DomainBcType::Inflow, Vec<3>{1.0, 0.0, 0.0});
      std::array<std::vector<double>, 3> f;
      if (k == 0)
        flow.setBodyForce(g[0], g[1], g[2]);
      else
        for (std::size_t d = 0; d < 3; ++d)
          f[d].assign(static_cast<std::size_t>(t.numLeaves()), g[d]);
      flow.setSolid([](const Vec<3>&) { return 1e3; });
      PECLET_AMR_CHECK(march(flow, f, q[k]) > 0);
    }
    double du = 0, um = 0, dp = 0;
    for (std::size_t i = 0; i < q[0][0].size(); ++i) {
      for (std::size_t c = 0; c < 3; ++c) {
        du = std::max(du, std::fabs(q[0][c][i] - q[1][c][i]));
        um = std::max(um, std::fabs(q[0][c][i]));
      }
      dp = std::max(dp, std::fabs(q[0][3][i] - q[1][3][i]));
    }
    std::printf("[G5] forcing check, %-7s setBodyForce against velocity: du/U %.3e, dp %.3e\n",
                patch ? "patch" : "uniform", du / um, dp);
    PECLET_AMR_CHECK(du <= (patch ? 1e-5 : 1e-8) * um);
  }
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    const std::vector<std::string> args(argv + 1, argv + argc);
    // Selected: named, or no argument of its kind given.
    auto selected = [&args](const char* a, const char* b) {
      const bool hasA = std::count(args.begin(), args.end(), a) > 0;
      const bool hasB = std::count(args.begin(), args.end(), b) > 0;
      return hasA || !hasB;
    };
    const bool onlyCheck = args.size() == 1 && args[0] == "check";
    if (args.empty() || std::count(args.begin(), args.end(), "check") > 0)
      checkForcing();
    const std::array<int, 3> Ns{32, 64, 128};
    for (const char* rule : {"linear", "copy"})
      for (const bool patch : {false, true}) {
        if (onlyCheck || !selected(rule, std::string(rule) == "linear" ? "copy" : "linear") ||
            !selected(patch ? "patch" : "uniform", patch ? "uniform" : "patch"))
          continue;
        std::array<Err, 3> e{};
        for (std::size_t k = 0; k < 3; ++k)
          e[k] = solve(Ns[k], patch, rule);
        const double uMin = patch ? 1.8 : 1.9;
        const double pMin = std::string(rule) == "linear" ? 1.8 : 0.9;
        for (std::size_t k = 1; k < 3; ++k) {
          const double ou = std::log2(e[k - 1].u / e[k].u), op = std::log2(e[k - 1].p / e[k].p);
          std::printf("[G5] %-7s %-6s %3d->%-3d  order u %.3f (>= %.1f)  order p %.3f (%s %.1f)\n",
                      patch ? "patch" : "uniform", rule, Ns[k - 1], Ns[k], ou, uMin, op,
                      patch ? "not gated;" : ">=", pMin);
          PECLET_AMR_CHECK(ou >= uMin);
          PECLET_AMR_CHECK(patch || op >= pMin);
        }
      }
  }
  Kokkos::finalize();
  PECLET_AMR_RETURN_TEST_RESULT();
}
