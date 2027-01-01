// Closed domain faces of the collocated flow (docs/amr_domain_bc.md, one rank): wall, inflow and
// slip. Each check compares with an exact discrete solution, with the same flow set up another way,
// or with itself:
//   poiseuille    body-force channel between two wall faces = the parabola + G h²/(8μ) (G3)
//   half channel  a slip face at mid-height = the full channel, with advection, also with a sphere
//                 cut by the slip face, i.e. cut cells at a domain face (G4)
//   cube faces    a lid cavity with the lid on each of the six faces in turn is the same flow
//   at rest       a body force normal to a wall is balanced exactly by the linear wall pressure
//   first step    from p = 0 the two wall-pressure rules give the same step
//   restart       set_velocity + set_pressure continues a Stokes run bit for bit
//   cut at wall   a sphere that sticks out of a wall face, advection on
//   graded        refined leaves in a lid corner, from the start and adapted during the run
//   refusals      every combination §4.9 rules out raises and names the face
//   AUTO          the aperture projection where the solid leaves two parts between closed faces
//   thin plate    a plate thinner than a cell between two channels: AUTO gives each channel its
//   flow pocket limit  a sealed pocket of at most 64 cells is pinned, a larger one refuses the
//   ghost
//                 projection
//   six faces     uniform flow in and out through all six faces of a graded box is exact
//   seam at wall  one coarse layer between a wall and refined cells: no flux through the wall
//   balance       the message of an unbalanced box has the digits needed to balance it
//   failed setSolid  step refuses after it, and the next setSolid starts afresh
//
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <Kokkos_Core.hpp>
#include <stdexcept>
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
using Coord = BO::Coord;
using Sdf = std::function<double(const Vec<3>&)>;
constexpr auto kWall = DomainBcType::Wall;
constexpr auto kInflow = DomainBcType::Inflow;
constexpr auto kSlip = DomainBcType::Slip;
constexpr int kYlo = 2, kYhi = 3, kXlo = 0, kXhi = 1;

const Sdf kAllFluid = [](const Vec<3>&) { return 1e3; };

/// Unit density, tight tolerances; everything else is set by the test.
void configure(AmrFlow<21>& f, const BO& t, double h, double mu, double dt) {
  f.init(t, h);
  f.setDensity(1.0);
  f.setViscosity(mu);
  f.setDt(dt);
  f.setMomentumTol(1e-13);
  f.setPressureTol(1e-12);
}

void march(AmrFlow<21>& f, int steps) {
  for (int s = 0; s < steps; ++s)
    f.step(/*momIters=*/400, /*presIters=*/200);
}

using Fields = std::array<std::vector<double>, 4>;  // u, v, w, p
Fields fieldsOf(const AmrFlow<21>& f) {
  return {f.velocity(0), f.velocity(1), f.velocity(2), f.pressure()};
}

double maxAbs(const std::vector<double>& a) {
  double m = 0.0;
  for (const double v : a)
    m = std::max(m, std::fabs(v));
  return m;
}
double maxDiff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = a.size() == b.size() ? 0.0 : 1e300;
  for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
    m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}
bool sameBits(const Fields& a, const Fields& b) {
  return a == b;
}

void test_poiseuille() {
  const int N = 16;
  const double h = 1.0 / N, G = 1.0, mu = 0.5;
  for (const char* rule : {"linear", "copy"}) {
    const BO t(IVec<3>{4, N, 4}, 0);
    AmrFlow<21> f;
    configure(f, t, h, mu, 1e6);
    f.setBodyForce(G, 0, 0);
    f.setDomainBc(kYlo, kWall);
    f.setDomainBc(kYhi, kWall);
    f.setWallPressure(rule);
    f.setSolid(kAllFluid);
    march(f, 5);
    const auto u = f.velocity(0);
    double e = 0.0;
    for (Index i = 0; i < t.numLeaves(); ++i) {
      const double y = (static_cast<double>(t.bounds(i)[0][1]) + 0.5) * h;
      const double exact = G / (2.0 * mu) * y * (1.0 - y) + G * h * h / (8.0 * mu);
      e = std::max(e, std::fabs(u[static_cast<std::size_t>(i)] - exact));
    }
    const double rel = e / (G / mu);
    std::printf("[domain_bc] G3 poiseuille %-6s max dev / (G H^2/mu) = %.3e\n", rule, rel);
    PECLET_AMR_CHECK(rel <= 1e-10);
    PECLET_AMR_CHECK(maxAbs(f.velocity(1)) <= 1e-10 * G / mu);
  }
}

/// A channel from y = 0 to 2, or its lower half closed by a slip face at y = 1. `ends` drives it
/// with plug flow through ±x, else a body force drives it past the solid.
void channel(AmrFlow<21>& f, const BO& t, double h, bool half, bool ends, const char* rule,
             const Sdf& sdf) {
  configure(f, t, h, 0.02, 0.05);
  f.setAdvection(true);
  f.setGhostProjection(false);
  f.setWallPressure(rule);
  f.setDomainBc(kYlo, kWall);
  f.setDomainBc(kYhi, half ? kSlip : kWall);
  if (ends) {
    f.setDomainBc(kXlo, kInflow, Vec<3>{1.0, 0.0, 0.0});
    f.setDomainBc(kXhi, kInflow, Vec<3>{1.0, 0.0, 0.0});
  } else {
    f.setBodyForce(1.0, 0.0, 0.0);
  }
  f.setSolid(sdf);
  march(f, 20);
}

void test_half_channel() {
  const int N = 8;  // cells over the half height
  const double h = 1.0 / N;
  const BO full(IVec<3>{12, 2 * N, 8}, 0), half(IVec<3>{12, N, 8}, 0);
  const Sdf sphere = [](const Vec<3>& x) {
    return std::hypot(x[0] - 0.71, x[1] - 1.0, x[2] - 0.47) - 0.32;
  };
  for (const char* rule : {"linear", "copy"})
    for (const bool ends : {true, false}) {
      const Sdf& sdf = ends ? kAllFluid : sphere;
      AmrFlow<21> a, b;
      channel(a, full, h, false, ends, rule, sdf);
      channel(b, half, h, true, ends, rule, sdf);
      const Fields fa = fieldsOf(a), fb = fieldsOf(b);
      double du = 0.0, dp = 0.0, mean = 0.0, uMax = 0.0;
      long cut = 0, nf = 0;
      std::vector<double> d;
      for (Index i = 0; i < half.numLeaves(); ++i) {
        if (!b.isFluid(i))
          continue;
        const Index j = full.find(half.bounds(i)[0]);
        for (std::size_t c = 0; c < 3; ++c)
          du = std::max(du, std::fabs(fa[c][(std::size_t)j] - fb[c][(std::size_t)i]));
        uMax = std::max(uMax, std::fabs(fb[0][(std::size_t)i]));
        d.push_back(fa[3][(std::size_t)j] - fb[3][(std::size_t)i]);
        mean += d.back();
        ++nf;
        const auto lo = half.bounds(i)[0];
        const double s = sdf(Vec<3>{(lo[0] + 0.5) * h, (lo[1] + 0.5) * h, (lo[2] + 0.5) * h});
        cut += static_cast<long>(lo[1]) == N - 1 && s < h;
      }
      for (const double v : d)
        dp = std::max(dp, std::fabs(v - mean / static_cast<double>(nf)));
      std::printf(
          "[domain_bc] G4 half channel, %-15s %-6s max du/U = %.3e, dp/rhoU^2 = %.3e "
          "(U = %.3f, %ld cut cells at the slip face)\n",
          ends ? "plug in and out," : "sphere at slip,", rule, du / uMax, dp / (uMax * uMax), uMax,
          cut);
      PECLET_AMR_CHECK(du <= 1e-10 * uMax);
      PECLET_AMR_CHECK(dp <= 1e-9 * uMax * uMax);
      PECLET_AMR_CHECK(ends || cut > 0);
    }
}

/// Lid cavity with the lid on `face`, moving along the next axis; the cavity is 4 cells wide and
/// periodic along the third one. Returns the fields indexed by (lid-normal, lid-tangential)
/// distance from the lid and the first side wall, components in the same frame.
std::array<std::vector<double>, 3> cavityInLidFrame(int face, const char* rule) {
  const int N = 12, n = face / 2, s = (n + 1) % 3, z = (n + 2) % 3;
  IVec<3> brick{};
  brick[n] = brick[s] = N;
  brick[z] = 4;
  const BO t(brick, 0);
  AmrFlow<21> f;
  configure(f, t, 1.0 / N, 0.02, 0.1);
  f.setAdvection(true);
  f.setWallPressure(rule);
  for (const int a : {n, s})
    for (int k = 0; k < 2; ++k)
      f.setDomainBc(2 * a + k, kWall);
  Vec<3> lid{};
  lid[s] = 1.0;
  f.setDomainBc(face, kInflow, lid);
  f.setSolid(kAllFluid);
  march(f, 15);
  const Fields q = fieldsOf(f);
  std::array<std::vector<double>, 3> out;
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      std::array<Coord, 3> c{};
      c[(std::size_t)n] = static_cast<Coord>(face % 2 ? N - 1 - i : i);
      c[(std::size_t)s] = static_cast<Coord>(j);
      const auto m = static_cast<std::size_t>(t.find(c));
      out[0].push_back((face % 2 ? -1.0 : 1.0) * q[(std::size_t)n][m]);
      out[1].push_back(q[(std::size_t)s][m]);
      out[2].push_back(q[3][m]);
    }
  double mean = 0.0;
  for (const double p : out[2])
    mean += p / static_cast<double>(N * N);
  for (double& p : out[2])
    p -= mean;
  return out;
}

void test_cube_faces() {
  for (const char* rule : {"linear", "copy"}) {
    const auto ref = cavityInLidFrame(0, rule);
    double du = 0.0, dp = 0.0;
    for (int face = 1; face < 6; ++face) {
      const auto q = cavityInLidFrame(face, rule);
      du = std::max({du, maxDiff(ref[0], q[0]), maxDiff(ref[1], q[1])});
      dp = std::max(dp, maxDiff(ref[2], q[2]));
    }
    std::printf("[domain_bc] lid on each face, %-6s max du = %.3e, dp = %.3e (max |v_n| %.3f)\n",
                rule, du, dp, maxAbs(ref[0]));
    PECLET_AMR_CHECK(du <= 1e-10);
    PECLET_AMR_CHECK(dp <= 1e-9);
    PECLET_AMR_CHECK(maxAbs(ref[0]) > 0.05);
  }
}

void test_at_rest() {
  const int N = 15;
  const BO t(IVec<3>{4, N, 4}, 0);
  std::array<double, 2> umax{};
  for (std::size_t k = 0; k < 2; ++k) {
    AmrFlow<21> f;
    configure(f, t, 1.0 / N, 0.1, 0.1);
    f.setBodyForce(0.0, -1.0, 0.0);
    f.setDomainBc(kYlo, kWall);
    f.setDomainBc(kYhi, kWall);
    f.setWallPressure(k == 0 ? "linear" : "copy");
    f.setSolid(kAllFluid);
    std::vector<double> p(static_cast<std::size_t>(t.numLeaves()));
    for (Index i = 0; i < t.numLeaves(); ++i)
      p[(std::size_t)i] = -(static_cast<double>(t.bounds(i)[0][1]) + 0.5) / N;
    f.setPressure(p);
    march(f, 10);
    umax[k] = maxAbs(f.velocity(1));
  }
  std::printf(
      "[domain_bc] at rest under a force normal to the wall: max |v| linear %.3e, copy %.3e\n",
      umax[0], umax[1]);
  PECLET_AMR_CHECK(umax[0] <= 1e-13);
}

/// A lid cavity with a body force, for the rule and restart checks.
void cavity(AmrFlow<21>& f, const BO& t, const char* rule, bool advection) {
  configure(f, t, 1.0 / 12, 0.02, 0.1);
  f.setAdvection(advection);
  f.setWallPressure(rule);
  f.setBodyForce(0.3, -1.0, 0.0);
  for (int k = 0; k < 4; ++k)
    f.setDomainBc(k, kWall);
  f.setDomainBc(kYhi, kInflow, Vec<3>{1.0, 0.0, 0.0});
  f.setSolid(kAllFluid);
}

void test_first_step_and_restart() {
  const BO t(IVec<3>{12, 12, 4}, 0);
  AmrFlow<21> lin, cop;
  cavity(lin, t, "linear", true);
  cavity(cop, t, "copy", true);
  march(lin, 1);
  march(cop, 1);
  const bool first = sameBits(fieldsOf(lin), fieldsOf(cop));
  march(lin, 1);
  march(cop, 1);
  const double second = maxDiff(lin.velocity(0), cop.velocity(0));
  std::printf(
      "[domain_bc] first step from p = 0: rules identical %d; second step differs by %.3e\n", first,
      second);
  PECLET_AMR_CHECK(first);
  PECLET_AMR_CHECK(second > 1e-6);

  for (const bool advection : {false, true}) {
    AmrFlow<21> a, b;
    cavity(a, t, "linear", advection);
    march(a, 4);
    const Fields q = fieldsOf(a);
    cavity(b, t, "linear", advection);
    for (int c = 0; c < 3; ++c)
      b.setVelocity(c, q[(std::size_t)c]);
    b.setPressure(q[3]);
    march(a, 3);
    march(b, 3);
    const Fields fa = fieldsOf(a), fb = fieldsOf(b);
    const double du = std::max(maxDiff(fa[0], fb[0]), maxDiff(fa[1], fb[1]));
    std::printf(
        "[domain_bc] restart through set_pressure, advection %d: identical %d, max du %.3e, "
        "dp %.3e\n",
        advection, sameBits(fa, fb), du, maxDiff(fa[3], fb[3]));
    // With advection the first step after a restart advects with ½(u_i + u_j), the projected face
    // field not being part of the state (as on a periodic box).
    PECLET_AMR_CHECK(advection ? du <= 1e-2 : sameBits(fa, fb));
  }
}

/// A sphere that sticks out of the lower wall of a body-force channel, advection on: closed domain
/// faces against the same walls as part of the solid, in a taller periodic box.
void test_cut_at_wall() {
  const int N = 16, pad = 2;
  const std::array<const char*, 3> names{"linear", "copy", "immersed walls"};
  std::array<double, 3> q{};
  for (std::size_t k = 0; k < 3; ++k) {
    const bool immersed = k == 2;
    const double y0 = immersed ? static_cast<double>(pad) / N : 0.0;
    const BO t(IVec<3>{N, immersed ? N + 2 * pad : N, N}, 0);
    AmrFlow<21> f;
    configure(f, t, 1.0 / N, 0.2, 0.2);
    f.setAdvection(true);
    f.setBodyForce(1.0, 0.0, 0.0);
    f.setGhostProjection(false);  // the cut band reaches the wall
    if (!immersed) {
      f.setDomainBc(kYlo, kWall);
      f.setDomainBc(kYhi, kWall);
      f.setWallPressure(names[k]);
    }
    f.setSolid([&](const Vec<3>& x) {
      const double y = x[1] - y0;
      const double sphere = std::hypot(x[0] - 0.52, y + 0.05, x[2] - 0.48) - 0.33;
      return immersed ? std::min({sphere, y, 1.0 - y}) : sphere;
    });
    march(f, 40);
    for (const double v : f.velocity(0))
      q[k] += v / static_cast<double>(N * N * N);
    std::printf("[domain_bc] sphere through a wall, %-14s mean u %.8f, max |v| %.4f\n", names[k],
                q[k], maxAbs(f.velocity(1)));
  }
  PECLET_AMR_CHECK(std::fabs(q[0] - q[2]) <= 1e-2 * q[2]);
  PECLET_AMR_CHECK(std::fabs(q[1] - q[2]) <= 1e-2 * q[2]);
  PECLET_AMR_CHECK(std::fabs(q[0] - q[1]) <= 1e-3 * q[2]);
}

/// Cavity on a graded mesh, the finest leaves in the corner where the moving lid meets the wall:
/// once refined during the run, once from the start. Same steady state, discretely divergence-free.
void test_graded() {
  for (const char* rule : {"linear", "copy"}) {
    std::array<std::vector<double>, 2> u;
    double div = 0.0;
    for (const bool midRun : {true, false}) {
      BO t(IVec<3>{8, 8, 4}, 1);
      const auto refineCorner = [&t] {
        t.refineIf([](BO::Code c, unsigned) {
          const auto b = BO::M::from_code(c).decode();
          return b[0] >= 10 && b[1] >= 10;
        });
        t.balance2to1();
      };
      if (!midRun)
        refineCorner();
      AmrFlow<21> f;
      configure(f, t, 1.0 / 16, 0.02, 0.1);
      f.setAdvection(true);
      f.setWallPressure(rule);
      for (int k = 0; k < 4; ++k)
        f.setDomainBc(k, kWall);
      f.setDomainBc(kYhi, kInflow, Vec<3>{1.0, 0.0, 0.0});
      f.setSolid(kAllFluid);
      if (midRun) {
        march(f, 40);
        f.beginAdapt();
        refineCorner();
        f.finishAdapt(kAllFluid);
      }
      march(f, 250);
      u[midRun ? 0 : 1] = f.velocity(0);
      div = std::max(div, f.divNormFace());
    }
    const double du = maxDiff(u[0], u[1]);
    std::printf(
        "[domain_bc] graded cavity (%zu leaves) %-6s max |u| %.4f, adapted - cold %.2e, "
        "div(uf) %.2e\n",
        u[1].size(), rule, maxAbs(u[1]), du, div);
    PECLET_AMR_CHECK(maxAbs(u[1]) <= 1.0 && div <= 1e-9 && du <= 1e-4);
  }
}

/// `setup` must make setSolid (or setDomainBc) throw a message that contains every string of
/// `says`.
void refuses(const char* what, const BO& t, const std::function<void(AmrFlow<21>&)>& setup,
             const std::vector<std::string>& says, const Sdf& sdf = kAllFluid) {
  AmrFlow<21> f;
  configure(f, t, 1.0 / 16, 0.1, 0.1);
  std::string msg;
  try {
    setup(f);
    f.setSolid(sdf);
  } catch (const std::runtime_error& e) {
    msg = e.what();
  }
  bool ok = !msg.empty();
  for (const std::string& s : says)
    ok = ok && msg.find(s) != std::string::npos;
  std::printf("[domain_bc] refusal, %-28s %s: %s\n", what, ok ? "ok" : "MISSING", msg.c_str());
  PECLET_AMR_CHECK(ok);
}

void test_refusals() {
  const BO box(IVec<3>{16, 16, 4}, 0);
  const auto walls = [](AmrFlow<21>& f) {
    for (int k = 0; k < 4; ++k)
      f.setDomainBc(k, kWall);
  };
  refuses("one periodic face", box, [](AmrFlow<21>& f) { f.setDomainBc(kXhi, kWall); },
          {"'-x' is periodic", "'+x' is not"});
  refuses("one leaf across", BO(IVec<3>{16, 16, 1}, 0),
          [](AmrFlow<21>& f) {
            f.setDomainBc(4, kWall);
            f.setDomainBc(5, kSlip);
          },
          {"'-z'", "'+z'", "at least two"});
  refuses("unbalanced inflow", box,
          [&](AmrFlow<21>& f) {
            walls(f);
            f.setDomainBc(kXlo, kInflow, Vec<3>{1.0, 0.0, 0.0});
            f.setDomainBc(kXhi, kInflow, Vec<3>{0.5, 0.0, 0.0});
          },
          {"do not balance", "'-x' 0.25", "'+x' -0.125"});
  // A solid plate across the box separates a balanced pair of faces into two unbalanced parts.
  refuses(
      "sealed inlet pocket", box,
      [&](AmrFlow<21>& f) {
        walls(f);
        f.setGhostProjection(false);
        f.setDomainBc(kXlo, kInflow, Vec<3>{1.0, 0.0, 0.0});
        f.setDomainBc(kXhi, kInflow, Vec<3>{1.0, 0.0, 0.0});
      },
      {"sealed inlet pocket", "'-x' 0.25"},
      [](const Vec<3>& x) { return std::fabs(x[0] - 0.5) - 0.13; });
  // A plate along the channel leaves two parts; the ghost projection would drop one of them.
  const Sdf plate = [](const Vec<3>& x) { return std::fabs(x[1] - 0.5) - 0.13; };
  for (const bool sampled : {false, true})
    refuses(
        sampled ? "sampled band, two parts" : "ghost projection, two parts", box,
        [&](AmrFlow<21>& f) {
          walls(f);
          f.setGhostProjection(true);
          f.setGhostSampled(sampled);
        },
        {"into 2 parts", "set_ghost_projection(False)"}, plate);
  // A ring around 12 x 4 cells: few, but they wrap through z, so they are a channel along z.
  refuses(
      "a small part that wraps", box, walls,
      {"into 2 parts", "48 cells", "wraps around", "fill such a part as solid"},
      [](const Vec<3>& x) { return std::fabs(std::hypot(x[0] - 0.5, x[1] - 0.5) - 0.2) - 0.07; });
  const Sdf atWall = [](const Vec<3>& x) { return std::hypot(x[0] - 0.5, x[1] - 0.2) - 0.11; };
  refuses(
      "explicit ghost projection", box,
      [&](AmrFlow<21>& f) {
        walls(f);
        f.setGhostProjection(true);
      },
      {"ghost projection", "'-y'"}, atWall);
  refuses(
      "sampled band", box,
      [&](AmrFlow<21>& f) {
        walls(f);
        f.setGhostProjection(true);
        f.setGhostSampled(true);
      },
      {"cut band", "'-y'"}, atWall);
  refuses("staircase velocity multigrid", box,
          [&](AmrFlow<21>& f) {
            walls(f);
            f.setVelocityMGStaircase(true);
          },
          {"'-x'", "staircase"});

  // A type is part of the operators, a velocity is not; an unbalanced new velocity is refused at
  // the step that would use it.
  AmrFlow<21> f;
  configure(f, box, 1.0 / 16, 0.1, 0.1);
  walls(f);
  f.setDomainBc(kYhi, kInflow, Vec<3>{1.0, 0.0, 0.0});
  f.setSolid(kAllFluid);
  march(f, 1);
  bool type = false, flux = false;
  try {
    f.setDomainBc(kYhi, kWall);
  } catch (const std::runtime_error& e) {
    type = std::string(e.what()).find("'+y'") != std::string::npos;
  }
  const double before = maxAbs(f.velocity(0));
  f.setDomainBc(kYhi, kInflow, Vec<3>{4.0, 0.0, 0.0});
  march(f, 1);
  const double after = maxAbs(f.velocity(0));
  f.setDomainBc(kYhi, kInflow, Vec<3>{0.0, 1.0, 0.0});
  try {
    march(f, 1);
  } catch (const std::runtime_error& e) {
    flux = std::string(e.what()).find("'+y'") != std::string::npos;
  }
  std::printf(
      "[domain_bc] after set_solid: type change refused %d, lid 1 -> 4 gives max |u| %.3f -> "
      "%.3f, unbalanced velocity refused %d\n",
      type, before, after, flux);
  PECLET_AMR_CHECK(type && flux && after > 2.0 * before);
}

/// With a plate along a channel AUTO refuses, and both halves flow with the aperture projection.
/// The same solid leaves AUTO on the ghost projection where the fluid is one part: in a box
/// periodic across the plate, and with walls when the plate has a gap. The force has a part across
/// the plate, which only the pressure of each half can balance.
void test_auto_projection() {
  const BO t(IVec<3>{16, 16, 8}, 0);
  const Sdf plate = [](const Vec<3>& x) { return std::fabs(x[1] - 0.5) - 0.13; };
  const Sdf gap = [&](const Vec<3>& x) { return std::max(plate(x), std::fabs(x[0] - 0.5) - 0.2); };
  const auto flow = [&](int ghost, bool walls, const Sdf& solid) {
    AmrFlow<21> f;
    configure(f, t, 1.0 / 16, 0.1, 0.05);
    f.setBodyForce(1.0, 0.5, 0.0);
    if (ghost >= 0)
      f.setGhostProjection(ghost > 0);
    if (walls)
      for (const int face : {kYlo, kYhi})
        f.setDomainBc(face, kWall);
    f.setSolid(solid);
    march(f, 5);
    return fieldsOf(f);
  };
  bool refused = false;
  try {
    flow(-1, true, plate);
  } catch (const std::runtime_error& e) {
    refused = std::string(e.what()).find("not chosen automatically") != std::string::npos;
  }
  const Fields both = flow(0, true, plate);
  double upper = 0.0;
  for (Index i = 0; i < t.numLeaves(); ++i)
    if (t.bounds(i)[0][1] >= 8)
      upper = std::max(upper, both[0][static_cast<std::size_t>(i)]);
  const double umax = maxAbs(both[0]);
  const bool periodic = sameBits(flow(-1, false, plate), flow(1, false, plate));
  const bool open = sameBits(flow(-1, true, gap), flow(1, true, gap));
  std::printf(
      "[domain_bc] AUTO projection: two parts refused %d (max u %.3e, upper half %.3e); one "
      "part = ghost, periodic %d, plate with a gap %d\n",
      refused, umax, upper, periodic, open);
  PECLET_AMR_CHECK(refused && periodic && open);
  PECLET_AMR_CHECK(std::fabs(upper - umax) <= 1e-9 * umax);
}

/// A plate thinner than a cell, centred in a layer of cells: those cells join the two channels in
/// the aperture geometry but not in the ghost projection, which would leave the smaller channel
/// (the one with a cylinder) without a pressure. The aperture projection gives that channel the
/// flow it has alone; AUTO and the explicit ghost projection refuse.
void test_thin_plate() {
  const int N = 24;
  const double h = 1.0 / N, yPlate = 13.5 * h;
  const BO t(IVec<3>{N, N, 4}, 0);
  const auto cylinder = [](const Vec<3>& x) { return std::hypot(x[0] - 0.5, x[1] - 0.79) - 0.09; };
  const Sdf both = [=](const Vec<3>& x) {
    return std::min(std::fabs(x[1] - yPlate) - 0.3 * h, cylinder(x));
  };
  const Sdf upper = [=](const Vec<3>& x) { return std::min(x[1] - yPlate - 0.3 * h, cylinder(x)); };
  const auto setUp = [&](AmrFlow<21>& f, const Sdf& solid) {
    configure(f, t, h, 0.05, 0.02);
    f.setMomentumMG(false);  // nu dt/h^2 = 0.6: plain BiCGStab is faster
    f.setBodyForce(1.0, 0.0, 0.0);
    f.setDomainBc(kYlo, kWall);
    f.setDomainBc(kYhi, kWall);
    f.setSolid(solid);
  };
  const auto upperMean = [&](int ghost, const Sdf& solid) {
    AmrFlow<21> f;
    if (ghost >= 0)
      f.setGhostProjection(ghost > 0);
    setUp(f, solid);
    march(f, 150);
    const std::vector<double> u = f.velocity(0);
    double sum = 0.0;
    int cells = 0;
    for (Index i = 0; i < t.numLeaves(); ++i)
      if (f.isFluid(i) && t.bounds(i)[0][1] > 13) {
        sum += u[static_cast<std::size_t>(i)];
        ++cells;
      }
    return sum / cells;
  };
  const double withBoth = upperMean(0, both), alone = upperMean(0, upper);
  int refused = 0;
  for (const bool automatic : {false, true}) {
    AmrFlow<21> f;
    if (!automatic)
      f.setGhostProjection(true);
    try {
      setUp(f, both);
    } catch (const std::runtime_error& e) {
      refused += std::string(e.what()).find("set_ghost_projection(False)") != std::string::npos;
    }
  }
  std::printf(
      "[domain_bc] thin plate: mean u of the upper channel %.4e, alone %.4e (%+.2e); "
      "ghost projection and AUTO refused %d of 2\n",
      withBoth, alone, withBoth / alone - 1.0, refused);
  PECLET_AMR_CHECK(std::fabs(withBoth / alone - 1.0) <= 1e-3);
  PECLET_AMR_CHECK(refused == 2);
}

/// Sealed pockets in a box with walls. One trapped cell inside a sphere: the explicit ghost
/// projection is accepted and the flow outside is that around the full sphere. A box-shaped pocket
/// of 4 x 4 x 4 cells is still pinned, one of 4 x 4 x 5 is not.
void test_pocket_limit() {
  const double h = 1.0 / 16;
  const BO t(IVec<3>{16, 16, 16}, 0);
  const auto fluidCells = [&](int ghost, const Sdf& solid, Fields& out) {
    AmrFlow<21> f;
    configure(f, t, h, 0.05, 0.02);
    f.setMomentumMG(false);
    f.setBodyForce(1.0, 0.5, 0.0);
    if (ghost >= 0)
      f.setGhostProjection(ghost > 0);
    f.setDomainBc(kYlo, kWall);
    f.setDomainBc(kYhi, kWall);
    f.setSolid(solid);
    march(f, 10);
    out = fieldsOf(f);
    int cells = 0;
    for (Index i = 0; i < t.numLeaves(); ++i)
      cells += f.isFluid(i);
    return cells;
  };
  const auto r = [h](const Vec<3>& x) {
    return std::hypot(x[0] - 8.5 * h, x[1] - 8.5 * h, x[2] - 8.5 * h);
  };
  const Sdf full = [=](const Vec<3>& x) { return r(x) - 3.2 * h; };
  const Sdf hollow = [=](const Vec<3>& x) { return std::max(full(x), 0.6 * h - r(x)); };
  Fields a, b;
  int trapped = -1;
  try {
    trapped = fluidCells(1, hollow, a) - fluidCells(1, full, b);
  } catch (const std::runtime_error& e) {
    std::printf("[domain_bc] trapped cell: %s\n", e.what());
  }
  double du = trapped < 0 ? 1e300 : 0.0;
  for (Index i = 0; trapped >= 0 && i < t.numLeaves(); ++i) {
    const auto lo = t.bounds(i)[0];
    if (lo[0] != 8 || lo[1] != 8 || lo[2] != 8)
      for (std::size_t c = 0; c < 3; ++c)
        du = std::max(
            du, std::fabs(a[c][static_cast<std::size_t>(i)] - b[c][static_cast<std::size_t>(i)]));
  }
  // A pocket of 4 x 4 x nz cells in a solid box whose sides, like those of the pocket, are cell
  // faces.
  const auto boxShell = [h](int nz) -> Sdf {
    return [=](const Vec<3>& x) {
      const double half = 0.5 * nz * h;
      const double dx = std::fabs(x[0] - 8 * h), dy = std::fabs(x[1] - 8 * h);
      const double dz = std::fabs(x[2] - 6 * h - half);
      return std::max(std::max({dx - 4 * h, dy - 4 * h, dz - half - 2 * h}),
                      std::min({2 * h - dx, 2 * h - dy, half - dz}));
    };
  };
  std::array<bool, 2> isGhost{};
  for (const int nz : {4, 5}) {
    Fields atAuto, atGhost;
    try {
      fluidCells(-1, boxShell(nz), atAuto);  // refuses 80 cells, as the explicit request does
      fluidCells(1, boxShell(nz), atGhost);
      isGhost[static_cast<std::size_t>(nz - 4)] = sameBits(atAuto, atGhost);
    } catch (const std::runtime_error&) {
    }
  }
  std::printf(
      "[domain_bc] pocket limit: %d trapped cell, outside it max du %.1e of %.3e; ghost "
      "projection with 64 cells %d, with 80 %d\n",
      trapped, du, trapped < 0 ? 0.0 : maxAbs(b[0]), isGhost[0], isGhost[1]);
  PECLET_AMR_CHECK(trapped == 1 && du <= 1e-10);
  PECLET_AMR_CHECK(isGhost[0] && !isGhost[1]);
}

/// The same velocity through all six faces is an exact steady flow on any mesh. The mesh is graded
/// at a corner of the box; the fluxes balance although the faces carry leaves of two sizes.
void test_uniform_through_all_faces() {
  const double h = 1.0 / 16;
  BO t(IVec<3>{8, 8, 4}, 1);
  t.refineIf([](BO::Code c, unsigned) {
    const auto b = BO::M::from_code(c).decode();
    return b[0] >= 10 && b[1] >= 10;
  });
  t.balance2to1();
  for (const char* rule : {"linear", "copy"}) {
    AmrFlow<21> f;
    configure(f, t, h, 0.05, 0.03);
    f.setWallPressure(rule);
    const Vec<3> u{0.7, -0.4, 0.3};
    for (int k = 0; k < 6; ++k)
      f.setDomainBc(k, kInflow, u);
    f.setSolid(kAllFluid);
    for (int d = 0; d < 3; ++d)
      f.setVelocity(d, std::vector<double>(static_cast<std::size_t>(t.numLeaves()), u[d]));
    march(f, 5);
    double e = 0.0;
    for (int d = 0; d < 3; ++d)
      for (const double v : f.velocity(d))
        e = std::max(e, std::fabs(v - u[d]));
    std::printf(
        "[domain_bc] uniform flow through six faces, %lld leaves, %-6s max |u - U| = %.1e, "
        "max |p| = %.1e\n",
        static_cast<long long>(t.numLeaves()), rule, e, maxAbs(f.pressure()));
    PECLET_AMR_CHECK(e <= 1e-12 && maxAbs(f.pressure()) <= 1e-12);
  }
}

/// One layer of coarse cells between each wall and the refined interior. The seam split of the
/// quadratic C/F scheme acts on the face behind such a cell; here that face is the wall, whose flux
/// is prescribed. And no term may read a cell behind the wall.
void test_seam_beside_wall() {
  BO t(IVec<3>{8, 8, 8}, 1);
  t.refineIf([](BO::Code c, unsigned) {
    const auto b = BO::M::from_code(c).decode();
    return b[0] >= 2 && b[0] < 14 && b[1] >= 2 && b[1] < 14 && b[2] >= 2 && b[2] < 14;
  });
  t.balance2to1();
  AmrFlow<21> f;
  configure(f, t, 1.0 / 16, 0.05, 0.03);
  for (int k = 0; k < 6; ++k)
    f.setDomainBc(k, kWall);
  f.setSolid(kAllFluid);
  const Index n = t.numLeaves();
  for (int d = 0; d < 3; ++d) {
    std::vector<double> u(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i) {
      const auto b = t.bounds(i)[0];
      u[static_cast<std::size_t>(i)] = std::sin(0.9 * b[0] + 1.7 * b[1] - 0.6 * b[2] + d);
    }
    f.setVelocity(d, u);
  }
  f.project(200);
  const auto T = f.faceTopology();
  const auto uf = f.faceField();
  double wall = 0.0;
  int faces = 0;
  for (std::size_t k = 0; k < uf.size(); ++k)
    if (T.nbr[k] >= n) {
      wall = std::max(wall, std::fabs(uf[k]));
      ++faces;
    }
  std::printf(
      "[domain_bc] seam beside a wall, %lld leaves, %d wall faces: max |uf| there %.1e, "
      "|div uf| %.1e\n",
      static_cast<long long>(n), faces, wall, f.divNormFace());
  PECLET_AMR_CHECK(faces == 6 * 64);
  PECLET_AMR_CHECK(wall <= 1e-14);
  PECLET_AMR_CHECK(f.divNormFace() <= 1e-9);
}

/// The fluxes in the message of an unbalanced box are complete: the outflow velocity computed from
/// them balances. The solid covers part of the inlet, so the open areas differ.
void test_balance_from_message() {
  const BO t(IVec<3>{16, 16, 16}, 0);
  const auto attempt = [&](double out) {
    AmrFlow<21> f;
    configure(f, t, 1.0 / 16, 0.1, 0.05);
    f.setGhostProjection(false);
    f.setDomainBc(kXlo, kInflow, Vec<3>{1.0, 0.0, 0.0});
    f.setDomainBc(kXhi, kInflow, Vec<3>{out, 0.0, 0.0});
    for (int k = 2; k < 6; ++k)
      f.setDomainBc(k, kWall);
    try {
      f.setSolid([](const Vec<3>& x) { return std::hypot(x[0], x[1] - 0.5, x[2] - 0.5) - 0.23; });
    } catch (const std::runtime_error& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  const std::string msg = attempt(1.0);
  const auto lo = msg.find("'-x' "), hi = msg.find("'+x' ");
  PECLET_AMR_CHECK(lo != std::string::npos && hi != std::string::npos);
  if (lo == std::string::npos || hi == std::string::npos)
    return;
  const double out = -std::stod(msg.substr(lo + 5)) / std::stod(msg.substr(hi + 5));
  const std::string second = attempt(out);
  std::printf("[domain_bc] outflow velocity %.17g from the message: %s\n", out,
              second.empty() ? "balances" : second.c_str());
  PECLET_AMR_CHECK(second.empty());
}

/// A setSolid that throws leaves no operator: step refuses instead of running on a half-built one,
/// a face may change its type again, and the next setSolid gives the solver a fresh one has.
void test_failed_set_solid() {
  const double h = 1.0 / 16;
  const BO t(IVec<3>{16, 16, 4}, 0);
  const auto plug = [&](AmrFlow<21>& f) {
    configure(f, t, h, 0.1, 0.05);
    f.setGhostProjection(false);
    f.setDomainBc(kXlo, kInflow, Vec<3>{1.0, 0.0, 0.0});
    f.setDomainBc(kXhi, kInflow, Vec<3>{1.0, 0.0, 0.0});
    f.setDomainBc(kYlo, kWall);
    f.setDomainBc(kYhi, kWall);
  };
  AmrFlow<21> f, fresh;
  plug(f);
  f.setSolid(kAllFluid);
  march(f, 1);
  bool threw = false, refused = false;
  try {
    f.setSolid([](const Vec<3>& x) { return std::fabs(x[0] - 0.5) - 0.13; });
  } catch (const std::runtime_error&) {
    threw = true;
  }
  try {
    march(f, 1);
  } catch (const std::runtime_error& e) {
    refused = std::string(e.what()).find("no cut-cell operator") != std::string::npos;
  }
  PECLET_AMR_CHECK(threw && refused);
  if (!refused)
    return;
  f.setDomainBc(kYhi, kSlip);
  f.setSolid(kAllFluid);
  march(f, 3);
  plug(fresh);
  fresh.setDomainBc(kYhi, kSlip);
  fresh.setSolid(kAllFluid);
  march(fresh, 3);
  const bool same = sameBits(fieldsOf(f), fieldsOf(fresh));
  std::printf("[domain_bc] failed setSolid: step refused %d, next setSolid as a fresh solver %d\n",
              refused, same);
  PECLET_AMR_CHECK(same);
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  test_poiseuille();
  test_half_channel();
  test_cube_faces();
  test_at_rest();
  test_first_step_and_restart();
  test_cut_at_wall();
  test_graded();
  test_refusals();
  test_auto_projection();
  test_thin_plate();
  test_pocket_limit();
  test_uniform_through_all_faces();
  test_seam_beside_wall();
  test_balance_from_message();
  test_failed_set_solid();
  Kokkos::finalize();
  PECLET_AMR_RETURN_TEST_RESULT();
}
