// Per-face domain boundary conditions of the pressure operator (peclet::amr::DomainFaces,
// docs/amr_domain_bc.md §4.2 Laplacian and §4.7; work order WO1):
//   (1) the host and the device assembly give the same operator, array by array, for every mix of
//       periodic, Neumann and Dirichlet faces, on every multigrid level, and the assembled rows
//       equal an independent count of the boundary terms;
//   (2) the `bool periodic` spelling is all-periodic / all-Dirichlet, bit for bit;
//   (3) a manufactured Poisson problem converges at second order, uniform and graded;
//   (4) MG-PCG needs at most 1.5x the iterations of the periodic problem at 64^3.
//
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <vector>

#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/multigrid.hpp"
#include "peclet/amr/pcg.hpp"
#include "peclet/amr/poisson.hpp"
#include "test_util.hpp"

using namespace peclet::core;
using namespace peclet::amr;

namespace {

constexpr unsigned kBits = 21;
using BO = BlockOctree<3, kBits>;
using Code = BO::Code;
using M = BO::M;
using AP = AmrPoisson<3, kBits>;
using MG = Multigrid<3, kBits>;

constexpr DomainFace P = DomainFace::Periodic;
constexpr DomainFace N = DomainFace::Neumann;
constexpr DomainFace D = DomainFace::Dirichlet;

// The mixed case of (3) and (4). Both orders of N and D occur, so a swap of the - and + faces of
// an axis fails the manufactured problem.
const DomainFaces kMixed{{D, N, N, D, P, P}};

constexpr auto kOpen = [](const Vec<3>&, int) { return 1.0; };

template <class V>
auto down(const V& d) {
  std::vector<typename V::non_const_value_type> h(d.extent(0));
  auto m = Kokkos::create_mirror_view(d);
  Kokkos::deep_copy(m, d);
  for (std::size_t i = 0; i < h.size(); ++i)
    h[i] = m(i);
  return h;
}

void setDev(View<double> v, const std::vector<double>& h) {
  auto m = Kokkos::create_mirror_view(v);
  for (std::size_t i = 0; i < h.size(); ++i)
    m(i) = h[i];
  Kokkos::deep_copy(v, m);
}

std::vector<double> randomField(Index n) {
  std::vector<double> v(static_cast<std::size_t>(n));
  std::uint64_t s = 0x9e3779b97f4a7c15ULL;
  for (auto& x : v) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    x = static_cast<double>((s >> 11) & 0xFFFFF) / static_cast<double>(0x100000) - 0.5;
  }
  return v;
}

enum class Mesh { Uniform, Interior, AtWalls };

// Unit box with n finest cells per axis. Uniform: every leaf at level 0. The graded meshes have
// level-1 cells and one level-0 patch: the middle half of the box, or the octant at the origin,
// which lies against the -x, -y and -z faces.
BO makeMesh(Index n, Mesh kind) {
  BO t(IVec<3>{n / 8, n / 8, n / 8}, 3);
  for (int k = 0; k < 2; ++k)
    t.refineIf([](Code, unsigned l) { return l > 1; });
  const auto lo = static_cast<typename BO::Coord>(kind == Mesh::Interior ? n / 4 : 0);
  const auto hi = static_cast<typename BO::Coord>(kind == Mesh::Interior ? 3 * n / 4 : n / 2);
  t.refineIf([&](Code c, unsigned l) {
    if (kind == Mesh::Uniform)
      return l > 0;
    const auto o = M::from_code(c).decode();
    bool in = true;
    for (int d = 0; d < 3; ++d)
      in = in && o[d] >= lo && o[d] < hi;
    return in;
  });
  t.balance2to1();
  return t;
}

Vec<3> centre(const BO& t, Index i, double h0) {
  const auto o = M::from_code(t.code(i)).decode();
  const double half = 0.5 * static_cast<double>(Index(1) << t.level(i));
  return {(static_cast<double>(o[0]) + half) * h0, (static_cast<double>(o[1]) + half) * h0,
          (static_cast<double>(o[2]) + half) * h0};
}

// ---- (1) host == device == matrix-free, and all == an independent count of the boundary terms
// ----------------
void checkOperators(const char* name, const BO& t, const Vec<3>& h0, const DomainFaces& faces,
                    bool immersedWall) {
  auto open = [](const Vec<3>& x, int axis) {
    return 0.5 + 0.45 * std::sin(0.7 * x[0] + 1.1 * x[1] - 0.9 * x[2] + 0.3 * axis);
  };
  AmrMultigrid<3, kBits> host;
  host.build(t, h0);
  host.setOpenness(open);
  host.setDomainFaces(faces);
  host.setImmersedWall(immersedWall);
  MG dev;
  dev.build(t, h0, open, faces, immersedWall);
  PECLET_AMR_CHECK_EQ(host.numLevels(), dev.numLevels());

  int arrays = 0, applies = 0, matfree = 0, counts = 0;
  for (std::size_t L = 0; L < host.numLevels(); ++L) {
    const AP& ap = host.op(L);
    const auto H = ap.assembleFv();
    const FvOp& op = dev.op(L);
    arrays += (H.start != down(op.faceStart)) + (H.nbr != down(op.faceNbr)) +
              (H.coef != down(op.faceW)) + (H.invVol != down(op.invVol)) +
              (H.bcDiag != down(op.bcDiag));

    const std::vector<double> x = randomField(ap.numLeaves());
    std::vector<double> hx;
    ap.applyFvShared(x, hx);
    View<double> dx("x", x.size()), dLx("Lx", x.size());
    setDev(dx, x);
    applyFv(op, View<const double>(dx), dLx);
    const std::vector<double> lx = down(dLx);
    double scale = 0.0, diff = 0.0;
    for (std::size_t i = 0; i < hx.size(); ++i) {
      scale = std::max(scale, std::fabs(hx[i]));
      diff = std::max(diff, std::fabs(hx[i] - lx[i]));
    }
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    applies += diff > 1e-12 * scale;  // FMA contraction of the per-row sums
#else
    applies += diff != 0.0;
#endif

    // The matrix-free paths: applyLaplacian, residual, and a Gauss-Seidel sweep, which leaves u
    // unchanged where u solves L u = rhs.
    std::vector<double> mf, res, gs = x;
    ap.applyLaplacian(x, mf);
    ap.residual(x, hx, res);
    ap.gaussSeidel(gs, hx, 1);
    double dl = 0.0, dr = 0.0, dg = 0.0;
    for (std::size_t i = 0; i < hx.size(); ++i) {
      dl = std::max(dl, std::fabs(mf[i] - hx[i]));
      dr = std::max(dr, std::fabs(res[i]));
      dg = std::max(dg, std::fabs(gs[i] - x[i]));
    }
    matfree += (dl > 1e-13 * scale) + (dr > 1e-13 * scale) + (dg > 1e-12);
    PECLET_AMR_CHECK_EQ(ap.singular(), std::all_of(H.bcDiag.begin(), H.bcDiag.end(),
                                                   [](double b) { return b == 0.0; }));

    if (L == 0) {  // the quadratic coarse/fine flux: matrix-free against L plus the stencil delta
      std::vector<double> lq;
      ap.applyLaplacianQuad(x, lq);
      const auto qs = down(dev.quadStart()), qc = down(dev.quadSlot());
      const auto qw = down(dev.quadCoef());
      double dq = 0.0;
      for (std::size_t i = 0; i < hx.size(); ++i) {
        double v = hx[i];
        for (Index k = qs[i]; k < qs[i + 1]; ++k)
          v += qw[static_cast<std::size_t>(k)] *
               x[static_cast<std::size_t>(qc[static_cast<std::size_t>(k)])];
        dq = std::max(dq, std::fabs(lq[i] - v));
      }
      matfree += dq > 1e-13 * scale;
    }

    // Independent of faceType(): the leaf's own box decides which domain faces it touches.
    if (immersedWall)
      continue;
    for (Index i = 0; i < ap.numLeaves(); ++i) {
      const auto o = M::from_code(ap.octree().code(i)).decode();
      const long s = 1L << ap.octree().level(i);
      double bc = 0.0;
      for (int a = 0; a < 3; ++a) {
        const double g = ap.cellVolume(i) / (ap.cellWidth(i, a) * 0.5 * ap.cellWidth(i, a));
        if (o[a] == 0 && faces.type[2 * a] == D)
          bc += ap.faceOpenness(i, a, -1) * g;
        if (static_cast<long>(o[a]) + s == static_cast<long>(ap.fineExt()[a]) &&
            faces.type[2 * a + 1] == D)
          bc += ap.faceOpenness(i, a, +1) * g;
      }
      counts += std::fabs(bc - H.bcDiag[static_cast<std::size_t>(i)]) > 1e-13 * std::fabs(bc);
    }
  }
  std::printf(
      "  [%-22s] levels %zu: differing arrays %d, applies %d, matrix-free %d, boundary rows %d\n",
      name, host.numLevels(), arrays, applies, matfree, counts);
  PECLET_AMR_CHECK_EQ(arrays, 0);
  PECLET_AMR_CHECK_EQ(applies, 0);
  PECLET_AMR_CHECK_EQ(matfree, 0);
  PECLET_AMR_CHECK_EQ(counts, 0);
}

// ---- (2) the bool spelling, and the refused combination ----------------------------------------
void checkBool() {
  const BO t = makeMesh(16, Mesh::AtWalls);
  for (const bool periodic : {true, false}) {
    AP a, b;
    a.init(t, 1.0 / 16);
    b.init(t, 1.0 / 16);
    a.setPeriodic(periodic);
    b.setDomainFaces(DomainFaces::uniform(periodic ? P : D));
    const auto A = a.assembleFv(), B = b.assembleFv();
    PECLET_AMR_CHECK(A.start == B.start && A.nbr == B.nbr && A.coef == B.coef);
    PECLET_AMR_CHECK(A.bcDiag == B.bcDiag);
    PECLET_AMR_CHECK_EQ(a.periodic(), periodic);
  }
  AP c;
  c.init(t, 1.0 / 16);
  bool threw = false;
  try {
    c.setDomainFaces(DomainFaces{{N, N, P, N, P, P}});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  PECLET_AMR_CHECK(threw);
}

// ---- (3) manufactured problem ------------------------------------------------------------------
struct Problem {
  DomainFaces faces;
  bool singular;
  double (*u)(const Vec<3>&);
  double (*lap)(const Vec<3>&);
};

// x: u = 0 at 0, du/dx = 0 at 1; y: du/dy = 0 at 0, u = 0 at 1; z periodic.
double uMixed(const Vec<3>& x) {
  return std::sin(0.5 * M_PI * x[0]) * std::cos(0.5 * M_PI * x[1]) *
         (1.0 + 0.5 * std::sin(2.0 * M_PI * x[2]));
}
double lapMixed(const Vec<3>& x) {
  const double k2 = 0.5 * M_PI * M_PI, s = 0.5 * std::sin(2.0 * M_PI * x[2]);
  return -std::sin(0.5 * M_PI * x[0]) * std::cos(0.5 * M_PI * x[1]) *
         (k2 * (1.0 + s) + 4.0 * M_PI * M_PI * s);
}
// du/dn = 0 on the x and y faces, z periodic: singular.
double uClosed(const Vec<3>& x) {
  return std::cos(M_PI * x[0]) * std::cos(2.0 * M_PI * x[1]) + std::sin(2.0 * M_PI * x[2]);
}
double lapClosed(const Vec<3>& x) {
  const double p2 = M_PI * M_PI;
  return -5.0 * p2 * std::cos(M_PI * x[0]) * std::cos(2.0 * M_PI * x[1]) -
         4.0 * p2 * std::sin(2.0 * M_PI * x[2]);
}

// Volume-weighted L2 error of the discrete solution (mean removed when singular). `quad` solves
// with the quadratic coarse/fine flux.
double solveError(const Problem& p, Index n, Mesh kind, bool quad) {
  const BO t = makeMesh(n, kind);
  const double h0 = 1.0 / static_cast<double>(n);
  MG mg;
  mg.build(t, peclet::amr::detail::filledVec<3>(h0), kOpen, p.faces);
  mg.setRemoveMean(p.singular);
  const Index nl = t.numLeaves();
  std::vector<double> ex(static_cast<std::size_t>(nl)), rhs(ex.size()), vol(ex.size());
  double b2 = 0.0;
  for (Index i = 0; i < nl; ++i) {
    const Vec<3> c = centre(t, i, h0);
    const auto k = static_cast<std::size_t>(i);
    ex[k] = p.u(c);
    rhs[k] = p.lap(c);
    vol[k] = std::pow(h0 * static_cast<double>(Index(1) << t.level(i)), 3);
    b2 += rhs[k] * rhs[k];
  }
  std::vector<double> x;
  if (quad) {
    setDev(mg.b(0), rhs);
    Kokkos::deep_copy(mg.x(0), 0.0);
    // The deferred correction gains a factor 0.66 per pass at worst (mixed faces, patch at the
    // walls).
    const double r = mg.solveQuad(/*outer=*/120);
    PECLET_AMR_CHECK(p.singular || r < 1e-9 * std::sqrt(b2));
    x = down(mg.x(0));
  } else {
    PCG<3, kBits> pcg;
    pcg.setSingular(p.singular);
    View<double> dx("x", ex.size()), db("b", ex.size());
    setDev(db, rhs);
    const auto R = pcg.solve(mg, dx, View<const double>(db), 100, 1e-11);
    PECLET_AMR_CHECK(R.res <= 1e-11 * R.res0);
    x = down(dx);
  }
  double mean = 0.0, V = 0.0, e2 = 0.0;
  for (std::size_t i = 0; i < ex.size(); ++i) {
    mean += vol[i] * (x[i] - ex[i]);
    V += vol[i];
  }
  mean = p.singular ? mean / V : 0.0;
  for (std::size_t i = 0; i < ex.size(); ++i)
    e2 += vol[i] * (x[i] - ex[i] - mean) * (x[i] - ex[i] - mean);
  return std::sqrt(e2 / V);
}

double order(const char* name, const Problem& p, Mesh kind, bool quad) {
  const double e16 = solveError(p, 16, kind, quad), e32 = solveError(p, 32, kind, quad),
               e64 = solveError(p, 64, kind, quad);
  std::printf("  [%-34s] L2 %.3e %.3e %.3e  order %.3f %.3f\n", name, e16, e32, e64,
              std::log2(e16 / e32), std::log2(e32 / e64));
  return std::min(std::log2(e16 / e32), std::log2(e32 / e64));
}

// ---- (4) MG-PCG iterations at 64^3 -------------------------------------------------------------
// The right-hand side is L of a random field, so every error mode is present.
int iterations(const char* name, const BO& t, const DomainFaces& faces, bool singular) {
  MG mg;
  mg.build(t, peclet::amr::detail::filledVec<3>(1.0 / 64), kOpen, faces);
  mg.setRemoveMean(singular);
  PCG<3, kBits> pcg;
  pcg.setSingular(singular);
  const auto n = static_cast<std::size_t>(t.numLeaves());
  View<double> u("u", n), b("b", n), x("x", n);
  setDev(u, randomField(t.numLeaves()));
  applyFv(mg.op(0), View<const double>(u), b);
  const auto R = pcg.solve(mg, x, View<const double>(b), 200, 1e-10);
  std::printf("  [%-34s] %d iterations, residual %.2e\n", name, R.iters, R.res / R.res0);
  PECLET_AMR_CHECK(R.res <= 1e-10 * R.res0);
  return R.iters;
}

void run() {
  std::printf("(1) host and device operators\n");
  const BO graded = makeMesh(16, Mesh::AtWalls);
  const Vec<3> cube{1.0 / 16, 1.0 / 16, 1.0 / 16}, box{1.0 / 16, 1.5 / 16, 0.75 / 16};
  checkOperators("DN ND PP", graded, cube, kMixed, false);
  checkOperators("DN ND PP, box cells", graded, box, kMixed, false);
  checkOperators("PP DD NN", graded, cube, DomainFaces{{P, P, D, D, N, N}}, false);
  checkOperators("ND NN DN", graded, box, DomainFaces{{N, D, N, N, D, N}}, false);
  checkOperators("NN NN NN", graded, cube, DomainFaces::uniform(N), false);
  checkOperators("DD DD DD", graded, cube, DomainFaces::uniform(D), false);
  checkOperators("PP PP PP", graded, cube, DomainFaces{}, false);
  checkOperators("PP PP PP, immersed wall", graded, cube, DomainFaces{}, true);
  checkOperators("DN ND PP, immersed wall", graded, cube, kMixed, true);

  checkBool();

  std::printf("(3) order\n");
  const Problem mixed{kMixed, false, uMixed, lapMixed};
  const Problem closed{DomainFaces{{N, N, N, N, P, P}}, true, uClosed, lapClosed};
  PECLET_AMR_CHECK(order("mixed, uniform", mixed, Mesh::Uniform, false) >= 1.9);
  PECLET_AMR_CHECK(order("closed, uniform", closed, Mesh::Uniform, false) >= 1.9);
  order("mixed, interior patch, standard", mixed, Mesh::Interior, false);
  PECLET_AMR_CHECK(order("mixed, interior patch, quadratic", mixed, Mesh::Interior, true) >= 1.9);
  order("closed, interior patch, standard", closed, Mesh::Interior, false);
  PECLET_AMR_CHECK(order("closed, interior patch, quadratic", closed, Mesh::Interior, true) >= 1.9);
  // The patch lies against non-periodic faces: a coarse cell there has one tangential neighbour.
  order("mixed, patch at walls, standard", mixed, Mesh::AtWalls, false);
  PECLET_AMR_CHECK(order("mixed, patch at walls, quadratic", mixed, Mesh::AtWalls, true) >= 1.9);
  order("closed, patch at walls, standard", closed, Mesh::AtWalls, false);
  PECLET_AMR_CHECK(order("closed, patch at walls, quadratic", closed, Mesh::AtWalls, true) >= 1.9);

  std::printf("(4) MG-PCG at 64^3\n");
  for (const Mesh kind : {Mesh::Uniform, Mesh::AtWalls}) {
    const BO t = makeMesh(64, kind);
    const char* m = kind == Mesh::Uniform ? "uniform" : "graded";
    std::printf(" %s, %lld cells\n", m, static_cast<long long>(t.numLeaves()));
    const int ref = iterations("periodic", t, DomainFaces{}, true);
    const int mix = iterations("DN ND PP", t, kMixed, false);
    const int ends = iterations("DD NN NN", t, DomainFaces{{D, D, N, N, N, N}}, false);
    const int shut = iterations("NN NN NN", t, DomainFaces::uniform(N), true);
    PECLET_AMR_CHECK(2 * mix <= 3 * ref);
    PECLET_AMR_CHECK(2 * ends <= 3 * ref);
    PECLET_AMR_CHECK(2 * shut <= 3 * ref);
  }
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  run();
  PECLET_AMR_RETURN_TEST_RESULT();
}
