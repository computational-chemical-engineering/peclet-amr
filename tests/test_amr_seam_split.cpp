// The face value of the quadratic C/F scheme at and beside 2:1 seams (cf_scheme.hpp), against the
// rules of docs/amr_seam_tangential_split.md, assembled here a second time.
//
//  (S-G10) D and the uf overlay of the builders equal an INDEPENDENT assembly, entry by entry, on a
//          box, a staircase, a one-cell middle level and random three-level meshes, with and
//          without withheld cells, solid samples and closed faces (seam_rules.hpp).
//  (S-G11) The source of the odd-even pressure mode at a straight seam: y^T D U for a smooth
//          solenoidal U, with y the two null vectors of D^T at such a seam. An error there of
//          O(h^2) per area gives an O(1) pressure error, because D weighs that mode with h^2 only.
//          The order gate of amr_cf_vector cannot see this.
//  And: no cross term where the level jumps by two (possible at a periodic face).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/cf_scheme.hpp"
#include "peclet/amr/poisson.hpp"
#include "peclet/core/common/types.hpp"
#include "seam_rules.hpp"
#include "test_util.hpp"

using namespace peclet::core;
using namespace peclet::amr;

namespace {

using namespace peclet::amr::seamtest;

/// Refine from one root cell: a leaf of level l > 0 is split where `split(lo, l)`; 2:1 balanced.
template <class Split>
Mesh makeMesh(long N, Split&& split, Vec<3> aspect = Vec<3>{1.0, 1.0, 1.0}) {
  unsigned L = 0;
  while ((1L << L) < N)
    ++L;
  BO t(IVec<3>{1, 1, 1}, L);
  for (unsigned k = L; k > 0; --k)
    t.refineIf([&](Code c, unsigned l) {
      if (l != k)
        return false;
      const auto o = BO::M::from_code(c).decode();
      return static_cast<bool>(
          split(P3{static_cast<long>(o[0]), static_cast<long>(o[1]), static_cast<long>(o[2])},
                static_cast<int>(l)));
    });
  t.balance2to1();
  Vec<3> h0;
  for (int d = 0; d < 3; ++d)
    h0[d] = aspect[d] / static_cast<double>(N);
  return meshOf(t, N, h0);
}

/// Largest entry difference {uf overlay, h*D} between the builders and the rules.
std::array<double, 2> compare(const Mesh& m, Rules& R) {
  auto reg = [&](Index i) { return m.regular[static_cast<std::size_t>(i)] != 0; };
  auto flu = [&](Index i) { return m.fluid[static_cast<std::size_t>(i)] != 0; };
  const CfUfDelta U = buildCfUfDelta(m.ap, m.t, reg, flu, CfScheme::quadratic);
  const CfCompCsr D = buildCfDivDelta(m.ap, m.t, U);
  std::array<double, 2> err{};
  std::size_t slot = 0;
  auto largest = [](const Row& r, double& e) {
    for (const auto& [c, v] : r)
      e = std::max(e, std::fabs(v));
  };
  for (Index i = 0; i < m.t.numLeaves(); ++i) {
    std::array<Row, 3> row;
    const auto ki = static_cast<std::size_t>(i);
    const double Li = static_cast<double>(1L << m.lev[ki]);
    m.ap.forEachFaceFull(i, [&](Index j, int a, int s, double, double, double) {
      Row d = R.delta(i, j, a, s);
      const auto kj = static_cast<std::size_t>(j);
      const bool own = m.lev[ki] <= m.lev[kj];
      const auto kf = own ? ki : kj;  // the finer cell owns the face
      const double Lf = static_cast<double>(1L << m.lev[kf]);
      const double al = m.faceOpen(m.lo[kf], 1L << m.lev[kf], a, own ? s : -s);
      // h_a * area / V = (face width / cell width)^2 / cell width, in finest cells.
      Rules::add(row[static_cast<std::size_t>(a)], d, al * s * (Lf / Li) * (Lf / Li) / Li);
      for (Index k = U.vel.start[slot]; k < U.vel.start[slot + 1]; ++k) {
        const auto kk = static_cast<std::size_t>(k);
        PECLET_AMR_CHECK(U.vel.comp[kk] == a);
        d[U.vel.slot[kk]] -= U.vel.coef[kk];
      }
      largest(d, err[0]);
      ++slot;
    });
    for (Index k = D.start[ki]; k < D.start[ki + 1]; ++k) {
      const auto kk = static_cast<std::size_t>(k);
      row[static_cast<std::size_t>(D.comp[kk])][D.slot[kk]] -= D.coef[kk] * m.h0[D.comp[kk]];
    }
    for (const auto& r : row)
      largest(r, err[1]);
  }
  PECLET_AMR_CHECK(slot + 1 == U.vel.start.size());
  return err;
}

void entryByEntry() {
  struct Case {
    const char* name;
    Mesh m;
  };
  std::vector<Case> cases;
  auto box = [](const P3& p, int l) {
    if (l > 1)
      return true;
    return p[0] >= 4 && p[0] < 10 && p[1] >= 4 && p[1] < 12 && p[2] >= 6 && p[2] < 12;
  };
  cases.push_back({"box", makeMesh(16, box)});
  cases.push_back({"box, anisotropic", makeMesh(16, box, Vec<3>{1.0, 0.5, 1.7})});
  cases.push_back({"staircase", makeMesh(32, [](const P3& p, int l) {
                     return l > 1 || (p[0] + p[1] >= 14 && p[0] + p[1] < 34);
                   })});
  // Level 2 | one cell of level 1 | level 0, along x.
  cases.push_back({"one-cell middle level", makeMesh(32, [](const P3& p, int l) {
                     return l > 2 || (l == 2 && p[0] >= 8 && p[0] < 24) ||
                            (l == 1 && p[0] >= 10 && p[0] < 22);
                   })});
  for (std::uint64_t seed : {1u, 2u, 3u})
    cases.push_back({"three levels, random", makeMesh(32, [seed](const P3& p, int l) {
                       // The outer layer stays at level 2: balance2to1 does not look across the
                       // periodic faces.
                       for (long q : p)
                         if (l == 2 && (q < 4 || q >= 28))
                           return false;
                       return l > 2 || hashPos(p, seed + 10 * static_cast<std::uint64_t>(l)) % 100 <
                                           (l == 2 ? 45u : 25u);
                     })});
  Census all;
  std::printf("  %-24s %-9s %8s | %9s %9s | cross yes/no, delta_tt 1/2/3/none, same/middle/both\n",
              "S-G10", "gates", "leaves", "uf", "h D");
  for (auto& c : cases) {
    Mesh& m = c.m;
    for (int gates = 0; gates < 3; ++gates) {
      if (gates == 1)  // withheld cells and solid samples
        for (std::size_t i = 0; i < m.lo.size(); ++i) {
          m.fluid[i] = hashPos(m.lo[i], 77) % 40 != 0;
          m.regular[i] = m.fluid[i] && hashPos(m.lo[i], 78) % 15 != 0;
        }
      m.ap.init(m.t, m.h0);
      if (gates == 2) {  // and closed or nearly closed faces, one value per face position
        m.open = [](const P3& c, int a) {
          return hashPos(c, 79 + static_cast<std::uint64_t>(a)) % 25 == 0 ? 0.3 : 0.9;
        };
        m.ap.buildOpenness([&m](const Vec<3>& x, int a) {
          P3 q{};
          for (int d = 0; d < 3; ++d) {
            const long k = std::lround(2.0 * x[d] / m.h0[d]);
            q[static_cast<std::size_t>(d)] = ((k % (2 * m.N)) + 2 * m.N) % (2 * m.N);
          }
          return m.open(q, a);
        });
      }
      Rules R{m};
      const auto e = compare(m, R);
      const Census& n = R.n;
      std::printf("  %-24s %-9s %8lld | %9.2e %9.2e | %ld/%ld  %ld/%ld/%ld/%ld  %ld/%ld/%ld\n",
                  c.name,
                  gates == 0   ? "open"
                  : gates == 1 ? "withheld"
                               : "+ closed",
                  static_cast<long long>(m.t.numLeaves()), e[0], e[1], n.cross, n.noCross,
                  n.central, n.oneSided, n.kids, n.none, n.same, n.middle, n.twoSided);
      PECLET_AMR_CHECK(e[0] <= 1e-13);
      PECLET_AMR_CHECK(e[1] <= 1e-13);
      all.cross += n.cross, all.noCross += n.noCross, all.central += n.central;
      all.oneSided += n.oneSided, all.kids += n.kids, all.none += n.none;
      all.same += n.same, all.middle += n.middle, all.twoSided += n.twoSided;
    }
  }
  // Every branch of the rules was compared somewhere.
  for (long k : {all.cross, all.noCross, all.central, all.oneSided, all.kids, all.none, all.same,
                 all.middle, all.twoSided})
    PECLET_AMR_CHECK(k > 0);
}

/// The cross term belongs to a 2:1 face. balance2to1 does not look across the periodic faces, so a
/// fine box that touches x = 0 leaves a jump of two levels there: no cross term may be added.
void crossTermNeedsOneLevel() {
  const Mesh m = [] {
    Mesh q = makeMesh(32, [](const P3& p, int l) {
      const bool in = p[1] >= 8 && p[1] < 24 && p[2] >= 8 && p[2] < 24;
      return l > 2 || (in && p[0] < (l == 2 ? 12 : 8));
    });
    q.ap.init(q.t, q.h0);
    return q;
  }();
  auto fluid = [](Index) { return true; };
  long one = 0, oneWith = 0, two = 0, twoWith = 0;
  for (Index i = 0; i < m.t.numLeaves(); ++i)
    m.ap.forEachFaceFull(i, [&](Index j, int a, int, double, double, double) {
      const int jump = m.lev[static_cast<std::size_t>(j)] - m.lev[static_cast<std::size_t>(i)];
      if (jump < 1)
        return;
      std::vector<peclet::amr::detail::ScalarEnt> out;
      peclet::amr::detail::CfRow<peclet::amr::detail::ScalarEnt> row{out, {}};
      peclet::amr::detail::cfAppendCrossTerm(m.ap, row, j, i, a, 1.0, fluid);
      (jump == 1 ? one : two) += 1;
      (jump == 1 ? oneWith : twoWith) += out.empty() ? 0 : 1;
    });
  std::printf("  cross term at a jump of one level: %ld of %ld faces, of two levels: %ld of %ld\n",
              oneWith, one, twoWith, two);
  PECLET_AMR_CHECK(oneWith > 0);
  PECLET_AMR_CHECK(two > 0);
  PECLET_AMR_CHECK_EQ(twoWith, 0L);
}

/// RMS over the coarse patches of the seam x = 1/4 of  sum_x w y V (D U) / area, for the two null
/// vectors: [0] +2 -2 .. on the fine side, -1 +1 .. on the coarse side; [1] the tangential
/// checkerboard times 1, -1/3, 1, .. on the fine side, 0 on the coarse side. w is a smooth window
/// around the seam. `today`: the scheme without the terms A and B, assembled by the rules.
std::array<double, 2> oddEven(const Mesh& m, bool today) {
  auto all = [](Index) { return true; };
  constexpr double k = 2.0 * 3.14159265358979323846;
  const auto n = static_cast<std::size_t>(m.t.numLeaves());
  const double h = 1.0 / static_cast<double>(m.N);
  std::array<std::vector<double>, 3> u;
  for (auto& v : u)
    v.assign(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    std::array<double, 3> x{};
    for (std::size_t d = 0; d < 3; ++d)
      x[d] = k * h * (static_cast<double>(m.lo[i][d]) + 0.5 * static_cast<double>(1L << m.lev[i]));
    x[0] += 0.7, x[1] += 0.3, x[2] += 1.1;
    u[0][i] = std::sin(x[0]) * std::cos(x[1]) * std::cos(x[2]);
    u[1][i] = -std::cos(x[0]) * std::sin(x[1]) * std::cos(x[2]);
  }
  std::vector<double> d(n, 0.0);
  Rules R{m, false, false};
  for (std::size_t i = 0; i < n; ++i)
    m.ap.forEachFaceFull(static_cast<Index>(i),
                         [&](Index j, int a, int s, double area, double, double) {
                           const auto& v = u[static_cast<std::size_t>(a)];
                           double f = 0.5 * (v[i] + v[static_cast<std::size_t>(j)]);
                           if (today)
                             for (const auto& [c, w] : R.delta(static_cast<Index>(i), j, a, s))
                               f += w * v[static_cast<std::size_t>(c)];
                           d[i] += s * area * f;  // volume times divergence
                         });
  if (!today) {
    std::vector<double> q(n, 0.0);
    const CfUfDelta uf = buildCfUfDelta(m.ap, m.t, all, all, CfScheme::quadratic);
    cfApplyCompHost(buildCfDivDelta(m.ap, m.t, uf), u, q);
    for (std::size_t i = 0; i < n; ++i)
      d[i] += q[i] * m.ap.cellVolume(static_cast<Index>(i));
  }
  const long half = m.N / 2, seam = m.N / 4;
  std::array<std::vector<double>, 2> S;
  for (auto& s : S)
    s.assign(static_cast<std::size_t>(half * half), 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const P3& p = m.lo[i];
    const bool fine = m.lev[i] == 0;
    const double xc = h * (static_cast<double>(p[0]) + (fine ? 0.5 : 1.0));
    const double dist = std::fabs(xc - 0.25) / 0.2;
    if (dist >= 1.0)
      continue;
    const double w = std::pow(std::cos(0.25 * k * dist), 2);
    const long col = fine ? p[0] - seam : (seam - p[0]) / 2 - 1;  // 0 = beside the seam
    const auto patch = static_cast<std::size_t>((p[2] / 2) * half + p[1] / 2);
    const bool even = col % 2 == 0;
    S[0][patch] += w * d[i] * (fine ? (even ? 2.0 : -2.0) : (even ? -1.0 : 1.0));
    if (fine)
      S[1][patch] += w * d[i] * (even ? 1.0 : -1.0 / 3.0) * ((p[1] + p[2]) % 2 ? -1.0 : 1.0);
  }
  std::array<double, 2> out{};
  for (std::size_t y = 0; y < 2; ++y) {
    for (double s : S[y])
      out[y] += s * s;
    out[y] = std::sqrt(out[y] / static_cast<double>(S[y].size())) / (4.0 * h * h);
  }
  return out;
}

void oddEvenSource() {
  std::printf("  S-G11 y^T D U per seam area   N |   today  order |     new  order | new/today\n");
  std::array<std::array<double, 2>, 2> prev{};
  for (long N : {16L, 32L, 64L}) {
    Mesh m = makeMesh(
        N, [N](const P3& p, int l) { return l > 1 || (p[0] >= N / 4 && p[0] < 3 * N / 4); });
    m.ap.init(m.t, m.h0);
    const std::array<std::array<double, 2>, 2> s{oddEven(m, true), oddEven(m, false)};
    for (std::size_t y = 0; y < 2; ++y) {
      const double o0 = N > 16 ? std::log2(prev[0][y] / s[0][y]) : 0.0;
      const double o1 = N > 16 ? std::log2(prev[1][y] / s[1][y]) : 0.0;
      std::printf("  %-26s %4ld | %.2e %5.2f | %.2e %5.2f | %.3f\n",
                  y ? "tangential checkerboard" : "straight seam (2, -1)", N, s[0][y], o0, s[1][y],
                  o1, s[1][y] / s[0][y]);
      if (N == 64) {
        PECLET_AMR_CHECK(o0 > 1.8 && o0 < 2.2);  // there is a source to remove
        PECLET_AMR_CHECK(o1 >= 2.8 || s[1][y] <= 0.05 * s[0][y]);
      }
    }
    prev = s;
  }
}

}  // namespace

int main() {
  entryByEntry();
  crossTermNeedsOneLevel();
  oddEvenSource();
  PECLET_AMR_RETURN_TEST_RESULT();
}
