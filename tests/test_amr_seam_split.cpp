// The face value of the quadratic C/F scheme at and beside 2:1 seams (cf_scheme.hpp), against the
// rules of docs/amr_seam_tangential_split.md, assembled here a second time.
//
//  (S-G10) D and the uf overlay of the builders equal an INDEPENDENT assembly, entry by entry, on a
//          box, a staircase, a one-cell middle level and random three-level meshes, with and
//          without withheld cells and solid samples. The assembly below reads only the position
//          and level of the leaves: its own cell lookup, its own sampling, its own gates.
//  (S-G11) The source of the odd-even pressure mode at a straight seam: y^T D U for a smooth
//          solenoidal U, with y the two null vectors of D^T at such a seam. An error there of
//          O(h^2) per area gives an O(1) pressure error, because D weighs that mode with h^2 only.
//          The order gate of amr_cf_vector cannot see this.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <vector>

#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/cf_scheme.hpp"
#include "peclet/amr/poisson.hpp"
#include "peclet/core/common/types.hpp"
#include "test_util.hpp"

using namespace peclet::core;
using namespace peclet::amr;

namespace {

using BO = BlockOctree<3, 21>;
using Code = BO::Code;
using P3 = std::array<long, 3>;
using Row = std::map<Index, double>;  // cell -> weight

std::uint64_t mix(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
std::uint64_t hashPos(const P3& p, std::uint64_t seed) {
  std::uint64_t h = seed;
  for (long q : p)
    h = mix(h * 31 + static_cast<std::uint64_t>(q) + 0x9e3779b97f4a7c15ull);
  return h;
}

/// The mesh as this test sees it: finest-cell coordinates, periodic.
struct Mesh {
  BO t;
  AmrPoisson<3, 21> ap;
  long N = 0;
  Vec<3> h0;
  std::vector<Index> leafAt;  // finest cell -> leaf
  std::vector<P3> lo;
  std::vector<int> lev;
  std::vector<char> regular, fluid;
  std::function<double(const P3&, int)> open;  // (twice the face centre, axis) -> openness

  Index at(const P3& p) const {
    long k = 0;
    for (std::size_t d = 3; d-- > 0;)
      k = k * N + ((p[d] % N) + N) % N;
    return leafAt[static_cast<std::size_t>(k)];
  }
  /// Openness of the face on side `s` of the cube (p, size) along axis a.
  double faceOpen(const P3& p, long size, int a, int s) const {
    if (!open)
      return 1.0;
    P3 c{};
    for (std::size_t d = 0; d < 3; ++d)
      c[d] = 2 * p[d] + size;
    c[static_cast<std::size_t>(a)] += s * size;
    for (auto& q : c)
      q = ((q % (2 * N)) + 2 * N) % (2 * N);
    return open(c, a);
  }
};

/// Refine from one root cell: a leaf of level l > 0 is split where `split(lo, l)`; 2:1 balanced.
template <class Split>
Mesh makeMesh(long N, Split&& split, Vec<3> aspect = Vec<3>{1.0, 1.0, 1.0}) {
  Mesh m;
  m.N = N;
  unsigned L = 0;
  while ((1L << L) < N)
    ++L;
  m.t = BO(IVec<3>{1, 1, 1}, L);
  for (unsigned k = L; k > 0; --k)
    m.t.refineIf([&](Code c, unsigned l) {
      if (l != k)
        return false;
      const auto o = BO::M::from_code(c).decode();
      return static_cast<bool>(
          split(P3{static_cast<long>(o[0]), static_cast<long>(o[1]), static_cast<long>(o[2])},
                static_cast<int>(l)));
    });
  m.t.balance2to1();
  for (int d = 0; d < 3; ++d)
    m.h0[d] = aspect[d] / static_cast<double>(N);
  const Index n = m.t.numLeaves();
  m.leafAt.assign(static_cast<std::size_t>(N * N * N), -1);
  for (Index i = 0; i < n; ++i) {
    const auto b = m.t.bounds(i);
    const P3 p{static_cast<long>(b[0][0]), static_cast<long>(b[0][1]), static_cast<long>(b[0][2])};
    const long s = 1L << m.t.level(i);
    m.lo.push_back(p);
    m.lev.push_back(static_cast<int>(m.t.level(i)));
    for (long z = 0; z < s; ++z)
      for (long y = 0; y < s; ++y)
        for (long x = 0; x < s; ++x)
          m.leafAt[static_cast<std::size_t>(((p[2] + z) * N + p[1] + y) * N + p[0] + x)] = i;
  }
  m.regular.assign(static_cast<std::size_t>(n), 1);
  m.fluid.assign(static_cast<std::size_t>(n), 1);
  return m;
}

/// How often each rule fired, so that a mesh that exercises nothing is not a pass.
struct Census {
  long cross = 0, noCross = 0, central = 0, oneSided = 0, kids = 0, none = 0;
  long same = 0, middle = 0, twoSided = 0;
};

/// The face value by the rules of the note.
struct Rules {
  const Mesh& m;
  bool termA = true, termB = true;
  Census n{};

  static P3 shift(P3 p, int a, long s) {
    p[static_cast<std::size_t>(a)] += s;
    return p;
  }
  /// The value on the cube (p, level L): the leaf itself, or the mean of its 8 children.
  bool cube(const P3& p, int L, Row& out, bool allowKids = true) const {
    out.clear();
    const Index c = m.at(p);
    const auto kc = static_cast<std::size_t>(c);
    if (m.lev[kc] == L) {
      if (!m.fluid[kc])
        return false;
      out[c] = 1.0;
      return true;
    }
    if (!allowKids || m.lev[kc] != L - 1)
      return false;
    const long s = 1L << (L - 1);
    for (int o = 0; o < 8; ++o) {
      const Index k = m.at(P3{p[0] + (o & 1) * s, p[1] + ((o >> 1) & 1) * s, p[2] + (o >> 2) * s});
      if (m.lev[static_cast<std::size_t>(k)] != L - 1 || !m.fluid[static_cast<std::size_t>(k)])
        return false;
      out[k] += 0.125;
    }
    return true;
  }
  static void add(Row& r, const Row& s, double w) {
    for (const auto& [c, v] : s)
      r[c] += w * v;
  }
  /// The face of the cube (p, level L) on side s of axis t, seen from the leaves inside the cube.
  bool legOpen(const P3& p, int L, int t, int s) const {
    const long S = 1L << L;
    if (m.lev[static_cast<std::size_t>(m.at(p))] == L)
      return m.faceOpen(p, S, t, s) >= 0.5;
    bool ok = true;
    for (int o = 0; o < 8; ++o)
      if (((o >> t) & 1) == (s > 0 ? 1 : 0))
        ok = ok && m.faceOpen(P3{p[0] + (o & 1) * S / 2, p[1] + ((o >> 1) & 1) * S / 2,
                                 p[2] + (o >> 2) * S / 2},
                              S / 2, t, s) >= 0.5;
    return ok;
  }

  /// Term B: w * sum_t delta_tt of cell i, first rule that applies per tangential axis.
  void split(Index i, int a, double w, Row& r) {
    const auto ki = static_cast<std::size_t>(i);
    const int L = m.lev[ki];
    const long S = 1L << L;
    const P3 p = m.lo[ki];
    for (int t = 0; t < 3; ++t) {
      if (t == a)
        continue;
      auto near = [&](int e, bool kids, Row& q) {
        return m.faceOpen(p, S, t, e) >= 0.5 && cube(shift(p, t, e * S), L, q, kids);
      };
      Row up, dn;
      if (near(+1, false, up) && near(-1, false, dn)) {
        ++n.central;
        r[i] -= 2 * w;
        add(r, up, w);
        add(r, dn, w);
        continue;
      }
      bool done = false;
      for (int e : {+1, -1}) {
        Row q1, q2;
        if (!near(e, false, q1) || m.faceOpen(shift(p, t, e * S), S, t, e) < 0.5 ||
            !cube(shift(p, t, 2 * e * S), L, q2, false))
          continue;
        ++n.oneSided;
        r[i] += w;
        add(r, q1, -2 * w);
        add(r, q2, w);
        done = true;
        break;
      }
      if (done)
        continue;
      if (near(+1, true, up) && near(-1, true, dn)) {
        ++n.kids;
        r[i] -= 2 * w;
        add(r, up, w);
        add(r, dn, w);
        continue;
      }
      ++n.none;
    }
  }

  /// Value of the face between cells i and j, j on side s of i along a, MINUS (u_i + u_j)/2.
  Row delta(Index i, Index j, int a, int s) {
    Row r;
    const auto ki = static_cast<std::size_t>(i), kj = static_cast<std::size_t>(j);
    if (!m.regular[ki] || !m.regular[kj])
      return r;
    const int Li = m.lev[ki], Lj = m.lev[kj];
    if (Li != Lj)
      seamValue(Li < Lj ? i : j, Li < Lj ? j : i, a, r);
    if (!termB)
      return r;
    int hits = 0;
    // Each of the two cells can be the one beside a seam that lies on its far side.
    for (int side = 0; side < 2; ++side) {
      const auto k = side ? kj : ki, o = side ? ki : kj;
      const int away = side ? s : -s;  // from the cell, pointing away from this face
      const P3 b = shift(m.lo[k], a, away > 0 ? 1L << m.lev[k] : -1);
      if (m.lev[static_cast<std::size_t>(m.at(b))] >= m.lev[k] || m.lev[o] < m.lev[k])
        continue;
      ++hits;
      const bool mid = m.lev[o] > m.lev[k];
      mid ? ++n.middle : ++n.same;
      split(side ? j : i, a, (mid ? 2.0 / 3.0 : 0.5) / 32.0, r);
    }
    n.twoSided += hits == 2;
    return r;
  }

  /// 2/3 u_F + 1/3 u_C*, minus the plain average.
  void seamValue(Index F, Index C, int a, Row& r) {
    const auto kF = static_cast<std::size_t>(F), kC = static_cast<std::size_t>(C);
    const int L = m.lev[kC];
    const long S = 1L << L;
    const P3 c = m.lo[kC];
    r[F] += 2.0 / 3.0 - 0.5;
    r[C] += 1.0 / 3.0 - 0.5;
    const double w = 1.0 / 3.0;
    std::vector<int> tan;
    std::vector<double> off;  // offset of the fine centre in units of the coarse width: +-1/4
    for (int t = 0; t < 3; ++t)
      if (t != a) {
        tan.push_back(t);
        off.push_back(
            m.lo[kF][static_cast<std::size_t>(t)] == c[static_cast<std::size_t>(t)] ? -0.25 : 0.25);
      }
    for (std::size_t q = 0; q < 2; ++q) {
      const int t = tan[q];
      const double e = off[q];
      Row up, dn;
      const bool P = m.faceOpen(c, S, t, +1) >= 0.5 && cube(shift(c, t, S), L, up);
      const bool M = m.faceOpen(c, S, t, -1) >= 0.5 && cube(shift(c, t, -S), L, dn);
      if (P && M) {
        r[C] -= w * e * e;
        add(r, up, w * (0.5 * e + 0.5 * e * e));
        add(r, dn, w * (-0.5 * e + 0.5 * e * e));
      } else if (P || M) {
        const double g = P ? e : -e;
        r[C] -= w * g;
        add(r, P ? up : dn, w * g);
      }
    }
    if (!termA)
      return;
    std::array<Row, 4> dg;
    bool ok = true;
    for (int k = 0; k < 4; ++k) {
      const int s1 = (k & 1) ? 1 : -1, s2 = (k & 2) ? 1 : -1;
      const P3 d = shift(shift(c, tan[0], s1 * S), tan[1], s2 * S);
      ok = ok && cube(d, L, dg[static_cast<std::size_t>(k)]);
      // Both routes, all four faces: the first leg from C, the second from the diagonal cell.
      ok = ok && m.faceOpen(c, S, tan[0], s1) >= 0.5 && legOpen(d, L, tan[1], -s2) &&
           m.faceOpen(c, S, tan[1], s2) >= 0.5 && legOpen(d, L, tan[0], -s1);
    }
    ok ? ++n.cross : ++n.noCross;
    for (int k = 0; ok && k < 4; ++k)
      add(r, dg[static_cast<std::size_t>(k)],
          w * off[0] * off[1] / 4.0 * ((k == 0 || k == 3) ? 1.0 : -1.0));
  }
};

/// Largest entry difference {uf overlay, h*D} between the builders and the rules.
std::array<double, 2> compare(const Mesh& m, Rules& R) {
  auto reg = [&](Index i) { return m.regular[static_cast<std::size_t>(i)] != 0; };
  auto flu = [&](Index i) { return m.fluid[static_cast<std::size_t>(i)] != 0; };
  const CfCompCsr D = buildCfDivDelta(m.ap, m.t, reg, flu, CfScheme::quadratic);
  const CfUfDelta U = buildCfUfDelta(m.ap, m.t, reg, flu, CfScheme::quadratic);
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
    for (int gates = 0; gates < 2; ++gates) {
      if (gates == 1)  // withheld cells and solid samples
        for (std::size_t i = 0; i < m.lo.size(); ++i) {
          m.fluid[i] = hashPos(m.lo[i], 77) % 40 != 0;
          m.regular[i] = m.fluid[i] && hashPos(m.lo[i], 78) % 15 != 0;
        }
      m.ap.init(m.t, m.h0);
      Rules R{m};
      const auto e = compare(m, R);
      const Census& n = R.n;
      std::printf("  %-24s %-9s %8lld | %9.2e %9.2e | %ld/%ld  %ld/%ld/%ld/%ld  %ld/%ld/%ld\n",
                  c.name, gates ? "withheld" : "open", static_cast<long long>(m.t.numLeaves()),
                  e[0], e[1], n.cross, n.noCross, n.central, n.oneSided, n.kids, n.none, n.same,
                  n.middle, n.twoSided);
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
    cfApplyCompHost(buildCfDivDelta(m.ap, m.t, all, all, CfScheme::quadratic), u, q);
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
  oddEvenSource();
  PECLET_AMR_RETURN_TEST_RESULT();
}
