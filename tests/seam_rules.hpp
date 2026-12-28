// The face value of the quadratic C/F scheme at and beside 2:1 seams, assembled from the rules of
// docs/amr_seam_tangential_split.md WITHOUT cf_scheme.hpp: own cell lookup, own sampling, own
// gates, from the position and level of the leaves only. The reference of amr_seam_split and
// amr_cf_vector. Do not let it call a builder or a helper of cf_scheme.hpp.
#ifndef PECLET_AMR_TESTS_SEAM_RULES_HPP
#define PECLET_AMR_TESTS_SEAM_RULES_HPP

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/poisson.hpp"
#include "peclet/core/common/types.hpp"

namespace peclet::amr::seamtest {

using BO = BlockOctree<3, 21>;
using Code = BO::Code;
using P3 = std::array<long, 3>;
using Row = std::map<Index, double>;  // cell -> weight

inline std::uint64_t mix(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
inline std::uint64_t hashPos(const P3& p, std::uint64_t seed) {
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

/// The leaves of an octree with one root cell of N finest cells per axis.
inline Mesh meshOf(const BO& t, long N, Vec<3> h0) {
  Mesh m;
  m.t = t;
  m.N = N;
  m.h0 = h0;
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

}  // namespace peclet::amr::seamtest

#endif  // PECLET_AMR_TESTS_SEAM_RULES_HPP
