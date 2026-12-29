// Serial correctness of the per-block adaptive octree (peclet::amr::BlockOctree):
//  - uniform construction tiles the block; bounds / point-location are correct,
//  - refineIf keeps leaves sorted (Z-order) and conserves total fine volume,
//  - the leaf set matches morton_octree::Octree (the test-local std::map reference
//    oracle in tests/oracle/morton_octree.hpp, formerly morton/octree)
//    after the same sequence of refinements,
//  - balance2to1 produces a 2:1-graded mesh and is idempotent; on a periodic axis the mesh does
//    not depend on where the box is cut,
//  - faceNeighbor agrees with point-location across faces.
//
// pass (the octree header defines nothing).
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "morton/morton.hpp"
#include "oracle/morton_octree.hpp"
#include "peclet/amr/block_octree.hpp"
#include "peclet/core/common/types.hpp"
#include "test_util.hpp"

using namespace peclet::core;
using peclet::amr::BlockOctree;

namespace {

constexpr unsigned kBits = 21;
using BO = BlockOctree<3, kBits>;
using Oracle = morton_octree::Octree<3, kBits, int>;
using Code = BO::Code;
using Coord = BO::Coord;

// Total number of level-0 fine cells covered by all leaves.
long fineVolume(const BO& t) {
  long v = 0;
  for (Index i = 0; i < t.numLeaves(); ++i) {
    long s = 1L << t.level(i);
    v += s * s * s;
  }
  return v;
}

// A deterministic pseudo-random fine-coordinate point inside the block.
std::array<Coord, 3> randPoint(std::uint64_t& st, Coord span) {
  std::array<Coord, 3> p{};
  for (int d = 0; d < 3; ++d) {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    p[d] = static_cast<Coord>((st >> 33) % span);
  }
  return p;
}

// Build the oracle as a uniform brick of root cells at level lmax.
Oracle uniformOracle(IVec<3> brick, unsigned lmax) {
  Oracle o;
  const Coord rootSpan = Coord(Coord(1) << lmax);
  for (Index z = 0; z < brick[2]; ++z)
    for (Index y = 0; y < brick[1]; ++y)
      for (Index x = 0; x < brick[0]; ++x) {
        std::array<Coord, 3> origin{Coord(x) * rootSpan, Coord(y) * rootSpan, Coord(z) * rootSpan};
        o.insert(origin, lmax, 0);
      }
  return o;
}

// Compare a BlockOctree's (sorted) leaf set to the oracle's (map is Z-ordered).
bool sameLeaves(const BO& t, const Oracle& o) {
  if (t.numLeaves() != static_cast<Index>(o.size()))
    return false;
  Index i = 0;
  for (auto it = o.begin(); it != o.end(); ++it, ++i) {
    if (t.code(i) != it->first.code())
      return false;
    if (t.level(i) != it->second.level)
      return false;
  }
  return true;
}

void test_uniform_and_locate() {
  const IVec<3> brick{2, 3, 2};
  const unsigned lmax = 2;
  BO t(brick, lmax);
  PECLET_AMR_CHECK_EQ((long long)t.numLeaves(), (long long)(brick[0] * brick[1] * brick[2]));
  PECLET_AMR_CHECK(t.isBalanced());

  const long total =
      (long)(brick[0] * brick[1] * brick[2]) * (1L << lmax) * (1L << lmax) * (1L << lmax);
  PECLET_AMR_CHECK_EQ((long long)fineVolume(t), (long long)total);

  // Sorted ascending by code.
  for (Index i = 1; i < t.numLeaves(); ++i)
    PECLET_AMR_CHECK(t.code(i - 1) < t.code(i));

  // Point location lands in a leaf whose bounds contain the point.
  std::uint64_t st = 12345;
  const Coord span = Coord(Coord(1) << lmax) * 2;  // within brick extent (>=2 every axis)
  for (int n = 0; n < 200; ++n) {
    auto p = randPoint(st, span);
    Index leaf = t.find(p);
    PECLET_AMR_CHECK(leaf >= 0);
    if (leaf < 0)
      continue;
    auto b = t.bounds(leaf);
    for (int d = 0; d < 3; ++d)
      PECLET_AMR_CHECK(p[d] >= b[0][d] && p[d] <= b[1][d]);
  }
}

void test_refine_matches_oracle() {
  const IVec<3> brick{2, 2, 2};
  const unsigned lmax = 3;
  BO t(brick, lmax);
  Oracle o = uniformOracle(brick, lmax);
  PECLET_AMR_CHECK(sameLeaves(t, o));

  std::uint64_t st = 99;
  const Coord span = Coord(Coord(1) << lmax) * 2;
  for (int step = 0; step < 60; ++step) {
    auto p = randPoint(st, span);
    Code pc = BO::M::encode(p).code();

    Index leaf = t.find(pc);
    if (leaf >= 0 && t.level(leaf) > 0) {
      Code target = t.code(leaf);
      t.refineIf([&](Code c, unsigned) { return c == target; });
    }
    auto it = o.find(BO::M::from_code(pc));
    if (it != o.end() && it->second.level > 0)
      o.refine(it, [](auto, unsigned) { return 0; });

    PECLET_AMR_CHECK(sameLeaves(t, o));
    // Volume is conserved by refinement.
    const long totalV =
        (long)(brick[0] * brick[1] * brick[2]) * (1L << lmax) * (1L << lmax) * (1L << lmax);
    PECLET_AMR_CHECK_EQ((long long)fineVolume(t), (long long)totalV);
  }
}

void refineLeafAt(BO& t, std::array<Coord, 3> p) {
  Index leaf = t.find(p);
  if (leaf >= 0 && t.level(leaf) > 0) {
    Code target = t.code(leaf);
    t.refineIf([&](Code c, unsigned) { return c == target; });
  }
}

void test_balance() {
  const IVec<3> brick{4, 4, 4};
  const unsigned lmax = 2;  // root cells are size 4 in fine units
  BO t(brick, lmax);

  // Create a genuine 2-level jump: refine the corner root cell [0,4)^3 to level 1
  // (size-2 children), then refine the child on its +x face down to level 0. A
  // size-1 cell at x=3 then sits next to the unrefined size-4 neighbour at x=4.
  refineLeafAt(t, {0, 0, 0});         // level 2 -> 1
  refineLeafAt(t, {3, 0, 0});         // level 1 -> 0
  PECLET_AMR_CHECK(!t.isBalanced());  // unbalanced before (level 0 adjacent to level 2)

  const long volBefore = fineVolume(t);
  Index nref = t.balance2to1();
  PECLET_AMR_CHECK(nref > 0);
  PECLET_AMR_CHECK(t.isBalanced());
  PECLET_AMR_CHECK_EQ((long long)fineVolume(t), (long long)volBefore);  // balance conserves volume

  // Idempotent: a balanced mesh needs no further refinement.
  PECLET_AMR_CHECK_EQ((long long)t.balance2to1(), 0LL);
  PECLET_AMR_CHECK(t.isBalanced());
}

/// Leaf origins and levels with the x coordinate moved by `dx` fine units around the periodic box.
std::vector<std::array<Coord, 4>> leavesMovedX(const BO& t, Coord dx) {
  const Coord n = static_cast<Coord>(t.brick()[0]) << t.lmax();
  std::vector<std::array<Coord, 4>> v;
  for (Index i = 0; i < t.numLeaves(); ++i) {
    const auto lo = t.bounds(i)[0];
    v.push_back({static_cast<Coord>((lo[0] + dx) % n), lo[1], lo[2], Coord(t.level(i))});
  }
  std::sort(v.begin(), v.end());
  return v;
}

/// Refine a corner of a root cell to level 0 at the lower x face of the box, or half a box further.
BO refinedAt(Coord x, std::array<bool, 3> periodic) {
  BO t(IVec<3>{4, 4, 4}, 3);  // 32^3 fine units, root cells of 8
  t.setPeriodic(periodic);
  for (int k = 0; k < 3; ++k)
    refineLeafAt(t, {x, 13, 13});
  t.balance2to1();
  return t;
}

/// Balance across a periodic face: the mesh does not depend on where the box is cut.
void test_balance_periodic() {
  const Coord half = 16;
  const std::array<bool, 3> all{true, true, true}, none{false, false, false};
  const BO cut = refinedAt(0, all), inner = refinedAt(half, all);
  PECLET_AMR_CHECK(cut.isBalanced());
  PECLET_AMR_CHECK(leavesMovedX(cut, half) == leavesMovedX(inner, 0));

  // Not periodic in x: the other side of the box stays coarse, and only a periodic x sees that.
  for (const auto& mask : {none, std::array<bool, 3>{false, true, true}}) {
    BO t = refinedAt(0, mask);
    PECLET_AMR_CHECK(t.isBalanced());
    PECLET_AMR_CHECK_EQ((long long)t.level(t.find({31, 13, 13})), 3LL);
    t.setPeriodic(all);
    PECLET_AMR_CHECK(!t.isBalanced());
    PECLET_AMR_CHECK(t.balance2to1() > 0);
    PECLET_AMR_CHECK(leavesMovedX(t, half) == leavesMovedX(inner, 0));
  }

  // Away from the faces the mask changes nothing.
  PECLET_AMR_CHECK(leavesMovedX(inner, 0) == leavesMovedX(refinedAt(half, none), 0));
}

void test_face_neighbor() {
  const IVec<3> brick{2, 2, 2};
  const unsigned lmax = 2;
  BO t(brick, lmax);
  // For a uniform grid, the +x neighbour of leaf i (when interior) shares the
  // y/z origin and sits one root-span over.
  for (Index i = 0; i < t.numLeaves(); ++i) {
    auto b = t.bounds(i);
    Index up = t.faceNeighbor(i, 0, +1);
    bool atEdge = b[1][0] + 1 >= (Coord)(brick[0] * (1 << lmax));
    if (atEdge) {
      PECLET_AMR_CHECK(up < 0);
    } else {
      PECLET_AMR_CHECK(up >= 0);
      auto bn = t.bounds(up);
      PECLET_AMR_CHECK_EQ((long long)bn[0][0], (long long)(b[1][0] + 1));
      PECLET_AMR_CHECK_EQ((long long)bn[0][1], (long long)b[0][1]);
      PECLET_AMR_CHECK_EQ((long long)bn[0][2], (long long)b[0][2]);
    }
  }
}

}  // namespace

int main() {
  test_uniform_and_locate();
  test_refine_matches_oracle();
  test_balance();
  test_balance_periodic();
  test_face_neighbor();
  PECLET_AMR_RETURN_TEST_RESULT();
}
