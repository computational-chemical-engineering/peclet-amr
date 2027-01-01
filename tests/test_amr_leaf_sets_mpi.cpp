// The connected sets of leaves over all ranks (leaf_sets.hpp) against a walk over the finest cells
// of the whole box on every rank: which leaves are one set, how many they are, and whether the set
// wraps around the periodic box. Every case runs with sets joined leaf by leaf and with sets joined
// by shared tags on the faces.
//   shapes   tubes along x, y, z and along two diagonals, which wrap; a box and a ring across a
//            periodic face, which do not. The tubes lie on both sides of the middle planes, where
//            the domain is cut between ranks.
//   random   level sets with many components
// On cells of one size, on cells of three sizes, on a box of one block and on one of a single cell.
//   chain    one set of more partial sets than a byte counts, without a mesh
// np = 1, 2, 3, 4, 8.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <Kokkos_Core.hpp>
#include <limits>
#include <map>
#include <random>
#include <vector>

#include "peclet/amr/distributed_octree.hpp"
#include "peclet/amr/leaf_halo.hpp"
#include "peclet/amr/leaf_sets.hpp"
#include "peclet/core/common/mpi.hpp"
#include "test_util.hpp"

using namespace peclet::core;
using namespace peclet::amr;

namespace {

constexpr unsigned kBits = 21;
using DO = DistributedOctree<3, kBits>;
using Halo = LeafHalo<3, kBits>;
using Cell = std::array<long, 3>;
/// Whether the leaf with this center is in a set. The box has unit size.
using Region = std::function<bool(const std::array<double, 3>&)>;

std::size_t at(Index i) {
  return static_cast<std::size_t>(i);
}

/// A distributed mesh with the leaves behind the faces of every rank as ghosts.
struct Mesh {
  DO tree;
  Halo halo;
  long n = 0;  ///< finest cells along an axis

  /// `roots` cells along each axis, `lmax` levels finer in one octant.
  Mesh(long roots, unsigned lmax, bool graded, MPI_Comm comm) : n(roots << lmax) {
    AmrGeometry<3> geo;
    geo.setIsotropic(1.0 / static_cast<double>(n));
    tree.init(IVec<3>{roots, roots, roots}, lmax, geo, {true, true, true}, comm);
    for (unsigned pass = 0; pass < lmax; ++pass)
      tree.local().refineIf([&](DO::Code c, unsigned level) {
        const auto lo = DO::M::from_code(c).decode();
        bool inside = level > 0;
        for (std::size_t d = 0; d < 3; ++d)
          inside = inside && (!graded || static_cast<long>(lo[d]) + origin()[d] < n / 2);
        return inside;
      });
    if (graded)
      tree.balance();
    halo.init(tree);
    do {
      for (Index i = 0; i < leaves(); ++i)
        forEachFace(i, [](Index, const Cell&, const Cell&, int) {});
    } while (halo.resolveMisses() > 0);
    halo.finalize();
  }
  Index leaves() const { return tree.local().numLeaves(); }
  std::array<long, 3> origin() const {
    return {tree.blockFineOrigin()[0], tree.blockFineOrigin()[1], tree.blockFineOrigin()[2]};
  }
  long width(Index i) const { return 1L << tree.local().level(i); }
  /// Lowest finest cell of leaf `i`, in its block.
  Cell corner(Index i) const {
    const auto lo = tree.local().bounds(i)[0];
    return {static_cast<long>(lo[0]), static_cast<long>(lo[1]), static_cast<long>(lo[2])};
  }
  /// f(slot, across, lower, axis) for every finest cell `across` behind the faces of leaf `i`: the
  /// slot that holds it, and the lower one of the two cells at the face.
  template <class F>
  void forEachFace(Index i, F&& f) {
    const Cell lo = corner(i);
    const long s = width(i);
    for (std::size_t a = 0; a < 3; ++a)
      for (long k = 0; k < 2 * s * s; ++k) {
        Cell c = lo, g{};  // the cell behind the face, in this block and in the domain
        c[(a + 1) % 3] += k / 2 % s;
        c[(a + 2) % 3] += k / 2 / s;
        c[a] += k % 2 ? s : -1;
        for (std::size_t d = 0; d < 3; ++d)
          g[d] = c[d] + origin()[d];
        Cell lower = c;
        lower[a] -= k % 2 ? 1 : 0;
        f(halo.resolveGlobal(g), c, lower, static_cast<int>(a));
      }
  }
};

/// The sets as a walk over all finest cells finds them, numbered by their smallest leaf keys.
struct Walk {
  std::vector<int> set;  // per finest cell, −1 = none
  std::vector<Index> size;
  std::vector<char> wraps;
};

/// `leaf`: the key of the leaf that covers each finest cell, −1 = in no set.
Walk walk(long n, const std::vector<Index>& leaf) {
  const auto index = [n](const Cell& c) { return at(c[0] + n * (c[1] + n * c[2])); };
  std::map<Index, std::vector<Cell>> cells;  // of each leaf
  for (long s = 0; s < n * n * n; ++s)
    if (leaf[at(s)] >= 0)
      cells[leaf[at(s)]].push_back({s % n, s / n % n, s / (n * n)});
  Walk w;
  w.set.assign(leaf.size(), -1);
  std::vector<Cell> box(leaf.size(), Cell{});  // in which each cell was reached first
  for (const auto& [key, members] : cells) {
    if (w.set[index(members[0])] >= 0)
      continue;
    const int id = static_cast<int>(w.size.size());
    std::map<Index, char> seen;
    char wraps = 0;
    std::vector<Cell> stack{members[0]};
    w.set[index(members[0])] = id;
    while (!stack.empty()) {
      const Cell c = stack.back();
      stack.pop_back();
      seen[leaf[index(c)]] = 1;
      for (std::size_t k = 0; k < 6; ++k) {
        Cell q = c, b = box[index(c)];
        q[k / 2] += k % 2 ? 1 : -1;
        b[k / 2] += q[k / 2] == n ? 1 : q[k / 2] < 0 ? -1 : 0;
        q[k / 2] = (q[k / 2] + n) % n;
        if (leaf[index(q)] < 0)
          continue;
        if (w.set[index(q)] < 0) {
          w.set[index(q)] = id;
          box[index(q)] = b;
          stack.push_back(q);
        } else if (box[index(q)] != b) {
          wraps = 1;
        }
      }
    }
    w.size.push_back(static_cast<Index>(seen.size()));
    w.wraps.push_back(wraps);
  }
  return w;
}

/// With a limit above every set the main sets are those that wrap; if none does, the largest one.
void checkChoice(Mesh& m, const std::vector<Index>& key, const Walk& want,
                 const LeafRanks<kBits>& ranks) {
  LeafSets sets(key);
  for (Index i = 0; i < m.leaves(); ++i)
    if (key[at(i)] >= 0)
      m.forEachFace(i, [&](Index slot, const Cell& across, const Cell&, int) {
        sets.join(i, slot, ranks.boxOf(m.tree.local(), across));
      });
  const MainSets got = sets.mainSets(ranks, m.n * m.n * m.n + 1);
  std::vector<Index> size;
  for (std::size_t k = 0; k < want.size.size(); ++k)
    if (want.wraps[k])
      size.push_back(want.size[k]);
  if (size.empty() && !want.size.empty())
    size.push_back(*std::max_element(want.size.begin(), want.size.end()));
  PECLET_AMR_CHECK(got.size == size);
  int wrong = 0;
  for (Index i = 0; i < m.leaves(); ++i) {
    const int w = want.set[at(ranks.cellIndex(m.tree.local(), m.corner(i)))];
    const int k = got.part[at(i)];
    wrong += k >= 0 ? want.size[at(w)] != got.size[at(k)] : w >= 0 && want.wraps[at(w)];
  }
  PECLET_AMR_CHECK_EQ(wrong, 0);
}

struct Count {
  int sets = 0, wrap = 0, several = 0;  // sets; those that wrap; cases with two or more sets
};

/// The sets of `region` on `m`, by joins or by tags, against walk(). Returns them.
Walk check(Mesh& m, const Region& region, Count& count) {
  const LeafRanks<kBits> ranks(m.halo);
  const auto& tree = m.tree.local();
  std::vector<Index> key(at(m.leaves()), -1), leaf(at(m.n * m.n * m.n), -1);
  for (Index i = 0; i < m.leaves(); ++i) {
    const long s = m.width(i);
    const Cell lo = m.corner(i);
    std::array<double, 3> x{};
    for (std::size_t d = 0; d < 3; ++d)
      x[d] = (static_cast<double>(lo[d] + m.origin()[d]) + 0.5 * static_cast<double>(s)) /
             static_cast<double>(m.n);
    if (!region(x))
      continue;
    key[at(i)] = ranks.leafOrder(tree, lo);
    for (long k = 0; k < s * s * s; ++k)
      leaf[at(ranks.cellIndex(tree, {lo[0] + k % s, lo[1] + k / s % s, lo[2] + k / (s * s)}))] =
          key[at(i)];
  }
  MPI_Allreduce(MPI_IN_PLACE, leaf.data(), static_cast<int>(leaf.size() * sizeof(Index)) / 8,
                MPI_INT64_T, MPI_MAX, m.halo.comm());
  const Walk want = walk(m.n, leaf);
  for (const bool tags : {false, true}) {
    LeafSets sets(key);
    for (Index i = 0; i < m.leaves(); ++i)
      if (tags || key[at(i)] >= 0)  // link and join leave out the leaves in no set themselves
        m.forEachFace(i, [&](Index slot, const Cell& across, const Cell& lower, int axis) {
          if (tags)
            sets.link(i, 3 * ranks.cellIndex(tree, lower) + axis, true, ranks.boxOf(tree, lower));
          else
            sets.join(i, slot, ranks.boxOf(tree, across));
        });
    const MainSets got = sets.mainSets(ranks, 1);
    PECLET_AMR_CHECK_EQ(got.sets, static_cast<Index>(want.size.size()));
    PECLET_AMR_CHECK(got.size == want.size);
    PECLET_AMR_CHECK(got.wraps == want.wraps);
    int wrong = 0;
    for (Index i = 0; i < m.leaves(); ++i)
      wrong += got.part[at(i)] != want.set[at(ranks.cellIndex(tree, m.corner(i)))];
    PECLET_AMR_CHECK_EQ(wrong, 0);
  }
  checkChoice(m, key, want, ranks);
  count.sets += static_cast<int>(want.size.size());
  count.wrap += static_cast<int>(std::count(want.wraps.begin(), want.wraps.end(), 1));
  count.several += want.size.size() > 1;
  return want;
}

// ---- shapes ----

/// A region of cubes: `in` takes the position of the cube, 0 to 3 along each axis.
Region cubes(const std::function<bool(int, int, int)>& in) {
  return [in](const std::array<double, 3>& x) {
    return in(static_cast<int>(4 * x[0]), static_cast<int>(4 * x[1]), static_cast<int>(4 * x[2]));
  };
}

struct Shape {
  const char* name;
  Region region;
  bool wraps;
};

std::vector<Shape> shapes() {
  const auto middle = [](int a, int b) { return (a == 1 || a == 2) && b == 1; };
  const auto stair = [](int a, int b) { return b == a || b == (a + 1) % 4; };
  return {
      {"tube along x", cubes([=](int, int y, int z) { return middle(y, z); }), true},
      {"tube along y", cubes([=](int x, int, int z) { return middle(z, x); }), true},
      {"tube along z", cubes([=](int x, int y, int) { return middle(x, y); }), true},
      {"diagonal (1,1,0)", cubes([=](int x, int y, int z) { return z == 1 && stair(x, y); }), true},
      {"diagonal (1,1,1)", cubes([=](int x, int y, int z) {
         return (z == x && stair(x, y)) || (y == (x + 1) % 4 && stair(x, z));
       }),
       true},
      {"box across the x face",
       cubes([](int x, int y, int z) { return (x == 3 || x == 0) && y == 1 && z == 1; }), false},
      {"box across a corner", cubes([](int x, int y, int z) {
         return (x == 3 || x == 0) && (y == 3 || y == 0) && (z == 3 || z == 0);
       }),
       false},
      {"ring across the y face",
       cubes([](int x, int y, int z) { return x == 2 && y != 1 && z != 3 && !(y == 3 && z == 1); }),
       false},
      {"whole box", cubes([](int, int, int) { return true; }), true},
      {"nothing", cubes([](int, int, int) { return false; }), false},
  };
}

// ---- random ----

/// A sum of waves above a threshold.
Region randomLevelSet(unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> wave(-3, 3);
  std::uniform_real_distribution<double> phase(0.0, 2.0 * M_PI);
  std::vector<std::array<double, 4>> w;
  for (int k = 0; k < 10; ++k) {
    const double a = wave(rng), b = wave(rng), c = wave(rng);
    w.push_back({a, b, c, phase(rng)});
  }
  const double threshold = 0.4 * (seed % 5);
  return [w, threshold](const std::array<double, 3>& x) {
    double s = -threshold;
    for (const auto& q : w)
      s += std::sin(2.0 * M_PI * (q[0] * x[0] + q[1] * x[1] + q[2] * x[2]) + q[3]);
    return s > 0.0;
  };
}

void testMesh(const char* name, Mesh& m, bool print) {
  Count shaped, random;
  if (m.n >= 4)
    for (const Shape& s : shapes()) {
      const Walk w = check(m, s.region, shaped);
      const bool wraps = !w.wraps.empty() && w.wraps[0];
      PECLET_AMR_CHECK(w.size.size() <= 1 && wraps == s.wraps);
      if (w.size.size() > 1 || wraps != s.wraps)
        std::fprintf(stderr, "  %s: %s\n", name, s.name);
    }
  for (unsigned seed = 0; seed < 30; ++seed)
    check(m, randomLevelSet(seed), random);
  if (print)
    std::printf(
        "[leaf_sets] %s: %d shapes, %d wrap; 30 level sets, %d with several sets; of %d "
        "sets %d wrap\n",
        name, shaped.sets, shaped.wrap, random.several, random.sets, random.wrap);
  PECLET_AMR_CHECK(random.wrap > 0);
  PECLET_AMR_CHECK(m.n < 16 || (random.wrap < random.sets && random.several > 0));
}

/// Partial sets of one leaf each in a row, beside a set of two leaves: two sets, each listed once.
void testChain() {
  constexpr Index length = 1000;
  std::vector<detail::SetRecord> records{{length, length, 2, {}}};
  for (Index k = 0; k < length; ++k)
    records.push_back({k, k, 1, {}});
  for (Index k = 1; k < length; ++k)
    records.push_back({k - 1, k, 0, {}});
  const MainSets got = detail::MergedSets(records).choose(1);
  PECLET_AMR_CHECK_EQ(got.sets, Index(2));
  PECLET_AMR_CHECK_EQ(got.leaves, length + 2);
  PECLET_AMR_CHECK(got.size == (std::vector<Index>{length, 2}));
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  {
    testChain();
    Mesh one(16, 0, false, MPI_COMM_WORLD), graded(4, 2, true, MPI_COMM_WORLD);
    testMesh("cells of one size", one, rank == 0);
    testMesh("cells of three sizes", graded, rank == 0);
    Mesh block(1, 3, false, MPI_COMM_SELF), cell(1, 0, false, MPI_COMM_SELF);
    testMesh("one block", block, rank == 0);
    testMesh("one cell", cell, rank == 0);
  }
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
