// The connected sets of leaves over all ranks of a DistributedOctree, or over one Octree, and which
// of them are large.
//
// Every rank joins its own leaves with a union-find. Then one gather gives every rank the sizes of
// all these partial sets and the pairs of them that touch across a rank face, and every rank merges
// them alike. So all ranks choose and number the large sets alike, and the choice does not depend
// on the decomposition.
//
// A set may close on itself through the periodic faces of the domain. To see this, every leaf
// carries the periodic box in which its copy lies when the set is laid out in space without a jump
// (a shift in whole boxes, relative to the representative of the set). Two ways to the same leaf
// that end in different boxes show that the set wraps around the domain.
#ifndef PECLET_AMR_LEAF_SETS_HPP
#define PECLET_AMR_LEAF_SETS_HPP

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/common.hpp"
#include "peclet/amr/leaf_halo.hpp"
#include "peclet/core/common/mpi.hpp"

namespace peclet::amr {

/// A shift in whole periodic boxes along x, y, z.
struct BoxShift {
  std::array<int, 3> along{};

  bool isZero() const { return *this == BoxShift{}; }
  auto operator<=>(const BoxShift&) const = default;
  friend BoxShift operator+(BoxShift a, const BoxShift& b) {
    for (std::size_t d = 0; d < 3; ++d)
      a.along[d] += b.along[d];
    return a;
  }
  friend BoxShift operator-(BoxShift a, const BoxShift& b) {
    for (std::size_t d = 0; d < 3; ++d)
      a.along[d] -= b.along[d];
    return a;
  }
};

/// The other ranks, as a search over the leaves needs them. Default: there are none.
template <unsigned Bits>
class LeafRanks {
 public:
  using Octree = BlockOctree<3, Bits>;
  LeafRanks() = default;
  /// `halo` is finalized and outlives this object. All members but the corner functions are then
  /// collective.
  explicit LeafRanks(const LeafHalo<3, Bits>& halo) : halo_(&halo) {}

  bool distributed() const { return halo_ != nullptr; }
  /// Append the owners' values for the ghost slots to `x`, or refresh them there.
  template <class T>
  void refresh(std::vector<T>& x) const {
    if (!halo_)
      return;
    x.resize(static_cast<std::size_t>(halo_->extendedSize()));
    halo_->exchangeHost(x);
  }
  /// `mine` of all ranks, one after the other.
  template <class T>
  std::vector<T> gather(std::vector<T> mine) const {
    if (!halo_)
      return mine;
    int ranks = 1;
    MPI_Comm_size(halo_->comm(), &ranks);
    const int count = static_cast<int>(mine.size() * sizeof(T));
    std::vector<int> counts(static_cast<std::size_t>(ranks)), first(counts.size(), 0);
    MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, halo_->comm());
    std::partial_sum(counts.begin(), counts.end() - 1, first.begin() + 1);
    std::vector<T> all(static_cast<std::size_t>(first.back() + counts.back()) / sizeof(T));
    MPI_Allgatherv(mine.data(), count, MPI_BYTE, all.data(), counts.data(), first.data(), MPI_BYTE,
                   halo_->comm());
    return all;
  }
  /// The sum of `x` over the ranks.
  Index sum(Index x) const {
    const std::vector<Index> all = gather(std::vector<Index>{x});
    return std::accumulate(all.begin(), all.end(), Index(0));
  }

  /// `corner`, in finest cells of the block of octree `t`, in the grid of finest cells of the whole
  /// domain; an image behind a periodic face becomes the cell itself.
  std::array<long, 3> inDomain(const Octree& t, std::array<long, 3> corner) const {
    const std::array<long, 3> n = extent(t);
    for (std::size_t d = 0; d < 3; ++d)
      corner[d] = (corner[d] + (halo_ ? halo_->fineOrigin()[d] : 0L) + n[d]) % n[d];
    return corner;
  }
  /// The periodic box that holds `corner` (as in inDomain): 0 along every axis in the domain.
  BoxShift boxOf(const Octree& t, const std::array<long, 3>& corner) const {
    const std::array<long, 3> n = extent(t);
    BoxShift box{};
    for (std::size_t d = 0; d < 3; ++d) {
      const long c = corner[d] + (halo_ ? halo_->fineOrigin()[d] : 0L);
      box.along[d] = static_cast<int>(c >= 0 ? c / n[d] : -((n[d] - 1 - c) / n[d]));
    }
    return box;
  }
  /// Index of that cell, x fastest.
  Index cellIndex(const Octree& t, const std::array<long, 3>& corner) const {
    const std::array<long, 3> n = extent(t), g = inDomain(t, corner);
    return g[0] + static_cast<Index>(n[0]) * (g[1] + static_cast<Index>(n[1]) * g[2]);
  }
  /// Its Morton code: the order of the leaves of one Octree over the whole domain.
  Index leafOrder(const Octree& t, const std::array<long, 3>& corner) const {
    const std::array<long, 3> g = inDomain(t, corner);
    std::array<typename Octree::Coord, 3> c{};
    for (std::size_t d = 0; d < 3; ++d)
      c[d] = static_cast<typename Octree::Coord>(g[d]);
    return static_cast<Index>(Octree::M::encode(c).code());
  }

 private:
  /// The domain in finest cells.
  std::array<long, 3> extent(const Octree& t) const {
    if (halo_)
      return halo_->globalFine();
    std::array<long, 3> n{};
    for (int d = 0; d < 3; ++d)
      n[static_cast<std::size_t>(d)] = static_cast<long>(t.brick()[d]) << t.lmax();
    return n;
  }
  const LeafHalo<3, Bits>* halo_ = nullptr;
};

/// The connected sets of leaves, over all ranks, and the main ones: every set of at least the asked
/// number of leaves and every set that wraps around the periodic domain; if there is none, the
/// largest set (of equal ones that with the smallest key).
struct MainSets {
  std::vector<int> part;    ///< per leaf of this rank: its main set, −1 = in none
  std::vector<Index> size;  ///< leaves of each main set; numbered by their smallest keys
  std::vector<char> wraps;  ///< of each main set: 1 = it closes on itself through periodic faces
  Index sets = 0;           ///< number of all sets
  Index leaves = 0;         ///< leaves of all sets
  Index largestOther = 0;   ///< leaves of the largest set that is not main

  /// Leaves outside the main sets.
  Index leavesOther() const { return leaves - std::accumulate(size.begin(), size.end(), Index(0)); }
};

namespace detail {

/// Where a member lies: in the set `set`, `box` boxes from the representative of that set.
struct Place {
  Index set = -1;  ///< −1 = in no set
  BoxShift box{};
};

/// Union-find over 0 .. n-1 with a shift per member; the smallest member represents a set.
class DisjointSets {
 public:
  explicit DisjointSets(std::size_t n) : parent_(n), box_(n, BoxShift{}), loop_(n, BoxShift{}) {
    std::iota(parent_.begin(), parent_.end(), Index(0));
  }
  Index find(Index i) { return locate(i).set; }
  Place locate(Index i) {
    BoxShift box{};
    while (up(i) != i) {
      boxOf(i) = boxOf(i) + boxOf(up(i));  // of a representative: 0
      up(i) = up(up(i));
      box = box + boxOf(i);
      i = up(i);
    }
    return {i, box};
  }
  /// Join the sets of `i` and `j`, where j lies `shift` boxes further than i.
  void join(Index i, Index j, const BoxShift& shift) {
    const Place a = locate(i), b = locate(j);
    const BoxShift apart = a.box + shift - b.box;  // from representative to representative
    if (a.set == b.set) {
      if (!apart.isZero())
        loop_[static_cast<std::size_t>(a.set)] = apart;
      return;
    }
    const auto [lo, hi] = std::minmax(a.set, b.set);
    up(hi) = lo;
    boxOf(hi) = hi == b.set ? apart : BoxShift{} - apart;
    if (loop(lo).isZero())
      loop_[static_cast<std::size_t>(lo)] = loop(hi);
  }
  /// A shift by which the set of representative `r` meets itself, 0 = it does not wrap around.
  const BoxShift& loop(Index r) const { return loop_[static_cast<std::size_t>(r)]; }

 private:
  Index& up(Index i) { return parent_[static_cast<std::size_t>(i)]; }
  BoxShift& boxOf(Index i) { return box_[static_cast<std::size_t>(i)]; }
  std::vector<Index> parent_;
  std::vector<BoxShift> box_;   // from the parent
  std::vector<BoxShift> loop_;  // at the representative
};

/// What a rank tells the others: the partial set b lies `shift` boxes further than the partial set
/// a, and they are one set. With a == b it gives the leaves of a and its loop. A label < 0 is a tag
/// of LeafSets::link.
struct SetRecord {
  Index a, b;
  Index leaves;
  BoxShift shift;
};

/// The partial sets of all ranks, merged.
class MergedSets {
 public:
  explicit MergedSets(const std::vector<SetRecord>& records)
      : label_(labelsOf(records)), sets_(label_.size()), size_(label_.size(), 0) {
    for (const SetRecord& r : records)
      sets_.join(node(r.a), node(r.b), r.shift);
    for (const SetRecord& r : records)
      size_[static_cast<std::size_t>(sets_.find(node(r.a)))] += r.leaves;
  }

  /// Everything but MainSets::part.
  MainSets choose(Index minLeaves) {
    MainSets out;
    part_.assign(label_.size(), -1);
    const std::vector<std::size_t> roots = rootsByKey();
    std::size_t largest = 0;  // of equal sets the first
    bool found = false;
    for (std::size_t k = 0; k < roots.size(); ++k) {
      out.leaves += size_[roots[k]];
      if (size_[roots[k]] > size_[roots[largest]])
        largest = k;
      found = found || isMain(roots[k], minLeaves);
    }
    out.sets = static_cast<Index>(roots.size());
    for (std::size_t k = 0; k < roots.size(); ++k) {
      const Index size = size_[roots[k]];
      if (found ? isMain(roots[k], minLeaves) : k == largest) {
        part_[roots[k]] = static_cast<int>(out.size.size());
        out.size.push_back(size);
        out.wraps.push_back(wraps(roots[k]));
      } else {
        out.largestOther = std::max(out.largestOther, size);
      }
    }
    return out;
  }
  /// The number of the main set that holds the partial set `label`, −1 = none.
  int partOf(Index label) { return part_[static_cast<std::size_t>(sets_.find(node(label)))]; }

 private:
  bool wraps(std::size_t root) const { return !sets_.loop(static_cast<Index>(root)).isZero(); }
  bool isMain(std::size_t root, Index minLeaves) const {
    return size_[root] >= minLeaves || wraps(root);
  }
  static std::vector<Index> labelsOf(const std::vector<SetRecord>& records) {
    std::vector<Index> labels;
    for (const SetRecord& r : records)
      labels.insert(labels.end(), {r.a, r.b});
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    return labels;
  }
  /// The representatives of the sets, in the order of their smallest keys.
  std::vector<std::size_t> rootsByKey() {
    std::vector<std::size_t> roots;
    std::vector<char> seen(label_.size(), 0);
    for (std::size_t k = 0; k < label_.size(); ++k) {
      const auto root = static_cast<std::size_t>(sets_.find(static_cast<Index>(k)));
      if (label_[k] < 0 || seen[root])
        continue;
      seen[root] = 1;
      roots.push_back(root);
    }
    return roots;
  }
  Index node(Index label) const {
    return std::lower_bound(label_.begin(), label_.end(), label) - label_.begin();
  }

  std::vector<Index> label_;  // rising
  DisjointSets sets_;
  std::vector<Index> size_;  // at the representative
  std::vector<int> part_;    // likewise: its main set, −1 = none
};

}  // namespace detail

/// Sets of leaves, made by joining two leaves at a time.
class LeafSets {
 public:
  /// `key` per leaf: a number >= 0 that no other leaf has, on any rank; −1 = in no set.
  explicit LeafSets(std::vector<Index> key) : key_(std::move(key)), sets_(key_.size()) {}

  /// Join the sets of leaf `i` and of slot `j`: a leaf, or the ghost of another rank's leaf.
  /// Nothing happens if j < 0 or if one of them is in no set. `shift`: the box that holds the copy
  /// of j next to leaf i, where leaf i itself is in the domain (LeafRanks::boxOf).
  void join(Index i, Index j, const BoxShift& shift) {
    if (j < 0)
      return;
    if (j >= numLeaves())
      across_.push_back({i, j, shift});
    else if (keyOf(i) >= 0 && keyOf(j) >= 0)
      sets_.join(i, j, shift);
  }
  /// Join the sets of all leaves that have the same `tag` >= 0. `shared`: another rank may use this
  /// tag too; then every rank that does says so. A tag stands for one place in the domain; `shift`
  /// is the box that holds the copy of that place next to leaf i, as in join. Nothing happens if
  /// leaf i is in no set.
  void link(Index i, Index tag, bool shared, const BoxShift& shift) {
    if (keyOf(i) >= 0)
      links_.push_back({tag, i, shared, shift});
  }

  /// Collective. Call it once, after all joins. Main: the sets of at least `minLeaves` leaves and
  /// those that wrap around.
  template <unsigned Bits>
  MainSets mainSets(const LeafRanks<Bits>& ranks, Index minLeaves) {
    std::vector<detail::SetRecord> records;
    joinLinks();
    std::vector<detail::Place> place = partialSets(records);
    ranks.refresh(place);
    addContacts(place, records);
    detail::MergedSets all(ranks.gather(std::move(records)));
    MainSets out = all.choose(minLeaves);
    out.part.assign(key_.size(), -1);
    for (Index i = 0; i < numLeaves(); ++i) {  // a representative comes before its set
      if (keyOf(i) < 0)
        continue;
      const Index r = sets_.find(i);
      out.part[at(i)] = r == i ? all.partOf(place[at(i)].set) : out.part[at(r)];
    }
    return out;
  }

 private:
  struct Link {
    Index tag, leaf;
    bool shared;
    BoxShift shift;
  };
  struct Contact {
    Index leaf, ghost;
    BoxShift shift;
  };
  static std::size_t at(Index i) { return static_cast<std::size_t>(i); }
  Index numLeaves() const { return static_cast<Index>(key_.size()); }
  Index keyOf(Index i) const { return key_[at(i)]; }

  void joinLinks() {
    std::sort(links_.begin(), links_.end(),
              [](const Link& a, const Link& b) { return a.tag < b.tag; });
    for (std::size_t k = 1; k < links_.size(); ++k)
      if (links_[k].tag == links_[k - 1].tag)
        sets_.join(links_[k].leaf, links_[k - 1].leaf, links_[k].shift - links_[k - 1].shift);
  }
  /// The place of every leaf, where the label of a set is its smallest key on this rank. Appends
  /// the size and the loop of each set.
  std::vector<detail::Place> partialSets(std::vector<detail::SetRecord>& records) {
    std::vector<Index> least(key_.size(), std::numeric_limits<Index>::max()), size(key_.size(), 0);
    for (Index i = 0; i < numLeaves(); ++i)
      if (keyOf(i) >= 0) {
        const std::size_t r = at(sets_.find(i));
        least[r] = std::min(least[r], keyOf(i));
        ++size[r];
      }
    std::vector<detail::Place> place(key_.size());
    for (Index i = 0; i < numLeaves(); ++i)
      if (keyOf(i) >= 0) {
        place[at(i)] = sets_.locate(i);
        const Index label = place[at(i)].set = least[at(place[at(i)].set)];
        if (size[at(i)] > 0)
          records.push_back({label, label, size[at(i)], sets_.loop(i)});
      }
    return place;
  }
  /// The pairs of labels in one set, across rank faces and from shared tags; each pair once per
  /// shift.
  void addContacts(const std::vector<detail::Place>& place,
                   std::vector<detail::SetRecord>& records) const {
    std::vector<std::tuple<Index, Index, BoxShift>> pairs;
    for (const auto& [i, j, shift] : across_) {
      const detail::Place &a = place[at(i)], &b = place[at(j)];
      if (a.set < 0 || b.set < 0)
        continue;
      const BoxShift apart = a.box + shift - b.box;
      if (a.set <= b.set)
        pairs.emplace_back(a.set, b.set, apart);
      else
        pairs.emplace_back(b.set, a.set, BoxShift{} - apart);
    }
    for (const Link& k : links_)
      if (k.shared) {
        const detail::Place& a = place[at(k.leaf)];
        pairs.emplace_back(-1 - k.tag, a.set, BoxShift{} - (a.box + k.shift));
      }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    for (const auto& [a, b, shift] : pairs)
      records.push_back({a, b, 0, shift});
  }

  std::vector<Index> key_;
  detail::DisjointSets sets_;
  std::vector<Contact> across_;
  std::vector<Link> links_;
};

}  // namespace peclet::amr

#endif  // PECLET_AMR_LEAF_SETS_HPP
