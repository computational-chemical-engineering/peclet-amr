// The connected sets of leaves over all ranks of a DistributedOctree, or over one Octree, and which
// of them are large.
//
// Every rank joins its own leaves with a union-find. Then one gather gives every rank the sizes of
// all these partial sets and the pairs of them that touch across a rank face, and every rank merges
// them alike. So all ranks choose and number the large sets alike, and the choice does not depend
// on the decomposition.
#ifndef PECLET_AMR_LEAF_SETS_HPP
#define PECLET_AMR_LEAF_SETS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "peclet/amr/block_octree.hpp"
#include "peclet/amr/common.hpp"
#include "peclet/amr/leaf_halo.hpp"
#include "peclet/core/common/mpi.hpp"

namespace peclet::amr {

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
  std::vector<Index> gather(std::vector<Index> mine) const {
    if (!halo_)
      return mine;
    int ranks = 1;
    MPI_Comm_size(halo_->comm(), &ranks);
    const int count = static_cast<int>(mine.size() * sizeof(Index));
    std::vector<int> counts(static_cast<std::size_t>(ranks)), first(counts.size(), 0);
    MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, halo_->comm());
    std::partial_sum(counts.begin(), counts.end() - 1, first.begin() + 1);
    std::vector<Index> all(static_cast<std::size_t>(first.back() + counts.back()) / sizeof(Index));
    MPI_Allgatherv(mine.data(), count, MPI_BYTE, all.data(), counts.data(), first.data(), MPI_BYTE,
                   halo_->comm());
    return all;
  }
  /// The sum of `x` over the ranks.
  Index sum(Index x) const {
    const std::vector<Index> all = gather({x});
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
/// number of leaves; if there is none, the largest set (of equal ones that with the smallest key).
struct MainSets {
  std::vector<int> part;    ///< per leaf of this rank: its main set, −1 = in none
  std::vector<Index> size;  ///< leaves of each main set; numbered by their smallest keys
  Index sets = 0;           ///< number of all sets
  Index leaves = 0;         ///< leaves of all sets
  Index largestOther = 0;   ///< leaves of the largest set that is not main

  /// Leaves outside the main sets.
  Index leavesOther() const { return leaves - std::accumulate(size.begin(), size.end(), Index(0)); }
};

namespace detail {

/// Union-find over 0 .. n-1; the smallest member represents a set.
class DisjointSets {
 public:
  explicit DisjointSets(std::size_t n) : parent_(n) {
    std::iota(parent_.begin(), parent_.end(), Index(0));
  }
  Index find(Index i) {
    while (up(i) != i)
      i = up(i) = up(up(i));
    return i;
  }
  void join(Index i, Index j) {
    const auto [lo, hi] = std::minmax({find(i), find(j)});
    up(hi) = lo;
  }

 private:
  Index& up(Index i) { return parent_[static_cast<std::size_t>(i)]; }
  std::vector<Index> parent_;
};

/// The partial sets of all ranks, merged. A record is (label, label, leaves) for a partial set or
/// (label, label, 0) for two labels in one set; a label < 0 is a tag of LeafSets::link.
class MergedSets {
 public:
  explicit MergedSets(const std::vector<Index>& records)
      : label_(labelsOf(records)), sets_(label_.size()), size_(label_.size(), 0) {
    for (std::size_t r = 0; r < records.size(); r += 3)
      sets_.join(node(records[r]), node(records[r + 1]));
    for (std::size_t r = 0; r < records.size(); r += 3)
      size_[static_cast<std::size_t>(sets_.find(node(records[r])))] += records[r + 2];
  }

  /// Everything but MainSets::part.
  MainSets choose(Index minLeaves) {
    MainSets out;
    part_.assign(label_.size(), -1);
    const std::vector<std::size_t> roots = rootsByKey();
    std::size_t largest = 0;  // of equal sets the first
    for (std::size_t k = 0; k < roots.size(); ++k) {
      out.leaves += size_[roots[k]];
      if (size_[roots[k]] > size_[roots[largest]])
        largest = k;
    }
    out.sets = static_cast<Index>(roots.size());
    for (std::size_t k = 0; k < roots.size(); ++k) {
      const Index size = size_[roots[k]];
      if (size >= minLeaves || k == largest) {
        part_[roots[k]] = static_cast<int>(out.size.size());
        out.size.push_back(size);
      } else {
        out.largestOther = std::max(out.largestOther, size);
      }
    }
    return out;
  }
  /// The number of the main set that holds the partial set `label`, −1 = none.
  int partOf(Index label) { return part_[static_cast<std::size_t>(sets_.find(node(label)))]; }

 private:
  static std::vector<Index> labelsOf(const std::vector<Index>& records) {
    std::vector<Index> labels;
    for (std::size_t r = 0; r < records.size(); r += 3)
      labels.insert(labels.end(), {records[r], records[r + 1]});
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
      if (label_[k] >= 0 && !seen[root]++)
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
  /// Nothing happens if j < 0 or if one of them is in no set.
  void join(Index i, Index j) {
    if (j < 0)
      return;
    if (j >= numLeaves())
      across_.push_back({i, j});
    else if (keyOf(i) >= 0 && keyOf(j) >= 0)
      sets_.join(i, j);
  }
  /// Join the sets of all leaves that have the same `tag` >= 0. `shared`: another rank may use this
  /// tag too; then every rank that does says so.
  void link(Index i, Index tag, bool shared) { links_.push_back({tag, i, shared}); }

  /// Collective. Call it once, after all joins. Main: the sets of at least `minLeaves` leaves.
  template <unsigned Bits>
  MainSets mainSets(const LeafRanks<Bits>& ranks, Index minLeaves) {
    std::vector<Index> records;
    joinLinks();
    std::vector<Index> label = partialSets(records);
    ranks.refresh(label);
    addContacts(label, records);
    detail::MergedSets all(ranks.gather(std::move(records)));
    MainSets out = all.choose(minLeaves);
    out.part.assign(key_.size(), -1);
    for (Index i = 0; i < numLeaves(); ++i) {  // a representative comes before its set
      if (keyOf(i) < 0)
        continue;
      const Index r = sets_.find(i);
      out.part[at(i)] = r == i ? all.partOf(label[at(i)]) : out.part[at(r)];
    }
    return out;
  }

 private:
  struct Link {
    Index tag, leaf;
    bool shared;
  };
  static std::size_t at(Index i) { return static_cast<std::size_t>(i); }
  Index numLeaves() const { return static_cast<Index>(key_.size()); }
  Index keyOf(Index i) const { return key_[at(i)]; }

  void joinLinks() {
    std::sort(links_.begin(), links_.end(),
              [](const Link& a, const Link& b) { return a.tag < b.tag; });
    for (std::size_t k = 1; k < links_.size(); ++k)
      if (links_[k].tag == links_[k - 1].tag)
        sets_.join(links_[k].leaf, links_[k - 1].leaf);
  }
  /// The label of every leaf: the smallest key in its set on this rank, −1 = in no set. Appends the
  /// size of each set.
  std::vector<Index> partialSets(std::vector<Index>& records) {
    std::vector<Index> least(key_.size(), std::numeric_limits<Index>::max()), size(key_.size(), 0);
    for (Index i = 0; i < numLeaves(); ++i)
      if (keyOf(i) >= 0) {
        const std::size_t r = at(sets_.find(i));
        least[r] = std::min(least[r], keyOf(i));
        ++size[r];
      }
    std::vector<Index> label(key_.size(), -1);
    for (Index i = 0; i < numLeaves(); ++i)
      if (keyOf(i) >= 0) {
        label[at(i)] = least[at(sets_.find(i))];
        if (size[at(i)] > 0)
          records.insert(records.end(), {label[at(i)], label[at(i)], size[at(i)]});
      }
    return label;
  }
  /// The pairs of labels in one set, each once: across rank faces, and from shared tags.
  void addContacts(const std::vector<Index>& label, std::vector<Index>& records) const {
    std::vector<std::array<Index, 2>> pairs;
    for (const auto& [i, j] : across_)
      if (label[at(i)] >= 0 && label[at(j)] >= 0)
        pairs.push_back(
            {std::min(label[at(i)], label[at(j)]), std::max(label[at(i)], label[at(j)])});
    for (const Link& k : links_)
      if (k.shared)
        pairs.push_back({-1 - k.tag, label[at(k.leaf)]});
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    for (const auto& p : pairs)
      records.insert(records.end(), {p[0], p[1], 0});
  }

  std::vector<Index> key_;
  detail::DisjointSets sets_;
  std::vector<std::array<Index, 2>> across_;  // (leaf, ghost slot)
  std::vector<Link> links_;
};

}  // namespace peclet::amr

#endif  // PECLET_AMR_LEAF_SETS_HPP
