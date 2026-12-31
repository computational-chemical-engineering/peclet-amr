// The connected parts of the fluid, i.e. leaves joined through faces of openness > 0, and the
// removal of the mean of each part (docs/amr_domain_bc.md §4.5). With no open domain face the
// pressure of every part is free up to its own constant.
//
// The ghost projection takes its parts from findPocketCells (ghost_projection.hpp), which joins
// them over the ranks. labelFluidParts, for the aperture projection, knows a single Octree only:
// its labels are not joined across blocks, so that solve on a DistributedOctree, at one rank too,
// still removes one mean over all parts. With two or more parts it diverges, and AmrFlow::step
// throws.
#ifndef PECLET_AMR_FLUID_PARTS_HPP
#define PECLET_AMR_FLUID_PARTS_HPP

#include <algorithm>
#include <cstddef>
#include <functional>
#include <Kokkos_Core.hpp>
#include <vector>

#include "peclet/amr/common.hpp"
#include "peclet/amr/poisson.hpp"
#include "peclet/core/common/view.hpp"

namespace peclet::amr {

/// Host labels: `label[i]` is the part of leaf i in [0, count), or −1 for a leaf in no part.
struct FluidParts {
  std::vector<int> label;
  int count = 0;
};

/// Label the parts that contain at least one leaf with `seed(i)`, in the order of their first such
/// leaf. A part takes in every leaf it reaches, whether `seed` holds there or not. Serial walk over
/// the openness of `ap` (a single Octree).
template <int Dim, unsigned Bits, class SeedFn>
FluidParts labelFluidParts(const AmrPoisson<Dim, Bits>& ap, SeedFn&& seed) {
  const Index n = ap.numLeaves();
  FluidParts parts;
  parts.label.assign(static_cast<std::size_t>(n), -1);
  std::vector<Index> stack;
  for (Index s = 0; s < n; ++s) {
    if (parts.label[static_cast<std::size_t>(s)] >= 0 || !seed(s))
      continue;
    const int id = parts.count++;
    parts.label[static_cast<std::size_t>(s)] = id;
    stack.assign(1, s);
    while (!stack.empty()) {
      const Index i = stack.back();
      stack.pop_back();
      ap.forEachFaceFull(i, [&](Index j, int, int, double, double, double alpha) {
        if (alpha > 0.0 && j < n && parts.label[static_cast<std::size_t>(j)] < 0) {
          parts.label[static_cast<std::size_t>(j)] = id;
          stack.push_back(j);
        }
      });
    }
  }
  return parts;
}

/// Whether leaf `i` shares an open face with another leaf, i.e. has a pressure equation.
template <int Dim, unsigned Bits>
bool hasOpenFace(const AmrPoisson<Dim, Bits>& ap, Index i) {
  bool open = false;
  ap.forEachFaceFull(i, [&](Index j, int, int, double, double, double alpha) {
    open = open || (alpha > 0.0 && j < ap.numLeaves());
  });
  return open;
}

/// The leaves of each part whose pressure has a free constant, on the device. A part that touches
/// an open domain face (none exist yet) has no such constant: leave it out of the labels.
struct PartMeans {
  /// Parts above this size get a reduction each; the smaller ones share one kernel, a part per
  /// work item, so that many sealed pockets cost no more launches than one.
  static constexpr Index kSmall = 512;

  int count = 0;            ///< number of parts, the large ones first; 0 = remove one global mean
  int numLarge = 0;         ///< parts above kSmall
  std::vector<Index> host;  ///< host copy of `start`
  View<Index> start, cell;  ///< the leaves of part k on this rank: cell[start[k] .. start[k+1])

  bool active() const { return count > 0; }
};

/// Upload the parts: `label` per leaf of this rank, −1 = in none, and the leaves of each part over
/// all ranks. With fewer than two the result is inactive: the solver then keeps its one mean over
/// all fluid cells, which is the same projection.
inline PartMeans buildPartMeans(const std::vector<int>& label, const std::vector<Index>& size) {
  PartMeans m;
  if (size.size() < 2)
    return m;
  std::vector<Index> here(size.size(), 0);  // leaves on this rank
  for (const int k : label)
    if (k >= 0)
      ++here[static_cast<std::size_t>(k)];
  std::vector<std::size_t> place(size.size());  // of a label in the order "large parts first"
  m.host.assign(1, 0);
  for (const bool large : {true, false})
    for (std::size_t k = 0; k < size.size(); ++k)
      if ((size[k] > PartMeans::kSmall) == large) {
        place[k] = m.host.size() - 1;
        m.host.push_back(m.host.back() + here[k]);
        m.numLarge += large ? 1 : 0;
      }
  std::vector<Index> cell(static_cast<std::size_t>(m.host.back()));
  std::vector<Index> next(m.host.begin(), m.host.end() - 1);
  for (std::size_t i = 0; i < label.size(); ++i)
    if (label[i] >= 0)
      cell[static_cast<std::size_t>(next[place[static_cast<std::size_t>(label[i])]]++)] =
          static_cast<Index>(i);
  m.count = static_cast<int>(size.size());
  m.start = toDevice(m.host, "parts_start");
  m.cell = toDevice(cell, "parts_cell");
  return m;
}

/// The same for the parts of a single Octree.
inline PartMeans buildPartMeans(const FluidParts& parts) {
  std::vector<Index> size(static_cast<std::size_t>(parts.count), 0);
  for (const int k : parts.label)
    if (k >= 0)
      ++size[static_cast<std::size_t>(k)];
  return buildPartMeans(parts.label, size);
}

/// Subtract from `u`, in each part, its volume-weighted mean over that part. Leaves in no part keep
/// their value.
inline void removePartMeans(const PartMeans& parts, View<const double> invVol, View<double> u) {
  auto start = parts.start;
  auto cell = parts.cell;
  for (int k = 0; k < parts.numLarge; ++k) {
    const Kokkos::RangePolicy<> range(parts.host[static_cast<std::size_t>(k)],
                                      parts.host[static_cast<std::size_t>(k) + 1]);
    double su = 0.0, sv = 0.0;
    Kokkos::parallel_reduce(
        "amr::part_mean", range,
        KOKKOS_LAMBDA(const Index q, double& a, double& b) {
          const Index i = cell(q);
          a += u(i) / invVol(i);
          b += 1.0 / invVol(i);
        },
        su, sv);
    const double mean = su / sv;
    Kokkos::parallel_for(
        "amr::part_mean_sub", range, KOKKOS_LAMBDA(const Index q) { u(cell(q)) -= mean; });
  }
  Kokkos::parallel_for(
      "amr::part_mean_small", Kokkos::RangePolicy<>(parts.numLarge, parts.count),
      KOKKOS_LAMBDA(const Index k) {
        double su = 0.0, sv = 0.0;
        for (Index q = start(k); q < start(k + 1); ++q) {
          su += u(cell(q)) / invVol(cell(q));
          sv += 1.0 / invVol(cell(q));
        }
        const double mean = su / sv;
        for (Index q = start(k); q < start(k + 1); ++q)
          u(cell(q)) -= mean;
      });
}

/// Replaces the given numbers by their sums over the ranks.
using SumsOverRanks = std::function<void(std::vector<double>&)>;

/// removePartMeans where the parts extend over ranks: the means are those over all of them, by one
/// reduction for all parts together.
inline void removePartMeansOnRanks(const PartMeans& parts, View<const double> invVol,
                                   View<double> u, const SumsOverRanks& sumOverRanks) {
  auto start = parts.start;
  auto cell = parts.cell;
  const Kokkos::RangePolicy<> smallParts(parts.numLarge, parts.count);
  View<double> sum("part_sums", 2 * static_cast<std::size_t>(parts.count));  // u V and V per part
  Kokkos::parallel_for(
      "amr::part_sums_small", smallParts, KOKKOS_LAMBDA(const Index k) {
        for (Index q = start(k); q < start(k + 1); ++q) {
          sum(2 * k) += u(cell(q)) / invVol(cell(q));
          sum(2 * k + 1) += 1.0 / invVol(cell(q));
        }
      });
  std::vector<double> sums = toVector(sum);
  const auto cellsOf = [&parts](int k) {
    return Kokkos::RangePolicy<>(parts.host[static_cast<std::size_t>(k)],
                                 parts.host[static_cast<std::size_t>(k) + 1]);
  };
  for (int k = 0; k < parts.numLarge; ++k)
    Kokkos::parallel_reduce(
        "amr::part_sums", cellsOf(k),
        KOKKOS_LAMBDA(const Index q, double& a, double& b) {
          a += u(cell(q)) / invVol(cell(q));
          b += 1.0 / invVol(cell(q));
        },
        sums[2 * static_cast<std::size_t>(k)], sums[2 * static_cast<std::size_t>(k) + 1]);
  sumOverRanks(sums);
  for (int k = 0; k < parts.numLarge; ++k) {
    const double mean =
        sums[2 * static_cast<std::size_t>(k)] / sums[2 * static_cast<std::size_t>(k) + 1];
    Kokkos::parallel_for(
        "amr::part_mean_sub", cellsOf(k), KOKKOS_LAMBDA(const Index q) { u(cell(q)) -= mean; });
  }
  sum = toDevice(sums, "part_sums");
  Kokkos::parallel_for(
      "amr::part_mean_sub_small", smallParts, KOKKOS_LAMBDA(const Index k) {
        for (Index q = start(k); q < start(k + 1); ++q)
          u(cell(q)) -= sum(2 * k) / sum(2 * k + 1);
      });
}

}  // namespace peclet::amr

#endif  // PECLET_AMR_FLUID_PARTS_HPP
