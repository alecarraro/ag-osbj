/*! \file
    \brief BulkPipeline: tiles loaded by TMA bulk copies in producer warps, read by consumer warps.
*/

#pragma once

#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/layout.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/cutlass.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace jacobi::internal {

/// A range of items: first .. first + count - 1.
struct BalancedRange {
    int first, count;
};

/// Returns part `part` of `parts` balanced ranges over `total` items.
CUTE_HOST_DEVICE constexpr BalancedRange balanced_range(int total, int parts, int part) {
    int const q = total / parts, rem = total % parts;
    return {part * q + (part < rem ? part : rem), q + (part < rem ? 1 : 0)};
}

/// One item of a BulkPipeline: column j of its tile starts at columns[j] + row0.
struct BulkItem {
    double const* const* columns;
    int row0;
};

/// A Rows x Cols stage, column-major at pitch Pitch.
template<int Rows, int Pitch, int Cols>
using PitchedStage = cute::Layout<cute::Shape<cute::Int<Rows>, cute::Int<Cols>>,
                                  cute::Stride<cute::_1, cute::Int<Pitch>>>;

/// Depth stages of Rows x Cols tiles: item i in stage i % Depth, loaded by Producers warps, released by its readers.
/// Column j of a stage is Pitch contiguous elements from StageLayout's (0, j).
template<int Rows, int Pitch, int Cols, int Depth, int Producers,
         class StageLayout = PitchedStage<Rows, Pitch, Cols>>
struct BulkPipeline {
    static_assert(Depth >= 2, "At least two stages");
    static_assert(Cols % Producers == 0, "The producers share a tile's columns evenly");
    static constexpr int rows = Rows;
    static constexpr int pitch = Pitch;
    static constexpr int cols = Cols;
    static constexpr int depth = Depth;
    static constexpr int producers = Producers;
    static constexpr int producer_cols = cols / producers;  ///< a warp issues its lanes' bulk copies one at a time
    /// At least pitch * cols, and the layout's extent rounded up to 16 bytes.
    static constexpr int stage_elems = cute::max(pitch * cols, (int(cute::cosize(StageLayout{})) + 1) / 2 * 2);
    static constexpr std::size_t stage_bytes = std::size_t(stage_elems) * sizeof(double);
    static constexpr std::size_t bytes = depth * stage_bytes;                          ///< all stages
    static constexpr std::size_t barrier_bytes = 2 * depth * sizeof(std::uint64_t);  ///< full, then empty
    static constexpr unsigned column_bytes = unsigned(rows * sizeof(double));        ///< one bulk copy
    static_assert(pitch * sizeof(double) % 16 == 0 && column_bytes % 16 == 0,
                  "Bulk copies need 16-byte aligned columns of a multiple of 16 bytes");
    static_assert(cute::rank(StageLayout{}) == 2 && cute::size(StageLayout{}) == rows * cols, "Rows x Cols stages");
    static constexpr bool pitched = std::is_same_v<StageLayout, PitchedStage<Rows, Pitch, Cols>>;  ///< the default

    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    double* stages;           ///< `bytes` of shared memory, 16-byte aligned
    std::uint64_t* barriers;  ///< `barrier_bytes`, 8-byte aligned

    /// Returns stage s's full barrier: an arrival per producer, plus the bytes of its copies.
    CUTE_DEVICE std::uint64_t* full(int s) const { return barriers + s; }
    /// Returns stage s's empty barrier: an arrival per consumer warp.
    CUTE_DEVICE std::uint64_t* empty(int s) const { return barriers + depth + s; }
    /// Returns the stage of item i.
    CUTE_DEVICE double* stage(int i) const { return stages + (i % depth) * stage_elems; }
    /// Returns the offset of column j in a stage.
    CUTE_HOST_DEVICE static constexpr int column(int j) {
        return pitched ? pitch * j : int(StageLayout{}(0, unsigned(j)));
    }

    /// By every thread, then a barrier by the caller: inits the barriers, zeroes columns count .. cols - 1.
    CUTE_DEVICE void init(int count, int consumers, int thread, int threads) const {
        if (thread == 0) {
            CUTE_UNROLL
            for (int s = 0; s < depth; ++s) {
                Barrier::init(full(s), producers);
                Barrier::init(empty(s), consumers);
            }
            cutlass::arch::fence_barrier_init();
        }
        int const empty_cols = cols - count;
        for (int i = thread; i < depth * empty_cols * pitch; i += threads) {
            int const s = i / (empty_cols * pitch), rest = i - s * empty_cols * pitch;
            // In a pitched stage, columns count .. cols - 1 are contiguous.
            int const offset = pitched ? pitch * count + rest : column(count + rest / pitch) + rest % pitch;
            stages[s * stage_elems + offset] = 0.0;
        }
    }

    /// Producer warp `producer`: loads items 0 .. items - 1, item(i) giving each; rows from n on are zero.
    template<class Item>
    CUTE_DEVICE void produce(int producer, int items, int count, int n, Item const& item) const {
        int const lane = cutlass::canonical_lane_idx();
        int const first = producer * producer_cols;
        int const mine = max(0, min(producer_cols, count - first));
        for (int i = 0; i < items; ++i) {
            int const s = i % depth;
            // Item i reuses stage s once item i - depth is released (phase i / depth - 1).
            if (i >= depth) Barrier::wait(empty(s), unsigned(i / depth - 1) & 1u);
            BulkItem const it = item(i);
            int const valid_rows = min(rows, n - it.row0);
            double* stage = stages + s * stage_elems;
            if (valid_rows == rows) {
                // The byte count before the copies, so that the phase cannot complete early.
                if (lane == 0) Barrier::arrive_and_expect_tx(full(s), unsigned(mine) * column_bytes);
                __syncwarp();
                for (int j = first + lane; j < first + mine; j += cutlass::NumThreadsPerWarp)
                    cute::SM90_BULK_COPY_G2S::copy(it.columns[j] + it.row0, full(s), stage + column(j),
                                                   int(column_bytes));
            } else {
                // Past row n: plain loads and zero rows, as a bulk copy moves a multiple of 16 bytes.
                for (int j = first; j < first + mine; ++j) {
                    double const* source = it.columns[j] + it.row0;
                    for (int r = lane; r < rows; r += cutlass::NumThreadsPerWarp)
                        stage[column(j) + r] = r < valid_rows ? source[r] : 0.0;
                }
                __syncwarp();
                if (lane == 0) Barrier::arrive(full(s));  // releases the warp's stores to the consumers
            }
        }
        // Every copy completes before the consumers, which wait for it, exit.
    }

    /// Consumer: waits until item i has landed in stage(i).
    CUTE_DEVICE void wait(int i) const { Barrier::wait(full(i % depth), unsigned(i / depth) & 1u); }

    /// Consumer of every Groups-th item: waits until item i has landed in stage(i). Such a consumer skips phases of
    /// the stage's full barrier, whose parity alone cannot tell item i from item i - depth, so it first waits for
    /// item i - depth's release, which follows its landing.
    template<int Groups>
    CUTE_DEVICE void wait_every(int i) const {
        static_assert(2 * Depth % Groups == 0, "Item i - 2 depth is this consumer's own: the release wait is exact");
        if (i >= depth) Barrier::wait(empty(i % depth), unsigned(i / depth - 1) & 1u);
        wait(i);
    }

    /// Consumer warp: releases item i's stage, once every lane's loads from it are complete.
    CUTE_DEVICE void release(int i) const {
        __syncwarp();
        if (cutlass::canonical_lane_idx() == 0) Barrier::arrive(empty(i % depth));
    }
};

} // namespace jacobi::internal
