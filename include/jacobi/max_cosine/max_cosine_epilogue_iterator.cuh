/*! \file
    \brief MaxCosineEpilogueIterator: the output iterator of K5's epilogue, which reduces instead of storing.
*/

#pragma once

#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/matrix_coord.h>
#include <cutlass/tensor_ref.h>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace jacobi::internal::syrk_max_cosine {

/// PredicatedTileIteratorBlas3's stand-in: store() folds |G~_ij|, i > j, into the CTA's maximum, as bits.
template <typename ThreadMap_, typename Element_>
class MaxCosineEpilogueIterator {
public:
    using ThreadMap = ThreadMap_;
    using Element = Element_;
    using Layout = cutlass::layout::RowMajor;
    using TensorRef = cutlass::TensorRef<Element, Layout>;
    using ConstTensorRef = typename TensorRef::ConstTensorRef;
    using TensorCoord = cutlass::MatrixCoord;
    using Index = typename Layout::Index;

    static int const kElementsPerAccess = ThreadMap::kElementsPerAccess;
    static_assert(kElementsPerAccess == 1,
                  "the reduction visits one element per access, like the stock Blas3 iterator");
    static int const kIterations = ThreadMap::Count::kTile;

    using Fragment = cutlass::Array<Element,
        ThreadMap::Iterations::kColumn * ThreadMap::Iterations::kRow *
        ThreadMap::Iterations::kGroup * ThreadMap::Iterations::kCluster * kElementsPerAccess>;

    /// Part of the OutputTileIterator interface; unused.
    struct Params {
        Params() = default;
    };

    /// The iterator of thread_idx over the tile at threadblock_offset; block_max_bits in shared memory.
    CUTLASS_DEVICE
    MaxCosineEpilogueIterator(
        TensorCoord extent,
        int thread_idx,
        TensorCoord threadblock_offset,
        bool tile_on_diagonal,
        double const *singular_values,
        unsigned long long *block_max_bits)
        : singular_values_(singular_values),
          block_max_bits_(block_max_bits),
          tile_on_diagonal_(tile_on_diagonal) {
        TensorCoord thread_offset = ThreadMap::initial_offset(thread_idx) + threadblock_offset;
        extent_row_ = extent.row();
        thread_start_row_ = thread_offset.row();
        thread_start_col_ = thread_offset.column();

        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < ThreadMap::Iterations::kColumn; ++c) {
            col_guard_[c] = (thread_start_col_ + ThreadMap::Delta::kColumn * c) < extent.column();
        }

        state_[0] = state_[1] = state_[2] = 0;
    }

    /// Part of the interface: the epilogue compiles a call, never made with beta = 0.
    CUTLASS_DEVICE
    void load(Fragment &) {
    }

    /// Folds the fragment's |G~_ij|, i > j, into the CTA's maximum: a warp reduction, then one atomicMax.
    CUTLASS_DEVICE
    void store(Fragment const &frag) {
        unsigned long long thread_max_bits = 0;

        CUTLASS_PRAGMA_UNROLL
        for (int cluster = 0; cluster < ThreadMap::Iterations::kCluster; ++cluster) {
            CUTLASS_PRAGMA_UNROLL
            for (int group = 0; group < ThreadMap::Iterations::kGroup; ++group) {
                CUTLASS_PRAGMA_UNROLL
                for (int row = 0; row < ThreadMap::Iterations::kRow; ++row) {
                    int frag_row_idx = row + ThreadMap::Iterations::kRow *
                        (group + ThreadMap::Iterations::kGroup * cluster);
                    int row_offset = row * ThreadMap::Delta::kRow +
                        group * ThreadMap::Delta::kGroup + cluster * ThreadMap::Delta::kCluster;
                    int abs_row = thread_start_row_ + row_offset;
                    bool row_guard = abs_row < extent_row_;

                    CUTLASS_PRAGMA_UNROLL
                    for (int column = 0; column < ThreadMap::Iterations::kColumn; ++column) {
                        int abs_col = thread_start_col_ + column * ThreadMap::Delta::kColumn;
                        bool guard = row_guard && col_guard_[column];
                        if (tile_on_diagonal_) {
                            // The strict lower triangle (the other tiles lie entirely in it).
                            guard = guard && (abs_row > abs_col);
                        }
                        if (!guard) {
                            continue;
                        }

                        double a = frag[frag_row_idx * ThreadMap::Iterations::kColumn + column];
                        double const norm_row = singular_values_[abs_row], norm_col = singular_values_[abs_col];
                        // A zero column is orthogonal to every other: its cosine is 0, not 0 / 0.
                        double v = norm_row == 0.0 || norm_col == 0.0 ? 0.0 : (a / norm_row) / norm_col;
                        // A non-negative double's bits order as its value; a NaN's exceed every finite value's.
                        unsigned long long bits = __double_as_longlong(fabs(v));
                        thread_max_bits = bits > thread_max_bits ? bits : thread_max_bits;
                    }
                }
            }
        }

        namespace cg = cooperative_groups;
        auto const warp_tile = cg::tiled_partition<cutlass::NumThreadsPerWarp>(cg::this_thread_block());
        thread_max_bits = cg::reduce(warp_tile, thread_max_bits, cg::greater<unsigned long long>());

        if (cutlass::canonical_lane_idx() == 0) {
            atomicMax(block_max_bits_, thread_max_bits);
        }
    }

    /// Advances to the next row of the tile.
    CUTLASS_HOST_DEVICE
    MaxCosineEpilogueIterator &operator++() {
        ++state_[0];
        thread_start_row_ += ThreadMap::Shape::kRow;

        if (state_[0] == ThreadMap::Count::kRow) {
            state_[0] = 0;
            ++state_[1];
            thread_start_row_ += (ThreadMap::Shape::kGroup - 1) *
                ThreadMap::Shape::kRow * ThreadMap::Count::kRow;

            if (state_[1] == ThreadMap::Count::kGroup) {
                state_[1] = 0;
                ++state_[2];
                thread_start_row_ += ThreadMap::Count::kGroup * ThreadMap::Shape::kGroup *
                    ThreadMap::Count::kRow * ThreadMap::Shape::kRow;

                if (state_[2] == ThreadMap::Count::kCluster) {
                    state_[2] = 0;
                }
            }
        }
        return *this;
    }

private:
    double const *singular_values_;
    unsigned long long *block_max_bits_;  ///< the CTA's maximum, in shared memory
    bool tile_on_diagonal_;
    Index extent_row_;
    Index thread_start_row_;
    Index thread_start_col_;
    bool col_guard_[ThreadMap::Iterations::kColumn];  ///< this thread's columns inside the matrix
    int state_[3];                                   ///< row, group and cluster counters
};

}  // namespace jacobi::internal::syrk_max_cosine
