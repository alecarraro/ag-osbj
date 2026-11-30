/*! \file
    \brief SyrkMaxCosine (K5): the largest cosine between two columns of A, without forming A^T A.
*/

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>

#include <cutlass/arch/arch.h>
#include <cutlass/arch/mma.h>
#include <cutlass/blas3.h>  // before the two epilogue headers, which use but do not include it
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/epilogue/threadblock/default_epilogue_tensor_op_blas3.h>
#include <cutlass/epilogue/threadblock/epilogue.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/matrix_coord.h>

#include <jacobi/max_cosine/max_cosine_epilogue_iterator.cuh>
#include <jacobi/internal/launch.cuh>

namespace jacobi {

/// K5's arguments.
struct SyrkMaxCosineArgs {
    double const* a;                       ///< m x n, column-major
    double const* singular_values;         ///< the column norms ||a_i||
    std::int64_t lda;                      ///< in doubles
    int m;
    int n;
    unsigned long long* result_max_bits;   ///< out: the bits of the largest cosine, a double; NaN if any is
};

namespace internal::syrk_max_cosine {

using ElementA = double;
/// RankK's A operand is A^T (n x m), row-major in A's storage; ColumnMajor would compute A A^T.
using LayoutA = cutlass::layout::RowMajor;
using ElementAccumulator = double;

using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 16>;
using WarpShape = cutlass::gemm::GemmShape<32, 64, 16>;
/// Hopper's FP64 MMA, as CUTLASS's SM90 SYRK; a larger k does not work here (16x8x8 computes wrong results).
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 4>;
inline constexpr int stages = 3;
inline constexpr int alignment = 1; ///< elements per global access

static_assert(ThreadblockShape::kM == ThreadblockShape::kN,
              "the output tile must be square: the active-tile count and the diagonal test "
              "both assume grid_tiled_shape.m() == grid_tiled_shape.n()");

using Mma = typename cutlass::gemm::threadblock::DefaultMma<
    ElementA, LayoutA, alignment,
    ElementA, typename cutlass::layout::LayoutTranspose<LayoutA>::type, alignment,
    ElementAccumulator, cutlass::layout::RowMajor,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm90,
    ThreadblockShape, WarpShape, InstructionShape, stages,
    cutlass::arch::OpMultiplyAdd>::ThreadblockMma;

using EpilogueOutputOp = cutlass::epilogue::thread::LinearCombination<double, 1, double, double>;

inline constexpr int partitions_k = ThreadblockShape::kK / WarpShape::kK;

using EpilogueBuilder = cutlass::epilogue::threadblock::DefaultEpilogueTensorOpBlas3<
    ThreadblockShape, typename Mma::Operator, partitions_k, EpilogueOutputOp,
    EpilogueOutputOp::kCount, cutlass::BlasMode::kSymmetric>;

using ReducingIterator =
    MaxCosineEpilogueIterator<typename EpilogueBuilder::OutputTileThreadMap, double>;

/// RankKUniversal's epilogue, with ReducingIterator for the output tile iterator.
using Epilogue = cutlass::epilogue::threadblock::Epilogue<
    ThreadblockShape,
    typename Mma::Operator,
    partitions_k,
    ReducingIterator,
    typename EpilogueBuilder::AccumulatorFragmentIterator,
    typename EpilogueBuilder::WarpTileIterator,
    typename EpilogueBuilder::SharedLoadIterator,
    EpilogueOutputOp,
    typename EpilogueBuilder::Padding>;

using ThreadblockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>;

inline constexpr int threads = cutlass::NumThreadsPerWarp * Mma::WarpCount::kCount;

/// The shared memory of the mainloop, then of the epilogue.
union SharedStorage {
    typename Mma::SharedStorage main_loop;
    typename Epilogue::SharedStorage epilogue;
};

/// Returns the grid of output tiles of the n x n Gram matrix.
inline cutlass::gemm::GemmCoord tiled_shape(int n) {
    return ThreadblockSwizzle().get_tiled_shape(
        cutlass::gemm::GemmCoord(n, n, 1),
        cutlass::gemm::GemmCoord(Mma::Shape::kM, Mma::Shape::kN, Mma::Shape::kK),
        1);
}

/// K5's kernel: a lower-triangle output tile per CTA, folded into result_max_bits by one atomicMax.
template <int Unused = 0>  // a template, so that several translation units can include this header
__global__ __launch_bounds__(threads) void syrk_max_cosine_kernel(
    SyrkMaxCosineArgs args,
    cutlass::gemm::GemmCoord grid_tiled_shape,
    int swizzle_log_tile) {
    // Dynamic: SharedStorage exceeds the 48 KiB static limit.
    extern __shared__ unsigned char raw_smem[];
    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(raw_smem);
    __shared__ unsigned long long s_block_max_bits;

    ThreadblockSwizzle swizzle;
    cutlass::gemm::GemmCoord tile = swizzle.get_tile_offset(swizzle_log_tile);

    // As cutlass::gemm::kernel::RankKUniversal, lower fill mode.
    if (grid_tiled_shape.m() <= tile.m() || grid_tiled_shape.n() <= tile.n()) {
        return;
    }
    if ((tile.m() + 1) * Mma::Shape::kM <= tile.n() * Mma::Shape::kN) {
        return;  // tile is entirely in the strict upper triangle
    }
    bool tile_on_diagonal = (tile.m() + 1) * Mma::Shape::kM > tile.n() * Mma::Shape::kN &&
                             tile.m() * Mma::Shape::kM < (tile.n() + 1) * Mma::Shape::kN;

    int thread_idx = threadIdx.x;

    cutlass::MatrixCoord tb_offset_A{tile.m() * Mma::Shape::kM, 0};
    cutlass::MatrixCoord tb_offset_B{0, tile.n() * Mma::Shape::kN};

    typename Mma::IteratorA::Params params_A(args.lda);
    typename Mma::IteratorB::Params params_B(args.lda);

    typename Mma::IteratorA iterator_A(
        params_A, const_cast<double*>(args.a), {args.n, args.m}, thread_idx, tb_offset_A);
    typename Mma::IteratorB iterator_B(
        params_B, const_cast<double*>(args.a), {args.m, args.n}, thread_idx, tb_offset_B);

    int warp_idx = cutlass::canonical_warp_idx_sync();
    int lane_idx = cutlass::canonical_lane_idx();

    Mma mma(shared_storage.main_loop, thread_idx, warp_idx, lane_idx);
    typename Mma::FragmentC accumulators;
    accumulators.clear();

    int gemm_k_iterations = (args.m + Mma::Shape::kK - 1) / Mma::Shape::kK;
    mma(gemm_k_iterations, accumulators, iterator_A, iterator_B, accumulators);

    typename EpilogueOutputOp::Params output_op_params(ElementAccumulator(1), ElementAccumulator(0));
    EpilogueOutputOp output_op(output_op_params);

    if (thread_idx == 0) {
        s_block_max_bits = 0ull;
    }
    __syncthreads();

    cutlass::MatrixCoord threadblock_offset(tile.m() * Mma::Shape::kM, tile.n() * Mma::Shape::kN);

    ReducingIterator iterator_D(
        {args.n, args.n}, thread_idx, threadblock_offset, tile_on_diagonal,
        args.singular_values, &s_block_max_bits);

    Epilogue epilogue(shared_storage.epilogue, thread_idx, warp_idx, lane_idx);
    // Passed twice: with beta = 0 the epilogue never reads the source.
    epilogue(output_op, iterator_D, accumulators, iterator_D);

    __syncthreads();

    if (thread_idx == 0) {
        atomicMax(args.result_max_bits, s_block_max_bits);
    }
}

}  // namespace internal::syrk_max_cosine

/// Returns the solver's tolerance on K5's result: gamma_m, the rounding bound of an inner product of length m.
inline double orthogonality_tolerance(int m) {
    double const unit = double(m) * std::numeric_limits<double>::epsilon();
    return unit / (1.0 - unit);
}

/// K5: max_{i != j} |a_i^T a_j| / (||a_i|| ||a_j||) over the columns of A.
struct SyrkMaxCosine {
    static constexpr std::size_t shared_bytes = sizeof(internal::syrk_max_cosine::SharedStorage);

    /// Zeroes result_max_bits and launches K5 on stream; returns the first error.
    static cudaError_t launch(SyrkMaxCosineArgs const& args,
                              cudaStream_t stream = nullptr) {
        auto aligned = [](void const* p) {
            return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % 8 == 0;
        };
        if (args.n < 1 || args.m < 1 || args.lda < args.m ||
            !aligned(args.a) || !aligned(args.singular_values) || !aligned(args.result_max_bits)) {
            return cudaErrorInvalidValue;
        }

        auto const status = cudaMemsetAsync(args.result_max_bits, 0, sizeof(unsigned long long), stream);
        if (status != cudaSuccess) return status;

        auto grid_tiled_shape = internal::syrk_max_cosine::tiled_shape(args.n);
        internal::syrk_max_cosine::ThreadblockSwizzle swizzle;
        int log_tile = swizzle.get_log_tile(grid_tiled_shape);
        dim3 grid = swizzle.get_grid_shape(grid_tiled_shape);

        return internal::launch_kernel(internal::syrk_max_cosine::syrk_max_cosine_kernel<>,
                                       {grid, dim3(internal::syrk_max_cosine::threads), shared_bytes},
                                       stream, args, grid_tiled_shape, log_tile);
    }
};

}  // namespace jacobi
