/*! \file
    \brief Nrm2Batched (K4): column norms from K3's sums of squares.
*/

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cutlass/cutlass.h>

#include <jacobi/internal/launch.cuh>

namespace jacobi {

/// The arguments of Nrm2Batched.
struct Nrm2BatchedArgs {
    double const* partials;    ///< partial_count x column_count, column-major
    double* output;            ///< column_count norms
    int column_count;
    int partial_count;
    std::int64_t partials_ld;  ///< in doubles
};

namespace internal {

namespace cg = cooperative_groups;

/// One warp per column: output[j] = sqrt(sum of the partials of column j).
template<int Warps>
__global__ __launch_bounds__(Warps * cutlass::NumThreadsPerWarp)
void nrm2_batched_kernel(Nrm2BatchedArgs args) {
    int const warp = cutlass::canonical_warp_idx();
    int const lane = cutlass::canonical_lane_idx();
    int const column = int(blockIdx.x) * Warps + warp;

    // Uniform within a warp, so that every shuffle runs with all 32 lanes active.
    if (column < args.column_count) {
        double sum = 0.0;
        for (int partial = lane; partial < args.partial_count; partial += cutlass::NumThreadsPerWarp) {
            sum += args.partials[std::int64_t(column) * args.partials_ld + partial];
        }
        auto const warp_tile = cg::tiled_partition<cutlass::NumThreadsPerWarp>(cg::this_thread_block());
        sum = cg::reduce(warp_tile, sum, cg::plus<double>());
        if (lane == 0) {
            args.output[column] = sqrt(sum);
        }
    }
}

} // namespace internal

/// K4: output[j] = sqrt(sum of the partials of column j), Warps columns per CTA.
template<int Warps = 8>
struct Nrm2Batched {
    static_assert(Warps > 0 && Warps * cutlass::NumThreadsPerWarp <= 1024,
                  "Warps must fit in one CUDA block");

    /// Launches K4 on stream; returns the enqueue error.
    static cudaError_t launch(Nrm2BatchedArgs const& args,
                              cudaStream_t stream = nullptr) {
        if (args.partials == nullptr || args.output == nullptr ||
            args.column_count <= 0 || args.partial_count <= 0 ||
            args.partials_ld < args.partial_count) {
            return cudaErrorInvalidValue;
        }
        unsigned const blocks =
            unsigned((args.column_count + Warps - 1) / Warps);
        return internal::launch_kernel(internal::nrm2_batched_kernel<Warps>,
                                       {dim3(blocks), dim3(Warps * cutlass::NumThreadsPerWarp)},
                                       stream, args);
    }
};

} // namespace jacobi
