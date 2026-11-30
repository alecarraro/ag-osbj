/*! \file
    \brief K3's arguments, their checks, and the reduction of the norm partials.
*/

#pragma once

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cuda_runtime.h>

#include <cstdint>

#include <jacobi/internal/common.cuh>

namespace jacobi {

/// K3's operands, strides in doubles: panel b is columns[panel_offsets[b] .. panel_offsets[b + 1]), at most Width
/// columns, and Q_b the column-major Width x Width matrix at eigenvectors + b * eigenvector_stride. None may overlap.
struct GemmBatchedArgs {
    double* iterate;                      ///< A, updated in place
    double* right_vectors;                ///< V, updated in place
    double const* eigenvectors;           ///< the Q_b, the identity on a panel's empty lanes
    std::uint16_t const* columns;
    std::uint32_t const* panel_offsets;   ///< [panels + 1]
    int panels;
    int n;
    std::int64_t iterate_ld;
    std::int64_t right_vectors_ld;
    std::int64_t eigenvector_stride;      ///< at least Width * Width
};

/// The iterate's sums of squares per 32-row tile and column: column-major (ceil(n / 32), n).
struct ColumnNormPartials {
    double* values;
    std::int64_t values_ld;               ///< at least ceil(n / 32)
};

namespace internal {

/// Runs reduce_iterate_norm_partials' butterfly from partner distance Distance on, Held values per lane; recursive, so
/// that every index into x is a constant and x stays in registers.
template<int Held, int Distance>
__device__ __forceinline__ void butterfly_levels(double* x, int lane) {
    if constexpr (Distance >= 1) {
        if constexpr (Held > 1) {
            constexpr int half = Held / 2;
            bool const upper = (lane & Distance) != 0;
            #pragma unroll
            for (int i = 0; i < half; ++i) {
                double const send = upper ? x[i] : x[half + i];
                double const keep = upper ? x[half + i] : x[i];
                x[i] = keep + __shfl_xor_sync(0xffffffffu, send, Distance);
            }
            butterfly_levels<half, Distance / 2>(x, lane);
        } else {
            x[0] = x[0] + __shfl_xor_sync(0xffffffffu, x[0], Distance);
            butterfly_levels<1, Distance / 2>(x, lane);
        }
    }
}

/// Warps below NormWarps sum a Rows x Width tile of squares (r, j at layout(r, j)) per column into row partial_row of
/// the partials: lane l sums rows l, l + 32, ..., then butterfly levels xor 16 ... 1, the first log2 C of which
/// transpose (each lane ends with one of C columns). The partials' bits depend on that order.
template<int Rows, int Width, int NormWarps, class ScratchLayout>
__device__ __forceinline__ void reduce_iterate_norm_partials(double const* norm_scratch, int const* columns,
                                                             ColumnNormPartials partials, int partial_row,
                                                             ScratchLayout layout) {
    constexpr int lanes = cutlass::NumThreadsPerWarp;
    constexpr int C = Width / NormWarps < lanes ? Width / NormWarps : lanes; // columns per warp and pass
    constexpr int lanes_per_column = lanes / C;
    static_assert(Rows % lanes == 0 && Width % (NormWarps * C) == 0 && lanes % C == 0,
                  "Whole warps of rows, and a power of two of columns per warp");
    // Signed: with cutlass::canonical_warp_idx() (unsigned) nvcc unrolls the column loop into far more SASS.
    int const warp = int(threadIdx.x) / lanes;
    int const lane = int(threadIdx.x) % lanes;
    if (warp >= NormWarps) return;
    #pragma unroll 1
    for (int first = warp * C; first < Width; first += NormWarps * C) {
        // Columns first .. first + C - 1, through a tile: static offsets from its first element.
        auto const tile = cute::local_tile(cute::make_tensor(norm_scratch, layout),
                                           cute::Shape<cute::Int<Rows>, cute::Int<C>>{},
                                           cute::make_coord(0, first / C));
        double x[C];
        #pragma unroll
        for (int k = 0; k < C; ++k) {
            double sum = 0.0;
            #pragma unroll
            for (int h = 0; h < Rows / lanes; ++h) sum += tile(lane + lanes * h, k);
            x[k] = sum;
        }
        butterfly_levels<C, lanes / 2>(x, lane);
        int const physical_col = columns[first + lane / lanes_per_column];
        if (lane % lanes_per_column == 0 && physical_col >= 0)
            partials.values[std::int64_t(physical_col) * partials.values_ld + partial_row] = x[0];
    }
}

/// Returns whether args meet K3's requirements at panel width `width`.
inline bool valid_gemm_batched_args(GemmBatchedArgs const& args, int width) {
    auto aligned16 = [](void const* p) {
        return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
    };
    return args.n >= 1 && args.panels > 0 &&
           args.panel_offsets != nullptr && args.iterate_ld >= args.n && args.right_vectors_ld >= args.n &&
           args.iterate_ld % 2 == 0 && args.right_vectors_ld % 2 == 0 &&
           args.eigenvector_stride >= std::int64_t(width) * width && args.eigenvector_stride % 2 == 0 &&
           aligned16(args.iterate) && aligned16(args.right_vectors) &&
           aligned16(args.eigenvectors) && args.columns != nullptr &&
           args.iterate != args.right_vectors;
}

} // namespace internal

} // namespace jacobi
