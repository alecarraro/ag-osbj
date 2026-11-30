/*! \file
    \brief K3, [A_b; V_b] <- [A_b; V_b] Q_b for every panel b of a stage: GemmBatched and GemmBatchedWithNorms.
*/

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include <jacobi/internal/common.cuh>
#include <jacobi/gemm/common.cuh>
#include <jacobi/gemm/stream_gemm.cuh>

namespace jacobi {

namespace internal {

/// Launches K3 at panel width Width, with the norm partials if Norms; returns the enqueue error.
template<int Width, bool Norms>
cudaError_t launch_gemm_batched(GemmBatchedArgs const& args, ColumnNormPartials const& norm_partials,
                                cudaStream_t stream) {
    return launch_stream_gemm<Width, Norms ? StreamGemmConfig<Width>::mma_warps : 0>(args, norm_partials, stream);
}

} // namespace internal

/// K3: [A_b; V_b] <- [A_b; V_b] Q_b for every panel b of a stage, over 32-row tiles.
template<int Width>
struct GemmBatched {
    static_assert(Width == 64 || Width == 128, "Panels of 64 or 128 columns");
    static constexpr int rows = 32;  ///< rows per tile

    /// Launches K3 on stream; returns the enqueue error.
    static cudaError_t launch(GemmBatchedArgs const& args, cudaStream_t stream = nullptr) {
        return internal::launch_gemm_batched<Width, false>(args, ColumnNormPartials{nullptr, 0}, stream);
    }
};

/// K3, also writing the iterate's sums of squares per tile and column: the (ceil(n / 32), n) partials of Nrm2Batched.
template<int Width>
struct GemmBatchedWithNorms {
    static_assert(Width == 64 || Width == 128, "Panels of 64 or 128 columns");
    static constexpr int rows = 32;  ///< rows per tile

    /// Launches K3 with the norm partials on stream; returns the enqueue error.
    static cudaError_t launch(GemmBatchedArgs const& args, ColumnNormPartials const& norm_partials,
                              cudaStream_t stream = nullptr) {
        if (norm_partials.values == nullptr ||
            reinterpret_cast<std::uintptr_t>(norm_partials.values) % alignof(double) != 0 ||
            norm_partials.values_ld < ceil_div(args.n, rows)) {
            return cudaErrorInvalidValue;
        }
        return internal::launch_gemm_batched<Width, true>(args, norm_partials, stream);
    }
};

} // namespace jacobi
