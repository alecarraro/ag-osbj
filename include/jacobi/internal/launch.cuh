/*! \file
    \brief launch_kernel, and the architecture the kernels need.
*/

#pragma once

#include <cuda_runtime.h>

#include <cstddef>

// TMA bulk copies, thread block clusters and FP64 m16n8k4 MMA.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#error "jacobi: the kernels need sm_90 or newer; build for CUDA architecture 90"
#endif

namespace jacobi::internal {

/// Hopper's shared memory per SM.
inline constexpr std::size_t sm90_shared_bytes_per_sm = 228 * 1024;
/// The shared memory each resident CTA reserves for the system.
inline constexpr std::size_t sm90_reserved_shared_bytes_per_cta = 1024;

/// The configuration of a kernel launch.
struct LaunchParams {
    dim3 grid;
    dim3 block;
    std::size_t shared_bytes = 0;      ///< dynamic shared memory
    bool max_shared_carveout = false;  ///< ask for the largest shared-memory carveout of L1
    unsigned cluster = 1;              ///< CTAs per cluster along x; 1 launches without clusters
};

/// Launches kernel asynchronously and returns the enqueue error.
template<class... Params, class... Args>
cudaError_t launch_kernel(void (*kernel)(Params...), LaunchParams const& params, cudaStream_t stream,
                          Args const&... args) {
    // Per launch, on this pointer: each translation unit has its own copy of a __global__ template.
    if (params.shared_bytes > 0) {
        auto const status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 int(params.shared_bytes));
        if (status != cudaSuccess) return status;
    }
    if (params.max_shared_carveout) {
        auto const status = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                 int(cudaSharedmemCarveoutMaxShared));
        if (status != cudaSuccess) return status;
    }
    if (params.cluster > 1) {
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim.x = params.cluster;
        attribute.val.clusterDim.y = 1;
        attribute.val.clusterDim.z = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = params.grid;
        config.blockDim = params.block;
        config.dynamicSmemBytes = params.shared_bytes;
        config.stream = stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        return cudaLaunchKernelEx(&config, kernel, args...);
    }
    kernel<<<params.grid, params.block, params.shared_bytes, stream>>>(args...);
    return cudaGetLastError();
}

} // namespace jacobi::internal
