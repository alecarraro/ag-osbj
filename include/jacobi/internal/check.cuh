/*! \file
    \brief JACOBI_CHECK: CUDA errors on the host as exceptions.
*/

#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace jacobi::internal {

/// Throws std::runtime_error, naming the operation, if status is not cudaSuccess.
inline void check(cudaError_t status, char const* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string("one_sided_jacobi: ") + operation + ": " +
            cudaGetErrorString(status));
    }
}

} // namespace jacobi::internal

/// Checks a CUDA call, naming it in the error.
#define JACOBI_CHECK(operation) \
    ::jacobi::internal::check((operation), #operation)
