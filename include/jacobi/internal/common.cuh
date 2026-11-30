/*! \file
    \brief Small helpers shared by the kernels.
*/

#pragma once

#include <cuda_runtime.h>

namespace jacobi {

/// Returns ceil(a / b).
__host__ __device__ constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

namespace internal {

/// The (row, column) of a matrix entry.
struct RowCol {
    int row, col;
};

} // namespace internal

} // namespace jacobi
