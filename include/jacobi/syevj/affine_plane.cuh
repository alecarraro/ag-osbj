/*! \file
    \brief The affine plane AG(2, 8), whose parallel classes order the pairs of a panel's columns.
*/

#pragma once

#include <cuda_runtime.h>

namespace jacobi::internal {

/// The affine plane AG(2, 8), each point copied into Copies columns.
template<int Copies = 1>
struct AffinePlane {
    static_assert(Copies >= 1, "At least one column per point");

    static constexpr int P = 8;                    ///< field order
    static constexpr int copies = Copies;          ///< columns per point
    static constexpr int classes = P + 1;          ///< parallel classes: P slopes, then the vertical
    static constexpr int vertical = P;             ///< slope of the vertical class
    static constexpr int lines = P;                ///< lines per class
    static constexpr int line_width = P * Copies;  ///< columns per line
    static constexpr int width = P * P * Copies;   ///< columns of the plane

    /// Returns a * b in GF(8) = GF(2)[t]/(t^3 + t + 1), whose addition is XOR.
    __host__ __device__ static constexpr int mul(int a, int b) {
        // Carry-less product, then reduction by t^3 + t + 1 (0b1011) from degree 4 down.
        int r = 0;
        for (int i = 0; i < 3; ++i) if (b >> i & 1) r ^= a << i;
        for (int i = 4; i >= 3; --i) if (r >> i & 1) r ^= 0b1011 << (i - 3);
        return r;
    }

    /// Returns the column of copy j of the t-th point of the line with this slope and intercept.
    __host__ __device__ static constexpr int column(int slope, int intercept, int t, int j = 0) {
        const int point = slope == vertical ? P * intercept + t : P * t + (intercept ^ mul(slope, t));
        return Copies * point + j;
    }

    /// Returns the slope of the class_index-th class of a sweep.
    __host__ __device__ static constexpr int slope_of_class(int class_index) {
        return class_index == 0 ? vertical : class_index - 1;
    }
};

} // namespace jacobi::internal
