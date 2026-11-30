/*! \file
    \brief The Jacobi rotation of a pair of columns, applied in Rutishauser's form.
*/

#pragma once

#include <cuda_runtime.h>

namespace jacobi::internal {

/// A Jacobi rotation J = [c s; -s c].
struct JacobiRotation {
    double s = 0;    ///< sin(phi)
    double t = 0;    ///< tan(phi)
    double tau = 0;  ///< tan(phi/2) = s / (1 + c)
};

/// Returns the rotation that zeroes a_pq = sigma / 2, or the identity below the threshold.
__device__ __forceinline__ JacobiRotation jacobi_rotation(double a_pp, double a_qq, double sigma, double threshold4) {
    const double sigma2 = sigma * sigma;
    const bool skip = sigma2 <= threshold4 * fabs(a_pp * a_qq);
    const double delta = a_qq - a_pp;
    // rsqrt(1) for a skipped pair: rsqrt(0) would take the slow path.
    const double rho = rsqrt(skip ? 1.0 : fma(delta, delta, sigma2));
    const double w = fma(0.5 * fabs(delta), rho, 0.5);
    const double g = rsqrt(w);
    const double s = copysign(0.5, delta) * sigma * rho * g;
    // The factor 0 of a skipped pair keeps the compiler from dropping the guards.
    const double tau = (skip ? 1.0 : s) / fma(w, g, 1.0) * (skip ? 0.0 : 1.0);
    return {skip ? 0.0 : s, skip ? 0.0 : s * g, tau};
}

/// Returns -x if negate, else x: one LOP3, where `negate ? -x : x` takes a DADD and two FSEL.
__device__ __forceinline__ double flip_sign(double x, bool negate) {
    return __hiloint2double(__double2hiint(x) ^ (negate ? static_cast<int>(0x80000000u) : 0), __double2loint(x));
}

/// Returns c x + s y in Rutishauser's form (s and tau signed for this column).
__device__ __forceinline__ double rotate(double x, double y, double s, double tau) {
    return fma(s, fma(-tau, x, y), x);
}

} // namespace jacobi::internal
