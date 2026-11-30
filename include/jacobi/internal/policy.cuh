/*! \file
    \brief The launch choices that depend on n, on a stage's panels or on the device.
*/

#pragma once

#include <cuda_runtime.h>

namespace jacobi::policy {

/// Returns the current device's SM count, or 1 if the query fails.
inline int device_sm_count() {
    int device = 0, sms = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sms < 1)
        return 1;
    return sms;
}

/// The most split-K partials K1 writes per panel.
inline constexpr int max_syrk_partials = 8;

/// Returns K1's split-K for a stage: the largest one wave allows, panels x split <= sms, at most max_syrk_partials.
constexpr int syrk_split_k(int panels, int sms) {
    int const split = panels > 0 ? sms / panels : 1;
    return split < 1 ? 1 : split > max_syrk_partials ? max_syrk_partials : split;
}

/// Returns K3's CTAs per panel: the most one wave allows, panels x split <= sms, at most row_tiles.
constexpr int gemm_split(int panels, int row_tiles, int sms) {
    int const most = panels > 0 && sms / panels < row_tiles ? sms / panels : row_tiles;
    return most < 1 ? 1 : most;
}

/// Returns the panel width at n.
constexpr int panel_width(int n) { return n < 3072 ? 64 : 128; }

} // namespace jacobi::policy
