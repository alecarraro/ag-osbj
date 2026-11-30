/*! \file
    \brief SyevjBatched (K2): block Jacobi on AG(2, 8) for the Gram matrix of every panel.
*/

#pragma once

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cutlass/cutlass.h>

#include <jacobi/internal/launch.cuh>
#include <jacobi/syevj/warp_pivot_step.cuh>
#include <jacobi/syevj/layout.cuh>
#include <jacobi/syrk/packed_gram.cuh>
#include <jacobi/internal/common.cuh>

namespace jacobi {

namespace internal {

/// Calls store(row, col, value) for every entry of the sum, in increasing s, of the partials gram + s * Packed::elems.
template<int Threads, class Packed, class Store>
__device__ __forceinline__ void load_packed_gram(double const* gram, int split_k, Store&& store) {
    static_assert(Packed::elems % (2 * Threads) == 0, "Every thread loads the same number of element pairs");
    constexpr int split_pairs = Packed::elems / 2;
    constexpr int thread_pairs = split_pairs / Threads;
    auto const* pairs = reinterpret_cast<double2 const*>(gram);
    double2 sum[thread_pairs];
    #pragma unroll
    for (int k = 0; k < thread_pairs; ++k) sum[k] = pairs[threadIdx.x + k * Threads];
    // Two partials in flight, 16-byte loads: one element of one partial at a time was latency-bound.
    int s = 1;
    for (; s + 1 < split_k; s += 2) {
        double2 v0[thread_pairs], v1[thread_pairs];
        #pragma unroll
        for (int k = 0; k < thread_pairs; ++k) {
            v0[k] = pairs[std::size_t(s) * split_pairs + threadIdx.x + k * Threads];
            v1[k] = pairs[std::size_t(s + 1) * split_pairs + threadIdx.x + k * Threads];
        }
        #pragma unroll
        for (int k = 0; k < thread_pairs; ++k) {
            sum[k].x = sum[k].x + v0[k].x + v1[k].x;
            sum[k].y = sum[k].y + v0[k].y + v1[k].y;
        }
    }
    if (s < split_k) {
        #pragma unroll
        for (int k = 0; k < thread_pairs; ++k) {
            double2 const v = pairs[std::size_t(s) * split_pairs + threadIdx.x + k * Threads];
            sum[k].x += v.x;
            sum[k].y += v.y;
        }
    }
    #pragma unroll
    for (int k = 0; k < thread_pairs; ++k) {
        const int e = 2 * (threadIdx.x + k * Threads);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const typename Packed::Entry entry = Packed::entry(e + h);
            const double value = h == 0 ? sum[k].x : sum[k].y;
            store(entry.row, entry.col, value);
            if (entry.mirrored) store(entry.col, entry.row, value);
        }
    }
}

/// One CTA of a panel: its rows of Z and Y, its warp's scratch, the key table and the barriers.
template<class Cfg>
struct CtaBlockJacobi {
    static constexpr int C = Cfg::cluster_size, width = Cfg::Plane::width;

    CtaSlice<Cfg> Z, Y;        ///< this CTA's rows
    WarpScratch<Cfg> scratch;  ///< this warp's
    std::uint16_t* key_table;
    int warp, lane;

    /// Views of `shared`, and of this warp's scratch in every CTA of the cluster.
    __device__ __forceinline__ explicit CtaBlockJacobi(double* shared)
        : Z{shared}, Y{shared + Cfg::cta_rows * width},
          key_table(reinterpret_cast<std::uint16_t*>(shared + 2 * Cfg::cta_rows * width +
                                                     Cfg::warps * Cfg::scratch_elems)),
          warp(cutlass::canonical_warp_idx()), lane(cutlass::canonical_lane_idx()) {
        scratch.own = shared + 2 * Cfg::cta_rows * width + Cfg::scratch_elems * warp;
        scratch.cta_rank = 0;
        scratch.parts[0] = scratch.own;
        if constexpr (C > 1) {
            auto cluster = cooperative_groups::this_cluster();
            scratch.cta_rank = int(cluster.block_rank());
            #pragma unroll
            for (int c = 0; c < C; ++c) scratch.parts[c] = cluster.map_shared_rank(scratch.own, c);
        }
    }

    /// Returns this CTA's first row of Z and Y.
    __device__ __forceinline__ int first_row() const { return scratch.cta_rank * Cfg::cta_rows; }

    /// Fills the key table and sets Y = G on this CTA's rows (the partials summed) and Z = I.
    __device__ __forceinline__ void load(double const* gram, int split_k) const {
        for (int e = threadIdx.x; e < Cfg::key_table_elems; e += Cfg::threads) key_table[e] = key_table_entry<Cfg>(e);
        const int rank = scratch.cta_rank;
        load_packed_gram<Cfg::threads, PackedGram<width>>(gram, split_k, [&](int r, int c, double g) {
            if constexpr (C == 1) Y(r, c) = g;
            else if (r / Cfg::cta_rows == rank) Y(r % Cfg::cta_rows, c) = g;
        });
        for (int i = threadIdx.x; i < Cfg::cta_rows * width; i += Cfg::threads) {
            const int r = i % Cfg::cta_rows, c = i / Cfg::cta_rows;
            Z(r, c) = first_row() + r == c ? 1.0 : 0.0;
        }
    }

    /// Returns the final diagonal of Z^T G Z, after the key table (sorted output only).
    __device__ __forceinline__ double* diagonal() const {
        return reinterpret_cast<double*>(key_table + Cfg::key_table_elems);
    }
    /// Returns the columns' ranks, after the diagonal.
    __device__ __forceinline__ std::uint16_t* ranks() const {
        return reinterpret_cast<std::uint16_t*>(diagonal() + width);
    }

    /// Writes this CTA's rows of Z to the panel's column-major output; with Sort, its columns in non-increasing order
    /// of the diagonal, ties by column.
    template<bool Sort = false>
    __device__ __forceinline__ void store(double* eigenvectors) const {
        std::uint16_t* const rank = ranks();
        if constexpr (Sort) {
            // The CTAs of a cluster rank alike: their line solves are bit-identical.
            double const* const d = diagonal();
            for (int c = threadIdx.x; c < width; c += Cfg::threads) {
                const double x = d[c];
                int r = 0;
                for (int i = 0; i < width; ++i) r += d[i] > x || (d[i] == x && i < c);
                rank[c] = std::uint16_t(r);
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < Cfg::cta_rows * width; i += Cfg::threads) {
            const int r = i % Cfg::cta_rows, c = i / Cfg::cta_rows;
            eigenvectors[std::size_t(Sort ? rank[c] : c) * width + first_row() + r] = Z(r, c);
        }
    }

    /// Waits until every CTA of the cluster has read its input, which may be overwritten next.
    __device__ __forceinline__ static void sync_loaded() {
        if constexpr (C == 1) __syncthreads();
        else cooperative_groups::this_cluster().sync();
    }

    /// Makes every CTA's part of B visible to all; once per class, the parts being double-buffered.
    __device__ __forceinline__ static void sync_parts() {
        if constexpr (C == 1) __syncwarp();
        else cooperative_groups::this_cluster().sync();
    }
    /// Returns the buffer of the parts in a class of a sweep.
    __device__ __forceinline__ static int buffer(int sweep, int class_index) {
        return (sweep * Cfg::Plane::classes + class_index) % Cfg::buffers;
    }

    /// Returns this warp's step on its line of class `class_index` (0: vertical).
    template<int LineSweeps>
    __device__ __forceinline__ WarpPivotStep<Cfg, LineSweeps> pivot_step(int class_index) const {
        return {Z.data, LineKeys<Cfg>(key_table, class_index, warp), scratch, lane};
    }
};

/// K2's kernel: per panel, Width / 64 CTAs of 8 warps (a cluster at width 128).
template<int Width, int Sweeps, int LineSweeps, bool Sort>
__global__ void __launch_bounds__(SyevjConfig<Width>::threads, 1)
syevj_batched_kernel(double const* gram, int split_k, std::int64_t gram_stride, double* eigenvectors,
                     std::int64_t eigenvector_stride, double threshold) {
    using Cfg = SyevjConfig<Width>;
    extern __shared__ double shared[];
    const CtaBlockJacobi<Cfg> cta(shared);
    const std::size_t panel = std::size_t(blockIdx.x) / Cfg::cluster_size;
    cta.load(gram + panel * gram_stride, split_k);
    cta.sync_loaded();

    // Kept rolled: 9 copies of a class, a few thousand instructions each, would overflow the instruction cache.
    constexpr int classes = Cfg::Plane::classes;
    #pragma unroll 1
    for (int sweep = 0; sweep < Sweeps; ++sweep)
        #pragma unroll 1
        for (int class_index = 0; class_index < classes; ++class_index) {
            const auto step = cta.template pivot_step<LineSweeps>(class_index);
            const int buffer = cta.buffer(sweep, class_index);
            const bool last = sweep + 1 == Sweeps && class_index + 1 == classes;
            // B = Z_L^T Y_L: this CTA's part, to every CTA of the cluster.
            const auto part = step.project_part();
            step.push_part(part, buffer);
            cta.sync_parts();
            // B = Q Lambda Q^T; with Sort, the last class writes Lambda.
            const auto Q = step.solve(buffer, threshold, Sort && last ? cta.diagonal() : nullptr);
            // Z_L <- Z_L Q, Y_L <- Y_L Q; after the last class Y is not read.
            step.rotate_columns(Q, !last);
            __syncthreads(); // the next class reads columns that other warps wrote
        }

    cta.template store<Sort>(eigenvectors + panel * eigenvector_stride);
}

} // namespace internal

/// Returns the solver's rotation threshold for columns of length m: sqrt(m) eps, below its stopping tolerance.
inline double rotation_threshold(int m) { return std::sqrt(double(m)) * DBL_EPSILON; }

/// K2: G = V diag(lambda) V^T, approximately, for the Gram matrix of every panel (entries below about 1e153).
template<int Width, int Sweeps = 1, int LineSweeps = 1>
struct SyevjBatched {
    static_assert(Sweeps >= 1 && LineSweeps >= 1, "At least one sweep");

    using Config = internal::SyevjConfig<Width>;
    using Packed = PackedGram<Width>;
    static constexpr int width = Width;
    static constexpr int threads = Config::threads;
    static constexpr std::size_t shared_bytes = Config::shared_bytes;

    /// Launches on SyrkBatched's split_k partials; V column-major, with sort its columns by non-increasing norm.
    static cudaError_t launch(double const* gram, int split_k, double* eigenvectors, int panels,
                              cudaStream_t stream = nullptr, double threshold = DBL_EPSILON, bool sort = false) {
        return run(gram, split_k, std::int64_t(split_k) * Packed::elems, eigenvectors, std::int64_t(Width) * Width,
                   panels, stream, threshold, sort);
    }

    /// As launch(), V over the partials, panels panel_stride apart.
    static cudaError_t launch_in_place(double* panel_scratch, int split_k, std::int64_t panel_stride, int panels,
                                       cudaStream_t stream = nullptr, double threshold = DBL_EPSILON,
                                       bool sort = false) {
        return run(panel_scratch, split_k, panel_stride, panel_scratch, panel_stride, panels, stream, threshold,
                   sort);
    }

private:
    static cudaError_t run(double const* gram, int split_k, std::int64_t gram_stride, double* eigenvectors,
                           std::int64_t eigenvector_stride, int panels, cudaStream_t stream, double threshold,
                           bool sort) {
        if (gram == nullptr || eigenvectors == nullptr || panels <= 0 || split_k <= 0 || !(threshold >= DBL_EPSILON) ||
            reinterpret_cast<std::uintptr_t>(gram) % 16 != 0 || gram_stride % 2 != 0 ||
            gram_stride < std::int64_t(split_k) * Packed::elems || eigenvector_stride < std::int64_t(Width) * Width) {
            return cudaErrorInvalidValue;
        }
        auto const kernel = sort ? internal::syevj_batched_kernel<Width, Sweeps, LineSweeps, true>
                                 : internal::syevj_batched_kernel<Width, Sweeps, LineSweeps, false>;
        return internal::launch_kernel(
            kernel,
            {dim3(panels * Config::cluster_size), dim3(threads), shared_bytes + (sort ? Config::sort_bytes : 0), true,
             unsigned(Config::cluster_size)},
            stream, gram, split_k, gram_stride, eigenvectors, eigenvector_stride, threshold);
    }
};

} // namespace jacobi
