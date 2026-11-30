/*! \file
    \brief K3: persistent CTAs keep their panel's Q in shared memory and stream its row tiles past it.
*/

#pragma once

#include <cute/arch/copy_sm80.hpp>
#include <cute/atom/mma_traits_sm90.hpp>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/cutlass.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include <jacobi/internal/bulk_pipeline.cuh>
#include <jacobi/internal/launch.cuh>
#include <jacobi/internal/common.cuh>
#include <jacobi/internal/policy.cuh>
#include <jacobi/gemm/common.cuh>

namespace jacobi::internal {

/// The streaming kernel's sizes at panel width Width: block (128, 3), y = 0, 1 two consumer groups of four MMA warps,
/// y = 2 four producer warps loading row tiles through a BulkPipeline.
template<int Width>
struct StreamGemmConfig {
    static_assert(Width == 64 || Width == 128, "Panels of 64 or 128 columns");
    static constexpr int width = Width;
    static constexpr int rows = 32;
    static constexpr int depth = 3 * 128 / width;  ///< 96 KiB of stages at either width
    static constexpr int mma_threads = 128;  ///< a consumer group
    static constexpr int mma_warps = mma_threads / cutlass::NumThreadsPerWarp;
    static constexpr int groups = 2;
    static constexpr int consumer_threads = groups * mma_threads;
    static constexpr int consumer_warps = groups * mma_warps;
    static constexpr int producers = 4;
    static constexpr int threads = consumer_threads + cutlass::NumThreadsPerWarp * producers;
    static dim3 block() { return dim3(mma_threads, groups + 1); }

    /// A group's product: DMMA.16x8x4 on 2 x 2 warps, warp (m, n) on rows 16 m .. 16 m + 15 and columns 8 n + 16 i ..
    /// 8 n + 16 i + 7, the k-steps in order: the results' bits depend on that order alone.
    using TiledMma = decltype(cute::make_tiled_mma(cute::SM90_16x8x4_F64F64F64F64_TN{},
                                                   cute::Layout<cute::Shape<cute::_2, cute::_2, cute::_1>>{},
                                                   cute::Tile<cute::Int<rows>, cute::_16, cute::_4>{}));
    static constexpr int k_blocks = width / 4;
    static constexpr int results = width / 4;  ///< a thread's results, two per column (rows m and m + 8)
    static_assert(results == k_blocks, "One held result stored before each k-block");

    /// A stage: whole columns, as bulk copies write them, column j at quarter (j mod 4) + rows (j / 4). The gaps of
    /// four elements put the four columns of a k-step four banks apart, so that the A loads are conflict-free.
    static constexpr int quarter = rows * width / 4 + 4;
    using StageLayout = cute::Layout<cute::Shape<cute::Int<rows>, cute::Shape<cute::_4, cute::Int<width / 4>>>,
                                     cute::Stride<cute::_1, cute::Stride<cute::Int<quarter>, cute::Int<rows>>>>;
    using Pipeline = BulkPipeline<rows, rows, width, depth, producers, StageLayout>;
    /// Q as the B operand (n, k): column n at width n, its groups of four rows permuted by the column's low bits, so
    /// that a k-step's loads (rows 4 kb .. 4 kb + 3 of four consecutive columns per half-warp) are conflict-free.
    using QLayout = decltype(cute::composition(
        cute::Swizzle<2, 2, cute::log_2(unsigned(width)) - 2>{},
        cute::Layout<cute::Shape<cute::Int<width>, cute::Int<width>>, cute::Stride<cute::Int<width>, cute::_1>>{}));

    // Shared memory: Q, the stages, the column pointers (the iterate's, then V's), the panel's columns, the barriers.
    static constexpr std::size_t q_bytes = std::size_t(width) * width * sizeof(double);
    static constexpr std::size_t stages_offset = q_bytes;
    static constexpr std::size_t colptr_offset = stages_offset + Pipeline::bytes;
    static constexpr std::size_t columns_offset = colptr_offset + 2 * width * sizeof(double const*);
    static constexpr std::size_t barrier_offset = (columns_offset + width * sizeof(int) + 7) / 8 * 8;
    static constexpr std::size_t shared_bytes = barrier_offset + Pipeline::barrier_bytes;
    static_assert(shared_bytes + sm90_reserved_shared_bytes_per_cta <= sm90_shared_bytes_per_sm,
                  "One CTA per SM");
};

/// Stores v at p as one st.global.f64 (through a pointer loaded from shared memory, a plain store is generic).
CUTE_DEVICE void store_global(double* p, double v) {
    asm volatile("st.global.f64 [%0], %1;" ::"l"(__cvta_generic_to_global(p)), "d"(v) : "memory");
}

/// A consumer group of the streaming kernel, the thread's part: its slice of the product, and the results of its
/// previous whole tile, which it stores during its next product (stored after the product, they stall the other
/// group's).
template<int Width, int NormWarps>
struct StreamGemmGroup {
    using Cfg = StreamGemmConfig<Width>;
    using TiledMma = typename Cfg::TiledMma;
    using Accumulator = decltype(cute::partition_fragment_C(TiledMma{}, cute::Shape<cute::Int<Cfg::rows>,
                                                                                    cute::Int<Width>>{}));
    static_assert(cute::size(Accumulator{}) == Cfg::results, "The thread's results");

    decltype(TiledMma{}.get_slice(0)) mma;
    double const* q;               ///< Q in shared memory, in QLayout
    double* const* colptr;         ///< the panel's columns of the iterate, then of V; nullptr for an empty lane
    int const* columns;            ///< the panel's column indices; -1 for an empty lane
    ColumnNormPartials norm_partials;
    int n;
    double held[Cfg::results];     ///< the held tile's results
    double* const* held_colptr;
    int held_row0 = 0;             ///< the held tile's first row
    bool holding = false;

    /// Returns the thread's part of group `group_thread`'s work (0 .. mma_threads - 1).
    CUTE_DEVICE StreamGemmGroup(int group_thread, double const* q, double* const* colptr, int const* columns,
                                ColumnNormPartials norm_partials, int n)
        : mma(TiledMma{}.get_slice(group_thread)), q(q), colptr(colptr), columns(columns),
          norm_partials(norm_partials), n(n), held_colptr(colptr) {}

    /// Returns the (row, column) in the tile of result v.
    CUTE_DEVICE auto coordinate(int v) const {
        auto const c = mma.partition_C(cute::make_identity_tensor(cute::Shape<cute::Int<Cfg::rows>,
                                                                              cute::Int<Width>>{}));
        return c(v);
    }
    /// Returns the tile row of result v.
    CUTE_DEVICE int result_row(int v) const { return cute::get<0>(coordinate(v)); }
    /// Returns the local column of result v.
    CUTE_DEVICE int result_column(int v) const { return cute::get<1>(coordinate(v)); }

    /// Returns X Q, X the tile in `stage`; before_k_block(Int<kb>) runs before k-block kb's MMAs and k-block kb + 1's
    /// loads.
    template<class Hook>
    CUTE_DEVICE Accumulator product(double const* stage, Hook&& before_k_block) const {
        using namespace cute;
        Tensor sA = make_tensor(make_smem_ptr(stage), typename Cfg::StageLayout{});
        Tensor sB = make_tensor(make_smem_ptr(q), typename Cfg::QLayout{});
        Tensor tCsA = mma.partition_A(sA);  // (2, 1, k_blocks): rows m and m + 8
        Tensor tCsB = mma.partition_B(sB);  // (1, Width / 16, k_blocks)
        Tensor tCrA = mma.partition_fragment_A(sA);
        Tensor tCrB = mma.partition_fragment_B(sB);
        Accumulator acc;
        clear(acc);
        auto load = [&](auto kb) {
            copy(tCsA(_, _, kb), tCrA(_, _, kb));
            copy(tCsB(_, _, kb), tCrB(_, _, kb));
        };
        load(Int<0>{});
        for_each(make_int_sequence<Cfg::k_blocks>{}, [&](auto kb) {
            before_k_block(kb);
            if constexpr (kb + 1 < Cfg::k_blocks) load(Int<kb + 1>{});
            gemm(TiledMma{}, tCrA(_, _, kb), tCrB(_, _, kb), acc);
        });
        return acc;
    }

    /// Stores held result v to its column, column_ptr (nullptr: an empty lane).
    CUTE_DEVICE void store_held(int v, double* column_ptr) const {
        if (holding && column_ptr != nullptr) store_global(column_ptr + held_row0 + result_row(v), held[v]);
    }

    /// Writes the squares of the results, 0 where nothing is stored, into the stage.
    CUTE_DEVICE void store_squares(Accumulator const& acc, double* stage, int row0) const {
        using namespace cute;
        Tensor tCsC = mma.partition_C(make_tensor(make_smem_ptr(stage), typename Cfg::StageLayout{}));
        CUTE_UNROLL
        for (int v = 0; v < Cfg::results; ++v) {
            bool const real = columns[result_column(v)] >= 0 && row0 + result_row(v) < n;
            double const x = real ? acc(v) : 0.0;
            tCsC(v) = x * x;
        }
    }

    /// Stores the results of a tile that row n cuts, row0 its first row, through the column pointers cols.
    CUTE_DEVICE void store_cut_tile(Accumulator const& acc, double* const* cols, int row0) const {
        CUTE_UNROLL
        for (int v = 0; v < Cfg::results; ++v) {
            double* const p = cols[result_column(v)];
            int const row = row0 + result_row(v);
            if (p != nullptr && row < n) store_global(p + row, acc(v));
        }
    }

    /// Runs one item: X Q for the tile in `stage` (row0 its first row, of the iterate or of V), storing the held tile
    /// meanwhile; with NormWarps > 0 and the iterate, the squares' partials through the stage. Then release(), and
    /// the results held, or stored if row n cuts the tile.
    template<class Release>
    CUTE_DEVICE void run(double* stage, int row0, bool iterate, int group, Release&& release) {
        // Before k-blocks 2 u and 2 u + 1 the two held results of column u, rows m and m + 8 (result v = beta + 2 alpha
        // + 4 i, column u = beta + 2 i); each column pointer one column ahead: the store does not wait for it.
        auto const result = [](int u, int alpha) { return u % 2 + 2 * alpha + 4 * (u / 2); };
        double* next = held_colptr[result_column(0)];
        double* column_ptr = nullptr;
        Accumulator const acc = product(stage, [&](auto k) {
            constexpr int u = decltype(k)::value / 2, alpha = decltype(k)::value % 2;
            if constexpr (alpha == 0) {
                column_ptr = next;
                if constexpr (u + 1 < Cfg::results / 2) next = held_colptr[result_column(result(u + 1, 0))];
            }
            store_held(result(u, alpha), column_ptr);
            __syncwarp();  // keeps ptxas from sinking the store to the end of the product
        });
        if constexpr (NormWarps > 0) {
            if (iterate) {
                // The stage takes the squares once every warp of the group has read it; it is released after the
                // reduction. In the stage's layout: the empty columns keep their zeros.
                cutlass::arch::NamedBarrier::sync(Cfg::mma_threads, 2 + group);
                store_squares(acc, stage, row0);
                cutlass::arch::NamedBarrier::sync(Cfg::mma_threads, 2 + group);
                reduce_iterate_norm_partials<Cfg::rows, Width, NormWarps>(stage, columns, norm_partials,
                                                                          row0 / Cfg::rows,
                                                                          typename Cfg::StageLayout{});
            }
        }
        release();
        // Unconditionally, so that each held result is dead once stored.
        CUTE_UNROLL
        for (int v = 0; v < Cfg::results; ++v) held[v] = acc(v);
        held_colptr = colptr + (iterate ? 0 : Width);
        held_row0 = row0;
        holding = row0 + Cfg::rows <= n;
        if (!holding) store_cut_tile(acc, held_colptr, row0);
    }

    /// Stores the held tile.
    CUTE_DEVICE void flush() const {
        CUTE_UNROLL
        for (int v = 0; v < Cfg::results; ++v) store_held(v, held_colptr[result_column(v)]);
    }
};

/// K3: CTA (b, s) takes a balanced range of panel b's row tiles, the iterate's and V's tiles in turn (NormWarps 0:
/// without the norm partials, else the warps of a consumer group that reduce its squares).
template<int Width, int NormWarps>
__global__ void __launch_bounds__(StreamGemmConfig<Width>::threads, 1)
gemm_batched_stream_kernel(GemmBatchedArgs args, ColumnNormPartials norm_partials, int split) {
    using Cfg = StreamGemmConfig<Width>;
    constexpr int Rows = Cfg::rows;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    auto* q = reinterpret_cast<double*>(smem_raw);
    auto* colptr = reinterpret_cast<double**>(smem_raw + Cfg::colptr_offset);
    auto* columns = reinterpret_cast<int*>(smem_raw + Cfg::columns_offset);
    typename Cfg::Pipeline const pipeline{reinterpret_cast<double*>(smem_raw + Cfg::stages_offset),
                                          reinterpret_cast<std::uint64_t*>(smem_raw + Cfg::barrier_offset)};

    int const thread = int(threadIdx.x + threadIdx.y * blockDim.x);
    int const warp = thread / cutlass::NumThreadsPerWarp;
    int const panel = int(blockIdx.x) / split;
    std::uint32_t const first_column = args.panel_offsets[panel];
    int const count = int(args.panel_offsets[panel + 1] - first_column);
    auto const tiles = balanced_range(ceil_div(args.n, Rows), split, int(blockIdx.x) - panel * split);
    int const items = 2 * tiles.count;
    auto row0 = [&](int i) { return (tiles.first + i / 2) * Rows; };

    for (int j = thread; j < Width; j += Cfg::threads) {
        int const c = j < count ? int(args.columns[first_column + j]) : -1;
        columns[j] = c;
        colptr[j] = c >= 0 ? args.iterate + std::int64_t(c) * args.iterate_ld : nullptr;
        colptr[Width + j] = c >= 0 ? args.right_vectors + std::int64_t(c) * args.right_vectors_ld : nullptr;
    }
    pipeline.init(count, Cfg::mma_warps, thread, Cfg::threads);
    __syncthreads();

    // Item i is tile i / 2 of the iterate or of V, taken by consumer group i mod 2. With the norm partials, whose
    // work is the iterate's, odd tiles put V first, so that both groups get half of it.
    constexpr bool balanced = NormWarps > 0;
    auto const of_iterate = [](int i) { return ((balanced ? i ^ (i >> 1) : i) & 1) == 0; };
    if (warp >= Cfg::consumer_warps) {
        pipeline.produce(warp - Cfg::consumer_warps, items, count, args.n,
                         [&](int i) { return BulkItem{colptr + (of_iterate(i) ? 0 : Width), row0(i)}; });
        return;
    }

    // Q, once, by the consumer warps while the producers load: 16-byte copies, as the swizzle keeps rows 2i and
    // 2i + 1 of a column adjacent.
    {
        using namespace cute;
        Tensor sQ = make_tensor(make_smem_ptr(q), typename Cfg::QLayout{});
        double const* gQ = args.eigenvectors + std::int64_t(panel) * args.eigenvector_stride;
        for (int c = thread; c < Width * Width / 2; c += Cfg::consumer_threads) {
            int const k = 2 * (c % (Width / 2)), j = c / (Width / 2);
            SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>::copy(*reinterpret_cast<uint128_t const*>(gQ + 2 * c),
                                                       *reinterpret_cast<uint128_t*>(&sQ(j, k)));
        }
        cp_async_fence();
        cp_async_wait<0>();
    }
    cutlass::arch::NamedBarrier::sync(Cfg::consumer_threads, 1);

    // Each group runs its own products, with no CTA barrier.
    int const group = warp / Cfg::mma_warps;
    StreamGemmGroup<Width, NormWarps> consumer(int(threadIdx.x), q, colptr, columns, norm_partials, args.n);
    // Kept rolled: one product body.
    #pragma unroll 1
    for (int i = group; i < items; i += Cfg::groups) {
        pipeline.template wait_every<Cfg::groups>(i);
        consumer.run(pipeline.stage(i), row0(i), of_iterate(i), group, [&] { pipeline.release(i); });
    }
    consumer.flush();
}

/// Launches the streaming kernel on panels x split CTAs, split 0 the policy's; returns the enqueue error.
template<int Width, int NormWarps>
cudaError_t launch_stream_gemm(GemmBatchedArgs const& args, ColumnNormPartials const& norm_partials,
                               cudaStream_t stream, int split = 0) {
    using Cfg = StreamGemmConfig<Width>;
    if (!valid_gemm_batched_args(args, Width) || split < 0) return cudaErrorInvalidValue;
    if (split == 0)
        split = policy::gemm_split(args.panels, ceil_div(args.n, Cfg::rows), policy::device_sm_count());
    return launch_kernel(gemm_batched_stream_kernel<Width, NormWarps>,
                         {dim3(unsigned(args.panels * split)), Cfg::block(), Cfg::shared_bytes}, stream, args,
                         norm_partials, split);
}

} // namespace jacobi::internal
