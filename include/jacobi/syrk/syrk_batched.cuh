/*! \file
    \brief SyrkBatched (K1): the Gram matrix of every panel, as split-K packed partials.
*/

#pragma once

#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90.hpp>
#include <cutlass/cutlass.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include <jacobi/internal/bulk_pipeline.cuh>
#include <jacobi/internal/launch.cuh>
#include <jacobi/syrk/warp_syrk.cuh>
#include <jacobi/syrk/packed_gram.cuh>
#include <jacobi/internal/common.cuh>

namespace jacobi {

/// K1's arguments: panel b is columns[panel_offsets[b] .. panel_offsets[b + 1] - 1] of A, zero-padded to the width.
struct SyrkBatchedArgs {
    double const* a;                     ///< n rows, column-major
    std::int64_t lda;                    ///< in doubles
    std::uint16_t const* columns;        ///< the schedule's column indices
    std::uint32_t const* panel_offsets;  ///< [panels + 1], into columns
    int n;
    int panels;
    int split_k;                         ///< CTAs per panel, over the rows
    double* gram;                        ///< per panel, split_k packed partials of its Gram matrix; needs no zeroing
    std::int64_t gram_stride = 0;        ///< between panels, in doubles; 0 packs them tightly
};

namespace internal::syrk {

/// The sizes of K1: k-tiles of 64 rows and Width columns, three pipeline stages, Producers loading warps.
template<int Width, int Producers>
struct SyrkConfig {
    static_assert(Producers == 1 || Producers == 2 || Producers == 4, "One, two or four producer warps");
    static_assert(Width == 64 || Width == 128, "Panels of 64 or 128 columns");

    using MmaAtom = cute::SM90_16x8x16_F64F64F64F64_TN;
    using MmaK = decltype(cute::size<2>(typename cute::MMA_Traits<MmaAtom>::Shape_MNK{}));

    using Packed = PackedGram<Width>;
    static constexpr int k_tile_rows = 64;
    static constexpr int depth = 3;  ///< pipeline stages
    static constexpr int width = Width;
    /// Warps 0 .. mma_warps - 1 compute; the producers follow.
    static constexpr int mma_warps = width == 64 ? mma_warps_64 : mma_warps_128;
    static constexpr int producers = Producers;
    static constexpr int warps = mma_warps + producers;
    static constexpr int threads = cutlass::NumThreadsPerWarp * warps;
    static constexpr int k_blocks = k_tile_rows / MmaK::value;

    static constexpr int padding = 4;  ///< makes the fragment loads conflict-free, without a swizzle's registers
    static constexpr int pitch = k_tile_rows + padding;  ///< X(r, j) of a stage at r + pitch * j
    using Pipeline = BulkPipeline<k_tile_rows, pitch, width, depth, producers>;
    static constexpr int stage_elems = Pipeline::stage_elems;
    static constexpr int operand_stride = pitch * Packed::tile_size; ///< from operand tile X_i of a stage to X_i+1

    /// Shared memory: the stages, then the panel's column pointers, then the barriers.
    static constexpr std::size_t colptr_offset = Pipeline::bytes;
    static constexpr std::size_t barrier_offset = colptr_offset + width * sizeof(double const*);
    static constexpr std::size_t shared_bytes = barrier_offset + Pipeline::barrier_bytes;
    static_assert(shared_bytes + sm90_reserved_shared_bytes_per_cta <= sm90_shared_bytes_per_sm,
                  "The stages must fit in shared memory");

    using KTileRows = cute::Int<k_tile_rows>;
    using Pitch = cute::Int<pitch>;
    using TileSize = cute::Int<Packed::tile_size>;

    /// X_i^T as the A or B operand, (16, k_tile_rows) = (M or N, K), K-major, from stage + i * operand_stride.
    using OperandLayout = cute::Layout<cute::Shape<TileSize, KTileRows>, cute::Stride<Pitch, cute::_1>>;
    /// One k-block of an operand tile.
    using KBlock = cute::Shape<TileSize, MmaK>;

    /// One warp's 16 x N of a tile, N / 8 atoms along N: all of it (TiledMma) or a single warp's (SingleMma).
    template<int N>
    using WarpMma = decltype(cute::make_tiled_mma(MmaAtom{}, cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>{},
                                                  cute::Tile<TileSize, cute::Int<N>, MmaK>{}));
    using TiledMma = WarpMma<Packed::tile_size>;
    static constexpr int single_cols = 8;  ///< a single warp's columns: half a tile
    using SingleMma = WarpMma<single_cols>;
};

/// A CTA's panel and split, its k_tiles k-tiles (possibly none) from first_row, and the panel's columns.
struct CtaRange {
    int panel, split, k_tiles, first_row, count;
};

/// Returns this CTA's range: the panel's k-tiles, balanced over its split_k CTAs.
template<class Cfg>
CUTE_DEVICE CtaRange cta_range(SyrkBatchedArgs const& args) {
    CtaRange r;
    r.panel = blockIdx.x / args.split_k;
    r.split = blockIdx.x - r.panel * args.split_k;
    r.count = int(args.panel_offsets[r.panel + 1] - args.panel_offsets[r.panel]);
    auto const tiles = balanced_range(ceil_div(args.n, Cfg::k_tile_rows), args.split_k, r.split);
    r.k_tiles = tiles.count;
    r.first_row = tiles.first * Cfg::k_tile_rows;
    return r;
}

/// Returns this CTA's packed partial.
template<class Cfg>
CUTE_DEVICE double* partial_base(SyrkBatchedArgs const& args, CtaRange const& r) {
    constexpr int elems = Cfg::Packed::elems;
    std::int64_t const gram_stride = args.gram_stride != 0 ? args.gram_stride
                                                           : std::int64_t(args.split_k) * elems;
    return args.gram + std::int64_t(r.panel) * gram_stride + std::int64_t(r.split) * elems;
}

/// K1's kernel: the producer warps load the k-tiles through a BulkPipeline, the MMA warps accumulate tiles.
template<class Cfg>
__global__ void __launch_bounds__(Cfg::threads, 1)
syrk_batched_kernel(SyrkBatchedArgs args) {
    using namespace cute;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    auto colptr = reinterpret_cast<double const**>(smem_raw + Cfg::colptr_offset);
    typename Cfg::Pipeline const pipeline{reinterpret_cast<double*>(smem_raw),
                                          reinterpret_cast<std::uint64_t*>(smem_raw + Cfg::barrier_offset)};

    CtaRange const range = cta_range<Cfg>(args);
    if (threadIdx.x < range.count)
        colptr[threadIdx.x] = args.a + args.lda * args.columns[args.panel_offsets[range.panel] + threadIdx.x];
    pipeline.init(range.count, Cfg::mma_warps, threadIdx.x, Cfg::threads);
    __syncthreads();

    int const warp = cutlass::canonical_warp_idx();
    int const lane = cutlass::canonical_lane_idx();

    if (warp >= Cfg::mma_warps) {
        pipeline.produce(warp - Cfg::mma_warps, range.k_tiles, range.count, args.n,
                         [&](int t) { return BulkItem{colptr, range.first_row + t * Cfg::k_tile_rows}; });
        return;
    }

    auto thr_mma = typename Cfg::TiledMma{}.get_slice(lane);
    // compute(stage) on every k-tile of this CTA, releasing each stage after.
    auto consume = [&](auto&& compute) {
        for (int t = 0; t < range.k_tiles; ++t) {
            pipeline.wait(t);
            compute(pipeline.stage(t));
            pipeline.release(t);
        }
    };
    // acc as G(a, b) into this CTA's packed partial.
    auto store = [&](int a, int b, auto const& acc) {
        store_tile<typename Cfg::Packed>(partial_base<Cfg>(args, range), a, b, thr_mma, acc);
    };

    // At width 64 each kind of warp runs its own stage loop; the branches are warp-uniform.
    if constexpr (Cfg::width == 64) {
        WarpTiles const tiles = warp_tiles(warp);
        if (warp < pair_warps_64) {
            auto acc0 = tile_accumulator<Cfg>(), acc1 = tile_accumulator<Cfg>();
            consume([&](double const* stage) { compute_pair_64<Cfg>(stage, tiles, thr_mma, acc0, acc1); });
            store(tiles.a0, tiles.b, acc0);
            store(tiles.a1, tiles.b, acc1);
        } else {
            int const h = (warp - pair_warps_64) / 2;
            auto const thr = typename Cfg::SingleMma{}.get_slice(lane);
            auto acc = tile_accumulator<Cfg, Cfg::single_cols>();
            consume([&](double const* stage) { compute_single_64<Cfg>(stage, tiles.a0, tiles.b, h, thr, acc); });
            store_tile<typename Cfg::Packed, Cfg::single_cols>(partial_base<Cfg>(args, range), tiles.a0, tiles.b,
                                                                  thr, acc, Cfg::single_cols * h);
        }
    } else {
        LShape const l = l_shape_128(warp);
        auto acc0 = tile_accumulator<Cfg>(), acc1 = tile_accumulator<Cfg>(), acc2 = tile_accumulator<Cfg>();
        consume([&](double const* stage) { compute_l_128<Cfg>(stage, l, thr_mma, acc0, acc1, acc2); });
        store(l.a0, l.b0, acc0);
        store(l.a0, l.b1, acc1);
        store(l.a1, l.b1, acc2);
    }
}

} // namespace internal::syrk

/// K1: per panel, split_k packed partials of its Gram matrix.
template<int Width, int Producers = 4>
struct SyrkBatched {
    using Config = internal::syrk::SyrkConfig<Width, Producers>;
    using Packed = typename Config::Packed;
    static constexpr int width = Width;
    static constexpr int k_tile_rows = Config::k_tile_rows;
    static constexpr std::size_t shared_bytes = Config::shared_bytes;

    /// Launches K1 on stream; returns the enqueue error.
    static cudaError_t launch(SyrkBatchedArgs const& args, cudaStream_t stream) {
        bool const valid = args.a && reinterpret_cast<std::uintptr_t>(args.a) % 16 == 0 &&
                           args.columns && args.panel_offsets && args.n > 0 &&
                           args.lda >= args.n && args.lda % 2 == 0 && args.panels > 0 &&
                           args.split_k > 0 &&
                           (args.gram_stride == 0 ||
                            args.gram_stride >= std::int64_t(args.split_k) * Packed::elems) &&
                           args.gram != nullptr;
        if (!valid) return cudaErrorInvalidValue;
        return internal::launch_kernel(internal::syrk::syrk_batched_kernel<Config>,
                                       {dim3(args.panels * args.split_k), dim3(Config::threads), shared_bytes},
                                       stream, args);
    }
};

} // namespace jacobi
