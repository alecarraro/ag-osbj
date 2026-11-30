/*! \file
    \brief K1's MMA warps: the tiles each warp owns, and the FP64 tensor core products that accumulate them.
*/

#pragma once

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>

#include <cstdint>

#include <jacobi/syrk/packed_gram.cuh>

namespace jacobi::internal::syrk {

/// Returns index[] packed Bits bits apiece into one word: a table without local memory.
template<int Bits, int N>
constexpr std::uint64_t pack_indices(int const (&index)[N]) {
    static_assert(Bits * N <= 64, "The table must fit in 64 bits");
    std::uint64_t word = 0;
    for (int i = 0; i < N; ++i) word |= std::uint64_t(index[i]) << (Bits * i);
    return word;
}

/// Returns entry i of a table packed by pack_indices.
template<int Bits>
CUTE_HOST_DEVICE constexpr int unpack_index(std::uint64_t word, int i) {
    return int(word >> (Bits * i) & ((1u << Bits) - 1));
}

/// Width 64: pair warp w owns G(w, w) and G(w + 1 mod 4, w); single warp 4 + i owns G(2 + i mod 2, i mod 2),
/// column half i / 2, so that every SM sub-partition issues 5 MMAs per k-block.
inline constexpr int pair_warps_64 = 4;
inline constexpr int single_warps_64 = 4;
inline constexpr int mma_warps_64 = pair_warps_64 + single_warps_64;
static_assert(2 * pair_warps_64 + single_warps_64 / 2 == PackedGram<64>::packed_tiles, "Every tile once");

/// A width-64 warp's tiles: G(a0, b), and G(a1, b) for a pair warp.
struct WarpTiles {
    int a0, a1, b;
};

/// Returns the tiles of a warp at width 64.
CUTE_HOST_DEVICE constexpr WarpTiles warp_tiles(int warp) {
    // A mask, not %: a signed % costs the stores 64-bit address arithmetic.
    int const w = warp & 3; // pair warp w, or single warp 4 + w
    return warp < pair_warps_64 ? WarpTiles{w, (w + 1) & 3, w} : WarpTiles{2 + (w & 1), 0, w & 1};
}

/// Width 128, three tiles per warp: warp w owns the L of l_shape_128(w), G(a0, b0), G(a0, b1) and G(a1, b1).
inline constexpr int mma_warps_128 = 12;
static_assert(mma_warps_128 == PackedGram<128>::packed_tiles / 3, "Three tiles per warp");

/// An L of three tiles: from G(a0, b0) along row a0 to the corner G(a0, b1), then along column b1 to G(a1, b1).
struct LShape {
    int a0, a1, b0, b1;
};

/// The Ls: warps 0 .. 3 on the diagonal blocks {2p, 2p + 1}, warps 4 .. 11 below them, numbered so that Ls sharing
/// an edge run on different sub-partitions.
inline constexpr std::uint64_t l_a0 = pack_indices<3>({1, 3, 5, 7, 5, 5, 2, 4, 7, 7, 6, 6});
inline constexpr std::uint64_t l_a1 = pack_indices<3>({0, 2, 4, 6, 4, 4, 3, 3, 6, 6, 7, 7});
inline constexpr std::uint64_t l_b0 = pack_indices<3>({1, 3, 5, 7, 2, 1, 1, 2, 4, 1, 1, 4});
inline constexpr std::uint64_t l_b1 = pack_indices<3>({0, 2, 4, 6, 3, 0, 0, 1, 5, 2, 0, 3});

/// Returns the L of warp w.
CUTE_HOST_DEVICE constexpr LShape l_shape_128(int w) {
    return {unpack_index<3>(l_a0, w), unpack_index<3>(l_a1, w), unpack_index<3>(l_b0, w),
            unpack_index<3>(l_b1, w)};
}

/// Returns X_i^T, operand tile i of a stage (columns 16 i .. 16 i + 15), as an MMA operand: (16, k_tile_rows).
template<class Cfg>
CUTE_DEVICE auto operand_tile(double const* stage, int i) {
    return cute::make_tensor(cute::make_smem_ptr(stage + i * Cfg::operand_stride), typename Cfg::OperandLayout{});
}

/// Returns the registers of one k-block of an operand tile as the A operand.
template<class Cfg, class ThrMma, class Operand>
CUTE_DEVICE auto k_block_fragment_a(ThrMma const& thr_mma, Operand const& operand) {
    return thr_mma.partition_fragment_A(cute::local_tile(operand, typename Cfg::KBlock{}, cute::make_coord(0, 0)));
}

/// Returns the registers of one k-block of an operand tile as the B operand.
template<class Cfg, class ThrMma, class Operand>
CUTE_DEVICE auto k_block_fragment_b(ThrMma const& thr_mma, Operand const& operand) {
    return thr_mma.partition_fragment_B(cute::local_tile(operand, typename Cfg::KBlock{}, cute::make_coord(0, 0)));
}

/// Returns a zeroed accumulator for 16 x N of a tile.
template<class Cfg, int N = Cfg::Packed::tile_size>
CUTE_DEVICE auto tile_accumulator() {
    auto acc = cute::partition_fragment_C(typename Cfg::template WarpMma<N>{},
                                          cute::Shape<typename Cfg::TileSize, cute::Int<N>>{});
    cute::clear(acc);
    return acc;
}

/// Width 64, pair warp: acc0 += X_a0^T X_b and acc1 += X_a1^T X_b over a stage, X_b loaded once per k-block.
template<class Cfg, class ThrMma, class Accumulator>
CUTE_DEVICE void compute_pair_64(double const* stage, WarpTiles tiles, ThrMma const& thr_mma,
                                      Accumulator& acc0, Accumulator& acc1) {
    using namespace cute;
    typename Cfg::TiledMma mma;
    Tensor sA0 = operand_tile<Cfg>(stage, tiles.a0);
    Tensor sA1 = operand_tile<Cfg>(stage, tiles.a1);
    Tensor sB = operand_tile<Cfg>(stage, tiles.b);
    Tensor tCsA0 = thr_mma.partition_A(sA0); // ((2,4),1,KBlocks)
    Tensor tCsA1 = thr_mma.partition_A(sA1);
    Tensor tCsB = thr_mma.partition_B(sB);   // (4,2,KBlocks)
    Tensor tCrA = k_block_fragment_a<Cfg>(thr_mma, sA0);
    Tensor tCrB = k_block_fragment_b<Cfg>(thr_mma, sB);

    CUTE_UNROLL
    for (int k = 0; k < Cfg::k_blocks; ++k) {
        copy(tCsB(_, _, k), tCrB(_, _, 0));
        copy(tCsA0(_, _, k), tCrA(_, _, 0));
        gemm(mma, tCrA(_, _, 0), tCrB(_, _, 0), acc0);
        copy(tCsA1(_, _, k), tCrA(_, _, 0));
        gemm(mma, tCrA(_, _, 0), tCrB(_, _, 0), acc1);
    }
}

/// Width 64, single warp: columns 8h .. 8h + 7 of acc += X_a^T X_b over a stage.
template<class Cfg, class ThrMma, class Accumulator>
CUTE_DEVICE void compute_single_64(double const* stage, int a, int b, int h, ThrMma const& thr_mma, Accumulator& acc) {
    using namespace cute;
    using N = Int<Cfg::single_cols>;
    typename Cfg::SingleMma mma;
    Tensor sA = operand_tile<Cfg>(stage, a);
    Tensor sB = make_tensor(make_smem_ptr(stage + b * Cfg::operand_stride + N::value * h * Cfg::pitch),
                            make_layout(Shape<N, typename Cfg::KTileRows>{}, Stride<typename Cfg::Pitch, _1>{}));
    Tensor tCsA = thr_mma.partition_A(sA); // ((2,4),1,KBlocks)
    Tensor tCsB = thr_mma.partition_B(sB);
    Tensor tCrA = k_block_fragment_a<Cfg>(thr_mma, sA);
    Tensor tCrB = thr_mma.partition_fragment_B(local_tile(sB, Shape<N, typename Cfg::MmaK>{}, make_coord(0, 0)));

    CUTE_UNROLL
    for (int k = 0; k < Cfg::k_blocks; ++k) {
        copy(tCsB(_, _, k), tCrB(_, _, 0));
        copy(tCsA(_, _, k), tCrA(_, _, 0));
        gemm(mma, tCrA(_, _, 0), tCrB(_, _, 0), acc);
    }
}

/// Width 128: acc0 += X_a0^T X_b0, acc1 += X_a0^T X_b1 and acc2 += X_a1^T X_b1 over a stage, four operands per k-block.
template<class Cfg, class ThrMma, class Accumulator>
CUTE_DEVICE void compute_l_128(double const* stage, LShape l, ThrMma const& thr_mma, Accumulator& acc0,
                               Accumulator& acc1, Accumulator& acc2) {
    using namespace cute;
    typename Cfg::TiledMma mma;
    Tensor sA0 = operand_tile<Cfg>(stage, l.a0);
    Tensor sA1 = operand_tile<Cfg>(stage, l.a1);
    Tensor sB0 = operand_tile<Cfg>(stage, l.b0);
    Tensor sB1 = operand_tile<Cfg>(stage, l.b1);
    Tensor tCsA0 = thr_mma.partition_A(sA0); // ((2,4),1,KBlocks)
    Tensor tCsA1 = thr_mma.partition_A(sA1);
    Tensor tCsB0 = thr_mma.partition_B(sB0); // (4,2,KBlocks)
    Tensor tCsB1 = thr_mma.partition_B(sB1);
    Tensor tCrA0 = k_block_fragment_a<Cfg>(thr_mma, sA0);
    Tensor tCrA1 = k_block_fragment_a<Cfg>(thr_mma, sA1);
    Tensor tCrB0 = k_block_fragment_b<Cfg>(thr_mma, sB0);
    Tensor tCrB1 = k_block_fragment_b<Cfg>(thr_mma, sB1);

    CUTE_UNROLL
    for (int k = 0; k < Cfg::k_blocks; ++k) {
        copy(tCsA0(_, _, k), tCrA0(_, _, 0));
        copy(tCsB0(_, _, k), tCrB0(_, _, 0));
        copy(tCsB1(_, _, k), tCrB1(_, _, 0));
        copy(tCsA1(_, _, k), tCrA1(_, _, 0));
        gemm(mma, tCrA0(_, _, 0), tCrB0(_, _, 0), acc0);
        gemm(mma, tCrA0(_, _, 0), tCrB1(_, _, 0), acc1);
        gemm(mma, tCrA1(_, _, 0), tCrB1(_, _, 0), acc2);
    }
}

/// Writes acc, this thread's share of G(a, b)'s 16 x N from column col_offset, into the packed partial c.
template<class Packed, int N = Packed::tile_size, class ThrMma, class Accumulator>
CUTE_DEVICE void store_tile(double* c, int a, int b, ThrMma const& thr, Accumulator const& acc,
                                 int col_offset = 0) {
    auto const coords =
        thr.partition_C(cute::make_identity_tensor(cute::Shape<cute::Int<Packed::tile_size>, cute::Int<N>>{}));
    CUTE_UNROLL
    for (int i = 0; i < cute::size(acc); ++i) {
        int const m = cute::get<0>(coords(i));
        int const n = cute::get<1>(coords(i)) + col_offset;
        // A diagonal tile keeps m >= n and mirrors it, so that it is exactly symmetric.
        if (a == b && m < n) continue;
        int const row = Packed::tile_size * a + m;
        int const col = Packed::tile_size * b + n;
        c[Packed::offset(row, col)] = acc(i);
        if (a == b) c[Packed::offset(col, row)] = acc(i);
    }
}

} // namespace jacobi::internal::syrk
