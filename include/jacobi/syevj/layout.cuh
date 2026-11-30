/*! \file
    \brief SyevjBatched's sizes, MMA fragments and conflict-free shared-memory layouts.
*/

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <cute/atom/mma_traits_sm80.hpp>
#include <cute/atom/mma_traits_sm90.hpp>
#include <cute/tensor.hpp>

#include <cutlass/cutlass.h>

#include <jacobi/syevj/affine_plane.cuh>
#include <jacobi/internal/common.cuh>

namespace jacobi::internal {

/// The sizes of SyevjBatched at a panel width.
template<int Width>
struct SyevjConfig {
    static_assert(Width == 64 || Width == 128, "Panels of 64 or 128 columns");

    static constexpr int copies = Width / 64;              ///< columns per point
    using Plane = AffinePlane<copies>;
    static constexpr int line_width = Plane::line_width;   ///< columns per line
    static constexpr int line_tiles = line_width / 8;      ///< 8-column MMA tiles per line
    static constexpr int cta_rows = 64;                    ///< rows of Z and Y per CTA
    static constexpr int cluster_size = Width / cta_rows;  ///< CTAs per panel

    static constexpr int warps = Plane::lines;             ///< one per line of a class
    static constexpr int threads = cutlass::NumThreadsPerWarp * warps;
    static constexpr int block_elems = line_width * line_width;  ///< a line's B or Q
    static constexpr int buffers = cluster_size == 1 ? 1 : 2;    ///< buffers of B's parts
    /// Per warp: the parts of B, per buffer and source CTA, then Q.
    static constexpr int scratch_elems = (buffers * cluster_size + 1) * block_elems;
    /// After the scratch: the key table, a column key per class, line and slot.
    static constexpr int key_table_elems = Plane::classes * Plane::lines * line_width;
    /// Z, Y, the scratch and the key table.
    static constexpr std::size_t shared_bytes =
        std::size_t(2 * cta_rows * Width + warps * scratch_elems) * sizeof(double) +
        key_table_elems * sizeof(std::uint16_t);
    /// With sorted output, after the key table: the final diagonal of Z^T G Z and the ranks.
    static_assert(key_table_elems * sizeof(std::uint16_t) % sizeof(double) == 0, "the diagonal is 8-byte aligned");
    static constexpr std::size_t sort_bytes = Width * (sizeof(double) + sizeof(std::uint16_t));

    /// The MMA of a part of B = Z_L^T Y_L: all line_width slots by 8, 4 rows per step. At width 128 m16n8k4,
    /// since sm_90 runs m8n8k4 at half rate; at width 64 the line has 8 slots, which m8n8k4 fits.
    using ProjectAtom = std::conditional_t<Width == 64, cute::SM80_8x8x4_F64F64F64F64_TN,
                                           cute::SM90_16x8x4_F64F64F64F64_TN>;
    using ProjectTraits = cute::MMA_Traits<ProjectAtom>;
};

/// The MMA of M_L Q: 16 rows, 4 slots of k, 8 output columns.
using RotateAtom = cute::SM90_16x8x4_F64F64F64F64_TN;
using RotateTraits = cute::MMA_Traits<RotateAtom>;

/// The extent of an atom's mode 0 (M), 1 (N) or 2 (K).
template<class Traits, int Mode>
inline constexpr int atom_extent = decltype(cute::size<Mode>(typename Traits::Shape_MNK{}))::value;

/// Returns the (row, column) of register v of `lane` in an operand of Rows rows.
template<int Rows, class TV>
__host__ __device__ constexpr RowCol fragment(TV tv, int lane, int v) {
    const int index = tv(lane, v); // column-major in the operand
    return {index % Rows, index / Rows};
}

/// Returns the (row, column) of register v of `lane` in an atom's A operand (M x K).
template<class Traits>
__host__ __device__ constexpr RowCol a_fragment(int lane, int v) {
    return fragment<atom_extent<Traits, 0>>(typename Traits::ALayout{}, lane, v);
}
/// Returns the (row, column) of register v of `lane` in an atom's B operand (N x K).
template<class Traits>
__host__ __device__ constexpr RowCol b_fragment(int lane, int v) {
    return fragment<atom_extent<Traits, 1>>(typename Traits::BLayout{}, lane, v);
}
/// Returns the (row, column) of register v of `lane` in an atom's C operand (M x N).
template<class Traits>
__host__ __device__ constexpr RowCol c_fragment(int lane, int v) {
    return fragment<atom_extent<Traits, 0>>(typename Traits::CLayout{}, lane, v);
}

/// Returns whether ProjectAtom spans the line's slots and every lane's A register t holds the (slot, row) of its
/// B operand in output tile t, so that Z's and Y's offsets coincide.
template<class Cfg>
constexpr bool project_operands_alike() {
    using Traits = typename Cfg::ProjectTraits;
    if (atom_extent<Traits, 0> != Cfg::line_width || atom_extent<Traits, 1> != 8) return false;
    for (int lane = 0; lane < 32; ++lane)
        for (int t = 0; t < Cfg::line_tiles; ++t) {
            const RowCol a = a_fragment<Traits>(lane, t), b = b_fragment<Traits>(lane, 0);
            if (a.row != 8 * t + b.row || a.col != b.col) return false;
        }
    return true;
}
static_assert(project_operands_alike<SyevjConfig<64>>() && project_operands_alike<SyevjConfig<128>>(),
              "ProjectAtom's A register t and its B operand of tile t must hold the same slot and row");

/// Returns the GF(2)-linear map with images img[j] of input bit j, at x.
template<int N>
__host__ __device__ constexpr int gf2_linear(const int (&img)[N], int x) {
    int r = 0;
    for (int j = 0; j < N; ++j) if (x >> j & 1) r ^= img[j];
    return r;
}

/// Returns the column of Z and Y at slot s = copies t + j, copy j of the t-th point of the line with this
/// slope and intercept.
template<class Plane>
__host__ __device__ constexpr int slot_column(int slope, int intercept, int s) {
    return Plane::column(slope, intercept, s / Plane::copies, s % Plane::copies);
}

/// Returns the row of Z and Y that operand row z addresses in a slope or the vertical class.
__host__ __device__ constexpr unsigned row_map(bool vertical, unsigned z) {
    return vertical ? (z & 48u) | (z & 3u) << 2 | (z >> 2 & 3u) : z;
}

/// Returns the color s_0 ^ 2 s_1 ^ s_2 of slot s: distinct on the slots {0, 1, 2, 3} ^ s' of a load and on the
/// slots {0, 2, 4, 6} ^ s' of a store.
__host__ __device__ constexpr int slot_color(int s) {
    return (s & 3) ^ (s >> 2 & 1);
}

/// Returns the swizzle of column c, XORed into the offsets of its rows: 4 times its slot's color in the slope
/// classes plus its slot's color in the vertical class.
template<int Copies>
__host__ __device__ constexpr int column_swizzle(int c) {
    const int j = c % Copies, x = c / Copies / 8, y = c / Copies % 8;
    return 4 * slot_color(Copies * x + j) + slot_color(Copies * y + j);
}

/// Returns the offset of row r of column c in this CTA's slice of Z or Y.
template<class Cfg>
__host__ __device__ constexpr int cta_slice_offset(int r, int c) {
    return Cfg::cta_rows * c + (r ^ column_swizzle<Cfg::copies>(c));
}

/// This CTA's slice of Z or Y by (row, column), for the prologue and the epilogue.
template<class Cfg>
struct CtaSlice {
    double* data;
    /// Returns element (r, c).
    __device__ double& operator()(int r, int c) const { return data[cta_slice_offset<Cfg>(r, c)]; }
};

/// Returns the key of column c: cta_slice_offset(r, c) = column_key(c) ^ r for r < 64.
template<class Cfg>
__host__ __device__ constexpr unsigned column_key(int c) {
    return unsigned(Cfg::cta_rows * c) | unsigned(column_swizzle<Cfg::copies>(c));
}

/// Returns entry (class_index * lines + line) * line_width + slot of the key table: its column_key.
template<class Cfg>
__host__ __device__ constexpr std::uint16_t key_table_entry(int e) {
    using Plane = typename Cfg::Plane;
    const int slot = e % Cfg::line_width, line = e / Cfg::line_width % Plane::lines,
              class_index = e / (Cfg::line_width * Plane::lines);
    return std::uint16_t(column_key<Cfg>(slot_column<Plane>(Plane::slope_of_class(class_index), line, slot)));
}

/// One line's keys, from the key table.
template<class Cfg>
struct LineKeys {
    static_assert(Cfg::Plane::slope_of_class(0) == Cfg::Plane::vertical, "Class 0 of a sweep is the vertical one");
    std::uint16_t const* key;  ///< the line's keys, by slot
    bool vertical;             ///< whether the class is the vertical one

    __host__ __device__ LineKeys(std::uint16_t const* keys, int class_index, int line)
        : key(keys + (class_index * Cfg::Plane::lines + line) * Cfg::line_width), vertical(class_index == 0) {}

    /// Returns the offset in Z and Y of row i (0..15) of the column at `slot`; row i + 16 q is 16 q further.
    __host__ __device__ unsigned offset(int slot, int i) const { return key[slot] ^ row_map(vertical, unsigned(i)); }
};

/// Returns the offset of element (i, j) of a line's B or Q in the scratch.
template<int N>
__host__ __device__ constexpr int scratch_offset(int i, int j) {
    constexpr int images[3] = {8, 7, 2};
    return N * i + (j ^ (gf2_linear(images, i) & (N - 1)));
}

} // namespace jacobi::internal
