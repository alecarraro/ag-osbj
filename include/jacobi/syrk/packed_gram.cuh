/*! \file
    \brief PackedGram: a panel's Gram matrix as its lower-triangle 16 x 16 tiles.
*/

#pragma once

#include <cuda_runtime.h>

namespace jacobi {

/// The tiles G(i, j), i >= j, of a Width-column Gram matrix in tile_index order, each column-major.
template<int Width>
struct PackedGram {
    static constexpr int tile_size = 16;
    static constexpr int tile_elems = tile_size * tile_size;
    static constexpr int tiles_per_side = Width / tile_size;
    static constexpr int packed_tiles = tiles_per_side * (tiles_per_side + 1) / 2;  ///< 10 at width 64, 36 at 128
    static constexpr int elems = packed_tiles * tile_elems;
    static_assert(Width % tile_size == 0, "Whole tiles");

    /// Returns the packed index of tile G(i, j), i >= j.
    __host__ __device__ static constexpr int tile_index(int i, int j) { return i * (i + 1) / 2 + j; }

    /// Returns the tile row of packed tile s (unrolled at compile time).
    template<int R = tiles_per_side - 1>
    __host__ __device__ static constexpr int tile_row(int s) {
        if constexpr (R == 0) return 0;
        else return s >= R * (R + 1) / 2 ? R : tile_row<R - 1>(s);
    }

    /// Returns the tile column of packed tile s.
    __host__ __device__ static constexpr int tile_col(int s) {
        const int i = tile_row(s);
        return s - i * (i + 1) / 2;
    }

    /// Returns the offset of G(row, col); above the diagonal, that of G(col, row).
    __host__ __device__ static constexpr int offset(int row, int col) {
        constexpr int t = tile_size;
        return row / t >= col / t
            ? tile_elems * tile_index(row / t, col / t) + row % t + t * (col % t)
            : tile_elems * tile_index(col / t, row / t) + col % t + t * (row % t);
    }

    /// A packed element's position; a mirrored one, off the diagonal tiles, also stands for G(col, row).
    struct Entry {
        int row, col;
        bool mirrored;
    };

    /// Returns the position of packed element e.
    __host__ __device__ static constexpr Entry entry(int e) {
        // Unsigned, so that the divisions by powers of two compile to shifts.
        constexpr unsigned t = tile_size, t2 = t * t;
        const unsigned s = unsigned(e) / t2, within = unsigned(e) % t2;
        const int i = tile_row(int(s)), j = tile_col(int(s));
        return {int(t) * i + int(within % t), int(t) * j + int(within / t), i != j};
    }
};

} // namespace jacobi
