/*! \file
    \brief WarpPivotStep: one warp's Method I step on a line of a class.
*/

#pragma once

#include <cuda_runtime.h>

#include <jacobi/syevj/layout.cuh>
#include <jacobi/syevj/warp_jacobi.cuh>

namespace jacobi::internal {

/// This lane's entries of a line's B, in ProjectAtom's C fragments: output tile nt, register v.
template<class Cfg>
struct PartFragment {
    static constexpr int values = Cfg::line_width / 4;  ///< C registers per lane: line_width x 8 over 32 lanes
    double x[Cfg::line_tiles][values];
};

/// This lane's entries of Q, in RotateAtom's B fragments, by output tile and k step.
template<class Cfg>
struct QFragment {
    double x[Cfg::line_tiles][Cfg::line_width / 4];
};

/// A warp's scratch: per buffer, the parts of B in rank order, then Q.
template<class Cfg>
struct WarpScratch {
    static constexpr int C = Cfg::cluster_size;
    double* own;        ///< in this CTA
    double* parts[C];   ///< in each CTA of the cluster
    int cta_rank;       ///< this CTA's rows: [64 cta_rank, 64 cta_rank + 64)

    /// Returns where this CTA's part of B for `buffer` goes in CTA c.
    __device__ __forceinline__ double* part_in(int c, int buffer) const {
        return parts[c] + (buffer * C + cta_rank) * Cfg::block_elems;
    }
    /// Returns the parts of B for `buffer` in this CTA, in rank order.
    __device__ __forceinline__ double const* parts_of(int buffer) const {
        return own + buffer * C * Cfg::block_elems;
    }
    /// Returns Q's block.
    __device__ __forceinline__ double* q() const { return own + Cfg::buffers * C * Cfg::block_elems; }
};

/// One warp's Method I step on a line of a class; it synchronizes only its warp.
template<class Cfg, int LineSweeps>
class WarpPivotStep {
    static constexpr int line_width = Cfg::line_width, T = Cfg::line_tiles, C = Cfg::cluster_size;
    static constexpr int y_offset = Cfg::cta_rows * Cfg::Plane::width;  ///< Y follows Z
    static constexpr int chains = 4 / (T * T);  ///< FMA chains per output tile: 4 at width 64, 1 per tile at 128
    static constexpr int values = PartFragment<Cfg>::values;
    static constexpr int k_steps = line_width / 4;  ///< RotateAtom k steps per line
    using ProjectAtom = typename Cfg::ProjectAtom;
    using ProjectTraits = typename Cfg::ProjectTraits;

    /// This lane's ProjectAtom operand rows: A register t and B tile t, step 4 q + j at offset[t][j] + 16 q (Z's and
    /// Y's alike).
    struct ProjectOffsets {
        unsigned offset[T][4];
    };
    /// This lane's B entries, `chains` partial sums each.
    struct PartChains {
        double x[T][chains][values];
    };
    /// This lane's RotateAtom offsets: A-fragment register v of k step j, C-fragment register v of output tile nt.
    struct RotateOffsets {
        unsigned in[k_steps][2], out[T][4];
    };
    using Solver = WarpJacobi<line_width, LineSweeps>;

public:
    /// The step on the line of `keys`; z is this CTA's Z.
    __device__ __forceinline__ WarpPivotStep(double* z, LineKeys<Cfg> const& keys, WarpScratch<Cfg> const& scratch,
                                             int lane)
        : z_(z), keys_(keys), scratch_(scratch), lane_(lane) {}

    /// Returns this CTA's part of B = Z_L^T Y_L.
    __device__ __forceinline__ PartFragment<Cfg> project_part() const {
        constexpr int steps = Cfg::cta_rows / atom_extent<ProjectTraits, 2>;
        ProjectOffsets const at = project_offsets();
        PartChains acc = {};
        #pragma unroll
        for (int q = 0; q < steps / 4; ++q)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                double v[T], y[T];
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    double const* const x = z_ + at.offset[t][j] + 16 * q;
                    v[t] = x[0];
                    y[t] = x[y_offset];
                }
                #pragma unroll
                for (int nt = 0; nt < T; ++nt) project_fma(acc.x[nt][j % chains], v, y[nt]); // (4 q + j) % chains
            }
        return sum_chains(acc);
    }

    /// Writes this CTA's part of B to `buffer` in the warp's scratch of every CTA.
    __device__ __forceinline__ void push_part(PartFragment<Cfg> const& B, int buffer) const {
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            double* const dst = scratch_.part_in(c, buffer);
            #pragma unroll
            for (int nt = 0; nt < T; ++nt)
                #pragma unroll
                for (int v = 0; v < values; ++v) {
                    const RowCol f = c_fragment<ProjectTraits>(lane_, v);
                    dst[scratch_offset<line_width>(f.row, 8 * nt + f.col)] = B.x[nt][v];
                }
        }
    }

    /// Returns this lane's entries of Q for `buffer`'s B = Q Lambda Q^T, and Lambda in `diagonal` if given.
    __device__ __forceinline__ QFragment<Cfg> solve(int buffer, double threshold, double* diagonal = nullptr) const {
        Solver eig(line_block(buffer));
        eig.solve(threshold);
        publish(eig, diagonal);
        __syncwarp();
        return load_q();
    }

    /// Z_L <- Z_L Q and, if also_y, Y_L <- Y_L Q.
    __device__ __forceinline__ void rotate_columns(QFragment<Cfg> const& Q, bool also_y) const {
        RotateOffsets const at = rotate_offsets();
        apply_q(z_, Q, at);
        if (also_y) apply_q(z_ + y_offset, Q, at);
    }

private:
    /// d <- A b + d with ProjectAtom: A from the slots of a, b one output tile's operand.
    __device__ __forceinline__ static void project_fma(double (&d)[values], double const (&a)[T], double b) {
        if constexpr (T == 1)
            ProjectAtom::fma(d[0], d[1], a[0], b, d[0], d[1]);
        else
            ProjectAtom::fma(d[0], d[1], d[2], d[3], a[0], a[1], b, d[0], d[1], d[2], d[3]);
    }

    /// Returns this lane's ProjectAtom operand offsets.
    __device__ __forceinline__ ProjectOffsets project_offsets() const {
        const RowCol at = a_fragment<ProjectTraits>(lane_, 0); // also Y's (project_operands_alike)
        ProjectOffsets o;
        #pragma unroll
        for (int t = 0; t < T; ++t)
            #pragma unroll
            for (int j = 0; j < 4; ++j) o.offset[t][j] = keys_.offset(8 * t + at.row, at.col + 4 * j);
        return o;
    }

    /// Returns B from its chains, summed in a fixed tree: the part's bits depend on the order.
    __device__ __forceinline__ static PartFragment<Cfg> sum_chains(PartChains& acc) {
        PartFragment<Cfg> B;
        #pragma unroll
        for (int nt = 0; nt < T; ++nt) {
            #pragma unroll
            for (int width = chains / 2; width >= 1; width /= 2)
                #pragma unroll
                for (int k = 0; k < width; ++k)
                    #pragma unroll
                    for (int v = 0; v < values; ++v) acc.x[nt][k][v] += acc.x[nt][k + width][v];
            #pragma unroll
            for (int v = 0; v < values; ++v) B.x[nt][v] = acc.x[nt][0][v];
        }
        return B;
    }

    /// Returns B(i, j) of `buffer`: the cluster's parts summed, then symmetrized.
    __device__ __forceinline__ auto line_block(int buffer) const {
        double const* const src = scratch_.parts_of(buffer);
        auto sum = [src](int i, int j) {
            double x = src[scratch_offset<line_width>(i, j)];
            #pragma unroll
            for (int c = 1; c < C; ++c) x += src[c * Cfg::block_elems + scratch_offset<line_width>(i, j)];
            return x;
        };
        return [sum](int i, int j) { return 0.5 * (sum(i, j) + sum(j, i)); };
    }

    /// Writes Q to the warp's scratch and, if diagonal is given, Lambda to it by column.
    __device__ __forceinline__ void publish(Solver const& eig, double* diagonal) const {
        double* const qs = scratch_.q();
        // At n = 8 both 16-lane halves solve the block; the first writes it.
        if (lane_ < 2 * line_width)
            eig.store_q([&](int i, int j, double x) { qs[scratch_offset<line_width>(i, j)] = x; });
        if (diagonal != nullptr && lane_ < 2 * line_width) // slot i's column: its key / rows (column_key)
            eig.store_a([&](int i, int j, double x) {
                if (i == j) diagonal[keys_.key[i] / Cfg::cta_rows] = x;
            });
    }

    /// Returns this lane's entries of Q from the warp's scratch, in RotateAtom's B fragments.
    __device__ __forceinline__ QFragment<Cfg> load_q() const {
        double const* const qs = scratch_.q();
        const RowCol n_k = b_fragment<RotateTraits>(lane_, 0);
        QFragment<Cfg> Q;
        #pragma unroll
        for (int nt = 0; nt < T; ++nt)
            #pragma unroll
            for (int j = 0; j < k_steps; ++j)
                Q.x[nt][j] = qs[scratch_offset<line_width>(4 * j + n_k.col, 8 * nt + n_k.row)];
        return Q;
    }

    /// Returns this lane's RotateAtom offsets.
    __device__ __forceinline__ RotateOffsets rotate_offsets() const {
        RotateOffsets o;
        #pragma unroll
        for (int j = 0; j < k_steps; ++j)
            #pragma unroll
            for (int v = 0; v < 2; ++v) {
                const RowCol f = a_fragment<RotateTraits>(lane_, v);
                o.in[j][v] = keys_.offset(4 * j + f.col, f.row);
            }
        #pragma unroll
        for (int nt = 0; nt < T; ++nt)
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const RowCol f = c_fragment<RotateTraits>(lane_, v);
                o.out[nt][v] = keys_.offset(8 * nt + f.col, f.row);
            }
        return o;
    }

    /// M_L <- M_L Q on this CTA's rows, M being Z or Y.
    __device__ __forceinline__ static void apply_q(double* M, QFragment<Cfg> const& Q, RotateOffsets const& at) {
        constexpr int row_tiles = Cfg::cta_rows / atom_extent<RotateTraits, 0>;
        #pragma unroll
        for (int t = 0; t < row_tiles; ++t) {
            double* const tile = M + 16 * t;
            double acc[T][4] = {};
            #pragma unroll
            for (int j = 0; j < k_steps; ++j) {
                const double x0 = tile[at.in[j][0]], x1 = tile[at.in[j][1]];
                #pragma unroll
                for (int nt = 0; nt < T; ++nt)
                    RotateAtom::fma(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], x0, x1, Q.x[nt][j],
                                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
            }
            #pragma unroll
            for (int nt = 0; nt < T; ++nt)
                #pragma unroll
                for (int v = 0; v < 4; ++v) tile[at.out[nt][v]] = acc[nt][v];
        }
    }

    double* z_;  ///< this CTA's Z, then Y
    LineKeys<Cfg> keys_;
    WarpScratch<Cfg> scratch_;
    int lane_;
};

} // namespace jacobi::internal
