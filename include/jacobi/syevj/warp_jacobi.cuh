/*! \file
    \brief WarpJacobi: a symmetric N x N Jacobi eigensolver on 2N lanes, in registers.
*/

#pragma once

#include <cuda_runtime.h>

#include <cfloat>
#include <utility>

#include <jacobi/syevj/jacobi_rotation.cuh>
#include <jacobi/internal/common.cuh>

namespace jacobi::internal {

/// WarpJacobi's implementation.
namespace warp_jacobi_detail {

/// Returns x from lane `lane ^ mask`.
__device__ __forceinline__ double shfl_xor(double x, int mask) {
    return __shfl_xor_sync(0xffffffffu, x, mask);
}

/// Returns x from lane `source`.
__device__ __forceinline__ double shfl(double x, int source) {
    return __shfl_sync(0xffffffffu, x, source);
}

/// Returns the highest set bit of k.
__host__ __device__ constexpr int top_bit(int k) {
    int bit = 1;
    while (2 * bit <= k) bit *= 2;
    return bit;
}

/// The three layouts g that split column v's entries, A(v ^ e, v) and Q(v, v ^ e), between its two lanes.
template<int N>
struct HalfSplit {
    static_assert(N == 8 || N == 16, "Blocks of 8 or 16 on 16 or 32 lanes");
    static constexpr int regs = N / 2;  ///< entries per lane

    /// Returns the layout of round k.
    __host__ __device__ static constexpr int split_of_round(int k) { return k < N / 2 ? 0 : k < 3 * N / 4 ? 1 : 2; }
    /// Returns w_g, which maps the offsets of half 0 to those of half 1.
    __host__ __device__ static constexpr int complement_shift(int g) { return g == 0 ? N / 2 : N / 4; }
    /// Returns the offset in register i of half 0.
    __host__ __device__ static constexpr int kernel_offset(int g, int i) {
        return g == 0 ? i : i % (N / 4) | (i & N / 4 ? (g == 1 ? N / 2 : 3 * N / 4) : 0);
    }
    /// Returns the half that holds offset e.
    __host__ __device__ static constexpr int half(int g, int e) {
        const bool t1 = e & N / 2, t2 = e & N / 4;
        return g == 0 ? t1 : g == 1 ? t2 : t1 != t2;
    }
    /// Returns the register of offset e in the half that holds it.
    __host__ __device__ static constexpr int register_of(int g, int e) {
        const int b = half(g, e) ? e ^ complement_shift(g) : e;
        return g == 0 ? b : b % (N / 4) | (b & N / 2 ? N / 4 : 0);
    }
    /// Returns the register paired with i in round k, the same in both halves.
    __host__ __device__ static constexpr int partner_register(int g, int k, int i) {
        return register_of(g, kernel_offset(g, i) ^ k);
    }
    /// Returns the offset in register i of half `upper`.
    __host__ __device__ static constexpr int offset(int g, int i, bool upper) {
        return kernel_offset(g, i) ^ (upper ? complement_shift(g) : 0);
    }

    /// A change of layout, as shuffles across the halves.
    struct Exchange {
        int src[2][N / 4];  ///< the register the other half sends to half h in message m
        int dst[2][regs];   ///< the old register of new register j, or -1 - m if received in message m
    };
    /// Returns the change of layout from -> to.
    __host__ __device__ static constexpr Exchange exchange(int from, int to) {
        Exchange mv{};
        for (int h = 0; h < 2; ++h) {
            int m = 0;
            for (int j = 0; j < regs; ++j) {
                const int e = offset(to, j, h);
                if (half(from, e) == h) {
                    mv.dst[h][j] = register_of(from, e);
                } else {
                    mv.src[h][m] = register_of(from, e);
                    mv.dst[h][j] = -1 - m++;
                }
            }
        }
        return mv;
    }
};

/// Returns the rotation of the pair (v, v ^ Round), the same in all four lanes of its columns.
template<int N, int Round, int PivotHalf>
__device__ __forceinline__ JacobiRotation pair_rotation(double d, double beta, double threshold4) {
    const int lane = threadIdx.x % 32, own = lane & ~N; // (v, half 0) in this lane's group
    const int p = lane & top_bit(Round) ? own ^ Round : own, q = p ^ Round; // the pair's lanes in index order
    // A commutative sum and the diagonals in index order: the same bits in all four lanes.
    return jacobi_rotation(shfl(d, p), shfl(d, q), shfl(beta, p | PivotHalf * N) + shfl(beta, q | PivotHalf * N),
                           threshold4);
}

/// Sets b to column v of A J for the pairs (v, v ^ Round), from the partner column; s and tau are lane-signed.
template<int N, int Round>
__device__ __forceinline__ void rotate_column(double const (&a)[N / 2], double s, double tau, double (&b)[N / 2]) {
    using L = HalfSplit<N>;
    constexpr int g = L::split_of_round(Round);
    double pc[L::regs]; // the partner column, aligned to this lane's rows
    #pragma unroll
    for (int i = 0; i < L::regs; ++i) pc[i] = shfl_xor(a[L::partner_register(g, Round, i)], Round);
    #pragma unroll
    for (int i = 0; i < L::regs; ++i) b[i] = rotate(a[i], pc[i], s, tau);
}

/// Fetches the rotation of each row pair (v ^ e, v ^ e ^ Round) this lane holds from lane v ^ e, which formed it.
template<int N, int Round>
__device__ __forceinline__ void row_rotations(double s, double tau, double (&s_row)[N / 2], double (&tau_row)[N / 2]) {
    using L = HalfSplit<N>;
    constexpr int g = L::split_of_round(Round);
    const bool upper = threadIdx.x & N;
    #pragma unroll
    for (int i = 0; i < L::regs; ++i) {
        if (i > L::partner_register(g, Round, i)) continue;
        const int e = L::offset(g, i, upper);
        s_row[i] = shfl_xor(s, e);
        tau_row[i] = shfl_xor(tau, e);
    }
}

/// Sets A = J^T b and Q = Q J, a register pair at a time.
template<int N, int Round>
__device__ __forceinline__ void rotate_row_pairs(double const (&b)[N / 2], double const (&s_row)[N / 2],
                                                 double const (&tau_row)[N / 2], double (&a)[N / 2],
                                                 double (&q)[N / 2]) {
    using L = HalfSplit<N>;
    constexpr int g = L::split_of_round(Round);
    #pragma unroll
    for (int i = 0; i < L::regs; ++i) {
        const int f = L::partner_register(g, Round, i);
        if (i > f) continue;
        a[i] = rotate(b[i], b[f], s_row[i], tau_row[i]);
        a[f] = rotate(b[f], b[i], -s_row[i], -tau_row[i]);
        const double qi = q[i], qf = q[f];
        q[i] = rotate(qi, qf, s_row[i], tau_row[i]);
        q[f] = rotate(qf, qi, -s_row[i], -tau_row[i]);
    }
}

/// One round, pairs (v, v ^ Round); `rot` enters as this round's rotation and leaves as NextRound's.
template<int N, int Round, int NextRound>
__device__ __forceinline__ void xor_round(double (&a)[N / 2], double (&q)[N / 2], JacobiRotation& rot,
                                          double threshold4) {
    using L = HalfSplit<N>;
    constexpr int R = L::regs, g = L::split_of_round(Round);
    const bool hi = threadIdx.x & top_bit(Round), upper = threadIdx.x & N;
    const double s = flip_sign(rot.s, !hi), tau = flip_sign(rot.tau, !hi); // lane-signed

    double b[R];
    rotate_column<N, Round>(a, s, tau, b);

    // New diagonal (e = 0, half 0); the pair entry (e = k, half 0) becomes exactly zero.
    constexpr int ik = L::register_of(g, Round);
    const double d = fma(flip_sign(rot.t, !hi), a[ik], a[0]);

    double s_row[R], tau_row[R];
    row_rotations<N, Round>(s, tau, s_row, tau_row);

    // The next rotation needs only d and this entry: formed first, it overlaps the rest.
    if constexpr (NextRound != 0) {
        constexpr int j = L::register_of(g, NextRound), jp = L::partner_register(g, Round, j);
        const double beta = j < jp ? rotate(b[j], b[jp], s_row[j], tau_row[j])
                                   : rotate(b[j], b[jp], -s_row[jp], -tau_row[jp]);
        rot = pair_rotation<N, NextRound, L::half(g, NextRound)>(d, beta, threshold4);
    }

    rotate_row_pairs<N, Round>(b, s_row, tau_row, a, q);
    a[0] = upper ? a[0] : d;
    a[ik] = upper ? a[ik] : 0.0;
}

/// Moves x from layout From to layout To.
template<int N, int From, int To>
__device__ __forceinline__ void resplit(double (&x)[N / 2]) {
    using L = HalfSplit<N>;
    constexpr typename L::Exchange mv = L::exchange(From, To);
    const bool upper = threadIdx.x & N;
    double recv[N / 4], y[L::regs];
    #pragma unroll
    for (int m = 0; m < N / 4; ++m) recv[m] = shfl_xor(upper ? x[mv.src[0][m]] : x[mv.src[1][m]], N);
    #pragma unroll
    for (int j = 0; j < L::regs; ++j) {
        const double lo = mv.dst[0][j] >= 0 ? x[mv.dst[0][j]] : recv[-1 - mv.dst[0][j]];
        const double up = mv.dst[1][j] >= 0 ? x[mv.dst[1][j]] : recv[-1 - mv.dst[1][j]];
        y[j] = upper ? up : lo;
    }
    #pragma unroll
    for (int j = 0; j < L::regs; ++j) x[j] = y[j];
}

/// Round I of the sweeps, then the change of layout the next round needs.
template<int N, int Rounds, int I>
__device__ __forceinline__ void round_and_resplit(double (&a)[N / 2], double (&q)[N / 2], JacobiRotation& rot,
                                                  double threshold4) {
    using L = HalfSplit<N>;
    constexpr int k = I % (N - 1) + 1, k_next = I + 1 < Rounds ? (I + 1) % (N - 1) + 1 : 0;
    xor_round<N, k, k_next>(a, q, rot, threshold4);
    if constexpr (k_next != 0 && L::split_of_round(k_next) != L::split_of_round(k)) {
        resplit<N, L::split_of_round(k), L::split_of_round(k_next)>(a);
        resplit<N, L::split_of_round(k), L::split_of_round(k_next)>(q);
    }
}

/// Rounds I...
template<int N, int Rounds, int... I>
__device__ __forceinline__ void xor_rounds(double (&a)[N / 2], double (&q)[N / 2], JacobiRotation& rot,
                                           double threshold4, std::integer_sequence<int, I...>) {
    (round_and_resplit<N, Rounds, I>(a, q, rot, threshold4), ...);
}

/// Sweeps sweeps of N - 1 rounds; a and q in layout 0 on entry, layout 2 on exit.
template<int N, int Sweeps>
__device__ __forceinline__ void diagonalize(double (&a)[N / 2], double (&q)[N / 2], double threshold) {
    using L = HalfSplit<N>;
    static_assert(Sweeps >= 1, "At least one sweep");
    constexpr int rounds = (N - 1) * Sweeps;
    const double threshold4 = 4.0 * (threshold * threshold); // jacobi_rotation() compares 4 beta^2
    JacobiRotation rot = pair_rotation<N, 1, L::half(0, 1)>(a[0], a[L::register_of(0, 1)], threshold4);
    xor_rounds<N, rounds>(a, q, rot, threshold4, std::make_integer_sequence<int, rounds>{});
}

} // namespace warp_jacobi_detail

/// A symmetric N x N Jacobi eigensolver, N = 8 or 16, on each group of 2N lanes of a warp.
template<int N, int Sweeps>
class WarpJacobi {
    using Split = warp_jacobi_detail::HalfSplit<N>;

public:
    static constexpr int regs = Split::regs;  ///< entries of A and of Q per lane

    /// Returns the entry of A in register i of `lane` before solve().
    __host__ __device__ static constexpr RowCol a_entry(int lane, int i) {
        const int v = lane % N;
        return {v ^ Split::offset(0, i, lane & N), v};
    }
    /// Returns the entry of A' in register i of `lane` after solve().
    __host__ __device__ static constexpr RowCol solved_a_entry(int lane, int i) {
        const int v = lane % N;
        return {v ^ Split::offset(2, i, lane & N), v};
    }
    /// Returns the entry of Q in register i of `lane` after solve().
    __host__ __device__ static constexpr RowCol q_entry(int lane, int i) {
        const int v = lane % N;
        return {v, v ^ Split::offset(2, i, lane & N)};
    }

    /// Reads A(i, j) = a(i, j) into the lanes that hold it; Q = I.
    template<class Entry>
    __device__ __forceinline__ explicit WarpJacobi(Entry&& a) {
        const int lane = threadIdx.x % 32;
        #pragma unroll
        for (int i = 0; i < regs; ++i) {
            const RowCol e = a_entry(lane, i);
            a_[i] = a(e.row, e.col);
            q_[i] = i == 0 && !(lane & N) ? 1.0 : 0.0;
        }
    }

    /// Runs the sweeps, A = Q A' Q^T; pairs whose cosine is at most threshold are not rotated.
    __device__ __forceinline__ void solve(double threshold = DBL_EPSILON) {
        warp_jacobi_detail::diagonalize<N, Sweeps>(a_, q_, threshold);
    }

    /// Calls store(i, j, Q(i, j)) for every entry, once per group, after solve().
    template<class Store>
    __device__ __forceinline__ void store_q(Store&& store) const {
        const int lane = threadIdx.x % 32;
        #pragma unroll
        for (int i = 0; i < regs; ++i) {
            const RowCol e = q_entry(lane, i);
            store(e.row, e.col, q_[i]);
        }
    }

    /// Calls store(i, j, A'(i, j)) for every entry, once per group, after solve().
    template<class Store>
    __device__ __forceinline__ void store_a(Store&& store) const {
        const int lane = threadIdx.x % 32;
        #pragma unroll
        for (int i = 0; i < regs; ++i) {
            const RowCol e = solved_a_entry(lane, i);
            store(e.row, e.col, a_[i]);
        }
    }

private:
    double a_[regs], q_[regs];
};

} // namespace jacobi::internal
