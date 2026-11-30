#include <jacobi/gemm/gemm_batched.cuh>
#include <jacobi/max_cosine/syrk_max_cosine.cuh>
#include <jacobi/nrm2/nrm2_batched.cuh>
#include <jacobi/syevj/syevj_batched.cuh>
#include <jacobi/syrk/syrk_batched.cuh>
#include "test_util.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// One stage of the solver, kernel by kernel, each output against the host: K1
// the Gram matrices of the panels, K2 their eigenvectors, K3 the rotated
// panels and the norm partials, K4 the column norms, K5 the largest cosine.

namespace {

using namespace jacobi_test;

constexpr double eps = std::numeric_limits<double>::epsilon();

// Returns gamma_m, the rounding bound of a sum of m terms.
double gamma_bound(int m) { return m * eps / (1 - m * eps); }

// An n x n matrix, leading dimension ld, whose columns are nearly orthogonal
// with distinct norms: DCT-II columns of norm 1 + c / n plus noise of 1e-3, so
// that one sweep of K2 nearly diagonalizes every Gram matrix, as late in a
// solve. The padding row of odd n holds NaN: a kernel that reads it spoils its
// results.
std::vector<double> test_matrix(int n, int ld, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> noise(-1e-3, 1e-3);
    double const pi = std::acos(-1.0);
    std::vector<double> a(std::size_t(ld) * n, std::numeric_limits<double>::quiet_NaN());
    for (int c = 0; c < n; ++c) {
        double const scale = (1.0 + double(c) / n) * std::sqrt((c == 0 ? 1.0 : 2.0) / n);
        for (int r = 0; r < n; ++r)
            a[std::size_t(c) * ld + r] = scale * std::cos(pi * (2 * r + 1) * c / (2.0 * n)) + noise(rng) / std::sqrt(n);
    }
    return a;
}

// Returns x_i^T x_j over the first n entries, in long double.
long double dot(double const* x, double const* y, int n) {
    long double sum = 0;
    for (int r = 0; r < n; ++r) sum += (long double)x[r] * y[r];
    return sum;
}

template<int Width>
void check_stage(int n) {
    using Packed = jacobi::PackedGram<Width>;
    constexpr int split_k = 3;  // uneven over the row tiles of small n
    std::mt19937_64 rng(std::uint64_t(n) * Width);
    int const ld = n + n % 2, tiles = (n + 31) / 32;

    // The stage: a random permutation of the columns, in panels of Width, the last one partial.
    std::vector<std::uint16_t> columns(n);
    std::iota(columns.begin(), columns.end(), std::uint16_t(0));
    std::shuffle(columns.begin(), columns.end(), rng);
    std::vector<std::uint32_t> offsets;
    for (int first = 0; first < n; first += Width) offsets.push_back(std::uint32_t(first));
    offsets.push_back(std::uint32_t(n));
    int const panels = int(offsets.size()) - 1;

    std::vector<double> const a = test_matrix(n, ld, rng);
    std::vector<double> v(std::size_t(ld) * n, std::numeric_limits<double>::quiet_NaN());
    for (int c = 0; c < n; ++c)
        for (int r = 0; r < n; ++r) v[std::size_t(c) * ld + r] = r == c;

    DeviceBuffer<double> d_a(a.size()), d_v(v.size()), d_gram(std::size_t(panels) * split_k * Packed::elems),
        d_q(std::size_t(panels) * Width * Width), d_partials(std::size_t(tiles) * n), d_norms(n);
    DeviceBuffer<std::uint16_t> d_columns(columns.size());
    DeviceBuffer<std::uint32_t> d_offsets(offsets.size());
    DeviceBuffer<unsigned long long> d_cosine(1);
    d_a.upload(a);
    d_v.upload(v);
    d_columns.upload(columns);
    d_offsets.upload(offsets);

    CUDA_CHECK(jacobi::SyrkBatched<Width>::launch(
        {d_a.get(), ld, d_columns.get(), d_offsets.get(), n, panels, split_k, d_gram.get()}, nullptr));
    CUDA_CHECK(jacobi::SyevjBatched<Width>::launch(d_gram.get(), split_k, d_q.get(), panels));
    jacobi::GemmBatchedArgs const gemm{d_a.get(), d_v.get(), d_q.get(), d_columns.get(), d_offsets.get(),
                                       panels, n, ld, ld, std::int64_t(Width) * Width};
    CUDA_CHECK(jacobi::GemmBatchedWithNorms<Width>::launch(gemm, {d_partials.get(), tiles}));
    CUDA_CHECK(jacobi::Nrm2Batched<>::launch({d_partials.get(), d_norms.get(), n, tiles, tiles}));
    CUDA_CHECK(jacobi::SyrkMaxCosine::launch({d_a.get(), d_norms.get(), ld, n, n, d_cosine.get()}));
    CUDA_CHECK(cudaDeviceSynchronize());

    auto const gram = d_gram.download(), q = d_q.download(), a_out = d_a.download(), v_out = d_v.download(),
               norms = d_norms.download();
    double off_before = 0, off_after = 0, orthogonality = 0;
    for (int b = 0; b < panels; ++b) {
        int const count = int(offsets[b + 1] - offsets[b]);
        std::uint16_t const* const cols = columns.data() + offsets[b];
        double const* const q_b = q.data() + std::size_t(b) * Width * Width;
        auto const in = [&](int i) { return a.data() + std::size_t(cols[i]) * ld; };

        // K1: the sum of the partials is X_b^T X_b, with zero rows and columns in the empty lanes.
        std::vector<double> g(std::size_t(Width) * Width);
        for (int j = 0; j < Width; ++j)
            for (int i = 0; i < Width; ++i) {
                double sum = 0;
                for (int s = 0; s < split_k; ++s)
                    sum += gram[(std::size_t(b) * split_k + s) * Packed::elems + Packed::offset(i, j)];
                g[std::size_t(j) * Width + i] = sum;
                if (i >= count || j >= count) {
                    require(sum == 0, "K1: an empty lane of the Gram matrix is not zero");
                    continue;
                }
                double const bound =
                    gamma_bound(n + split_k) * std::sqrt(double(dot(in(i), in(i), n) * dot(in(j), in(j), n)));
                require(std::fabs(sum - double(dot(in(i), in(j), n))) <= bound, "K1: a Gram entry is wrong");
            }

        // K2: Q_b is orthogonal, the identity on the empty lanes, and reduces the off-diagonal part of G_b.
        std::vector<long double> gq(std::size_t(Width) * Width);
        for (int j = 0; j < Width; ++j)
            for (int l = 0; l < Width; ++l)
                for (int k = 0; k < Width; ++k)
                    gq[std::size_t(j) * Width + k] +=
                        (long double)g[std::size_t(l) * Width + k] * q_b[std::size_t(j) * Width + l];
        for (int j = 0; j < Width; ++j)
            for (int i = 0; i < Width; ++i) {
                long double qtq = 0, qtgq = 0;
                for (int k = 0; k < Width; ++k) {
                    qtq += (long double)q_b[std::size_t(i) * Width + k] * q_b[std::size_t(j) * Width + k];
                    qtgq += q_b[std::size_t(i) * Width + k] * gq[std::size_t(j) * Width + k];
                }
                orthogonality = std::max(orthogonality, std::fabs(double(qtq) - (i == j)));
                if (i != j) {
                    off_before += g[std::size_t(j) * Width + i] * g[std::size_t(j) * Width + i];
                    off_after += double(qtgq * qtgq);
                }
                if (i >= count || j >= count)
                    require(q_b[std::size_t(j) * Width + i] == (i == j), "K2: Q is not the identity on an empty lane");
            }

        // K3: A_b <- A_b Q_b, and V = I becomes Q_b on the panel's rows and columns exactly.
        for (int j = 0; j < count; ++j) {
            double const* const out = a_out.data() + std::size_t(cols[j]) * ld;
            for (int r = 0; r < n; ++r) {
                long double sum = 0, bound = 0;
                for (int k = 0; k < count; ++k) {
                    sum += (long double)in(k)[r] * q_b[std::size_t(j) * Width + k];
                    bound += std::fabs((long double)in(k)[r] * q_b[std::size_t(j) * Width + k]);
                }
                require(std::fabs(out[r] - double(sum)) <= gamma_bound(Width) * double(bound), "K3: A Q is wrong");
            }
            for (int k = 0; k < count; ++k)
                require(v_out[std::size_t(cols[j]) * ld + cols[k]] == q_b[std::size_t(j) * Width + k],
                        "K3: V Q is wrong");
        }
    }
    off_before = std::sqrt(off_before);
    off_after = std::sqrt(off_after);
    // On the H200, |Q^T Q - I| is 2e-15 to 3e-15 and one sweep divides off(G) by 200 to 300.
    require(orthogonality <= 1e-14, "K2: |Q^T Q - I| = " + std::to_string(orthogonality));
    require(off_after <= 5e-2 * off_before,
            "K2: one sweep took off(G) only from " + std::to_string(off_before) + " to " + std::to_string(off_after));

    // K3 must neither read nor write the padding row; K4 and K5 against the host on the rotated A.
    if (n % 2 != 0)
        for (int c = 0; c < n; ++c)
            require(std::isnan(a_out[std::size_t(c) * ld + n]) && std::isnan(v_out[std::size_t(c) * ld + n]),
                    "K3 wrote to the padding row");
    std::vector<long double> norm(n);
    for (int c = 0; c < n; ++c) {
        norm[c] = std::sqrt(dot(&a_out[std::size_t(c) * ld], &a_out[std::size_t(c) * ld], n));
        require(std::fabs(norms[c] - double(norm[c])) <= gamma_bound(n) * double(norm[c]),
                "K4: a column norm is wrong");
    }
    long double cosine = 0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i) {
            long double const c =
                dot(&a_out[std::size_t(i) * ld], &a_out[std::size_t(j) * ld], n) / (norm[i] * norm[j]);
            cosine = std::max(cosine, c < 0 ? -c : c);
        }
    double device_cosine = 0;
    unsigned long long const bits = d_cosine.download_one();
    std::memcpy(&device_cosine, &bits, sizeof device_cosine);
    require(std::fabs(device_cosine - double(cosine)) <= 4 * gamma_bound(n), "K5: the largest cosine is wrong");

    std::cout << "stage OK: K=" << Width << " n=" << n << "  |Q^T Q - I| = " << orthogonality
              << "  off(G) " << off_before << " -> " << off_after << "  max cosine " << device_cosine << '\n';
}

} // namespace

int main() {
    try {
        if (int status = require_compute_capability(9, 0)) return status;
        // Odd n: a padding row and a panel of one column.
        check_stage<64>(129);
        check_stage<64>(512);
        check_stage<128>(257);
        check_stage<128>(512);
        return 0;
    } catch (std::exception const& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
