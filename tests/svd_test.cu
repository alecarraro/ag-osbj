#include <jacobi/one_sided_jacobi.cuh>
#include "test_util.cuh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

// The SVD at both panel widths: of a matrix with orthogonal columns, which the
// solver must return at its first check; of a matrix with known singular
// values, which it must find to working accuracy; of a random matrix, whose
// factors must be orthogonal and reproduce it; and of matrices with zero
// columns, whose cosines are 0, not 0 / 0.

namespace {

using namespace jacobi_test;

constexpr double eps = std::numeric_limits<double>::epsilon();

// The solver's output, n x n column-major (leading dimension n), and its sweeps (-1: no convergence).
struct Svd {
    int sweeps;
    std::vector<double> u, sigma, v;
};

// Solves A at panel width `width`. The iterate and V have the leading dimension n rounded up to even, and their
// padding row of odd n holds NaN: a kernel that reads it spoils the result.
Svd svd(std::vector<double> const& a, int n, int width) {
    jacobi::Options options;
    options.panel_width = width;
    int const ld = n + n % 2;
    DeviceBuffer<double> iterate(std::size_t(ld) * n), u(std::size_t(n) * n), sigma(n), v(std::size_t(ld) * n);
    DeviceBuffer<unsigned char> workspace(jacobi::one_sided_jacobi_workspace_bytes(n, options));
    CUDA_CHECK(cudaMemset(iterate.get(), 0xff, std::size_t(ld) * n * sizeof(double)));
    CUDA_CHECK(cudaMemset(v.get(), 0xff, std::size_t(ld) * n * sizeof(double)));
    CUDA_CHECK(cudaMemcpy2D(iterate.get(), ld * sizeof(double), a.data(), n * sizeof(double), n * sizeof(double),
                            n, cudaMemcpyHostToDevice));
    int const sweeps = jacobi::one_sided_jacobi(iterate.get(), ld, n, u.get(), n, sigma.get(), v.get(), ld,
                                                workspace.get(), options);
    Svd result{sweeps, u.download(), sigma.download(), std::vector<double>(std::size_t(n) * n)};
    CUDA_CHECK(cudaMemcpy2D(result.v.data(), n * sizeof(double), v.get(), ld * sizeof(double), n * sizeof(double),
                            n, cudaMemcpyDeviceToHost));
    return result;
}

// Returns max |X^T X - I| over the n columns of X.
double orthogonality(std::vector<double> const& x, int n) {
    double worst = 0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i <= j; ++i) {
            long double sum = 0;
            for (int r = 0; r < n; ++r) sum += (long double)x[std::size_t(i) * n + r] * x[std::size_t(j) * n + r];
            worst = std::max(worst, std::fabs(double(sum) - (i == j)));
        }
    return worst;
}

// Sylvester-Hadamard columns scaled by 1 + c mod 5 (n a power of two): exactly orthogonal, so every rotation is
// skipped, the first check stops the solver, V is the identity, and U and sigma are exact to rounding.
void check_orthogonal(int n, int width) {
    std::vector<double> a(std::size_t(n) * n);
    for (int c = 0; c < n; ++c)
        for (int r = 0; r < n; ++r)
            a[std::size_t(c) * n + r] = (std::popcount(unsigned(r & c)) % 2 ? -1.0 : 1.0) * (1 + c % 5);
    Svd const s = svd(a, n, width);
    require(s.sweeps == 1, "orthogonal columns took " + std::to_string(s.sweeps) + " sweeps, not 1");
    for (int c = 0; c < n; ++c) {
        double const norm = std::sqrt(double(n)) * (1 + c % 5);
        require(std::fabs(s.sigma[c] - norm) <= 2 * eps * norm, "a singular value is not the column norm");
        for (int r = 0; r < n; ++r) {
            require(s.v[std::size_t(c) * n + r] == (r == c), "V is not the identity");
            require(std::fabs(s.u[std::size_t(c) * n + r] - a[std::size_t(c) * n + r] / norm) <= 2 * eps,
                    "U is not A / sigma");
        }
    }
    std::cout << "orthogonal OK: K=" << width << " n=" << n << '\n';
}

// A = P diag(sigma) Q^T, P and Q products of four random Householder reflectors and sigma geometric from 1 to 1e-6:
// the singular values to working accuracy, ||A|| n eps.
void check_known_spectrum(int n, int width) {
    std::mt19937_64 rng(std::uint64_t(n) * width);
    std::normal_distribution<double> normal;
    std::vector<double> sigma(n), a(std::size_t(n) * n);
    for (int j = 0; j < n; ++j) a[std::size_t(j) * n + j] = sigma[j] = std::pow(1e-6, double(j) / (n - 1));
    auto const reflector = [&] {
        std::vector<double> w(n);
        double norm = 0;
        for (double& x : w) norm += (x = normal(rng)) * x;
        for (double& x : w) x /= std::sqrt(norm);
        return w;
    };
    for (int k = 0; k < 4; ++k) {
        auto const p = reflector(), q = reflector();
        for (int c = 0; c < n; ++c) {  // A <- (I - 2 p p^T) A
            double d = 0;
            for (int r = 0; r < n; ++r) d += p[r] * a[std::size_t(c) * n + r];
            for (int r = 0; r < n; ++r) a[std::size_t(c) * n + r] -= 2 * d * p[r];
        }
        for (int r = 0; r < n; ++r) {  // A <- A (I - 2 q q^T)
            double d = 0;
            for (int c = 0; c < n; ++c) d += a[std::size_t(c) * n + r] * q[c];
            for (int c = 0; c < n; ++c) a[std::size_t(c) * n + r] -= 2 * d * q[c];
        }
    }
    Svd s = svd(a, n, width);
    require(s.sweeps > 0, "the solver did not converge");
    std::sort(s.sigma.begin(), s.sigma.end(), std::greater<>());
    double error = 0;
    for (int j = 0; j < n; ++j) error = std::max(error, std::fabs(s.sigma[j] - sigma[j]));
    require(error <= n * eps, "the singular values are wrong");
    std::cout << "known spectrum OK: K=" << width << " n=" << n << " sweeps=" << s.sweeps
              << "  max |sigma - exact| = " << error << '\n';
}

// A random matrix: U and V orthogonal, U to the solver's stopping tolerance, and A V = U diag(sigma).
void check_random(int n, int width) {
    std::mt19937_64 rng(std::uint64_t(n) * width + 1);
    std::uniform_real_distribution<double> uniform(-1, 1);
    std::vector<double> a(std::size_t(n) * n);
    for (double& x : a) x = uniform(rng);
    Svd const s = svd(a, n, width);
    require(s.sweeps > 0, "the solver did not converge");
    double const u_error = orthogonality(s.u, n), v_error = orthogonality(s.v, n);
    long double residual = 0, norm = 0;
    for (int j = 0; j < n; ++j)
        for (int r = 0; r < n; ++r) {
            long double av = 0;
            for (int k = 0; k < n; ++k) av += (long double)a[std::size_t(k) * n + r] * s.v[std::size_t(j) * n + k];
            long double const d = av - (long double)s.u[std::size_t(j) * n + r] * s.sigma[j];
            residual += d * d;
            norm += (long double)a[std::size_t(j) * n + r] * a[std::size_t(j) * n + r];
        }
    double const backward = double(std::sqrt(residual / norm));
    require(u_error <= 2 * jacobi::orthogonality_tolerance(n), "U is not orthogonal");
    require(v_error <= 1e-14, "V is not orthogonal");
    require(backward <= 1e-13, "A V is not U diag(sigma)");
    std::cout << "random OK: K=" << width << " n=" << n << " sweeps=" << s.sweeps << "  |U^T U - I| = " << u_error
              << "  |V^T V - I| = " << v_error << "  |A V - U S| / |A| = " << backward << '\n';
}

// A random matrix with two zero columns and a repeated column, which a rotation can make zero. A zero column is
// never rotated: it keeps sigma = 0, a zero column of U and its unit column of V.
void check_zero_columns(int n, int width) {
    std::mt19937_64 rng(std::uint64_t(n) * width + 2);
    std::uniform_real_distribution<double> uniform(-1, 1);
    std::vector<double> a(std::size_t(n) * n);
    for (double& x : a) x = uniform(rng);
    int const zero[] = {0, n / 2};
    for (int c : zero) std::fill_n(a.begin() + std::size_t(c) * n, n, 0.0);
    std::copy_n(a.begin() + n, n, a.begin() + std::size_t(n - 1) * n);  // column n - 1 repeats column 1
    Svd const s = svd(a, n, width);
    require(s.sweeps > 0, "a matrix with zero columns did not converge");
    for (int c : zero)
        for (int r = 0; r < n; ++r) {
            require(s.sigma[c] == 0, "a zero column has a nonzero singular value");
            require(s.u[std::size_t(c) * n + r] == 0, "U is not zero at a zero singular value");
            require(s.v[std::size_t(c) * n + r] == (r == c), "V rotated a zero column");
        }
    double const largest = *std::max_element(s.sigma.begin(), s.sigma.end());
    require(std::count_if(s.sigma.begin(), s.sigma.end(), [&](double x) { return x <= 1e-12 * largest; }) == 3,
            "the rank is not n - 3");
    // U orthogonal on its nonzero columns, V orthogonal, and A V = U diag(sigma).
    double u_error = 0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i <= j; ++i) {
            if (s.sigma[i] == 0 || s.sigma[j] == 0) continue;
            long double sum = 0;
            for (int r = 0; r < n; ++r) sum += (long double)s.u[std::size_t(i) * n + r] * s.u[std::size_t(j) * n + r];
            u_error = std::max(u_error, std::fabs(double(sum) - (i == j)));
        }
    long double residual = 0, norm = 0;
    for (int j = 0; j < n; ++j)
        for (int r = 0; r < n; ++r) {
            long double av = 0;
            for (int k = 0; k < n; ++k) av += (long double)a[std::size_t(k) * n + r] * s.v[std::size_t(j) * n + k];
            long double const d = av - (long double)s.u[std::size_t(j) * n + r] * s.sigma[j];
            residual += d * d;
            norm += (long double)a[std::size_t(j) * n + r] * a[std::size_t(j) * n + r];
        }
    require(u_error <= 2 * jacobi::orthogonality_tolerance(n), "U is not orthogonal");
    require(orthogonality(s.v, n) <= 1e-14, "V is not orthogonal");
    require(double(std::sqrt(residual / norm)) <= 1e-13, "A V is not U diag(sigma)");
    std::cout << "zero columns OK: K=" << width << " n=" << n << " sweeps=" << s.sweeps << '\n';
}

// The zero matrix: every cosine is 0, so the first check stops the solver with sigma = 0, U = 0 and V = I.
void check_zero_matrix(int n, int width) {
    Svd const s = svd(std::vector<double>(std::size_t(n) * n), n, width);
    require(s.sweeps == 1, "the zero matrix took " + std::to_string(s.sweeps) + " sweeps, not 1");
    for (int c = 0; c < n; ++c) {
        require(s.sigma[c] == 0, "a singular value of the zero matrix is not zero");
        for (int r = 0; r < n; ++r) {
            require(s.u[std::size_t(c) * n + r] == 0, "U of the zero matrix is not zero");
            require(s.v[std::size_t(c) * n + r] == (r == c), "V of the zero matrix is not the identity");
        }
    }
    std::cout << "zero matrix OK: K=" << width << " n=" << n << '\n';
}

} // namespace

int main() {
    try {
        if (int status = require_compute_capability(9, 0)) return status;
        // Odd n: a padding row and partial panels.
        for (int width : {64, 128}) {
            check_orthogonal(512, width);
            check_known_spectrum(width == 64 ? 200 : 300, width);
            check_random(width == 64 ? 129 : 257, width);
            check_zero_columns(width == 64 ? 129 : 257, width);
            check_zero_matrix(200, width);
        }
        return 0;
    } catch (std::exception const& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
