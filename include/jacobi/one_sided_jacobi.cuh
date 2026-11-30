/*! \file
    \brief one_sided_jacobi: the one-sided block Jacobi SVD of a square matrix.
*/

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <jacobi/internal/check.cuh>
#include <jacobi/internal/cuda_graph_driver.cuh>
#include <jacobi/internal/workspace.cuh>
#include <schedule/planner.hpp>

namespace jacobi {

/// The column pair orderings of a sweep.
using Ordering = jacobi_schedule::Ordering;

/// The options of one_sided_jacobi; size its workspace with the same ones.
struct Options {
    int max_sweeps = 100;                  ///< before the solver gives up and returns -1
    Ordering ordering = Ordering::affine;  ///< the column pair ordering of a sweep
    bool sort_panels = false;              ///< each panel's columns by non-increasing norm (for block round robin)
    int panel_width = 0;                   ///< 64 or 128; 0 takes policy::panel_width(n)
    cudaStream_t stream = nullptr;         ///< the stream the solver runs on
    int split_k = 0;                       ///< expert: K1's split-K; 0 takes the policy's
};

namespace internal {

/// Returns the panel width at n under options.
inline int panel_width(int n, Options const& options) {
    int const width = options.panel_width != 0 ? options.panel_width : policy::panel_width(n);
    if (width != 64 && width != 128) throw std::invalid_argument("one_sided_jacobi: panel width must be 64 or 128");
    return width;
}

/// one_sided_jacobi at a panel width.
template<int Width, int InnerSweeps, int LineSweeps>
int solve(double* iterate, int iterate_ld, int n, double* left_vectors, int left_vectors_ld,
          double* singular_values, double* right_vectors, int right_vectors_ld, void* workspace,
          Options const& options) {
    using Driver = CudaGraphDriver<Width, InnerSweeps, LineSweeps>;
    int const max_sweeps = options.max_sweeps, split_k = options.split_k;
    Ordering const ordering = options.ordering;
    cudaStream_t const stream = options.stream;
    if (iterate == nullptr || left_vectors == nullptr ||
        singular_values == nullptr || right_vectors == nullptr ||
        workspace == nullptr || n <= Width || iterate_ld < n || left_vectors_ld < n ||
        right_vectors_ld < n || iterate_ld % 2 != 0 || right_vectors_ld % 2 != 0 || max_sweeps < 1) {
        throw std::invalid_argument("one_sided_jacobi: invalid argument");
    }

    auto const plan =
        jacobi_schedule::make_plan<std::uint32_t(Width)>(std::uint32_t(n), ordering);
    auto const schedule = jacobi_schedule::materialize(plan);
    int const resolved_split_k =
        resolve_split_k<Width>(n, ordering, split_k);
    Driver driver{
        iterate, iterate_ld, left_vectors, left_vectors_ld, singular_values,
        right_vectors, right_vectors_ld,
        n, schedule.stage_offsets, resolved_split_k, max_sweeps, {}, options.sort_panels};
    std::size_t const workspace_bytes = OneSidedJacobiWorkspace::carve<Width>(
        workspace, n, schedule_shape<Width>(n, ordering), resolved_split_k, &driver.ws);

    auto overlaps = [](void const* a, std::size_t a_bytes,
                       void const* b, std::size_t b_bytes) {
        auto const a_begin = reinterpret_cast<std::uintptr_t>(a);
        auto const b_begin = reinterpret_cast<std::uintptr_t>(b);
        return a_begin < b_begin + b_bytes && b_begin < a_begin + a_bytes;
    };
    auto matrix_bytes = [n](int ld) {
        return (std::size_t(n - 1) * std::size_t(ld) + std::size_t(n)) *
               sizeof(double);
    };
    void const* buffers[] = {
        iterate, left_vectors, singular_values, right_vectors, workspace};
    std::size_t const sizes[] = {
        matrix_bytes(iterate_ld), matrix_bytes(left_vectors_ld),
        std::size_t(n) * sizeof(double), matrix_bytes(right_vectors_ld),
        workspace_bytes};
    for (int i = 0; i < 5; ++i) {
        for (int j = i + 1; j < 5; ++j) {
            if (overlaps(buffers[i], sizes[i], buffers[j], sizes[j])) {
                throw std::invalid_argument(
                    "one_sided_jacobi: buffers must not overlap");
            }
        }
    }

    // On the solver's stream, which, if non-blocking, would not wait for a pageable cudaMemcpy.
    JACOBI_CHECK(cudaMemcpyAsync(
        driver.ws.columns, schedule.column_indices.data(),
        schedule.column_indices.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
    JACOBI_CHECK(cudaMemcpyAsync(
        driver.ws.panel_offsets, schedule.panel_offsets.data(),
        schedule.panel_offsets.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));

    cudaGraph_t graph = driver.build_graph();
    cudaGraphExec_t exec = nullptr;
    auto status = cudaGraphInstantiate(
        &exec, graph, cudaGraphInstantiateFlagUseNodePriority);
    cudaGraphDestroy(graph);
    JACOBI_CHECK(status);

    status = cudaGraphLaunch(exec, stream);
    if (status == cudaSuccess) {
        status = cudaStreamSynchronize(stream);
    }
    cudaGraphExecDestroy(exec);
    JACOBI_CHECK(status);

    int sweeps = 0;
    int converged = 0;
    JACOBI_CHECK(cudaMemcpy(
        &sweeps, driver.ws.sweeps, sizeof(int), cudaMemcpyDeviceToHost));
    JACOBI_CHECK(cudaMemcpy(
        &converged, driver.ws.converged, sizeof(int), cudaMemcpyDeviceToHost));
    return converged ? sweeps : -1;
}

/// one_sided_jacobi_workspace_bytes at a panel width.
template<int Width>
std::size_t workspace_bytes(int n, Options const& options) {
    return OneSidedJacobiWorkspace::carve<Width>(
        nullptr, n, schedule_shape<Width>(n, options.ordering),
        resolve_split_k<Width>(n, options.ordering, options.split_k));
}

} // namespace internal

/// Computes A = U diag(sigma) V^T for A in iterate, which ends as U diag(sigma); returns the sweeps, or -1.
/// sigma is in the order of the columns, not sorted; U has a zero column for a zero singular value.
/// Needs column-major, 16-byte aligned, non-overlapping buffers; iterate and right_vectors of even leading dimension.
/// InnerSweeps, LineSweeps: the sweeps of each panel's eigensolver and of its line solves.
template<int InnerSweeps = 1, int LineSweeps = 1>
int one_sided_jacobi(double* iterate, int iterate_ld, int n, double* left_vectors, int left_vectors_ld,
                     double* singular_values, double* right_vectors, int right_vectors_ld, void* workspace,
                     Options const& options = {}) {
    if (internal::panel_width(n, options) == 128)
        return internal::solve<128, InnerSweeps, LineSweeps>(iterate, iterate_ld, n, left_vectors, left_vectors_ld,
                                                            singular_values, right_vectors, right_vectors_ld,
                                                            workspace, options);
    return internal::solve<64, InnerSweeps, LineSweeps>(iterate, iterate_ld, n, left_vectors, left_vectors_ld,
                                                       singular_values, right_vectors, right_vectors_ld, workspace,
                                                       options);
}

/// Returns the device bytes one_sided_jacobi(..., options) needs for its workspace at n.
inline std::size_t one_sided_jacobi_workspace_bytes(int n, Options const& options = {}) {
    return internal::panel_width(n, options) == 128 ? internal::workspace_bytes<128>(n, options)
                                                    : internal::workspace_bytes<64>(n, options);
}

} // namespace jacobi
