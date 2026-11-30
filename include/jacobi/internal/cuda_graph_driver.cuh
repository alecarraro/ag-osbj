/*! \file
    \brief CudaGraphDriver: the solver's sweeps as one CUDA graph.
*/

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <jacobi/nrm2/nrm2_batched.cuh>
#include <jacobi/max_cosine/syrk_max_cosine.cuh>
#include <jacobi/internal/check.cuh>
#include <jacobi/internal/cuda12_compat.cuh>
#include <jacobi/internal/launch.cuh>
#include <jacobi/gemm/gemm_batched.cuh>
#include <jacobi/syevj/syevj_batched.cuh>
#include <jacobi/syrk/syrk_batched.cuh>
#include <jacobi/internal/common.cuh>
#include <jacobi/internal/workspace.cuh>

namespace jacobi::internal {

/// The grid of the elementwise kernels below.
inline constexpr unsigned elementwise_ctas = 256, elementwise_threads = 256;

/// Calls f(row, col) for every entry of an n x n matrix, in one grid-stride pass.
template<class F>
__device__ __forceinline__ void for_each_entry(int n, F&& f) {
    std::size_t const count = std::size_t(n) * n;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += std::size_t(gridDim.x) * blockDim.x) {
        f(i % n, i / n);
    }
}

/// Sets V = I and resets the sweep counter and the convergence flag.
static __global__ void initialize(
    double* right_vectors, std::int64_t right_vectors_ld, int n,
    int* sweeps, int* converged) {
    for_each_entry(n, [&](std::size_t row, std::size_t col) {
        right_vectors[col * right_vectors_ld + row] = row == col ? 1.0 : 0.0;
    });
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *sweeps = 0;
        *converged = 0;
    }
}

/// Counts the sweep, and continues the loop unless it converged or reached max_sweeps.
static __global__ void decide(
    cudaGraphConditionalHandle loop, unsigned long long const* off_max_bits,
    double tolerance, int max_sweeps, int* sweeps, int* converged) {
    int const done = *sweeps + 1;
    // The largest cosine below tolerance; NaN never converges.
    bool const ok = __longlong_as_double(static_cast<long long>(*off_max_bits)) < tolerance;
    *sweeps = done;
    *converged = ok ? 1 : 0;
    cudaGraphSetConditional(
        loop, (!ok && done < max_sweeps) ? 1u : 0u);
}

/// U = iterate diag(sigma)^-1, with a zero column of U for a zero singular value.
static __global__ void form_left_vectors_kernel(
    double const* iterate, std::int64_t iterate_ld,
    double* left_vectors, std::int64_t left_vectors_ld,
    double const* singular_values, int n) {
    for_each_entry(n, [&](std::size_t row, std::size_t col) {
        double const sigma = singular_values[col];
        left_vectors[col * left_vectors_ld + row] =
            sigma == 0.0 ? 0.0 : iterate[col * iterate_ld + row] / sigma;
    });
}

/// scale[j] = 1 / ||v_j||, one warp per column.
static __global__ void inverse_column_norms(double const* v, std::int64_t ld, double* scale, int n) {
    namespace cg = cooperative_groups;
    auto const warp = cg::tiled_partition<cutlass::NumThreadsPerWarp>(cg::this_thread_block());
    int const warps = int(blockDim.x) / cutlass::NumThreadsPerWarp;
    for (int j = int(blockIdx.x) * warps + int(threadIdx.x) / cutlass::NumThreadsPerWarp; j < n;
         j += int(gridDim.x) * warps) {
        double const* column = v + std::size_t(j) * ld;
        double sum = 0.0;
        for (int i = int(warp.thread_rank()); i < n; i += cutlass::NumThreadsPerWarp)
            sum = fma(column[i], column[i], sum);
        sum = cg::reduce(warp, sum, cg::plus<double>());
        // Correctly rounded, not rsqrt: a unit column keeps scale 1, so V = I stays I.
        if (warp.thread_rank() == 0) scale[j] = 1.0 / sqrt(sum);
    }
}

/// m_j *= scale[j].
static __global__ void scale_columns_in_place(double* v, std::int64_t ld, double const* scale, int n) {
    for_each_entry(n, [&](std::size_t row, std::size_t col) { v[col * ld + row] *= scale[col]; });
}

/// sigma_j *= scale[j].
static __global__ void scale_singular_values(double* singular_values, double const* scale, int n) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x)
        singular_values[j] *= scale[j];
}

/// The streams and events of a capture, released on destruction.
struct CaptureResources {
    cudaStream_t main = nullptr;
    cudaStream_t high = nullptr;
    cudaEvent_t fork = nullptr;
    cudaEvent_t join = nullptr;

    explicit CaptureResources(int high_priority) {
        JACOBI_CHECK(
            cudaStreamCreateWithFlags(&main, cudaStreamNonBlocking));
        JACOBI_CHECK(cudaStreamCreateWithPriority(
            &high, cudaStreamNonBlocking, high_priority));
        for (auto* event : {&fork, &join}) {
            JACOBI_CHECK(
                cudaEventCreateWithFlags(event, cudaEventDisableTiming));
        }
    }

    ~CaptureResources() {
        for (auto event : {fork, join}) {
            if (event) {
                cudaEventDestroy(event);
            }
        }
        if (high) {
            cudaStreamDestroy(high);
        }
        if (main) {
            cudaStreamDestroy(main);
        }
    }

    CaptureResources(CaptureResources const&) = delete;
    CaptureResources& operator=(CaptureResources const&) = delete;
};

/// The solver's sweeps for one problem, as a CUDA graph.
template<int Width, int InnerSweeps, int LineSweeps>
struct CudaGraphDriver {
    using Syrk = SyrkBatched<Width>;
    using Syevj = SyevjBatched<Width, InnerSweeps, LineSweeps>;
    using Gemm = GemmBatched<Width>;
    using GemmWithNorms = GemmBatchedWithNorms<Width>;
    using Nrm2 = Nrm2Batched<>;

    double* iterate;
    std::int64_t iterate_ld;
    double* left_vectors;
    std::int64_t left_vectors_ld;
    double* singular_values;
    double* right_vectors;
    std::int64_t right_vectors_ld;
    int n;
    std::vector<std::uint64_t> stage_offsets;  ///< the panels of stage s: stage_offsets[s] .. stage_offsets[s + 1] - 1
    int split_k;
    int max_sweeps;
    OneSidedJacobiWorkspace ws;
    bool sort_panels = false;  ///< K2 sorts each panel's columns by norm

    /// Returns the number of stages.
    int stages() const { return int(stage_offsets.size()) - 1; }

    /// Returns the panels of a stage.
    int panels(int stage) const { return int(stage_offsets[stage + 1] - stage_offsets[stage]); }

    /// Returns the rows of the norm partials, one per K3 row tile.
    int norm_partial_rows() const {
        return ceil_div(n, Gemm::rows);
    }

    /// Returns the stride of the panel scratch.
    std::int64_t panel_stride() const {
        return std::int64_t(internal::panel_scratch_stride<Width>(split_k));
    }

    /// Enqueues K1, K2 and K3 for a stage; K3 waits for before_k3 if given.
    void enqueue_stage(
        int stage, bool emit_norms, cudaStream_t stream,
        cudaEvent_t before_k3 = nullptr) const {
        std::uint32_t const* panel_offsets = ws.panel_offsets + stage_offsets[stage];
        int const stage_panels = panels(stage);
        SyrkBatchedArgs syrk_args{
            iterate, iterate_ld, ws.columns, panel_offsets, n,
            stage_panels, split_k, ws.panel_scratch, panel_stride()};
        JACOBI_CHECK(Syrk::launch(syrk_args, stream));
        JACOBI_CHECK(Syevj::launch_in_place(
            ws.panel_scratch, split_k, panel_stride(), stage_panels, stream, rotation_threshold(n), sort_panels));
        if (before_k3 != nullptr) {
            JACOBI_CHECK(
                cudaStreamWaitEvent(stream, before_k3, 0));
        }

        GemmBatchedArgs gemm_args{
            iterate, right_vectors, ws.panel_scratch, ws.columns, panel_offsets, stage_panels, n,
            iterate_ld, right_vectors_ld, panel_stride()};
        if (emit_norms) {
            ColumnNormPartials partials{
                ws.singular_value_partials, norm_partial_rows()};
            JACOBI_CHECK(
                GemmWithNorms::launch(
                    gemm_args, partials, stream));
        } else {
            JACOBI_CHECK(
                Gemm::launch(gemm_args, stream));
        }
    }

    /// Appends the kernel nodes the stream's capture now depends on to out.
    static void collect_captured_kernels(
        cudaStream_t stream, std::vector<cudaGraphNode_t>& out) {
        cudaStreamCaptureStatus status;
        cudaGraphNode_t const* dependencies = nullptr;
        std::size_t count = 0;
        JACOBI_CHECK(cuda12_compat::stream_get_capture_info(
            stream, &status, nullptr, nullptr, &dependencies,
            nullptr, &count));
        for (std::size_t i = 0; i < count; ++i) {
            cudaGraphNodeType type;
            JACOBI_CHECK(
                cudaGraphNodeGetType(dependencies[i], &type));
            if (type == cudaGraphNodeTypeKernel) {
                out.push_back(dependencies[i]);
            }
        }
    }

    /// Returns the solver's graph; with body_out, also the loop's body.
    cudaGraph_t build_graph(cudaGraph_t* body_out = nullptr) const {
        if (stages() < 2) {
            throw std::invalid_argument(
                "one_sided_jacobi: the schedule needs at least 2 stages");
        }
        int least = 0;
        int greatest = 0;
        JACOBI_CHECK(
            cudaDeviceGetStreamPriorityRange(&least, &greatest));

        CaptureResources resources(greatest);
        cudaStream_t const main = resources.main;
        cudaStream_t const high = resources.high;
        auto const mode = cudaStreamCaptureModeThreadLocal;

        cudaGraph_t graph = nullptr;
        JACOBI_CHECK(cudaStreamBeginCapture(main, mode));
        LaunchParams const elementwise{dim3(elementwise_ctas), dim3(elementwise_threads)};
        JACOBI_CHECK(launch_kernel(initialize, elementwise, main,
                                   right_vectors, right_vectors_ld, n, ws.sweeps, ws.converged));
        enqueue_stage(0, false, main);

        // The sweep loop: a WHILE node, whose body is captured next.
        cudaStreamCaptureStatus status;
        cudaGraph_t capturing = nullptr;
        cudaGraphNode_t const* dependencies = nullptr;
        std::size_t dependency_count = 0;
        JACOBI_CHECK(cuda12_compat::stream_get_capture_info(
            main, &status, nullptr, &capturing, &dependencies,
            nullptr, &dependency_count));
        cudaGraphConditionalHandle loop_handle;
        JACOBI_CHECK(cudaGraphConditionalHandleCreate(
            &loop_handle, capturing, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = loop_handle;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        cudaGraphNode_t loop_node = nullptr;
        JACOBI_CHECK(cuda12_compat::graph_add_node(
            &loop_node, capturing, dependencies, nullptr,
            dependency_count, &params));
        cudaGraph_t body = params.conditional.phGraph_out[0];
        JACOBI_CHECK(cuda12_compat::stream_update_capture_dependencies(
            main, &loop_node, nullptr, 1,
            cudaStreamSetCaptureDependencies));
        JACOBI_CHECK(cudaStreamEndCapture(main, &graph));

        std::vector<cudaGraphNode_t> high_priority;
        JACOBI_CHECK(cudaStreamBeginCaptureToGraph(
            main, body, nullptr, nullptr, 0, mode));
        for (int stage = 1; stage < stages() - 1; ++stage) {
            enqueue_stage(stage, false, main);
        }
        enqueue_stage(stages() - 1, true, main);

        JACOBI_CHECK(cudaEventRecord(resources.fork, main));
        JACOBI_CHECK(
            cudaStreamWaitEvent(high, resources.fork, 0));

        Nrm2BatchedArgs norm_args{
            ws.singular_value_partials, singular_values, n,
            norm_partial_rows(),
            norm_partial_rows()};
        JACOBI_CHECK(Nrm2::launch(norm_args, high));
        collect_captured_kernels(high, high_priority);

        SyrkMaxCosineArgs max_cosine_args{
            iterate, singular_values, iterate_ld, n, n, ws.off_max_bits};
        JACOBI_CHECK(
            SyrkMaxCosine::launch(max_cosine_args, high));
        collect_captured_kernels(high, high_priority);

        JACOBI_CHECK(launch_kernel(decide, {dim3(1), dim3(1)}, high,
                                   loop_handle, ws.off_max_bits, orthogonality_tolerance(n),
                                   max_sweeps, ws.sweeps, ws.converged));
        collect_captured_kernels(high, high_priority);
        JACOBI_CHECK(cudaEventRecord(resources.join, high));

        // Stage 0 of the next sweep: K1 and K2 overlap the residual, K3 waits for it.
        enqueue_stage(0, true, main, resources.join);
        cudaGraph_t captured_body = nullptr;
        JACOBI_CHECK(
            cudaStreamEndCapture(main, &captured_body));

        // After the loop: sigma, then V, the iterate and sigma scaled by 1 / ||v_j||, then U.
        JACOBI_CHECK(cudaStreamBeginCaptureToGraph(
            main, graph, &loop_node, nullptr, 1, mode));
        JACOBI_CHECK(Nrm2::launch(norm_args, main));
        JACOBI_CHECK(launch_kernel(inverse_column_norms, elementwise, main,
                                   right_vectors, right_vectors_ld, ws.column_scale, n));
        JACOBI_CHECK(launch_kernel(scale_columns_in_place, elementwise, main,
                                   right_vectors, right_vectors_ld, ws.column_scale, n));
        JACOBI_CHECK(launch_kernel(scale_columns_in_place, elementwise, main,
                                   iterate, iterate_ld, ws.column_scale, n));
        JACOBI_CHECK(launch_kernel(scale_singular_values, elementwise, main,
                                   singular_values, ws.column_scale, n));
        JACOBI_CHECK(launch_kernel(form_left_vectors_kernel, elementwise, main,
                                   iterate, iterate_ld, left_vectors, left_vectors_ld,
                                   singular_values, n));
        cudaGraph_t captured_tail = nullptr;
        JACOBI_CHECK(
            cudaStreamEndCapture(main, &captured_tail));

        cudaLaunchAttributeValue priority{};
        priority.priority = greatest;
        for (auto node : high_priority) {
            JACOBI_CHECK(cudaGraphKernelNodeSetAttribute(
                node, cudaLaunchAttributePriority, &priority));
        }

        if (body_out != nullptr) {
            *body_out = body;
        }
        return graph;
    }
};

} // namespace jacobi::internal
