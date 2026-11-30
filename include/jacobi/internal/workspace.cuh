/*! \file
    \brief The solver's device workspace, and the schedule shape that sizes it.
*/

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include <jacobi/gemm/gemm_batched.cuh>
#include <jacobi/syrk/syrk_batched.cuh>
#include <jacobi/internal/common.cuh>
#include <jacobi/internal/policy.cuh>
#include <schedule/planner.hpp>

namespace jacobi {

namespace internal {

using jacobi_schedule::Ordering;

/// A schedule's stages and panels, from the plan's nominal panel counts (an upper bound).
struct ScheduleShape {
    int stages = 0;
    std::size_t panels = 0;  ///< over all stages
    int max_panels = 0;      ///< of the largest stage
};

/// Returns the shape of the schedule for n columns, without materializing it.
template<int Width>
ScheduleShape schedule_shape(int n, Ordering ordering = Ordering::affine) {
    auto const plan = jacobi_schedule::make_plan<std::uint32_t(Width)>(std::uint32_t(n), ordering);
    ScheduleShape shape{int(plan.stage_count()), 0, 0};
    for (std::uint64_t s = 0; s < plan.stage_count(); ++s) {
        auto const panels = jacobi_schedule::nominal_panel_count(plan, s);
        shape.panels += panels;
        shape.max_panels = std::max(shape.max_panels, int(panels));
    }
    return shape;
}

/// Returns the scratch per panel: K1's split-K partials, then K2's rotation.
template<int Width>
std::size_t panel_scratch_stride(int split_k) {
    return std::max(
        std::size_t(split_k) * PackedGram<Width>::elems,
        std::size_t(Width) * Width);
}

/// Returns K1's split-K for the solve: `requested` if positive, else the policy's for the largest stage.
template<int Width>
int resolve_split_k(int n, Ordering ordering, int requested = 0) {
    if (requested < 0)
        throw std::invalid_argument("one_sided_jacobi: negative Gram split-K factor");
    if (requested > 0) return requested;
    return policy::syrk_split_k(schedule_shape<Width>(n, ordering).max_panels, policy::device_sm_count());
}

/// The solver's device buffers, carved from the caller's allocation.
struct OneSidedJacobiWorkspace {
    static constexpr std::size_t alignment = 256;  ///< of every buffer

    std::uint16_t* columns = nullptr;              ///< the schedule's column indices, stages x n
    std::uint32_t* panel_offsets = nullptr;        ///< into columns
    double* panel_scratch = nullptr;               ///< per panel of a stage: K1's partials, then K2's rotation
    double* singular_value_partials = nullptr;     ///< K3's column norm partials
    unsigned long long* off_max_bits = nullptr;    ///< max_{i != j} |(U^T U)_ij|, as double bits
    int* sweeps = nullptr;                         ///< sweeps run
    int* converged = nullptr;                      ///< whether the last sweep converged
    double* column_scale = nullptr;                ///< 1 / ||v_j|| of the final V

    /// Returns the workspace's size at n; with base, also its buffers in *out.
    template<int Width>
    static std::size_t carve(
        void* base, int n, ScheduleShape const& shape, int split_k,
        OneSidedJacobiWorkspace* out = nullptr) {
        std::size_t offset = 0;
        auto take = [&](auto*& pointer, std::size_t count) {
            using T =
                std::remove_pointer_t<std::remove_reference_t<decltype(pointer)>>;
            offset = (offset + alignment - 1) / alignment * alignment;
            if (base != nullptr) {
                pointer = reinterpret_cast<T*>(
                    static_cast<unsigned char*>(base) + offset);
            }
            offset += count * sizeof(T);
        };

        OneSidedJacobiWorkspace ws;
        std::size_t const nn = std::size_t(n);
        take(ws.columns, std::size_t(shape.stages) * nn);
        take(ws.panel_offsets, shape.panels + 1);
        take(ws.panel_scratch,
             std::size_t(shape.max_panels) * internal::panel_scratch_stride<Width>(split_k));
        take(ws.singular_value_partials, std::size_t(ceil_div(n, GemmBatched<Width>::rows)) * nn);
        take(ws.off_max_bits, 1);
        take(ws.sweeps, 1);
        take(ws.converged, 1);
        take(ws.column_scale, nn);
        if (out != nullptr) {
            *out = ws;
        }
        return offset;
    }
};

} // namespace internal

} // namespace jacobi
