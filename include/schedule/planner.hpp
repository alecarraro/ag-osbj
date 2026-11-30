/*! \file
    \brief Sweep schedules: make_plan builds the plan of a sweep, materialize its column indices.
*/

#pragma once
#include "weighted_plane.hpp"
#include <algorithm>
#include <bit>
#include <limits>
#include <vector>

namespace jacobi_schedule {

/// The most columns: column indices are 16-bit.
inline constexpr std::uint32_t maximum_n = 65536;
/// A lane without a column in a decoded panel.
inline constexpr std::uint32_t inactive = UINT32_MAX;

/// Returns ceil(n / d).
constexpr std::uint32_t ceil_div(std::uint32_t n, std::uint32_t d) {
    return n / d + (n % d != 0);
}

/// The column ordering of a sweep.
enum class Ordering {
    affine,             ///< the affine constructions (internal::choose)
    block_round_robin,  ///< the classical baseline (circle method)
};

/// Returns the ordering's label in the recorded runs (data/paper).
constexpr const char* name(Ordering ordering) {
    return ordering == Ordering::block_round_robin ? "round_robin" : "optimized";
}

/// One construction of a plan.
struct Node {
    std::uint32_t n = 0;            ///< columns
    std::uint32_t field_order = 0;  ///< the plane's order p; 0 for a round robin
    std::uint32_t groups = 0;       ///< the plane's vertical groups that hold columns
    Completion completion = Completion::round_robin;
    std::uint64_t stages = 0;       ///< stages of this node and its descendants
};

/// The chain of constructions of a sweep: the groups of each recursive
/// completion are scheduled by the next node.
template<std::uint32_t K> struct Plan {
    static_assert(std::has_single_bit(K) && K>=8, "This version supports K=2^k>=8");
    static constexpr std::uint32_t width = K;
    std::array<Node, 16> nodes{};  ///< 16 levels suffice for n <= 65536
    std::size_t size = 0;          ///< nodes in use
    /// Returns the number of columns.
    constexpr std::uint32_t n() const { return nodes[0].n; }
    /// Returns the number of stages of the sweep.
    constexpr std::uint64_t stage_count() const { return nodes[0].stages; }
};

namespace internal {
/// What choose() returns.
struct Choice {
    Node node;
    std::uint32_t child_n = 0;  ///< columns of the child plan; 0 without one
};

/// Returns the construction the selection rule picks for n columns.
template<std::uint32_t K>
constexpr Choice choose(std::uint32_t n) {
    if (n <= K) return {Node{n,0,0,Completion::round_robin,1}};
    const auto q = ceil_div(n,K);
    auto p = next_field(q).order;
    if (n <= K*K) {
        // Order K holds K^2 columns, so the search stops by p = K.
        while (plane_capacity(K,p) < n) p = next_field(p+1).order;
        return {Node{n,p,p,Completion::vertical,p+1}};
    }
    return {Node{n,p,K,Completion::recursive,p+choose<K>(q).node.stages},q};
}

/// Appends the construction for n columns and its descendants to plan.
template<std::uint32_t K>
constexpr void append_plan(Plan<K>& plan, std::uint32_t n) {
    const auto choice = choose<K>(n);
    plan.nodes[plan.size++] = choice.node;
    if (choice.child_n) append_plan(plan, choice.child_n);
}

/// Returns the panels of a stage of the node at level, empty ones included.
template<std::uint32_t K>
constexpr std::uint64_t panels_at(const Plan<K>& plan, std::size_t level, std::uint64_t stage) {
    const auto& node = plan.nodes[level];
    if (node.completion == Completion::round_robin) return ceil_div(node.n, K);
    if (node.completion != Completion::recursive || stage < node.field_order) return node.field_order;
    return node.groups * panels_at(plan, level+1, stage-node.field_order);
}

/// Returns the columns of a panel of a stage of the node at level, one per lane.
template<std::uint32_t K>
std::array<std::uint32_t, K> decode_panel(const Plan<K>& plan, std::size_t level,
                                          std::uint64_t stage, std::uint64_t panel) {
    const auto& node = plan.nodes[level];
    const auto p = node.field_order;
    std::array<std::uint32_t, K> result;
    result.fill(inactive);
    auto set = [&](std::uint32_t lane, std::uint64_t value) {
        result[lane] = value < node.n ? static_cast<std::uint32_t>(value) : inactive;
    };
    // The three-round circle on four blocks is also the inflated order-two
    // plane. Its direct decoder preserves the existing numerical pivot order.
    if (node.completion == Completion::round_robin || (p == 2 && node.completion == Completion::vertical)) {
        const auto count = std::uint64_t(p == 2 ? 2 : ceil_div(node.n,K));
        const auto last = 2*count-1;
        const auto u = panel == 0 ? last : (stage+panel)%last;
        const auto v = panel == 0 ? stage : (stage+last-panel)%last;
        for (std::uint32_t lane = 0; lane < K; ++lane)
            set(lane,(lane < K/2 ? u : v)*(K/2)+lane%(K/2));
        return result;
    }

    const WeightedPlane<K> plane(p,node.completion,node.groups);
    std::uint32_t lane = 0;
    const auto put = [&](std::uint64_t first, std::uint32_t count) {
        for (std::uint32_t j = 0; j < count; ++j) {
            if (lane >= K) throw std::logic_error("Weighted line exceeds panel width");
            set(lane++,first+j);
        }
    };
    if (stage < p || node.completion == Completion::vertical) {
        // A plane stage: the stage is the line's direction, the panel its intercept.
        plane.line(static_cast<std::uint32_t>(stage),static_cast<std::uint32_t>(panel),
                   [&](PointColumns point) { put(point.first,point.count); });
    } else {
        // A recursive stage: the child's panel, in vertical group `group`.
        const auto local = stage-p;
        const auto child_panels = panels_at(plan,level+1,local);
        const auto group = static_cast<std::uint32_t>(panel/child_panels);
        const auto child = decode_panel(plan,level+1,local,panel%child_panels);
        const auto b = K/node.groups;
        for (std::uint32_t i = 0; i < K; ++i) {
            if (child[i] == inactive) continue;
            set(i,std::uint64_t(K)*(child[i]/b)+b*group+child[i]%b);
        }
    }
    return result;
}
} // namespace internal

/// Returns the plan of one sweep over n columns in panels of K columns.
template<std::uint32_t K>
constexpr Plan<K> make_plan(std::int32_t n, Ordering ordering = Ordering::affine) {
    if (n <= 0) throw std::invalid_argument("n must be positive");
    const auto unsigned_n = static_cast<std::uint32_t>(n);
    if (unsigned_n > maximum_n || ceil_div(unsigned_n, K) > maximum_field_order)
        throw std::out_of_range("n exceeds the supported catalogue/index range");
    Plan<K> plan;
    if (ordering == Ordering::block_round_robin)
        plan.nodes[plan.size++] = Node{unsigned_n,0,0,Completion::round_robin,std::uint64_t(2)*ceil_div(unsigned_n,K)-1};
    else
        internal::append_plan(plan, unsigned_n);
    return plan;
}

/// Returns the panels of a stage, empty ones included: an upper bound on the
/// materialized count.
template<std::uint32_t K>
constexpr std::uint64_t nominal_panel_count(const Plan<K>& plan, std::uint64_t stage) {
    if (!plan.size || stage >= plan.stage_count()) throw std::out_of_range("Invalid stage");
    return internal::panels_at(plan, 0, stage);
}

/// A materialized sweep, in compressed-row form: each stage is a permutation of
/// the columns, cut into panels.
struct Schedule {
    std::uint32_t n = 0;                        ///< columns
    std::uint32_t width = 0;                    ///< K
    std::vector<std::uint64_t> stage_offsets;   ///< [stages + 1], the first panel of each stage
    std::vector<std::uint32_t> panel_offsets;   ///< [panels + 1], the first column index of each panel
    std::vector<std::uint16_t> column_indices;  ///< [stages * n], stage-major
    /// Returns the number of stages.
    std::uint64_t stage_count() const { return stage_offsets.empty() ? 0 : stage_offsets.size()-1; }
    /// Returns the number of panels.
    std::uint64_t panel_count() const { return panel_offsets.empty() ? 0 : panel_offsets.size()-1; }
};

/// Returns the schedule of a plan; max_bytes bounds its size.
template<std::uint32_t K>
Schedule materialize(const Plan<K>& plan, std::uint64_t max_bytes = std::uint64_t(1)<<30) {
    if (!plan.size) throw std::invalid_argument("Empty plan");
    const auto n = std::uint64_t(plan.n()), stages = plan.stage_count();
    std::uint64_t nominal = 0;
    for (std::uint64_t s = 0; s < stages; ++s) nominal += nominal_panel_count(plan, s);
    // Before any allocation; the nominal panel count includes empty panels.
    // Overflow-safe count * size.
    const auto bytes = [&](std::uint64_t count, std::uint64_t size) {
        return count > max_bytes / size ? max_bytes + 1 : count * size;
    };
    const auto total = bytes(stages + 1, 8) + bytes(nominal + 1, 4) + bytes(stages * n, 2);
    if (stages * n > UINT32_MAX) throw std::length_error("Schedule exceeds the 32-bit panel offsets");
    if (total > max_bytes) throw std::length_error("Materialization exceeds max_bytes (nominal-panel estimate)");
    Schedule result;
    result.n = plan.n(); result.width = K;
    result.stage_offsets.reserve(static_cast<std::size_t>(stages + 1));
    result.panel_offsets.reserve(static_cast<std::size_t>(nominal + 1));
    result.column_indices.reserve(static_cast<std::size_t>(stages * n));
    result.stage_offsets.push_back(0);
    result.panel_offsets.push_back(0);
    for (std::uint64_t s = 0; s < stages; ++s) {
        for (std::uint64_t p = 0; p < nominal_panel_count(plan, s); ++p) {
            const auto columns = internal::decode_panel(plan, 0, s, p);
            const auto before = result.column_indices.size();
            for (auto value : columns)
                if (value != inactive) result.column_indices.push_back(static_cast<std::uint16_t>(value));
            // Empty panels are dropped.
            if (result.column_indices.size() != before)
                result.panel_offsets.push_back(static_cast<std::uint32_t>(result.column_indices.size()));
        }
        if (result.column_indices.size() != (s + 1) * n) throw std::logic_error("Stage is not a permutation");
        result.stage_offsets.push_back(result.panel_count());
    }
    return result;
}

} // namespace jacobi_schedule
