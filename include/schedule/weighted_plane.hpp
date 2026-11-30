/*! \file
    \brief Weighted affine planes: the columns at each point, and the lines.
*/

#pragma once
#include "field.hpp"
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace jacobi_schedule {

/// Returns the columns a plane of order p holds with panels of K columns.
constexpr std::uint32_t plane_capacity(std::uint32_t K, std::uint32_t p) {
    return K%p == 0 ? p*K : p*(K-1);
}

namespace internal {
/// Returns the column offsets of the points of the plane of order P, whose
/// weights are not constant; point (x, y) at index P*x + y.
template<std::uint32_t K, std::uint32_t P>
constexpr auto make_arc_offsets() {
    static_assert(P < K && P % 2 == 1);
    constexpr Field field(P);
    constexpr auto mu = (K+P-1)/P, t = mu*P-K;
    std::array<std::uint16_t, P*P+1> offsets{};
    std::array<std::uint16_t, P*P> weights{};
    weights.fill(mu);
    for (std::uint32_t alpha = 0; alpha <= t; ++alpha)
        for (std::uint32_t x = 0; x < P; ++x) {
            const auto y = field.add(field.mul(alpha, x), field.mul(alpha, alpha));
            --weights[P*x+y];
        }
    for (std::uint32_t i = 0; i < P*P; ++i) {
        // A weight below zero would wrap above mu; none does, since at most
        // two of the lines meet at a point and mu >= 2.
        if (weights[i] > mu) throw std::logic_error("Invalid point weight");
        offsets[i+1] = offsets[i]+weights[i];
    }
    if (offsets.back() != plane_capacity(K, P)) throw std::logic_error("Invalid plane capacity");
    return offsets;
}

/// Returns make_arc_offsets<K, P>(), built on first use: at compile time the
/// extension fields of order 81 ... 125 exceed the compilers' constant-evaluation limits.
template<std::uint32_t K, std::uint32_t P>
std::span<const std::uint16_t> arc_offsets() {
    static const auto offsets = make_arc_offsets<K, P>();
    return offsets;
}

/// Returns arc_offsets<K, order>() for a runtime order, an odd prime power below
/// K (a plane of order p >= K is never weighted).
template<std::uint32_t K>
std::span<const std::uint16_t> arc_offsets_for(std::uint32_t order) {
    static_assert(K <= 128, "Plane orders listed below 128");
#define JACOBI_WEIGHTS(P) case P: if constexpr (P < K) return arc_offsets<K, P>(); else break
    switch (order) {
        JACOBI_WEIGHTS(3); JACOBI_WEIGHTS(5); JACOBI_WEIGHTS(7);
        JACOBI_WEIGHTS(9); JACOBI_WEIGHTS(11); JACOBI_WEIGHTS(13);
        JACOBI_WEIGHTS(17); JACOBI_WEIGHTS(19); JACOBI_WEIGHTS(23);
        JACOBI_WEIGHTS(25); JACOBI_WEIGHTS(27); JACOBI_WEIGHTS(29);
        JACOBI_WEIGHTS(31); JACOBI_WEIGHTS(37); JACOBI_WEIGHTS(41);
        JACOBI_WEIGHTS(43); JACOBI_WEIGHTS(47); JACOBI_WEIGHTS(49);
        JACOBI_WEIGHTS(53); JACOBI_WEIGHTS(59); JACOBI_WEIGHTS(61);
        JACOBI_WEIGHTS(67); JACOBI_WEIGHTS(71); JACOBI_WEIGHTS(73);
        JACOBI_WEIGHTS(79); JACOBI_WEIGHTS(81); JACOBI_WEIGHTS(83);
        JACOBI_WEIGHTS(89); JACOBI_WEIGHTS(97); JACOBI_WEIGHTS(101);
        JACOBI_WEIGHTS(103); JACOBI_WEIGHTS(107); JACOBI_WEIGHTS(109);
        JACOBI_WEIGHTS(113); JACOBI_WEIGHTS(121); JACOBI_WEIGHTS(125);
        JACOBI_WEIGHTS(127);
        default: break;
    }
#undef JACOBI_WEIGHTS
    throw std::invalid_argument("Invalid nonuniform plane order");
}
} // namespace internal

/// How a plan node schedules its columns.
enum class Completion {
    round_robin,  ///< block round robin, no plane
    vertical,     ///< a weighted plane, completed by its vertical class as one stage
    recursive,    ///< a plane over vertical groups, which the next node schedules
};

/// Returns the completion's name.
constexpr const char* name(Completion completion) {
    switch (completion) {
        case Completion::round_robin: return "round_robin";
        case Completion::vertical: return "vertical";
        case Completion::recursive: return "recursive";
    }
    return "invalid";
}

/// The columns at a point of a plane.
struct PointColumns { std::uint64_t first; std::uint32_t count; };

/// A weighted affine plane of order p, with panels of K columns.
template<std::uint32_t K> class WeightedPlane {
public:
    /// groups: under a recursive completion, the vertical groups that hold columns.
    WeightedPlane(std::uint32_t p, Completion completion, std::uint32_t groups = 0)
        : p_(p), groups_(completion == Completion::recursive ? groups : p), completion_(completion), field_(p) {
        if (completion == Completion::round_robin ||
            (completion == Completion::recursive && (groups < 2 || groups > p || K%groups)))
            throw std::invalid_argument("Invalid plane weights");
        if (completion == Completion::vertical && K%p) offsets_ = internal::arc_offsets_for<K>(p);
    }

    /// Returns the order p.
    std::uint32_t order() const { return p_; }
    /// Returns the number of vertical groups that hold columns.
    std::uint32_t group_count() const { return groups_; }
    /// Returns the number of columns the plane holds.
    std::uint64_t capacity() const { return offsets_.empty() ? std::uint64_t(p_)*K : offsets_.back(); }

    /// Returns the columns at the point (x, y).
    PointColumns point(std::uint32_t x, std::uint32_t y) const {
        if (!offsets_.empty()) {
            // Weights of make_arc_offsets (p does not divide K).
            const auto i = p_*x+y;
            return {offsets_[i], std::uint32_t(offsets_[i+1]-offsets_[i])};
        }
        if (completion_ == Completion::vertical) {
            const auto w = K/p_;
            return {std::uint64_t(w)*(p_*x+y), w};
        }
        const auto b = K/groups_;
        return {std::uint64_t(K)*y+b*x, x < groups_ ? b : 0u};
    }

    /// Calls emit(point(x, y)) for each point of a line; direction p is the
    /// vertical one. A nonvertical line skips the vertical groups without columns.
    template<class Emit>
    void line(std::uint32_t direction, std::uint32_t intercept, Emit emit) const {
        const auto p = order();
        if (direction > p || intercept >= p) throw std::out_of_range("Invalid affine line");
        const auto count = direction < p ? group_count() : p;
        for (std::uint32_t a = 0; a < count; ++a) {
            const auto x = direction < p ? a : intercept;
            const auto y = direction < p ? field_.add(intercept,field_.mul(direction,a)) : a;
            emit(point(x,y));
        }
    }

private:
    std::uint32_t p_;                          ///< order
    std::uint32_t groups_;                     ///< vertical groups that hold columns
    Completion completion_;
    Field field_;                              ///< GF(p)
    std::span<const std::uint16_t> offsets_;   ///< point offsets if p does not divide K, else empty
};

} // namespace jacobi_schedule
