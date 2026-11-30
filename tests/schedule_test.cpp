#include <schedule/planner.hpp>

#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// The sweep schedules: every stage is a permutation of the columns cut into
// panels of at most K columns, and every pair of columns shares a panel in some
// stage of the sweep.

namespace {

namespace js = jacobi_schedule;

// The affine plane of order K covers n = K^2 columns in K + 1 stages; the
// circle method takes 2 ceil(n / K) - 1.
static_assert(js::make_plan<64>(4096).stage_count() == 65);
static_assert(js::make_plan<128>(16384).stage_count() == 129);
static_assert(js::make_plan<64>(512, js::Ordering::block_round_robin).stage_count() == 15);

void require(bool condition, std::string const& message) {
    if (!condition) throw std::runtime_error(message);
}

// Checks the layout of every stage and that the sweep covers every pair.
void check_sweep(js::Schedule const& schedule) {
    std::uint32_t const n = schedule.n;
    std::vector<bool> covered(std::size_t(n) * n);
    for (std::uint64_t s = 0; s < schedule.stage_count(); ++s) {
        std::vector<bool> seen(n);
        for (auto p = schedule.stage_offsets[s]; p < schedule.stage_offsets[s + 1]; ++p) {
            auto const first = schedule.panel_offsets[p], last = schedule.panel_offsets[p + 1];
            require(first < last && last - first <= schedule.width, "a panel is empty or wider than K");
            for (auto i = first; i < last; ++i) {
                std::uint32_t const a = schedule.column_indices[i];
                require(a < n && !seen[a], "a stage repeats a column");
                seen[a] = true;
                for (auto j = first; j < last; ++j) covered[std::size_t(a) * n + schedule.column_indices[j]] = true;
            }
        }
        for (std::uint32_t a = 0; a < n; ++a) require(seen[a], "a stage omits a column");
    }
    for (std::uint32_t a = 0; a < n; ++a)
        for (std::uint32_t b = 0; b < a; ++b) require(covered[std::size_t(a) * n + b], "the sweep misses a pair");
}

// Sizes with and without a partial last panel, up to 64^2 + 1.
template<std::uint32_t K>
void check_sweeps() {
    for (std::uint32_t n : {K + 1, 3 * K, 3 * K + 5, 1000u, 4096u, 4097u})
        for (auto ordering : {js::Ordering::affine, js::Ordering::block_round_robin}) {
            check_sweep(js::materialize(js::make_plan<K>(std::int32_t(n), ordering)));
            std::cout << "sweep OK: K=" << K << " n=" << n << ' ' << js::name(ordering) << '\n';
        }
}

} // namespace

int main() {
    try {
        check_sweeps<64>();
        check_sweeps<128>();
        return 0;
    } catch (std::exception const& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
