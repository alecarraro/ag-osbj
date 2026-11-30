/*! \file
    \brief Arithmetic in the finite fields of field_catalogue.hpp.
*/

#pragma once
#include "field_catalogue.hpp"
#include <array>
#include <stdexcept>

namespace jacobi_schedule {

/// Returns the catalogue entry of the smallest field order at least `minimum`.
constexpr FieldSpec next_field(std::uint32_t minimum) {
    // Binary search: the catalogue is sorted by order.
    std::size_t lo = 0, hi = field_catalogue.size();
    while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (field_catalogue[mid].order < minimum) lo = mid + 1;
        else hi = mid;
    }
    if (lo == field_catalogue.size())
        throw std::out_of_range("Field catalogue exhausted; regenerate with a larger --max-order");
    return field_catalogue[lo];
}

/// GF(order) for a catalogued prime power order = p^e. Elements are labels in
/// [0, order): polynomials over GF(p) of degree below e, coefficients as base-p
/// digits, constant term lowest. For e > 1 a label is not a residue modulo order.
class Field {
public:
    constexpr explicit Field(std::uint32_t order) : spec_(next_field(order)) {
        if (spec_.order != order) throw std::invalid_argument("Not a catalogued prime power");
    }

    /// Returns a + b.
    constexpr std::uint32_t add(std::uint32_t a, std::uint32_t b) const {
        const auto p = spec_.characteristic;
        if (p == 2) return a ^ b;  // digitwise addition modulo 2
        if (spec_.degree == 1) return static_cast<std::uint32_t>((std::uint64_t(a) + b) % p);
        // Add the base-p digits modulo p, without carries.
        std::uint32_t result = 0, place = 1;
        for (std::uint32_t i = 0; i < spec_.degree; ++i) {
            result += ((a % p + b % p) % p) * place;
            a /= p; b /= p; place *= p;
        }
        return result;
    }

    /// Returns a * b.
    constexpr std::uint32_t mul(std::uint32_t a, std::uint32_t b) const {
        const auto p = spec_.characteristic, e = spec_.degree;
        if (e == 1) return static_cast<std::uint32_t>(std::uint64_t(a) * b % p);
        if (p == 2) {
            // Shift and add (XOR), reducing by x^e + polynomial whenever the
            // degree of a reaches e, that is, whenever bit `order` is set.
            std::uint32_t result = 0;
            while (b) {
                if (b & 1) result ^= a;
                b >>= 1; a <<= 1;
                if (a & spec_.order) a ^= spec_.order | spec_.polynomial;
            }
            return result;
        }
        // Odd characteristic: multiply the digit vectors, then reduce from the
        // top degree down by x^e = -polynomial. Orders below the generator's cap,
        // 2^24, give e <= 15 (the arrays) and p <= 4096 (32-bit products).
        std::array<std::uint32_t, 48> coefficients{};
        std::array<std::uint32_t, 24> aa{}, bb{}, polynomial{};
        auto f = spec_.polynomial;
        for (std::uint32_t i = 0; i < e; ++i) {
            aa[i] = a % p; bb[i] = b % p; polynomial[i] = f % p;
            a /= p; b /= p; f /= p;
        }
        for (std::uint32_t i = 0; i < e; ++i)
            for (std::uint32_t j = 0; j < e; ++j)
                coefficients[i+j] = (coefficients[i+j] + aa[i] * bb[j]) % p;
        for (auto i = 2*e-2; i >= e; --i) {
            const auto leading = coefficients[i];
            for (std::uint32_t j = 0; j < e; ++j)
                coefficients[i-e+j] = (coefficients[i-e+j] + p - leading * polynomial[j] % p) % p;
        }
        std::uint32_t result = 0;
        for (auto i = e; i > 0; --i) result = result * p + coefficients[i-1];
        return result;
    }

    /// Returns a^exponent, by binary exponentiation.
    constexpr std::uint32_t power(std::uint32_t a, std::uint32_t exponent) const {
        std::uint32_t result = 1;
        while (exponent) {
            if (exponent & 1) result = mul(result, a);
            a = mul(a, a); exponent >>= 1;
        }
        return result;
    }

private:
    FieldSpec spec_;  ///< the catalogue entry of this field
};

} // namespace jacobi_schedule
