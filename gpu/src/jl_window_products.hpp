#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include "jl_eval.hpp"

namespace moeclipse_jl {

constexpr unsigned product_window_bits = 4;
constexpr unsigned product_digits = 1U << product_window_bits;

inline unsigned exponent_digit(const Mpz &value, unsigned window) {
    return value.extract_bits((window + 1) * product_window_bits - 1, product_window_bits);
}

inline unsigned window_count(const Mpz &value) {
    return (value.nbits() + product_window_bits - 1) / product_window_bits;
}

class MatrixRowProduct {
public:
    MatrixRowProduct(const Exponent *coefficients, std::size_t count) : coefficients_(coefficients) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto &e = coefficients[i];
            auto &steps = e.complement ? negative_ : positive_;
            const auto n = window_count(e.magnitude);
            steps.resize(std::max(steps.size(), std::size_t(n)));
            for (unsigned w = 0; w < n; ++w) {
                const unsigned digit = exponent_digit(e.magnitude, w);
                if (digit) {
                    steps[w][digit].push_back(i);
                }
            }
            if (e.complement) {
                lift_columns_.push_back(i);
            }
        }
    }

    Mpz evaluate(const std::vector<Mpz> &input, const Mpz &modulus) const {
        Mpz output = buckets(positive_, input, modulus);
        if (lift_columns_.empty()) {
            return output;
        }
        Mpz inverse, raised, base(1UL);
        for (std::size_t i : lift_columns_) {
            mulmod(base, input[i], modulus);
        }
        try {
            const auto negative = buckets(negative_, input, modulus);
            Mpz::mod_inverse(inverse, negative, modulus);
        } catch (const Mpz::ModInverseException &) {
            return a_product(input, coefficients_, modulus);
        }
        Mpz::pow_mod(raised, base, ring(), modulus);
        mulmod(output, raised, modulus);
        mulmod(output, inverse, modulus);
        return output;
    }

private:
    using Window = std::array<std::vector<std::size_t>, product_digits>;
    const Exponent *coefficients_;
    std::vector<Window> positive_, negative_;
    std::vector<std::size_t> lift_columns_;

    static Mpz buckets(const std::vector<Window> &windows, const std::vector<Mpz> &input,
                       const Mpz &modulus) {
        Mpz result(1UL);
        for (auto w = windows.rbegin(); w != windows.rend(); ++w) {
            for (unsigned bit = 0; bit < product_window_bits; ++bit) {
                mulmod(result, result, modulus);
            }
            Mpz cumulative(1UL);
            for (unsigned digit = product_digits - 1; digit > 0; --digit) {
                for (std::size_t i : (*w)[digit]) {
                    mulmod(cumulative, input[i], modulus);
                }
                mulmod(result, cumulative, modulus);
            }
        }
        return result;
    }
};

class RankWindowProducts {
public:
    RankWindowProducts(const std::vector<Mpz> &input, const Exponent *coefficients,
                       std::size_t rows, const Mpz &modulus) : modulus_(modulus) {
        for (std::size_t i = 0; i < input.size(); ++i) {
            unsigned positive_windows = 0, negative_windows = 0;
            for (std::size_t j = 0; j < rows; ++j) {
                const auto &e = coefficients[j * input.size() + i];
                auto &n = e.complement ? negative_windows : positive_windows;
                n = std::max(n, window_count(e.magnitude));
            }
            bases_.emplace_back(input[i]);
            auto &base = bases_.back();
            base.positive = table(input[i], positive_windows, modulus);
            if (negative_windows) {
                try {
                    Mpz inverse;
                    Mpz::mod_inverse(inverse, input[i], modulus);
                    base.negative = table(inverse, negative_windows, modulus);
                    Mpz::pow_mod(base.lifted, input[i], ring(), modulus);
                } catch (const Mpz::ModInverseException &) {
                    // Preserve the same ciphertext exponent even for malformed inputs.
                }
            }
        }
    }

    Mpz evaluate(const Exponent *coefficients) const {
        Mpz total(1UL);
        for (std::size_t i = 0; i < bases_.size(); ++i) {
            const auto &e = coefficients[i];
            const auto &base = bases_[i];
            const auto &powers = e.complement ? base.negative : base.positive;
            if (e.complement && powers.empty()) {
                Mpz fallback;
                Mpz::pow_mod(fallback, base.input, e.canonical(), modulus_);
                mulmod(total, fallback, modulus_);
                continue;
            }
            const auto n = window_count(e.magnitude);
            for (unsigned w = 0; w < n; ++w) {
                const auto digit = exponent_digit(e.magnitude, w);
                if (digit) {
                    mulmod(total, powers[w][digit], modulus_);
                }
            }
            if (e.complement) {
                mulmod(total, base.lifted, modulus_);
            }
        }
        return total;
    }

private:
    using Table = std::vector<std::array<Mpz, product_digits>>;
    struct Base {
        explicit Base(const Mpz &value) : input(value) {}
        const Mpz &input;
        Mpz lifted;
        Table positive, negative;
    };
    const Mpz &modulus_;
    std::vector<Base> bases_;

    static Table table(Mpz base, unsigned windows, const Mpz &modulus) {
        Table powers(windows);
        for (auto &row : powers) {
            row[0] = 1UL;
            for (unsigned digit = 1; digit < product_digits; ++digit) {
                row[digit] = row[digit - 1];
                mulmod(row[digit], base, modulus);
            }
            mulmod(base, row.back(), modulus);
        }
        return powers;
    }
};

}  // namespace moeclipse_jl
