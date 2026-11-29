#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "bicycl/Joye_Libert.hpp"

namespace moeclipse_jl {

using BICYCL::JoyeLibert;
using BICYCL::Mpz;

// Key-local tables for the original 128-bit Joye–Libert message subgroup.
class Decoder {
public:
    explicit Decoder(const JoyeLibert::SecretKey &key) : key_(key) {
        Mpz inverse_base = key.D();
        for (auto &window : corrections_) {
            fill_powers(window, inverse_base);
            for (unsigned i = 0; i < digit_bits; ++i) {
                product(inverse_base, inverse_base, inverse_base);
            }
        }
        Mpz leaf_base;
        Mpz::mod_inverse(leaf_base, inverse_base, key_.p());
        fill_powers(leaf_, leaf_base);
        leaf_index_.reserve(digit_count);
        for (unsigned i = 0; i < digit_count; ++i) {
            leaf_index_.emplace(low_limb(leaf_[i]), i);
        }
        for (unsigned i = 0; i < projections_.size(); ++i) {
            projections_[i].setbit(digit_bits << i);
        }
    }

    Mpz project(const Mpz &ciphertext) const {
        Mpz result;
        Mpz::pow_mod(result, ciphertext, key_.r(), key_.p());
        return result;
    }

    Mpz recover(Mpz target) const {
        const auto plain = recover_word(std::move(target), projections_.size());
        Mpz low(static_cast<unsigned long>(plain));
        Mpz high(static_cast<unsigned long>(plain >> 64));
        Mpz::mulby2k(high, high, 64);
        Mpz::add(low, low, high);
        return low;
    }

    Mpz decrypt(const Mpz &ciphertext) const { return recover(project(ciphertext)); }

private:
    static constexpr unsigned message_bits = 128;
    static constexpr unsigned digit_bits = 8;
    static constexpr unsigned digit_count = 1U << digit_bits;
    using Powers = std::array<Mpz, digit_count>;
    using Word = unsigned __int128;
    static_assert(sizeof(unsigned long) == sizeof(std::uint64_t));

    const JoyeLibert::SecretKey &key_;
    std::array<Powers, message_bits / digit_bits - 1> corrections_;
    Powers leaf_;
    std::unordered_multimap<mp_limb_t, unsigned> leaf_index_;
    std::array<Mpz, 4> projections_;

    static mp_limb_t low_limb(const Mpz &value) {
        return mpz_getlimbn(static_cast<mpz_srcptr>(value), 0);
    }

    void product(Mpz &output, const Mpz &left, const Mpz &right) const {
        Mpz::mul(output, left, right);
        Mpz::mod(output, output, key_.p());
    }

    void fill_powers(Powers &powers, const Mpz &base) const {
        powers[0] = 1UL;
        for (unsigned i = 1; i < digit_count; ++i) {
            product(powers[i], powers[i - 1], base);
        }
    }

    Word recover_word(Mpz target, unsigned level) const {
        if (level == 0) {
            auto entries = leaf_index_.equal_range(low_limb(target));
            for (auto it = entries.first; it != entries.second; ++it) {
                if (leaf_[it->second] == target) {
                    return it->second;
                }
            }
            throw std::runtime_error("JL projection outside the expected message subgroup");
        }
        const unsigned half_bits = digit_bits << (level - 1);
        const unsigned start = (message_bits - 2 * half_bits) / digit_bits;
        Mpz projection;
        Mpz::pow_mod(projection, target, projections_[level - 1], key_.p());
        const Word low = recover_word(std::move(projection), level - 1);
        // Clear the recovered low half using powers of D, the inverse generator.
        for (unsigned i = 0; i < half_bits / digit_bits; ++i) {
            const unsigned digit = (low >> (i * digit_bits)) & (digit_count - 1);
            product(target, target, corrections_[start + i][digit]);
        }
        const Word high = recover_word(std::move(target), level - 1);
        return low | (high << half_bits);
    }
};

}  // namespace moeclipse_jl
