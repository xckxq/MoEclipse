#pragma once

#include <array>
#include <cstddef>
#include <utility>
#include <vector>

#include "bicycl/Joye_Libert.hpp"

namespace moeclipse_jl {

using BICYCL::Mpz;

inline const Mpz &ring() {
    static const Mpz value = [] { Mpz n; n.setbit(128); return n; }();
    return value;
}

inline void mulmod(Mpz &value, const Mpz &factor, const Mpz &modulus) {
    Mpz::mul(value, value, factor);
    Mpz::mod(value, value, modulus);
}

inline Mpz encrypt(const Mpz &modulus, const Mpz &generator,
                   const Mpz &message, const Mpz &randomizer) {
    Mpz encrypted, noise;
    Mpz::pow_mod(encrypted, generator, message, modulus);
    Mpz::pow_mod(noise, randomizer, ring(), modulus);
    mulmod(encrypted, noise, modulus);
    return encrypted;
}

// The base and table depend on the public key only. Each call still supplies
// a new message and a new randomizer to the original ciphertext formula.
class PublicGenerator {
public:
    PublicGenerator(const Mpz &modulus, const Mpz &generator)
        : modulus_(modulus), generator_(generator) {
        Mpz power = generator;
        for (auto &window : powers_) {
            window[0] = 1UL;
            for (unsigned digit = 1; digit < window.size(); ++digit) {
                window[digit] = window[digit - 1];
                mulmod(window[digit], power, modulus_);
            }
            Mpz next = window.back();
            mulmod(next, power, modulus_);
            power = std::move(next);
        }
    }

    bool matches(const Mpz &modulus, const Mpz &generator) const {
        return modulus_ == modulus && generator_ == generator;
    }

    Mpz encrypt(const Mpz &message, const Mpz &randomizer) const {
        Mpz output;
        Mpz::pow_mod(output, randomizer, ring(), modulus_);
        return encrypt_from_power(message, std::move(output));
    }

    Mpz encrypt_from_power(const Mpz &message, Mpz output) const {
        const auto count = (message.nbits() + window_bits - 1) / window_bits;
        for (unsigned i = 0; i < count; ++i) {
            const auto digit = message.extract_bits((i + 1) * window_bits - 1, window_bits);
            mulmod(output, powers_[i][digit], modulus_);
        }
        return output;
    }

private:
    static constexpr unsigned window_bits = 5;
    static constexpr unsigned window_count = (128 + window_bits - 1) / window_bits;
    Mpz modulus_, generator_;
    std::array<std::array<Mpz, 1U << window_bits>, window_count> powers_;
};

struct Exponent {
    Mpz magnitude;
    bool complement;

    explicit Exponent(const Mpz &word) : magnitude(word), complement(word.tstbit(127)) {
        if (complement) {
            Mpz::sub(magnitude, ring(), word);
        }
    }

    Mpz canonical() const {
        if (!complement) {
            return magnitude;
        }
        Mpz word;
        Mpz::sub(word, ring(), magnitude);
        return word;
    }
};

inline std::vector<Exponent> prepare_exponents(const std::vector<Mpz> &words) {
    return {words.begin(), words.end()};
}

inline Mpz a_product(const std::vector<Mpz> &inputs, const Exponent *coefficients,
                     const Mpz &modulus) {
    Mpz positive(1UL), negative(1UL), lift_base(1UL), power;
    bool needs_lift = false;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto &coefficient = coefficients[i];
        if (coefficient.magnitude.is_zero()) {
            continue;
        }
        Mpz::pow_mod(power, inputs[i], coefficient.magnitude, modulus);
        if (coefficient.complement) {
            mulmod(negative, power, modulus);
            mulmod(lift_base, inputs[i], modulus);
            needs_lift = true;
        } else {
            mulmod(positive, power, modulus);
        }
    }
    if (needs_lift) {
        // For canonical R-a, c^(R-a) = c^R / c^a for unit c.
        // Combine all such factors before taking the full-ring power and inverse.
        try {
            Mpz inverse;
            Mpz::mod_inverse(inverse, negative, modulus);
            Mpz::pow_mod(power, lift_base, ring(), modulus);
            mulmod(positive, power, modulus);
            mulmod(positive, inverse, modulus);
        } catch (const Mpz::ModInverseException &) {
            positive = 1UL;
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                Mpz::pow_mod(power, inputs[i], coefficients[i].canonical(), modulus);
                mulmod(positive, power, modulus);
            }
        }
    }
    return positive;
}

class RankBases {
public:
    RankBases(const std::vector<Mpz> &inputs, const Mpz &modulus) : modulus_(modulus) {
        for (const auto &input : inputs) {
            bases_.emplace_back(input, modulus);
        }
    }

    Mpz product(const Exponent *coefficients) const {
        Mpz total(1UL), power;
        for (std::size_t i = 0; i < bases_.size(); ++i) {
            const auto &base = bases_[i];
            const auto &coefficient = coefficients[i];
            if (coefficient.magnitude.is_zero()) {
                continue;
            }
            if (!coefficient.complement) {
                Mpz::pow_mod(power, base.input, coefficient.magnitude, modulus_);
            } else if (base.unit) {
                Mpz::pow_mod(power, base.inverse, coefficient.magnitude, modulus_);
                mulmod(power, base.lifted, modulus_);
            } else {
                Mpz::pow_mod(power, base.input, coefficient.canonical(), modulus_);
            }
            mulmod(total, power, modulus_);
        }
        return total;
    }

private:
    struct Base {
        const Mpz &input;
        Mpz inverse, lifted;
        bool unit = true;

        Base(const Mpz &input_value, const Mpz &modulus) : input(input_value) {
            try {
                Mpz::mod_inverse(inverse, input, modulus);
                Mpz::pow_mod(lifted, input, ring(), modulus);
            } catch (const Mpz::ModInverseException &) {
                unit = false;
            }
        }
    };

    const Mpz &modulus_;
    std::vector<Base> bases_;
};

}  // namespace moeclipse_jl
