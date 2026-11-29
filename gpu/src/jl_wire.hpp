#pragma once

#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "bicycl/arith/gmp_extras.hpp"

namespace jl_secure {

constexpr std::size_t ciphertext_bytes = 3072 / 8;
using BICYCL::Mpz;

inline std::vector<Mpz> read_ciphertexts(std::size_t count) {
    if (std::cin.get() != '\n') {
        throw std::runtime_error("Invalid JL binary packet separator");
    }
    std::vector<unsigned char> encoded(ciphertext_bytes);
    std::vector<Mpz> values(count);
    for (auto &value : values) {
        if (!std::cin.read(reinterpret_cast<char *>(encoded.data()), encoded.size())) {
            throw std::runtime_error("Truncated JL binary packet");
        }
        value = encoded;
    }
    return values;
}

inline void write_ciphertexts(const char *label, const std::vector<Mpz> &values) {
    std::cout << label << ' ' << values.size() << '\n';
    for (const auto &value : values) {
        if (value.nbits() > 8 * ciphertext_bytes || value < 0UL) {
            throw std::runtime_error("JL ciphertext exceeds binary packet width");
        }
        std::array<char, ciphertext_bytes> encoded{};
        mpz_export(encoded.data(), nullptr, 1, encoded.size(), 1, 0, static_cast<mpz_srcptr>(value));
        std::cout.write(encoded.data(), encoded.size());
    }
}

}  // namespace jl_secure
