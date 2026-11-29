#pragma once

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <vector>

#include <sys/random.h>
#include <unistd.h>

#include "bicycl/arith/gmp_extras.hpp"

namespace jl_secure {

using BICYCL::Mpz;

class Random {
public:
    Random() = default;
    Random(const Random &) = delete;
    Random &operator=(const Random &) = delete;
    ~Random() { explicit_bzero(buffer_.data(), buffer_.size()); }

    Mpz random_mpz_2exp(std::size_t bits) {
        if (!bits || bits > max_bytes * 8) {
            throw std::invalid_argument("Unsupported JL random integer width");
        }
        const std::size_t bytes = (bits + 7) / 8;
        const auto pid = getpid();
        if (pid != owner_ || buffer_.size() - offset_ < bytes) {
            refill();
            owner_ = pid;
        }
        auto *start = buffer_.data() + offset_;
        start[0] &= 0xffU >> (bytes * 8 - bits);
        Imported result(start, bytes);
        explicit_bzero(start, bytes);
        offset_ += bytes;
        return result;
    }

    Mpz random_mpz(const Mpz &bound) {
        if (bound <= 0UL) {
            throw std::invalid_argument("JL sampling bound must be positive");
        }
        if (bound == 1UL) {
            return Mpz(0UL);
        }
        Mpz top;
        Mpz::sub(top, bound, 1UL);
        const auto bits = top.nbits();
        Mpz value;
        do {
            value = random_mpz_2exp(bits);
        } while (value >= bound);
        return value;
    }

    Mpz random_unit(const Mpz &modulus) {
        Mpz value, divisor;
        do {
            value = random_mpz(modulus);
            Mpz::gcd(divisor, value, modulus);
        } while (divisor != 1UL);
        return value;
    }

    void fill_units(std::vector<Mpz> &values, const Mpz &modulus) {
        Mpz product, divisor;
        do {
            product = 1UL;
            for (auto &value : values) {
                value = random_mpz(modulus);
                Mpz::mul(product, product, value);
                Mpz::mod(product, product, modulus);
            }
            // The accepted product is a unit exactly when every factor is.
            Mpz::gcd(divisor, product, modulus);
        } while (divisor != 1UL);
    }

    Mpz random_prime(std::size_t bits) {
        if (bits < 3) {
            throw std::invalid_argument("Unsupported JL prime width");
        }
        Mpz candidate;
        do {
            candidate = random_mpz_2exp(bits);
            candidate.setbit(bits - 1);
            candidate.setbit(0);
        } while (!candidate.is_prime());
        return candidate;
    }

private:
    static constexpr std::size_t max_bytes = 512;
    struct Imported : Mpz {
        Imported(const unsigned char *data, std::size_t bytes) {
            mpz_import(mpz_, bytes, 1, 1, 0, 0, data);
        }
    };

    std::array<unsigned char, 8192> buffer_{};
    std::size_t offset_ = buffer_.size();
    pid_t owner_ = 0;

    void refill() {
        std::size_t filled = 0;
        while (filled != buffer_.size()) {
            const auto n = getrandom(buffer_.data() + filled, buffer_.size() - filled, 0);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                throw std::system_error(n == 0 ? EIO : errno, std::generic_category(), "JL getrandom");
            }
            filled += static_cast<std::size_t>(n);
        }
        offset_ = 0;
    }
};

}  // namespace jl_secure
