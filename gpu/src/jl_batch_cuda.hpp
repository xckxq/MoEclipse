#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "bicycl/arith/gmp_extras.hpp"
#include "bicycl/Joye_Libert.hpp"

namespace moeclipse_jl {

struct Exponent;

class GpuEncryptor {
public:
    GpuEncryptor(const BICYCL::Mpz &modulus, const BICYCL::Mpz &generator, std::size_t capacity);
    ~GpuEncryptor();
    GpuEncryptor(const GpuEncryptor &) = delete;
    GpuEncryptor &operator=(const GpuEncryptor &) = delete;

    std::vector<BICYCL::Mpz> encrypt(const std::vector<BICYCL::Mpz> &messages,
                                     const std::vector<BICYCL::Mpz> &units,
                                     const std::vector<BICYCL::Mpz> *products = nullptr);
    void load_factors(const std::vector<Exponent> &a, const std::vector<Exponent> &b);
    std::vector<BICYCL::Mpz> evaluate_a(const std::vector<BICYCL::Mpz> &ciphertexts);
    void evaluate_b(const std::vector<BICYCL::Mpz> &rank_ciphertexts);
    std::vector<BICYCL::Mpz> encrypt_evaluated(const std::vector<BICYCL::Mpz> &messages,
                                               const std::vector<BICYCL::Mpz> &units,
                                               std::size_t &changed);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

class GpuRecover {
public:
    GpuRecover(const BICYCL::JoyeLibert::SecretKey &key, std::size_t capacity);
    ~GpuRecover();
    GpuRecover(const GpuRecover &) = delete;
    GpuRecover &operator=(const GpuRecover &) = delete;

    std::vector<BICYCL::Mpz> decrypt(const std::vector<BICYCL::Mpz> &ciphertexts);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moeclipse_jl
