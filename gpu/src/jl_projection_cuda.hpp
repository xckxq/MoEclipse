#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "bicycl/Joye_Libert.hpp"

namespace moeclipse_jl {

class GpuProjection {
public:
    GpuProjection(const BICYCL::JoyeLibert::SecretKey &key, std::size_t count);
    ~GpuProjection();
    GpuProjection(const GpuProjection &) = delete;
    GpuProjection &operator=(const GpuProjection &) = delete;
    std::vector<BICYCL::Mpz> project(const std::vector<BICYCL::Mpz> &ciphertexts);
    std::vector<BICYCL::Mpz> unit_powers(const BICYCL::Mpz &modulus,
                                         const std::vector<BICYCL::Mpz> &units);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moeclipse_jl
