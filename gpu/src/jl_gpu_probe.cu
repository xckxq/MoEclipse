#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <gmp.h>
#include "cgbn/cgbn.h"
#include "jl_decrypt.hpp"
#include "jl_eval.hpp"
#include "jl_projection_cuda.hpp"

namespace {

using BICYCL::JoyeLibert;
using BICYCL::Mpz;
using BICYCL::RandGen;
using Clock = std::chrono::steady_clock;
constexpr unsigned prime_bits = 1536;
constexpr unsigned projection_exponent_bits = prime_bits - 128;
using Limbs = cgbn_mem_t<prime_bits>;
#ifdef MOECLIPSE_JL_CUDA_ENCRYPT
using WideLimbs = cgbn_mem_t<2 * prime_bits>;
constexpr unsigned power_threads = 16;

__global__ void raise_units(WideLimbs *public_modulus, WideLimbs *inputs,
                            WideLimbs *outputs, unsigned count, cgbn_error_report_t *report) {
    const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) / power_threads;
    if (index >= count) {
        return;
    }
    using Context = cgbn_context_t<power_threads>;
    using Environment = cgbn_env_t<Context, 2 * prime_bits>;
    Context context(cgbn_report_monitor, report, index);
    Environment env(context);
    Environment::cgbn_t modulus, value;
    cgbn_load(env, modulus, public_modulus);
    cgbn_load(env, value, inputs + index);
    const auto inverse = cgbn_bn2mont(env, value, value, modulus);
    for (int bit = 0; bit < 128; ++bit) {
        cgbn_mont_sqr(env, value, value, modulus, inverse);
    }
    cgbn_mont2bn(env, value, value, modulus, inverse);
    cgbn_store(env, outputs + index, value);
}
#endif

struct ProjectionKey { Limbs p, exponent; };

template <unsigned threads>
__global__ void project_batch(ProjectionKey *key, Limbs *input, Limbs *output,
                              unsigned count, cgbn_error_report_t *report, Limbs *scratch = nullptr) {
    const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) / threads;
    if (index >= count) {
        return;
    }
    using Context = cgbn_context_t<threads>;
    using Environment = cgbn_env_t<Context, prime_bits>;
    Context context(cgbn_report_monitor, report, index);
    Environment env(context);
    typename Environment::cgbn_t p, exponent, base, factor, result;
    cgbn_load(env, p, &key->p);
    cgbn_load(env, exponent, &key->exponent);
    cgbn_load(env, base, input + index);
    const auto inverse = cgbn_bn2mont(env, base, base, p);
    cgbn_set_ui32(env, result, 1);
    cgbn_bn2mont(env, result, result, p);
#ifdef MOECLIPSE_JL_GLOBAL_WINDOW
    Limbs *window = scratch + index * 16;
#else
    typename Environment::cgbn_local_t window[16];
#endif
    cgbn_store(env, window, result);
    cgbn_set(env, factor, result);
    for (unsigned digit = 1; digit < 16; ++digit) {
        cgbn_mont_mul(env, factor, factor, base, p, inverse);
        cgbn_store(env, window + digit, factor);
    }
    for (int bit = projection_exponent_bits - 4; bit >= 0; bit -= 4) {
        for (unsigned i = 0; i < 4; ++i) {
            cgbn_mont_sqr(env, result, result, p, inverse);
        }
        const auto digit = cgbn_extract_bits_ui32(env, exponent, bit, 4);
        cgbn_load(env, factor, window + digit);
        cgbn_mont_mul(env, result, result, factor, p, inverse);
    }
    cgbn_mont2bn(env, result, result, p, inverse);
    cgbn_store(env, output + index, result);
}

void require_cuda(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
}

template <typename Value>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        require_cuda(cudaMalloc(&data_, count * sizeof(Value)));
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    Value *get() const { return data_; }
private:
    Value *data_ = nullptr;
};

class ErrorReport {
public:
    ErrorReport() { require_cuda(cgbn_error_report_alloc(&data)); }
    ~ErrorReport() { cgbn_error_report_free(data); }
    ErrorReport(const ErrorReport &) = delete;
    ErrorReport &operator=(const ErrorReport &) = delete;
    cgbn_error_report_t *data = nullptr;
};

template <unsigned bits = prime_bits>
cgbn_mem_t<bits> pack(const Mpz &value) {
    cgbn_mem_t<bits> output{};
    if (value.nbits() > bits || value < 0UL) {
        throw std::runtime_error("Projection value exceeds the fixed CUDA width");
    }
    mpz_export(output._limbs, nullptr, -1, sizeof(std::uint32_t), 0, 0,
               static_cast<mpz_srcptr>(value));
    return output;
}

struct Imported : Mpz {
    template <unsigned bits>
    explicit Imported(const cgbn_mem_t<bits> &value) {
        mpz_import(mpz_, bits / 32, -1, sizeof(std::uint32_t), 0, 0, value._limbs);
    }
};

#ifndef MOECLIPSE_JL_CUDA_LIBRARY
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void verify_ciphertext_products(const Mpz &modulus, const Mpz &factor,
                                const std::vector<Mpz> &ciphertexts) {
    std::vector<Mpz> values(ciphertexts.begin(), ciphertexts.begin() + 8);
    const auto &ring = moeclipse_jl::ring();
    std::vector<Mpz> words{Mpz(0UL), Mpz(1UL), Mpz(13UL), Mpz(1UL << 20),
                           Mpz(), Mpz(), Mpz(), Mpz(23UL)};
    Mpz::sub(words[4], ring, Mpz(1UL));
    Mpz::sub(words[5], ring, Mpz(126UL));
    words[6].setbit(127);
    const auto exponents = moeclipse_jl::prepare_exponents(words);
    for (bool includes_nonunit : {false, true}) {
        if (includes_nonunit) {
            values[5] = factor;
        }
        Mpz reference(1UL), power;
        for (std::size_t i = 0; i < values.size(); ++i) {
            Mpz::pow_mod(power, values[i], words[i], modulus);
            moeclipse_jl::mulmod(reference, power, modulus);
        }
        const moeclipse_jl::RankBases bases(values, modulus);
        if (moeclipse_jl::a_product(values, exponents.data(), modulus) != reference ||
            bases.product(exponents.data()) != reference) {
            throw std::runtime_error("Canonical ciphertext product differs");
        }
    }
}

template <unsigned threads>
void measure(const JoyeLibert::SecretKey &key, const moeclipse_jl::Decoder &decoder,
             const std::vector<Mpz> &encrypted, const std::vector<Mpz> &projected,
             const std::vector<Mpz> &messages, unsigned count, double cpu_project, double cpu_recover) {
    const ProjectionKey wire_key{pack(key.p()), pack(key.r())};
    DeviceBuffer<ProjectionKey> gpu_key(1);
    DeviceBuffer<Limbs> gpu_input(count), gpu_output(count);
    ErrorReport report;
    std::vector<Limbs> input(count), output(count);
    const auto started = Clock::now();
    #pragma omp parallel for schedule(static)
    for (unsigned i = 0; i < count; ++i) {
        Mpz base;
        Mpz::mod(base, encrypted[i], key.p());
        input[i] = pack(base);
    }
    const double reduce_seconds = elapsed(started);
    require_cuda(cudaMemcpy(gpu_key.get(), &wire_key, sizeof(wire_key), cudaMemcpyHostToDevice));
    require_cuda(cudaMemcpy(gpu_input.get(), input.data(), count * sizeof(Limbs), cudaMemcpyHostToDevice));
    const auto kernel = Clock::now();
    constexpr unsigned block = 128;
    project_batch<threads><<<(count * threads + block - 1) / block, block>>>(
        gpu_key.get(), gpu_input.get(), gpu_output.get(), count, report.data);
    require_cuda(cudaGetLastError());
    require_cuda(cudaDeviceSynchronize());
    const double kernel_seconds = elapsed(kernel);
    if (cgbn_error_report_check(report.data)) {
        throw std::runtime_error(cgbn_error_string(report.data));
    }
    require_cuda(cudaMemcpy(output.data(), gpu_output.get(), count * sizeof(Limbs), cudaMemcpyDeviceToHost));
    const double projection_seconds = elapsed(started);
    const auto recovering = Clock::now();
    std::vector<Mpz> decoded(count);
    #pragma omp parallel for schedule(static)
    for (unsigned i = 0; i < count; ++i) {
        decoded[i] = decoder.recover(Imported(output[i]));
    }
    const double recovery_seconds = elapsed(recovering);
    for (unsigned i = 0; i < count; ++i) {
        if (Imported(output[i]) != projected[i] || decoded[i] != messages[i]) {
            throw std::runtime_error("GPU projection or recovered plaintext differs");
        }
    }
    // The probe key is ephemeral. Clear the device copy before releasing it.
    require_cuda(cudaMemset(gpu_key.get(), 0, sizeof(wire_key)));
    require_cuda(cudaDeviceSynchronize());
    std::cout << std::setprecision(9) << "{\"coordinates\":" << count
              << ",\"threads_per_cuda_integer\":" << threads << ",\"gpu_kernel_seconds\":" << kernel_seconds
              << ",\"cpu_input_reduce_seconds\":" << reduce_seconds
              << ",\"gpu_projection_wall_seconds\":" << projection_seconds
              << ",\"gpu_plus_cpu_recovery_seconds\":" << (projection_seconds + recovery_seconds)
              << ",\"cpu_project_seconds\":" << cpu_project << ",\"cpu_recover_seconds\":" << cpu_recover
              << ",\"exact\":true}" << std::endl;
}
#endif

}  // namespace

#ifdef MOECLIPSE_JL_CUDA_LIBRARY
namespace moeclipse_jl {

class GpuProjection::Impl {
public:
    Impl(const JoyeLibert::SecretKey &key, std::size_t count)
        : prime(key.p()), gpu_key(1), gpu_input(count), gpu_output(count), input(count), output(count) {
        if (key.p().nbits() != prime_bits || key.r().nbits() > projection_exponent_bits) {
            throw std::runtime_error("JL key exceeds its fixed CUDA projection width");
        }
#ifdef MOECLIPSE_JL_GLOBAL_WINDOW
        window = std::make_unique<DeviceBuffer<Limbs>>(count * 16);
#endif
        const ProjectionKey parameters{pack(key.p()), pack(key.r())};
        require_cuda(cudaMemcpy(gpu_key.get(), &parameters, sizeof(parameters), cudaMemcpyHostToDevice));
    }

    ~Impl() {
        cudaMemset(gpu_key.get(), 0, sizeof(ProjectionKey));
        cudaMemset(gpu_input.get(), 0, input.size() * sizeof(Limbs));
        cudaMemset(gpu_output.get(), 0, output.size() * sizeof(Limbs));
        if (window) {
            cudaMemset(window->get(), 0, output.size() * 16 * sizeof(Limbs));
        }
#ifdef MOECLIPSE_JL_CUDA_ENCRYPT
        if (power_input) {
            cudaMemset(power_input->get(), 0, power_count * sizeof(WideLimbs));
        }
        if (power_output) {
            cudaMemset(power_output->get(), 0, power_count * sizeof(WideLimbs));
        }
#endif
        cudaDeviceSynchronize();
    }

    std::vector<Mpz> project(const std::vector<Mpz> &ciphertexts) {
        if (ciphertexts.size() != input.size()) {
            throw std::runtime_error("Unexpected JL CUDA batch size");
        }
        const unsigned count = input.size();
        #pragma omp parallel for schedule(static)
        for (unsigned i = 0; i < count; ++i) {
            Mpz reduced;
            Mpz::mod(reduced, ciphertexts[i], prime);
            input[i] = pack(reduced);
        }
        require_cuda(cudaMemcpy(gpu_input.get(), input.data(), count * sizeof(Limbs), cudaMemcpyHostToDevice));
        constexpr unsigned block = 128;
        constexpr unsigned threads = 8;
        project_batch<threads><<<(count * threads + block - 1) / block, block>>>(
            gpu_key.get(), gpu_input.get(), gpu_output.get(), count, report.data,
            window ? window->get() : nullptr);
        require_cuda(cudaGetLastError());
        require_cuda(cudaMemcpy(output.data(), gpu_output.get(), count * sizeof(Limbs), cudaMemcpyDeviceToHost));
        if (cgbn_error_report_check(report.data)) {
            throw std::runtime_error(cgbn_error_string(report.data));
        }
        std::vector<Mpz> projected(count);
        #pragma omp parallel for schedule(static)
        for (unsigned i = 0; i < count; ++i) {
            projected[i] = Imported(output[i]);
        }
        return projected;
    }

#ifdef MOECLIPSE_JL_CUDA_ENCRYPT
    std::vector<Mpz> unit_powers(const Mpz &modulus, const std::vector<Mpz> &units) {
        const unsigned count = units.size();
        if (!public_modulus) {
            packed_modulus = modulus;
            power_count = count;
            public_modulus = std::make_unique<DeviceBuffer<WideLimbs>>(1);
            power_input = std::make_unique<DeviceBuffer<WideLimbs>>(count);
            power_output = std::make_unique<DeviceBuffer<WideLimbs>>(count);
            power_buffer.resize(count);
            const auto encoded = pack<2 * prime_bits>(modulus);
            require_cuda(cudaMemcpy(public_modulus->get(), &encoded, sizeof(encoded), cudaMemcpyHostToDevice));
        } else if (count != power_count || modulus != packed_modulus) {
            throw std::runtime_error("JL Cloud encryption session parameters changed");
        }
        #pragma omp parallel for schedule(static)
        for (unsigned i = 0; i < count; ++i) {
            power_buffer[i] = pack<2 * prime_bits>(units[i]);
        }
        const auto bytes = count * sizeof(WideLimbs);
        require_cuda(cudaMemcpy(power_input->get(), power_buffer.data(), bytes, cudaMemcpyHostToDevice));
        constexpr unsigned block = 128;
        raise_units<<<(count * power_threads + block - 1) / block, block>>>(
            public_modulus->get(), power_input->get(), power_output->get(), count, report.data);
        require_cuda(cudaGetLastError());
        require_cuda(cudaMemcpy(power_buffer.data(), power_output->get(), bytes, cudaMemcpyDeviceToHost));
        if (cgbn_error_report_check(report.data)) {
            throw std::runtime_error(cgbn_error_string(report.data));
        }
        std::vector<Mpz> powered(count);
        #pragma omp parallel for schedule(static)
        for (unsigned i = 0; i < count; ++i) {
            powered[i] = Imported(power_buffer[i]);
        }
        return powered;
    }
#endif

private:
    const Mpz &prime;
    DeviceBuffer<ProjectionKey> gpu_key;
    DeviceBuffer<Limbs> gpu_input, gpu_output;
    ErrorReport report;
    std::vector<Limbs> input, output;
    std::unique_ptr<DeviceBuffer<Limbs>> window;
#ifdef MOECLIPSE_JL_CUDA_ENCRYPT
    unsigned power_count = 0;
    Mpz packed_modulus;
    std::unique_ptr<DeviceBuffer<WideLimbs>> public_modulus, power_input, power_output;
    std::vector<WideLimbs> power_buffer;
#endif
};

GpuProjection::GpuProjection(const JoyeLibert::SecretKey &key, std::size_t count)
    : impl_(std::make_unique<Impl>(key, count)) {}

GpuProjection::~GpuProjection() = default;

std::vector<Mpz> GpuProjection::project(const std::vector<Mpz> &ciphertexts) {
    return impl_->project(ciphertexts);
}

#ifdef MOECLIPSE_JL_CUDA_ENCRYPT
std::vector<Mpz> GpuProjection::unit_powers(const Mpz &modulus, const std::vector<Mpz> &units) {
    return impl_->unit_powers(modulus, units);
}
#endif

}  // namespace moeclipse_jl
#else
int main() {
    try {
        std::vector<unsigned char> seed(32);
        std::ifstream entropy("/dev/urandom", std::ios::binary);
        if (!entropy.read(reinterpret_cast<char *>(seed.data()), seed.size())) {
            throw std::runtime_error("Cannot seed ephemeral probe key");
        }
        RandGen rng{Mpz(seed)};
        JoyeLibert jl(3072, 128);
        auto key = jl.keygen(rng);
        auto pk = jl.keygen(key);
        while (pk.N().nbits() < 3072) {
            key = jl.keygen(rng);
            pk = jl.keygen(key);
        }
        if (key.p().nbits() != prime_bits || key.r().nbits() > projection_exponent_bits) {
            throw std::runtime_error("Probe key differs from formal parameter widths");
        }
        moeclipse_jl::Decoder decoder(key);
        const moeclipse_jl::PublicGenerator generator(pk.N(), pk.y());
        constexpr unsigned maximum = 4096;
        std::vector<Mpz> messages(maximum), randomizers(maximum), encrypted(maximum), projected(maximum);
        for (unsigned i = 0; i < maximum; ++i) {
            messages[i] = rng.random_mpz(jl.cleartext_bound());
            randomizers[i] = rng.random_mpz(jl.encrypt_randomness_bound(pk));
        }
        messages[0] = 0UL;
        messages[1] = 1UL;
        Mpz::sub(messages[2], jl.cleartext_bound(), Mpz(1UL));
        #pragma omp parallel for schedule(static)
        for (unsigned i = 0; i < maximum; ++i) {
            const JoyeLibert::ClearText clear(jl, messages[i]);
            const auto native = jl.encrypt(pk, clear, randomizers[i]);
            encrypted[i] = moeclipse_jl::encrypt(pk.N(), pk.y(), messages[i], randomizers[i]);
            if (encrypted[i] != native || generator.encrypt(messages[i], randomizers[i]) != native) {
                std::terminate();
            }
        }
        verify_ciphertext_products(pk.N(), key.p(), encrypted);
        require_cuda(cudaFree(nullptr));
        for (unsigned count : {1024U, maximum}) {
            auto started = Clock::now();
            #pragma omp parallel for schedule(static)
            for (unsigned i = 0; i < count; ++i) {
                projected[i] = decoder.project(encrypted[i]);
            }
            const double cpu_project = elapsed(started);
            std::vector<Mpz> cpu_plain(count);
            started = Clock::now();
            #pragma omp parallel for schedule(static)
            for (unsigned i = 0; i < count; ++i) {
                cpu_plain[i] = decoder.recover(projected[i]);
            }
            const double cpu_recover = elapsed(started);
            if (!std::equal(cpu_plain.begin(), cpu_plain.end(), messages.begin())) {
                throw std::runtime_error("CPU decoding differs");
            }
            measure<8>(key, decoder, encrypted, projected, messages, count, cpu_project, cpu_recover);
            measure<16>(key, decoder, encrypted, projected, messages, count, cpu_project, cpu_recover);
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
#endif
