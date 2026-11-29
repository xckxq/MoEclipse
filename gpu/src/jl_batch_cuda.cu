#include "jl_batch_cuda.hpp"
#include "jl_eval.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include <cuda_runtime.h>
#include "cgbn/cgbn.h"

namespace moeclipse_jl {

namespace {

using BICYCL::Mpz;
constexpr unsigned modulus_bits = 3072;
#ifdef MOECLIPSE_JL_PUBLIC_WIDTH
constexpr unsigned threads = MOECLIPSE_JL_PUBLIC_WIDTH;
static_assert(threads == 8 || threads == 16 || threads == 32);
#else
constexpr unsigned threads = 16;
#endif
constexpr unsigned block = 128;
constexpr unsigned windows = 32;
constexpr unsigned digits = 16;
constexpr unsigned prime_bits = 1536;
#ifdef MOECLIPSE_JL_RECOVERY_WIDTH
constexpr unsigned recovery_width = MOECLIPSE_JL_RECOVERY_WIDTH;
#else
constexpr unsigned recovery_width = 8;
#endif
static_assert(recovery_width == 8 || recovery_width == 16 || recovery_width == 32);
// Montgomery arithmetic needs a whole number of limbs per cooperating thread.
// The modulus and secret exponent still have the original sizes.
constexpr unsigned recovery_granularity = 32 * recovery_width;
constexpr unsigned recovery_bits = (prime_bits + recovery_granularity - 1) / recovery_granularity
                                 * recovery_granularity;
constexpr unsigned projection_window_bits = 6;
constexpr unsigned projection_digits = 1U << projection_window_bits;
constexpr unsigned projection_windows = (prime_bits - 128 + projection_window_bits - 1) / projection_window_bits;
constexpr unsigned leaf_count = 256;
constexpr unsigned leaf_buckets = 512;
constexpr unsigned rank_count = 8;
constexpr unsigned input_count = 2048;
constexpr unsigned output_count = 1024;
constexpr unsigned a_chunk = 16;
constexpr unsigned a_partitions = input_count / a_chunk;
using Wide = cgbn_mem_t<modulus_bits>;
using Narrow = cgbn_mem_t<recovery_bits>;
using Context = cgbn_context_t<threads>;
using Environment = cgbn_env_t<Context, modulus_bits>;
using Big = Environment::cgbn_t;

struct Word {
    std::uint32_t limbs[4];
};

struct SignedWord {
    Word magnitude;
    std::uint32_t windows;
    bool negative;
};

struct PublicParameters {
    Wide modulus;
    Wide r_squared;
    Wide one;
    std::uint32_t inverse;
};

struct RecoveryKey {
    Narrow prime;
    Narrow r_squared;
    Narrow one;
    std::uint32_t inverse;
    std::uint8_t exponent[projection_windows];
};

__host__ __device__ unsigned leaf_slot(std::uint32_t value) {
    return (value * 0x9e3779b1U) >> 23;
}

template <unsigned width>
__global__ void recover_kernel(RecoveryKey *key, Narrow *input, Word *output,
                               Narrow *leaves, const int *slots, Narrow *corrections,
                               Narrow *scratch, unsigned count, unsigned *invalid, Narrow *debug,
                               cgbn_error_report_t *report) {
    const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) / width;
    if (index >= count) {
        return;
    }
    using C = cgbn_context_t<width>;
    using E = cgbn_env_t<C, recovery_bits>;
    C context(cgbn_report_monitor, report, index);
    E env(context);
    typename E::cgbn_t p, target, factor, base;
    const auto inverse = key->inverse;
    cgbn_load(env, p, &key->prime);
    cgbn_load(env, target, input + index);
    cgbn_load(env, factor, &key->r_squared);
    cgbn_mont_mul(env, base, target, factor, p, inverse);
    cgbn_load(env, target, &key->one);
    Narrow *window = scratch + (projection_digits + 4) * index;
    cgbn_store(env, window, target);
    cgbn_set(env, factor, target);
    for (unsigned d = 1; d < projection_digits; ++d) {
        cgbn_mont_mul(env, factor, factor, base, p, inverse);
        cgbn_store(env, window + d, factor);
    }
    cgbn_load(env, target, window + key->exponent[projection_windows - 1]);
    for (unsigned w = projection_windows - 1; w > 0; --w) {
        for (unsigned bit = 0; bit < projection_window_bits; ++bit) {
            cgbn_mont_sqr(env, target, target, p, inverse);
        }
        cgbn_load(env, factor, window + key->exponent[w - 1]);
        cgbn_mont_mul(env, target, target, factor, p, inverse);
    }
    if (debug) {
        cgbn_store(env, debug + index, target);
    }

    Word clear{};
    unsigned level = 4;
    Narrow *stack = window + projection_digits;
    const unsigned lane = threadIdx.x % width;
    constexpr unsigned group_mask = 0xffffffffU >> (32 - width);
    const unsigned mask = group_mask << ((threadIdx.x % warpSize) - lane);
    for (unsigned recovered = 0; recovered < 16; ++recovered) {
        while (level) {
            --level;
            cgbn_store(env, stack + level, target);
            #pragma unroll 1
            for (unsigned bit = 0; bit < (8U << level); ++bit) {
                typename E::cgbn_t squared;
                cgbn_mont_sqr(env, squared, target, p, inverse);
                cgbn_set(env, target, squared);
            }
        }
        // The exponentiation window is free once the subgroup projection finishes.
        // CGBN Montgomery products can retain a redundant residue below R.
        if (cgbn_compare(env, target, p) >= 0) {
            cgbn_sub(env, target, target, p);
        }
        cgbn_store(env, window, target);
        __syncwarp(mask);
        int value = -1;
        if (lane == 0) {
            const auto low = window->_limbs[0];
            unsigned slot = leaf_slot(low);
            value = slots[slot];
            while (value >= 0) {
                std::uint32_t delta = 0;
                for (unsigned j = 0; j < recovery_bits / 32; ++j) {
                    delta |= window->_limbs[j] ^ leaves[value]._limbs[j];
                }
                if (delta == 0) {
                    break;
                }
                slot = (slot + 1) & (leaf_buckets - 1);
                value = slots[slot];
            }
        }
        value = __shfl_sync(mask, value, 0, width);
        if (value < 0) {
            unsigned winner = 0;
            if (lane == 0) {
                const unsigned error = ((index + 1) << 8) | (recovered + 1);
                winner = atomicCAS(invalid, 0U, error) == 0;
            }
            if (__shfl_sync(mask, winner, 0, width) && debug) {
                cgbn_store(env, debug + count, target);
            }
            return;
        }
        clear.limbs[recovered / 4] |= static_cast<unsigned>(value) << ((recovered % 4) * 8);
        const auto done = recovered + 1;
        if (done == 16) {
            break;
        }
        level = __ffs(done) - 1;
        const unsigned half = 1U << level;
        __syncwarp(mask);
        cgbn_load(env, target, stack + level);
        for (unsigned i = 0; i < half; ++i) {
            const unsigned at = done - half + i;
            const auto byte = (clear.limbs[at / 4] >> (8 * (at % 4))) & 255;
            cgbn_load(env, factor, corrections + (16 - 2 * half + i) * leaf_count + byte);
            cgbn_mont_mul(env, target, target, factor, p, inverse);
        }
    }
    if (lane == 0) {
        output[index] = clear;
    }
}

__global__ void encrypt_kernel(PublicParameters *key, Wide *table, const Word *messages,
                               Wide *units, Wide *products, bool device_products, Wide *result,
                               unsigned count, unsigned *unchanged, cgbn_error_report_t *report) {
    const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) / threads;
    if (index >= count) {
        return;
    }
    Context context(cgbn_report_monitor, report, index);
    Environment env(context);
    Big n, square, value, factor;
    const auto inverse = key->inverse;
    cgbn_load(env, n, &key->modulus);
    cgbn_load(env, square, &key->r_squared);
    cgbn_load(env, value, units + index);
    cgbn_mont_mul(env, value, value, square, n, inverse);
    for (unsigned i = 0; i < 128; ++i) {
        cgbn_mont_sqr(env, value, value, n, inverse);
    }
    for (unsigned limb = 0; limb < 4; ++limb) {
        const auto word = messages[index].limbs[limb];
        for (unsigned nibble = 0; nibble < 8; ++nibble) {
            const unsigned digit = (word >> (4 * nibble)) & 15;
            cgbn_load(env, factor, table + (8 * limb + nibble) * digits + digit);
            cgbn_mont_mul(env, value, value, factor, n, inverse);
        }
    }
    if (products) {
        cgbn_load(env, factor, products + index);
        if (!device_products) {
            cgbn_mont_mul(env, factor, factor, square, n, inverse);
        }
        cgbn_mont_mul(env, value, value, factor, n, inverse);
        if (unchanged && cgbn_compare(env, value, factor) == 0 && threadIdx.x % threads == 0) {
            atomicAdd(unchanged, 1U);
        }
    }
    cgbn_mont2bn(env, value, value, n, inverse);
    cgbn_store(env, result + index, value);
}

__device__ unsigned coefficient_digit(const SignedWord &value, unsigned window) {
    return (value.magnitude.limbs[window / 8] >> (4 * (window % 8))) & (digits - 1);
}

__global__ void make_a_table(PublicParameters *key, Wide *input, Wide *powers,
                             cgbn_error_report_t *report) {
    const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) / threads;
    if (index >= input_count) {
        return;
    }
    Context context(cgbn_report_monitor, report, index);
    Environment env(context);
    Big n, factor, base, value;
    cgbn_load(env, n, &key->modulus);
    cgbn_load(env, factor, &key->r_squared);
    cgbn_load(env, base, input + index);
    cgbn_mont_mul(env, base, base, factor, n, key->inverse);
    cgbn_set(env, value, base);
    for (unsigned digit = 1; digit < digits; ++digit) {
        cgbn_store(env, powers + index * digits + digit, value);
        if (digit + 1 < digits) {
            cgbn_mont_mul(env, value, value, base, n, key->inverse);
        }
    }
}

__global__ void a_partials(PublicParameters *key, const SignedWord *coefficients, Wide *powers,
                           Wide *partials, cgbn_error_report_t *report) {
    const unsigned group = (blockIdx.x * blockDim.x + threadIdx.x) / threads;
    if (group >= rank_count * a_partitions) {
        return;
    }
    const unsigned rank = group / a_partitions;
    const unsigned start = (group % a_partitions) * a_chunk;
    const auto *row = coefficients + rank * input_count;
    unsigned windows_used = 0;
    for (unsigned i = 0; i < a_chunk; ++i) {
        windows_used = max(windows_used, row[start + i].windows);
    }
    Context context(cgbn_report_monitor, report, group);
    Environment env(context);
    Big n, plus, minus, lift, factor;
    const auto inverse = key->inverse;
    cgbn_load(env, n, &key->modulus);
    cgbn_load(env, plus, &key->one);
    cgbn_set(env, minus, plus);
    cgbn_set(env, lift, plus);
    for (unsigned w = windows_used; w > 0; --w) {
        if (w != windows_used) {
            for (unsigned bit = 0; bit < 4; ++bit) {
                cgbn_mont_sqr(env, plus, plus, n, inverse);
                cgbn_mont_sqr(env, minus, minus, n, inverse);
            }
        }
        for (unsigned i = 0; i < a_chunk; ++i) {
            const auto &coef = row[start + i];
            const auto digit = coefficient_digit(coef, w - 1);
            auto *entries = powers + (start + i) * digits;
            if (digit) {
                cgbn_load(env, factor, entries + digit);
                if (coef.negative) {
                    cgbn_mont_mul(env, minus, minus, factor, n, inverse);
                } else {
                    cgbn_mont_mul(env, plus, plus, factor, n, inverse);
                }
            }
            if (w == 1 && coef.negative) {
                cgbn_load(env, factor, entries + 1);
                cgbn_mont_mul(env, lift, lift, factor, n, inverse);
            }
        }
    }
    cgbn_store(env, partials + 3 * group, plus);
    cgbn_store(env, partials + 3 * group + 1, minus);
    cgbn_store(env, partials + 3 * group + 2, lift);
}

__global__ void combine_a(PublicParameters *key, Wide *partials, Wide *output,
                          cgbn_error_report_t *report) {
    const unsigned rank = (blockIdx.x * blockDim.x + threadIdx.x) / threads;
    if (rank >= rank_count) {
        return;
    }
    Context context(cgbn_report_monitor, report, rank);
    Environment env(context);
    Big n, plus, minus, lift, factor;
    const auto inverse = key->inverse;
    cgbn_load(env, n, &key->modulus);
    cgbn_load(env, plus, &key->one);
    cgbn_set(env, minus, plus);
    cgbn_set(env, lift, plus);
    for (unsigned i = 0; i < a_partitions; ++i) {
        auto *part = partials + 3 * (rank * a_partitions + i);
        cgbn_load(env, factor, part);
        cgbn_mont_mul(env, plus, plus, factor, n, inverse);
        cgbn_load(env, factor, part + 1);
        cgbn_mont_mul(env, minus, minus, factor, n, inverse);
        cgbn_load(env, factor, part + 2);
        cgbn_mont_mul(env, lift, lift, factor, n, inverse);
    }
    // Restore the canonical exponent 2^128-a for each negative coefficient.
    for (unsigned i = 0; i < 128; ++i) {
        cgbn_mont_sqr(env, lift, lift, n, inverse);
    }
    cgbn_mont_mul(env, plus, plus, lift, n, inverse);
    cgbn_mont2bn(env, plus, plus, n, inverse);
    cgbn_mont2bn(env, minus, minus, n, inverse);
    cgbn_store(env, output + 2 * rank, plus);
    cgbn_store(env, output + 2 * rank + 1, minus);
}

__global__ void make_b_table(PublicParameters *key, Wide *bases, Wide *powers,
                             unsigned b_windows, cgbn_error_report_t *report) {
    const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) / threads;
    if (index >= 2 * rank_count * b_windows) {
        return;
    }
    Context context(cgbn_report_monitor, report, index);
    Environment env(context);
    Big n, factor, base, value;
    const auto inverse = key->inverse;
    cgbn_load(env, n, &key->modulus);
    cgbn_load(env, factor, &key->r_squared);
    cgbn_load(env, base, bases + index / b_windows);
    cgbn_mont_mul(env, base, base, factor, n, inverse);
    for (unsigned bit = 0; bit < 4 * (index % b_windows); ++bit) {
        cgbn_mont_sqr(env, base, base, n, inverse);
    }
    cgbn_set(env, value, base);
    for (unsigned digit = 1; digit < digits; ++digit) {
        cgbn_store(env, powers + index * digits + digit, value);
        if (digit + 1 < digits) {
            cgbn_mont_mul(env, value, value, base, n, inverse);
        }
    }
}

__global__ void compute_b(PublicParameters *key, const SignedWord *coefficients, Wide *lifts,
                          Wide *powers, Wide *output, unsigned b_windows,
                          cgbn_error_report_t *report) {
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / threads;
    if (row >= output_count) {
        return;
    }
    Context context(cgbn_report_monitor, report, row);
    Environment env(context);
    Big n, result, factor;
    const auto inverse = key->inverse;
    cgbn_load(env, n, &key->modulus);
    cgbn_load(env, result, &key->one);
    for (unsigned rank = 0; rank < rank_count; ++rank) {
        const auto &value = coefficients[row * rank_count + rank];
        const unsigned base = 2 * rank + value.negative;
        for (unsigned w = 0; w < value.windows; ++w) {
            const auto digit = coefficient_digit(value, w);
            if (digit) {
                cgbn_load(env, factor, powers + (base * b_windows + w) * digits + digit);
                cgbn_mont_mul(env, result, result, factor, n, inverse);
            }
        }
        if (value.negative) {
            cgbn_load(env, factor, lifts + rank);
            cgbn_mont_mul(env, result, result, factor, n, inverse);
        }
    }
    cgbn_store(env, output + row, result);
}

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
}

class Stream {
public:
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
    cudaStream_t handle{};
};

class Report {
public:
    Report() { check(cgbn_error_report_alloc(&data)); }
    ~Report() { cgbn_error_report_free(data); }
    cgbn_error_report_t *data = nullptr;
};

template <typename T>
class Buffers {
public:
    explicit Buffers(std::size_t count, bool pin_host = true) : bytes_(count * sizeof(T)) {
        if (!bytes_) {
            return;
        }
        check(cudaMalloc(&device, bytes_));
        if (pin_host) {
            const auto status = cudaMallocHost(&host, bytes_);
            if (status != cudaSuccess) {
                cudaFree(device);
                check(status);
            }
        }
    }

    ~Buffers() {
        if (host) {
            explicit_bzero(host, bytes_);
            cudaFreeHost(host);
        }
        cudaFree(device);
    }

    void upload(std::size_t count, cudaStream_t stream) {
        check(cudaMemcpyAsync(device, host, count * sizeof(T), cudaMemcpyHostToDevice, stream));
    }

    void download(std::size_t count, cudaStream_t stream) {
        check(cudaMemcpyAsync(host, device, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }

    void clear(cudaStream_t stream) {
        if (bytes_) {
            cudaMemsetAsync(device, 0, bytes_, stream);
        }
    }

    T *device = nullptr;
    T *host = nullptr;

private:
    std::size_t bytes_;
};

template <typename T>
T pack(const Mpz &value) {
    T output{};
    if (value < 0UL || value.nbits() > sizeof(output._limbs) * 8) {
        throw std::runtime_error("JL GPU integer exceeds its encoded width");
    }
    mpz_export(output._limbs, nullptr, -1, sizeof(std::uint32_t), 0, 0,
               static_cast<mpz_srcptr>(value));
    return output;
}

Word pack_word(const Mpz &value) {
    Word output{};
    if (value < 0UL || value.nbits() > 128) {
        throw std::runtime_error("JL GPU message exceeds 128 bits");
    }
    mpz_export(output.limbs, nullptr, -1, sizeof(std::uint32_t), 0, 0,
               static_cast<mpz_srcptr>(value));
    return output;
}

struct Imported : Mpz {
    template <std::uint32_t bits>
    explicit Imported(const cgbn_mem_t<bits> &value) {
        mpz_import(mpz_, bits / 32, -1, sizeof(std::uint32_t), 0, 0, value._limbs);
    }

    explicit Imported(const Word &value) {
        mpz_import(mpz_, 4, -1, sizeof(std::uint32_t), 0, 0, value.limbs);
    }
};

Mpz montgomery(const Mpz &value, const Mpz &modulus, unsigned bits = modulus_bits) {
    Mpz scaled;
    Mpz::mulby2k(scaled, value, bits);
    Mpz::mod(scaled, scaled, modulus);
    return scaled;
}

Mpz product(const Mpz &left, const Mpz &right, const Mpz &modulus) {
    Mpz result;
    Mpz::mul(result, left, right);
    Mpz::mod(result, result, modulus);
    return result;
}

std::uint32_t mont_inverse(std::uint32_t low_word) {
    std::uint32_t inverse = 1;
    for (unsigned i = 0; i < 5; ++i) {
        inverse *= 2 - low_word * inverse;
    }
    return 0U - inverse;
}

struct EvalState {
    Buffers<SignedWord> a{rank_count * input_count}, b{output_count * rank_count};
    Buffers<Wide> inputs{input_count}, a_table{input_count * digits, false};
    Buffers<Wide> partials{3 * rank_count * a_partitions, false}, a_result{2 * rank_count};
    Buffers<Wide> b_bases{2 * rank_count}, b_lifts{rank_count};
    Buffers<Wide> b_table{2 * rank_count * windows * digits, false};
    unsigned b_windows = 0;
    bool ready_b = false;

    void clear(cudaStream_t stream) {
        a.clear(stream);
        b.clear(stream);
        inputs.clear(stream);
        a_table.clear(stream);
        partials.clear(stream);
        a_result.clear(stream);
        b_bases.clear(stream);
        b_lifts.clear(stream);
        b_table.clear(stream);
    }
};

SignedWord pack_coefficient(const Exponent &value) {
    return {pack_word(value.magnitude), static_cast<unsigned>((value.magnitude.nbits() + 3) / 4), value.complement};
}

}  // namespace

class GpuEncryptor::Impl {
public:
    Impl(const Mpz &modulus, const Mpz &generator, std::size_t capacity)
        : modulus_(modulus), limit(capacity), key(1), table(windows * digits), messages(capacity),
          units(capacity), products(capacity), result(capacity), unchanged(1) {
        if (modulus.nbits() != modulus_bits || !modulus.tstbit(0) ||
            generator <= 0UL || generator >= modulus || !capacity) {
            throw std::runtime_error("Invalid JL GPU encryption parameters");
        }
        const auto n = pack<Wide>(modulus);
        const Mpz one = montgomery(Mpz(1UL), modulus);
        key.host[0] = {n, pack<Wide>(montgomery(one, modulus)), pack<Wide>(one), mont_inverse(n._limbs[0])};
        auto base = generator;
        for (unsigned w = 0; w < windows; ++w) {
            auto value = one;
            for (unsigned d = 0; d < digits; ++d) {
                table.host[w * digits + d] = pack<Wide>(value);
                value = product(value, base, modulus);
            }
            for (unsigned bit = 0; bit < 4; ++bit) {
                base = product(base, base, modulus);
            }
        }
        key.upload(1, stream.handle);
        table.upload(windows * digits, stream.handle);
        check(cudaStreamSynchronize(stream.handle));
    }

    ~Impl() {
        messages.clear(stream.handle);
        units.clear(stream.handle);
        products.clear(stream.handle);
        result.clear(stream.handle);
        if (evaluation) {
            evaluation->clear(stream.handle);
        }
        cudaStreamSynchronize(stream.handle);
    }

    std::vector<Mpz> run(const std::vector<Mpz> &words, const std::vector<Mpz> &fresh,
                         const std::vector<Mpz> *evaluated, std::size_t *changed = nullptr) {
        const unsigned count = words.size();
        if (!count || count > limit || count != fresh.size() || (evaluated && evaluated->size() != count)) {
            throw std::runtime_error("Invalid JL GPU encryption batch size");
        }
        const bool from_device = changed != nullptr;
        if (from_device && (!evaluation || !evaluation->ready_b || count != output_count)) {
            throw std::runtime_error("JL GPU output mask has no fresh evaluation");
        }
        for (unsigned i = 0; i < count; ++i) {
            messages.host[i] = pack_word(words[i]);
            units.host[i] = pack<Wide>(fresh[i]);
            if (evaluated) {
                products.host[i] = pack<Wide>((*evaluated)[i]);
            }
        }
        messages.upload(count, stream.handle);
        units.upload(count, stream.handle);
        if (evaluated) {
            products.upload(count, stream.handle);
        }
        if (from_device) {
            unchanged.clear(stream.handle);
        }
        encrypt_kernel<<<(count * threads + block - 1) / block, block, 0, stream.handle>>>(
            key.device, table.device, messages.device, units.device,
            evaluated || from_device ? products.device : nullptr, from_device,
            result.device, count, from_device ? unchanged.device : nullptr, report.data);
        check(cudaGetLastError());
        result.download(count, stream.handle);
        if (from_device) {
            unchanged.download(1, stream.handle);
        }
        finish();
        if (from_device) {
            *changed = count - unchanged.host[0];
            evaluation->ready_b = false;
        }
        std::vector<Mpz> ciphertexts;
        ciphertexts.reserve(count);
        for (unsigned i = 0; i < count; ++i) {
            ciphertexts.emplace_back(Imported(result.host[i]));
        }
        return ciphertexts;
    }

    void load_factors(const std::vector<Exponent> &a, const std::vector<Exponent> &b) {
        if (a.size() != rank_count * input_count || b.size() != output_count * rank_count || limit != output_count) {
            throw std::runtime_error("Unexpected JL GPU factor shape");
        }
        if (!evaluation) {
            evaluation = std::make_unique<EvalState>();
        }
        auto &e = *evaluation;
        e.b_windows = 1;
        e.ready_b = false;
        for (std::size_t i = 0; i < a.size(); ++i) {
            e.a.host[i] = pack_coefficient(a[i]);
        }
        for (std::size_t i = 0; i < b.size(); ++i) {
            e.b.host[i] = pack_coefficient(b[i]);
            e.b_windows = std::max(e.b_windows, e.b.host[i].windows);
        }
        e.a.upload(a.size(), stream.handle);
        e.b.upload(b.size(), stream.handle);
        finish();
    }

    std::vector<Mpz> evaluate_a(const std::vector<Mpz> &ciphertexts) {
        if (!evaluation || ciphertexts.size() != input_count) {
            throw std::runtime_error("JL GPU input ciphertext shape mismatch");
        }
        auto &e = *evaluation;
        e.ready_b = false;
        for (unsigned i = 0; i < input_count; ++i) {
            e.inputs.host[i] = pack<Wide>(ciphertexts[i]);
        }
        e.inputs.upload(input_count, stream.handle);
        make_a_table<<<(input_count * threads + block - 1) / block, block, 0, stream.handle>>>(
            key.device, e.inputs.device, e.a_table.device, report.data);
        check(cudaGetLastError());
        a_partials<<<(rank_count * a_partitions * threads + block - 1) / block, block, 0, stream.handle>>>(
            key.device, e.a.device, e.a_table.device, e.partials.device, report.data);
        check(cudaGetLastError());
        combine_a<<<(rank_count * threads + block - 1) / block, block, 0, stream.handle>>>(
            key.device, e.partials.device, e.a_result.device, report.data);
        check(cudaGetLastError());
        e.a_result.download(2 * rank_count, stream.handle);
        finish();
        std::vector<Mpz> output;
        output.reserve(rank_count);
        for (unsigned rank = 0; rank < rank_count; ++rank) {
            Mpz inverse;
            Mpz::mod_inverse(inverse, Imported(e.a_result.host[2 * rank + 1]), modulus_);
            output.push_back(product(Imported(e.a_result.host[2 * rank]), inverse, modulus_));
        }
        return output;
    }

    void evaluate_b(const std::vector<Mpz> &rank_ciphertexts) {
        if (!evaluation || rank_ciphertexts.size() != rank_count) {
            throw std::runtime_error("JL GPU rank ciphertext shape mismatch");
        }
        auto &e = *evaluation;
        const auto full_ring = ring();
        for (unsigned rank = 0; rank < rank_count; ++rank) {
            const auto &ciphertext = rank_ciphertexts[rank];
            Mpz inverse, lifted;
            Mpz::mod_inverse(inverse, ciphertext, modulus_);
            Mpz::pow_mod(lifted, ciphertext, full_ring, modulus_);
            e.b_bases.host[2 * rank] = pack<Wide>(ciphertext);
            e.b_bases.host[2 * rank + 1] = pack<Wide>(inverse);
            e.b_lifts.host[rank] = pack<Wide>(montgomery(lifted, modulus_));
        }
        e.b_bases.upload(2 * rank_count, stream.handle);
        e.b_lifts.upload(rank_count, stream.handle);
        make_b_table<<<(2 * rank_count * e.b_windows * threads + block - 1) / block, block, 0, stream.handle>>>(
            key.device, e.b_bases.device, e.b_table.device, e.b_windows, report.data);
        check(cudaGetLastError());
        compute_b<<<(output_count * threads + block - 1) / block, block, 0, stream.handle>>>(
            key.device, e.b.device, e.b_lifts.device, e.b_table.device, products.device, e.b_windows, report.data);
        check(cudaGetLastError());
        // The next mask operation consumes this result on the same stream.
        e.ready_b = true;
    }

private:
    void finish() {
        check(cudaStreamSynchronize(stream.handle));
        if (cgbn_error_report_check(report.data)) {
            throw std::runtime_error(cgbn_error_string(report.data));
        }
    }

    Mpz modulus_;
    std::size_t limit;
    Stream stream;
    Report report;
    Buffers<PublicParameters> key;
    Buffers<Wide> table;
    Buffers<Word> messages;
    Buffers<Wide> units, products, result;
    Buffers<unsigned> unchanged;
    std::unique_ptr<EvalState> evaluation;
};

GpuEncryptor::GpuEncryptor(const Mpz &modulus, const Mpz &generator, std::size_t capacity)
    : impl_(std::make_unique<Impl>(modulus, generator, capacity)) {}

GpuEncryptor::~GpuEncryptor() = default;

std::vector<Mpz> GpuEncryptor::encrypt(const std::vector<Mpz> &messages, const std::vector<Mpz> &units,
                                       const std::vector<Mpz> *products) {
    return impl_->run(messages, units, products);
}

void GpuEncryptor::load_factors(const std::vector<Exponent> &a, const std::vector<Exponent> &b) {
    impl_->load_factors(a, b);
}

std::vector<Mpz> GpuEncryptor::evaluate_a(const std::vector<Mpz> &ciphertexts) {
    return impl_->evaluate_a(ciphertexts);
}

void GpuEncryptor::evaluate_b(const std::vector<Mpz> &rank_ciphertexts) {
    impl_->evaluate_b(rank_ciphertexts);
}

std::vector<Mpz> GpuEncryptor::encrypt_evaluated(const std::vector<Mpz> &messages, const std::vector<Mpz> &units,
                                                 std::size_t &changed) {
    return impl_->run(messages, units, nullptr, &changed);
}

class GpuRecover::Impl {
public:
    Impl(const BICYCL::JoyeLibert::SecretKey &secret, std::size_t capacity)
        : prime(secret.p()), exponent(secret.r()), limit(capacity),
          diagnose(std::getenv("MOECLIPSE_JL_CHECK_GPU") != nullptr), key(1), input(capacity), output(capacity),
          leaves(leaf_count), slots(leaf_buckets), corrections(15 * leaf_count),
          scratch(capacity * (projection_digits + 4), false), invalid(1), debug(diagnose ? capacity + 1 : 0) {
        if (prime.nbits() != prime_bits || secret.r().nbits() > prime_bits - 128 || !capacity) {
            throw std::runtime_error("Invalid JL GPU recovery parameters");
        }
        const Mpz one = montgomery(Mpz(1UL), prime, recovery_bits);
        auto &parameters = key.host[0];
        parameters.prime = pack<Narrow>(prime);
        parameters.r_squared = pack<Narrow>(montgomery(one, prime, recovery_bits));
        parameters.one = pack<Narrow>(one);
        parameters.inverse = mont_inverse(parameters.prime._limbs[0]);
        for (unsigned w = 0; w < projection_windows; ++w) {
            parameters.exponent[w] =
                secret.r().extract_bits(projection_window_bits * (w + 1) - 1, projection_window_bits);
        }
        auto inverse_base = secret.D();
        for (unsigned w = 0; w < 15; ++w) {
            auto value = one;
            for (unsigned d = 0; d < leaf_count; ++d) {
                corrections.host[w * leaf_count + d] = pack<Narrow>(value);
                value = product(value, inverse_base, prime);
            }
            for (unsigned bit = 0; bit < 8; ++bit) {
                inverse_base = product(inverse_base, inverse_base, prime);
            }
        }
        Mpz leaf_base;
        Mpz::mod_inverse(leaf_base, inverse_base, prime);
        auto value = one;
        std::fill_n(slots.host, leaf_buckets, -1);
        for (unsigned d = 0; d < leaf_count; ++d) {
            leaves.host[d] = pack<Narrow>(value);
            auto slot = leaf_slot(leaves.host[d]._limbs[0]);
            while (slots.host[slot] >= 0) {
                slot = (slot + 1) & (leaf_buckets - 1);
            }
            slots.host[slot] = d;
            value = product(value, leaf_base, prime);
        }
        key.upload(1, stream.handle);
        leaves.upload(leaf_count, stream.handle);
        slots.upload(leaf_buckets, stream.handle);
        corrections.upload(15 * leaf_count, stream.handle);
        check(cudaStreamSynchronize(stream.handle));
    }

    ~Impl() {
        key.clear(stream.handle);
        input.clear(stream.handle);
        output.clear(stream.handle);
        leaves.clear(stream.handle);
        slots.clear(stream.handle);
        corrections.clear(stream.handle);
        scratch.clear(stream.handle);
        debug.clear(stream.handle);
        cudaStreamSynchronize(stream.handle);
    }

    std::vector<Mpz> run(const std::vector<Mpz> &ciphertexts) {
        const unsigned count = ciphertexts.size();
        if (!count || count > limit) {
            throw std::runtime_error("Invalid JL GPU recovery batch size");
        }
        Mpz reduced;
        for (unsigned i = 0; i < count; ++i) {
            Mpz::mod(reduced, ciphertexts[i], prime);
            input.host[i] = pack<Narrow>(reduced);
        }
        input.upload(count, stream.handle);
        invalid.clear(stream.handle);
        recover_kernel<recovery_width><<<(count * recovery_width + block - 1) / block, block, 0, stream.handle>>>(
            key.device, input.device, output.device, leaves.device, slots.device, corrections.device,
            scratch.device, count, invalid.device, diagnose ? debug.device : nullptr, report.data);
        check(cudaGetLastError());
        output.download(count, stream.handle);
        invalid.download(1, stream.handle);
        if (diagnose) {
            debug.download(count + 1, stream.handle);
        }
        check(cudaStreamSynchronize(stream.handle));
        if (cgbn_error_report_check(report.data)) {
            throw std::runtime_error(cgbn_error_string(report.data));
        }
        if (invalid.host[0]) {
            std::string detail;
            const auto at = (invalid.host[0] >> 8) - 1;
            const auto digit = invalid.host[0] & 255;
            if (diagnose) {
                Mpz projection;
                Mpz::pow_mod(projection, ciphertexts[at], exponent, prime);
                const bool projection_match = Imported(debug.host[at]) == montgomery(projection, prime, recovery_bits);
                Mpz power(0UL), leaf;
                power.setbit(120);
                Mpz::pow_mod(leaf, projection, power, prime);
                const auto actual_leaf = Imported(debug.host[count]);
                bool host_match = false;
                auto slot = leaf_slot(debug.host[count]._limbs[0]);
                while (slots.host[slot] >= 0) {
                    if (Imported(leaves.host[slots.host[slot]]) == actual_leaf) {
                        host_match = true;
                        break;
                    }
                    slot = (slot + 1) & (leaf_buckets - 1);
                }
                detail = " (projection " + std::to_string(projection_match) + ", first leaf " +
                         std::to_string(actual_leaf == montgomery(leaf, prime, recovery_bits)) +
                         ", host lookup " + std::to_string(host_match) + ')';
            }
            throw std::runtime_error("JL GPU recovery found a value outside the message subgroup at digit " +
                                     std::to_string(digit) + detail);
        }
        std::vector<Mpz> shares;
        shares.reserve(count);
        for (unsigned i = 0; i < count; ++i) {
            shares.emplace_back(Imported(output.host[i]));
        }
        return shares;
    }

private:
    const Mpz &prime;
    const Mpz &exponent;
    std::size_t limit;
    bool diagnose;
    Stream stream;
    Report report;
    Buffers<RecoveryKey> key;
    Buffers<Narrow> input;
    Buffers<Word> output;
    Buffers<Narrow> leaves;
    Buffers<int> slots;
    Buffers<Narrow> corrections, scratch;
    Buffers<unsigned> invalid;
    Buffers<Narrow> debug;
};

GpuRecover::GpuRecover(const BICYCL::JoyeLibert::SecretKey &key, std::size_t count)
    : impl_(std::make_unique<Impl>(key, count)) {}

GpuRecover::~GpuRecover() = default;

std::vector<Mpz> GpuRecover::decrypt(const std::vector<Mpz> &ciphertexts) {
    return impl_->run(ciphertexts);
}

}  // namespace moeclipse_jl
