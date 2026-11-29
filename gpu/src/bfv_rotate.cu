#include "bfv_rotate.hpp"

namespace moeclipse_gpu {
namespace {

using troy::utils::ConstSlice;
using troy::utils::MultiplyUint64Operand;
using troy::utils::NTTTables;
using troy::utils::add_uint64_mod;
using troy::utils::multiply_uint64operand_mod;
using troy::utils::multiply_uint64operand_mod_lazy;

constexpr unsigned degree = rotation_degree;
constexpr unsigned digits = rotation_digits;
constexpr unsigned moduli = rotation_key_moduli;
constexpr unsigned degree_log = 13;
constexpr unsigned outer_layers = 4;
constexpr unsigned segment = degree >> outer_layers;
constexpr unsigned columns = segment >> outer_layers;
static_assert(degree == 1 << degree_log);

__device__ std::uint64_t rotated_coefficient(const std::uint64_t *poly, unsigned position,
                                             unsigned inverse_element, std::uint64_t modulus) {
    // Gather the inverse permutation in Z[X]/(X^N + 1).
    const unsigned source = (position * inverse_element) & (2 * degree - 1);
    const auto value = poly[source & (degree - 1)];
    return (source & degree) && value ? modulus - value : value;
}

template <bool inverse, bool first_pass>
__global__ void transform_switch_polynomials(const RotationItem *items, unsigned element,
                                              std::uint64_t *polynomials,
                                              ConstSlice<NTTTables> tables) {
    __shared__ std::uint64_t values[segment];
    constexpr unsigned poly_count = inverse ? 2 * moduli : digits * moduli;
    const unsigned poly = blockIdx.y;
    const auto &table = tables[poly % moduli];
    const auto &modulus = table.modulus();
    const auto twice = 2 * modulus.value();
    const auto roots = inverse ? table.inv_root_powers() : table.root_powers();
    const unsigned first = threadIdx.x;
    const unsigned second = first + segment / 2;
    constexpr bool strided = first_pass != inverse;
    const unsigned base = blockIdx.x * (strided ? columns : segment);
    const unsigned x_index = base + (strided ? (first / columns) * segment + first % columns : first);
    const unsigned y_index = x_index + (strided ? degree / 2 : segment / 2);
    auto *data = polynomials + (blockIdx.z * poly_count + poly) * degree;
    if constexpr (!inverse && first_pass) {
        const unsigned digit = poly / moduli;
        const auto source_modulus = tables[digit].modulus().value();
        const auto *source = items[blockIdx.z].input + (digits + digit) * degree;
        auto x = rotated_coefficient(source, x_index, element, source_modulus);
        auto y = rotated_coefficient(source, y_index, element, source_modulus);
        if (source_modulus > modulus.value()) {
            x = modulus.reduce(x);
            y = modulus.reduce(y);
        }
        values[first] = x;
        values[second] = y;
    } else {
        values[first] = data[x_index];
        values[second] = data[y_index];
    }
    __syncthreads();

    constexpr unsigned first_layer = first_pass ? 0 : (inverse ? degree_log - outer_layers : outer_layers);
    constexpr unsigned end_layer = first_pass ? (inverse ? degree_log - outer_layers : outer_layers) : degree_log;
    #pragma unroll
    for (unsigned layer = first_layer; layer < end_layer; ++layer) {
        const unsigned global_gap = inverse ? 1 << layer : degree >> (layer + 1);
        const unsigned gap = strided ? global_gap / segment * columns : global_gap;
        const unsigned group = first / gap;
        const unsigned i = 2 * group * gap + first % gap;
        const unsigned root_group = strided ? group : group + base / (2 * global_gap);
        const unsigned root_index = (inverse ? degree - (degree >> layer) + 1 : 1 << layer) + root_group;
        const auto x = values[i];
        const auto y = values[i + gap];
        if constexpr (inverse) {
            const auto sum = x + y;
            values[i] = sum >= twice ? sum - twice : sum;
            values[i + gap] = multiply_uint64operand_mod_lazy(x + twice - y, roots[root_index], modulus);
        } else {
            const auto u = x >= twice ? x - twice : x;
            const auto v = multiply_uint64operand_mod_lazy(y, roots[root_index], modulus);
            values[i] = u + v;
            values[i + gap] = u + twice - v;
        }
        __syncthreads();
    }

    auto x = values[first];
    auto y = values[second];
    if constexpr (!first_pass) {
        if constexpr (inverse) {
            const auto scale = table.inv_degree_modulo();
            x = multiply_uint64operand_mod(x, scale, modulus);
            y = multiply_uint64operand_mod(y, scale, modulus);
        } else {
            x -= x >= twice ? twice : 0;
            y -= y >= twice ? twice : 0;
            x -= x >= modulus.value() ? modulus.value() : 0;
            y -= y >= modulus.value() ? modulus.value() : 0;
        }
    }
    data[x_index] = x;
    data[y_index] = y;
}

__device__ void add_product(std::uint64_t (&sum)[2], std::uint64_t x, std::uint64_t y) {
    const auto low = x * y;
    sum[0] += low;
    sum[1] += __umul64hi(x, y) + (sum[0] < low);
}

__device__ void multiply_switch_at(const std::uint64_t *input, unsigned stride, std::uint64_t *output,
                                    unsigned index, ConstSlice<const std::uint64_t *> keys, const troy::Modulus &modulus) {
    std::uint64_t first[2] = {0, 0};
    std::uint64_t second[2] = {0, 0};
    // Four products fit in 128 bits, including lazy NTT residues below 4q.
    #pragma unroll
    for (unsigned digit = 0; digit < digits; ++digit) {
        const auto value = input[digit * stride];
        const auto *key = keys[digit] + index;
        add_product(first, value, key[0]);
        add_product(second, value, key[moduli * degree]);
    }
    output[0] = modulus.reduce_uint128_limbs(ConstSlice<std::uint64_t>(first, 2, true, nullptr));
    output[moduli * degree] = modulus.reduce_uint128_limbs(ConstSlice<std::uint64_t>(second, 2, true, nullptr));
}

#ifdef MOECLIPSE_BFV_FUSED_SWITCH_MAC
__global__ void finish_ntt_and_multiply_switch(const std::uint64_t *expanded, std::uint64_t *products,
                                               ConstSlice<const std::uint64_t *> keys, ConstSlice<NTTTables> tables) {
    constexpr unsigned digit_threads = segment / digits;
    __shared__ std::uint64_t values[digits * segment];
    const unsigned digit = threadIdx.x / digit_threads;
    const unsigned lane = threadIdx.x % digit_threads;
    const unsigned modulus_index = blockIdx.y;
    const unsigned base = blockIdx.x * segment;
    const unsigned index = modulus_index * degree + base;
    const auto *input = expanded + blockIdx.z * rotation_expanded_words + digit * moduli * degree + index;
    auto *local = values + digit * segment;
    const auto &table = tables[modulus_index];
    const auto &modulus = table.modulus();
    const auto twice = 2 * modulus.value();
    const auto roots = table.root_powers();
    #pragma unroll
    for (unsigned i = lane; i < segment; i += digit_threads) {
        local[i] = input[i];
    }
    __syncthreads();

    #pragma unroll
    for (unsigned layer = outer_layers; layer < degree_log; ++layer) {
        const unsigned gap = degree >> (layer + 1);
        #pragma unroll
        for (unsigned butterfly = lane; butterfly < segment / 2; butterfly += digit_threads) {
            const unsigned group = butterfly / gap;
            const unsigned i = 2 * group * gap + butterfly % gap;
            const unsigned root_index = (1 << layer) + group + base / (2 * gap);
            const auto x = local[i];
            const auto u = x >= twice ? x - twice : x;
            const auto v = multiply_uint64operand_mod_lazy(local[i + gap], roots[root_index], modulus);
            local[i] = u + v;
            local[i + gap] = u + twice - v;
        }
        __syncthreads();
    }

    auto *output = products + blockIdx.z * rotation_product_words + index + threadIdx.x;
    multiply_switch_at(values + threadIdx.x, segment, output, index + threadIdx.x, keys, modulus);
}
#else
__global__ void multiply_switch_key(const std::uint64_t *expanded, std::uint64_t *products,
                                     ConstSlice<const std::uint64_t *> keys, ConstSlice<NTTTables> tables) {
    const unsigned modulus_index = blockIdx.y;
    const unsigned index = modulus_index * degree + blockIdx.x * blockDim.x + threadIdx.x;
    const auto *input = expanded + blockIdx.z * rotation_expanded_words + index;
    auto *output = products + blockIdx.z * rotation_product_words + index;
    multiply_switch_at(input, moduli * degree, output, index, keys, tables[modulus_index].modulus());
}
#endif

__global__ void reduce_switched_rotation(const RotationItem *items, unsigned element, bool add,
                                         const std::uint64_t *products, ConstSlice<NTTTables> tables,
                                         ConstSlice<MultiplyUint64Operand> modswitch) {
    const unsigned position = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned digit = blockIdx.y;
    const auto &modulus = tables[digit].modulus();
    const auto &auxiliary = tables[digits].modulus();
    const auto half = auxiliary.value() / 2;
    const auto item = items[blockIdx.z];
    const auto *data = products + blockIdx.z * rotation_product_words + position;
    auto *output = item.output + digit * degree + position;
    const auto correction = modulus.value() - modulus.reduce(half);
    #pragma unroll
    for (unsigned component = 0; component < 2; ++component) {
        const auto *poly = data + component * moduli * degree;
        const auto centered = auxiliary.reduce(poly[digits * degree] + half);
        const auto residue = poly[digit * degree] + 2 * modulus.value() - (modulus.reduce(centered) + correction);
        auto value = multiply_uint64operand_mod(residue, modswitch[digit], modulus);
        if (component == 0) {
            const auto rotated = rotated_coefficient(item.input + digit * degree, position, element, modulus.value());
            value = add_uint64_mod(value, rotated, modulus);
        }
        auto &destination = output[component * digits * degree];
        destination = add ? add_uint64_mod(destination, value, modulus) : value;
    }
}

}  // namespace

cudaError_t rotate_bfv_batch(const RotationItem *items, unsigned count, unsigned inverse_element,
                            bool add, std::uint64_t *expanded, std::uint64_t *products,
                            ConstSlice<const std::uint64_t *> key, ConstSlice<NTTTables> tables,
                            ConstSlice<MultiplyUint64Operand> modswitch) {
    constexpr unsigned block = 128;
    const dim3 forward(degree / segment, digits * moduli, count);
    const dim3 inverse(degree / segment, 2 * moduli, count);
    transform_switch_polynomials<false, true><<<forward, segment / 2>>>(items, inverse_element, expanded, tables);
#ifdef MOECLIPSE_BFV_FUSED_SWITCH_MAC
    finish_ntt_and_multiply_switch<<<dim3(degree / segment, moduli, count), segment>>>(expanded, products, key, tables);
#else
    transform_switch_polynomials<false, false><<<forward, segment / 2>>>(items, inverse_element, expanded, tables);
    multiply_switch_key<<<dim3(degree / block, moduli, count), block>>>(expanded, products, key, tables);
#endif
    transform_switch_polynomials<true, true><<<inverse, segment / 2>>>(items, inverse_element, products, tables);
    transform_switch_polynomials<true, false><<<inverse, segment / 2>>>(items, inverse_element, products, tables);
    reduce_switched_rotation<<<dim3(degree / block, digits, count), block>>>(items, inverse_element, add,
                                                                           products, tables, modswitch);
    return cudaGetLastError();
}

}  // namespace moeclipse_gpu
