#include <cstdint>

#include <cuda_runtime.h>

#ifdef MOECLIPSE_BFV_FUSED_LIFT_NTT
#include "utils/ntt.h"
#endif

namespace moeclipse_gpu {

namespace {

__device__ std::uint64_t diagonal_value(const std::int64_t *matrix, std::uint64_t prime,
                                        unsigned input, unsigned output, unsigned baby_count,
                                        unsigned diagonal, unsigned position) {
    const unsigned shift = (diagonal / baby_count) * baby_count;
    const unsigned row = (position + input - shift) % input;
    if (row >= output) {
        return 0;
    }
#ifdef MOECLIPSE_BFV_DIAGONAL_MAJOR
    const auto weight = matrix[diagonal * output + row];
#else
    const unsigned column = (row + diagonal) % input;
    const auto weight = matrix[row * input + column];
#endif
    const auto word = static_cast<std::uint64_t>(weight);
    const auto magnitude = weight < 0 ? 0 - word : word;
    const auto residue = magnitude < prime ? magnitude : magnitude % prime;
    return weight < 0 && residue ? prime - residue : residue;
}

__global__ void fill_interleaved_slots(const std::int64_t *matrix, std::uint64_t *slots,
                                       std::uint64_t prime, unsigned input, unsigned output,
                                       unsigned baby_count, unsigned start, unsigned count) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count * input) {
        return;
    }
    const unsigned diagonal = start + index / input;
    const unsigned position = index % input;
    const auto residue = diagonal_value(matrix, prime, input, output, baby_count, diagonal, position);
    // Each logical diagonal value is shared by all four packed BFV rows.
    // Pair the adjacent slots and write both SEAL batching rows from one thread.
    auto *pairs = reinterpret_cast<ulonglong2 *>(slots);
    const unsigned first = 2 * (index - position) + position;
    const auto value = make_ulonglong2(residue, residue);
    pairs[first] = value;
    pairs[first + input] = value;
}

#ifdef MOECLIPSE_BFV_DIRECT_SCATTER
template <typename Polynomials>
__global__ void scatter_diagonals(const std::int64_t *matrix, Polynomials coefficients,
                                  const std::size_t *slot_map, std::uint64_t prime, unsigned input,
                                  unsigned output, unsigned baby_count, unsigned start) {
    const unsigned position = blockIdx.x * blockDim.x + threadIdx.x;
    if (position >= input) {
        return;
    }
    const unsigned diagonal = start + blockIdx.y;
    const auto residue = diagonal_value(matrix, prime, input, output, baby_count, diagonal, position);
    auto *destination = coefficients[blockIdx.y];
    const unsigned first = 2 * position;
    destination[slot_map[first]] = residue;
    destination[slot_map[first + 1]] = residue;
    destination[slot_map[first + 2 * input]] = residue;
    destination[slot_map[first + 2 * input + 1]] = residue;
}
#endif

#ifdef MOECLIPSE_BFV_DIAGONAL_MAJOR
constexpr unsigned transpose_width = 32;
constexpr unsigned transpose_rows = 8;

__global__ void load_diagonal_major(const std::int64_t *weights, std::int64_t *diagonals,
                                    unsigned input, unsigned output) {
    __shared__ std::int64_t tile[transpose_width][transpose_width + 1];
    const unsigned row_start = blockIdx.y * transpose_width;
    const unsigned diagonal_start = blockIdx.x * transpose_width;
    for (unsigned stripe = 0; stripe < transpose_width; stripe += transpose_rows) {
        const unsigned row = row_start + threadIdx.y + stripe;
        const unsigned diagonal = diagonal_start + threadIdx.x;
        const unsigned column = (row + diagonal) & (input - 1);
        tile[threadIdx.y + stripe][threadIdx.x] = weights[row * input + column];
    }
    __syncthreads();
    for (unsigned stripe = 0; stripe < transpose_width; stripe += transpose_rows) {
        const unsigned diagonal = diagonal_start + threadIdx.y + stripe;
        const unsigned row = row_start + threadIdx.x;
        diagonals[diagonal * output + row] = tile[threadIdx.x][threadIdx.y + stripe];
    }
}
#endif

#ifdef MOECLIPSE_BFV_CONTIGUOUS
struct ContiguousPolynomials {
    std::uint64_t *data;
    unsigned stride;

    __device__ std::uint64_t *operator[](unsigned index) const { return data + index * stride; }
};
#endif

#if defined(MOECLIPSE_BFV_PARALLEL_LIFT) || defined(MOECLIPSE_BFV_CONTIGUOUS)
template <typename Polynomials>
__global__ void lift_plaintext_batch(Polynomials coefficients, Polynomials rns,
                                    const std::uint64_t *increments, std::uint64_t threshold,
                                    unsigned degree, unsigned moduli) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= degree) {
        return;
    }
    const auto value = coefficients[blockIdx.y][i];
    auto *destination = rns[blockIdx.y] + i;
    for (unsigned prime = 0; prime < moduli; ++prime) {
        destination[prime * degree] = value + (value >= threshold ? increments[prime] : 0);
    }
}
#endif

#ifdef MOECLIPSE_BFV_FUSED_LIFT_NTT
constexpr unsigned degree_log = 13;
constexpr unsigned degree = 1 << degree_log;
constexpr unsigned first_layers = 4;
constexpr unsigned tile_size = 1 << (degree_log - first_layers);
constexpr unsigned tile_columns = tile_size >> first_layers;

__device__ void ntt_butterfly(std::uint64_t &x, std::uint64_t &y,
                              const troy::utils::MultiplyUint64Operand &root, const troy::Modulus &modulus) {
    const auto twice = 2 * modulus.value();
    const auto u = x >= twice ? x - twice : x;
    const auto v = troy::utils::multiply_uint64operand_mod_lazy(y, root, modulus);
    x = u + v;
    y = u + twice - v;
}

__global__ void lift_and_start_ntt(std::uint64_t *const *coefficients, std::uint64_t *const *rns,
                                   const std::uint64_t *increments, std::uint64_t threshold,
                                   troy::utils::ConstSlice<troy::utils::NTTTables> tables) {
    __shared__ std::uint64_t values[tile_size];
    const auto &table = tables[blockIdx.y];
    const auto roots = table.root_powers();
    const auto increment = increments[blockIdx.y];
    const auto *source = coefficients[blockIdx.z];
    auto *destination = rns[blockIdx.z] + blockIdx.y * degree;
    const unsigned first = threadIdx.x;
    const unsigned second = first + tile_size / 2;
    // Each block owns 32 adjacent columns across the 16 rows joined by the first four layers.
    const unsigned column = blockIdx.x * tile_columns + first % tile_columns;
    const unsigned x_index = (first / tile_columns) * tile_size + column;
    const unsigned y_index = x_index + degree / 2;
    const auto x = source[x_index];
    const auto y = source[y_index];
    values[first] = x + (x >= threshold ? increment : 0);
    values[second] = y + (y >= threshold ? increment : 0);
    __syncthreads();

    #pragma unroll
    for (unsigned layer = 0; layer < first_layers; ++layer) {
        const unsigned gap = tile_size >> (layer + 1);
        const unsigned group = first / gap;
        const unsigned i = 2 * group * gap + first % gap;
        ntt_butterfly(values[i], values[i + gap], roots[(1 << layer) + group], table.modulus());
        __syncthreads();
    }
    destination[x_index] = values[first];
    destination[y_index] = values[second];
}

template <unsigned stored_degree = degree>
__global__ void finish_lifted_ntt(std::uint64_t *const *rns,
                                  troy::utils::ConstSlice<troy::utils::NTTTables> tables) {
    __shared__ std::uint64_t values[tile_size];
    const auto &table = tables[blockIdx.y];
    const auto roots = table.root_powers();
    const unsigned base = blockIdx.x * tile_size;
    auto *data = rns[blockIdx.z] + blockIdx.y * stored_degree + base;
    const unsigned first = threadIdx.x;
    const unsigned second = first + tile_size / 2;
    values[first] = data[first];
    values[second] = data[second];
    __syncthreads();

    // All remaining layers operate on independent contiguous 512-coefficient segments.
    #pragma unroll
    for (unsigned layer = first_layers; layer < degree_log; ++layer) {
        const unsigned gap = degree >> (layer + 1);
        const unsigned i = 2 * (first / gap) * gap + first % gap;
        const unsigned root = (1 << layer) + (base + i) / (2 * gap);
        ntt_butterfly(values[i], values[i + gap], roots[root], table.modulus());
        __syncthreads();
    }

    const auto modulus = table.modulus().value();
    auto x = values[first];
    auto y = values[second];
    x -= x >= 2 * modulus ? 2 * modulus : 0;
    y -= y >= 2 * modulus ? 2 * modulus : 0;
    data[first] = x >= modulus ? x - modulus : x;
    data[second] = y >= modulus ? y - modulus : y;
}

#ifdef MOECLIPSE_BFV_HALF_DIAGONALS
__global__ void lift_and_start_half_ntt(std::uint64_t *const *coefficients, std::uint64_t *const *rns,
                                        const std::uint64_t *increments, std::uint64_t threshold,
                                        troy::utils::ConstSlice<troy::utils::NTTTables> tables,
                                        const troy::utils::NTTTables *plain) {
    __shared__ std::uint64_t values[tile_size / 2];
    const auto &table = tables[blockIdx.y];
    const auto roots = table.root_powers();
    const auto &modulus = table.modulus();
    const auto increment = increments[blockIdx.y];
    const auto *source = coefficients[blockIdx.z];
    auto *destination = rns[blockIdx.z] + blockIdx.y * (degree / 2);
    constexpr unsigned threads = tile_size / 4;
    const unsigned tile_base = blockIdx.x * tile_columns;

    // Only the sum from the first butterfly contributes to the stored half.
    #pragma unroll
    for (unsigned i = threadIdx.x; i < tile_size / 2; i += threads) {
        const unsigned position = (i / tile_columns) * tile_size + tile_base + i % tile_columns;
#ifdef MOECLIPSE_BFV_MIRROR_PREENCODE
        const auto &t = plain->modulus();
        const auto s = plain->root_powers()[1];
        const auto scale = plain->inv_degree_modulo();
        const auto g = source[position];
        std::uint64_t x, y;
        if (position == 0) {
            x = troy::utils::multiply_uint64operand_mod(2 * g, scale, t);
            y = 0;
        } else {
            // The half inverse transform gives M*g with g_i = f_i - s*f_(M-i),
            // M=N/2 and s^2=-1. Scaling g_i+s*g_(M-i) by N^-1 recovers f_i.
            const auto mirror = source[degree / 2 - position];
            const auto sg = troy::utils::multiply_uint64operand_mod(g, s, t);
            const auto sm = troy::utils::multiply_uint64operand_mod(mirror, s, t);
            x = troy::utils::multiply_uint64operand_mod(g + sm, scale, t);
            const auto opposite = troy::utils::multiply_uint64operand_mod(mirror + sg, scale, t);
            y = opposite ? t.value() - opposite : 0;
        }
#else
        const auto x = source[position];
        const auto y = source[position + degree / 2];
#endif
        values[i] = x + (x >= threshold ? increment : 0) +
            troy::utils::multiply_uint64operand_mod_lazy(y + (y >= threshold ? increment : 0), roots[1], modulus);
    }
    __syncthreads();

    #pragma unroll
    for (unsigned layer = 1; layer < first_layers; ++layer) {
        const unsigned gap = tile_size >> (layer + 1);
        const unsigned group = threadIdx.x / gap;
        const unsigned i = 2 * group * gap + threadIdx.x % gap;
        ntt_butterfly(values[i], values[i + gap], roots[(1 << layer) + group], modulus);
        __syncthreads();
    }

    #pragma unroll
    for (unsigned i = threadIdx.x; i < tile_size / 2; i += threads) {
        const unsigned position = (i / tile_columns) * tile_size + tile_base + i % tile_columns;
        destination[position] = values[i];
    }
}

__global__ void check_half_ntt(std::uint64_t *const *half, std::uint64_t *const *full, unsigned *mismatch) {
    const unsigned position = blockIdx.x * blockDim.x + threadIdx.x;
    const auto *complete = full[blockIdx.z] + blockIdx.y * degree;
    const auto value = half[blockIdx.z][blockIdx.y * (degree / 2) + position];
    if (value != complete[position] || value != complete[degree - 1 - position]) {
        atomicExch(mismatch, 1U);
    }
}
#endif
#endif

#ifdef MOECLIPSE_BFV_FUSED_PACK_INTT
__device__ void intt_butterfly(std::uint64_t &x, std::uint64_t &y,
                               const troy::utils::MultiplyUint64Operand &root, const troy::Modulus &modulus) {
    const auto twice = 2 * modulus.value();
    const auto sum = x + y;
    const auto difference = x + twice - y;
    x = sum >= twice ? sum - twice : sum;
    y = troy::utils::multiply_uint64operand_mod_lazy(difference, root, modulus);
}

__global__ void pack_and_start_intt(const std::int64_t *matrix, std::uint64_t *const *coefficients,
                                    const std::uint16_t *positions, unsigned output, unsigned baby_count,
                                    unsigned start, const troy::utils::NTTTables *table) {
    constexpr unsigned input = degree / 4;
    __shared__ std::uint64_t values[tile_size];
    const unsigned first = threadIdx.x;
    const unsigned second = first + tile_size / 2;
    const unsigned base = blockIdx.x * tile_size;
    const unsigned diagonal = start + blockIdx.y;
    const auto &modulus = table->modulus();
    const auto roots = table->inv_root_powers();
    values[first] = diagonal_value(matrix, modulus.value(), input, output, baby_count, diagonal, positions[base + first]);
    values[second] = diagonal_value(matrix, modulus.value(), input, output, baby_count, diagonal, positions[base + second]);
    __syncthreads();

    #pragma unroll
    for (unsigned layer = 0; layer < degree_log - first_layers; ++layer) {
        const unsigned gap = 1 << layer;
        const unsigned i = 2 * (first / gap) * gap + first % gap;
        const unsigned root = degree - (degree >> layer) + 1 + (base + i) / (2 * gap);
        intt_butterfly(values[i], values[i + gap], roots[root], modulus);
        __syncthreads();
    }
    auto *data = coefficients[blockIdx.y] + base;
    data[first] = values[first];
    data[second] = values[second];
}

template <bool half = false>
__global__ void finish_packed_intt(std::uint64_t *const *coefficients, const troy::utils::NTTTables *table) {
    constexpr unsigned stored_width = half ? tile_size / 2 : tile_size;
    __shared__ std::uint64_t values[stored_width];
    const auto &modulus = table->modulus();
    const auto roots = table->inv_root_powers();
    const auto scale = table->inv_degree_modulo();
    const unsigned first = threadIdx.x;
    const unsigned second = first + stored_width / 2;
    const unsigned column = blockIdx.x * tile_columns + first % tile_columns;
    const unsigned x_index = (first / tile_columns) * tile_size + column;
    const unsigned y_index = x_index + (half ? degree / 4 : degree / 2);
    auto *data = coefficients[blockIdx.y];
    values[first] = data[x_index];
    values[second] = data[y_index];
    __syncthreads();

    #pragma unroll
    for (unsigned layer = degree_log - first_layers; layer < degree_log - (half ? 1 : 0); ++layer) {
        const unsigned gap = tile_columns << (layer - (degree_log - first_layers));
        const unsigned group = first / gap;
        const unsigned i = 2 * group * gap + first % gap;
        const unsigned root = degree - (degree >> layer) + 1 + group;
        intt_butterfly(values[i], values[i + gap], roots[root], modulus);
        __syncthreads();
    }
    if constexpr (half) {
        data[x_index] = values[first];
        data[y_index] = values[second];
    } else {
        data[x_index] = troy::utils::multiply_uint64operand_mod(values[first], scale, modulus);
        data[y_index] = troy::utils::multiply_uint64operand_mod(values[second], scale, modulus);
    }
}
#endif

}  // namespace

cudaError_t interleaved_slots(const std::int64_t *matrix, std::uint64_t *slots,
                              std::uint64_t prime, unsigned input, unsigned output,
                              unsigned baby_count, unsigned start, unsigned count) {
    constexpr unsigned block = 256;
    const unsigned entries = count * input;
    fill_interleaved_slots<<<(entries + block - 1) / block, block>>>(
        matrix, slots, prime, input, output, baby_count, start, count);
    return cudaGetLastError();
}

#ifdef MOECLIPSE_BFV_DIRECT_SCATTER
cudaError_t pack_bfv_diagonals(const std::int64_t *matrix, std::uint64_t *const *coefficients,
                              const std::size_t *slot_map, std::uint64_t prime, unsigned input,
                              unsigned output, unsigned baby_count, unsigned start, unsigned count) {
    constexpr unsigned block = 128;
    scatter_diagonals<<<dim3((input + block - 1) / block, count), block>>>(
        matrix, coefficients, slot_map, prime, input, output, baby_count, start);
    return cudaGetLastError();
}
#endif

#ifdef MOECLIPSE_BFV_DIAGONAL_MAJOR
cudaError_t transpose_bfv_diagonals(const std::int64_t *weights, std::int64_t *diagonals,
                                    unsigned input, unsigned output) {
    if (!input || (input & (input - 1)) || input % transpose_width || !output || output % transpose_width) {
        return cudaErrorInvalidValue;
    }
    load_diagonal_major<<<dim3(input / transpose_width, output / transpose_width),
                          dim3(transpose_width, transpose_rows)>>>(weights, diagonals, input, output);
    return cudaGetLastError();
}
#endif

#ifdef MOECLIPSE_BFV_PARALLEL_LIFT
cudaError_t lift_bfv_diagonals(std::uint64_t *const *coefficients, std::uint64_t *const *rns,
                              const std::uint64_t *increments, std::uint64_t threshold,
                              unsigned degree, unsigned moduli, unsigned count) {
    constexpr unsigned block = 128;
    lift_plaintext_batch<<<dim3((degree + block - 1) / block, count), block>>>(
        coefficients, rns, increments, threshold, degree, moduli);
    return cudaGetLastError();
}
#endif

#ifdef MOECLIPSE_BFV_CONTIGUOUS
cudaError_t pack_bfv_diagonals_contiguous(const std::int64_t *matrix, std::uint64_t *coefficients,
                                         const std::size_t *slot_map, std::uint64_t prime, unsigned input,
                                         unsigned output, unsigned baby_count, unsigned start, unsigned count) {
    constexpr unsigned block = 128;
    scatter_diagonals<<<dim3((input + block - 1) / block, count), block>>>(
        matrix, ContiguousPolynomials{coefficients, 4 * input}, slot_map, prime, input, output, baby_count, start);
    return cudaGetLastError();
}

cudaError_t lift_bfv_diagonals_contiguous(std::uint64_t *coefficients, std::uint64_t *rns,
                                         const std::uint64_t *increments, std::uint64_t threshold,
                                         unsigned degree, unsigned moduli, unsigned count) {
    constexpr unsigned block = 128;
    lift_plaintext_batch<<<dim3((degree + block - 1) / block, count), block>>>(
        ContiguousPolynomials{coefficients, degree}, ContiguousPolynomials{rns, degree * moduli},
        increments, threshold, degree, moduli);
    return cudaGetLastError();
}
#endif

#ifdef MOECLIPSE_BFV_FUSED_LIFT_NTT
cudaError_t lift_ntt_bfv_diagonals(std::uint64_t *const *coefficients, std::uint64_t *const *rns,
                                   const std::uint64_t *increments, std::uint64_t threshold,
                                   unsigned slots, unsigned count,
                                   troy::utils::ConstSlice<troy::utils::NTTTables> tables) {
    if (slots != degree) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(degree / tile_size, tables.size(), count);
    lift_and_start_ntt<<<grid, tile_size / 2>>>(coefficients, rns, increments, threshold, tables);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }
    finish_lifted_ntt<><<<grid, tile_size / 2>>>(rns, tables);
    return cudaGetLastError();
}
#endif

#ifdef MOECLIPSE_BFV_FUSED_PACK_INTT
cudaError_t pack_intt_bfv_diagonals(const std::int64_t *matrix, std::uint64_t *const *coefficients,
                                   const std::uint16_t *positions, unsigned slots, unsigned output,
                                   unsigned baby_count, unsigned start, unsigned count,
                                   const troy::utils::NTTTables *table) {
    if (slots != degree) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(degree / tile_size, count);
    pack_and_start_intt<<<grid, tile_size / 2>>>(matrix, coefficients, positions, output, baby_count, start, table);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }
    finish_packed_intt<><<<grid, tile_size / 2>>>(coefficients, table);
    return cudaGetLastError();
}
#endif

#ifdef MOECLIPSE_BFV_MIRROR_PREENCODE
cudaError_t pack_half_intt_bfv_diagonals(const std::int64_t *matrix, std::uint64_t *const *coefficients,
                                        const std::uint16_t *positions, unsigned slots, unsigned output,
                                        unsigned baby_count, unsigned start, unsigned count,
                                        const troy::utils::NTTTables *table) {
    if (slots != degree) {
        return cudaErrorInvalidValue;
    }
    pack_and_start_intt<<<dim3(degree / (2 * tile_size), count), tile_size / 2>>>(
        matrix, coefficients, positions, output, baby_count, start, table);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }
    finish_packed_intt<true><<<dim3(degree / tile_size, count), tile_size / 4>>>(coefficients, table);
    return cudaGetLastError();
}
#endif

#ifdef MOECLIPSE_BFV_HALF_DIAGONALS
cudaError_t lift_half_ntt_bfv_diagonals(std::uint64_t *const *coefficients, std::uint64_t *const *rns,
                                        const std::uint64_t *increments, std::uint64_t threshold,
                                        unsigned slots, unsigned count,
                                        troy::utils::ConstSlice<troy::utils::NTTTables> tables,
                                        const troy::utils::NTTTables *plain) {
    if (slots != degree) {
        return cudaErrorInvalidValue;
    }
    lift_and_start_half_ntt<<<dim3(degree / tile_size, tables.size(), count), tile_size / 4>>>(
        coefficients, rns, increments, threshold, tables, plain);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }
    finish_lifted_ntt<degree / 2><<<dim3(degree / (2 * tile_size), tables.size(), count), tile_size / 2>>>(rns, tables);
    return cudaGetLastError();
}

cudaError_t compare_half_bfv_diagonals(std::uint64_t *const *half, std::uint64_t *const *full,
                                       unsigned moduli, unsigned count, unsigned *mismatch) {
    constexpr unsigned block = 128;
    check_half_ntt<<<dim3(degree / (2 * block), moduli, count), block>>>(half, full, mismatch);
    return cudaGetLastError();
}
#endif

}  // namespace moeclipse_gpu
