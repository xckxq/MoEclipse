#include <cuda_runtime.h>

#include "modulus.h"

namespace moeclipse_gpu {
namespace {

__device__ void add_product(std::uint64_t (&sum)[2], std::uint64_t x, std::uint64_t y) {
    const auto low = x * y;
    sum[0] += low;
    sum[1] += __umul64hi(x, y) + (sum[0] < low);
}

template <bool half = false>
__global__ void accumulate(const std::uint64_t *const *pointers,
                           troy::utils::ConstSlice<troy::Modulus> moduli,
                           std::size_t degree, unsigned babies) {
    const std::size_t width = degree * moduli.size();
    std::size_t block_index = blockIdx.x;
    if constexpr (half) {
        // Schedule mirror blocks adjacently so their shared plaintext cache lines can be reused.
        const auto blocks_per_poly = degree / blockDim.x;
        const auto within = block_index % blocks_per_poly;
        block_index = block_index - within + (within % 2 ? blocks_per_poly - 1 - within / 2 : within / 2);
    }
    const std::size_t index = block_index * blockDim.x + threadIdx.x;
#ifdef MOECLIPSE_BFV_DUAL_ACCUMULATE
    if (index >= width) {
        return;
    }
    const std::size_t coordinate = index;
    std::uint64_t second[2] = {0, 0};
#else
    if (index >= 2 * width) {
        return;
    }
    const std::size_t coordinate = index % width;
#endif
    auto weight_index = coordinate;
    if constexpr (half) {
        const auto position = coordinate % degree;
        const auto mirror = position < degree / 2 ? position : degree - 1 - position;
        weight_index = coordinate / degree * (degree / 2) + mirror;
    }
    const auto group = pointers + babies + blockIdx.y * (babies + 1);
    // At most 32 products of two residues from a modulus below 2^45.
    // Sum exactly in two limbs and reduce once per output coefficient.
    std::uint64_t sum[2] = {0, 0};
    for (unsigned j = 0; j < babies; ++j) {
        const auto x = pointers[j][index];
        const auto y = group[j + 1][weight_index];
        add_product(sum, x, y);
#ifdef MOECLIPSE_BFV_DUAL_ACCUMULATE
        add_product(second, pointers[j][index + width], y);
#endif
    }
    auto output = const_cast<std::uint64_t *>(group[0]);
    const auto &modulus = moduli[coordinate / degree];
    output[index] = modulus.reduce_uint128_limbs(
        troy::utils::ConstSlice<std::uint64_t>(sum, 2, true, nullptr));
#ifdef MOECLIPSE_BFV_DUAL_ACCUMULATE
    output[index + width] = modulus.reduce_uint128_limbs(
        troy::utils::ConstSlice<std::uint64_t>(second, 2, true, nullptr));
#endif
}

}  // namespace

cudaError_t accumulate_diagonals(const std::uint64_t *const *pointers,
                                 troy::utils::ConstSlice<troy::Modulus> moduli,
                                 std::size_t degree, unsigned babies, unsigned groups) {
    constexpr unsigned threads = 128;
#ifdef MOECLIPSE_BFV_DUAL_ACCUMULATE
    constexpr unsigned components_per_thread = 2;
#else
    constexpr unsigned components_per_thread = 1;
#endif
    const auto blocks = (2 * degree * moduli.size() / components_per_thread + threads - 1) / threads;
    accumulate<><<<dim3(static_cast<unsigned>(blocks), groups), threads>>>(pointers, moduli, degree, babies);
    return cudaGetLastError();
}

#ifdef MOECLIPSE_BFV_HALF_DIAGONALS
cudaError_t accumulate_half_diagonals(const std::uint64_t *const *pointers,
                                      troy::utils::ConstSlice<troy::Modulus> moduli,
                                      std::size_t degree, unsigned babies, unsigned groups) {
    constexpr unsigned threads = 128;
    if (!degree || degree % (2 * threads)) {
        return cudaErrorInvalidValue;
    }
    const auto blocks = 2 * degree * moduli.size() / threads;
    accumulate<true><<<dim3(static_cast<unsigned>(blocks), groups), threads>>>(pointers, moduli, degree, babies);
    return cudaGetLastError();
}
#endif

}  // namespace moeclipse_gpu
