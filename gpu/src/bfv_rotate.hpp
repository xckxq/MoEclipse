#pragma once

#include <cuda_runtime_api.h>

#include "utils/ntt.h"

namespace moeclipse_gpu {

constexpr unsigned rotation_degree = 8192;
constexpr unsigned rotation_digits = 4;
constexpr unsigned rotation_key_moduli = rotation_digits + 1;
constexpr unsigned rotation_expanded_words = rotation_digits * rotation_key_moduli * rotation_degree;
constexpr unsigned rotation_product_words = 2 * rotation_key_moduli * rotation_degree;

struct RotationItem {
    const std::uint64_t *input;
    std::uint64_t *output;
};

cudaError_t rotate_bfv_batch(const RotationItem *items, unsigned count, unsigned inverse_element,
                            bool add, std::uint64_t *expanded, std::uint64_t *products,
                            troy::utils::ConstSlice<const std::uint64_t *> key,
                            troy::utils::ConstSlice<troy::utils::NTTTables> tables,
                            troy::utils::ConstSlice<troy::utils::MultiplyUint64Operand> modswitch);

}  // namespace moeclipse_gpu
