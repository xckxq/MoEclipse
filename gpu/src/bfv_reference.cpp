#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
using Limb = std::uint64_t;
using Wide = unsigned __int128;
using Sum = std::array<Limb, 3>;
constexpr std::size_t columns = 2048;
constexpr std::size_t rows = 1024;

void add(Sum &sum, Limb low, Wide high) {
    Wide carry = Wide(sum[0]) + low;
    sum[0] = carry;
    carry = Wide(sum[1]) + Limb(high) + (carry >> 64);
    sum[1] = carry;
    sum[2] += Limb(high >> 64) + Limb(carry >> 64);
}

Sum difference(const Sum &positive, const Sum &negative) {
    Sum output;
    Limb borrow = 0;
    for (std::size_t i = 0; i < output.size(); ++i) {
        const Wide subtract = Wide(negative[i]) + borrow;
        output[i] = Limb(Wide(positive[i]) - subtract);
        borrow = Wide(positive[i]) < subtract;
    }
    return output;
}
}  // namespace

extern "C" void bfv_row_l1_bound(const std::int64_t *matrix, void *bound_bytes) {
    Wide bound = 0;
    for (std::size_t i = 0; i < rows; ++i) {
        Wide row_sum = 0;
        for (std::size_t j = 0; j < columns; ++j) {
            const auto weight = matrix[i * columns + j];
            row_sum += weight < 0 ? Limb(0) - Limb(weight) : Limb(weight);
        }
        if (row_sum > bound) {
            bound = row_sum;
        }
    }
    std::memcpy(bound_bytes, &bound, sizeof(bound));
}

// Independent exact integer reference. The caller has already enforced the
// 168-bit BFV/CRT range bound, so both magnitude accumulators fit 192 bits.
extern "C" void reference_bfv(const std::int64_t *matrix, const void *input_bytes,
                              const void *mask_bytes, void *result_bytes) {
    std::array<std::array<Limb, 2>, columns> input;
    std::array<std::array<Limb, 2>, rows> mask;
    std::memcpy(input.data(), input_bytes, sizeof(input));
    std::memcpy(mask.data(), mask_bytes, sizeof(mask));
    auto *result = static_cast<unsigned char *>(result_bytes);
    for (std::size_t i = 0; i < rows; ++i) {
        Sum positive{0, 0, 0}, negative{mask[i][0], mask[i][1], 0};
        for (std::size_t j = 0; j < columns; ++j) {
            const auto weight = matrix[i * columns + j];
            const Limb magnitude = weight < 0 ? Limb(0) - Limb(weight) : Limb(weight);
            const Wide low = Wide(input[j][0]) * magnitude;
            const Wide high = Wide(input[j][1]) * magnitude + (low >> 64);
            add(weight < 0 ? negative : positive, Limb(low), high);
        }
        const auto signed_value = difference(positive, negative);
        std::memcpy(result + sizeof(Sum) * i, signed_value.data(), sizeof(Sum));
    }
}
