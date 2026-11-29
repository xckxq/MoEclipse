#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

inline int64_t quantize_bf16_scalar(uint16_t raw) {
    uint32_t bits = uint32_t(raw) << 16;
    float number;
    std::memcpy(&number, &bits, sizeof(number));
    return std::lrintf(number * 1048576.f);
}

inline void quantize_bf16(const uint16_t* source, int64_t* output, size_t size) {
    const auto scale = _mm256_set1_ps(1048576.f);
    const auto overflow = _mm256_set1_epi32(std::numeric_limits<int32_t>::min());
    size_t col = 0;
    for (; col + 8 <= size; col += 8) {
        auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(source+col));
        auto bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16);
        auto q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_castsi256_ps(bits), scale));
        if (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(q, overflow)))) {
            for (size_t j = col; j < col+8; ++j)
                output[j] = quantize_bf16_scalar(source[j]);
        } else {
            auto lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(q));
            auto hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(q, 1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output+col), lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output+col+4), hi);
        }
    }
    for (; col < size; ++col)
        output[col] = quantize_bf16_scalar(source[col]);
}

// Q20 view of a contiguous tensor slice, with right-padding for the down projection.
struct Mapping {
    std::vector<int64_t> values;
    Mapping(const std::string& descriptor, size_t count) : values(count, 0) {
        std::ifstream spec(descriptor);
        std::string type, path;
        uint64_t offset;
        size_t rows, columns, stride;
        if (!(spec >> type >> path >> offset >> rows >> columns >> stride) ||
            !rows || !columns || columns > stride || rows != count/stride || count%stride)
            throw std::runtime_error("Invalid tensor view: " + descriptor);
        std::ifstream input(path, std::ios::binary);
        input.seekg(offset);
        if (type == "BF16") {
            std::vector<uint16_t> raw(rows*columns);
            input.read(reinterpret_cast<char*>(raw.data()), raw.size()*2);
            for (size_t r=0;r<rows;++r)
                quantize_bf16(raw.data()+r*columns, values.data()+r*stride, columns);
        } else if (type == "I32") {
            std::vector<int32_t> raw(rows*columns);
            input.read(reinterpret_cast<char*>(raw.data()), raw.size()*4);
            for (size_t r=0;r<rows;++r)
                std::copy_n(raw.data()+r*columns, columns, values.data()+r*stride);
        } else throw std::runtime_error("Unsupported tensor encoding: " + type);
        if (!input) throw std::runtime_error("Incomplete tensor: " + path);
    }
    const int64_t* data() const { return values.data(); }
};
