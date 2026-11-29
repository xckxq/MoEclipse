#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>
#include "seal/seal.h"
#include "troy.h"
#ifdef MOECLIPSE_BFV_DIRECT_SCATTER
#include "batch_utils.h"
#include "utils/constants.h"
#endif
#ifdef MOECLIPSE_BFV_RESIDENT_LIFT
#include "utils/scaling_variant.h"
#endif
#ifdef MOECLIPSE_BFV_FUSED_ROTATE
#include "bfv_rotate.hpp"
#endif

namespace moeclipse_gpu {

#ifdef MOECLIPSE_BFV_DIRECT
cudaError_t interleaved_slots(const std::int64_t *, std::uint64_t *, std::uint64_t,
                              unsigned, unsigned, unsigned, unsigned, unsigned);
#endif

#ifdef MOECLIPSE_BFV_DIRECT_SCATTER
cudaError_t pack_bfv_diagonals(const std::int64_t *, std::uint64_t *const *, const std::size_t *,
                              std::uint64_t, unsigned, unsigned, unsigned, unsigned, unsigned);

inline std::vector<std::size_t> bfv_batch_slot_map(std::size_t slots) {
    const auto bits = troy::utils::get_power_of_two(slots);
    if (bits < 1) {
        throw std::runtime_error("Invalid BFV batching degree");
    }
    std::vector<std::size_t> map(slots);
    // This is the canonical Troy BatchEncoder slot permutation.
    for (std::size_t i = 0, root = 1; i < slots / 2; ++i) {
        map[i] = troy::utils::reverse_bits_uint64((root - 1) / 2, bits);
        map[i + slots / 2] = troy::utils::reverse_bits_uint64((2 * slots - root - 1) / 2, bits);
        root = (root * troy::utils::GALOIS_GENERATOR) & (2 * slots - 1);
    }
    return map;
}
#endif

#ifdef MOECLIPSE_BFV_DIAGONAL_MAJOR
cudaError_t transpose_bfv_diagonals(const std::int64_t *, std::int64_t *, unsigned, unsigned);
#endif

#ifdef MOECLIPSE_BFV_PARALLEL_LIFT
cudaError_t lift_bfv_diagonals(std::uint64_t *const *, std::uint64_t *const *, const std::uint64_t *,
                              std::uint64_t, unsigned, unsigned, unsigned);
#endif

#ifdef MOECLIPSE_BFV_FUSED_LIFT_NTT
cudaError_t lift_ntt_bfv_diagonals(std::uint64_t *const *, std::uint64_t *const *, const std::uint64_t *,
                                   std::uint64_t, unsigned, unsigned,
                                   troy::utils::ConstSlice<troy::utils::NTTTables>);
#endif

#ifdef MOECLIPSE_BFV_FUSED_PACK_INTT
cudaError_t pack_intt_bfv_diagonals(const std::int64_t *, std::uint64_t *const *, const std::uint16_t *,
                                   unsigned, unsigned, unsigned, unsigned, unsigned,
                                   const troy::utils::NTTTables *);
#endif

#ifdef MOECLIPSE_BFV_HALF_DIAGONALS
cudaError_t lift_half_ntt_bfv_diagonals(std::uint64_t *const *, std::uint64_t *const *, const std::uint64_t *,
                                        std::uint64_t, unsigned, unsigned,
                                        troy::utils::ConstSlice<troy::utils::NTTTables>, const troy::utils::NTTTables *);
cudaError_t compare_half_bfv_diagonals(std::uint64_t *const *, std::uint64_t *const *, unsigned, unsigned, unsigned *);
cudaError_t accumulate_half_diagonals(const std::uint64_t *const *, troy::utils::ConstSlice<troy::Modulus>,
                                      std::size_t, unsigned, unsigned);
#endif

#ifdef MOECLIPSE_BFV_MIRROR_PREENCODE
cudaError_t pack_half_intt_bfv_diagonals(const std::int64_t *, std::uint64_t *const *, const std::uint16_t *,
                                        unsigned, unsigned, unsigned, unsigned, unsigned,
                                        const troy::utils::NTTTables *);
#endif

#ifdef MOECLIPSE_BFV_CONTIGUOUS
cudaError_t pack_bfv_diagonals_contiguous(const std::int64_t *, std::uint64_t *, const std::size_t *,
                                         std::uint64_t, unsigned, unsigned, unsigned, unsigned, unsigned);
cudaError_t lift_bfv_diagonals_contiguous(std::uint64_t *, std::uint64_t *, const std::uint64_t *,
                                         std::uint64_t, unsigned, unsigned, unsigned);
#endif

#ifdef MOECLIPSE_BFV_FUSED_ACCUMULATE
cudaError_t accumulate_diagonals(const std::uint64_t *const *, troy::utils::ConstSlice<troy::Modulus>,
                                 std::size_t, unsigned, unsigned);
#endif

inline void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

inline troy::Ciphertext import_ciphertext(
    const seal::Ciphertext &input, const troy::HeContextPointer &host,
    const troy::ParmsID &level) {
    troy::Ciphertext result;
    result.resize(host, level, input.size(), false, false);
    if (input.poly_modulus_degree() != result.poly_modulus_degree() ||
        input.coeff_modulus_size() != result.coeff_modulus_size()) {
        throw std::runtime_error("SEAL/Troy ciphertext layout mismatch");
    }
    result.is_ntt_form() = input.is_ntt_form();
    result.correction_factor() = input.correction_factor();
    std::copy_n(input.data(), result.data().size(), result.data().raw_pointer());
    return result;
}

inline troy::GaloisKeys import_galois_keys(const seal::GaloisKeys &source,
                                         const troy::HeContextPointer &host,
                                         const troy::MemoryPoolHandle &pool) {
    troy::KSwitchKeys keys;
    keys.parms_id() = host->key_parms_id();
    keys.data().resize(source.data().size());
    for (std::size_t i = 0; i < source.data().size(); ++i) {
        for (const auto &key : source.data()[i]) {
            troy::PublicKey imported;
            imported.as_ciphertext() = import_ciphertext(key.data(), host, host->key_parms_id());
            imported.to_device_inplace(pool);
            keys.data()[i].push_back(std::move(imported));
        }
    }
    keys.build_key_data_ptrs(pool);
    return troy::GaloisKeys(std::move(keys));
}

inline troy::Plaintext import_diagonal(const seal::Plaintext &diagonal,
                                      const troy::MemoryPoolHandle &pool) {
    if (diagonal.is_ntt_form()) {
        throw std::runtime_error("Expected coefficient-form SEAL plaintext");
    }
    troy::Plaintext result;
    result.resize(diagonal.coeff_count(), false, false);
    std::copy_n(diagonal.data(), diagonal.coeff_count(), result.data().raw_pointer());
    result.to_device_inplace(pool);
    return result;
}

inline troy::EncryptionParameters parameters(const seal::SEALContext &seal_context) {
    const auto &seal_parms = seal_context.key_context_data()->parms();
    troy::EncryptionParameters parms(troy::SchemeType::BFV);
    parms.set_poly_modulus_degree(seal_parms.poly_modulus_degree());
    std::vector<std::uint64_t> moduli;
    for (const auto &modulus : seal_parms.coeff_modulus()) {
        moduli.push_back(modulus.value());
    }
    parms.set_coeff_modulus(moduli);
    parms.set_plain_modulus(seal_parms.plain_modulus().value());
    return parms;
}

class CloudEvaluator {
public:
    CloudEvaluator(const seal::SEALContext &seal_context, const seal::GaloisKeys &seal_keys,
                   const troy::MemoryPoolHandle &shared_pool = nullptr)
        : seal_context(seal_context), pool(shared_pool ? shared_pool : troy::MemoryPool::create(0)) {
        const auto parms = parameters(seal_context);
        host = troy::HeContext::create(parms, true, troy::SecurityLevel::Classical128);
        device = troy::HeContext::create(parms, true, troy::SecurityLevel::Classical128);
        if (!host->parameters_set() || !device->parameters_set()) {
            throw std::runtime_error("Troy rejected the frozen SEAL BFV parameters");
        }
        std::size_t initial = 0, total = 0, settled = 0;
        check_cuda(cudaMemGetInfo(&initial, &total));
#ifdef MOECLIPSE_BFV_DIRECT
        if (std::getenv("MOECLIPSE_GPU_DIRECT_DIAGONALS")) {
            direct_encoder = std::make_unique<troy::BatchEncoder>(device);
        }
#endif
        device->to_device_inplace(pool);
#ifdef MOECLIPSE_BFV_DIRECT
        if (direct_encoder) {
            direct_encoder->to_device_inplace(pool);
#ifdef MOECLIPSE_BFV_DIRECT_SCATTER
#ifdef MOECLIPSE_BFV_FUSED_PACK_INTT
            const auto map = bfv_batch_slot_map(direct_encoder->slot_count());
            std::vector<std::uint16_t> positions(map.size());
            for (std::size_t i = 0; i < map.size(); ++i) {
                positions[map[i]] = (i % (map.size() / 2)) / 2;
            }
            slot_positions = troy::utils::Array<std::uint16_t>::from_vector(std::move(positions)).to_device(pool);
#else
            slot_map = troy::utils::Array<std::size_t>::from_vector(
                bfv_batch_slot_map(direct_encoder->slot_count())).to_device(pool);
#endif
#endif
        }
#endif
        keys = import_galois_keys(seal_keys, host, pool);
        check_cuda(cudaMemGetInfo(&settled, &total));
        std::clog << "GPU_SETUP " << initial << ' ' << settled << ' ' << total << std::endl;
        if (const char *value = std::getenv("MOECLIPSE_GPU_GROUP_BATCH")) {
            group_batch = std::stoul(value);
#ifdef MOECLIPSE_BFV_FUSED_ACCUMULATE
            constexpr std::size_t max_group_batch = 64;
#else
            constexpr std::size_t max_group_batch = 16;
#endif
            if (group_batch < 1 || group_batch > max_group_batch) {
                throw std::runtime_error("Unsupported GPU group batch size");
            }
        }
#ifdef MOECLIPSE_BFV_DIRECT
        giant_radix_ = std::getenv("MOECLIPSE_GPU_GIANT_RADIX") ? 8 : 0;
        batched_rotations = std::getenv("MOECLIPSE_BFV_BATCHED_ROTATIONS") != nullptr;
        if (const char *value = std::getenv("MOECLIPSE_BFV_DIAGONAL_BATCH")) {
            diagonal_batch = std::stoul(value);
            if (diagonal_batch != 128 && diagonal_batch != 256 && diagonal_batch != 512 &&
                diagonal_batch != 1024) {
                throw std::runtime_error("Unsupported BFV diagonal batch size");
            }
        }
#endif
    }

    void prepare(const std::vector<seal::Plaintext> &diagonals) {
        const char *mode = std::getenv("MOECLIPSE_GPU_RESIDENT_DIAGONALS");
        if (!mode || std::string(mode) != "1") {
            return;
        }
        release_diagonals();
        resident.reserve(diagonals.size());
        troy::Evaluator evaluator(device);
        for (std::size_t start = 0; start < diagonals.size(); start += 64) {
            const auto count = std::min<std::size_t>(64, diagonals.size() - start);
            auto chunk = lift(evaluator, diagonals, start, count);
            for (auto &value : chunk) {
                resident.push_back(std::move(value));
            }
        }
        check_cuda(cudaDeviceSynchronize());
    }

    seal::Ciphertext packed_matvec(
        const std::vector<seal::Plaintext> &diagonals, const seal::Ciphertext &input,
        std::size_t baby_count, std::size_t giant_count, std::size_t rotation_stride = 1) const;

#ifdef MOECLIPSE_BFV_DIRECT
    void prepare_interleaved(const troy::utils::Array<std::int64_t> &matrix, std::uint64_t prime,
                             std::size_t input, std::size_t output, std::size_t baby_count) {
        if (!direct_encoder) {
            throw std::runtime_error("Direct BFV encoder was not enabled");
        }
        const auto slots = direct_encoder->slot_count();
        if (slots != 4 * input || matrix.size() != input * output) {
            throw std::runtime_error("Invalid four-row BFV diagonal shape");
        }
        const auto chunk = diagonal_batch;
#ifdef MOECLIPSE_BFV_CONTIGUOUS
        const auto context = device->first_context_data().value();
        const auto moduli = context->parms().coeff_modulus().size();
        const auto stride = slots * moduli;
        if (!context->qualifiers().using_fast_plain_lift) {
            throw std::runtime_error("Contiguous BFV lift requires the frozen fast-lift moduli");
        }
        resident.clear();
        if (resident_ntt.size() != input * stride) {
            resident_ntt = troy::utils::Array<std::uint64_t>::create_uninitialized(input * stride, true, pool);
        }
        auto scratch = troy::utils::Array<std::uint64_t>::create_uninitialized(slots * chunk, true, pool);
        const troy::utils::NTTTableIndexer inverse_tables(
            troy::utils::ConstSlice<troy::utils::NTTTables>(context->plain_ntt_tables()));
        const troy::utils::NTTTableIndexer forward_tables(context->small_ntt_tables());
        for (std::size_t start = 0; start < input; start += chunk) {
            const auto count = std::min(chunk, input - start);
            const auto coefficients = scratch.slice(0, count * slots);
            const auto rns = resident_ntt.slice(start * stride, (start + count) * stride);
            check_cuda(pack_bfv_diagonals_contiguous(matrix.raw_pointer(), coefficients.raw_pointer(),
                slot_map.raw_pointer(), prime, input, output, baby_count, start, count));
            troy::utils::intt_inplace_ps(coefficients, count, 1, slots, inverse_tables);
            check_cuda(lift_bfv_diagonals_contiguous(coefficients.raw_pointer(), rns.raw_pointer(),
                context->plain_upper_half_increment().raw_pointer(), context->plain_upper_half_threshold(),
                slots, moduli, count));
            troy::utils::ntt_inplace_ps(rns, count, moduli, slots, forward_tables);
        }
#else
#ifndef MOECLIPSE_BFV_DIRECT_SCATTER
        auto values = troy::utils::Array<std::uint64_t>::create_uninitialized(slots * chunk, true, pool);
#endif
#ifdef MOECLIPSE_BFV_RESIDENT_LIFT
        const auto context = device->first_context_data().value();
#ifdef MOECLIPSE_BFV_HALF_DIAGONALS
        const auto half_stride = slots / 2 * context->parms().coeff_modulus().size();
        resident.clear();
        if (resident_half.size() != input * half_stride) {
            resident_half = troy::utils::Array<std::uint64_t>::create_uninitialized(input * half_stride, true, pool);
        }
#else
        const auto level = device->first_parms_id();
        if (resident.size() != input) {
            resident.clear();
            resident.resize(input);
            for (auto &plain : resident) {
                plain.to_device_inplace(pool);
                plain.resize_rns(*device, level, false, false);
                plain.is_ntt_form() = true;
            }
        }
#endif
#else
        resident.clear();
        resident.reserve(input);
        troy::Evaluator evaluator(device);
#endif
        for (std::size_t start = 0; start < input; start += chunk) {
            const auto count = std::min(chunk, input - start);
#ifdef MOECLIPSE_BFV_DIRECT_SCATTER
            std::vector<std::uint64_t *> destinations;
            destinations.reserve(count);
#ifdef MOECLIPSE_BFV_MIRROR_PREENCODE
            auto partial = troy::utils::Array<std::uint64_t>::create_uninitialized(count * (slots / 2), true, pool);
            for (std::size_t i = 0; i < count; ++i) {
                destinations.push_back(partial.raw_pointer() + i * (slots / 2));
            }
#else
            std::vector<troy::Plaintext> encoded(count);
            for (auto &plain : encoded) {
                plain.to_device_inplace(pool);
                plain.resize(slots, false, false);
                plain.poly_modulus_degree() = slots;
                plain.coeff_modulus_size() = 1;
                destinations.push_back(plain.data().raw_pointer());
            }
#endif
            const auto pointers = troy::utils::Array<std::uint64_t *>::from_vector(
                std::move(destinations)).to_device(pool);
#ifdef MOECLIPSE_BFV_FUSED_PACK_INTT
            if (prime != seal_context.first_context_data()->parms().plain_modulus().value()) {
                throw std::runtime_error("Plaintext modulus differs from the BFV packing context");
            }
            const auto plain_tables = context->plain_ntt_tables().get();
#ifdef MOECLIPSE_BFV_MIRROR_PREENCODE
            auto pack_coefficients = pack_half_intt_bfv_diagonals;
#else
            auto pack_coefficients = pack_intt_bfv_diagonals;
#endif
            check_cuda(pack_coefficients(matrix.raw_pointer(), pointers.raw_pointer(), slot_positions.raw_pointer(),
                                         slots, output, baby_count, start, count, plain_tables));
#else
            check_cuda(pack_bfv_diagonals(matrix.raw_pointer(), pointers.raw_pointer(), slot_map.raw_pointer(),
                                         prime, input, output, baby_count, start, count));
            check_cuda(cudaDeviceSynchronize());
            troy::utils::intt_inplace_b(troy::batch_utils::pcollect_poly(troy::batch_utils::collect_pointer(encoded)),
                                       slots, device->first_context_data().value()->plain_ntt_tables(), pool);
#endif
#else
            check_cuda(interleaved_slots(matrix.raw_pointer(), values.raw_pointer(), prime,
                                         input, output, baby_count, start, count));
            troy::utils::ConstSliceVec<std::uint64_t> vectors;
            vectors.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                vectors.push_back(values.const_slice(i * slots, (i + 1) * slots));
            }
            auto encoded = direct_encoder->encode_slice_new_batched(vectors, pool);
#endif
#ifdef MOECLIPSE_BFV_HALF_DIAGONALS
            const auto moduli = context->parms().coeff_modulus().size();
            if (!context->qualifiers().using_fast_plain_lift) {
                throw std::runtime_error("Half BFV diagonals require the frozen fast-lift moduli");
            }
            std::vector<std::uint64_t *> rns;
            rns.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                rns.push_back(resident_half.raw_pointer() + (start + i) * half_stride);
            }
            const auto rns_pointers = troy::utils::Array<std::uint64_t *>::from_vector(std::move(rns)).to_device(pool);
            const auto increments = context->plain_upper_half_increment().raw_pointer();
            const auto threshold = context->plain_upper_half_threshold();
            const auto tables = context->small_ntt_tables();
            check_cuda(lift_half_ntt_bfv_diagonals(pointers.raw_pointer(), rns_pointers.raw_pointer(), increments,
                                                   threshold, slots, count, tables, plain_tables));
            if (std::getenv("MOECLIPSE_BFV_VERIFY_HALF_DIAGONALS")) {
                auto full = troy::utils::Array<std::uint64_t>::create_uninitialized(count * slots * moduli, true, pool);
                std::vector<std::uint64_t *> entries;
                entries.reserve(count);
                for (std::size_t i = 0; i < count; ++i) {
                    entries.push_back(full.raw_pointer() + i * slots * moduli);
                }
                const auto full_pointers = troy::utils::Array<std::uint64_t *>::from_vector(std::move(entries)).to_device(pool);
                auto mismatch = troy::utils::Array<unsigned>::create_uninitialized(1, true, pool);
                check_cuda(cudaMemset(mismatch.raw_pointer(), 0, sizeof(unsigned)));
#ifdef MOECLIPSE_BFV_MIRROR_PREENCODE
                auto full_coefficients = troy::utils::Array<std::uint64_t>::create_uninitialized(count * slots, true, pool);
                std::vector<std::uint64_t *> coefficient_entries;
                coefficient_entries.reserve(count);
                for (std::size_t i = 0; i < count; ++i) {
                    coefficient_entries.push_back(full_coefficients.raw_pointer() + i * slots);
                }
                const auto coefficient_pointers = troy::utils::Array<std::uint64_t *>::from_vector(
                    std::move(coefficient_entries)).to_device(pool);
                check_cuda(pack_intt_bfv_diagonals(matrix.raw_pointer(), coefficient_pointers.raw_pointer(),
                    slot_positions.raw_pointer(), slots, output, baby_count, start, count, plain_tables));
                const auto *complete = coefficient_pointers.raw_pointer();
#else
                const auto *complete = pointers.raw_pointer();
#endif
                check_cuda(lift_ntt_bfv_diagonals(complete, full_pointers.raw_pointer(), increments,
                                                  threshold, slots, count, tables));
                check_cuda(compare_half_bfv_diagonals(rns_pointers.raw_pointer(), full_pointers.raw_pointer(),
                                                       moduli, count, mismatch.raw_pointer()));
                if (mismatch.to_host()[0]) {
                    throw std::runtime_error("Half BFV spectrum differs from the complete NTT");
                }
                std::clog << "BFV_HALF_NTT_DIFF " << count * slots * moduli << std::endl;
            }
            check_cuda(cudaDeviceSynchronize());
#else
            std::vector<troy::Plaintext *> views;
            views.reserve(count);
#ifdef MOECLIPSE_BFV_RESIDENT_LIFT
            for (std::size_t i = 0; i < count; ++i) {
                views.push_back(&resident[start + i]);
            }
            const auto destination = troy::batch_utils::pcollect_poly(views);
#ifdef MOECLIPSE_BFV_PARALLEL_LIFT
            if (!context->qualifiers().using_fast_plain_lift) {
                throw std::runtime_error("Parallel BFV lift requires the frozen fast-lift moduli");
            }
            std::vector<std::uint64_t *> rns;
            rns.reserve(count);
            for (const auto &poly : destination) {
                rns.push_back(poly.raw_pointer());
            }
            const auto rns_pointers = troy::utils::Array<std::uint64_t *>::from_vector(std::move(rns)).to_device(pool);
#ifdef MOECLIPSE_BFV_FUSED_LIFT_NTT
            check_cuda(lift_ntt_bfv_diagonals(pointers.raw_pointer(), rns_pointers.raw_pointer(),
                context->plain_upper_half_increment().raw_pointer(), context->plain_upper_half_threshold(),
                slots, count, context->small_ntt_tables()));
#else
            check_cuda(lift_bfv_diagonals(pointers.raw_pointer(), rns_pointers.raw_pointer(),
                                         context->plain_upper_half_increment().raw_pointer(),
                                         context->plain_upper_half_threshold(), slots,
                                         context->parms().coeff_modulus().size(), count));
#endif
            check_cuda(cudaDeviceSynchronize());
#else
            troy::scaling_variant::centralize_batched(troy::batch_utils::collect_const_pointer(encoded), context,
                                                      destination, slots, pool);
#endif
#ifndef MOECLIPSE_BFV_FUSED_LIFT_NTT
            troy::utils::ntt_inplace_bp(destination, slots, context->small_ntt_tables(), pool);
#endif
#else
            for (auto &value : encoded) {
                views.push_back(&value);
            }
            evaluator.transform_plain_to_ntt_inplace_batched(views, device->first_parms_id(), pool);
            for (auto &value : encoded) {
                resident.push_back(std::move(value));
            }
#endif
#endif
        }
#endif
        check_cuda(cudaDeviceSynchronize());
    }

#endif

    void release_diagonals() {
        resident.clear();
#ifdef MOECLIPSE_BFV_CONTIGUOUS
        resident_ntt.release();
#endif
#ifdef MOECLIPSE_BFV_HALF_DIAGONALS
        resident_half.release();
#endif
    }

private:
    const seal::SEALContext &seal_context;
    troy::MemoryPoolHandle pool;
    troy::HeContextPointer host;
    troy::HeContextPointer device;
    troy::GaloisKeys keys;
    std::size_t group_batch = 1;
    std::size_t giant_radix_ = 0;
    bool batched_rotations = false;
    std::vector<troy::Plaintext> resident;
#ifdef MOECLIPSE_BFV_HALF_DIAGONALS
    troy::utils::Array<std::uint64_t> resident_half;
#endif
#ifdef MOECLIPSE_BFV_FUSED_ROTATE
    struct RotationWorkspace {
        troy::utils::Array<RotationItem> items;
        troy::utils::Array<std::uint64_t> expanded;
        troy::utils::Array<std::uint64_t> products;
    };

    void rotate_batch(const troy::Evaluator &evaluator, const std::vector<const troy::Ciphertext *> &inputs,
                      const std::vector<troy::Ciphertext *> &outputs, int steps, bool add,
                      RotationWorkspace &workspace, bool verify) const;
#endif
#ifdef MOECLIPSE_BFV_CONTIGUOUS
    troy::utils::Array<std::uint64_t> resident_ntt;
#endif
#ifdef MOECLIPSE_BFV_DIRECT
    std::unique_ptr<troy::BatchEncoder> direct_encoder;
#ifdef MOECLIPSE_BFV_DIRECT_SCATTER
#ifdef MOECLIPSE_BFV_FUSED_PACK_INTT
    troy::utils::Array<std::uint16_t> slot_positions;
#else
    troy::utils::Array<std::size_t> slot_map;
#endif
#endif
    std::size_t diagonal_batch = 128;
#endif

    std::vector<troy::Plaintext> lift(const troy::Evaluator &evaluator,
                                    const std::vector<seal::Plaintext> &diagonals,
                                    std::size_t start, std::size_t count) const {
        std::vector<troy::Plaintext> entries;
        entries.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            entries.push_back(import_diagonal(diagonals[start + i], pool));
        }
        std::vector<troy::Plaintext *> views;
        for (auto &value : entries) {
            views.push_back(&value);
        }
        evaluator.transform_plain_to_ntt_inplace_batched(views, device->first_parms_id(), pool);
        return entries;
    }
};

#ifdef MOECLIPSE_BFV_FUSED_ROTATE
inline void CloudEvaluator::rotate_batch(const troy::Evaluator &evaluator,
                                         const std::vector<const troy::Ciphertext *> &inputs,
                                         const std::vector<troy::Ciphertext *> &outputs, int steps, bool add,
                                         RotationWorkspace &workspace, bool verify) const {
    const auto count = inputs.size();
    if (count == 0) {
        return;
    }
    const auto key_context = device->key_context_data().value();
    const auto tables = key_context->small_ntt_tables();
    const auto &galois = key_context->galois_tool();
    const auto element = galois.get_element_from_step(steps);
    const auto inverse = galois.get_element_from_step(-steps);
    if (key_context->parms().poly_modulus_degree() != rotation_degree || tables.size() != rotation_key_moduli ||
        !device->using_keyswitching() || !keys.has_key(element) || count != outputs.size()) {
        throw std::runtime_error("Unsupported fused BFV rotation context");
    }
    const auto key = keys.as_kswitch_keys().get_data_ptrs(troy::GaloisKeys::get_index(element));
    if (key.size() != rotation_digits || !key.on_device()) {
        throw std::runtime_error("Unexpected BFV rotation key layout");
    }

    std::vector<troy::Ciphertext> expected;
    if (verify) {
        expected = evaluator.rotate_rows_new_batched(inputs, steps, keys, pool);
        if (add) {
            for (std::size_t i = 0; i < count; ++i) {
                evaluator.add_inplace(expected[i], *outputs[i], pool);
            }
        }
    }

    if (workspace.items.size() < count) {
        workspace.items = troy::utils::Array<RotationItem>::create_uninitialized(count, true, pool);
        workspace.expanded = troy::utils::Array<std::uint64_t>::create_uninitialized(
            count * rotation_expanded_words, true, pool);
        workspace.products = troy::utils::Array<std::uint64_t>::create_uninitialized(
            count * rotation_product_words, true, pool);
    }
    std::vector<RotationItem> items;
    items.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto &input = *inputs[i];
        auto &output = *outputs[i];
        if (input.is_ntt_form() || input.parms_id() != device->first_parms_id() ||
            input.polynomial_count() != 2 || input.coeff_modulus_size() != rotation_digits || inputs[i] == outputs[i]) {
            throw std::runtime_error("Unexpected fused BFV rotation input");
        }
        if (add) {
            if (output.is_ntt_form() || output.parms_id() != input.parms_id() || output.polynomial_count() != 2) {
                throw std::runtime_error("Unexpected fused BFV rotation destination");
            }
        } else {
            output = troy::Ciphertext::like(input, false, pool);
        }
        items.push_back({input.data().raw_pointer(), output.data().raw_pointer()});
    }
    check_cuda(cudaMemcpy(workspace.items.raw_pointer(), items.data(), count * sizeof(RotationItem), cudaMemcpyHostToDevice));
    check_cuda(rotate_bfv_batch(workspace.items.raw_pointer(), count, inverse, add, workspace.expanded.raw_pointer(),
                                workspace.products.raw_pointer(), key, tables, key_context->rns_tool().inv_q_last_mod_q()));
    check_cuda(cudaStreamSynchronize(nullptr));

    if (verify) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto actual = outputs[i]->to_host();
            expected[i].to_host_inplace();
            const auto &got = actual.data();
            const auto &want = expected[i].data();
            if (got.size() != want.size() || !std::equal(got.raw_pointer(), got.raw_pointer() + got.size(), want.raw_pointer())) {
                throw std::runtime_error("Fused BFV rotation differs from Troy at step " + std::to_string(steps));
            }
        }
        std::clog << "BFV_ROTATION_DIFF " << steps << ' ' << count << ' ' << add << std::endl;
    }
}
#endif

inline seal::Ciphertext CloudEvaluator::packed_matvec(
    const std::vector<seal::Plaintext> &diagonals, const seal::Ciphertext &input,
    std::size_t baby_count, std::size_t giant_count, std::size_t rotation_stride) const {
    auto diagonal_count = resident.empty() ? diagonals.size() : resident.size();
#ifdef MOECLIPSE_BFV_HALF_DIAGONALS
    const auto half_stride = input.poly_modulus_degree() / 2 * input.coeff_modulus_size();
    const bool use_half = resident_half.size() != 0;
    if (use_half && half_stride) {
        diagonal_count = resident_half.size() / half_stride;
    }
#endif
#ifdef MOECLIPSE_BFV_CONTIGUOUS
    const auto stride = input.poly_modulus_degree() * input.coeff_modulus_size();
    if (stride && resident_ntt.size()) {
        diagonal_count = resident_ntt.size() / stride;
    }
#endif
    if (input.parms_id() != seal_context.first_parms_id() || input.is_ntt_form() ||
        input.size() != 2 || diagonal_count != baby_count * giant_count) {
        throw std::runtime_error("Unexpected formal BFV evaluator input");
    }
    std::size_t free_before = 0, total_bytes = 0;
    check_cuda(cudaMemGetInfo(&free_before, &total_bytes));
    std::size_t minimum_free = free_before;
    auto sample_memory = [&] {
        std::size_t sample = 0;
        check_cuda(cudaMemGetInfo(&sample, &total_bytes));
        minimum_free = std::min(minimum_free, sample);
    };
    auto encrypted = import_ciphertext(input, host, host->first_parms_id());
    encrypted.to_device_inplace(pool);
    troy::Evaluator evaluator(device);

#ifdef MOECLIPSE_BFV_FUSED_ROTATE
    RotationWorkspace rotation_workspace;
    const bool verify_rotations = std::getenv("MOECLIPSE_BFV_VERIFY_ROTATIONS") != nullptr;
#endif
    std::vector<troy::Ciphertext> babies;
    babies.reserve(baby_count);
    if (batched_rotations) {
        if (giant_radix_ || (baby_count & (baby_count - 1)) || (giant_count & (giant_count - 1)) ||
            (group_batch & (group_batch - 1)) || group_batch > giant_count) {
            throw std::runtime_error("Batched BFV rotations require power-of-two groups");
        }
        babies.push_back(std::move(encrypted));
        for (std::size_t width = 1; width < baby_count; width *= 2) {
            std::vector<const troy::Ciphertext *> inputs;
            std::vector<troy::Ciphertext *> outputs;
            inputs.reserve(width);
            outputs.reserve(width);
            babies.resize(2 * width);
            for (std::size_t i = 0; i < width; ++i) {
                inputs.push_back(&babies[i]);
                outputs.push_back(&babies[i + width]);
            }
#ifdef MOECLIPSE_BFV_FUSED_ROTATE
            rotate_batch(evaluator, inputs, outputs, static_cast<int>(width * rotation_stride), false,
                         rotation_workspace, verify_rotations);
#else
            evaluator.rotate_rows_batched(inputs, static_cast<int>(width * rotation_stride), keys, outputs, pool);
#endif
        }
        std::vector<troy::Ciphertext *> baby_views;
        for (auto &baby : babies) {
            baby_views.push_back(&baby);
        }
        evaluator.transform_to_ntt_inplace_batched(baby_views, pool);
    } else {
        babies.push_back(encrypted.clone(pool));
        for (std::size_t i = 1; i < baby_count; ++i) {
            babies.push_back(evaluator.rotate_rows_new(encrypted, static_cast<int>(i * rotation_stride), keys, pool));
        }
        for (auto &baby : babies) {
            evaluator.transform_to_ntt_inplace(baby);
        }
    }
    troy::Ciphertext total;
    std::vector<troy::Ciphertext> major_sums;
    if (giant_radix_) {
        if (giant_count != giant_radix_ * giant_radix_) {
            throw std::runtime_error("Unexpected radix for BFV giant groups");
        }
        major_sums.resize(giant_radix_);
    }
    const auto rotation_step = baby_count * rotation_stride;
    auto fold_groups = [&](std::vector<troy::Ciphertext> &groups, std::size_t step) {
        for (std::size_t width = 1; width < groups.size(); width *= 2) {
#ifndef MOECLIPSE_BFV_FUSED_ROTATE
            std::vector<troy::Ciphertext *> rotate;
#endif
            std::vector<troy::Ciphertext *> destinations;
            std::vector<const troy::Ciphertext *> sources;
            for (std::size_t i = width; i < groups.size(); i += 2 * width) {
#ifndef MOECLIPSE_BFV_FUSED_ROTATE
                rotate.push_back(&groups[i]);
#endif
                destinations.push_back(&groups[i - width]);
                sources.push_back(&groups[i]);
            }
#ifdef MOECLIPSE_BFV_FUSED_ROTATE
            rotate_batch(evaluator, sources, destinations, static_cast<int>(width * step), true,
                         rotation_workspace, verify_rotations);
#else
            evaluator.rotate_rows_inplace_batched(rotate, static_cast<int>(width * step), keys, pool);
            evaluator.add_inplace_batched(destinations, sources, pool);
#endif
        }
    };
    for (std::size_t start = 0; start < giant_count; start += group_batch) {
        const auto count = std::min(group_batch, giant_count - start);
        const std::size_t offset = start * baby_count;
        std::vector<troy::Plaintext> scratch;
        if (resident.empty()
#ifdef MOECLIPSE_BFV_HALF_DIAGONALS
            && !use_half
#endif
#ifdef MOECLIPSE_BFV_CONTIGUOUS
            && !resident_ntt.size()
#endif
        ) {
            scratch = lift(evaluator, diagonals, offset, count * baby_count);
        }
        const auto *encoded = resident.empty() ? scratch.data() : resident.data() + offset;
        std::vector<troy::Ciphertext> groups;
        groups.reserve(count);
        std::vector<troy::Ciphertext *> group_views;
#ifdef MOECLIPSE_BFV_FUSED_ACCUMULATE
        std::vector<const std::uint64_t *> pointers;
        pointers.reserve(baby_count + count * (1 + baby_count));
        for (const auto &baby : babies) {
            pointers.push_back(baby.data().raw_pointer());
        }
        for (std::size_t i = 0; i < count; ++i) {
            groups.push_back(troy::Ciphertext::like(babies.front(), false, pool));
            group_views.push_back(&groups.back());
            pointers.push_back(groups.back().data().raw_pointer());
            for (std::size_t j = 0; j < baby_count; ++j) {
#ifdef MOECLIPSE_BFV_HALF_DIAGONALS
                if (use_half) {
                    pointers.push_back(resident_half.raw_pointer() + (offset + i * baby_count + j) * half_stride);
                    continue;
                }
#endif
#ifdef MOECLIPSE_BFV_CONTIGUOUS
                if (resident_ntt.size()) {
                    pointers.push_back(resident_ntt.raw_pointer() + (offset + i * baby_count + j) * stride);
                    continue;
                }
#endif
                pointers.push_back(encoded[i * baby_count + j].const_poly().raw_pointer());
            }
        }
        const auto &parms = device->first_context_data().value()->parms();
        const auto device_pointers = troy::utils::Array<const std::uint64_t *>::from_vector(
            std::move(pointers)).to_device(pool);
#ifdef MOECLIPSE_BFV_HALF_DIAGONALS
        auto accumulate = use_half ? accumulate_half_diagonals : accumulate_diagonals;
#else
        auto accumulate = accumulate_diagonals;
#endif
        check_cuda(accumulate(device_pointers.raw_pointer(), parms.coeff_modulus(), parms.poly_modulus_degree(),
                              baby_count, count));
        check_cuda(cudaDeviceSynchronize());
#else
        std::vector<troy::Ciphertext *> destinations;
        std::vector<const troy::Ciphertext *> baby_views;
        std::vector<const troy::Plaintext *> plain_views;
        for (std::size_t i = 0; i < count; ++i) {
            groups.push_back(troy::Ciphertext::like(babies.front(), true, pool));
            group_views.push_back(&groups.back());
            for (std::size_t j = 0; j < baby_count; ++j) {
                destinations.push_back(&groups.back());
                baby_views.push_back(&babies[j]);
                plain_views.push_back(&encoded[i * baby_count + j]);
            }
        }
        evaluator.multiply_plain_accumulate(baby_views, plain_views, destinations, false, pool);
#endif
        evaluator.transform_from_ntt_inplace_batched(group_views, pool);
        if (batched_rotations) {
            fold_groups(groups, rotation_step);
            major_sums.push_back(std::move(groups.front()));
        } else if (giant_radix_) {
            for (std::size_t digit = 1; digit < giant_radix_; ++digit) {
                std::vector<troy::Ciphertext *> rotate;
                for (std::size_t i = 0; i < count; ++i) {
                    if ((start + i) % giant_radix_ == digit) {
                        rotate.push_back(&groups[i]);
                    }
                }
                if (!rotate.empty()) {
                    evaluator.rotate_rows_inplace_batched(rotate, static_cast<int>(digit * rotation_step), keys, pool);
                }
            }
            for (std::size_t i = 0; i < count; ++i) {
                auto &major = major_sums[(start + i) / giant_radix_];
                if ((start + i) % giant_radix_ == 0) {
                    major = std::move(groups[i]);
                } else {
                    evaluator.add_inplace(major, groups[i], pool);
                }
            }
        } else {
            for (std::size_t bit = 0; (std::size_t(1) << bit) < start + count; ++bit) {
                std::vector<troy::Ciphertext *> rotate;
                for (std::size_t i = 0; i < count; ++i) {
                    if ((start + i) & (std::size_t(1) << bit)) {
                        rotate.push_back(&groups[i]);
                    }
                }
                if (!rotate.empty()) {
                    evaluator.rotate_rows_inplace_batched(rotate, static_cast<int>(rotation_step << bit), keys, pool);
                }
            }
            for (std::size_t i = 0; i < count; ++i) {
                if (start + i == 0) {
                    total = std::move(groups[i]);
                } else {
                    evaluator.add_inplace(total, groups[i], pool);
                }
            }
        }
        if (start % 8 == 0) {
            sample_memory();
        }
    }
    if (batched_rotations) {
        fold_groups(major_sums, group_batch * rotation_step);
        total = std::move(major_sums.front());
    } else if (giant_radix_) {
        total = std::move(major_sums.front());
        for (std::size_t digit = 1; digit < giant_radix_; ++digit) {
            auto &major = major_sums[digit];
            evaluator.rotate_rows_inplace(major, static_cast<int>(digit * giant_radix_ * rotation_step), keys, pool);
            evaluator.add_inplace(total, major, pool);
        }
    }
    check_cuda(cudaDeviceSynchronize());
    sample_memory();
    total.to_host_inplace();
    seal::Ciphertext output;
    output.resize(seal_context, input.parms_id(), total.polynomial_count());
    output.is_ntt_form() = total.is_ntt_form();
    output.correction_factor() = total.correction_factor();
    if (output.size() * output.poly_modulus_degree() * output.coeff_modulus_size() != total.data().size()) {
        throw std::runtime_error("Troy/SEAL ciphertext layout mismatch");
    }
    std::copy_n(total.data().raw_pointer(), total.data().size(), output.data());
    std::clog << "GPU_SAMPLE " << free_before << ' ' << minimum_free << ' ' << total_bytes << std::endl;
    return output;
}

}  // namespace moeclipse_gpu
