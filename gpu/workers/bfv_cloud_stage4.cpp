/* Experiment 23.2d: Microsoft SEAL 4.1 packed BFV + centered CRT worker. */
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>
#include "seal/seal.h"
#include "troy_bfv.hpp"

using boost::multiprecision::cpp_int;
using Clock = std::chrono::steady_clock;
using U128 = unsigned __int128;

namespace {
constexpr std::size_t kN = 8192;
constexpr std::size_t kSlots = 8192;
constexpr std::size_t kRowSlots = 4096;
constexpr std::size_t kInput = 2048;
constexpr std::size_t kOutput = 1024;
constexpr std::size_t kBaby = 32;
constexpr std::size_t kGiants = 64;
constexpr std::size_t kPackedRows = 4;
constexpr std::size_t kStride = kRowSlots / kInput;
static_assert(kStride == 2 && kPackedRows == 2 * kStride);

constexpr std::size_t packed_slot(std::size_t row, std::size_t position) {
  return (row / kStride) * kRowSlots + position * kStride + row % kStride;
}

double seconds_since(const Clock::time_point &start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::vector<std::uint64_t> parse_primes(const std::string &text) {
  std::vector<std::uint64_t> result;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (!item.empty()) result.push_back(std::stoull(item));
  }
  if (result.empty()) throw std::invalid_argument("no plaintext primes");
  return result;
}

std::vector<int> rotation_steps() {
  std::vector<int> steps;
  if (std::getenv("MOECLIPSE_BFV_BATCHED_ROTATIONS")) {
    for (int step = 1; step < static_cast<int>(kInput); step <<= 1) steps.push_back(kStride * step);
    return steps;
  }
  for (int step = 1; step < static_cast<int>(kBaby); ++step) steps.push_back(kStride * step);
  if (std::getenv("MOECLIPSE_GPU_GIANT_RADIX")) {
    for (int digit = 1; digit < 8; ++digit) {
      steps.push_back(digit * kBaby * kStride);
      steps.push_back(digit * 8 * kBaby * kStride);
    }
  } else {
    for (int step = static_cast<int>(kBaby); step <= 1024; step <<= 1) steps.push_back(kStride * step);
  }
  return steps;
}

std::string path_join(const std::string &directory, const std::string &name) {
  return directory + "/" + name;
}

std::string channel_file(const std::string &directory, std::size_t channel,
                         const std::string &suffix) {
  if (suffix == ".input.ct" || suffix == ".output.ct") {
    const std::string key = (suffix == ".input.ct" ? "MOECLIPSE_BFV_INPUT_" : "MOECLIPSE_BFV_OUTPUT_")
                            + std::to_string(channel);
    if (const auto *path = std::getenv(key.c_str())) return path;
  }
  return path_join(directory, "channel_" + std::to_string(channel) + suffix);
}

std::uint64_t file_size(const std::string &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("cannot stat " + path);
  return static_cast<std::uint64_t>(file.tellg());
}

template <typename T>
std::uint64_t save_seal(const T &object, const std::string &path) {
  std::ofstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot write " + path);
  object.save(file, seal::compr_mode_type::none);
  file.close();
  return file_size(path);
}

std::uint64_t rss_kb() {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 0;
  return static_cast<std::uint64_t>(usage.ru_maxrss);
}

std::string u128_string(U128 value) {
  if (value == 0) return "0";
  std::string result;
  while (value) {
    result.push_back(static_cast<char>('0' + value % 10));
    value /= 10;
  }
  std::reverse(result.begin(), result.end());
  return result;
}

U128 parse_u128(const std::string &text) {
  U128 value = 0;
  for (char c : text) {
    if (c < '0' || c > '9') throw std::invalid_argument("invalid uint128");
    value = value * 10 + static_cast<unsigned>(c - '0');
  }
  return value;
}

cpp_int u128_cpp(U128 value) {
  cpp_int result = static_cast<std::uint64_t>(value >> 64);
  result <<= 64;
  result += static_cast<std::uint64_t>(value);
  return result;
}

U128 cpp_to_u128(const cpp_int &value) {
  const cpp_int mask = (cpp_int(1) << 64) - 1;
  std::uint64_t low = static_cast<std::uint64_t>(value & mask);
  std::uint64_t high = static_cast<std::uint64_t>((value >> 64) & mask);
  return (static_cast<U128>(high) << 64) | low;
}

std::vector<U128> random_u128(std::size_t count) {
  std::vector<U128> result(count);
  std::ifstream entropy("/dev/urandom", std::ios::binary);
  if (!entropy) throw std::runtime_error("cannot open /dev/urandom");
  std::array<unsigned char, 16> bytes{};
  for (U128 &value : result) {
    if (!entropy.read(reinterpret_cast<char *>(bytes.data()), bytes.size()))
      throw std::runtime_error("short /dev/urandom read");
    value = 0;
    for (unsigned char byte : bytes) value = (value << 8) | byte;
  }
  return result;
}

std::uint64_t u128_mod(U128 value, std::uint64_t modulus) {
  return static_cast<std::uint64_t>(value % modulus);
}

std::uint64_t signed_mod(std::int64_t value, std::uint64_t modulus) {
  if (value >= 0) return static_cast<std::uint64_t>(value) % modulus;
  std::uint64_t magnitude = static_cast<std::uint64_t>(-static_cast<__int128>(value));
  std::uint64_t reduced = magnitude % modulus;
  return reduced ? modulus - reduced : 0;
}

std::uint64_t mul_mod(std::uint64_t a, std::uint64_t b, std::uint64_t p) {
  return static_cast<std::uint64_t>((static_cast<U128>(a) * b) % p);
}

std::uint64_t pow_mod(std::uint64_t base, std::uint64_t exponent,
                      std::uint64_t modulus) {
  std::uint64_t result = 1;
  while (exponent) {
    if (exponent & 1) result = mul_mod(result, base, modulus);
    base = mul_mod(base, base, modulus);
    exponent >>= 1;
  }
  return result;
}

struct CrtData {
  cpp_int product{1};
  std::vector<cpp_int> partial;
  std::vector<std::uint64_t> inverse;
};

CrtData build_crt(const std::vector<std::uint64_t> &primes) {
  CrtData data;
  for (auto p : primes) data.product *= p;
  for (auto p : primes) {
    cpp_int part = data.product / p;
    std::uint64_t part_mod = static_cast<std::uint64_t>(part % p);
    data.partial.push_back(part);
    data.inverse.push_back(pow_mod(part_mod, p - 2, p));
  }
  return data;
}

cpp_int centered_crt(const std::vector<std::uint64_t> &residues,
                     const CrtData &crt) {
  cpp_int value = 0;
  for (std::size_t i = 0; i < residues.size(); ++i)
    value += cpp_int(residues[i]) * crt.partial[i] * crt.inverse[i];
  value %= crt.product;
  if (value > crt.product / 2) value -= crt.product;
  return value;
}

std::shared_ptr<seal::SEALContext> make_context(std::uint64_t plain_prime) {
  seal::EncryptionParameters parms(seal::scheme_type::bfv);
  parms.set_poly_modulus_degree(kN);
  parms.set_coeff_modulus(seal::CoeffModulus::BFVDefault(kN));
  parms.set_plain_modulus(plain_prime);
  auto context = std::make_shared<seal::SEALContext>(parms, true,
                                                     seal::sec_level_type::tc128);
  if (!context->parameters_set())
    throw std::runtime_error(std::string("SEAL rejected BFV parameters: ") +
                             context->parameter_error_message());
  seal::BatchEncoder encoder(*context);
  if (encoder.slot_count() != kSlots)
    throw std::runtime_error("BatchEncoder slot-count mismatch");
  return context;
}

std::vector<std::uint64_t> coeff_moduli(const seal::SEALContext &context) {
  std::vector<std::uint64_t> result;
  for (const auto &modulus : context.key_context_data()->parms().coeff_modulus())
    result.push_back(modulus.value());
  return result;
}

template <typename Word>
void print_bfv_binary(const std::string &label, const std::vector<Word> &values) {
  static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
  std::cout << label << "_BINARY " << values.size() << '\n';
  std::cout.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(Word));
  std::cout.flush();
}

void print_u128_vector(const std::string &label, const std::vector<U128> &values) {
  if (std::getenv("MOECLIPSE_BFV_BINARY_AUDIT")) {
    static_assert(sizeof(U128) == 16);
    print_bfv_binary(label, values);
    return;
  }
  std::cout << label;
  for (U128 value : values) std::cout << ' ' << u128_string(value);
  std::cout << std::endl;
}

void print_cpp_vector(const std::string &label, const std::vector<cpp_int> &values) {
  if (std::getenv("MOECLIPSE_BFV_BINARY_AUDIT")) {
    using Encoded = std::array<std::uint64_t, 3>;
    static_assert(sizeof(Encoded) == 24);
    const cpp_int limit = cpp_int(1) << 191;
    const cpp_int modulus = limit << 1;
    std::vector<Encoded> encoded;
    encoded.reserve(values.size());
    for (const auto &value : values) {
      if (value < -limit || value >= limit)
        throw std::runtime_error("BFV CRT audit value exceeds signed 192-bit range");
      const cpp_int unsigned_value = value < 0 ? modulus + value : value;
      const U128 low = cpp_to_u128(unsigned_value);
      encoded.push_back({static_cast<std::uint64_t>(low), static_cast<std::uint64_t>(low >> 64),
                         static_cast<std::uint64_t>(unsigned_value >> 128)});
    }
    print_bfv_binary(label, encoded);
    return;
  }
  std::cout << label;
  for (const cpp_int &value : values) std::cout << ' ' << value;
  std::cout << std::endl;
}

void print_u64_vector(const std::string &label,
                      const std::vector<std::uint64_t> &values) {
  std::cout << label;
  for (auto value : values) std::cout << ' ' << value;
  std::cout << std::endl;
}

struct EdgeChannel {
  std::uint64_t prime{};
  std::shared_ptr<seal::SEALContext> context;
  seal::SecretKey secret_key;
  seal::PublicKey public_key;
  seal::GaloisKeys galois_keys;
  std::unique_ptr<seal::BatchEncoder> encoder;
  std::unique_ptr<seal::Encryptor> encryptor;
  std::unique_ptr<seal::Decryptor> decryptor;
};

struct CloudChannel {
  std::uint64_t prime{};
  std::shared_ptr<seal::SEALContext> context;
  seal::PublicKey public_key;
  seal::GaloisKeys galois_keys;
  std::unique_ptr<seal::BatchEncoder> encoder;
  std::unique_ptr<seal::Evaluator> evaluator;
  std::vector<seal::Plaintext> diagonals;
  std::unique_ptr<moeclipse_gpu::CloudEvaluator> accelerator;
};

seal::Ciphertext packed_matvec(CloudChannel &channel,
                               const seal::Ciphertext &input) {
  std::vector<seal::Ciphertext> baby(kBaby);
  baby[0] = input;
  for (std::size_t j = 1; j < kBaby; ++j)
    channel.evaluator->rotate_rows(input, static_cast<int>(j),
                                   channel.galois_keys, baby[j]);

  // Each baby ciphertext is reused by all 64 giant groups.
  // Keep those copies in NTT form, multiply/add in NTT form, and perform
  // one inverse transform per group before the unchanged automorphisms.
  for (auto &value : baby) channel.evaluator->transform_to_ntt_inplace(value);
  seal::Ciphertext total;
  bool total_set = false;
  for (std::size_t giant = 0; giant < kGiants; ++giant) {
    seal::Ciphertext group;
    seal::Plaintext diagonal_ntt;
    channel.evaluator->transform_to_ntt(
        channel.diagonals[giant * kBaby], input.parms_id(), diagonal_ntt);
    channel.evaluator->multiply_plain(baby[0], diagonal_ntt, group);
    for (std::size_t j = 1; j < kBaby; ++j) {
      seal::Ciphertext product;
      channel.evaluator->transform_to_ntt(
          channel.diagonals[giant * kBaby + j], input.parms_id(), diagonal_ntt);
      channel.evaluator->multiply_plain(baby[j], diagonal_ntt, product);
      channel.evaluator->add_inplace(group, product);
    }
    channel.evaluator->transform_from_ntt_inplace(group);
    if (giant) {
      for (std::size_t bit = 0; bit < 6; ++bit) {
        if ((giant >> bit) & 1)
          channel.evaluator->rotate_rows_inplace(
              group, static_cast<int>(kBaby << bit), channel.galois_keys);
      }
    }
    if (!total_set) {
      total = std::move(group);
      total_set = true;
    } else {
      channel.evaluator->add_inplace(total, group);
    }
  }
  return total;
}

std::vector<std::int64_t> load_w0(const std::string &directory) {
  std::vector<std::int64_t> matrix(kOutput * kInput);
  const auto *path = std::getenv("MOECLIPSE_BFV_WEIGHT");
  std::ifstream file(path ? std::string(path) : path_join(directory, "w0_int64.bin"), std::ios::binary);
  if (!file.read(reinterpret_cast<char *>(matrix.data()),
                 static_cast<std::streamsize>(matrix.size() * sizeof(std::int64_t))))
    throw std::runtime_error("cannot read complete W0 file");
  return matrix;
}

void precompute_diagonals(CloudChannel &channel,
                          const std::vector<std::int64_t> &matrix) {
  channel.diagonals.resize(kInput);
  std::vector<std::uint64_t> slots(kSlots, 0);
  for (std::size_t diagonal = 0; diagonal < kInput; ++diagonal) {
    std::fill(slots.begin(), slots.end(), 0);
    std::size_t giant_shift = (diagonal / kBaby) * kBaby;
    for (std::size_t position = 0; position < kInput; ++position) {
      std::size_t output = (position + kInput - giant_shift) % kInput;
      if (output < kOutput) {
        std::size_t column = (output + diagonal) % kInput;
        const auto value = signed_mod(matrix[output * kInput + column], channel.prime);
        for (std::size_t row = 0; row < kPackedRows; ++row)
          slots[packed_slot(row, position)] = value;
      }
    }
    channel.encoder->encode(slots, channel.diagonals[diagonal]);
  }
}

int tiny_test(const std::vector<std::uint64_t> &primes) {
  constexpr std::size_t rows = 8, columns = 16;
  std::array<std::int64_t, rows * columns> matrix{};
  bool positive = false, negative = false;
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < columns; ++c) {
      auto value = static_cast<std::int64_t>(((r + 3) * (c + 5)) % 23) - 11;
      matrix[r * columns + c] = value;
      positive = positive || value > 0;
      negative = negative || value < 0;
    }
  }
  std::array<U128, columns> input{};
  input[0] = 0;
  input[1] = 1;
  input[2] = static_cast<U128>(1) << 64;
  input[3] = static_cast<U128>(1) << 127;
  input[4] = ~static_cast<U128>(0);
  auto random_values = random_u128(columns - 5);
  for (std::size_t i = 5; i < columns; ++i) input[i] = random_values[i - 5];
  auto pc_random = random_u128(rows);

  std::vector<std::vector<std::uint64_t>> residues(
      primes.size(), std::vector<std::uint64_t>(rows));
  std::vector<std::size_t> channel_mismatches(primes.size(), 0);
  for (std::size_t channel = 0; channel < primes.size(); ++channel) {
    auto context = make_context(primes[channel]);
    seal::KeyGenerator keygen(*context);
    seal::PublicKey public_key;
    seal::GaloisKeys galois_keys;
    keygen.create_public_key(public_key);
    std::vector<int> tiny_steps(columns - 1);
    std::iota(tiny_steps.begin(), tiny_steps.end(), 1);
    keygen.create_galois_keys(tiny_steps, galois_keys);
    seal::BatchEncoder encoder(*context);
    seal::Encryptor encryptor(*context, public_key);
    seal::Evaluator evaluator(*context);
    seal::Decryptor decryptor(*context, keygen.secret_key());

    std::vector<std::uint64_t> slots(kSlots);
    for (std::size_t i = 0; i < kSlots; ++i)
      slots[i] = u128_mod(input[i % columns], primes[channel]);
    seal::Plaintext plain;
    seal::Ciphertext encrypted;
    encoder.encode(slots, plain);
    encryptor.encrypt(plain, encrypted);

    seal::Ciphertext result;
    bool result_set = false;
    for (std::size_t diagonal = 0; diagonal < columns; ++diagonal) {
      seal::Ciphertext rotated;
      if (diagonal == 0) rotated = encrypted;
      else evaluator.rotate_rows(encrypted, static_cast<int>(diagonal),
                                 galois_keys, rotated);
      std::fill(slots.begin(), slots.end(), 0);
      for (std::size_t s = 0; s < kSlots; ++s) {
        std::size_t output = s % columns;
        if (output < rows)
          slots[s] = signed_mod(
              matrix[output * columns + (output + diagonal) % columns],
              primes[channel]);
      }
      seal::Plaintext diagonal_plain;
      encoder.encode(slots, diagonal_plain);
      evaluator.multiply_plain_inplace(rotated, diagonal_plain);
      if (!result_set) {
        result = std::move(rotated);
        result_set = true;
      } else evaluator.add_inplace(result, rotated);
    }
    std::fill(slots.begin(), slots.end(), 0);
    for (std::size_t j = 0; j < rows; ++j)
      slots[j] = (primes[channel] - u128_mod(pc_random[j], primes[channel])) %
                 primes[channel];
    seal::Plaintext mask;
    encoder.encode(slots, mask);
    evaluator.add_plain_inplace(result, mask);
    decryptor.decrypt(result, plain);
    encoder.decode(plain, slots);

    for (std::size_t j = 0; j < rows; ++j) {
      residues[channel][j] = slots[j];
      std::uint64_t expected =
          (primes[channel] - u128_mod(pc_random[j], primes[channel])) %
          primes[channel];
      for (std::size_t i = 0; i < columns; ++i) {
        expected += mul_mod(signed_mod(matrix[j * columns + i], primes[channel]),
                            u128_mod(input[i], primes[channel]), primes[channel]);
        if (expected >= primes[channel]) expected -= primes[channel];
      }
      if (slots[j] != expected) ++channel_mismatches[channel];
    }
  }

  CrtData crt = build_crt(primes);
  std::size_t crt_mismatches = 0, ring_mismatches = 0;
  const cpp_int ring = cpp_int(1) << 128;
  for (std::size_t j = 0; j < rows; ++j) {
    cpp_int reference = -u128_cpp(pc_random[j]);
    for (std::size_t i = 0; i < columns; ++i)
      reference += cpp_int(matrix[j * columns + i]) * u128_cpp(input[i]);
    std::vector<std::uint64_t> coordinate(primes.size());
    for (std::size_t channel = 0; channel < primes.size(); ++channel)
      coordinate[channel] = residues[channel][j];
    cpp_int recovered = centered_crt(coordinate, crt);
    if (recovered != reference) ++crt_mismatches;
    cpp_int recovered_ring = recovered % ring;
    if (recovered_ring < 0) recovered_ring += ring;
    cpp_int reference_ring = reference % ring;
    if (reference_ring < 0) reference_ring += ring;
    if (recovered_ring != reference_ring) ++ring_mismatches;
  }
  std::cout << "TINY_SIGNED_POSITIVE " << positive << std::endl;
  std::cout << "TINY_SIGNED_NEGATIVE " << negative << std::endl;
  std::cout << "TINY_CHANNEL_MISMATCHES";
  for (auto value : channel_mismatches) std::cout << ' ' << value;
  std::cout << std::endl;
  std::cout << "TINY_CRT_MISMATCHES " << crt_mismatches << std::endl;
  std::cout << "TINY_RING_MISMATCHES " << ring_mismatches << std::endl;
  return (std::accumulate(channel_mismatches.begin(), channel_mismatches.end(),
                          std::size_t(0)) == 0 &&
          crt_mismatches == 0 && ring_mismatches == 0 && positive && negative)
             ? 0 : 1;
}

int edge_worker(const std::string &directory,
                const std::vector<std::uint64_t> &primes) {
  const auto parameter_start = Clock::now();
  std::vector<EdgeChannel> channels(primes.size());
  for (std::size_t i = 0; i < primes.size(); ++i) {
    channels[i].prime = primes[i];
    channels[i].context = make_context(primes[i]);
  }
  const double parameter_seconds = seconds_since(parameter_start);

  double keygen_seconds = 0, galois_seconds = 0;
  std::uint64_t public_key_bytes = 0, galois_key_bytes = 0;
  auto steps = rotation_steps();
  for (std::size_t i = 0; i < channels.size(); ++i) {
    auto start = Clock::now();
    seal::KeyGenerator keygen(*channels[i].context);
    channels[i].secret_key = keygen.secret_key();
    keygen.create_public_key(channels[i].public_key);
    keygen_seconds += seconds_since(start);
    start = Clock::now();
    keygen.create_galois_keys(steps, channels[i].galois_keys);
    galois_seconds += seconds_since(start);
    public_key_bytes += save_seal(
        channels[i].public_key, channel_file(directory, i, ".pk"));
    galois_key_bytes += save_seal(
        channels[i].galois_keys, channel_file(directory, i, ".gk"));
    channels[i].encoder =
        std::make_unique<seal::BatchEncoder>(*channels[i].context);
    channels[i].encryptor =
        std::make_unique<seal::Encryptor>(*channels[i].context,
                                          channels[i].public_key);
    channels[i].decryptor =
        std::make_unique<seal::Decryptor>(*channels[i].context,
                                          channels[i].secret_key);
  }
  const auto crt_start = Clock::now();
  CrtData crt = build_crt(primes);
  const double crt_setup_seconds = seconds_since(crt_start);

  std::cout << "READY EDGE " << static_cast<long>(getpid()) << ' '
            << parameter_seconds << ' ' << keygen_seconds << ' '
            << galois_seconds << ' ' << crt_setup_seconds << ' '
            << public_key_bytes << ' ' << galois_key_bytes << ' '
            << steps.size() << ' ' << rss_kb() << std::endl;
  print_u64_vector("COEFF_MODULUS", coeff_moduli(*channels[0].context));

  std::vector<U128> re;
  std::string command;
  while (std::cin >> command) {
    if (command == "CALL") {
      re = random_u128(kPackedRows * kInput);
      std::vector<std::vector<std::uint64_t>> reduced(
          channels.size(), std::vector<std::uint64_t>(kPackedRows * kInput));
      auto start = Clock::now();
      for (std::size_t c = 0; c < channels.size(); ++c)
        for (std::size_t i = 0; i < kPackedRows * kInput; ++i)
          reduced[c][i] = u128_mod(re[i], channels[c].prime);
      const double reduction_seconds = seconds_since(start);

      double packing_seconds = 0, encryption_seconds = 0;
      std::uint64_t input_bytes = 0;
      for (std::size_t c = 0; c < channels.size(); ++c) {
        std::vector<std::uint64_t> slots(kSlots, 0);
        for (std::size_t row = 0; row < kPackedRows; ++row)
          for (std::size_t i = 0; i < kInput; ++i)
            slots[packed_slot(row, i)] = reduced[c][row * kInput + i];
        seal::Plaintext plain;
        start = Clock::now();
        channels[c].encoder->encode(slots, plain);
        packing_seconds += seconds_since(start);
        seal::Ciphertext encrypted;
        start = Clock::now();
        channels[c].encryptor->encrypt(plain, encrypted);
        encryption_seconds += seconds_since(start);
        input_bytes += save_seal(
            encrypted, channel_file(directory, c, ".input.ct"));
      }
      std::cout << "INPUT_READY " << reduction_seconds << ' '
                << packing_seconds << ' ' << encryption_seconds << ' '
                << input_bytes << ' ' << channels.size() << std::endl;
      print_u128_vector("AUDIT_RE", re);
      continue;
    }
    if (command == "DECRYPT") {
      if (re.size() != kPackedRows * kInput) throw std::runtime_error("CALL not run");
      std::vector<std::vector<std::uint64_t>> residues(
          channels.size(), std::vector<std::uint64_t>(kPackedRows * kOutput));
      double load_seconds = 0, decrypt_seconds = 0;
      int minimum_noise = 1000000;
      for (std::size_t c = 0; c < channels.size(); ++c) {
        seal::Ciphertext output;
        auto start = Clock::now();
        std::ifstream file(channel_file(directory, c, ".output.ct"),
                           std::ios::binary);
        output.load(*channels[c].context, file);
        load_seconds += seconds_since(start);
        minimum_noise = std::min(
            minimum_noise,
            channels[c].decryptor->invariant_noise_budget(output));
        seal::Plaintext plain;
        std::vector<std::uint64_t> slots;
        start = Clock::now();
        channels[c].decryptor->decrypt(output, plain);
        channels[c].encoder->decode(plain, slots);
        decrypt_seconds += seconds_since(start);
        for (std::size_t row = 0; row < kPackedRows; ++row)
          for (std::size_t j = 0; j < kOutput; ++j)
            residues[c][row * kOutput + j] = slots[packed_slot(row, j)];
      }

      std::vector<cpp_int> recovered(kPackedRows * kOutput);
      auto start = Clock::now();
      for (std::size_t j = 0; j < kPackedRows * kOutput; ++j) {
        std::vector<std::uint64_t> coordinate(channels.size());
        for (std::size_t c = 0; c < channels.size(); ++c)
          coordinate[c] = residues[c][j];
        recovered[j] = centered_crt(coordinate, crt);
      }
      const double crt_seconds = seconds_since(start);

      std::vector<U128> edge_share(kPackedRows * kOutput);
      const cpp_int ring = cpp_int(1) << 128;
      start = Clock::now();
      for (std::size_t j = 0; j < kPackedRows * kOutput; ++j) {
        cpp_int value = recovered[j] % ring;
        if (value < 0) value += ring;
        edge_share[j] = cpp_to_u128(value);
      }
      const double final_mod_seconds = seconds_since(start);
      for (std::size_t c = 0; c < channels.size(); ++c) {
        const auto label = "CHANNEL_" + std::to_string(c);
        if (std::getenv("MOECLIPSE_BFV_BINARY_AUDIT"))
          print_bfv_binary(label, residues[c]);
        else
          print_u64_vector(label, residues[c]);
      }
      print_cpp_vector("CRT_Z", recovered);
      print_u128_vector("EDGE_SHARE", edge_share);
      std::cout << "EDGE_DONE " << load_seconds << ' ' << decrypt_seconds
                << ' ' << crt_seconds << ' ' << final_mod_seconds << ' '
                << minimum_noise << ' ' << rss_kb() << std::endl;
      continue;
    }
    if (command == "EXIT") {
      std::cout << "BYE EDGE" << std::endl;
      return 0;
    }
    throw std::runtime_error("invalid Edge command: " + command);
  }
  return 0;
}

int cloud_worker(const std::string &directory,
                 const std::vector<std::uint64_t> &primes) {
  const auto parameter_start = Clock::now();
  std::vector<CloudChannel> channels(primes.size());
  for (std::size_t i = 0; i < primes.size(); ++i) {
    channels[i].prime = primes[i];
    channels[i].context = make_context(primes[i]);
    channels[i].encoder =
        std::make_unique<seal::BatchEncoder>(*channels[i].context);
    channels[i].evaluator =
        std::make_unique<seal::Evaluator>(*channels[i].context);
  }
  const double parameter_seconds = seconds_since(parameter_start);
  const auto key_start = Clock::now();
  for (std::size_t i = 0; i < channels.size(); ++i) {
    std::ifstream pk_file(channel_file(directory, i, ".pk"), std::ios::binary);
    std::ifstream gk_file(channel_file(directory, i, ".gk"), std::ios::binary);
    channels[i].public_key.load(*channels[i].context, pk_file);
    channels[i].galois_keys.load(*channels[i].context, gk_file);
  }
  const double key_load_seconds = seconds_since(key_start);
  std::cout << "READY CLOUD " << static_cast<long>(getpid()) << ' '
            << parameter_seconds << ' ' << key_load_seconds << ' '
            << rss_kb() << std::endl;

  const bool bounded = std::getenv("MOECLIPSE_BFV_BOUNDED_DIAGONALS") != nullptr;
  const bool direct = std::getenv("MOECLIPSE_GPU_DIRECT_DIAGONALS") != nullptr;
  auto shared_pool = troy::MemoryPool::create(0);
  troy::utils::Array<std::int64_t> device_matrix, device_weights;
  std::vector<std::int64_t> matrix;
  std::vector<U128> pc;
  std::string command;
  while (std::cin >> command) {
    if (command == "PRECOMPUTE") {
      matrix = load_w0(directory);
      const auto start = Clock::now();
      if (direct) {
        if (device_matrix.size() != matrix.size())
          device_matrix = troy::utils::Array<std::int64_t>::create_uninitialized(matrix.size(), true, shared_pool);
        if (device_weights.size() != matrix.size())
          device_weights = troy::utils::Array<std::int64_t>::create_uninitialized(matrix.size(), true, shared_pool);
        moeclipse_gpu::check_cuda(cudaMemcpy(device_weights.raw_pointer(), matrix.data(),
                                           matrix.size() * sizeof(matrix[0]), cudaMemcpyHostToDevice));
        moeclipse_gpu::check_cuda(moeclipse_gpu::transpose_bfv_diagonals(device_weights.raw_pointer(),
                                                                       device_matrix.raw_pointer(), kInput, kOutput));
      }
      for (std::size_t c = 0; c < channels.size(); ++c) {
        if (!channels[c].accelerator)
          channels[c].accelerator = std::make_unique<moeclipse_gpu::CloudEvaluator>(
              *channels[c].context, channels[c].galois_keys, shared_pool);
        if (direct) {
          channels[c].diagonals.clear();
          if (!bounded)
            channels[c].accelerator->prepare_interleaved(device_matrix, channels[c].prime, kInput, kOutput, kBaby);
        } else {
          precompute_diagonals(channels[c], matrix);
          channels[c].accelerator->prepare(channels[c].diagonals);
        }
        std::cout << "W0_CHANNEL_PROGRESS " << (c + 1) << ' '
                  << channels.size() << ' ' << seconds_since(start) << std::endl;
      }
      std::cout << "W0_PRECOMPUTED " << seconds_since(start) << ' '
                << (channels.size() * kInput) << ' ' << rss_kb() << std::endl;
      continue;
    }
    if (command == "EVAL") {
      if (matrix.size() != kOutput * kInput)
        throw std::runtime_error("PRECOMPUTE not run");
      std::vector<seal::Ciphertext> inputs(channels.size());
      double input_load_seconds = 0;
      for (std::size_t c = 0; c < channels.size(); ++c) {
        auto start = Clock::now();
        std::ifstream file(channel_file(directory, c, ".input.ct"),
                           std::ios::binary);
        inputs[c].load(*channels[c].context, file);
        input_load_seconds += seconds_since(start);
      }
      std::vector<seal::Ciphertext> outputs(channels.size());
      const auto compute_start = Clock::now();
      for (std::size_t c = 0; c < channels.size(); ++c) {
        if (bounded)
          channels[c].accelerator->prepare_interleaved(device_matrix, channels[c].prime, kInput, kOutput, kBaby);
        outputs[c] = channels[c].accelerator->packed_matvec(
            channels[c].diagonals, inputs[c], kBaby, kGiants, kStride);
        if (bounded)
          channels[c].accelerator->release_diagonals();
        std::cout << "CHANNEL_PROGRESS " << (c + 1) << ' ' << channels.size()
                  << ' ' << seconds_since(compute_start) << std::endl;
      }
      const double compute_seconds = seconds_since(compute_start);

      pc = random_u128(kPackedRows * kOutput);
      const auto mask_start = Clock::now();
      for (std::size_t c = 0; c < channels.size(); ++c) {
        std::vector<std::uint64_t> slots(kSlots, 0);
        for (std::size_t row = 0; row < kPackedRows; ++row)
          for (std::size_t j = 0; j < kOutput; ++j) {
            const auto residue = u128_mod(pc[row * kOutput + j], channels[c].prime);
            const auto negated = residue ? channels[c].prime - residue : 0;
            slots[packed_slot(row, j)] = negated;
          }
        seal::Plaintext mask;
        channels[c].encoder->encode(slots, mask);
        channels[c].evaluator->add_plain_inplace(outputs[c], mask);
      }
      const double mask_seconds = seconds_since(mask_start);
      const auto save_start = Clock::now();
      std::uint64_t output_bytes = 0;
      for (std::size_t c = 0; c < channels.size(); ++c)
        output_bytes += save_seal(
            outputs[c], channel_file(directory, c, ".output.ct"));
      const double output_save_seconds = seconds_since(save_start);
      print_u128_vector("AUDIT_PC", pc);
      std::cout << "CLOUD_DONE " << input_load_seconds << ' '
                << compute_seconds << ' ' << mask_seconds << ' '
                << output_save_seconds << ' ' << output_bytes << ' '
                << rss_kb() << std::endl;
      continue;
    }
    if (command == "EXIT") {
      std::cout << "BYE CLOUD" << std::endl;
      return 0;
    }
    throw std::runtime_error("invalid Cloud command: " + command);
  }
  return 0;
}
}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 3) throw std::invalid_argument(
        "usage: worker --tiny primes | --edge/--cloud directory primes");
    const std::string mode(argv[1]);
    if (mode == "--tiny") return tiny_test(parse_primes(argv[2]));
    if (argc != 4) throw std::invalid_argument("role mode needs directory and primes");
    const std::string directory(argv[2]);
    auto primes = parse_primes(argv[3]);
    if (mode == "--edge") return edge_worker(directory, primes);
    if (mode == "--cloud") return cloud_worker(directory, primes);
    throw std::invalid_argument("unknown mode");
  } catch (const std::exception &error) {
    std::cerr << "ERROR=" << error.what() << std::endl;
    return 2;
  }
}
