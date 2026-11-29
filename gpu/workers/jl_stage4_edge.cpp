/* Experiment 23.2b temporary BICYCL Joye--Libert worker. */
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>
#include "bicycl/Joye_Libert.hpp"
#include "jl_decrypt.hpp"
#include "jl_eval.hpp"
#include "jl_wire.hpp"
#include "jl_window_products.hpp"
#include "jl_batch_cuda.hpp"
#include <cstdlib>

using BICYCL::JoyeLibert;
using BICYCL::Mpz;
using jl_secure::Random;

namespace {
constexpr std::size_t kPlaintextBits = 128;
constexpr std::size_t kModulusBits = 3072;
constexpr std::size_t kRank = 8;
constexpr std::size_t kInput = 2048;
constexpr std::size_t kOutput = 1024;
using Clock = std::chrono::steady_clock;
using Vec = std::vector<Mpz>;

double seconds_since(const Clock::time_point &start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

Mpz ring_modulus() {
  Mpz q(1UL);
  Mpz::mulby2k(q, q, kPlaintextBits);
  return q;
}

Mpz ring_reduce(const Mpz &value) {
  Mpz reduced;
  Mpz::mod(reduced, value, ring_modulus());
  return reduced;
}

Mpz ring_neg(const Mpz &value) {
  Mpz negated;
  Mpz::sub(negated, ring_modulus(), value);
  return ring_reduce(negated);
}

Mpz random_ring(Random &rng) { return rng.random_mpz_2exp(128); }

std::pair<JoyeLibert::SecretKey, JoyeLibert::PublicKey> keygen_3072(
    const JoyeLibert &jl, Random &rng) {
  for (;;) {
    JoyeLibert::SecretKey sk = jl.keygen(rng);
    JoyeLibert::PublicKey pk = jl.keygen(sk);
    if (pk.N().nbits() >= kModulusBits) return {std::move(sk), std::move(pk)};
  }
}

Mpz encrypt_owned(const JoyeLibert &jl, const JoyeLibert::PublicKey &pk,
                  const Mpz &message, const Mpz &randomizer) {
  JoyeLibert::ClearText clear(jl, message);
  JoyeLibert::CipherText ciphertext = jl.encrypt(pk, clear, randomizer);
  return static_cast<const Mpz &>(ciphertext);
}

/* This is BICYCL Joye_Libert.inl's public-key encryption formula, needed
 * because Edge imports (N,y) rather than holding Cloud's SecretKey object. */
Mpz encrypt_imported(const Mpz &N, const Mpz &y, const Mpz &message,
                     const Mpz &randomizer) {
  Mpz x(randomizer);
  for (std::size_t bit = 0; bit < kPlaintextBits; ++bit) {
    Mpz::mul(x, x, x);
    Mpz::mod(x, x, N);
  }
  Mpz ym;
  Mpz::pow_mod(ym, y, message, N);
  Mpz ciphertext;
  Mpz::mul(ciphertext, ym, x);
  Mpz::mod(ciphertext, ciphertext, N);
  return ciphertext;
}

Mpz decrypt_owned(const JoyeLibert &jl, const JoyeLibert::SecretKey &sk,
                  const JoyeLibert::PublicKey &pk, const Mpz &wire) {
  JoyeLibert::ClearText zero(jl, Mpz(0UL));
  JoyeLibert::CipherText ciphertext = jl.encrypt(pk, zero, Mpz(1UL));
  static_cast<Mpz &>(ciphertext) = wire;
  JoyeLibert::ClearText clear = jl.decrypt(sk, ciphertext);
  return static_cast<const Mpz &>(clear);
}

Mpz hom_add(const Mpz &left, const Mpz &right, const Mpz &N) {
  Mpz product;
  Mpz::mul(product, left, right);
  Mpz::mod(product, product, N);
  return product;
}

Mpz hom_scalar(const Mpz &ciphertext, const Mpz &coefficient, const Mpz &N) {
  Mpz powered;
  Mpz::pow_mod(powered, ciphertext, coefficient, N);
  return powered;
}

Vec read_vec(std::size_t count) {
  Vec values(count);
  for (Mpz &value : values) {
    if (!(std::cin >> value)) throw std::runtime_error("truncated protocol input");
  }
  return values;
}

void print_vec(const std::string &label, const Vec &values) {
  std::cout << label;
  for (const Mpz &value : values) std::cout << ' ' << value;
  std::cout << std::endl;
}

int cloud_worker() {
  JoyeLibert jl(kModulusBits, kPlaintextBits);
  Random rng;
  const auto key_start = Clock::now();
  auto keypair = keygen_3072(jl, rng);
  const double key_seconds = seconds_since(key_start);
  JoyeLibert::SecretKey &sk = keypair.first;
  JoyeLibert::PublicKey &pk = keypair.second;
  const moeclipse_jl::Decoder decoder(sk);
  const moeclipse_jl::PublicGenerator generator(pk.N(), pk.y());
  std::cout << "READY CLOUD " << static_cast<long>(getpid()) << ' ' << pk.N()
            << ' ' << pk.y() << ' ' << pk.N().nbits() << ' ' << key_seconds << " BIN384"
            << std::endl;

  std::string command;
  while (std::cin >> command) {
    if (command == "ENCRYPT" || command == "ENCRYPT_BINARY") {
      Vec rc(kInput), randomizers(kInput), ciphertexts(kInput);
      const auto start = Clock::now();
      const auto &bound = jl.encrypt_randomness_bound(pk);
      for (std::size_t i = 0; i < kInput; ++i) {
        rc[i] = random_ring(rng);
      }
      rng.fill_units(randomizers, bound);
      #pragma omp parallel for schedule(static)
      for (std::size_t i = 0; i < kInput; ++i) {
        ciphertexts[i] = generator.encrypt(rc[i], randomizers[i]);
      }
      if (command == "ENCRYPT_BINARY") {
        jl_secure::write_ciphertexts("INPUT_CIPHERTEXTS_BINARY", ciphertexts);
      } else {
        print_vec("INPUT_CIPHERTEXTS", ciphertexts);
      }
      print_vec("AUDIT_RC", rc);
      std::cout << "ENCRYPT_SECONDS " << seconds_since(start) << std::endl;
      continue;
    }
    if (command == "DECRYPT" || command == "DECRYPT_BINARY") {
      Vec returned = command == "DECRYPT_BINARY" ? jl_secure::read_ciphertexts(kOutput) : read_vec(kOutput);
      Vec tc(kOutput);
      const auto start = Clock::now();
      #pragma omp parallel for schedule(static)
      for (std::size_t j = 0; j < kOutput; ++j) {
        tc[j] = decoder.decrypt(returned[j]);
      }
      print_vec("CLOUD_SHARE", tc);
      std::cout << "DECRYPT_SECONDS " << seconds_since(start) << std::endl;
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

int edge_worker() {
  const bool check_products = std::getenv("MOECLIPSE_JL_CHECK_PRODUCTS") != nullptr;
  const bool check_gpu = std::getenv("MOECLIPSE_JL_CHECK_GPU") != nullptr;
  const bool gpu_eval = std::getenv("MOECLIPSE_JL_GPU_EVAL") != nullptr;
  Random rng;
  std::cout << "READY EDGE " << static_cast<long>(getpid()) << " BIN384" << std::endl;
  Vec A, B;
  Mpz N;
  std::unique_ptr<moeclipse_jl::PublicGenerator> generator;
  std::vector<moeclipse_jl::Exponent> a_exp, b_exp;
  std::vector<moeclipse_jl::MatrixRowProduct> a_plans;
  std::unique_ptr<moeclipse_jl::GpuEncryptor> encryptor;
  std::string command;
  while (std::cin >> command) {
    if (command == "SET_PUBLIC") {
      Mpz y;
      if (generator || !(std::cin >> N >> y) || N.nbits() != kModulusBits ||
          !N.tstbit(0) || y <= 0UL || y >= N) {
        throw std::runtime_error("Invalid or repeated JL session public key");
      }
      generator = std::make_unique<moeclipse_jl::PublicGenerator>(N, y);
      encryptor = std::make_unique<moeclipse_jl::GpuEncryptor>(N, y, kOutput);
      std::cout << "PUBLIC_READY" << std::endl;
      continue;
    }
    if (command == "LOAD_PRIVATE") {
      A = read_vec(kRank * kInput);
      B = read_vec(kOutput * kRank);
      for (Mpz &value : A) value = ring_reduce(value);
      for (Mpz &value : B) value = ring_reduce(value);
      a_exp = moeclipse_jl::prepare_exponents(A);
      b_exp = moeclipse_jl::prepare_exponents(B);
      a_plans.clear();
      if (gpu_eval) {
        encryptor->load_factors(a_exp, b_exp);
      } else {
        for (std::size_t ell = 0; ell < kRank; ++ell) {
          a_plans.emplace_back(a_exp.data() + ell * kInput, kInput);
        }
      }
      std::cout << "PRIVATE_LOADED " << A.size() << ' ' << B.size() << std::endl;
      continue;
    }
    if (command == "EVAL" || command == "EVAL_BINARY") {
      if (A.size() != kRank * kInput || B.size() != kOutput * kRank) {
        throw std::runtime_error("private factors not loaded");
      }
      if (!generator) {
        throw std::runtime_error("Missing JL session public key");
      }
      Vec input = command == "EVAL_BINARY" ? jl_secure::read_ciphertexts(kInput) : read_vec(kInput);

      Vec encrypted_ar(kRank, Mpz(1UL));
      std::size_t a_ops = 0;
      const auto a_start = Clock::now();
      if (gpu_eval) {
        encrypted_ar = encryptor->evaluate_a(input);
        a_ops = kRank * kInput;
        if (check_gpu) {
          for (std::size_t ell = 0; ell < kRank; ++ell) {
            if (encrypted_ar[ell] != moeclipse_jl::a_product(input, a_exp.data() + ell * kInput, N))
              throw std::runtime_error("GPU JL A ciphertext differs");
          }
        }
      } else {
        #pragma omp parallel for schedule(static) reduction(+:a_ops)
        for (std::size_t ell = 0; ell < kRank; ++ell) {
          encrypted_ar[ell] = a_plans[ell].evaluate(input, N);
          if (check_products && encrypted_ar[ell] != moeclipse_jl::a_product(input, a_exp.data() + ell * kInput, N)) {
            throw std::runtime_error("Windowed A ciphertext differs");
          }
          a_ops += kInput;
        }
      }
      for (std::size_t ell = 0; ell < kRank; ++ell) {
        std::cout << "A_PROGRESS " << (ell + 1) << ' ' << kRank << ' '
                  << seconds_since(a_start) << std::endl;
      }
      const double a_seconds = seconds_since(a_start);

      Vec encrypted_bar(kOutput, Mpz(1UL));
      std::size_t b_ops = 0;
      const auto b_start = Clock::now();
      if (gpu_eval) {
        encryptor->evaluate_b(encrypted_ar);
        if (!check_gpu) b_ops = kOutput * kRank;
      }
      if (!gpu_eval || check_gpu) {
        const moeclipse_jl::RankWindowProducts bases(encrypted_ar, b_exp.data(), kOutput, N);
        std::unique_ptr<moeclipse_jl::RankBases> reference_b;
        if (check_products) {
          reference_b = std::make_unique<moeclipse_jl::RankBases>(encrypted_ar, N);
        }
        #pragma omp parallel for schedule(static) reduction(+:b_ops)
        for (std::size_t j = 0; j < kOutput; ++j) {
          encrypted_bar[j] = bases.evaluate(b_exp.data() + j * kRank);
          if (reference_b && encrypted_bar[j] != reference_b->product(b_exp.data() + j * kRank)) {
            throw std::runtime_error("Windowed B ciphertext differs");
          }
          b_ops += kRank;
        }
      }
      for (std::size_t j = 128; j <= kOutput; j += 128) {
        std::cout << "B_PROGRESS " << j << ' ' << kOutput << ' '
                  << seconds_since(b_start) << std::endl;
      }
      const double b_seconds = seconds_since(b_start);

      Vec te(kOutput), negated(kOutput), randomizers(kOutput);
      std::size_t changed_ciphertexts = 0;
      const auto mask_start = Clock::now();
      for (std::size_t j = 0; j < kOutput; ++j) {
        te[j] = random_ring(rng);
        negated[j] = ring_neg(te[j]);
      }
      rng.fill_units(randomizers, N);
      const auto returned = gpu_eval ? encryptor->encrypt_evaluated(negated, randomizers, changed_ciphertexts)
                                     : encryptor->encrypt(negated, randomizers, &encrypted_bar);
      if (!gpu_eval || check_gpu) {
        for (std::size_t j = 0; j < kOutput; ++j) {
          if (check_gpu && returned[j] != hom_add(encrypted_bar[j], generator->encrypt(negated[j], randomizers[j]), N))
            throw std::runtime_error("GPU JL output ciphertext differs");
          if (!gpu_eval && returned[j] != encrypted_bar[j]) ++changed_ciphertexts;
        }
      }
      const double mask_seconds = seconds_since(mask_start);

      if (command == "EVAL_BINARY") {
        jl_secure::write_ciphertexts("MASKED_OUTPUT_BINARY", returned);
      } else {
        print_vec("MASKED_OUTPUT", returned);
      }
      print_vec("AUDIT_TE", te);
      std::cout << "EDGE_STATS " << a_ops << ' ' << b_ops << ' '
                << kOutput << ' ' << randomizers.size() << ' '
                << changed_ciphertexts << ' ' << a_seconds << ' '
                << b_seconds << ' ' << mask_seconds << std::endl;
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
}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: worker --cloud|--edge");
    const std::string mode(argv[1]);
    if (mode == "--cloud") return cloud_worker();
    if (mode == "--edge") return edge_worker();
    throw std::invalid_argument("unknown mode");
  } catch (const std::exception &error) {
    std::cerr << "ERROR=" << error.what() << std::endl;
    return 2;
  }
}
