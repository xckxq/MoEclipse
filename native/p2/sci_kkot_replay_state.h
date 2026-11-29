#pragma once
// Benchmark-only continuation serializer. No SCI primitive implementation changes.
// Socket descriptors, OTNP objects, scratch buffers and consumed correlations
// are never serialized. This format is bound to one executable/ABI by the host.
#include <cstdio>
#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>
#include <type_traits>
#include <unordered_set>

namespace sci_benchmark {
struct Archive {
  bool loading;
  std::fstream file;
  explicit Archive(const std::string& path, bool load)
      : loading(load), file(path, std::ios::binary | (load ? std::ios::in :
                                    std::ios::out | std::ios::trunc)) {
    if (!file) throw std::runtime_error("benchmark state open failed");
  }
  void bytes(void* value, size_t size) {
    if (loading) file.read(static_cast<char*>(value), size);
    else file.write(static_cast<const char*>(value), size);
    if (!file) throw std::runtime_error("benchmark state truncated/write failed");
  }
  template<class T> void scalar(T& value) {
    static_assert(std::is_trivially_copyable<T>::value, "no pointers/objects");
    bytes(&value, sizeof(value));
  }
  template<class T> void expect(T expected) {
    T actual = expected; scalar(actual);
    if (actual != expected) throw std::runtime_error("benchmark context binding mismatch");
  }
  void text(const std::string& expected) {
    expect<uint32_t>(uint32_t(expected.size()));
    std::string actual = expected; bytes(actual.data(), actual.size());
    if (actual != expected) throw std::runtime_error("benchmark session binding mismatch");
  }
  void finish() {
    if (loading) {
      char extra;
      if (file.read(&extra, 1)) throw std::runtime_error("benchmark state trailing bytes");
    } else {
      file.flush(); if (!file) throw std::runtime_error("benchmark state flush failed");
    }
    file.close();
  }
};
inline std::string env(const char* name) {
  const char* value = std::getenv(name);
  return value ? value : "";
}
template<class PRG> void tape(Archive& a, PRG& prg) {
  a.scalar(prg.counter); a.scalar(prg.aes);
}
inline void iknp(Archive& a, sci::SplitIKNP<sci::NetIO>* q) {
  a.expect<int>(q->party); a.expect<int>(q->lambda);
  a.expect<int>(q->block_size);
  // P1 does not prefill IKNP. Its initialized extension tapes are needed online.
  if (!a.loading && (!q->setup || q->precomp_batch_size != 0 || q->counter != 0))
    throw std::runtime_error("unexpected IKNP continuation boundary");
  a.expect<int>(0); // precomp_batch_size
  const size_t keys = q->lambda * sizeof(*q->k0);
  a.bytes(q->k0, keys);
  if (q->party == sci::ALICE) {
    a.bytes(q->s, q->lambda * sizeof(bool));
    if (a.loading) q->block_s = sci::bool_to128(q->s);
  } else a.bytes(q->k1, keys);
  tape(a, q->prg);
  for (int i=0; i<q->lambda; ++i) {
    tape(a, q->G0[i]);
    if (q->party == sci::BOB) tape(a, q->G1[i]);
  }
  q->setup = true;
}
inline void kkot(Archive& a, sci::SplitKKOT<sci::NetIO>* q, int budget) {
  a.expect<int>(q->party); a.expect<int>(q->N); a.expect<int>(budget);
  if (!a.loading && (!q->p1_ready || q->counter != 0 ||
                    q->precomp_batch_size != budget))
    throw std::runtime_error("snapshot requires complete never-online KKOT pads");
  if (a.loading) { q->set_precomp_batch_size(budget); q->counter = 0; }
  // P1 online reads only these pads/choices; KKOT setup keys/tapes are not used.
  int rows = q->party == sci::ALICE ? q->N : 1;
  for (int row=0; row<rows; ++row) {
    a.bytes(q->h[row], size_t(budget));
    a.bytes(q->h64[row], size_t(budget) * sizeof(uint64_t));
  }
  if (q->party == sci::BOB) a.bytes(q->r_off, size_t(budget));
  q->p1_ready = true;
}
// Preserve long-lived local arithmetic PRGs. Reconstruct pointers through the
// unchanged constructors, then copy only AES schedules/counters, never pointers.
inline void local_tapes(Archive& a, MathFunctions& m) {
  std::unordered_set<sci::PRG128*> seen;
  auto triple = [&](TripleGenerator* g) {
    if (seen.insert(g->prg).second) tape(a, *g->prg);
  };
  auto aux = [&](AuxProtocols* p) {
    triple(p->mill->triple_gen); triple(p->mill_and_eq->triple_gen);
  };
  auto trunc = [&](Truncation* p) {
    triple(p->triple_gen); triple(p->mill->triple_gen);
    triple(p->mill_eq->triple_gen); triple(p->eq->triple_gen); aux(p->aux);
  };
  auto xt = [&](XTProtocol* p) {
    triple(p->triple_gen); triple(p->millionaire->triple_gen); aux(p->aux);
  };
  aux(m.aux); trunc(m.trunc); xt(m.xt);
  aux(m.mult->aux); trunc(m.mult->trunc); xt(m.mult->xt);
  a.expect<uint32_t>(uint32_t(seen.size()));
}
inline void transfer(const std::string& mode, int party, int n, int threads, int f,
                     std::vector<std::unique_ptr<sci::OTPack>>& ot,
                     std::vector<std::unique_ptr<MathFunctions>>& math,
                     const std::array<int,8>& budgets) {
  if (env("SCI_BENCHMARK_ONLY") != "YES" || (mode != "SAVE" && mode != "LOAD"))
    throw std::runtime_error("benchmark replay requires explicit opt-in");
  const int count = std::stoi(env("SCI_BENCHMARK_NUM_TOKENS"));
  const int token = std::stoi(env("SCI_BENCHMARK_TOKEN"));
  const std::string session = env("SCI_BENCHMARK_SNAPSHOT_ID");
  const std::string path = env("SCI_BENCHMARK_STATE_PREFIX") + std::to_string(party) + ".bin";
  if (count <= 0 || token < 0 || token >= count || session.empty())
    throw std::runtime_error("invalid benchmark token/session identity");
  const bool load = mode == "LOAD";
  const std::string target = load ? path : path + ".partial";
  if (!load && std::filesystem::exists(path))
    throw std::runtime_error("refusing snapshot overwrite");
  Archive a(target, load);
  a.text("SCI_KKOT_BENCHMARK_V1"); a.text(session);
  a.expect<int>(party); a.expect<int>(n); a.expect<int>(threads); a.expect<int>(f);
  a.expect<int>(count); a.expect<int>(token);
  a.expect<uint32_t>(sizeof(sci::AES_KEY));
  a.expect<uint32_t>(sizeof(sci::PRG128));
  for (int t=0; t<threads; ++t) {
    a.expect<int>(t); a.expect<int>((t & 1) ? 3-party : party);
    for (int i=0; i<8; ++i) kkot(a, ot[t]->kkot[i], budgets[i]);
    iknp(a, ot[t]->iknp_straight); iknp(a, ot[t]->iknp_reversed);
    ot[t]->do_setup = true;
    local_tapes(a, *math[t]);
  }
  a.finish();
  if (!load) std::filesystem::rename(target, path);
  std::cout << "BENCHMARK_ONLY=YES\nPRODUCTION_REUSE_SAFE=NO\n"
            << (load ? "SCI_KKOT_SNAPSHOT_LOADED=YES\n" : "SCI_KKOT_SNAPSHOT_SAVED=YES\n")
            << "SCI_KKOT_SNAPSHOT_TOKEN=" << token << std::endl;
}
}
