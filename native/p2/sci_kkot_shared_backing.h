#pragma once
// Benchmark loader only. Unchanged P1 send/recv read mmap-backed pads while
// each native token retains its own OT objects, counters, PRGs and sockets.
#include "sci_kkot_replay_state.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <functional>
#include <sstream>

namespace sci_benchmark {
struct SharedBacking {
  struct Segment { uint64_t source, offset, size; };
  std::vector<Segment> segments;
  std::vector<std::function<void()>> restore_owned_pointers;
  uint8_t* base = nullptr;
  size_t length = 0, next = 0, immutable_bytes = 0;

  SharedBacking() = default;
  SharedBacking(const SharedBacking&) = delete;
  ~SharedBacking() {
    // OT destructors still own the original zero-length arrays. Restore their
    // pointers before those unchanged destructors run; never delete[] mmap.
    for (auto& restore : restore_owned_pointers) restore();
    if (base) munmap(base, length);
  }
  void open(int party, const std::string& session) {
    if (base) throw std::runtime_error("shared pads opened twice");
    const std::string prefix = env("SCI_BENCHMARK_SHARED_BACKING_PREFIX");
    if (prefix.empty()) throw std::runtime_error("missing explicit shared backing");
    const std::string name = prefix + std::to_string(party);
    std::ifstream index(name + ".index");
    std::string magic, binding;
    int role; uint64_t bytes, count;
    if (!(index >> magic >> binding >> role >> bytes >> count) ||
        magic != "SCI_SHARED_PADS_V1" || binding != session || role != party ||
        !bytes || !count) throw std::runtime_error("shared pads index binding mismatch");
    for (uint64_t i = 0; i < count; ++i) {
      Segment s;
      if (!(index >> s.source >> s.offset >> s.size) || !s.size ||
          s.offset % 64 || s.offset > bytes || s.size > bytes - s.offset)
        throw std::runtime_error("invalid shared pads segment");
      segments.push_back(s);
      immutable_bytes += s.size;
    }
    std::string trailing;
    if (index >> trailing) throw std::runtime_error("shared pads index trailing data");
    const int fd = ::open((name + ".pads").c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("readonly shared pads open failed");
    struct stat statbuf;
    if (fstat(fd, &statbuf) || uint64_t(statbuf.st_size) != bytes) {
      ::close(fd); throw std::runtime_error("shared pads backing size mismatch");
    }
    void* mapped = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) throw std::runtime_error("shared pads mmap failed");
    base = static_cast<uint8_t*>(mapped); length = bytes;
    // Fault the shared file pages in during PREPARE, before ARMED/online.
    // Every token maps the same inode; this touch creates no private pad copy.
    const long page = sysconf(_SC_PAGESIZE);
    volatile uint8_t checksum = 0;
    for (size_t offset = 0; offset < length; offset += page) checksum ^= base[offset];
    checksum ^= base[length - 1];
    (void)checksum;
  }
  template<class T> void bind(Archive& a, T*& slot, size_t bytes) {
    if (!bytes) return; // Keep constructor-owned empty arrays for zero budgets.
    const uint64_t position = uint64_t(a.file.tellg());
    if (next >= segments.size()) throw std::runtime_error("missing shared pad segment");
    const auto& s = segments[next++];
    if (s.source != position || s.size != bytes || s.offset % alignof(T))
      throw std::runtime_error("shared pad archive/layout mismatch");
    T* original = slot;
    restore_owned_pointers.emplace_back([address = &slot, original] { *address = original; });
    slot = reinterpret_cast<T*>(base + s.offset);
    a.file.seekg(bytes, std::ios::cur);
    if (!a.file) throw std::runtime_error("shared pad source seek failed");
  }
  void finish() {
    if (next != segments.size()) throw std::runtime_error("unused shared pad segments");
    std::cout << "SCI_KKOT_SHARED_BACKING=YES\nPER_TOKEN_FULL_PAD_COPY=NO\n"
              << "TOKEN_LOCAL_MUTABLE_STATE_INDEPENDENT=YES\n"
              << "SCI_KKOT_SHARED_IMMUTABLE_BYTES=" << immutable_bytes << "\n"
              << "SCI_KKOT_SHARED_MAPPING_BYTES=" << length << "\n"
              << "SCI_KKOT_WORKING_TOKEN=" << env("SCI_BENCHMARK_ACTUAL_TOKEN")
              << std::endl;
  }
};

inline void shared_kkot(Archive& a, sci::SplitKKOT<sci::NetIO>* q, int budget,
                        SharedBacking& backing) {
  a.expect<int>(q->party); a.expect<int>(q->N); a.expect<int>(budget);
  if (!a.loading || q->p1_ready || q->precomp_batch_size != 0 || q->counter != 0)
    throw std::runtime_error("shared restore requires a fresh empty working context");
  // Same initialized values as the old loader, without allocating full pads.
  // These public fields remain private to this token's unchanged OT object.
  q->precomp_batch_size = budget;
  q->counter = 0;
  const int rows = q->party == sci::ALICE ? q->N : 1;
  for (int row = 0; row < rows; ++row) {
    backing.bind(a, q->h[row], size_t(budget));
    backing.bind(a, q->h64[row], size_t(budget) * sizeof(uint64_t));
  }
  if (q->party == sci::BOB) backing.bind(a, q->r_off, size_t(budget));
  q->p1_ready = true;
}

inline void transfer_shared(int party, int n, int threads, int f,
    std::vector<std::unique_ptr<sci::OTPack>>& ot,
    std::vector<std::unique_ptr<MathFunctions>>& math,
    const std::array<int,8>& budgets, SharedBacking& backing) {
  if (env("SCI_BENCHMARK_ONLY") != "YES" || env("SCI_BENCHMARK_SNAPSHOT_MODE") != "LOAD")
    throw std::runtime_error("shared backing is benchmark LOAD only");
  const int count = std::stoi(env("SCI_BENCHMARK_NUM_TOKENS"));
  const int token = std::stoi(env("SCI_BENCHMARK_TOKEN"));
  const int actual_count = std::stoi(env("SCI_BENCHMARK_ACTUAL_NUM_TOKENS"));
  const int actual_token = std::stoi(env("SCI_BENCHMARK_ACTUAL_TOKEN"));
  const std::string session = env("SCI_BENCHMARK_SNAPSHOT_ID");
  if (count <= 0 || token < 0 || token >= count || session.empty() ||
      actual_count <= 0 || actual_token < 0 || actual_token >= actual_count)
    throw std::runtime_error("invalid saved/working token binding");
  Archive a(env("SCI_BENCHMARK_STATE_PREFIX") + std::to_string(party) + ".bin", true);
  a.text("SCI_KKOT_BENCHMARK_V1"); a.text(session);
  a.expect<int>(party); a.expect<int>(n); a.expect<int>(threads); a.expect<int>(f);
  a.expect<int>(count); a.expect<int>(token);
  a.expect<uint32_t>(sizeof(sci::AES_KEY));
  a.expect<uint32_t>(sizeof(sci::PRG128));
  backing.open(party, session);
  for (int t = 0; t < threads; ++t) {
    a.expect<int>(t); a.expect<int>((t & 1) ? 3-party : party);
    for (int i = 0; i < 8; ++i) shared_kkot(a, ot[t]->kkot[i], budgets[i], backing);
    iknp(a, ot[t]->iknp_straight); iknp(a, ot[t]->iknp_reversed);
    ot[t]->do_setup = true;
    local_tapes(a, *math[t]);
  }
  a.finish(); backing.finish();
  std::cout << "BENCHMARK_ONLY=YES\nPRODUCTION_REUSE_SAFE=NO\n"
            << "SCI_KKOT_SNAPSHOT_LOADED=YES\nSCI_KKOT_SNAPSHOT_TOKEN=" << token << std::endl;
}
}
