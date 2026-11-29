#pragma once
// Metadata-only inspection of retained OT setup roots and full setup arrays.
// No random draws, key changes, network messages, or online arithmetic.
#include <openssl/sha.h>
#include <iomanip>
#include <sstream>
#include <unordered_set>
namespace kkot_pool_observer {
inline std::string fingerprint(const void* p, size_t n) {
  unsigned char digest[SHA256_DIGEST_LENGTH];
  SHA256(static_cast<const unsigned char*>(p), n, digest);
  std::ostringstream out;
  for(auto byte:digest)out<<std::hex<<std::setw(2)<<std::setfill('0')<<int(byte);
  return out.str();
}
struct SetupSanity {
  size_t roots=0, zero=0;
  std::unordered_set<std::string> full_arrays;
  template<class OT> void inspect(const char* kind,int context,OT* q) {
    ++roots;
    if(sci::secure_rng::all_zero(&q->prg.aes.rd_key[0],16))++zero;
    // Only receiver's k0/k1 are complete locally PRG-derived setup arrays.
    // Sender k1 is uninitialized and must never be inspected.
    if(q->party!=sci::BOB)return;
    const size_t bytes=q->lambda*sizeof(*q->k0);
    for(auto entry: {std::make_pair("k0",q->k0),std::make_pair("k1",q->k1)}) {
      const auto digest=fingerprint(entry.second,bytes);
      const auto key=std::string(kind)+","+std::to_string(bytes)+","+digest;
      if(!full_arrays.insert(key).second)
        throw std::runtime_error("duplicated SCI setup key arrays");
      std::cout<<"KKOT_SETUP_KEY_ARRAY_SHA256="<<kind<<","<<context<<","
               <<entry.first<<","<<bytes<<","<<digest<<"\n";
    }
  }
  void check(const std::vector<std::unique_ptr<sci::OTPack>>& contexts) {
    for(size_t t=0;t<contexts.size();++t) {
      auto& q=*contexts[t];
      for(int i=0;i<8;++i)inspect("KKOT",int(t),q.kkot[i]);
      inspect("IKNP",int(t),q.iknp_straight);
      inspect("IKNP",int(t),q.iknp_reversed);
    }
    if(zero)throw std::runtime_error("all-zero retained SCI OT setup root seed");
    std::cout<<"KKOT_SETUP_ROOT_SEED_COUNT="<<roots<<"\n"
             <<"KKOT_SETUP_ZERO_SEED_COUNT="<<zero<<"\n";
  }
};
}
