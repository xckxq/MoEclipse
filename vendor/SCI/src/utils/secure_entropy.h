
#pragma once
// SCI entropy root only. No OT/math/messages/counters are changed.
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <sys/random.h>
#include <cpuid.h>
#include <x86intrin.h>
namespace sci { namespace secure_rng {
inline bool rdseed_supported(){
 unsigned a,b,c,d;return __get_cpuid_count(7,0,&a,&b,&c,&d) && (b & bit_RDSEED);
}
inline int hardware_word(unsigned long long*p){
#ifndef EMP_USE_RANDOM_DEVICE
 static const bool supported=rdseed_supported();
 if(supported)return _rdseed64_step(p);
#endif
 *p=0;return 0; // unavailable instruction, OS CSPRNG is mandatory
}
inline ssize_t os_bytes(void*p,size_t n,unsigned f){return ::getrandom(p,n,f);}
inline bool all_zero(const void*p,size_t n){
 auto b=static_cast<const unsigned char*>(p);unsigned char z=0;
 for(size_t i=0;i<n;++i)z|=b[i];return z==0;
}
template<class Hardware,class OS>
inline void fill_words_checked(unsigned long long*words,size_t count,Hardware hardware,OS os){
 if(count!=2 && count!=4)throw std::runtime_error("SCI invalid entropy seed length");
 bool valid=true;
 for(size_t i=0;i<count;++i){
  int status=hardware(&words[i]);
  if(status!=1)valid=false;
 }
 const size_t bytes=count*sizeof(*words);
 if(!valid || all_zero(words,bytes)){
  // Discard the entire partial hardware seed, never reuse a failure word.
  std::memset(words,0,bytes);
  size_t done=0;
  while(done<bytes){
   ssize_t got=os(reinterpret_cast<unsigned char*>(words)+done,bytes-done,0);
   if(got<0 && errno==EINTR)continue;
   if(got<=0 || static_cast<size_t>(got)>bytes-done){
    std::memset(words,0,bytes);
    throw std::runtime_error("SCI OS CSPRNG failure; protocol aborted");
   }
   done+=static_cast<size_t>(got);
  }
  if(all_zero(words,bytes)){
   std::memset(words,0,bytes);
   throw std::runtime_error("SCI all-zero OS seed rejected; protocol aborted");
  }
 }
}
inline void fill_words(unsigned long long*words,size_t count){
 fill_words_checked(words,count,hardware_word,os_bytes);
}
}}
