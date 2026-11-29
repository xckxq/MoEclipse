#pragma once
#include "OT/emp-ot.h"
#include "Millionaire/millionaire_with_equality.h"
#include <array>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>
#include <sys/resource.h>
#include <unistd.h>
#include <omp.h>
using U=unsigned __int128;
using Clock=std::chrono::steady_clock;
constexpr int WORKERS=4;
constexpr int K[9]={-8,-4,-2,-1,0,1,2,4,8};
constexpr int C[9]={-18860,-68414,55255,314025,484564,314025,55255,-68414,-18860};
inline double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
inline uint64_t rss(){rusage r{};getrusage(RUSAGE_SELF,&r);return r.ru_maxrss*1024ULL;}
template<class T>std::vector<T> read(const std::string& path,size_t n,size_t offset=0){
    std::ifstream f(path,std::ios::binary);f.seekg(offset);std::vector<T> out(n);
    if(!f.read((char*)out.data(),n*sizeof(T)))throw std::runtime_error("fresh packet read failed");return out;
}
template<class T>void write(const std::string& path,const std::vector<T>& data){
    std::ofstream f(path,std::ios::binary);f.write((const char*)data.data(),data.size()*sizeof(T));
    if(!f)throw std::runtime_error("fresh packet output failed");
}
class WorkerPool {
public:template<class F>void run(F task){
    std::vector<std::thread> threads;std::array<std::exception_ptr,WORKERS> errors;
    for(int i=0;i<WORKERS;++i)threads.emplace_back([&,i]{try{task(i);}catch(...){errors[i]=std::current_exception();}});
    for(auto& t:threads)t.join();for(auto& e:errors)if(e)std::rethrow_exception(e);
}};

namespace privacy {
inline size_t dense_triple_index(size_t index,size_t n){
    if(index<n)return index;
    if(index>=9*n&&index<10*n)return n+(index-9*n);
    throw std::runtime_error("PWL attempted unused legacy triple slot");
}
inline std::vector<uint8_t> raw_u8(const std::string& path,size_t expected){
    std::ifstream in(path,std::ios::binary);char magic[8];uint32_t meta=0;
    in.read(magic,8);in.read((char*)&meta,4);
    if(!in||std::string(magic,8)!="PKKOTU81"||meta>65536)throw std::runtime_error("fresh uint8 header");
    in.seekg(meta,std::ios::cur);std::vector<uint8_t> data(expected);
    if(!in.read((char*)data.data(),expected)||in.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("fresh uint8 exact size");
    return data;
}
inline void load_bank(sci::OTPack& ot,int party,const std::string& root,int n8,int n16){
    for(int i=0;i<8;++i){auto* q=ot.kkot[i];int n=i==2?n8:(i==3?n16:0);
        q->set_precomp_batch_size(n);q->counter=0;q->p1_ready=true;
        if(!n)continue;
        int N=i==2?8:16,width=party==1?N:2;
        auto data=raw_u8(root+"/N"+std::to_string(N)+".bin",size_t(n)*width);
        for(int j=0;j<n;++j){
            if(party==1){for(int k=0;k<N;++k)q->h[k][j]=data[size_t(j)*N+k];}
            else{q->h[0][j]=data[2*j];q->r_off[j]=data[2*j+1];if(q->r_off[j]>=N)throw std::runtime_error("fresh choice");}
        }
    }
}
}
