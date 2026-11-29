#pragma once
#include "Math/math-functions.h"
#include "sci_kkot_replay_state.h"
#include "sci_kkot_shared_backing.h"
#include <sys/resource.h>
#include <unistd.h>
#include <array>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
using U=unsigned __int128;
using Clock=std::chrono::steady_clock;
constexpr int N=8192,GROUPS=8,WORKERS=4;
constexpr int K[9]={-8,-4,-2,-1,0,1,2,4,8};
constexpr int C[9]={-18860,-68414,55255,314025,484564,314025,55255,-68414,-18860};
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
uint64_t rss(){rusage r{};getrusage(RUSAGE_SELF,&r);return r.ru_maxrss*1024ULL;}
template<class T> std::vector<T> read(const std::string& path,size_t n,size_t off=0){
    std::ifstream f(path,std::ios::binary);f.seekg(off);std::vector<T> v(n);
    if(!f.read((char*)v.data(),n*sizeof(T)))throw std::runtime_error("own-role file incomplete: "+path);
    return v;
}
template<class T> void write(const std::string& path,const std::vector<T>& v){
    std::ofstream f(path,std::ios::binary);f.write((const char*)v.data(),v.size()*sizeof(T));
    if(!f)throw std::runtime_error("own-role output failure");
}
class WorkerPool {
    std::mutex mutex;std::condition_variable begin,end;
    std::vector<std::thread> threads;std::function<void(int)> task;
    unsigned generation=0;int remaining=0;bool stopping=false;std::exception_ptr error;
public:
    WorkerPool(){for(int i=0;i<WORKERS;++i)threads.emplace_back([this,i]{
        unsigned seen=0;std::unique_lock<std::mutex> lock(mutex);
        for(;;){begin.wait(lock,[&]{return stopping||generation!=seen;});if(stopping)return;
            seen=generation;auto f=task;lock.unlock();std::exception_ptr failure;
            try{f(i);}catch(...){failure=std::current_exception();}
            lock.lock();if(failure)error=failure;if(--remaining==0)end.notify_one();}
    });}
    void run(std::function<void(int)> f){std::unique_lock<std::mutex> lock(mutex);task=std::move(f);
        remaining=WORKERS;error=nullptr;++generation;begin.notify_all();end.wait(lock,[&]{return remaining==0;});
        if(error)std::rethrow_exception(error);}
    ~WorkerPool(){{std::lock_guard<std::mutex> lock(mutex);stopping=true;begin.notify_all();}
        for(auto& t:threads)t.join();}
};
struct Metric {double online=0,sci=0,sext=0,view_reset=0;uint64_t sent=0,sci_sent=0,sext_sent=0,turns=0;};
