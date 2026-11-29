// Observe the unmodified VM's actual FIFO reads. No protocol or data changes.
#define _GNU_SOURCE
#include <unistd.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <dlfcn.h>
#include <limits.h>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>

namespace {
struct Count { unsigned long long bytes=0,seeks=0; };
struct State { std::mutex lock; std::map<std::string,Count> streams; };
State& state(){static auto* value=new State;return *value;}
std::string stream(int fd){
    const char* prefix=getenv("PRIVACY_FIFO_PREFIX");if(!prefix)return {};
    char name[64],target[PATH_MAX];
    int n=snprintf(name,sizeof(name),"/proc/self/fd/%d",fd);
    if(n<1)return {};
    auto size=syscall(SYS_readlink,name,target,sizeof(target)-1);
    if(size<=0)return {};target[size]=0;
    std::string path(target),root(prefix);
    return path.rfind(root+"/",0)==0?path.substr(root.size()+1):std::string();
}
void count(int fd,ssize_t bytes,bool seek){
    auto name=stream(fd);if(name.empty())return;
    auto& s=state();std::lock_guard<std::mutex> guard(s.lock);
    auto& row=s.streams[name];if(bytes>0)row.bytes+=bytes;if(seek)++row.seeks;
}
__attribute__((destructor)) void report(){
    const char* path=getenv("PRIVACY_IO_REPORT");if(!path)return;
    std::string result;auto& s=state();
    {std::lock_guard<std::mutex> guard(s.lock);
     for(auto& item:s.streams)result+=item.first+"\t"+std::to_string(item.second.bytes)+"\t"+std::to_string(item.second.seeks)+"\n";}
    int fd=syscall(SYS_openat,AT_FDCWD,path,O_WRONLY|O_CREAT|O_EXCL,0600);
    if(fd<0)return;
    const char* p=result.data();size_t left=result.size();
    while(left){auto n=syscall(SYS_write,fd,p,left);if(n<=0)break;p+=n;left-=n;}
    syscall(SYS_fsync,fd);syscall(SYS_close,fd);
}
}
extern "C" ssize_t read(int fd,void* buffer,size_t size){
    using Fn=ssize_t(*)(int,void*,size_t);static auto real=(Fn)dlsym(RTLD_NEXT,"read");
    auto result=real(fd,buffer,size);count(fd,result,false);return result;
}
extern "C" off_t lseek(int fd,off_t offset,int whence){
    using Fn=off_t(*)(int,off_t,int);static auto real=(Fn)dlsym(RTLD_NEXT,"lseek");
    count(fd,0,true);return real(fd,offset,whence);
}
extern "C" off64_t lseek64(int fd,off64_t offset,int whence){
    using Fn=off64_t(*)(int,off64_t,int);static auto real=(Fn)dlsym(RTLD_NEXT,"lseek64");
    count(fd,0,true);return real(fd,offset,whence);
}
