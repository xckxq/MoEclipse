// Isolated local User sharing. No model, networking or historical pool access.
#include "kernel_ack.hpp"
#include <openssl/sha.h>
#include <array>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <algorithm>

struct FD {
    int value;
    FD(const std::string& path,bool output=false){
        value=open(path.c_str(),output?(O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW):(O_RDONLY|O_NOFOLLOW),0600);
        if(value<0)throw std::runtime_error("private input file open failed");
    }
    ~FD(){if(value>=0)close(value);}
    void exact(void* buffer,size_t n,bool output=false){
        auto p=static_cast<unsigned char*>(buffer);
        while(n){auto k=output?write(value,p,n):read(value,p,n);
            if(k<0&&errno==EINTR)continue;
            if(k<=0)throw std::runtime_error("short input/material file");p+=k;n-=k;}
    }
    void size(uint64_t n){struct stat st{};
        if(fstat(value,&st)||!S_ISREG(st.st_mode)||uint64_t(st.st_size)!=n)
            throw std::runtime_error("not an exact regular R128 file");}
    void durable(){if(fsync(value))throw std::runtime_error("input share fsync failed");}
};

std::string line(){std::string s;if(!std::getline(std::cin,s)||s.empty())throw std::runtime_error("missing dispatch field");return s;}
std::string hex(const unsigned char* p,size_t n){std::ostringstream o;for(size_t i=0;i<n;++i)o<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(p[i]);return o.str();}

int main(int argc,char** argv){
    try{
        if(argc!=3)throw std::runtime_error("mode role required");
        std::string mode=argv[1],role=argv[2];
        if((mode=="split"&&role!="user")||(mode=="accept"&&role!="cloud"&&role!="edge")
            ||(mode!="split"&&mode!="accept"))throw std::runtime_error("invalid role/mode");
        rlimit memory{256ull<<20,256ull<<20};setrlimit(RLIMIT_AS,&memory);
        rlimit cpu{15,15};setrlimit(RLIMIT_CPU,&cpu);
        std::cout<<"READY "<<getpid()<<std::endl;
        auto context=line();privacy::KernelAck ack(context); // retire permit BEFORE reading any material path
        uint64_t count=std::stoull(line());
        if(!count||count>52ull*2048)throw std::runtime_error("input-sharing count cap");
        ack.validate_scope(count,128,role);
        std::array<unsigned char,65536> a{},b{},c{};
        if(mode=="split"){
            auto clear_path=line(),mask_path=line(),cloud_path=line(),edge_path=line();
            FD x(clear_path),mask(mask_path),cloud(cloud_path,true),edge(edge_path,true);
            x.size(count*16);mask.size(count*16);
            uint64_t left=count;
            while(left){size_t words=std::min<uint64_t>(left,a.size()/16),bytes=words*16;
                x.exact(a.data(),bytes);mask.exact(b.data(),bytes);
                for(size_t i=0;i<words;++i){unsigned __int128 xv{},rv{},ev{};
                    std::memcpy(&xv,a.data()+16*i,16);std::memcpy(&rv,b.data()+16*i,16);
                    ev=xv-rv;std::memcpy(c.data()+16*i,&ev,16);}
                cloud.exact(b.data(),bytes,true);edge.exact(c.data(),bytes,true);left-=words;}
            cloud.durable();edge.durable();
        }else{
            FD share(line());share.size(count*16);SHA256_CTX digest;SHA256_Init(&digest);
            uint64_t left=count*16;
            while(left){size_t bytes=std::min<uint64_t>(left,a.size());share.exact(a.data(),bytes);
                SHA256_Update(&digest,a.data(),bytes);left-=bytes;}
            unsigned char out[32];SHA256_Final(out,&digest);
            auto expected=hex(out,32);
            auto suffix=":"+role+":"+expected;
            auto id=ack.values[4];
            if(id.size()<suffix.size()||id.substr(id.size()-suffix.size())!=suffix)
                throw std::runtime_error("own-role input share content does not match grant");
        }
        std::cout<<ack.completed(count,128,role)<<std::endl;
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 2;}
}
