#include "kernel_ack.hpp"
#include <set>
// Runtime-shaped, role-separated APC over Z/(2^128). No scalar matvec ABI.
#include <arpa/inet.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <omp.h>
using U=unsigned __int128;
using Clock=std::chrono::steady_clock;
constexpr int D=2048, O=1024, RANK=8;
double seconds(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
uint64_t rss(){rusage r{};getrusage(RUSAGE_SELF,&r);return uint64_t(r.ru_maxrss)*1024;}
void require(bool yes,const std::string& message){if(!yes)throw std::runtime_error(message);}
template<class T> std::vector<T> read(const std::string& path,size_t count){
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    require(bool(f)&&size_t(f.tellg())==count*sizeof(T),"file shape: "+path);
    f.seekg(0);std::vector<T> result(count);f.read((char*)result.data(),count*sizeof(T));
    require(bool(f),"file read: "+path);return result;
}
void write(const std::string& path,const std::vector<U>& values){
    std::ofstream f(path,std::ios::binary);f.write((char*)values.data(),values.size()*16);
    require(bool(f),"output write: "+path);
}
struct Mapping {
    int fd=-1;size_t bytes=0;void* ptr=MAP_FAILED;
    Mapping(const std::string& path,size_t count){
        bytes=count*8;fd=open(path.c_str(),O_RDONLY);require(fd>=0,"matrix open: "+path);
        struct stat s{};require(fstat(fd,&s)==0&&size_t(s.st_size)==bytes,"matrix shape: "+path);
        ptr=mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);require(ptr!=MAP_FAILED,"matrix mmap");
    }
    const int64_t* data()const{return (const int64_t*)ptr;}
    ~Mapping(){if(ptr!=MAP_FAILED)munmap(ptr,bytes);if(fd>=0)close(fd);}
};
// C[M,N] = X[M,K] W[N,K]^T. Output-column tiles reuse each coefficient
// across M rows inside the reduction. This is one multi-row integer GEMM,
// not M calls to a vector worker. Unsigned arithmetic provides R128 wrap.
std::vector<U> gemm(const std::vector<U>& x,const int64_t* w,size_t m,size_t k,size_t n,size_t xs,size_t ys){
    require(xs>=k&&ys>=n&&x.size()>=m*xs,"GEMM strides");
    std::vector<U> y(m*ys);
    #pragma omp parallel for schedule(static)
    for(size_t ob=0;ob<n;ob+=16){
        for(size_t col=0;col<k;++col){
            for(size_t out=ob;out<std::min(ob+16,n);++out){
                U coefficient=U((__int128)w[out*k+col]);
                for(size_t row=0;row<m;++row)y[row*ys+out]+=x[row*xs+col]*coefficient;
            }
        }
    }
    return y;
}
struct Item {std::unique_ptr<Mapping> w,a,b;std::vector<U> material;};
struct WireHeader {uint64_t magic,sequence,expert,projection,half,rows,input_stride,output_stride,map_hash;};
uint64_t hash_words(const std::vector<uint64_t>& words){uint64_t h=1469598103934665603ULL;
    for(auto w:words)for(int i=0;i<8;++i){h^=(w>>(i*8))&255;h*=1099511628211ULL;}return h;}
void send_all(int fd,const void* data,size_t bytes){auto p=(const char*)data;
    while(bytes){auto n=send(fd,p,bytes,MSG_NOSIGNAL);require(n>0,"peer send");p+=n;bytes-=n;}}
void receive_all(int fd,void* data,size_t bytes){auto p=(char*)data;
    while(bytes){auto n=recv(fd,p,bytes,MSG_WAITALL);require(n>0,"peer receive");p+=n;bytes-=n;}}
int connect_role(int role,int port){
    require(port>=30000&&port<32000,"local test port range");
    int fd=socket(AF_INET,SOCK_STREAM,0);require(fd>=0,"socket");sockaddr_in address{};
    address.sin_family=AF_INET;address.sin_port=htons(port);inet_pton(AF_INET,"127.0.0.1",&address.sin_addr);
    if(!role){int yes=1;setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof yes);
        require(bind(fd,(sockaddr*)&address,sizeof address)==0&&listen(fd,1)==0,"loopback listen");
        int peer=accept(fd,nullptr,nullptr);close(fd);require(peer>=0,"accept");fd=peer;
    }else{bool connected=false;for(int i=0;i<200;++i){if(connect(fd,(sockaddr*)&address,sizeof address)==0){connected=true;break;}
        std::this_thread::sleep_for(std::chrono::milliseconds(25));}require(connected,"loopback connect");}
    timeval timeout{120,0};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof timeout);
    setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof timeout);return fd;
}
int main(int argc,char** argv){try{
    require(argc==5,"role port own_catalog threads");int role=std::stoi(argv[1]);
    require(role==0||role==1,"role");omp_set_num_threads(std::stoi(argv[4]));
    auto init=Clock::now();std::map<std::string,Item> items;std::ifstream catalog(argv[3]);
    require(bool(catalog),"own catalog");std::string key,p,a,b;
    while(catalog>>key>>p>>a>>b){Item item;
        if(!role){require(a=="-"&&b=="-"&&p!="-","Cloud catalog contains private LoRA");
            item.w=std::make_unique<Mapping>(p,O*D);
        }else{require(p=="-"&&a!="-"&&b!="-","Edge catalog contains W0");
            item.a=std::make_unique<Mapping>(a,RANK*D);item.b=std::make_unique<Mapping>(b,O*RANK);}
        items.emplace(key,std::move(item));}
    require(!items.empty(),"empty catalog");int fd=connect_role(role,std::stoi(argv[2]));
    std::cout<<"READY "<<getpid()<<" "<<seconds(init)<<" "<<rss()<<std::endl;
    uint64_t sequence=0,total_sent=0;std::string op;std::set<std::string> used_claims;
    while(std::cin>>op){if(op=="FINISH")break;require(op=="APC","command");
        int expert,projection,half;size_t rows,xs,ys;std::string input,output,rowmap,grant;
        require(bool(std::cin>>expert>>projection>>half>>rows>>xs>>ys>>input>>output>>rowmap>>grant),"APC arguments");
        require(rows>0&&xs>=D&&ys>=O,"runtime batch shape");
        key=std::to_string(expert)+":"+std::to_string(projection)+":"+std::to_string(half);
        auto& item=items.at(key);
        privacy::KernelAck receipt(grant+"/material.ack");
        receipt.validate_scope(rows,128,role==0?"cloud":"edge");
        if(!used_claims.insert(receipt.values[6]).second)throw std::runtime_error("APC material claim replay");
        auto fresh=read<U>(grant+"/material.raw",rows*(D+2*O));
        auto original=read<U>(input,rows*xs);
        auto map=read<uint64_t>(rowmap,rows*3);std::vector<U> masked(rows*D),peer(rows*D);
        for(size_t r=0;r<rows;++r){require(map[3*r+1]<8&&map[3*r+2]==uint64_t(expert),"row map expert/rank");}
        auto start=Clock::now();
        for(size_t r=0;r<rows;++r)for(size_t j=0;j<D;++j)masked[r*D+j]=original[r*xs+j]-fresh[r*(D+2*O)+j];
        WireHeader own{0x5052494d45423231ULL,++sequence,uint64_t(expert),uint64_t(projection),uint64_t(half),rows,xs,ys,hash_words(map)},other{};
        if(!role){send_all(fd,&own,sizeof own);send_all(fd,masked.data(),masked.size()*16);
            receive_all(fd,&other,sizeof other);receive_all(fd,peer.data(),peer.size()*16);
        }else{receive_all(fd,&other,sizeof other);receive_all(fd,peer.data(),peer.size()*16);
            send_all(fd,&own,sizeof own);send_all(fd,masked.data(),masked.size()*16);}
        require(std::memcmp(&own,&other,sizeof own)==0,"peer batch metadata mismatch");
        for(size_t r=0;r<rows;++r)for(size_t j=0;j<D;++j)masked[r*D+j]=original[r*xs+j]+peer[r*D+j];
        double exchange=seconds(start);auto kernel_start=Clock::now();std::vector<U> z;
        if(!role)z=gemm(masked,item.w->data(),rows,D,O,D,ys);
        else{auto intermediate=gemm(masked,item.a->data(),rows,D,RANK,D,RANK);
            z=gemm(intermediate,item.b->data(),rows,RANK,O,RANK,ys);}
        double kernel=seconds(kernel_start);
        for(size_t r=0;r<rows;++r)for(size_t j=0;j<O;++j){
            if(!role)z[r*ys+j]=(z[r*ys+j]+fresh[r*(D+2*O)+D+j])*(U(1)<<20)+fresh[r*(D+2*O)+D+O+j];
            else z[r*ys+j]+=fresh[r*(D+2*O)+D+j]*(U(1)<<20)+fresh[r*(D+2*O)+D+O+j];}
        uint64_t sent=sizeof own+masked.size()*16;total_sent+=sent;double online=seconds(start);
        write(output,z);
        std::cout.precision(17);
        std::cout<<"{\"event\":\"APC_BATCH_DONE\",\"role\":"<<role<<",\"pid\":"<<getpid()
            <<",\"sequence\":"<<sequence<<",\"expert\":"<<expert<<",\"projection\":"<<projection
            <<",\"half\":"<<half<<",\"rows\":"<<rows<<",\"input_stride\":"<<xs<<",\"output_stride\":"<<ys
            <<",\"kernel\":\"R128_BLOCKED_GEMM\",\"matrix_kernel_calls\":"<<(role?2:1)
            <<",\"scalar_matvec_calls\":0,\"sent_bytes\":"<<sent<<",\"io_turns\":2,\"exchange_seconds\":"<<exchange
            <<",\"kernel_seconds\":"<<kernel<<",\"online_seconds\":"<<online<<",\"peak_rss_bytes\":"<<rss()
            <<",\"material_ack\":"<<receipt.completed(rows,128,role==0?"cloud":"edge")<<",\"row_map\":[";
        for(size_t r=0;r<rows;++r){if(r)std::cout<<',';std::cout<<'['<<map[3*r]<<','<<map[3*r+1]<<','<<map[3*r+2]<<']';}
        std::cout<<"]}"<<std::endl;
    }
    close(fd);std::cout<<"FINISHED "<<sequence<<" "<<total_sent<<" "<<rss()<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<"APC_BATCH_ERROR "<<e.what()<<std::endl;return 1;}}
