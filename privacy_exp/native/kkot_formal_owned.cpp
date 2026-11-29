// Bounded formal own-role native producer; same validated SplitKKOT math.
#include "OT/split-kkot.h"
#include "utils/net_io_channel.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <sys/resource.h>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv){try{
    if(argc!=7)throw std::runtime_error("FORMAL: party port arity count output role-marker");
    if(std::string(argv[6])!="FORMAL_ROLE_OWNED")throw std::runtime_error("formal role marker required");
    int party=std::stoi(argv[1]),port=std::stoi(argv[2]),N=std::stoi(argv[3]),count=std::stoi(argv[4]);
    if((party!=1&&party!=2)||(N!=8&&N!=16)||count<1||count>65536)throw std::runtime_error("bounded test shape");
    sci::NetIO io(party==1?nullptr:"127.0.0.1",port,true);
    sci::SplitKKOT<sci::NetIO> ot(party,&io,N);
    auto start=Clock::now();ot.p1_prepare(count);
    double generation=std::chrono::duration<double>(Clock::now()-start).count();
    start=Clock::now();std::ofstream output(argv[5],std::ios::binary);
    std::vector<uint8_t> block;
    for(int base=0;base<count;base+=4096){
        int n=std::min(4096,count-base);block.clear();block.reserve(n*(party==1?N:2));
        for(int j=base;j<base+n;++j){
            if(party==1){for(int k=0;k<N;++k)block.push_back(ot.h[k][j]);}
            else{block.push_back(ot.h[0][j]);block.push_back(ot.r_off[j]);}
        }
        output.write(reinterpret_cast<char*>(block.data()),block.size());
    }
    output.flush();if(!output)throw std::runtime_error("test serialization failed");output.close();
    double serialization=std::chrono::duration<double>(Clock::now()-start).count();
    rusage usage{};getrusage(RUSAGE_SELF,&usage);
    std::cout<<"{\"scope\":\"FRESH_KKOT_FORMAL_OWN_ROLE\",\"party\":"<<party<<",\"arity\":"<<N
        <<",\"records\":"<<count<<",\"generation_seconds\":"<<generation
        <<",\"serialization_seconds\":"<<serialization<<",\"peak_rss_bytes\":"<<usage.ru_maxrss*1024ULL
        <<",\"payload_bytes\":"<<uint64_t(count)*(party==1?N:2)
        <<",\"online_consumed\":0,\"formal_material\":true}"<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
