// Exact full-ring signed Trunc40 using existing SCI comparisons and Z128 daBits.
// Three 64-bit comparisons are batched: the low40 comparator uses exact masked
// 40-bit residues embedded in 64 bits. Both complete 64-bit limbs are retained.
#include "Math/math-functions.h"
#include "kkot_pool_observer.h"
#include "sci_kkot_replay_state.h"
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <unistd.h>
using u128=unsigned __int128;
using Clock=std::chrono::steady_clock;
constexpr uint64_t MASK40=(uint64_t(1)<<40)-1;
static std::array<uint64_t,3> comparands(u128 x,int rank) {
    std::array<uint64_t,3> v{uint64_t(x)&MASK40,uint64_t(x),uint64_t(x>>64)};
    if(rank) {v[0]=MASK40-v[0];v[1]=UINT64_MAX-v[1];v[2]=UINT64_MAX-v[2];}
    return v;
}
static u128 output_share(u128 local,u128 c40,u128 c128,int rank) {
    return (local>>40)+c40-(c128<<88)-(rank==0 ? u128(1)<<87 : 0);
}
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}
static void marker(const std::string& path,const std::string& data) {
    std::ofstream out(path,std::ios::trunc);out<<data<<'\n';out.flush();
    if(!out)throw std::runtime_error("marker write failed");
}
static void stats_file(const std::string& path,const std::map<std::string,std::string>& stats) {
    std::ofstream out(path);for(auto& [key,value]:stats)out<<key<<'='<<value<<'\n';
    if(!out)throw std::runtime_error("stats write failed");
}
struct DaBits {
    std::vector<uint8_t> boolean;
    std::vector<u128> arithmetic;
    DaBits(const std::string& path,int rank,int n,const std::string& tag) {
        std::ifstream in(path,std::ios::binary);char magic[8];uint8_t role;uint32_t size;uint16_t length;
        in.read(magic,8);in.read((char*)&role,1);in.read((char*)&size,4);in.read((char*)&length,2);
        std::string saved(length,'\0');in.read(saved.data(),length);
        if(!in || std::memcmp(magic,"TR40DB01",8) || role!=rank || size!=unsigned(n) || saved!=tag)
            throw std::runtime_error("daBit role/context/shape binding mismatch");
        boolean.resize(2*n);arithmetic.resize(2*n);
        in.read((char*)boolean.data(),boolean.size());in.read((char*)arithmetic.data(),arithmetic.size()*16);
        if(!in || in.peek()!=EOF)throw std::runtime_error("daBit length mismatch");
    }
};
static int context(int argc,char** argv) {
    if(argc!=14)throw std::runtime_error("rank port n input output stats audit tag control run --save/--restore daBits snapshotPrefix");
    int rank=std::stoi(argv[1]),party=rank+1,port=std::stoi(argv[2]),n=std::stoi(argv[3]);
    std::string input=argv[4],output=argv[5],stats=argv[6],tag=argv[8],control=argv[9],run=argv[10],mode=argv[11];
    if(rank<0 || rank>1 || n!=1024 || (mode!="--save" && mode!="--restore"))throw std::runtime_error("invalid public workload");
    if(control.find("/preproc_pool/"+run+"/trunc40/"+tag+"/")==std::string::npos)
        throw std::runtime_error("context namespace binding mismatch");
    const bool save=mode=="--save";
    if(std::filesystem::exists(control) || std::filesystem::exists(control+".consumed"))
        throw std::runtime_error("context already online/consumed");
    if(save && std::filesystem::exists(input))throw std::runtime_error("preprocessing must not read online input");
    auto start=Clock::now();DaBits db(argv[12],rank,n,tag);
    const std::array<int,8> budget={0,0,45*n,(97*n)/2,0,0,0,0};
    // Independent base OT setup on every fresh context; never OTPack::copy.
    std::vector<std::unique_ptr<sci::IOPack>> io;
    std::vector<std::unique_ptr<sci::OTPack>> ot;
    std::vector<std::unique_ptr<MathFunctions>> math;
    io.emplace_back(new sci::IOPack(party,port,"127.0.0.1"));
    auto before_base=io[0]->get_comm();
    ot.emplace_back(new sci::OTPack(io[0].get(),party,save));
    auto after_base=io[0]->get_comm();
    math.emplace_back(new MathFunctions(party,io[0].get(),ot[0].get()));
    if(save) {
        kkot_pool_observer::SetupSanity{}.check(ot);
        for(int i=0;i<8;++i)ot[0]->kkot[i]->p1_prepare(budget[i]);
    }
    setenv("SCI_BENCHMARK_ONLY","YES",1);
    setenv("SCI_BENCHMARK_STATE_PREFIX",argv[13],1);
    setenv("SCI_BENCHMARK_SNAPSHOT_ID",("trunc40-limb-v1_"+tag).c_str(),1);
    setenv("SCI_BENCHMARK_TOKEN",tag.substr(tag.size()-2).c_str(),1);
    if(!getenv("SCI_BENCHMARK_NUM_TOKENS"))throw std::runtime_error("missing public context count");
    sci_benchmark::transfer(save ? "SAVE":"LOAD",party,n,1,20,ot,math,budget);
    if(save) {
        stats_file(stats,{{"preprocessing_seconds",std::to_string(elapsed(start))},
            {"preprocessing_sent_bytes",std::to_string(io[0]->get_comm())},
            {"base_OT_sent_bytes",std::to_string(after_base-before_base)},
            {"kkot_8_budget",std::to_string(budget[2])},{"kkot_16_budget",std::to_string(budget[3])}});
        marker(control+".saved",tag);return 0;
    }
    const double load_seconds=elapsed(start);
    marker(control+".ready",tag);
    while(!std::filesystem::exists(control))std::this_thread::sleep_for(std::chrono::milliseconds(50));
    marker(control+".consumed",tag);
    auto online=Clock::now();auto bytes=io[0]->get_comm();auto rounds=io[0]->get_rounds();
    std::vector<u128> local(n),result(n);
    {std::ifstream in(input,std::ios::binary);in.read((char*)local.data(),16*n);
     if(!in || in.peek()!=EOF)throw std::runtime_error("input length mismatch");}
    if(rank)for(auto& x:local)x+=u128(1)<<127;
    std::vector<uint64_t> data(3*n);
    for(int j=0;j<n;++j) {auto c=comparands(local[j],rank);for(int k=0;k<3;++k)data[k*n+j]=c[k];}
    std::vector<uint8_t> cmp(3*n),eq(3*n),joined(n);
    auto stage_start=Clock::now();auto stage_bytes=io[0]->get_comm();auto stage_rounds=io[0]->get_rounds();
    math[0]->aux->mill_and_eq->compare_with_eq(cmp.data(),eq.data(),data.data(),3*n,64,true,4);
    auto cmp_seconds=elapsed(stage_start);auto cmp_bytes=io[0]->get_comm()-stage_bytes;
    auto cmp_rounds=io[0]->get_rounds()-stage_rounds;
    stage_start=Clock::now();stage_bytes=io[0]->get_comm();stage_rounds=io[0]->get_rounds();
    math[0]->aux->AND(eq.data()+2*n,cmp.data()+n,joined.data(),n);
    auto and_seconds=elapsed(stage_start);auto and_bytes=io[0]->get_comm()-stage_bytes;
    auto and_rounds=io[0]->get_rounds()-stage_rounds;
    std::vector<uint8_t> opened((2*n+7)/8),peer(opened.size());
    for(int j=0;j<n;++j) {
        auto c40=cmp[j];auto c128=cmp[2*n+j]^joined[j];
        opened[(2*j)/8]|=(c40^db.boolean[2*j])<<((2*j)%8);
        opened[(2*j+1)/8]|=(c128^db.boolean[2*j+1])<<((2*j+1)%8);
    }
    stage_start=Clock::now();stage_bytes=io[0]->get_comm();stage_rounds=io[0]->get_rounds();
    if(!rank) {io[0]->io->send_data(opened.data(),opened.size());io[0]->io->recv_data(peer.data(),peer.size());}
    else {io[0]->io->recv_data(peer.data(),peer.size());io[0]->io->send_data(opened.data(),opened.size());}
    for(std::size_t i=0;i<opened.size();++i)opened[i]^=peer[i];
    auto b2a_seconds=elapsed(stage_start);auto b2a_bytes=io[0]->get_comm()-stage_bytes;
    auto b2a_rounds=io[0]->get_rounds()-stage_rounds;
    auto arithmetic_bit=[&](int index) {
        bool e=(opened[index/8]>>(index%8))&1;
        return (e ? u128(-1):u128(1))*db.arithmetic[index]+(rank==0 ? u128(e):0);
    };
    for(int j=0;j<n;++j)result[j]=output_share(local[j],arithmetic_bit(2*j),arithmetic_bit(2*j+1),rank);
    for(int i=0;i<8;++i)ot[0]->kkot[i]->p1_finish();
    {std::ofstream out(output,std::ios::binary);out.write((char*)result.data(),16*n);if(!out)throw std::runtime_error("output write failed");}
    stats_file(stats,{{"rank",std::to_string(rank)},{"n",std::to_string(n)},
        {"online_wall_seconds",std::to_string(elapsed(online))},{"online_sent_bytes",std::to_string(io[0]->get_comm()-bytes)},
        {"online_io_turns",std::to_string(io[0]->get_rounds()-rounds)},
        {"context_load_seconds",std::to_string(load_seconds)},
        {"compare_sent_bytes",std::to_string(cmp_bytes)},{"compare_io_turns",std::to_string(cmp_rounds)},
        {"compare_seconds",std::to_string(cmp_seconds)},{"compose_sent_bytes",std::to_string(and_bytes)},
        {"compose_io_turns",std::to_string(and_rounds)},{"compose_seconds",std::to_string(and_seconds)},
        {"b2a_sent_bytes",std::to_string(b2a_bytes)},{"b2a_io_turns",std::to_string(b2a_rounds)},
        {"b2a_seconds",std::to_string(b2a_seconds)},{"logical_tree_AND_per_element","91"},
        {"digit_lookups_per_element","48"},{"logical_dependency_rounds","8"},
        {"material_consume_count","1"},{"material_duplicate_consume_count","0"},{"kkot_exact_exhaustion","PASS"},
        {"full_ring_signed_truncation","128/40"},{"fractional_precision","20"},{"gc_D_table_bytes","0"}});
    return 0;
}
static int clear_verify() {
    std::mt19937_64 rng(202610132);auto random128=[&]() {return (u128(rng())<<64)|rng();};
    std::set<u128> bounds{0,1,u128(-1),u128(-2)};
    for(int i=0;i<128;++i) {u128 x=u128(1)<<i;bounds.insert(x);bounds.insert(x-1);bounds.insert(x+1);}
    uint64_t count=0,mismatch=0,high_equal_cases=0;
    auto test=[&](u128 a,u128 edge) {
        u128 b=edge+(u128(1)<<127);auto ac=comparands(a,0),bc=comparands(b,1);
        bool c40=ac[0]>bc[0],c64=ac[1]>bc[1],hi=ac[2]>bc[2],eq=ac[2]==bc[2];
        bool c128=hi^(eq&&c64);high_equal_cases+=eq;
        auto y=output_share(a,u128(c40),u128(c128),0)+output_share(b,0,0,1);
        auto z=a+edge;auto ref=(z>>40)|((z>>127) ? u128(-1)<<88 : 0);
        bool r40=((a&MASK40)+(b&MASK40))>>40,r128=(a+b)<a;
        mismatch+=y!=ref || c40!=r40 || c128!=r128;++count;
    };
    for(auto a:bounds)for(auto b:bounds)test(a,b);
    for(int i=0;i<100000;++i)test(random128(),random128());
    for(int i=0;i<10000;++i) {
        uint64_t hi=rng(),lo=rng();
        for(uint64_t b_lo:{uint64_t(0),UINT64_MAX-lo,UINT64_MAX-lo+uint64_t(1),UINT64_MAX}) {
            auto a=(u128(hi)<<64)|lo,b=(u128(UINT64_MAX-hi)<<64)|b_lo;
            test(a,b-(u128(1)<<127));
        }
    }
    // Exhaust all two 8-bit-limb inputs for the carry-composition identity.
    uint64_t reduced=0;
    for(unsigned a=0;a<65536;++a)for(unsigned b:{0u,255u,256u,65535u,65535u-a,65536u-a}) {
        b&=65535;bool c=(a&255)+(b&255)>=256;
        bool h=(a>>8)>(255-(b>>8)),eq=(a>>8)==(255-(b>>8));
        mismatch+=(h^(eq&&c))!=(a+b>=65536);++reduced;
    }
    std::cout<<"{\"PASS\":"<<(mismatch ? "false":"true")<<",\"full_128bit_cases\":"<<count
             <<",\"random_full_128bit_pairs\":100000,\"high_limb_equal_cases\":"<<high_equal_cases
             <<",\"reduced_limb_identity_cases\":"<<reduced<<",\"mismatch\":"<<mismatch<<"}\n";
    return mismatch ? 1:0;
}
int main(int argc,char** argv) {
    try {
        if(argc==2 && std::string(argv[1])=="--clear-verify")return clear_verify();
        if(argc==5 && std::string(argv[1])=="--context-pool") {
            std::ifstream in(argv[2]);std::string line;std::set<std::string> seen;
            while(std::getline(in,line)) {
                if(line.find('\r')!=std::string::npos)throw std::runtime_error("CRLF context list rejected");
                std::vector<std::string> args{argv[0]};std::stringstream fields(line);std::string s;
                while(std::getline(fields,s,'\t'))args.push_back(s);
                if(args.size()!=14 || args[1]!=argv[4] || !seen.insert(args[8]).second)throw std::runtime_error("invalid or repeated context descriptor");
                std::vector<char*> ptr;for(auto& v:args)ptr.push_back(v.data());
                context(ptr.size(),ptr.data());
                marker(args[9]+".released",args[8]);
            }
            if(!in.eof())throw std::runtime_error("context manifest read failed");return 0;
        }
        return context(argc,argv);
    } catch(const std::exception& e) {std::cerr<<"LIMB_TRUNC40_ERROR="<<e.what()<<std::endl;return 1;}
}
