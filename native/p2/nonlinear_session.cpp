// Persistent candidate primitives; valid length comes from every runtime packet.
#include "common.hpp"
#include "dynamic_pwl_body.hpp"
#include <map>
int main(int argc,char** argv){try{
    // This artifact deliberately has no production-material reader. Reject
    // Secure Execution BEFORE material loading, sockets, or any mask opening.
    const char* mode=std::getenv("PRIME_EXECUTION_MODE");
    const char* replay=std::getenv("BENCHMARK_REPLAY_ONLY");
    if(!mode||std::string(mode)!="benchmark-replay"||!replay||std::string(replay)!="YES")
        throw std::runtime_error("SECURE_EXECUTION_BLOCKED: fresh one-time material reader and durable reservation are not integrated; explicit benchmark-replay only");
    if(argc!=7)throw std::runtime_error("rank port own_material_dir snapshot capacity source_capacity");
    int rank=std::stoi(argv[1]),port=std::stoi(argv[2]),capacity=std::stoi(argv[5]),source=std::stoi(argv[6]);
    if(rank<0||rank>1||capacity<1||capacity>source)throw std::runtime_error("runtime capacity");
    std::string dir=argv[3];
    setenv("SCI_BENCHMARK_ONLY","YES",1);setenv("SCI_BENCHMARK_NUM_TOKENS","1",1);
    setenv("SCI_BENCHMARK_TOKEN","0",1);setenv("SCI_BENCHMARK_SNAPSHOT_ID","trunc40-limb-v1_limb_ctx00",1);
    setenv("SCI_BENCHMARK_STATE_PREFIX",argv[4],1);
    auto init=Clock::now();
    auto dbb=read<uint8_t>(dir+"/dabits.bin",13*source);
    auto dba=read<U>(dir+"/dabits.bin",13*source,13*source);
    auto triples=read<U>(dir+"/triples.bin",30*source);
    std::vector<std::unique_ptr<Lane>> lanes;
    for(int t=0;t<WORKERS;++t)lanes.emplace_back(new Lane(rank,port+t,0,0,capacity));
    WorkerPool pool;double initialization=elapsed(init);
    std::cout.precision(17);std::cout<<"READY "<<getpid()<<" "<<initialization<<" "<<rss()<<std::endl;
    std::string op,input_path,output_path;uint64_t calls=0,total_sent=0;
    while(std::cin>>op){if(op=="FINISH")break;
        int count,shift=20;if(op!="PWL"&&op!="TRUNC")throw std::runtime_error("unknown primitive");
        if(!(std::cin>>count))throw std::runtime_error("count");
        if(op=="TRUNC"&&!(std::cin>>shift))throw std::runtime_error("shift");
        if(!(std::cin>>input_path>>output_path)||count<1||count>capacity||(shift!=20&&shift!=40))
            throw std::runtime_error("runtime packet shape/scale");
        auto input=read<U>(input_path,(op=="PWL"?2:1)*count);
        std::vector<U> output(count),selected(9*count),hinges(9*count),raw_a(count),activation(count),raw_y(count);
        std::vector<uint8_t> selections(9*count);
        std::array<uint64_t,WORKERS> bytes,turns;
        std::array<std::array<uint64_t,8>,WORKERS> before_material;
        for(int t=0;t<WORKERS;++t){auto& l=*lanes[t];l.lo=count*t/WORKERS;
            l.count=count*(t+1)/WORKERS-l.lo;l.all=count;l.stats.clear();
            l.banks[0]->compare->reset_tree_metrics();
            before_material[t]=l.banks[0]->demand();
            bytes[t]=l.io.get_comm();turns[t]=l.io.get_rounds();}
        auto start=Clock::now();
        pool.run([&](int t){auto& l=*lanes[t];
            if(op=="PWL")l.execute(input,dbb,dba,triples,output,selections,selected,hinges,raw_a,activation,raw_y);
            else for(int begin=l.lo;begin<l.lo+l.count;begin+=1024){
                int n=std::min(1024,l.lo+l.count-begin);std::vector<U> own(input.begin()+begin,input.begin()+begin+n);
                auto y=l.trunc20(own,*l.banks[0],begin,0,dbb,dba,"APC_Trunc",shift);
                std::copy(y.begin(),y.end(),output.begin()+begin);
            }
        });
        double online=elapsed(start);uint64_t sent=0,rounds=0;
        for(int t=0;t<WORKERS;++t){sent+=lanes[t]->io.get_comm()-bytes[t];rounds=std::max(rounds,lanes[t]->io.get_rounds()-turns[t]);}
        std::array<uint64_t,8> material_demand{};
        for(int t=0;t<WORKERS;++t){auto after=lanes[t]->banks[0]->demand();
            for(int i=0;i<8;++i)material_demand[i]+=after[i]-before_material[t][i];}
        std::map<std::string,uint64_t> stages;
        for(const auto& lane:lanes)for(const auto& s:lane->stats)stages[s.name]+=s.sent;
        uint64_t stage_total=0;for(const auto& s:stages)stage_total+=s.second;
        if(stage_total!=sent)throw std::runtime_error("unaccounted protocol bytes");
        write(output_path,output);++calls;total_sent+=sent;
        std::cout<<"{\"event\":\"NONLINEAR_PACKET_DONE\",\"operation\":\""<<op<<"\",\"shift\":"<<shift
            <<",\"pid\":"<<getpid()<<",\"role\":"<<rank<<",\"sequence\":"<<calls<<",\"valid_elements\":"<<count
            <<",\"capacity\":"<<capacity<<",\"sent_bytes\":"<<sent<<",\"max_lane_IO_turns\":"<<rounds
            <<",\"online_seconds\":"<<online<<",\"peak_rss_bytes\":"<<rss()<<",\"material_reload_count\":0,\"stage_sent_bytes\":{";
        bool first=true;for(const auto& s:stages){if(!first)std::cout<<",";first=false;
            std::cout<<"\""<<s.first<<"\":"<<s.second;}
        std::cout<<"},\"execution_mode\":\"benchmark-replay\",\"production_reuse_safe\":false,\"logical_kkot_records\":[";
        for(int i=0;i<8;++i){if(i)std::cout<<",";std::cout<<material_demand[i];}
        uint64_t waves=0,tree_turns=0,tree_sent=0;double tree_seconds=0;
        for(const auto& lane:lanes){auto& c=*lane->banks[0]->compare;
            waves=std::max(waves,c.tree_waves);tree_turns=std::max(tree_turns,c.tree_turns);
            tree_sent+=c.tree_sent;tree_seconds=std::max(tree_seconds,c.tree_seconds);}
        std::cout<<"],\"max_lane_tree_exchange_waves\":"<<waves
            <<",\"max_lane_tree_IO_turns\":"<<tree_turns<<",\"tree_sent_bytes\":"<<tree_sent
            <<",\"max_lane_tree_seconds\":"<<tree_seconds<<"}"<<std::endl;
    }
    std::cout<<"FINISHED "<<calls<<" "<<total_sent<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<"NONLINEAR_SESSION_ERROR "<<e.what()<<std::endl;return 1;}}
