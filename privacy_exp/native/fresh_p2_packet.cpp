// Private actual-P2 primitive consumer. No saved snapshot or replay mode exists.
#include "fresh_packet_io.hpp"
#include "dynamic_pwl_body.hpp"
#include "kernel_ack.hpp"
#include <iostream>
int main(int argc,char** argv){try{
    if(argc!=3)throw std::runtime_error("role port required");
    int rank=std::stoi(argv[1]),port=std::stoi(argv[2]);
    if(rank<0||rank>1)throw std::runtime_error("invalid role");
    std::vector<std::unique_ptr<Lane>> lanes;
    for(int t=0;t<WORKERS;++t)lanes.emplace_back(new Lane(rank,port+t,0,0,8192));
    WorkerPool workers;std::cout<<"READY "<<getpid()<<std::endl;
    std::string operation,input_path,output_path,grant;int count,shift;
    while(std::cin>>operation){if(operation=="FINISH")break;
        if(operation!="PWL"&&operation!="TRUNC")throw std::runtime_error("unknown operator");
        if(!(std::cin>>count>>shift>>input_path>>output_path>>grant)||count<32||count>8192||count%32
            ||(shift!=20&&shift!=40))throw std::runtime_error("bounded packet ABI");
        const bool pwl=operation=="PWL";const int dbcount=(pwl?13:2)*count;
        std::string role=rank==0?"cloud":"edge";
        // Claim the dispatch tokens before any opening/OT message. A restarted
        // native process cannot re-open the old packet's authorization files.
        privacy::KernelAck ack8(grant+"/KKOT8.ack"),ack16(grant+"/KKOT16.ack"),ackdb(grant+"/daBits.ack");
        std::unique_ptr<privacy::KernelAck> acktr;
        ack8.validate_scope(uint64_t(pwl?328:29)*count,8,role);
        ack16.validate_scope(pwl?uint64_t(725)*count/2:uint64_t(33)*count,8,role);
        ackdb.validate_scope(dbcount,128,role);
        if(pwl){acktr.reset(new privacy::KernelAck(grant+"/triples.ack"));acktr->validate_scope(2*count,128,role);}
        auto dbb=read<uint8_t>(grant+"/dabits.raw",dbcount);
        auto dba=read<U>(grant+"/dabits.raw",dbcount,dbcount);
        auto triples=pwl?read<U>(grant+"/triples.raw",6*count):std::vector<U>();
        auto input=read<U>(input_path,(pwl?2:1)*count);
        std::vector<U> output(count),selected(9*count),hinges(9*count),raw_a(count),activation(count),raw_y(count);
        std::vector<uint8_t> selections(9*count);
        for(int t=0;t<WORKERS;++t){auto& lane=*lanes[t];lane.lo=count*t/WORKERS;
            lane.count=count*(t+1)/WORKERS-lane.lo;lane.all=count;
            lane.stats.clear();lane.used_dbits.clear();lane.used_triples.clear();
            // The old bank is destroyed. This is a NEW material identity/range,
            // not a reset of a previously consumed bank or a saved snapshot.
            lane.banks.clear();int n=lane.count;
            int q8=(pwl?328:29)*n,q16=pwl?(725*n/2):33*n;
            lane.banks.emplace_back(new Bank(&lane.io,rank+1,grant+"/lane"+std::to_string(t),q8,q16));
        }
        workers.run([&](int t){auto& lane=*lanes[t];
            if(pwl)lane.execute(input,dbb,dba,triples,output,selections,selected,hinges,raw_a,activation,raw_y);
            else for(int begin=lane.lo;begin<lane.lo+lane.count;begin+=1024){
                int n=std::min(1024,lane.lo+lane.count-begin);
                std::vector<U> own(input.begin()+begin,input.begin()+begin+n);
                auto y=lane.trunc20(own,*lane.banks[0],begin,0,dbb,dba,"APC_Trunc",shift);
                std::copy(y.begin(),y.end(),output.begin()+begin);
            }
        });
        uint64_t q8=0,q16=0,used_dbits=0,used_triples=0;
        for(auto& lane:lanes){auto& bank=*lane->banks[0];auto demand=bank.demand();q8+=demand[2];q16+=demand[3];
            used_dbits+=lane->used_dbits.size();used_triples+=lane->used_triples.size();
            for(auto& ot:bank.ot)for(auto& q:ot->kkot)q->p1_finish();
        }
        if(used_dbits!=uint64_t(dbcount)||used_triples!=uint64_t(pwl?2*count:0))throw std::runtime_error("actual scalar material count mismatch");
        write(output_path,output);
        std::cout<<"{\"event\":\"PRIVACY_P2_PACKET_DONE\",\"role\":"<<rank<<",\"pid\":"<<getpid()
            <<",\"operation\":\""<<operation<<"\",\"valid_elements\":"<<count<<",\"peak_rss_bytes\":"<<rss()<<",\"material_acks\":[";
        std::cout<<ack8.completed(q8,8,role)<<",";
        std::cout<<ack16.completed(q16,8,role)<<",";
        std::cout<<ackdb.completed(used_dbits,128,role);
        if(pwl)std::cout<<","<<acktr->completed(used_triples,128,role);
        std::cout<<"]}"<<std::endl;
    }
    return 0;
}catch(const std::exception& e){std::cerr<<"PRIVACY_P2_FAIL "<<e.what()<<std::endl;return 1;}}
