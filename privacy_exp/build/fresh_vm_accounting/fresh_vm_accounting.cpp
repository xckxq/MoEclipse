// Pinned unmodified Semi2k VM, finite FIFO inputs and actual native ACKs.
#include "kernel_ack.hpp"
#include "fifo_padding_accounting.hpp"
#include <openssl/sha.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <sys/prctl.h>
#include <signal.h>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <regex>
#include <algorithm>

namespace fs=std::filesystem;
std::string digest(const std::string& path){
    std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("missing pinned artifact");
    SHA256_CTX hash;SHA256_Init(&hash);char buffer[65536];
    while(in){in.read(buffer,sizeof(buffer));SHA256_Update(&hash,buffer,in.gcount());}
    unsigned char value[32];SHA256_Final(value,&hash);std::ostringstream out;
    for(auto b:value)out<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);return out.str();
}
std::string program_digest(const std::string& program){
    std::vector<fs::path> paths;
    for(auto& entry:fs::directory_iterator("Programs/Bytecode"))
        if(entry.path().extension()==".bc")paths.push_back(entry.path());
    paths.push_back(fs::path("Programs/Schedules")/(program+".sch"));
    std::sort(paths.begin(),paths.end());SHA256_CTX hash;SHA256_Init(&hash);
    for(auto& path:paths){auto line=path.generic_string()+"\t"+digest(path.string())+"\n";
        SHA256_Update(&hash,line.data(),line.size());}
    unsigned char value[32];SHA256_Final(value,&hash);std::ostringstream out;
    for(auto b:value)out<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);return out.str();
}
struct Channel {
    std::string key,file,context;uint64_t logical=0,physical=0,width=0;
    std::unique_ptr<privacy::KernelAck> ack;
    std::unique_ptr<privacy::KeptFifo> keeper;
    uint64_t vm_read_bytes=0,discarded_bytes=0;
};
int main(int argc,char** argv){try{
    if(argc!=10)throw std::runtime_error("rank port program VM VMhash programhash guard guardhash channels required");
    int rank=std::stoi(argv[1]);std::string port=argv[2],program=argv[3],vm=argv[4],vmhash=argv[5];
    std::string programhash=argv[6],guard=argv[7],guardhash=argv[8],table=argv[9];
    auto library=fs::path(vm).parent_path()/"libSPDZ.so";auto libraryhash=digest(library.string());
    if(rank<0||rank>1||(program!="attention_p0"&&program!="secure_readout"))throw std::runtime_error("VM scope");
    if(digest(vm)!=vmhash||program_digest(program)!=programhash||digest(guard)!=guardhash)
        throw std::runtime_error("VM/tape/FIFO guard identity mismatch");
    std::cout<<"READY "<<getpid()<<std::endl;
    std::string start;std::getline(std::cin,start);if(start!="RUN")throw std::runtime_error("dispatch not authorized");
    std::ifstream config(table);std::vector<Channel> channels;std::string key;fs::path fifo_root;
    while(config>>key){Channel c;c.key=key;
        if(!(config>>c.logical>>c.physical>>c.width>>c.file>>c.context))throw std::runtime_error("channel manifest");
        if(c.logical==0||c.physical!=((c.logical+100)/101)*101)throw std::runtime_error("physical VM buffer rounding");
        if(c.key!="triples"&&c.key!="bits"&&c.key!="input0"&&c.key!="input1")throw std::runtime_error("unknown prep type");
        uint64_t width=c.key=="triples"?48:c.key=="bits"?16:(c.key=="input"+std::to_string(rank)?32:16);
        if(c.width!=width||c.file.find('/')!=std::string::npos)throw std::runtime_error("channel format");
        // Burn the one-use native permit before resolving any payload path.
        // A used permit is rejected even after its temporary FIFO is removed.
        c.ack.reset(new privacy::KernelAck(c.context));
        c.ack->validate_scope(c.physical,128,rank==0?"cloud":"edge");
        auto fifo=fs::canonical(fs::path("Player-Data/2-DR-128")/c.file);struct stat st;
        if(lstat(fifo.c_str(),&st)||!S_ISFIFO(st.st_mode)||st.st_uid!=geteuid()
            ||fifo.string().rfind("/tmp/privacy_vm_",0)!=0)
            throw std::runtime_error("positive material must use owned private FIFO");
        if(fifo_root.empty())fifo_root=fifo.parent_path();
        if(fifo.parent_path()!=fifo_root)throw std::runtime_error("mixed FIFO directories");
        if(c.ack->values[2].find("_used"+std::to_string(c.logical)+"_")==std::string::npos
            ||c.ack->values[2].find(vmhash)==std::string::npos
            ||c.ack->values[2].find(libraryhash)==std::string::npos
            ||c.ack->values[2].find(programhash)==std::string::npos)
            throw std::runtime_error("logical count/VM/tape not bound to operation identity");
        c.keeper.reset(new privacy::KeptFifo(fifo.string()));
        channels.push_back(std::move(c));
    }
    if(channels.empty())throw std::runtime_error("no independently granted channels");
    pid_t owner=getpid();pid_t child=fork();if(child<0)throw std::runtime_error("VM fork failed");
    if(child==0){
        if(prctl(PR_SET_PDEATHSIG,SIGKILL)||getppid()!=owner)_exit(113);
        struct rlimit memory{2ULL<<30,2ULL<<30},cpu{120,120};
        if(setrlimit(RLIMIT_AS,&memory)||setrlimit(RLIMIT_CPU,&cpu))_exit(114);
        int log=open("vm.log",O_WRONLY|O_CREAT|O_EXCL,0600);if(log<0)_exit(111);
        dup2(log,STDOUT_FILENO);dup2(log,STDERR_FILENO);close(log);
        std::string preload=guard;
        if(rank==0){
            auto capture=getenv("PRIVACY_VM_CAPTURE_LIBRARY");
            auto expected=getenv("PRIVACY_VM_CAPTURE_LIBRARY_SHA256");
            if(capture){
                if(!expected||digest(capture)!=expected||std::string(capture).find("/privacy_exp/build/capture/")==std::string::npos)_exit(115);
                preload+=" "+std::string(capture);
            }
        }
        setenv("LD_PRELOAD",preload.c_str(),1);
        setenv("LD_LIBRARY_PATH",fs::path(vm).parent_path().c_str(),1);
        setenv("PRIVACY_FIFO_PREFIX",fifo_root.c_str(),1);
        setenv("PRIVACY_IO_REPORT",(fs::current_path()/"vm_fifo_reads.tsv").c_str(),1);
        for(auto name:{"BENCHMARK_REPLAY_ONLY","PRIME_MATERIAL_STREAM","PRIME_REPLAY_ALLOWED_DIR","PRIME_REPLAY_STREAM_LIMIT_BYTES"})unsetenv(name);
        execl("/usr/bin/nice","nice","-n","15",vm.c_str(),"-p",argv[1],"-N","2","-R","128",
            "-pn",port.c_str(),"-h","127.0.0.1","-v","--direct","-f","-o","no_rewind",program.c_str(),nullptr);
        _exit(112);
    }
    int status=0;struct rusage usage{};if(wait4(child,&status,0,&usage)!=child||!WIFEXITED(status)||WEXITSTATUS(status)!=0)
        throw std::runtime_error("owned VM failed; no ACK; inspect role vm.log");
    std::ifstream log("vm.log");std::string text((std::istreambuf_iterator<char>(log)),{});
    auto pos=text.rfind("Actual preprocessing cost of program:");
    if(pos==std::string::npos)throw std::runtime_error("missing actual VM cost report");
    auto cost=text.substr(pos);std::map<std::string,uint64_t> actual={{"triples",0},{"bits",0},{"input0",0},{"input1",0}};
    std::smatch match;
    for(auto item:{std::make_pair("triples","Triples"),std::make_pair("bits","Bits")}){
        std::regex pattern(std::string("([0-9]+)[ \\t]+")+item.second);
        actual[item.first]=std::regex_search(cost,match,pattern)?std::stoull(match[1]):0;
    }
    std::regex input("([0-9]+)[ \\t]+Input tuples[ \\t]*\\(([0-9]+)[ \\t]+([0-9]+)\\)");
    if(std::regex_search(cost,match,input)){actual["input0"]=std::stoull(match[2]);actual["input1"]=std::stoull(match[3]);}
    std::map<std::string,std::pair<uint64_t,uint64_t>> reads;std::ifstream io("vm_fifo_reads.tsv");
    std::string file;uint64_t bytes,seeks;while(io>>file>>bytes>>seeks)reads[file]={bytes,seeks};
    std::map<std::string,bool> seen;
    for(auto& c:channels){
        if(seen[c.key]||actual[c.key]!=c.logical)
            throw std::runtime_error("actual VM logical/FIFO read/seek count mismatch: "+c.key);
        // Original PrepBuffer<T> buffers 101 scalar T values for triples;
        // its ifstream may read ahead. Preserve the complete allocated tuple range,
        // but separately measure VM reads and explicitly discard its unread tail.
        uint64_t elements=c.logical*(c.key=="triples"?3:1);
        uint64_t element_width=c.key=="triples"?16:c.width;
        uint64_t minimum=18+((elements+100)/101)*101*element_width;
        c.vm_read_bytes=reads[c.file].first;
        c.discarded_bytes=privacy::discard_granted_padding(c.keeper->fd,c.vm_read_bytes,
            minimum,18+c.physical*c.width,reads[c.file].second);
        seen[c.key]=true;
    }
    for(auto& item:actual)if(item.second&&!seen[item.first])throw std::runtime_error("ungranted actual VM material");
    if(program=="secure_readout"&&rank==0&&text.find("SECURE_READOUT_DONE")==std::string::npos)
        throw std::runtime_error("missing final readout marker");
    if(program=="secure_readout"){
        auto output=fs::path("Player-Data")/("Binary-Output-P"+std::to_string(rank)+"-0");
        if((rank==1&&(!fs::exists(output)||fs::file_size(output)!=8))
            ||(rank==0&&fs::exists(output)&&fs::file_size(output)!=0))
            throw std::runtime_error("readout disclosure/commit shape mismatch");
    }
    std::cout<<"{\"event\":\"PRIVACY_VM_DONE\",\"role\":"<<rank<<",\"vm_pid\":"<<child
        <<",\"peak_vm_rss_bytes\":"<<uint64_t(usage.ru_maxrss)*1024<<",\"VM_sha256\":\""<<vmhash
        <<"\",\"program_sha256\":\""<<programhash<<"\",\"shared_library_sha256\":\""<<libraryhash<<"\",\"material_acks\":[";
    bool first=true;for(auto& c:channels){if(!first)std::cout<<",";first=false;
        std::cout<<c.ack->completed(c.physical,128,rank==0?"cloud":"edge");}
    std::cout<<"],\"actual_logical_records\":{";first=true;
    for(auto& item:actual){if(!first)std::cout<<",";first=false;std::cout<<"\""<<item.first<<"\":"<<item.second;}
    std::cout<<"},\"actual_native_fifo_read_bytes\":{";first=true;
    for(auto& c:channels){if(!first)std::cout<<",";first=false;std::cout<<"\""<<c.key<<"\":"<<c.vm_read_bytes;}
    std::cout<<"},\"discarded_padding_bytes\":{";first=true;
    for(auto& c:channels){if(!first)std::cout<<",";first=false;std::cout<<"\""<<c.key<<"\":"<<c.discarded_bytes;}
    std::cout<<"}}"<<std::endl;return 0;
}catch(const std::exception& error){std::cerr<<"PRIVACY_VM_FAIL "<<error.what()<<std::endl;return 1;}}
