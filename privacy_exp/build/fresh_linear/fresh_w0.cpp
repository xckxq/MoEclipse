// Share the established integer GEMM/transport helpers without changing APC.
#define main prime_apc_existing_main
#include "fresh_apc.cpp"
#undef main

int main(int argc,char** argv){try{
    require(argc==5,"role port own_catalog threads");
    int role=std::stoi(argv[1]);require(role==0||role==1,"role");
    omp_set_num_threads(std::stoi(argv[4]));
    struct FrontItem{std::unique_ptr<Mapping> w;std::vector<U> material;size_t columns;};
    std::map<std::string,FrontItem> items;std::ifstream catalog(argv[3]);
    std::string key,path;size_t columns;
    while(catalog>>key>>columns>>path){
        require(columns==64||columns==1024,"front output width");FrontItem item;
        item.columns=columns;
        if(!role){require(path!="-","Cloud requires W0");
            item.w=std::make_unique<Mapping>(path,(columns==64?64:D)*D);}
        else require(path=="-","Edge cannot hold W0");
        // Fresh masks are per row, loaded only with a new claim.
        items.emplace(key,std::move(item));
    }
    require(!items.empty(),"front catalog");int fd=connect_role(role,std::stoi(argv[2]));
    std::cout<<"READY "<<getpid()<<std::endl;
    uint64_t sequence=0;std::string op;std::set<std::string> used_claims;
    while(std::cin>>op){if(op=="FINISH")break;
        size_t rows,half;std::string input,output,grant;
        require(op=="W0"&&bool(std::cin>>key>>rows>>half>>input>>output>>grant),"front command");
        require(rows>0&&rows<=128&&half<2,"front shape");auto& item=items.at(key);
        privacy::KernelAck receipt(grant+"/material.ack");
        receipt.validate_scope(rows,128,role==0?"cloud":"edge");
        if(!used_claims.insert(receipt.values[6]).second)throw std::runtime_error("W0 material claim replay");
        size_t width=role?D+item.columns:item.columns;
        auto fresh=read<U>(grant+"/material.raw",rows*width);
        auto x=read<U>(input,rows*D);auto begin=Clock::now();std::vector<U> masked(rows*D),y(rows*item.columns);
        WireHeader own{0x5052494d45463031ULL,++sequence,hash_words(std::vector<uint64_t>(key.begin(),key.end())),
            0,half,rows,D,item.columns,0},peer{};
        if(role){
            for(size_t r=0;r<rows;++r)for(size_t j=0;j<D;++j)masked[r*D+j]=x[r*D+j]-fresh[r*width+j];
            send_all(fd,&own,sizeof own);send_all(fd,masked.data(),masked.size()*16);
            receive_all(fd,&peer,sizeof peer);
            for(size_t r=0;r<rows;++r)for(size_t j=0;j<item.columns;++j)y[r*item.columns+j]=fresh[r*width+D+j];
        }else{
            receive_all(fd,&peer,sizeof peer);receive_all(fd,masked.data(),masked.size()*16);
            send_all(fd,&own,sizeof own);
            for(size_t i=0;i<masked.size();++i)masked[i]+=x[i];
            y=gemm(masked,item.w->data()+half*1024*D,rows,D,item.columns,D,item.columns);
            for(size_t r=0;r<rows;++r)for(size_t j=0;j<item.columns;++j)y[r*item.columns+j]+=fresh[r*width+j];
        }
        require(std::memcmp(&own,&peer,sizeof own)==0,"front peer metadata");write(output,y);
        std::cout.precision(17);
        std::cout<<"{\"event\":\"FRONT_W0_BATCH_DONE\",\"role\":"<<role<<",\"pid\":"<<getpid()
            <<",\"sequence\":"<<sequence<<",\"projection\":\""<<key<<"\",\"rows\":"<<rows
            <<",\"half\":"<<half<<",\"sent_bytes\":"<<(sizeof own+(role?masked.size()*16:0))
            <<",\"material_ack\":"<<receipt.completed(rows,128,role==0?"cloud":"edge")<<",\"matrix_kernel_calls\":"<<(!role)<<",\"wall_seconds\":"<<seconds(begin)<<"}"<<std::endl;
    }
    close(fd);std::cout<<"FINISHED "<<sequence<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<"FRONT_W0_ERROR "<<e.what()<<std::endl;return 1;}}
