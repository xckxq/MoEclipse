#pragma once
#include <openssl/hmac.h>
#include <unistd.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <vector>
#include <stdexcept>
#include <cstdio>

namespace privacy {
struct KernelAck {
    std::vector<std::string> values;
    std::vector<unsigned char> key;
    std::string retired;
    explicit KernelAck(const std::string& path){
        retired=path+".claimed."+std::to_string(getpid());
        if(std::rename(path.c_str(),retired.c_str())!=0)
            throw std::runtime_error("missing/already used native dispatch authorization");
        std::ifstream input(retired);std::string kind,hex,line;
        std::getline(input,kind);std::getline(input,hex);
        if(kind!="PRIME_KERNEL_MATERIAL_ACK_V1"||hex.size()!=64)throw std::runtime_error("invalid kernel ACK context");
        for(size_t i=0;i<hex.size();i+=2)key.push_back(std::stoul(hex.substr(i,2),nullptr,16));
        while(std::getline(input,line))values.push_back(line);
        if(values.size()!=13)throw std::runtime_error("kernel ACK context fields");
    }
    KernelAck(const KernelAck&)=delete;
    ~KernelAck(){if(!retired.empty())std::remove(retired.c_str());}
    void validate_scope(uint64_t actual_records,int actual_word_bits,const std::string& actual_role){
        if(std::stoull(values[9])!=actual_records||std::stoi(values[10])!=actual_word_bits||values[3]!=actual_role
            ||std::stoull(values[8])<std::stoull(values[7])
            ||std::stoull(values[8])-std::stoull(values[7])!=actual_records)
            throw std::runtime_error("actual kernel consumption does not match grant");
    }
    std::string completed(uint64_t actual_records,int actual_word_bits,const std::string& actual_role){
        validate_scope(actual_records,actual_word_bits,actual_role);
        values[11]=std::to_string(getpid());
        std::string canonical;
        for(size_t i=0;i<values.size();++i)canonical+=values[i]+(i+1==values.size()?"\n":"\t");
        unsigned char digest[EVP_MAX_MD_SIZE];unsigned length=0;
        HMAC(EVP_sha256(),key.data(),int(key.size()),(const unsigned char*)canonical.data(),canonical.size(),digest,&length);
        std::ostringstream mac;for(unsigned i=0;i<length;++i)mac<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(digest[i]);
        const char* fields[]={"request_id","layer","operation_id","role","material_id","generation_id","claim_id",
            "start","end","consumed_records","consumer_word_bits","pid","kernel_sha256"};
        std::ostringstream out;out<<"{\"kind\":\"PRIME_KERNEL_MATERIAL_ACK_V1\"";
        for(int i=0;i<13;++i){
            // Context identifiers are constrained by the host to ASCII without quotes.
            if(values[i].find_first_of("\"\\\r\n\t")!=std::string::npos)throw std::runtime_error("unsafe ACK identity");
            out<<",\""<<fields[i]<<"\":";
            if(i==1||i==7||i==8||i==9||i==10||i==11)out<<values[i];else out<<"\""<<values[i]<<"\"";
        }
        out<<",\"mac\":\""<<mac.str()<<"\"}";return out.str();
    }
};
}
