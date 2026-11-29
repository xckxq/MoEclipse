// Offline trusted dealer for this one public, local benchmark. Neither role reads
// the dealer's opposite-party output during the online protocol.
#include "weight_view.hpp"
#include <filesystem>
#include <iostream>
#include <memory>

using Ring = unsigned __int128;
using Words = std::vector<Ring>;
namespace fs = std::filesystem;

Words random_words(size_t n) {
    static std::ifstream entropy("/dev/urandom", std::ios::binary);
    Words result(n);
    if (!entropy.read(reinterpret_cast<char*>(result.data()), n * sizeof(Ring)))
        throw std::runtime_error("OS randomness unavailable");
    return result;
}

Words multiply(const int64_t* weights, size_t rows, const Words& x) {
    Words y(rows);
    for (size_t i=0;i<rows;++i) {
        const int64_t* row = weights + i*x.size();
        for (size_t j=0;j<x.size();++j) y[i] += Ring(row[j])*x[j];
    }
    return y;
}

void subtract(Words& x, const Words& y) {
    for (size_t i=0;i<x.size();++i) x[i]-=y[i];
}

void store(const fs::path& path, std::initializer_list<const Words*> blocks) {
    std::ofstream f(path,std::ios::binary);
    for (auto b : blocks) f.write(reinterpret_cast<const char*>(b->data()), b->size()*16);
    if (!f) throw std::runtime_error("Cannot write preprocessing record");
}

int main(int argc,char** argv) {
    try {
        if (argc!=2) throw std::runtime_error("Expected a layer directory");
        fs::path root=argv[1];
        std::ifstream tasks(root/"dealer.tsv");
        std::string key,w,a,b;
        size_t half,outputs,rows;
        size_t processed=0;
        std::unique_ptr<Mapping> weight;
        std::string last_weight;
        while (tasks>>key>>w>>a>>b>>half>>outputs>>rows) {
            if(w!=last_weight) {
                weight=std::make_unique<Mapping>(w,rows*2048);
                last_weight=w;
            }
            Words edge_mask=random_words(2048), cloud_pad=random_words(outputs);
            auto correction=multiply(weight->data()+half*1024*2048,outputs,edge_mask);
            subtract(correction,cloud_pad);
            auto c=root/"cloud"/key, e=root/"edge"/key;
            if (a=="-") {
                store(c,{&cloud_pad}); store(e,{&edge_mask,&correction});
            } else {
                Mapping A(a,8*2048,true), B(b,outputs*8,true);
                auto cloud_mask=random_words(2048), edge_tail=random_words(outputs);
                auto rank8=multiply(A.data(),8,cloud_mask);
                auto tail=multiply(B.data(),outputs,rank8);
                subtract(tail,edge_tail);
                store(c,{&cloud_mask,&cloud_pad,&tail});
                store(e,{&edge_mask,&correction,&edge_tail});
            }
            ++processed;
        }
        if (processed != 9+64*4) throw std::runtime_error("Incomplete full-expert layer");
        return 0;
    } catch (const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}
