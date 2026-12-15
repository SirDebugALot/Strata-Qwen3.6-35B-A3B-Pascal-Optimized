#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::runtime {

// Native Qwen4 trunk counts, little-endian as on the supported x86-64 hosts.
// This is deliberately distinct from the Qwen3.6 and Flash Next formats.
struct Qwen4ExpertProfile {
    static constexpr uint32_t layers=40, experts=256, topk=8;
    static constexpr uint32_t magic=0x50453451; // Q4EP
    uint32_t rows=0;
    std::array<uint32_t,layers*experts> counts{};

    void record(int layer,const std::array<int32_t,topk>& ids) {
        if(layer==0) {
            if(rows==std::numeric_limits<uint32_t>::max()) throw std::overflow_error("Qwen4 profile too long");
            ++rows;
        }
        for(auto id:ids) {
            if(unsigned(id)>=experts) throw std::runtime_error("Qwen4 profile router ID out of range");
            ++counts[layer*experts+id];
        }
    }
    void validate() const {
        if(!rows) throw std::runtime_error("No committed Qwen4 decode rows to profile");
        for(size_t l=0;l<layers;++l) {
            uint64_t total=0;
            for(size_t e=0;e<experts;++e) {
                const auto n=counts[l*experts+e];
                if(n>rows) throw std::runtime_error("Invalid Qwen4 expert count");
                total+=n;
            }
            if(total!=uint64_t(rows)*topk) throw std::runtime_error("Incomplete Qwen4 layer profile");
        }
    }
    void read(std::istream& in) {
        std::array<uint32_t,5> header{};
        if(!in.read(reinterpret_cast<char*>(header.data()),sizeof(header)) ||
           header[0]!=magic || header[1]!=1 || header[2]!=layers || header[3]!=experts ||
           !in.read(reinterpret_cast<char*>(counts.data()),sizeof(counts)) || in.peek()!=EOF)
            throw std::runtime_error("Expected a native Qwen4 Q4EP v1 expert profile (40 x 256)");
        rows=header[4];
        validate();
    }
    void save_new(const std::string& path) const {
        validate();
        // The setup launcher passes a fresh path, validates it after QUIT and
        // publishes it atomically. Never truncate a model or an existing seed.
        auto* f=std::fopen(path.c_str(),"wbx");
        if(!f) throw std::runtime_error("Cannot create new Qwen4 profile at "+path);
        const uint32_t header[]={magic,1,layers,experts,rows};
        const bool ok=std::fwrite(header,sizeof(header),1,f)==1 &&
                      std::fwrite(counts.data(),sizeof(counts),1,f)==1;
        if(std::fclose(f)!=0 || !ok) throw std::runtime_error("Cannot finish Qwen4 expert profile");
    }
    std::vector<int> ranked(const std::array<size_t,layers>& strides) const {
        std::vector<int> keys;
        for(int key=0;key<int(counts.size());++key)
            if(counts[key]>=2 && strides[key/experts]) keys.push_back(key);
        std::sort(keys.begin(),keys.end(),[&](int a,int b) {
            const auto left=uint64_t(counts[a])*strides[b/experts];
            const auto right=uint64_t(counts[b])*strides[a/experts];
            return left==right?a<b:left>right;
        });
        return keys;
    }
};

} // namespace strata::runtime
