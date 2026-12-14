#include "strata/runtime/qwen4_ple.hpp"
#include "strata/runtime/cpu_executor.hpp"
#include <array>
#include <chrono>
#include <cstdlib>
#include <random>
#include <vector>
#include <cmath>
#include <iostream>
#include <stdexcept>

// Each round starts with a different token stream so the first reader does
// not automatically warm the next timed arm. The OS page cache is untouched.
static void benchmark_gather(const strata::runtime::Qwen4Ple& ple) {
    using Clock=std::chrono::steady_clock;
    constexpr int n=256;
    strata::runtime::CpuExecutor pool(12,true,0);
    std::mt19937 rng(61300);
    std::vector<float> rows(n*2048),check(n*2048);
    std::array<int32_t,n+2> tokens;
    for(int run=0;run<8;++run) {
        for(auto& t:tokens) t=int32_t(rng()%248000);
        const bool parallel=run%4==1 || run%4==2;
        auto gather=[&](bool multi, float* out) {
            auto row=[&](int t) {
                const auto ids=ple.rows(tokens[t+2],{tokens[t],tokens[t+1]});
                ple.gather(ids,out+size_t(t)*2048);
            };
            const auto start=Clock::now();
            if(multi) pool.run(n,row);
            else for(int t=0;t<n;++t) row(t);
            return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        };
        const auto first=gather(parallel,rows.data());
        gather(!parallel,check.data());
        if(rows!=check) throw std::runtime_error("parallel PLE rows changed");
        const auto warm=gather(parallel,rows.data());
        std::cout<<"PLE gather rows="<<n<<" workers="<<(parallel?12:1)
                 <<" first_ms="<<first<<" warm_ms="<<warm<<std::endl;
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("expected a Qwen4 GGUF shard path");
        const auto model = strata::GgufModel::open(argv[1]);
        const strata::runtime::Qwen4Ple ple(model);
        const std::array<uint32_t, 16> expected{
            9979331,16832065,25619094,39726669,43848883,58752464,67418930,76488314,
            86107975,94965457,101550783,110417169,122242481,137029691,144389183,157744327};
        const auto ids = ple.rows(77, {101,202});
        if (ids != expected) throw std::runtime_error("PLE hash differs from the independent GGUF metadata calculation");
        if (ple.rows(42, {-1,-1}) != ple.rows(42, {101,248044}))
            throw std::runtime_error("PLE EOS did not cut older history");
        std::array<float, 2048> output{};
        ple.gather(ids, output.data());
        size_t shard = 0;
        const auto* tensor = model.find("per_layer_token_embd.weight", &shard);
        const auto* data = model.shard(shard).tensor_data(*tensor);
        // Independently inspect actual source bytes and the GGML IQ4_NL codebook.
        constexpr int codebook[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        for (size_t h = 0; h < 16; ++h) for (size_t b = 0; b < 4; ++b) {
            const auto* block = data + uint64_t(ids[h]) * 72 + b * 18;
            const float scale = strata::fp16_to_fp32(uint16_t(block[0]) | (uint16_t(block[1]) << 8));
            for (size_t j = 0; j < 32; ++j) {
                const uint8_t q = block[2 + j % 16];
                const float want = scale * codebook[j < 16 ? q & 15 : q >> 4];
                if (!std::isfinite(want) || output[h * 128 + b * 32 + j] != want)
                    throw std::runtime_error("PLE gathered values disagree with GGUF bytes");
            }
        }
        if(std::getenv("STRATA_QWEN4_PLE_GATHER_BENCH")) benchmark_gather(ple);
        auto invalid = ids; invalid[0] = static_cast<uint32_t>(ple.table_rows());
        bool rejected = false;
        try { ple.gather(invalid, output.data()); } catch (const std::out_of_range&) { rejected = true; }
        if (!rejected) throw std::runtime_error("PLE accepted an invalid row");
        std::cout << "PASS: actual Qwen4 PLE hash, EOS reset, 16 mapped IQ4_NL rows, bounds\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
