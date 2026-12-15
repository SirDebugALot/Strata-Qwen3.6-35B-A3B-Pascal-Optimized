#pragma once
#include <algorithm>
#include <charconv>
#include <cstddef>
#include <string_view>

namespace strata::runtime {
// The transfer budget only governs optional decode-cache traffic. It never
// changes model weights, mandatory transfers, KV placement, or the VRAM cap.
struct Qwen4PcieBudget {
    int mbps=0;
    size_t credit=0;
    static constexpr size_t mib=1024*1024;
    static int parse(std::string_view value) {
        int rate=0;
        if(value.empty()) return 0;
        const auto r=std::from_chars(value.data(),value.data()+value.size(),rate);
        return r.ec==std::errc{} && r.ptr==value.data()+value.size() &&
               rate>0 && rate<=1000000 ? rate : 0;
    }
    bool paced() const { return mbps>0 && mbps<1600; }
    void refill(double elapsed_ms,int remaining) {
        // No credit for idle time, long prefill or a paused client. Hold at
        // most a few experts' worth of DMA, with a smaller tail allowance.
        if(remaining<=8) { credit=0; return; }
        const double share=remaining<=64 ? 0.10 : remaining<=256 ? 0.20 : 0.30;
        const size_t earned=size_t(std::clamp(elapsed_ms,0.0,160.0)*mbps*1000.0*share);
        const size_t burst=std::clamp(size_t(mbps)*24000,4*mib,16*mib);
        credit=std::min(credit+earned,burst);
    }
    // Allow for partial cache slabs and later prompt scratch. Never shrink a
    // prompt tile to obtain room for prefill-to-decode reuse.
    static int carry_per_layer(size_t room,size_t row_bytes) {
        if(!row_bytes || room<=64*mib) return 0;
        return int(std::min(size_t(16),(room-64*mib)/row_bytes));
    }
};
}
