#pragma once

#include "strata/core/qsa_elastic.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace strata::runtime {

// Only a fresh conversation may discard a complete set of layer pools.
// Retain one growth step if the next few decode tokens would cross a
// boundary, so repeated short requests do not resize twice per turn.
inline int qwen4_fresh_kv_target(int needed,int current,int step) noexcept {
    if(step<=0 || needed<=0 || needed>=current) return current;
    const auto rounded=((int64_t(needed)+step-1)/step)*step;
    const int headroom=(std::min)(256,step/4);
    return static_cast<int>(std::min<int64_t>(current,
        rounded+(rounded-needed<headroom ? step : 0)));
}

// Keep the ordinary QSA identity mapping. Decode reads selected cells directly
// from pinned RAM. During prefill all spilled layers share one caller-owned
// device pool. Submit stage, attention and commit on the same ordered stream.
class Qwen4HostKv {
    using State = core::QsaState;
    using Geometry = core::ModelGeometry;
    struct FreePinned {
        void operator()(void* p) const noexcept { cudaFreeHost(p); }
    };
    struct Layer {
        std::unique_ptr<void,FreePinned> host;
        void* device = nullptr;
        const int32_t* table = nullptr;
    };
    std::array<Layer,10> layers_{};
    size_t bytes_ = 0;

    static void check(cudaError_t e) {
        if(e!=cudaSuccess)
            throw std::runtime_error(std::string("Qwen4 mapped INT8 KV: ")+cudaGetErrorString(e));
    }

    void transfer(size_t i,const Geometry& g,const State& staged,int64_t first,int64_t count,
                  cudaMemcpyKind kind,cudaStream_t stream) const {
        if(!has(i) || staged.page_table!=layers_[i].table || staged.k_q==layers_[i].device ||
           first<0 || first>staged.max_cells || count<0 || count>staged.max_cells-first ||
           staged.n_slots!=staged.n_pages || core::qsa_elastic_pool_bytes(g,staged.max_cells)!=bytes_)
            throw std::logic_error("Invalid Qwen4 staged KV range or layer");
        if(!count) return;
        // The CUDA mapping can differ from the CPU address. Derive all four
        // host views with the same alignment rules as the device allocator.
        auto host=staged;
        if(!core::qsa_elastic_bind(g,host,layers_[i].host.get(),staged.max_cells))
            throw std::logic_error("Qwen4 KV host view bind failed");
        const size_t page=core::qsa_elastic_page_cells(g), heads=g.n_head_kv;
        const size_t codes=g.head_dim, scales=codes/kernels::KV_Q8_GROUP*sizeof(uint16_t);
        auto span=[&](size_t row,size_t width,size_t height) {
            auto plane=[&](void* cpu,void* gpu,size_t stride) {
                auto* src=static_cast<uint8_t*>(cpu)+row*stride;
                auto* dst=static_cast<uint8_t*>(gpu)+row*stride;
                if(kind==cudaMemcpyDeviceToHost) std::swap(src,dst);
                if(height==1) check(cudaMemcpyAsync(dst,src,width*stride,kind,stream));
                else check(cudaMemcpy2DAsync(dst,page*stride,src,page*stride,width*stride,height,kind,stream));
            };
            plane(host.k_q,staged.k_q,codes);
            plane(host.v_q,staged.v_q,codes);
            plane(host.k_scale,staged.k_scale,scales);
            plane(host.v_scale,staged.v_scale,scales);
        };
        // [page][head][cell within page][channel]. A partial page needs
        // one strip per head, otherwise a write can corrupt its neighbours.
        size_t pos=static_cast<size_t>(first), left=static_cast<size_t>(count);
        while(left) {
            const size_t offset=pos%page;
            const size_t row=(pos/page)*heads*page;
            const bool partial=offset || left<page;
            const size_t n=partial ? (std::min)(left,page-offset) : left-left%page;
            if(partial) span(row+offset,n,heads);
            else span(row,n*heads,1);
            pos+=n;
            left-=n;
        }
    }

public:
    Qwen4HostKv() = default;
    Qwen4HostKv(const Qwen4HostKv&) = delete;
    Qwen4HostKv& operator=(const Qwen4HostKv&) = delete;

    bool has(size_t i) const noexcept { return i<layers_.size() && layers_[i].host!=nullptr; }
    size_t scratch_bytes() const noexcept { return bytes_; }

    // The owner releases the old pool only once the state points at a
    // fully populated host allocation. Page tables, positions and indexer
    // state stay on the GPU. Physical capacity can be below max_cells.
    void spill(size_t i,const Geometry& g,State& state,cudaStream_t stream,bool preserve=true) {
        const auto cells=state.max_cells;
        const size_t bytes=core::qsa_elastic_pool_bytes(g,cells);
        if(i>=layers_.size() || has(i) || !state.page_table || !bytes ||
           !state.k_q || !state.v_q || !state.k_scale || !state.v_scale ||
           state.n_slots<=0 || state.n_slots>state.n_pages || (bytes_ && bytes!=bytes_))
            throw std::logic_error("Invalid Qwen4 mapped KV configuration");
        Layer layer;
        void* p=nullptr;
        check(cudaHostAlloc(&p,bytes,cudaHostAllocMapped));
        layer.host.reset(p);
        check(cudaHostGetDevicePointer(&layer.device,p,0));
        auto host=state, mapped=state;
        if(!core::qsa_elastic_bind(g,host,p,cells) ||
           !core::qsa_elastic_bind(g,mapped,layer.device,cells))
            throw std::logic_error("Qwen4 mapped KV initialization failed");
        std::memset(p,0,bytes);
        const size_t codes=size_t(state.n_slots)*core::qsa_elastic_page_cells(g)*g.n_head_kv*g.head_dim;
        const size_t scales=codes/kernels::KV_Q8_GROUP*sizeof(uint16_t);
        check(cudaStreamSynchronize(stream));
        if(preserve) {
            check(cudaMemcpy(host.k_q,state.k_q,codes,cudaMemcpyDeviceToHost));
            check(cudaMemcpy(host.v_q,state.v_q,codes,cudaMemcpyDeviceToHost));
            check(cudaMemcpy(host.k_scale,state.k_scale,scales,cudaMemcpyDeviceToHost));
            check(cudaMemcpy(host.v_scale,state.v_scale,scales,cudaMemcpyDeviceToHost));
        }
        layer.table=state.page_table;
        layers_[i]=std::move(layer);
        state=mapped;
        bytes_=bytes;
    }

    State stage(size_t i,const Geometry& g,const State& original,void* scratch,int64_t prefix,
                cudaStream_t stream) const {
        auto staged=original;
        if(!has(i) || original.k_q!=layers_[i].device ||
           !core::qsa_elastic_bind(g,staged,scratch,original.max_cells))
            throw std::logic_error("Qwen4 KV staging bind failed");
        transfer(i,g,staged,0,prefix,cudaMemcpyHostToDevice,stream);
        return staged;
    }

    void commit(size_t i,const Geometry& g,const State& staged,int64_t first,int64_t count,
                cudaStream_t stream) const {
        transfer(i,g,staged,first,count,cudaMemcpyDeviceToHost,stream);
    }

    // After a reset, the owner may have replaced a mapped layer with an
    // empty device pool. Keep staging active until the last layer returns.
    void release_rebound(size_t i,const State& state) {
        if(!has(i) || state.page_table!=layers_[i].table || !state.k_q || state.k_q==layers_[i].device)
            throw std::logic_error("Qwen4 mapped KV still in use or mismatched layer");
        layers_[i]=Layer{};
        if(std::none_of(layers_.begin(),layers_.end(),[](const Layer& l){ return bool(l.host); }))
            bytes_=0;
    }

    // The executor drains all readers before releasing the associated states.
    void reset() noexcept {
        for(auto& layer:layers_) layer=Layer{};
        bytes_=0;
    }
};

} // namespace strata::runtime
