#pragma once

// Query the local WDDM budget of this process, on the CUDA device's own
// adapter and node. No CUDA or D3D context is created by the DXGI query.
#include <cstddef>
#include <cstring>
#include <optional>
#include <cuda_runtime.h>
#ifdef _WIN32
#include <dxgi1_4.h>
#endif

namespace strata::runtime {
class Qwen4LocalBudget {
#ifdef _WIN32
    HMODULE lib_ = nullptr;
    HMODULE nvml_ = nullptr;
    struct Device;
    struct NvMemory { unsigned long long total, free, used; };
    Device* gpu_ = nullptr;
    using Display = int(*)(Device*, unsigned*);
    Display active_ = nullptr, attached_ = nullptr;
    int (*memory_)(Device*, NvMemory*) = nullptr;
    int (*shutdown_)() = nullptr;
    IDXGIAdapter3* adapter_ = nullptr;
    UINT node_ = 0;
#endif
public:
    struct Sample { size_t budget, used; };

    Qwen4LocalBudget() = default;
    Qwen4LocalBudget(const Qwen4LocalBudget&) = delete;
    Qwen4LocalBudget& operator=(const Qwen4LocalBudget&) = delete;
    ~Qwen4LocalBudget() {
#ifdef _WIN32
        if (adapter_) adapter_->Release();
        if (lib_) FreeLibrary(lib_);
        if (shutdown_) shutdown_();
        if (nvml_) FreeLibrary(nvml_);
#endif
    }
    void init() {
#ifdef _WIN32
        int device = 0;
        cudaDeviceProp prop{};
        if (lib_) return;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        if (prop.tccDriver || !prop.luidDeviceNodeMask) return;
        LUID luid{};
        static_assert(sizeof(luid) == sizeof(prop.luid));
        std::memcpy(&luid, prop.luid, sizeof(luid));
        for (unsigned mask = prop.luidDeviceNodeMask; !(mask & 1); mask >>= 1) ++node_;
        lib_ = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!lib_) return;
        const auto create = reinterpret_cast<decltype(&CreateDXGIFactory1)>(
            GetProcAddress(lib_, "CreateDXGIFactory1"));
        IDXGIFactory4* factory = nullptr;
        if (!create || FAILED(create(IID_PPV_ARGS(&factory)))) return;
        if (FAILED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter_)))) adapter_ = nullptr;
        factory->Release();
        if (!adapter_) return;
        // Match by PCI bus, never by the Windows/NVML device index. An iGPU
        // can drive the desktop while the CUDA device has no display at all.
        char bus[32]{};
        if (cudaDeviceGetPCIBusId(bus, sizeof(bus), device) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        nvml_ = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!nvml_) return;
        const auto init = reinterpret_cast<int(*)()>(GetProcAddress(nvml_, "nvmlInit_v2"));
        const auto stop = reinterpret_cast<int(*)()>(GetProcAddress(nvml_, "nvmlShutdown"));
        const auto find = reinterpret_cast<int(*)(const char*, Device**)>(
            GetProcAddress(nvml_, "nvmlDeviceGetHandleByPciBusId_v2"));
        if (!init || !stop || !find || init() != 0) return;
        shutdown_ = stop;
        if (find(bus, &gpu_) != 0) { gpu_ = nullptr; return; }
        memory_ = reinterpret_cast<decltype(memory_)>(GetProcAddress(nvml_, "nvmlDeviceGetMemoryInfo"));
        active_ = reinterpret_cast<Display>(GetProcAddress(nvml_, "nvmlDeviceGetDisplayActive"));
        attached_ = reinterpret_cast<Display>(GetProcAddress(nvml_, "nvmlDeviceGetDisplayMode"));
#endif
    }
    struct Physical { size_t free; bool disconnected; };
    std::optional<Physical> physical() const {
#ifdef _WIN32
        NvMemory mem{};
        if (gpu_ && memory_ && memory_(gpu_, &mem)==0 && mem.total && mem.free<=mem.total) {
            unsigned active=1, attached=1;
            const bool idle=active_ && attached_ && active_(gpu_, &active)==0 &&
                attached_(gpu_, &attached)==0 && !active && !attached;
            return Physical{size_t(mem.free), idle};
        }
#endif
        return std::nullopt;
    }
    std::optional<Sample> read(bool nonlocal=false) const {
#ifdef _WIN32
        DXGI_QUERY_VIDEO_MEMORY_INFO mem{};
        if (adapter_ && SUCCEEDED(adapter_->QueryVideoMemoryInfo(node_, nonlocal ? DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL : DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mem))
                     && mem.Budget)
            return Sample{size_t(mem.Budget), size_t(mem.CurrentUsage)};
#else
        (void)nonlocal;
#endif
        return std::nullopt;
    }
};
} // namespace strata::runtime
