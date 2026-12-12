#include "elastic_kv.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::poly::ElasticKv;

namespace {
void need(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "elastic_kv_test: %s\n", what);
    std::exit(1);
}
void cuda_need(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "elastic_kv_test: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
}  // namespace

int main() {
    ElasticKv kv;
    // Deliberately unequal rows exercise independent segment rounding.  At a
    // 2 MiB granularity this maps only a small number of physical chunks.
    need(kv.create({1024, 1152, 32}, 25000, 6144, 2048), "create failed (CUDA VMM unavailable?)");
    void* const p0 = kv.pointer(0);
    void* const p1 = kv.pointer(1);
    void* const p2 = kv.pointer(2);
    need(p0 && p1 && p2 && p0 != p1 && p1 != p2, "bad stable array pointers");
    need(kv.mapped_rows() >= 6144 && kv.mapped_rows() < 25000, "bad initial physical row count");

    const uint32_t a = 0x1234abcdu, b = 0x55aa7711u, c = 0xc001d00du;
    cuda_need(cudaMemcpy(p0, &a, sizeof(a), cudaMemcpyHostToDevice), "write array 0");
    cuda_need(cudaMemcpy(p1, &b, sizeof(b), cudaMemcpyHostToDevice), "write array 1");
    cuda_need(cudaMemcpy(p2, &c, sizeof(c), cudaMemcpyHostToDevice), "write array 2");

    const uint64_t before = kv.mapped_bytes();
    need(kv.bytes_needed(9000) > 0, "growth need was not reported");
    need(kv.grow(9000), "first growth failed");
    need(kv.pointer(0) == p0 && kv.pointer(1) == p1 && kv.pointer(2) == p2, "growth moved a pointer");
    need(kv.mapped_rows() >= 9000 && kv.mapped_bytes() > before, "first growth did not add physical memory");
    need(kv.grow(25000), "maximum growth failed");
    need(kv.mapped_rows() == 25000 && kv.bytes_needed(25000) == 0, "maximum was not fully mapped");

    uint32_t got[3] = {};
    cuda_need(cudaMemcpy(&got[0], p0, sizeof(uint32_t), cudaMemcpyDeviceToHost), "read array 0");
    cuda_need(cudaMemcpy(&got[1], p1, sizeof(uint32_t), cudaMemcpyDeviceToHost), "read array 1");
    cuda_need(cudaMemcpy(&got[2], p2, sizeof(uint32_t), cudaMemcpyDeviceToHost), "read array 2");
    need(got[0] == a && got[1] == b && got[2] == c, "growth changed existing data");
    std::printf("elastic_kv_test: passed, %.1f / %.1f MiB mapped, stable pointers preserved\n",
                (double) kv.mapped_bytes() / (1u << 20), (double) kv.full_bytes() / (1u << 20));
    return 0;
}
