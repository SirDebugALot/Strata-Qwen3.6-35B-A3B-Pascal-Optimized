// Throughput probes for native Pascal inference. Compile with nvcc -O3 -arch=sm_61.
// Counts are per kernel. These rates are workload references, not model speeds.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

#define CHECK(op) do { auto e=(op); if(e!=cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#op,cudaGetErrorString(e)); std::exit(1); } } while(0)
constexpr int threads=256, blocks=384, iterations=1024, chains=8, repeat=12;
constexpr int width=16*1024*1024;
__global__ void stream_read(const uint4* __restrict__ w, uint4* out) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    uint4 v={};
    #pragma unroll 4
    for(int i=t;i<width;i+=threads*blocks) {
        uint4 a=w[i];
        v.x+=a.x; v.y+=a.y; v.z+=a.z; v.w+=a.w;
    }
    out[t]=v;
}
template<bool integer>
__global__ void math_probe(unsigned* out,unsigned x,unsigned y,float f,float g) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned s[chains];
    float b[chains];
    #pragma unroll
    for(int j=0;j<chains;++j) { s[j]=t+j; b[j]=float(t+j); }
    #pragma unroll 16
    for(int i=0;i<iterations;++i) {
        #pragma unroll
        for(int j=0;j<chains;++j) {
            if(integer) s[j]=__dp4a(x,y,s[j]);
            else b[j]=__fmaf_rn(f,b[j],g);
        }
    }
    #pragma unroll
    for(int j=0;j<chains;++j) out[t+j*threads*blocks]=integer?s[j]:__float_as_uint(b[j]);
}

template<class Fn>
double rate(const char* name,double volume,Fn launch) {
    cudaEvent_t start,stop;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    launch(); CHECK(cudaGetLastError());
    float times[5];
    for(float& t:times) {
        CHECK(cudaEventRecord(start));
        for(int j=0;j<repeat;++j) launch();
        CHECK(cudaEventRecord(stop)); CHECK(cudaEventSynchronize(stop));
        CHECK(cudaEventElapsedTime(&t,start,stop));
    }
    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
    std::sort(times,times+5);
    const double r=volume*repeat*1000/times[2];
    std::printf("%s %.3f\n",name,r);
    return r;
}
int main() {
    cudaDeviceProp p{};
    CHECK(cudaGetDeviceProperties(&p,0));
    std::printf("%s sm%d%d, %d SMs, %d kHz memory, %d-bit bus\n",p.name,p.major,p.minor,
                p.multiProcessorCount,p.memoryClockRate,p.memoryBusWidth);
    uint4 *w=nullptr;
    unsigned *out=nullptr;
    CHECK(cudaMalloc(&w,width*sizeof(*w))); CHECK(cudaMemset(w,1,width*sizeof(*w)));
    CHECK(cudaMalloc(&out,threads*blocks*chains*sizeof(*out)));
    constexpr double work=double(threads)*blocks*iterations*chains/1e12;
    rate("read GiB/s",width*sizeof(*w)/1073741824.,[&]{stream_read<<<blocks,threads>>>(w,(uint4*)out);});
    rate("float FMA TFLOP/s",2*work,[&]{math_probe<false><<<blocks,threads>>>(out,0,0,1.000001f,.75f);});
    rate("uint8 DP4A TOP/s",8*work,[&]{math_probe<true><<<blocks,threads>>>(out,0x02020202u,0x03030303u,0,0);});
    unsigned v;
    CHECK(cudaMemcpy(&v,out+threads*blocks+2,sizeof(v),cudaMemcpyDeviceToHost));
    CHECK(cudaFree(w)); CHECK(cudaFree(out));
    return v==3+iterations*24?0:2;
}