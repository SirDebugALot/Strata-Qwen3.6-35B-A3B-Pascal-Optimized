// Included inside strata::kernels by both the standalone kernel target
// and the unified sg_native implementation. Link only one native MMVQ.
__global__ void q5_head_reduce(const RankedToken* parts,int n,RankedToken* out) {
    __shared__ RankedToken best[256];
    const int t=threadIdx.x;
    RankedToken a{0x7fffffff,-CUDART_INF_F};
    bool invalid=false;
    for(int i=t;i<n;i+=256) {
        const auto b=parts[i];
        invalid|=!isfinite(b.logit);
        if(b.logit>a.logit || (b.logit==a.logit && b.id<a.id)) a=b;
    }
    best[t]=a;
    const int bad=__syncthreads_or(invalid);
    for(int nleft=128;nleft>0;nleft>>=1) {
        if(t<nleft) {
            const auto b=best[t+nleft];
            if(b.logit>a.logit || (b.logit==a.logit && b.id<a.id)) a=b;
            best[t]=a;
        }
        __syncthreads();
    }
    if(!t) { out[0]=a; out[1]={bad,0.f}; }
}
void native_q5_head_argmax(const void* weights,const void* activation,float* scratch,
                           RankedToken* out,int rows,void* stream) {
    validate_pointer(weights);
    validate_pointer(activation);
    validate_pointer(scratch);
    validate_pointer(out);
    validate_stream(stream);
    if(rows<=0 || rows%WARPS) throw std::invalid_argument("bad Q5_K head rows");
    const auto s=static_cast<cudaStream_t>(stream);
    const int n=rows/WARPS;
    native_q5_k_mmvq_kernel<true,true><<<n,dim3(WARP,WARPS),0,s>>>(
        static_cast<const Q5KBlock*>(weights),static_cast<const Q81Block*>(activation),scratch,2048,rows);
    launch_check();
    q5_head_reduce<<<1,256,0,s>>>(reinterpret_cast<RankedToken*>(scratch),n,out);
    launch_check();
}
