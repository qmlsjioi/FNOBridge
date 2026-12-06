// Same complex input/shared weights/64x64 support for all backends.
// TurboFNO kernels are included unchanged. Their forward-forward public
// result is reflected and normalized to the standard C2C FFT/GEMM/IFFT contract.
#include <cuda_runtime.h>
// Original TurboFFT arithmetic macros. Include before cuFFT so the legacy
// CUDA-samples helper does not parse an unused CUDA-12-only error printer.
#include "utils.cuh"
#include <cufft.h>
#include <cublas_v2.h>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include "TurboFNO.h"
#include "fused_fft_cgemm_ifft_trunc_2D_7.cuh"
#include "fused_fft_cgemm_ifft_trunc_2D_8.cuh"
#ifdef C2C_REPAIR_512
// 512-point generated helpers need 64 threads/channel. The 256-thread
// fused block can handle only four channels per K tile, not eight.
// Optional, separately reported correctness repair; never silently enabled.
#undef THREADBLOCK_K
#define THREADBLOCK_K 4
#endif
#include "fused_fft_cgemm_ifft_trunc_2D_9.cuh"
#ifdef C2C_REPAIR_512
#undef THREADBLOCK_K
#define THREADBLOCK_K 8
#endif
#include "fft_radix_2_logN_7_upload_0_stride.cuh"
#include "fft_radix_2_logN_8_upload_0_stride.cuh"
#include "fft_radix_2_logN_9_upload_0_stride.cuh"
#include "ifft_radix_2_logN_7_upload_0_stride.cuh"
#include "ifft_radix_2_logN_8_upload_0_stride.cuh"
#include "ifft_radix_2_logN_9_upload_0_stride.cuh"

#define CK(x) do {int e=(int)(x); if(e) throw std::runtime_error(std::string(#x)+":"+std::to_string(e));}while(0)
using Z=float2;
static thread_local std::string error;

// op 0: full spectrum -> packed [C,B,64,64].
// op 1: width FFT -> contiguous [C,B,64,H] height transforms.
// op 2: height FFT [C,B,64,H] -> packed [C,B,64,64].
// op 3: packed -> zero-filled full spectrum.
// op 4: packed -> zero-filled [C,B,64,H].
// op 5: pruned height inverse -> zero-filled width inverse input.
__global__ void layout(const Z* a,Z* d,long count,int H,int W,int op){
 long q=(long)blockIdx.x*blockDim.x+threadIdx.x;if(q>=count)return;
 long src=0;bool valid=true;
 if(op==0){long t=q/4096;int h=q/64%64,w=q%64;src=t*H*W+h*W+w;}
 if(op==1){long t=q/(64*H);int w=q/H%64,h=q%H;src=t*H*W+h*W+w;}
 if(op==2){long t=q/4096;int h=q/64%64,w=q%64;src=t*64*H+w*H+h;}
 if(op==3){long t=q/(H*W);int h=q/W%H,w=q%W;valid=h<64&&w<64;src=t*4096+h*64+w;}
 if(op==4){long t=q/(64*H);int w=q/H%64,h=q%H;valid=h<64;src=t*4096+h*64+w;}
 if(op==5){long t=q/(H*W);int h=q/W%H,w=q%W;valid=w<64;src=t*64*H+w*H+h;}
 d[q]=valid?a[src]:make_float2(0,0);
}
__global__ void finish(const Z* a,Z* d,long count,int H,int W,bool reflect){
 long q=(long)blockIdx.x*blockDim.x+threadIdx.x;if(q>=count)return;
 long src=q;
 if(reflect){long t=q/(H*W);int h=q/W%H,w=q%W;src=t*H*W+((H-h)%H)*W+(W-w)%W;}
 Z v=a[src];float s=1.f/(H*W);d[q]=make_float2(v.x*s,v.y*s);
}
struct Context{
 int B,H,W,C,N;long ni,no;Z *f,*g,*t,*u,*px,*py,*a,*b;
 cufftHandle width_f=0,width_i=0,height_f=0,height_i=0;
 cublasHandle_t blas=nullptr;
 std::vector<Z*> allocations;
 size_t work_bytes=0;
 void* fft_work=nullptr;
 Z* alloc(long n){Z* p;CK(cudaMalloc(&p,n*sizeof(Z)));allocations.push_back(p);CK(cudaMemset(p,0,n*sizeof(Z)));return p;}
 void plan(cufftHandle& p,int len,int batch){
  size_t size=0;
  CK(cufftCreate(&p));
  CK(cufftSetAutoAllocation(p,0));
  CK(cufftMakePlan1d(p,len,CUFFT_C2C,batch,&size));
  work_bytes=std::max(work_bytes,size);
 }
 Context(int batch,int side,int cin,int cout):B(batch),H(side),W(side),C(cin),N(cout){
  try {
  if((H!=128&&H!=256&&H!=512)||C%8||N%64)throw std::runtime_error("unsupported configuration");
  ni=(long)C*B*H*W;no=(long)N*B*H*W;
  // Forward FFT scratch is dead before either arm's final inverse FFT.
  f=alloc(std::max(ni,no));t=f;g=alloc(no);
  px=alloc((long)C*B*4096);py=alloc((long)N*B*4096);
  // The upstream fused kernel's beta=0 operand is an unused packed C matrix.
  u=py;
  // FNOBridge's forward and inverse height transforms are sequential.
  a=alloc((long)std::max(C,N)*B*64*H);b=a;
  plan(width_f,W,C*B*H);plan(width_i,W,N*B*H);
  plan(height_f,H,C*B*64);plan(height_i,H,N*B*64);
  if(work_bytes){
   CK(cudaMalloc(&fft_work,work_bytes));
   for(auto p:{width_f,width_i,height_f,height_i})CK(cufftSetWorkArea(p,fft_work));
  }
  CK(cublasCreate(&blas));CK(cublasSetMathMode(blas,CUBLAS_DEFAULT_MATH));
  } catch(...) {release();throw;}
 }
 void release(){
  for(auto p:{width_f,width_i,height_f,height_i})if(p)cufftDestroy(p);
  if(blas)cublasDestroy(blas);
  if(fft_work)cudaFree(fft_work);
  for(auto p:allocations)cudaFree(p);
 }
 ~Context(){release();}
 void run(int backend,Z* x,Z* w,Z* out,cudaStream_t s){
  if(backend!=0&&backend!=2)throw std::runtime_error("expected 0 (public TurboFNO) or 2 (FNOBridge pruned)");
  for(auto p:{width_f,width_i,height_f,height_i})CK(cufftSetStream(p,s));CK(cublasSetStream(blas,s));
  auto move=[&](const Z* src,Z* dst,long count,int op){layout<<<(count+255)/256,256,0,s>>>(src,dst,count,H,W,op);};
  Z alpha=make_float2(1,-1),zero=make_float2(0,0);
  if(backend==0){
   int idx=(int)log2(H)-7,threads[3]={8,16,8};
   auto forward=idx==0?fft_7_stride:idx==1?fft_8_stride:fft_9_stride;
   auto inverse=idx==0?ifft_7_stride:idx==1?ifft_8_stride:ifft_9_stride;
   auto fused=idx==0?fused_fft_cgemm_ifft_7:idx==1?fused_fft_cgemm_ifft_8:fused_fft_cgemm_ifft_9;
   // Generated kernels internally loop over remaining batches and ignore y.
   auto grid=[&](int channels){long blocks=((long)W*channels*B+3)/4;return dim3(blocks>65536?65536:blocks);};
   int nt=H/threads[idx]*4,sm=sizeof(Z)*H*4;
   forward<<<grid(C),nt,sm,s>>>(x,f,4,W,W*C*B,64);
   int tile_k=8;
#ifdef C2C_REPAIR_512
   if(H==512)tile_k=4;
#endif
   fused<<<dim3(B*64,N/64),256,sizeof(Z)*(128+W)*tile_k,s>>>(B*4096,N,C,f,w,u,g,alpha,zero);
   // Upstream default final kernel, retained verbatim, verified against fft2.
   inverse<<<grid(N),nt,sm,s>>>(g,t,4,W,W*N*B,64);
   finish<<<(no+255)/256,256,0,s>>>(t,out,no,H,W,true);
  }else{
   CK(cufftExecC2C(width_f,x,f,CUFFT_FORWARD));move(f,a,(long)C*B*64*H,1);CK(cufftExecC2C(height_f,a,a,CUFFT_FORWARD));move(a,px,(long)C*B*4096,2);
   CK(cublasCgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,B*4096,N,C,&alpha,px,B*4096,w,C,&zero,py,B*4096));
   move(py,b,(long)N*B*64*H,4);CK(cufftExecC2C(height_i,b,b,CUFFT_INVERSE));move(b,g,no,5);CK(cufftExecC2C(width_i,g,t,CUFFT_INVERSE));
   finish<<<(no+255)/256,256,0,s>>>(t,out,no,H,W,false);
  }
  CK(cudaGetLastError());
 }
};
extern "C" const char* last_error(){return error.c_str();}
extern "C" void* create(int B,int H,int C,int N){try{return new Context(B,H,C,N);}catch(std::exception& e){error=e.what();return nullptr;}}
extern "C" int run(void* p,int backend,void* x,void* w,void* y,void* stream){try{((Context*)p)->run(backend,(Z*)x,(Z*)w,(Z*)y,(cudaStream_t)stream);return 0;}catch(std::exception& e){error=e.what();return -1;}}
extern "C" void destroy(void* p){delete (Context*)p;}
