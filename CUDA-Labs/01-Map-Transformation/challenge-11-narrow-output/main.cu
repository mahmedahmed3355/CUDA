#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(1);}}while(0)
__global__ void k32(const float*x,float*y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=x[i]*1.75f-.125f;}
__global__ void k16(const float*x,__half*y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=__float2half_rn(x[i]*1.75f-.125f);}
__global__ void kbf(const float*x,__nv_bfloat16*y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=__float2bfloat16_rn(x[i]*1.75f-.125f);}
__global__ void k8(const float*x,signed char*y,int n,float s){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){float q=nearbyintf((x[i]*1.75f-.125f)*s);q=fminf(127.f,fmaxf(-127.f,q));y[i]=(signed char)q;}}
template<class F>float bench(F f){cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));f();CK(cudaDeviceSynchronize());CK(cudaEventRecord(a));for(int j=0;j<100;j++)f();CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));float ms;CK(cudaEventElapsedTime(&ms,a,b));cudaEventDestroy(a);cudaEventDestroy(b);return ms/100;}
void report(const char*n,float ms,size_t bytes,const std::vector<float>&out,const std::vector<float>&ref){double ma=0,mean=0;for(size_t i=0;i<out.size();i++){double e=std::fabs(double(out[i])-ref[i]);ma=std::max(ma,e);mean+=e;}std::printf("%s %.4f ms output %.2f MiB max_abs %.6g mean_abs %.6g\n",n,ms,bytes/1048576.0,ma,mean/out.size());}
int main(int ac,char**av){int n=ac>1?std::max(1,std::atoi(av[1])):(1<<20),blocks=(n+255)/256;std::vector<float>h(n),ref(n),out(n);float maxv=0;for(int i=0;i<n;i++){h[i]=(i%2001-1000)*.001f;ref[i]=h[i]*1.75f-.125f;maxv=std::max(maxv,std::fabs(ref[i]));}float*x,*d32;__half*d16;__nv_bfloat16*dbf;signed char*d8;CK(cudaMalloc(&x,n*4));CK(cudaMalloc(&d32,n*4));CK(cudaMalloc(&d16,n*2));CK(cudaMalloc(&dbf,n*2));CK(cudaMalloc(&d8,n));CK(cudaMemcpy(x,h.data(),n*4,cudaMemcpyHostToDevice));float scale=maxv>0?127.f/maxv:1.f;float ms=bench([&]{k32<<<blocks,256>>>(x,d32,n);});CK(cudaMemcpy(out.data(),d32,n*4,cudaMemcpyDeviceToHost));report("FP32",ms,n*4,out,ref);std::vector<__half>h16(n);ms=bench([&]{k16<<<blocks,256>>>(x,d16,n);});CK(cudaMemcpy(h16.data(),d16,n*2,cudaMemcpyDeviceToHost));for(int i=0;i<n;i++)out[i]=__half2float(h16[i]);report("FP16",ms,n*2,out,ref);std::vector<__nv_bfloat16>hbf(n);ms=bench([&]{kbf<<<blocks,256>>>(x,dbf,n);});CK(cudaMemcpy(hbf.data(),dbf,n*2,cudaMemcpyDeviceToHost));for(int i=0;i<n;i++)out[i]=__bfloat162float(hbf[i]);report("BF16",ms,n*2,out,ref);std::vector<signed char>h8(n);ms=bench([&]{k8<<<blocks,256>>>(x,d8,n,scale);});CK(cudaMemcpy(h8.data(),d8,n,cudaMemcpyDeviceToHost));for(int i=0;i<n;i++)out[i]=h8[i]/scale;report("INT8",ms,n,out,ref);cudaFree(x);cudaFree(d32);cudaFree(d16);cudaFree(dbf);cudaFree(d8);}
