#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(1);}}while(0)
__device__ float calc(float x){float a=sinf(x),b=cosf(.5f*x),c=logf(fabsf(x)+1.25f);return (a*b+c)*(a*b+c)+.125f;}
__global__ void base(const float*x,float*y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=calc(x[i]);}
__global__ void fma_v(const float*x,float*y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){float a=sinf(x[i]),b=cosf(.5f*x[i]),c=logf(fabsf(x[i])+1.25f),t=fmaf(a,b,c);y[i]=fmaf(t,t,.125f);}}
__global__ void ilp2(const float*x,float*y,int n){int i=2*(blockIdx.x*blockDim.x+threadIdx.x);if(i<n)y[i]=calc(x[i]);if(i+1<n)y[i+1]=calc(x[i+1]);}
template<class F>float bench(F f){cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));f();CK(cudaDeviceSynchronize());CK(cudaEventRecord(a));for(int k=0;k<100;k++)f();CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));float ms;CK(cudaEventElapsedTime(&ms,a,b));cudaEventDestroy(a);cudaEventDestroy(b);return ms/100;}
int main(int ac,char**av){int n=ac>1?std::max(1,std::atoi(av[1])):(1<<20);std::vector<float>h(n),ref(n),out(n);for(int i=0;i<n;i++){h[i]=(i%2000-1000)*.001f;double a=sin(h[i]),b=cos(.5*h[i]),c=log(std::fabs(h[i])+1.25),t=a*b+c;ref[i]=float(t*t+.125);}float *x,*y;CK(cudaMalloc(&x,n*4));CK(cudaMalloc(&y,n*4));CK(cudaMemcpy(x,h.data(),n*4,cudaMemcpyHostToDevice));auto run=[&](const char*s,auto f){float ms=bench(f);CK(cudaMemcpy(out.data(),y,n*4,cudaMemcpyDeviceToHost));float e=0;for(int i=0;i<n;i++)e=std::max(e,std::fabs(out[i]-ref[i]));std::printf("%s %.4f ms max_abs_error %.7g\n",s,ms,e);};int b=(n+255)/256;run("baseline",[&]{base<<<b,256>>>(x,y,n);});run("FMA",[&]{fma_v<<<b,256>>>(x,y,n);});run("ILP2",[&]{ilp2<<<(n+511)/512,256>>>(x,y,n);});cudaFree(x);cudaFree(y);}
