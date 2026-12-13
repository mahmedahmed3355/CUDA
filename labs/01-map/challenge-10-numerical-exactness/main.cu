#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(1);}}while(0)
__global__ void separate(const float*a,const float*b,const float*c,float*y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){volatile float p=a[i]*b[i];y[i]=p+c[i];}}
__global__ void fused(const float*a,const float*b,const float*c,float*y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=fmaf(a[i],b[i],c[i]);}
bool close_to(double a,double b,double at,double rt){if(std::isnan(a)||std::isnan(b))return std::isnan(a)&&std::isnan(b);if(a==b)return true;if(!std::isfinite(a)||!std::isfinite(b))return false;return std::fabs(a-b)<=at+rt*std::fabs(b);}
template<class F>float bench(F f){cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));f();CK(cudaDeviceSynchronize());CK(cudaEventRecord(a));for(int k=0;k<100;k++)f();CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));float ms;CK(cudaEventElapsedTime(&ms,a,b));cudaEventDestroy(a);cudaEventDestroy(b);return ms/100;}
int main(int ac,char**av){int n=ac>1?std::max(1,std::atoi(av[1])):(1<<20),blocks=(n+255)/256;std::vector<float>ha(n),hb(n),hc(n),out(n);std::vector<double>ref(n);for(int i=0;i<n;i++){ha[i]=(i%997-498)*.0137f;hb[i]=(i%389-194)*.021f;hc[i]=(i%101-50)*.031f;ref[i]=double(ha[i])*double(hb[i])+double(hc[i]);}float *a,*b,*c,*y;CK(cudaMalloc(&a,n*4));CK(cudaMalloc(&b,n*4));CK(cudaMalloc(&c,n*4));CK(cudaMalloc(&y,n*4));CK(cudaMemcpy(a,ha.data(),n*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(b,hb.data(),n*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(c,hc.data(),n*4,cudaMemcpyHostToDevice));auto run=[&](const char*name,auto f){float ms=bench(f);CK(cudaMemcpy(out.data(),y,n*4,cudaMemcpyDeviceToHost));double ma=0,mr=0;int fail=0;for(int i=0;i<n;i++){double e=std::fabs(double(out[i])-ref[i]);ma=std::max(ma,e);mr=std::max(mr,e/std::max(std::fabs(ref[i]),1e-30));if(!close_to(out[i],ref[i],1e-6,1e-5))fail++;}std::printf("%s %.4f ms max_abs %.5g max_rel %.5g failures %d/%d\n",name,ms,ma,mr,fail,n);};run("separate",[&]{separate<<<blocks,256>>>(a,b,c,y,n);});run("FMA",[&]{fused<<<blocks,256>>>(a,b,c,y,n);});cudaFree(a);cudaFree(b);cudaFree(c);cudaFree(y);}
