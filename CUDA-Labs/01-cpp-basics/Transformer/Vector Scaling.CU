#include <cuda_runtime.h>
__global __void vector_scaling<const float* X,float *Y ,float alpha,int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        Y[i] = X[i] * alpha;
    }
}
