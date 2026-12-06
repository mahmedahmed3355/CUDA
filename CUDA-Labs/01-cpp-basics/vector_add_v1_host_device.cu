#include<iostream>
#include<cuda_runtime.h>
//cuuda error checking
#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            std::cerr << "CUDA error " << __FILE__ << ":"     \
                      << __LINE__ << " - "                    \
                      << cudaGetErrorString(err) << '\n';     \
            std::exit(EXIT_FAILURE);                          \
        }                                                     \
    } while (0)
    //vector addition
__global__void vector_add_kernel(const float*A,const float*B,float*C,int N){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}
//Main function
int main(){
    const int N=1<<20;
    const size_t bytes=N*sizeof(float);
    //host allocation
    float* h_A=new float[N];
    float* h_B=new float[N];
    float* h_C=new float[N];
//intilaze host input vector
    for (int i=0; i<N;i++){
        h_A[i]=static_cast<float>(i);
        h_B[i]=static_cast<float>(i*2);
    }
//device memory allocation
float* d_A=nullptr;
float* d_b=nullptr;
float* d_c=nullptr;
CUDA_CHECK(cudaMalloc(&d_A,bytes));
CUDA_CHECK(cudaMalloc(&d_b,bytes));
CUDA_CHECK(cudaMalloc(&d_c,bytes));
//host to device memory transfer
CUDA_CHECK(cudaMemcpy(d_A,h_A,bytes,cudaMemcpyHostToDevice));
CUDA_CHECK(cudaMemcpy(d_b,h_B,bytes,cudaMemcpyHostToDevice));
// kernel configuration
int threadsPerBlock=256;
const int blocks=(N+threadsPerBlock-1)/threadsPerBlock;
//kernel launch
vector_add_kernel<<<blocks,threadsPerBlock>>>(d_A,d_B,d_C,N);
    // Check kernel launch errors
    CUDA_CHECK(cudaGetLastError());

    // Check kernel execution errors
    CUDA_CHECK(cudaDeviceSynchronize());
// ========================================
    // 7. DEVICE TO HOST TRANSFER
    // ========================================

    CUDA_CHECK(cudaMemcpy(h_C,d_C,bytes,cudaMemcpyDeviceToHost));

    // ========================================
    // 8. VALIDATION
    // ========================================

    bool valid = true;

    for (int i = 0; i < N; i++) {

        float expected = h_A[i] + h_B[i];

        if (h_C[i] != expected) {
            std::cerr << "Mismatch at index " << i
                      << " | Expected: " << expected
                      << " | Got: " << h_C[i]
                      << std::endl;

            valid = false;
            break;
        }
    }

    if (valid) {
        std::cout << "Validation PASSED!" << std::endl;
    }

    // ========================================
    // 9. PRINT SAMPLE RESULTS
    // ========================================

    for (int i = 0; i < 10; i++) {
        std::cout << h_A[i] << " + "
                  << h_B[i] << " = "
                  << h_C[i] << std::endl;
    }

    // ========================================
    // 10. FREE DEVICE MEMORY
    // ========================================

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    // ========================================
    // 11. FREE HOST MEMORY
    // ========================================

    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    std::cout << "Memory cleanup completed."
              << std::endl;

    return 0;
}//device to host memory transfer
