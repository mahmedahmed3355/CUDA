// ============================================================
// 04_vectoradd_multistream.cu
// Vector Add — Method 4: Pinned + Multi-stream (OVERLAP) 🌟
// الفكرة: نقسّم الداتا chunks، كل chunk على stream مختلف
// فيحصل تداخل: نقل chunk + حساب chunk تاني في نفس الوقت
// شرط: Pinned memory (عشان النقل async حقيقي)
// ============================================================

#include <iostream>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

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

__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    const int N = 1 << 24;
    const size_t bytes = N * sizeof(float);
    const int NSTREAMS = 4;             // عدد الطوابير

    // 1) هوست Pinned (شرط أساسي للـ overlap)
    float *h_a, *h_b, *h_c;
    CUDA_CHECK(cudaMallocHost(&h_a, bytes));
    CUDA_CHECK(cudaMallocHost(&h_b, bytes));
    CUDA_CHECK(cudaMallocHost(&h_c, bytes));

    for (int i = 0; i < N; i++) { h_a[i] = 1.0f; h_b[i] = 2.0f; }

    // 2) ديفيس
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // 3) نعمل مصفوفة streams
    cudaStream_t stream[NSTREAMS];
    for (int i = 0; i < NSTREAMS; i++)
        CUDA_CHECK(cudaStreamCreate(&stream[i]));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    int threads = 256;
    int chunkSize = (N + NSTREAMS - 1) / NSTREAMS;   // حجم كل chunk

    CUDA_CHECK(cudaEventRecord(start));   // على الـ default stream

    // 4) الحلقة: كل chunk على stream مختلف
    for (int i = 0; i < NSTREAMS; i++) {
        int offset = i * chunkSize;
        if (offset >= N) break;
        // آخر chunk ممكن يكون أصغر
        int thisChunk = (offset + chunkSize <= N) ? chunkSize : (N - offset);
        size_t chunkBytes = thisChunk * sizeof(float);

        // نقل chunk H->D (async، على stream i)
        CUDA_CHECK(cudaMemcpyAsync(d_a + offset, h_a + offset, chunkBytes,
                                   cudaMemcpyHostToDevice, stream[i]));
        CUDA_CHECK(cudaMemcpyAsync(d_b + offset, h_b + offset, chunkBytes,
                                   cudaMemcpyHostToDevice, stream[i]));

        // حساب الـ chunk (على نفس الـ stream)
        int blocks = (thisChunk + threads - 1) / threads;
        vectorAdd<<<blocks, threads, 0, stream[i]>>>(
            d_a + offset, d_b + offset, d_c + offset, thisChunk);
        CUDA_CHECK(cudaGetLastError());

        // رجّع نتيجة الـ chunk D->H (async)
        CUDA_CHECK(cudaMemcpyAsync(h_c + offset, d_c + offset, chunkBytes,
                                   cudaMemcpyDeviceToHost, stream[i]));
    }
    // ↑ ملحوظة: وإحنا في لفة stream[1] (بننقل)، stream[0] ممكن يكون بيحسب!
    //   ده هو الـ overlap.

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaDeviceSynchronize());   // استنى كل الـ streams تخلّص

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // 5) تحقق
    bool ok = true;
    for (int i = 0; i < N; i++) {
        if (fabs(h_c[i] - 3.0f) > 1e-5) { ok = false; break; }
    }

    std::cout << "Method 4: Pinned + Multi-stream (OVERLAP), "
              << NSTREAMS << " streams\n";
    std::cout << "N = " << N << " elements ("
              << bytes / (1024.0 * 1024.0) << " MB per array)\n";
    std::cout << "Result: " << (ok ? "CORRECT (all 3.0)" : "WRONG") << '\n';
    std::cout << "Total GPU time: " << ms << " ms\n";

    // 6) تنظيف
    for (int i = 0; i < NSTREAMS; i++) cudaStreamDestroy(stream[i]);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    cudaFreeHost(h_a); cudaFreeHost(h_b); cudaFreeHost(h_c);

    return 0;
}