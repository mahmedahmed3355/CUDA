// ============================================================
// 07_vectoradd_hugepages.cu
// Vector Add — Method 7: Huge Pages + Pinned (via cudaHostRegister)
// الفكرة: ذاكرة هوست بصفحات 2MB بدل 4KB → TLB misses أقل
// خطوتين: mmap(MAP_HUGETLB) من Linux  +  cudaHostRegister لـ CUDA
//
// مهم: لازم تحجز huge pages الأول:
//   sudo sysctl -w vm.nr_hugepages=64
// ============================================================

#include <iostream>
#include <cstdlib>
#include <cmath>
#include <sys/mman.h>        // mmap, MAP_HUGETLB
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

#define HUGE_2MB (2 * 1024 * 1024)

// نقرّب الحجم لأقرب مضاعف 2MB (شرط huge pages)
static size_t roundUpHuge(size_t bytes) {
    return ((bytes + HUGE_2MB - 1) / HUGE_2MB) * HUGE_2MB;
}

// تخصيص ذاكرة huge-page + تثبيتها لـ CUDA
static float* allocHugePinned(size_t bytes) {
    size_t sz = roundUpHuge(bytes);
    // 1) mmap بصفحات ضخمة (من Linux)
    void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (p == MAP_FAILED) {
        std::cerr << "mmap HUGETLB failed — هل حجزت huge pages؟\n"
                  << "شغّل: sudo sysctl -w vm.nr_hugepages=64\n";
        std::exit(EXIT_FAILURE);
    }
    // 2) نثبّتها لـ CUDA (pin) عشان النقل السريع بالـ DMA
    CUDA_CHECK(cudaHostRegister(p, sz, cudaHostRegisterDefault));
    return (float*)p;
}

static void freeHugePinned(float* p, size_t bytes) {
    size_t sz = roundUpHuge(bytes);
    cudaHostUnregister(p);     // نلغي التثبيت الأول
    munmap(p, sz);             // ثم نحرّر الـ mmap
}

__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    const int N = 1 << 24;              // 64MB per array (مضاعف 2MB ✅)
    const size_t bytes = N * sizeof(float);

    // 1) هوست — Huge Pages + Pinned
    float* h_a = allocHugePinned(bytes);
    float* h_b = allocHugePinned(bytes);
    float* h_c = allocHugePinned(bytes);

    for (int i = 0; i < N; i++) { h_a[i] = 1.0f; h_b[i] = 2.0f; }

    // 2) ديفيس (عادي)
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    // 3) نقل H->D
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    // 4) kernel
    int threads = 256;
    int blocks  = (N + threads - 1) / threads;
    vectorAdd<<<blocks, threads>>>(d_a, d_b, d_c, N);
    CUDA_CHECK(cudaGetLastError());

    // 5) نقل D->H
    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // 6) تحقق
    bool ok = true;
    for (int i = 0; i < N; i++) {
        if (fabs(h_c[i] - 3.0f) > 1e-5) { ok = false; break; }
    }

    std::cout << "Method 7: Huge Pages + Pinned\n";
    std::cout << "N = " << N << " elements ("
              << bytes / (1024.0 * 1024.0) << " MB per array)\n";
    std::cout << "Result: " << (ok ? "CORRECT (all 3.0)" : "WRONG") << '\n';
    std::cout << "Total GPU time: " << ms << " ms\n";

    // 7) تنظيف
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    freeHugePinned(h_a, bytes);
    freeHugePinned(h_b, bytes);
    freeHugePinned(h_c, bytes);

    return 0;
}
