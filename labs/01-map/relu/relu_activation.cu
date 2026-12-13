#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// ============================================================
// CUDA ERROR CHECKING
// ============================================================

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = (call);                                 \
    if (err != cudaSuccess) {                                 \
        fprintf(stderr, "CUDA Error: %s at %s:%d\n",          \
                cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE);                                   \
    }                                                         \
} while (0)

// ============================================================
// 1. BASELINE: ONE THREAD PER ELEMENT
// ============================================================

__global__ void relu_baseline(const float* X,float* Y,int N)
 {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        Y[idx] = fmaxf(0.0f, X[idx]);
    }
}

// ============================================================
// 2. CONST + RESTRICT
// ============================================================

__global__ void relu_restrict(const float* __restrict__ X,float* __restrict__ Y,int N)
 {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        Y[idx] = fmaxf(0.0f, X[idx]);
    }
}

// ============================================================
// 3. GRID-STRIDE LOOP
// ============================================================

__global__ void relu_grid_stride(const float* __restrict__ X,float* __restrict__ Y,int N)
 {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        Y[i] = fmaxf(0.0f, X[i]);
    }
}

// ============================================================
// 4. GRID-STRIDE + LAUNCH BOUNDS
// ============================================================

__global__ __launch_bounds__(256, 2)
void relu_launch_bounds(const float* __restrict__ X,float* __restrict__ Y,int N)
 {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        Y[i] = fmaxf(0.0f, X[i]);
    }
}

// ============================================================
// 5. GRID-STRIDE + LOOP UNROLL
// ============================================================
// Loop Unrolling: Changes how operations are organized and executed within a thread.
__global__ void relu_unroll4(const float* __restrict__ X,float* __restrict__ Y,int N)
 {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int i = idx;

    for (; i + 3 * stride < N; i += 4 * stride) {
        Y[i]            = fmaxf(0.0f, X[i]);
        Y[i + stride]   = fmaxf(0.0f, X[i + stride]);
        Y[i + 2*stride] = fmaxf(0.0f, X[i + 2*stride]);
        Y[i + 3*stride] = fmaxf(0.0f, X[i + 3*stride]);
    }

    for (; i < N; i += stride) {
        Y[i] = fmaxf(0.0f, X[i]);
    }
}

// ============================================================
// 6. FLOAT4 VECTOR LOAD / STORE
// Requires 16-byte alignment.
// count = number of float4 vectors.
// ============================================================
//- Vectorized Memory Access using float4: Changes how data is read from and written to Global Memory.
__global__ void relu_float4(const float4* __restrict__ X,float4* __restrict__ Y,int count)
 {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        float4 x = X[idx];
        float4 y;

        y.x = fmaxf(0.0f, x.x);
        y.y = fmaxf(0.0f, x.y);
        y.z = fmaxf(0.0f, x.z);
        y.w = fmaxf(0.0f, x.w);

        Y[idx] = y;
    }
}

//=============================================================
// Grid-Stride + float4 + Loop Unrolling × 4
//=============================================================
__global__ void relu_float4_unroll4(const float4* __restrict__ X,float4* __restrict__ Y,int count)
 {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int i = idx;
    for (; i + 3 * stride < count; i += 4 * stride) {

        float4 a = X[i];
        float4 b = X[i + stride];
        float4 c = X[i + 2 * stride];
        float4 d = X[i + 3 * stride];

        Y[i] = make_float4(
            fmaxf(0.f,a.x), fmaxf(0.f,a.y),
            fmaxf(0.f,a.z), fmaxf(0.f,a.w)
        );

        Y[i + stride] = make_float4(
            fmaxf(0.f,b.x), fmaxf(0.f,b.y),
            fmaxf(0.f,b.z), fmaxf(0.f,b.w)
        );

        Y[i + 2 * stride] = make_float4(
            fmaxf(0.f,c.x), fmaxf(0.f,c.y),
            fmaxf(0.f,c.z), fmaxf(0.f,c.w)
        );

        Y[i + 3 * stride] = make_float4(
            fmaxf(0.f,d.x), fmaxf(0.f,d.y),
            fmaxf(0.f,d.z), fmaxf(0.f,d.w)
        );
    }

    for (; i < count; i += stride) {
        float4 x = X[i];
        Y[i] = make_float4(
            fmaxf(0.f,x.x), fmaxf(0.f,x.y),
            fmaxf(0.f,x.z), fmaxf(0.f,x.w)
        );
    }
}
// ============================================================
// 7. FLOAT4 + GRID-STRIDE + TAIL HANDLING
// Requires 16-byte alignment.
// ============================================================

__global__ void relu_float4_grid_stride(const float* __restrict__ X,float* __restrict__ Y,int N)
 {
    const float4* X4 =reinterpret_cast<const float4*>(X);
    float4* Y4 =reinterpret_cast<float4*>(Y);
    int total = N / 4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    // Vectorized portion
    for (int i = idx; i < total; i += stride) {
        float4 x = X4[i];

        float4 y;

        y.x = fmaxf(0.0f, x.x);
        y.y = fmaxf(0.0f, x.y);
        y.z = fmaxf(0.0f, x.z);
        y.w = fmaxf(0.0f, x.w);

        Y4[i] = y;
    }

    // Remaining elements: N % 4
    int tail_start = total * 4;

    for (int i = tail_start + idx;
         i < N;
         i += stride) {

        Y[i] = fmaxf(0.0f, X[i]);
    }
}

// ============================================================
// 8. FLOAT4 + GRID-STRIDE + UNROLL
// ============================================================

__global__ void relu_float4_unroll(const float* __restrict__ X,float* __restrict__ Y,int N
) {
    const float4* X4 =reinterpret_cast<const float4*>(X);
    float4* Y4 =reinterpret_cast<float4*>(Y);
    int total = N / 4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    // Process four float4 vectors per loop iteration.
    int i = idx;

    for (; i + 3 * stride < total; i += 4 * stride) {

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 x = X4[i + j * stride];

            float4 y;

            y.x = fmaxf(0.0f, x.x);
            y.y = fmaxf(0.0f, x.y);
            y.z = fmaxf(0.0f, x.z);
            y.w = fmaxf(0.0f, x.w);

            Y4[i + j * stride] = y;
        }
    }

    // Remaining complete float4 vectors.
    for (; i < total; i += stride) {
        float4 x = X4[i];

        float4 y;

        y.x = fmaxf(0.0f, x.x);
        y.y = fmaxf(0.0f, x.y);
        y.z = fmaxf(0.0f, x.z);
        y.w = fmaxf(0.0f, x.w);

        Y4[i] = y;
    }

    // Scalar tail.
    int tail_start = total * 4;

    for (int k = tail_start + idx;
         k < N;
         k += stride) {

        Y[k] = fmaxf(0.0f, X[k]);
    }
}

// ============================================================
// 9. FUSED SCALE + RELU
// Y[i] = max(0, X[i] * alpha)
// ============================================================

__global__ void fused_scale_relu(const float* __restrict__ X,float* __restrict__ Y,float alpha,int N)
 {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        float temp = X[i] * alpha;

        Y[i] = fmaxf(0.0f, temp);
    }
}

// ============================================================
// HOST UTILITIES
// ============================================================

void initialize_data(std::vector<float>& X)
 {
    for (size_t i = 0; i < X.size(); ++i) {
        X[i] = static_cast<float>(
            static_cast<int>(i % 200) - 100
        ) / 10.0f;
    }
}

bool validate(
    const std::vector<float>& X,
    const std::vector<float>& Y
) {
    for (size_t i = 0; i < X.size(); ++i) {
        float expected = std::fmax(0.0f, X[i]);

        if (std::fabs(Y[i] - expected) > 1e-5f) {
            printf("Mismatch at %zu\n", i);
            return false;
        }
    }

    return true;
}

// ============================================================
// BENCHMARK USING CUDA EVENTS
// ============================================================

template <typename KernelLauncher>
float benchmark(KernelLauncher launch,int iterations = 100)
 {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up
    for (int i = 0; i < 10; ++i) {
        launch();
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; ++i) {
        launch();
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0.0f;

    CUDA_CHECK(
        cudaEventElapsedTime(
            &milliseconds,
            start,
            stop
        )
    );

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return milliseconds / iterations;
}

// ============================================================
// MAIN
// ============================================================

int main() {

    const int N = 1 << 24;

    const int THREADS = 256;

    const int BLOCKS =(N + THREADS - 1) / THREADS;

    const int FLOAT4_COUNT = N / 4;

    const float ALPHA = 1.5f;

    printf("N = %d\n", N);

    // Host memory
    std::vector<float> h_X(N);
    std::vector<float> h_Y(N);

    initialize_data(h_X);

    // Device memory
    float* d_X = nullptr;
    float* d_Y = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y, N * sizeof(float)));

    CUDA_CHECK(
        cudaMemcpy(d_X,h_X.data(),N * sizeof(float),cudaMemcpyHostToDevice)
    );

    // --------------------------------------------------------
    // Baseline
    // --------------------------------------------------------

    float t_baseline = benchmark([&]() {
        relu_baseline<<<BLOCKS, THREADS>>>(
            d_X, d_Y, N
        );
    });

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_Y.data(),d_Y,N * sizeof(float),cudaMemcpyDeviceToHost)
    );

    printf(
        "Baseline Correct: %s\n",
        validate(h_X, h_Y) ? "YES" : "NO"
    );

    // --------------------------------------------------------
    // Restrict
    // --------------------------------------------------------

    float t_restrict = benchmark([&]() {
        relu_restrict<<<BLOCKS, THREADS>>>(
            d_X, d_Y, N
        );
    });

    // --------------------------------------------------------
    // Grid-Stride
    // --------------------------------------------------------

    int capped_blocks = std::min(BLOCKS, 128);

    float t_grid_stride = benchmark([&]() {
        relu_grid_stride<<<capped_blocks, THREADS>>>(
            d_X, d_Y, N
        );
    });

    // --------------------------------------------------------
    // Launch Bounds
    // --------------------------------------------------------

    float t_launch_bounds = benchmark([&]() {
        relu_launch_bounds<<<capped_blocks, THREADS>>>(
            d_X, d_Y, N
        );
    });

    // --------------------------------------------------------
    // Loop Unroll
    // --------------------------------------------------------

    float t_unroll = benchmark([&]() {
        relu_unroll<<<capped_blocks, THREADS>>>(
            d_X, d_Y, N
        );
    });

    // --------------------------------------------------------
    // FLOAT4
    // --------------------------------------------------------

    float t_float4 = benchmark([&]() {
        relu_float4<<<
            (FLOAT4_COUNT + THREADS - 1) / THREADS,
            THREADS
        >>>(
            reinterpret_cast<float4*>(d_X),
            reinterpret_cast<float4*>(d_Y),
            FLOAT4_COUNT
        );
    });

    // --------------------------------------------------------
    // FLOAT4 + GRID-STRIDE
    // --------------------------------------------------------

    float t_float4_grid = benchmark([&]() {
        relu_float4_grid_stride<<<capped_blocks, THREADS>>>(
            d_X, d_Y, N
        );
    });

    // --------------------------------------------------------
    // FLOAT4 + UNROLL
    // --------------------------------------------------------

    float t_float4_unroll = benchmark([&]() {
        relu_float4_unroll<<<capped_blocks, THREADS>>>(
            d_X, d_Y, N
        );
    });

    // --------------------------------------------------------
    // FUSED SCALE + RELU
    // --------------------------------------------------------

    float t_fused = benchmark([&]() {
        fused_scale_relu<<<capped_blocks, THREADS>>>(
            d_X, d_Y, ALPHA, N
        );
    });

    // --------------------------------------------------------
    // RESULTS
    // --------------------------------------------------------

    printf("\n========== BENCHMARK RESULTS ==========\n");

    printf("Baseline:             %.5f ms\n", t_baseline);
    printf("Restrict:             %.5f ms\n", t_restrict);
    printf("Grid-Stride:          %.5f ms\n", t_grid_stride);
    printf("Launch Bounds:        %.5f ms\n", t_launch_bounds);
    printf("Loop Unroll:          %.5f ms\n", t_unroll);
    printf("Float4:               %.5f ms\n", t_float4);
    printf("Float4 + Grid-Stride: %.5f ms\n", t_float4_grid);
    printf("Float4 + Unroll:      %.5f ms\n", t_float4_unroll);
    printf("Fused Scale + ReLU:   %.5f ms\n", t_fused);

    // Effective bandwidth for ReLU:
    // One float read + one float write = 8 bytes per element.
    double bytes = 2.0 * N * sizeof(float);

    double bandwidth_gbps =
        bytes / (t_baseline * 1e-3) / 1e9;

    printf(
        "\nBaseline Effective Bandwidth: %.2f GB/s\n",
        bandwidth_gbps
    );

    // Cleanup
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_Y));

    return 0;
}

