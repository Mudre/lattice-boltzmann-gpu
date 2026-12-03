// Measures the GPU's memory bandwidth in three ways:
//   1. copy kernel        b[i]  = a[i]
//   2. cudaMemcpy         device -> device, same size
//   3. strided kernel     b[2i] = a[2i]  (only every second element)
// The best copy result is the realistic upper limit ("ceiling") that the
// LBM kernels will later be compared against.

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "lbm/cuda_check.h"

// Grid-stride loop: each thread starts at its global index and then jumps by
// the total number of threads in the grid. This way a fixed, small grid can
// handle an array of any size.
__global__ void copy_kernel(const double* a, double* b, std::size_t n) {
    std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        b[i] = a[i];
    }
}

// Copies only the elements with even index: b[2i] = a[2i] for i < n/2.
__global__ void copy_every_second_kernel(const double* a, double* b, std::size_t n) {
    std::size_t half = n / 2;
    std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < half; i += stride) {
        b[2 * i] = a[2 * i];
    }
}

// Runs `launch` a few times without measuring (warm-up), then measures each
// of the following runs with CUDA events. Returns the times in milliseconds.
// CUDA events are recorded on the GPU itself, so they measure only the GPU
// work and not the time the CPU needs to launch it.
template <typename Launch>
std::vector<float> time_runs(Launch launch, int warmup_runs, int timed_runs) {
    for (int r = 0; r < warmup_runs; ++r) {
        launch();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<float> times_ms;
    for (int r = 0; r < timed_runs; ++r) {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));  // wait until this run is done
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        times_ms.push_back(ms);
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return times_ms;
}

// Middle value of the sorted times (average of the two middle values
// for an even count). Less sensitive to single outliers than the mean.
float median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    std::size_t mid = values.size() / 2;
    if (values.size() % 2 == 0) {
        return 0.5f * (values[mid - 1] + values[mid]);
    }
    return values[mid];
}

// One line of results: how many bytes one run moves, and the measured times.
struct Result {
    const char* method;
    std::size_t bytes;  // bytes read + bytes written in one run
    float gbps_best;
    float gbps_median;
};

// GB/s with 1 GB = 1e9 bytes; time is in milliseconds.
float to_gbps(std::size_t bytes, float ms) {
    return static_cast<float>(static_cast<double>(bytes) / (ms * 1.0e-3) / 1.0e9);
}

Result make_result(const char* method, std::size_t bytes, const std::vector<float>& times_ms) {
    float best_ms = *std::min_element(times_ms.begin(), times_ms.end());
    return {method, bytes, to_gbps(bytes, best_ms), to_gbps(bytes, median(times_ms))};
}

int main() {
    const int warmup_runs = 3;
    const int timed_runs = 20;

    const std::size_t array_bytes = std::size_t(1) << 30;  // 1 GiB per array
    const std::size_t n = array_bytes / sizeof(double);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    // Enough blocks to keep every SM busy; the grid-stride loop does the rest.
    const int threads_per_block = 256;
    const int blocks = prop.multiProcessorCount * 32;

    double* a = nullptr;
    double* b = nullptr;
    CUDA_CHECK(cudaMalloc(&a, array_bytes));
    CUDA_CHECK(cudaMalloc(&b, array_bytes));
    // Touch the memory once so that no first-use cost ends up in the timing.
    CUDA_CHECK(cudaMemset(a, 0, array_bytes));
    CUDA_CHECK(cudaMemset(b, 0, array_bytes));

    std::vector<Result> results;

    // 1. Copy kernel: reads the whole of a and writes the whole of b.
    auto times = time_runs([&] {
        copy_kernel<<<blocks, threads_per_block>>>(a, b, n);
        CUDA_CHECK(cudaGetLastError());
    }, warmup_runs, timed_runs);
    results.push_back(make_result("copy_kernel", 2 * array_bytes, times));

    // 2. cudaMemcpy device -> device: same amount of data as the copy kernel.
    times = time_runs([&] {
        CUDA_CHECK(cudaMemcpy(b, a, array_bytes, cudaMemcpyDeviceToDevice));
    }, warmup_runs, timed_runs);
    results.push_back(make_result("cudaMemcpy_d2d", 2 * array_bytes, times));

    // 3. Every second element: only half of the elements are copied,
    //    so only half of the bytes are counted (read + written).
    times = time_runs([&] {
        copy_every_second_kernel<<<blocks, threads_per_block>>>(a, b, n);
        CUDA_CHECK(cudaGetLastError());
    }, warmup_runs, timed_runs);
    results.push_back(make_result("copy_every_second", 2 * (n / 2) * sizeof(double), times));

    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));

    // Human-readable summary.
    std::printf("GPU: %s, arrays: 2 x %zu bytes, %d warm-up + %d timed runs\n",
                prop.name, array_bytes, warmup_runs, timed_runs);
    for (const Result& r : results) {
        std::printf("%-18s best %8.1f GB/s   median %8.1f GB/s\n",
                    r.method, r.gbps_best, r.gbps_median);
    }

    // CSV lines, ready to be copied into results/.
    std::printf("\ngpu,method,bytes,gbps_best,gbps_median\n");
    for (const Result& r : results) {
        std::printf("%s,%s,%zu,%.1f,%.1f\n",
                    prop.name, r.method, r.bytes, r.gbps_best, r.gbps_median);
    }
    return 0;
}
