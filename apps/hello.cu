#include <cstdio>

#include "lbm/cuda_check.h"

// Runs on the GPU. Every thread executes this function once;
// threadIdx.x tells each thread its own number inside the block.
__global__ void hello_kernel() {
    printf("Hello from thread %u\n", threadIdx.x);  // %u: threadIdx.x is unsigned
}

int main() {
    // Launch 1 block with 4 threads.
    hello_kernel<<<1, 4>>>();

    // A launch returns nothing, so launch errors (e.g. a bad configuration)
    // must be fetched explicitly.
    CUDA_CHECK(cudaGetLastError());

    // The launch is asynchronous: wait until the kernel has finished.
    // This also reports errors that happen while the kernel runs,
    // and makes sure the GPU's printf output appears before we exit.
    CUDA_CHECK(cudaDeviceSynchronize());

    return 0;
}
