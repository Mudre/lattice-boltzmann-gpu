#pragma once

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

// Wrap every CUDA runtime call in CUDA_CHECK(...).
// CUDA functions do not throw; they return an error code that is easy to
// ignore. This macro stops the program at the first error and says where
// it happened, instead of failing silently much later.
// do { ... } while (0) makes the macro behave like one normal statement.
#define CUDA_CHECK(call)                                               \
    do {                                                               \
        cudaError_t err_ = (call);                                     \
        if (err_ != cudaSuccess) {                                     \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",          \
                         __FILE__, __LINE__, cudaGetErrorString(err_)); \
            std::exit(EXIT_FAILURE);                                   \
        }                                                              \
    } while (0)
