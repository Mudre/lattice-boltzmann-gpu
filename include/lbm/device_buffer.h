#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "lbm/cuda_check.h"

namespace lbm {

// An array of `count` values of type T in GPU memory, following RAII
// ("Resource Acquisition Is Initialization"):
//   - the constructor allocates the memory (cudaMalloc),
//   - the destructor frees it again (cudaFree),
// so GPU memory can never be forgotten or freed twice.
//
// Copying is forbidden: two objects would own the same memory and both
// would free it. Moving is allowed: the memory changes owner, and the old
// object is left empty (nullptr), so only the new owner frees it.
template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        CUDA_CHECK(cudaMalloc(&data_, count_ * sizeof(T)));
    }

    ~DeviceBuffer() {
        // No CUDA_CHECK here: a destructor must not stop the program.
        if (data_ != nullptr) {
            cudaFree(data_);
        }
    }

    // No copies.
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    // Moving: take over the other buffer's memory and leave it empty.
    DeviceBuffer(DeviceBuffer&& other) noexcept : data_(other.data_), count_(other.count_) {
        other.data_ = nullptr;
        other.count_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (data_ != nullptr) {
                cudaFree(data_);  // free what we owned before
            }
            data_ = other.data_;
            count_ = other.count_;
            other.data_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    // CPU -> GPU. host must hold exactly count values.
    void upload(const std::vector<T>& host) {
        check_size(host.size());
        CUDA_CHECK(cudaMemcpy(data_, host.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
    }

    // GPU -> CPU. host must hold exactly count values.
    // cudaMemcpy waits until all earlier kernels have finished.
    void download(std::vector<T>& host) const {
        check_size(host.size());
        CUDA_CHECK(cudaMemcpy(host.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
    }

    T* data() { return data_; }
    const T* data() const { return data_; }
    std::size_t size() const { return count_; }

private:
    void check_size(std::size_t host_count) const {
        if (host_count != count_) {
            std::fprintf(stderr, "DeviceBuffer: host has %zu values, buffer has %zu\n",
                         host_count, count_);
            std::exit(EXIT_FAILURE);
        }
    }

    T* data_ = nullptr;
    std::size_t count_ = 0;
};

}  // namespace lbm
