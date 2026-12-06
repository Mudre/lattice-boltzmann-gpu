#include "lbm/gpu_solver.h"

#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include "lbm/cuda_check.h"
#include "lbm/physics.h"

namespace lbm {

namespace {

// 2D thread blocks: always 32 threads along x (one warp per row piece, so
// neighbouring threads touch neighbouring memory in the SoA layout);
// only the number of rows along y changes with the block size.
const int block_width = 32;

dim3 block_size(int block_rows) {
    return dim3(block_width, block_rows);
}

dim3 grid_size(int nx, int ny, dim3 block) {
    // Round up, so the last partial block still covers the edge cells.
    return dim3((nx + block.x - 1) / block.x,
                (ny + block.y - 1) / block.y);
}

// Turns threads per block into rows per block. Stops the program for a
// number the blocks cannot have: the hardware allows at most 1024 threads
// per block, and full warps need a multiple of 32.
int rows_per_block(int threads_per_block) {
    if (threads_per_block < block_width || threads_per_block > 1024 ||
        threads_per_block % block_width != 0) {
        std::fprintf(stderr, "threads per block must be a multiple of 32 from 32 to 1024, got %d\n",
                     threads_per_block);
        std::exit(EXIT_FAILURE);
    }
    return threads_per_block / block_width;
}

// One thread per cell: load its 9 values, collide, write them back.
// In place is safe here: every thread touches only its own cell.
__global__ void collide_kernel(double* f, int nx, int ny, double tau, double fx, double fy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < nx && y < ny) {  // the grid of threads may be larger than the lattice
        double f_cell[Q];
        for (int i = 0; i < Q; ++i) {
            f_cell[i] = f[idx(i, x, y, nx, ny)];
        }
        collide_cell(f_cell, tau, fx, fy);
        for (int i = 0; i < Q; ++i) {
            f[idx(i, x, y, nx, ny)] = f_cell[i];
        }
    }
}

// One thread per cell: pull the 9 values from the neighbours in f and
// write them to the own cell in f_new. f and f_new are different buffers,
// so no thread can read a value that another thread already overwrote.
__global__ void stream_kernel(const double* f, double* f_new, int nx, int ny, bool walls) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < nx && y < ny) {
        double f_cell[Q];
        pull_cell(f, x, y, nx, ny, walls, f_cell);
        for (int i = 0; i < Q; ++i) {
            f_new[idx(i, x, y, nx, ny)] = f_cell[i];
        }
    }
}

// One whole time step in one kernel, one thread per cell:
// pull the 9 values from the neighbours in f (streaming), collide them in
// registers, and write the 9 new values to f_new. Each value is read once
// and written once per step (144 bytes per cell instead of 288 with two
// kernels). f and f_new must be different buffers: neighbours still read
// the old values of this cell from f.
// Order per step: streaming first, then collision. The values left in
// memory are therefore post-collision values.
__global__ void fused_kernel(const double* f, double* f_new, int nx, int ny, bool walls,
                             double tau, double fx, double fy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < nx && y < ny) {
        double f_cell[Q];
        pull_cell(f, x, y, nx, ny, walls, f_cell);
        collide_cell(f_cell, tau, fx, fy);
        for (int i = 0; i < Q; ++i) {
            f_new[idx(i, x, y, nx, ny)] = f_cell[i];
        }
    }
}

// Threads per block for the reduction. Must be a power of two, so the
// tree in stage 2 can halve the number of active threads down to 1.
constexpr int reduction_threads = 256;

// Adds up all `count` values of f into *result (which must start at 0).
__global__ void total_mass_kernel(const double* f, std::size_t count, double* result) {
    // Stage 1: each thread sums many values in a grid-stride loop.
    // There are far fewer threads than values, so every thread starts at
    // its global index and jumps by the total number of threads. The
    // running sum stays in a register, which is fast. Neighbouring
    // threads read neighbouring addresses, so the reads are coalesced.
    double sum = 0.0;
    std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         k < count; k += stride) {
        sum += f[k];
    }

    // Stage 2: tree reduction inside the block in shared memory.
    // Shared memory is a small, fast memory that all threads of one block
    // can see. Each thread puts its sum there; then in every round the
    // first half of the threads adds the value of the second half:
    // 256 -> 128 -> 64 -> ... -> 1 partial sums.
    // __syncthreads() waits until every thread of the block has arrived,
    // so nobody reads a value before it has been written. It must be
    // reached by all threads, therefore it stands outside the if.
    __shared__ double partial[reduction_threads];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        if (static_cast<int>(threadIdx.x) < half) {
            partial[threadIdx.x] += partial[threadIdx.x + half];
        }
        __syncthreads();
    }

    // Stage 3: thread 0 adds the block sum to the one result.
    // Many blocks do this at about the same time. atomicAdd makes each
    // addition indivisible (read, add, write in one go), so no block can
    // overwrite the sum of another block.
    if (threadIdx.x == 0) {
        atomicAdd(result, partial[0]);
    }
}

}  // namespace

GpuSolver::GpuSolver(const Grid& grid, int threads_per_block)
    : nx_(grid.nx),
      ny_(grid.ny),
      block_rows_(rows_per_block(threads_per_block)),
      f_(grid.f.size()),
      f_new_(grid.f.size()) {
    f_.upload(grid.f);
}

void GpuSolver::collide(double tau, double fx, double fy) {
    const dim3 block = block_size(block_rows_);
    collide_kernel<<<grid_size(nx_, ny_, block), block>>>(f_.data(), nx_, ny_, tau, fx, fy);
    CUDA_CHECK(cudaGetLastError());
}

void GpuSolver::stream(bool walls) {
    const dim3 block = block_size(block_rows_);
    stream_kernel<<<grid_size(nx_, ny_, block), block>>>(f_.data(), f_new_.data(), nx_, ny_, walls);
    CUDA_CHECK(cudaGetLastError());
    // f_new_ is now the current state. std::swap moves the two buffers,
    // which only exchanges their pointers; no GPU memory is copied.
    // The next kernel runs after this one (same stream), so it already
    // sees the finished values.
    std::swap(f_, f_new_);
}

void GpuSolver::download(Grid& grid) const {
    f_.download(grid.f);
}

void GpuSolver::fused_step(double tau, double fx, double fy, bool walls) {
    const dim3 block = block_size(block_rows_);
    fused_kernel<<<grid_size(nx_, ny_, block), block>>>(f_.data(), f_new_.data(), nx_, ny_, walls,
                                                        tau, fx, fy);
    CUDA_CHECK(cudaGetLastError());
    std::swap(f_, f_new_);  // the new values are the current state now
}

void GpuSolver::download_pre_collision(Grid& grid, bool walls) {
    // f_new_ is free between two steps: the next step overwrites it
    // completely. So streaming into it changes nothing for the solver.
    const dim3 block = block_size(block_rows_);
    stream_kernel<<<grid_size(nx_, ny_, block), block>>>(f_.data(), f_new_.data(), nx_, ny_, walls);
    CUDA_CHECK(cudaGetLastError());
    f_new_.download(grid.f);  // no swap: f_ stays the current state
}

double gpu_total_mass(const GpuSolver& gpu) {
    // Enough blocks to fill every SM: 4 blocks of 256 threads = 1024
    // threads, the most one SM of a T4 can hold. More blocks would only
    // mean more atomicAdd calls at the end.
    int sm_count = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
    const int blocks = sm_count * 4;

    // The result starts at 0; every block adds its sum to it.
    DeviceBuffer<double> result(1);
    result.upload(std::vector<double>{0.0});

    total_mass_kernel<<<blocks, reduction_threads>>>(gpu.data(), gpu.size(), result.data());
    CUDA_CHECK(cudaGetLastError());

    // download waits until the kernel is done (cudaMemcpy runs after it).
    std::vector<double> host(1);
    result.download(host);
    return host[0];
}

}  // namespace lbm
