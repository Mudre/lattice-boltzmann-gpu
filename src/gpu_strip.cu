#include "lbm/gpu_strip.h"

#include <cstdio>
#include <cstdlib>
#include <utility>

#include "lbm/cuda_check.h"
#include "lbm/physics.h"

namespace lbm {

namespace {

// The same three launch helpers as in gpu_solver.cu (copied, because there
// they are private to that file): blocks are 32 threads wide in x.
const int block_width = 32;

dim3 block_size(int block_rows) {
    return dim3(block_width, block_rows);
}

dim3 grid_size(int nx, int ny, dim3 block) {
    return dim3((nx + block.x - 1) / block.x,
                (ny + block.y - 1) / block.y);
}

int rows_per_block(int threads_per_block) {
    if (threads_per_block < block_width || threads_per_block > 1024 ||
        threads_per_block % block_width != 0) {
        std::fprintf(stderr, "threads per block must be a multiple of 32 from 32 to 1024, got %d\n",
                     threads_per_block);
        std::exit(EXIT_FAILURE);
    }
    return threads_per_block / block_width;
}

// Fused step for the own rows of a strip. The thread grid covers nx * rows
// cells; thread row 0 works on local row 1, because local row 0 is the lower
// halo. ny = rows + 2 is the height of the whole local grid (needed by idx).
// Only own rows are written; the halo rows of f_new are never touched.
__global__ void fused_strip_kernel(const double* f, double* f_new, int nx, int ny,
                                   bool wall_bottom, bool wall_top,
                                   double tau, double fx, double fy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y + 1;  // skip the lower halo
    if (x < nx && y < ny - 1) {                          // stop before the upper halo
        double f_cell[Q];
        pull_cell_strip(f, x, y, nx, ny, wall_bottom, wall_top, f_cell);
        collide_cell(f_cell, tau, fx, fy);
        for (int i = 0; i < Q; ++i) {
            f_new[idx(i, x, y, nx, ny)] = f_cell[i];
        }
    }
}

// Same as fused_strip_kernel without the collision: only for reading the
// velocity before the collision (download_pre_collision).
__global__ void stream_strip_kernel(const double* f, double* f_new, int nx, int ny,
                                    bool wall_bottom, bool wall_top) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (x < nx && y < ny - 1) {
        double f_cell[Q];
        pull_cell_strip(f, x, y, nx, ny, wall_bottom, wall_top, f_cell);
        for (int i = 0; i < Q; ++i) {
            f_new[idx(i, x, y, nx, ny)] = f_cell[i];
        }
    }
}

// Copies the 9 values of every cell of row y into one contiguous buffer.
// In the SoA layout a row is 9 separate pieces of nx values (one per
// direction); packed, the whole row goes to the CPU with one cudaMemcpy.
// One thread per value: k = i * nx + x.
__global__ void pack_row_kernel(const double* f, double* row, int nx, int ny, int y) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < Q * nx) {
        int i = k / nx;
        int x = k % nx;
        row[k] = f[idx(i, x, y, nx, ny)];
    }
}

// The reverse of pack_row_kernel: writes the buffer into row y.
__global__ void unpack_row_kernel(double* f, const double* row, int nx, int ny, int y) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < Q * nx) {
        int i = k / nx;
        int x = k % nx;
        f[idx(i, x, y, nx, ny)] = row[k];
    }
}

const int row_threads = 256;  // threads per block for packing and unpacking

int row_blocks(int nx) {
    return (Q * nx + row_threads - 1) / row_threads;
}

}  // namespace

GpuStrip::GpuStrip(const Grid& local, bool wall_bottom, bool wall_top, int threads_per_block)
    : nx_(local.nx),
      ny_(local.ny),
      rows_(local.ny - 2),
      wall_bottom_(wall_bottom),
      wall_top_(wall_top),
      block_rows_(rows_per_block(threads_per_block)),
      f_(local.f.size()),
      f_new_(local.f.size()),
      row_(static_cast<std::size_t>(Q) * local.nx) {
    f_.upload(local.f);
    // f_new gets the same start values, so its halo rows (never written by
    // the kernels) hold defined numbers instead of whatever was in memory.
    f_new_.upload(local.f);
}

void GpuStrip::fused_step(double tau, double fx, double fy) {
    const dim3 block = block_size(block_rows_);
    fused_strip_kernel<<<grid_size(nx_, rows_, block), block>>>(
        f_.data(), f_new_.data(), nx_, ny_, wall_bottom_, wall_top_, tau, fx, fy);
    CUDA_CHECK(cudaGetLastError());
    std::swap(f_, f_new_);  // the new values are the current state now
}

void GpuStrip::download_row(int y, std::vector<double>& host) {
    pack_row_kernel<<<row_blocks(nx_), row_threads>>>(f_.data(), row_.data(), nx_, ny_, y);
    CUDA_CHECK(cudaGetLastError());
    row_.download(host);  // cudaMemcpy waits for the pack kernel
}

void GpuStrip::upload_row(int y, const std::vector<double>& host) {
    row_.upload(host);
    unpack_row_kernel<<<row_blocks(nx_), row_threads>>>(f_.data(), row_.data(), nx_, ny_, y);
    CUDA_CHECK(cudaGetLastError());
}

void GpuStrip::download_pre_collision(Grid& local) {
    // f_new is free between two steps (the next step overwrites its own
    // rows), so streaming into it changes nothing for the solver.
    const dim3 block = block_size(block_rows_);
    stream_strip_kernel<<<grid_size(nx_, rows_, block), block>>>(
        f_.data(), f_new_.data(), nx_, ny_, wall_bottom_, wall_top_);
    CUDA_CHECK(cudaGetLastError());
    f_new_.download(local.f);  // no swap: f_ stays the current state
}

void GpuStrip::synchronize() {
    CUDA_CHECK(cudaDeviceSynchronize());
}

}  // namespace lbm
