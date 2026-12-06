#include "lbm/gpu_solver.h"

#include <utility>

#include "lbm/cuda_check.h"
#include "lbm/physics.h"

namespace lbm {

namespace {

// 2D thread blocks: 32 threads along x (one warp per row piece, so
// neighbouring threads touch neighbouring memory in the SoA layout)
// and 8 rows along y.
const dim3 block_size(32, 8);

dim3 grid_size(int nx, int ny) {
    // Round up, so the last partial block still covers the edge cells.
    return dim3((nx + block_size.x - 1) / block_size.x,
                (ny + block_size.y - 1) / block_size.y);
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

}  // namespace

GpuSolver::GpuSolver(const Grid& grid)
    : nx_(grid.nx), ny_(grid.ny), f_(grid.f.size()), f_new_(grid.f.size()) {
    f_.upload(grid.f);
}

void GpuSolver::collide(double tau, double fx, double fy) {
    collide_kernel<<<grid_size(nx_, ny_), block_size>>>(f_.data(), nx_, ny_, tau, fx, fy);
    CUDA_CHECK(cudaGetLastError());
}

void GpuSolver::stream(bool walls) {
    stream_kernel<<<grid_size(nx_, ny_), block_size>>>(f_.data(), f_new_.data(), nx_, ny_, walls);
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

}  // namespace lbm
