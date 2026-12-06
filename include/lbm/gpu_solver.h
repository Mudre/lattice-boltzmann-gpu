#pragma once

#include <cstddef>

#include "lbm/device_buffer.h"
#include "lbm/grid.h"

namespace lbm {

// Threads per block when the caller does not choose a number.
// Block size sweep on a Tesla T4 (SoA, 4096 x 4096,
// results/gpu_block_size_tesla_t4.csv): 64 was the fastest, about 2 %
// ahead of 128, 256 and 512, which were nearly equal. The gain is small
// (the ranges overlap), but we optimize, so 64 is the default.
// results/gpu_tesla_t4.csv holds runs with 256 and 64 (column block):
// SoA is 0.3-1.4 % faster with 64, but AoS is 4-5 % slower with 64 than
// with 256. SoA is our main layout, so 64 stays the default.
constexpr int default_threads_per_block = 64;

// The LBM grid on the GPU with two buffers:
//   f_     the current state,
//   f_new_ where streaming writes the next state.
// Streaming reads only f_ and writes only f_new_; afterwards the two are
// swapped. The kernels use the same cell functions as the CPU solver
// (collide_cell, pull_cell), so CPU and GPU compute the same physics.
class GpuSolver {
public:
    // Allocates both buffers and uploads grid.f as the initial state.
    // threads_per_block: a multiple of 32 from 32 to 1024. Every block is
    // 32 threads wide in x (one warp per row piece) and
    // threads_per_block / 32 rows high in y.
    explicit GpuSolver(const Grid& grid, int threads_per_block = default_threads_per_block);

    // BGK collision with Guo forcing in every cell (in place on f_).
    void collide(double tau, double fx, double fy);

    // Pull streaming f_ -> f_new_ (x periodic; walls at bottom/top if
    // walls == true, else y periodic), then swap f_ and f_new_.
    void stream(bool walls);

    // Copies the current state into grid.f (grid must have the same size).
    void download(Grid& grid) const;

    // One time step in a single kernel: streaming, then collision with
    // Guo forcing (the reverse order of collide() + stream()). Afterwards
    // the current state holds post-collision values.
    void fused_step(double tau, double fx, double fy, bool walls);

    // For the fused variant: streams the current (post-collision) state
    // into the spare buffer and copies that into grid.f. These are the
    // pre-collision values, the same point of the time step that
    // collide() + stream() leave behind, so velocities can be compared.
    // The current state itself does not change.
    void download_pre_collision(Grid& grid, bool walls);

    // Read access to the current state on the GPU (a device pointer:
    // only kernels may read through it, not the CPU).
    const double* data() const { return f_.data(); }
    std::size_t size() const { return f_.size(); }

private:
    int nx_;
    int ny_;
    int block_rows_;  // rows per block in y (block_size = 32 x block_rows_)
    DeviceBuffer<double> f_;
    DeviceBuffer<double> f_new_;
};

// Sum of all distribution values of the current state (the total mass),
// computed on the GPU as a reduction; only the final number is copied
// back to the CPU. Same quantity as total_mass(grid) on the CPU.
double gpu_total_mass(const GpuSolver& gpu);

}  // namespace lbm
