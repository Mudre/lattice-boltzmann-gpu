#pragma once

#include <vector>

#include "lbm/device_buffer.h"
#include "lbm/gpu_solver.h"
#include "lbm/grid.h"

namespace lbm {

// One strip of an MPI decomposition in y (see mpi_solver.h) on the GPU.
// The local grid has nx * (rows + 2) cells, exactly as on the CPU:
//   row 0          lower halo (copy of the top row of the process below)
//   rows 1..rows   own rows
//   row rows + 1   upper halo (copy of the bottom row of the process above)
// This class knows nothing about MPI: it only computes the own rows and moves
// single rows between GPU and CPU. The exchange itself is in mpi_gpu.cpp.
class GpuStrip {
public:
    // Uploads local.f (own rows and halos) as the initial state.
    // wall_bottom / wall_top: true for the first / last process.
    GpuStrip(const Grid& local, bool wall_bottom, bool wall_top,
             int threads_per_block = default_threads_per_block);

    // One time step of the own rows with the fused kernel: pull the 9 values
    // from the neighbours (own rows and halo rows; bounce-back at a wall),
    // collide them, write them to f_new; then swap. Like GpuSolver::fused_step,
    // the values left in memory are post-collision values. The halo rows must
    // hold the neighbours' current boundary rows before this call.
    void fused_step(double tau, double fx, double fy);

    // Copies local row y (all 9 directions, nx cells) to the CPU as one block
    // of 9 * nx values: value i of cell x is at position i * nx + x.
    void download_row(int y, std::vector<double>& host);

    // The reverse: writes 9 * nx values from the CPU into local row y.
    void upload_row(int y, const std::vector<double>& host);

    // Streams a copy of the state into f_new (no collision, no swap) and
    // downloads it into local.f, so the velocity can be read from values
    // before the collision (as in GpuSolver::download_pre_collision).
    // The halo rows must hold the neighbours' current boundary rows.
    void download_pre_collision(Grid& local);

    // Waits until all kernels and copies started so far are finished.
    void synchronize();

    int nx() const { return nx_; }
    int rows() const { return rows_; }

private:
    int nx_;
    int ny_;    // rows + 2
    int rows_;  // own rows
    bool wall_bottom_;
    bool wall_top_;
    int block_rows_;
    DeviceBuffer<double> f_;
    DeviceBuffer<double> f_new_;
    DeviceBuffer<double> row_;  // 9 * nx values: one packed row on its way to or from the CPU
};

}  // namespace lbm
