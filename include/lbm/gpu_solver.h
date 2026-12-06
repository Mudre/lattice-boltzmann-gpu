#pragma once

#include "lbm/device_buffer.h"
#include "lbm/grid.h"

namespace lbm {

// The LBM grid on the GPU with two buffers:
//   f_     the current state,
//   f_new_ where streaming writes the next state.
// Streaming reads only f_ and writes only f_new_; afterwards the two are
// swapped. The kernels use the same cell functions as the CPU solver
// (collide_cell, pull_cell), so CPU and GPU compute the same physics.
class GpuSolver {
public:
    // Allocates both buffers and uploads grid.f as the initial state.
    explicit GpuSolver(const Grid& grid);

    // BGK collision with Guo forcing in every cell (in place on f_).
    void collide(double tau, double fx, double fy);

    // Pull streaming f_ -> f_new_ (x periodic; walls at bottom/top if
    // walls == true, else y periodic), then swap f_ and f_new_.
    void stream(bool walls);

    // Copies the current state into grid.f (grid must have the same size).
    void download(Grid& grid) const;

private:
    int nx_;
    int ny_;
    DeviceBuffer<double> f_;
    DeviceBuffer<double> f_new_;
};

}  // namespace lbm
