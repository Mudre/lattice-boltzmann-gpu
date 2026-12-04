#pragma once

#include <cstddef>
#include <vector>

#include "lbm/lattice.h"

namespace lbm {

// The simulation grid on the CPU: nx * ny cells with Q = 9 values each.
// f holds the current distributions, f_new receives the next time step.
// Two separate arrays mean a step never overwrites values it still has to read.
// Access the values only through idx(i, x, y, nx, ny).
struct Grid {
    int nx;
    int ny;
    std::vector<double> f;
    std::vector<double> f_new;

    Grid(int nx_, int ny_)
        : nx(nx_),
          ny(ny_),
          f(static_cast<std::size_t>(Q) * nx_ * ny_, 0.0),
          f_new(static_cast<std::size_t>(Q) * nx_ * ny_, 0.0) {}
};

}  // namespace lbm
