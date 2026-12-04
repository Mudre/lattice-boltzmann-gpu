#include "lbm/cpu_solver.h"

#include <utility>

#include "lbm/physics.h"

namespace lbm {

void init_equilibrium(Grid& grid, double rho, double ux, double uy) {
    for (int y = 0; y < grid.ny; ++y) {
        for (int x = 0; x < grid.nx; ++x) {
            for (int i = 0; i < Q; ++i) {
                grid.f[idx(i, x, y, grid.nx, grid.ny)] = equilibrium(i, rho, ux, uy);
            }
        }
    }
}

// OpenMP: the rows y are shared out among the threads. Each thread handles
// whole rows, so it walks along x through neighbouring memory. Every cell is
// independent here (collision only touches its own 9 values), so no two
// threads ever write the same value. Without OpenMP the pragma is ignored.
void collide(Grid& grid, double tau, double fx, double fy) {
#pragma omp parallel for
    for (int y = 0; y < grid.ny; ++y) {
        for (int x = 0; x < grid.nx; ++x) {
            // Copy the 9 values of this cell into a small local array,
            // so collide_cell works the same for the SoA and AoS layout.
            double f_cell[Q];
            for (int i = 0; i < Q; ++i) {
                f_cell[i] = grid.f[idx(i, x, y, grid.nx, grid.ny)];
            }
            collide_cell(f_cell, tau, fx, fy);
            for (int i = 0; i < Q; ++i) {
                grid.f[idx(i, x, y, grid.nx, grid.ny)] = f_cell[i];
            }
        }
    }
}

// Same row-wise split as in collide. Each cell only reads f and only writes
// its own slots in f_new, so the threads never get in each other's way.
void stream(Grid& grid, bool walls) {
#pragma omp parallel for
    for (int y = 0; y < grid.ny; ++y) {
        for (int x = 0; x < grid.nx; ++x) {
            double f_cell[Q];
            pull_cell(grid.f.data(), x, y, grid.nx, grid.ny, walls, f_cell);
            for (int i = 0; i < Q; ++i) {
                grid.f_new[idx(i, x, y, grid.nx, grid.ny)] = f_cell[i];
            }
        }
    }
    // f_new is now the current state. swap only exchanges the vectors'
    // internal pointers, so no values are copied.
    std::swap(grid.f, grid.f_new);
}

double total_mass(const Grid& grid) {
    double mass = 0.0;
    for (double value : grid.f) {
        mass += value;
    }
    return mass;
}

}  // namespace lbm
