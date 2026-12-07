#include "lbm/acc_solver.h"

#include <utility>

#include "lbm/physics.h"

namespace lbm {
namespace acc {

// OpenACC: collapse(2) joins the y and x loops into one loop over all cells,
// and the compiler spreads it over the GPU threads. Every cell is
// independent here (collision only touches its own 9 values), so no two
// threads ever write the same value.
// present: the data must already be on the GPU (data region of the caller),
// so nothing is copied between CPU and GPU in this function.
// f, nx and ny are plain local copies, because the GPU cannot reach into
// the grid object (or its std::vector), which lives in CPU memory.
void collide(Grid& grid, double tau, double fx, double fy) {
    double* f = grid.f.data();
    const std::size_t n = grid.f.size();
    const int nx = grid.nx;
    const int ny = grid.ny;
#pragma acc parallel loop collapse(2) present(f[0:n])
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            // Copy the 9 values of this cell into a small local array,
            // so collide_cell works the same for the SoA and AoS layout.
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
}

// Same loops as in collide. Each cell only reads f and only writes
// its own slots in f_new, so the threads never get in each other's way.
void stream(Grid& grid, bool walls) {
    double* f = grid.f.data();
    double* f_new = grid.f_new.data();
    const std::size_t n = grid.f.size();
    const int nx = grid.nx;
    const int ny = grid.ny;
#pragma acc parallel loop collapse(2) present(f[0:n], f_new[0:n])
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            double f_cell[Q];
            pull_cell(f, x, y, nx, ny, walls, f_cell);
            for (int i = 0; i < Q; ++i) {
                f_new[idx(i, x, y, nx, ny)] = f_cell[i];
            }
        }
    }
    // f_new is now the current state. swap only exchanges the vectors'
    // internal pointers, so no values are copied. OpenACC finds the GPU
    // copy of an array by its CPU address, so after the swap grid.f.data()
    // still has its matching GPU copy.
    std::swap(grid.f, grid.f_new);
}

// Both steps in one loop, like the CUDA fused_kernel: pull the 9 values
// from the neighbours, collide them right away in local memory, write them
// once to f_new. One pass over the data instead of two.
// Order per step: streaming first, then collision, so the values left in
// grid.f afterwards are post-collision values.
void fused_step(Grid& grid, double tau, double fx, double fy, bool walls) {
    double* f = grid.f.data();
    double* f_new = grid.f_new.data();
    const std::size_t n = grid.f.size();
    const int nx = grid.nx;
    const int ny = grid.ny;
#pragma acc parallel loop collapse(2) present(f[0:n], f_new[0:n])
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            double f_cell[Q];
            pull_cell(f, x, y, nx, ny, walls, f_cell);
            collide_cell(f_cell, tau, fx, fy);
            for (int i = 0; i < Q; ++i) {
                f_new[idx(i, x, y, nx, ny)] = f_cell[i];
            }
        }
    }
    std::swap(grid.f, grid.f_new);
}

}  // namespace acc
}  // namespace lbm
