#pragma once

#include "lbm/grid.h"

namespace lbm {
namespace acc {

// The CPU solver (cpu_solver.h) with OpenACC directives: the same loops run
// on the GPU when compiled with nvc++ -acc. Both functions expect grid.f and
// grid.f_new to be on the GPU already, inside an acc data region of the
// caller:
//   double* f = grid.f.data();
//   double* f_new = grid.f_new.data();
//   #pragma acc data copy(f[0:n], f_new[0:n])
//   { ... time steps ... }
// Without -acc (e.g. g++) the directives are ignored and the code runs on
// the CPU, one thread.

// BGK collision with Guo forcing in every cell (in place on grid.f).
void collide(Grid& grid, double tau, double fx = 0.0, double fy = 0.0);

// Pull streaming grid.f -> grid.f_new, then swap f and f_new.
void stream(Grid& grid, bool walls = false);

// One time step in one loop: streaming, then collision with Guo forcing
// (the reverse order of collide() + stream()), written to grid.f_new, then
// swap. Afterwards grid.f holds post-collision values.
void fused_step(Grid& grid, double tau, double fx, double fy, bool walls);

}  // namespace acc
}  // namespace lbm
