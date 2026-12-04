#pragma once

#include "lbm/grid.h"

namespace lbm {

// Sets every cell of grid.f to the equilibrium for rho, ux, uy.
void init_equilibrium(Grid& grid, double rho, double ux, double uy);

// BGK collision in every cell (in place on grid.f), with an optional
// constant body force density (fx, fy) following Guo.
void collide(Grid& grid, double tau, double fx = 0.0, double fy = 0.0);

// Pull streaming of every cell from grid.f into grid.f_new; then swaps
// f and f_new. x is periodic. With walls == false y is periodic too;
// with walls == true there are bounce-back walls at the bottom and top.
void stream(Grid& grid, bool walls = false);

// Sum of all values in grid.f (the total mass of the fluid).
double total_mass(const Grid& grid);

}  // namespace lbm
