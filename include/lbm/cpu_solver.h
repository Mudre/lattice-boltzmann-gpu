#pragma once

#include "lbm/grid.h"

namespace lbm {

// Sets every cell of grid.f to the equilibrium for rho, ux, uy.
void init_equilibrium(Grid& grid, double rho, double ux, double uy);

// BGK collision in every cell (in place on grid.f).
void collide(Grid& grid, double tau);

// Pull streaming of every cell from grid.f into grid.f_new,
// periodic in x and y; then swaps f and f_new.
void stream(Grid& grid);

// Sum of all values in grid.f (the total mass of the fluid).
double total_mass(const Grid& grid);

}  // namespace lbm
