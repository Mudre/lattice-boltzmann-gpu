#pragma once

#include "lbm/lattice.h"

namespace lbm {

// Equilibrium distribution of D2Q9 for direction i (lattice units, cs^2 = 1/3):
//
//   f_eq_i = w_i * rho * (1 + 3 (c_i.u) + 4.5 (c_i.u)^2 - 1.5 (u.u))
//
// This is the Maxwell-Boltzmann distribution expanded up to second order in
// the velocity u. Its 9 values add up to the density rho and the momentum
// rho*u, so the collision step that relaxes f towards f_eq conserves both.
LBM_HD inline real equilibrium(int i, real rho, real ux, real uy) {
    real cu = cx(i) * ux + cy(i) * uy;  // c_i . u
    real uu = ux * ux + uy * uy;        // u . u
    return w(i) * rho * (real(1.0) + real(3.0) * cu + real(4.5) * cu * cu - real(1.5) * uu);
}

// Macroscopic values of one cell.
struct Moments {
    real rho;  // density
    real ux;   // velocity in x
    real uy;   // velocity in y
};

// Computes density and velocity from the 9 values f[0..8] of one cell:
//   rho = sum_i f_i
//   u   = (sum_i f_i c_i + F/2) / rho
// (fx, fy) is a body force density F (force per volume). The F/2 term is part
// of Guo's forcing scheme: it makes u the velocity in the middle of the time
// step, which keeps the scheme second-order accurate. Without a force,
// fx = fy = 0 and this is the plain momentum divided by rho.
// f points to Q values that belong to the same cell (copied there before,
// so this works the same for the SoA and the AoS layout).
LBM_HD inline Moments moments(const real* f, real fx = real(0.0), real fy = real(0.0)) {
    real rho = real(0.0);
    real jx = real(0.0);  // momentum rho*ux (without the force term)
    real jy = real(0.0);  // momentum rho*uy (without the force term)
    for (int i = 0; i < Q; ++i) {
        rho += f[i];
        jx += f[i] * cx(i);
        jy += f[i] * cy(i);
    }
    return {rho, (jx + real(0.5) * fx) / rho, (jy + real(0.5) * fy) / rho};
}

// Guo forcing term of direction i (Krueger et al., The Lattice Boltzmann
// Method, chapter 6), written out for cs^2 = 1/3:
//   S_i = w_i * ( 3 (c_i - u).F + 9 (c_i.u)(c_i.F) )
// It adds the momentum F per time step and adds no mass (sum_i S_i = 0).
LBM_HD inline real guo_source(int i, real ux, real uy, real fx, real fy) {
    real cF = cx(i) * fx + cy(i) * fy;  // c_i . F
    real uF = ux * fx + uy * fy;        // u . F
    real cu = cx(i) * ux + cy(i) * uy;  // c_i . u
    return w(i) * (real(3.0) * (cF - uF) + real(9.0) * cu * cF);
}

// BGK collision of one cell, in place: every value relaxes a fraction 1/tau
// of the way towards its equilibrium. tau sets the viscosity of the fluid
// (nu = (tau - 0.5) / 3) and must be larger than 0.5.
// With a body force (fx, fy), Guo's source term is added with the factor
// (1 - 1/(2 tau)), and u in the equilibrium includes the F/2 shift.
LBM_HD inline void collide_cell(real* f, real tau, real fx = real(0.0), real fy = real(0.0)) {
    Moments m = moments(f, fx, fy);
    real source_factor = real(1.0) - real(0.5) / tau;
    for (int i = 0; i < Q; ++i) {
        real feq = equilibrium(i, m.rho, m.ux, m.uy);
        f[i] += -(f[i] - feq) / tau
              + source_factor * guo_source(i, m.ux, m.uy, fx, fy);
    }
}

// Periodic wrap-around for a coordinate that is at most one cell outside
// [0, n): -1 becomes n-1 and n becomes 0. Two ifs instead of % because the
// neighbour is never further away, and % is slow on the GPU.
LBM_HD inline int wrap(int a, int n) {
    if (a < 0) return a + n;
    if (a >= n) return a - n;
    return a;
}

// Pull streaming for cell (x, y):
//   f_cell[i] = f(i, x - cx[i], y - cy[i])
// The value moving in direction i arrives from the neighbour behind it.
// x is always periodic. y is periodic when walls == false.
// When walls == true there is a wall half a cell below row 0 and half a cell
// above row ny-1 (halfway bounce-back): if the neighbour would lie outside
// the channel, the value that this cell sent towards the wall in the
// opposite direction comes back reversed:
//   f_cell[i] = f(opposite[i], x, y)
// f is the whole grid array (read only); f_cell receives the 9 values.
LBM_HD inline void pull_cell(const real* f, int x, int y, int nx, int ny, bool walls,
                             real* f_cell) {
    for (int i = 0; i < Q; ++i) {
        int x_from = wrap(x - cx(i), nx);
        int y_from = y - cy(i);
        bool from_wall = walls && (y_from < 0 || y_from >= ny);
        if (from_wall) {
            f_cell[i] = f[idx(opposite(i), x, y, nx, ny)];
        } else {
            f_cell[i] = f[idx(i, x_from, wrap(y_from, ny), nx, ny)];
        }
    }
}

// Pull streaming for cell (x, y) of one strip of an MPI decomposition in y.
// The local grid has nx * ny cells: row 0 and row ny-1 are halo rows (copies
// of the neighbours' boundary rows), rows 1 .. ny-2 are the strip's own rows.
// Call it only for own rows. Same rule as pull_cell,
//   f_cell[i] = f(i, x - cx[i], y - cy[i]),
// but the walls are not at the edge of the grid: there is a wall below row 1
// only if wall_bottom (first process) and above row ny-2 only if wall_top
// (last process). A value that would come from beyond a wall bounces back:
//   f_cell[i] = f(opposite[i], x, y)
// Everywhere else the neighbour row is an own row or a halo row.
LBM_HD inline void pull_cell_strip(const real* f, int x, int y, int nx, int ny,
                                   bool wall_bottom, bool wall_top, real* f_cell) {
    for (int i = 0; i < Q; ++i) {
        int x_from = wrap(x - cx(i), nx);
        int y_from = y - cy(i);
        bool from_wall = (wall_bottom && y_from == 0) || (wall_top && y_from == ny - 1);
        if (from_wall) {
            f_cell[i] = f[idx(opposite(i), x, y, nx, ny)];
        } else {
            f_cell[i] = f[idx(i, x_from, y_from, nx, ny)];
        }
    }
}

}  // namespace lbm
