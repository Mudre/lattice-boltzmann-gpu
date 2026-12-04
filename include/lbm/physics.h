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
LBM_HD inline double equilibrium(int i, double rho, double ux, double uy) {
    double cu = cx(i) * ux + cy(i) * uy;  // c_i . u
    double uu = ux * ux + uy * uy;        // u . u
    return w(i) * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu);
}

// Macroscopic values of one cell.
struct Moments {
    double rho;  // density
    double ux;   // velocity in x
    double uy;   // velocity in y
};

// Computes density and velocity from the 9 values f[0..8] of one cell:
//   rho = sum_i f_i
//   u   = (sum_i f_i c_i) / rho
// f points to Q values that belong to the same cell (copied there before,
// so this works the same for the SoA and the AoS layout).
LBM_HD inline Moments moments(const double* f) {
    double rho = 0.0;
    double jx = 0.0;  // momentum rho*ux
    double jy = 0.0;  // momentum rho*uy
    for (int i = 0; i < Q; ++i) {
        rho += f[i];
        jx += f[i] * cx(i);
        jy += f[i] * cy(i);
    }
    return {rho, jx / rho, jy / rho};
}

// BGK collision of one cell, in place: every value relaxes a fraction 1/tau
// of the way towards its equilibrium. tau sets the viscosity of the fluid
// (nu = (tau - 0.5) / 3) and must be larger than 0.5.
LBM_HD inline void collide_cell(double* f, double tau) {
    Moments m = moments(f);
    for (int i = 0; i < Q; ++i) {
        f[i] -= (f[i] - equilibrium(i, m.rho, m.ux, m.uy)) / tau;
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

// Pull streaming for cell (x, y), periodic in x and y:
//   f_cell[i] = f(i, x - cx[i], y - cy[i])
// The value moving in direction i arrives from the neighbour behind it.
// f is the whole grid array (read only); f_cell receives the 9 values.
LBM_HD inline void pull_cell(const double* f, int x, int y, int nx, int ny, double* f_cell) {
    for (int i = 0; i < Q; ++i) {
        int x_from = wrap(x - cx(i), nx);
        int y_from = wrap(y - cy(i), ny);
        f_cell[i] = f[idx(i, x_from, y_from, nx, ny)];
    }
}

}  // namespace lbm
