#include "lbm/poiseuille.h"

#include <algorithm>
#include <cmath>

#include "lbm/cpu_solver.h"
#include "lbm/physics.h"

namespace lbm {

namespace {

// u_x in every row, read in column x = 0 (all columns are equal because the
// flow does not change along x). fx is needed for Guo's F/2 velocity shift.
std::vector<double> velocity_profile(const Grid& grid, double fx) {
    std::vector<double> u(grid.ny);
    for (int y = 0; y < grid.ny; ++y) {
        double f_cell[Q];
        for (int i = 0; i < Q; ++i) {
            f_cell[i] = grid.f[idx(i, 0, y, grid.nx, grid.ny)];
        }
        u[y] = moments(f_cell, fx, 0.0).ux;
    }
    return u;
}

// Relative L2 error: sqrt( sum (u_num - u_exact)^2 / sum u_exact^2 ).
double relative_l2_error(const std::vector<double>& u_num, const std::vector<double>& u_exact) {
    double diff2 = 0.0;
    double exact2 = 0.0;
    for (std::size_t k = 0; k < u_num.size(); ++k) {
        double d = u_num[k] - u_exact[k];
        diff2 += d * d;
        exact2 += u_exact[k] * u_exact[k];
    }
    return std::sqrt(diff2 / exact2);
}

}  // namespace

PoiseuilleResult run_poiseuille(int ny) {
    const int nx = 4;
    const double tau = 0.8;
    const double u_max = 0.05;
    const double nu = (tau - 0.5) / 3.0;  // kinematic viscosity
    // Force density chosen so that the exact profile peaks at u_max.
    // rho stays 1 in this flow, so force density and acceleration are equal.
    const double g = 8.0 * nu * u_max / (static_cast<double>(ny) * ny);
    const double tolerance = 1e-12;
    const long max_steps = 10000000;  // safety stop, should never be reached

    Grid grid(nx, ny);
    init_equilibrium(grid, 1.0, 0.0, 0.0);  // fluid at rest

    PoiseuilleResult result;
    result.ny = ny;
    result.steps = 0;
    result.converged = false;

    std::vector<double> u = velocity_profile(grid, g);
    while (result.steps < max_steps) {
        collide(grid, tau, g, 0.0);
        stream(grid, true);
        ++result.steps;

        std::vector<double> u_next = velocity_profile(grid, g);
        double max_change = 0.0;
        for (int y = 0; y < ny; ++y) {
            max_change = std::max(max_change, std::abs(u_next[y] - u[y]));
        }
        u = u_next;
        if (max_change < tolerance) {
            result.converged = true;
            break;
        }
    }

    // Exact solution between walls at s = 0 and s = ny; cell centre y sits at s = y + 0.5.
    result.u_exact.resize(ny);
    for (int y = 0; y < ny; ++y) {
        double s = y + 0.5;
        result.u_exact[y] = g / (2.0 * nu) * s * (ny - s);
    }
    result.u_numerical = u;
    result.l2_error = relative_l2_error(result.u_numerical, result.u_exact);
    return result;
}

}  // namespace lbm
