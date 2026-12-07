#include "lbm/poiseuille.h"

#include <algorithm>
#include <cmath>

#include "lbm/cpu_solver.h"
#include "lbm/physics.h"

namespace lbm {

ChannelParams channel_params(int ny) {
    ChannelParams p;
    p.nx = 4;
    p.ny = ny;
    p.tau = 0.8;
    p.nu = (p.tau - 0.5) / 3.0;
    const double u_max = 0.05;
    // Force density chosen so that the exact profile peaks at u_max.
    // rho stays 1 in this flow, so force density and acceleration are equal.
    p.force = 8.0 * p.nu * u_max / (static_cast<double>(ny) * ny);
    // Stop rule: the change of u per step, averaged over check_every steps.
    // double: u is compared after every step and must change by less than
    // 1e-12.
    // float: u (about 0.05) carries only about 7 digits. On the M1 the change
    // from one step to the next never fell below about 1.5e-8 to 3e-8, even
    // long after the flow had settled, because rounding keeps moving the last
    // digits. For ny = 128 the real change per step is already smaller than
    // this noise while the flow is still developing. So in float u is
    // compared only every 1000 steps: the real change adds up over 1000
    // steps, the rounding noise does not. Divided by 1000 it must fall below
    // 1e-10 (on the M1 this stopped every ny from 16 to 128 at the same
    // error as running much longer).
#ifdef LBM_FLOAT
    p.check_every = 1000;
    p.tolerance = 1e-10;
#else
    p.check_every = 1;
    p.tolerance = 1e-12;
#endif
    p.max_steps = 10000000;  // should never be reached
    return p;
}

std::vector<double> velocity_profile(const Grid& grid, double fx) {
    std::vector<double> u(grid.ny);
    for (int y = 0; y < grid.ny; ++y) {
        real f_cell[Q];
        for (int i = 0; i < Q; ++i) {
            f_cell[i] = grid.f[idx(i, 0, y, grid.nx, grid.ny)];
        }
        u[y] = moments(f_cell, fx, 0.0).ux;
    }
    return u;
}

double max_change(const std::vector<double>& a, const std::vector<double>& b) {
    double largest = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        largest = std::max(largest, std::abs(a[k] - b[k]));
    }
    return largest;
}

void compare_with_exact(PoiseuilleResult& result, const ChannelParams& p) {
    // Exact solution between walls at s = 0 and s = ny; cell centre y sits at s = y + 0.5.
    result.u_exact.resize(p.ny);
    for (int y = 0; y < p.ny; ++y) {
        double s = y + 0.5;
        result.u_exact[y] = p.force / (2.0 * p.nu) * s * (p.ny - s);
    }
    // Relative L2 error: sqrt( sum (u_num - u_exact)^2 / sum u_exact^2 ).
    double diff2 = 0.0;
    double exact2 = 0.0;
    for (int y = 0; y < p.ny; ++y) {
        double d = result.u_numerical[y] - result.u_exact[y];
        diff2 += d * d;
        exact2 += result.u_exact[y] * result.u_exact[y];
    }
    result.l2_error = std::sqrt(diff2 / exact2);
}

PoiseuilleResult run_poiseuille(int ny) {
    const ChannelParams p = channel_params(ny);

    Grid grid(p.nx, p.ny);
    init_equilibrium(grid, 1.0, 0.0, 0.0);  // fluid at rest

    PoiseuilleResult result;
    result.ny = ny;
    result.steps = 0;
    result.converged = false;

    std::vector<double> u = velocity_profile(grid, p.force);
    while (result.steps < p.max_steps) {
        collide(grid, p.tau, p.force, 0.0);
        stream(grid, true);
        ++result.steps;
        if (result.steps % p.check_every != 0) {
            continue;  // only in float: compare u every check_every steps
        }

        std::vector<double> u_next = velocity_profile(grid, p.force);
        double change = max_change(u_next, u) / p.check_every;  // per step
        u = u_next;
        if (change < p.tolerance) {
            result.converged = true;
            break;
        }
    }

    result.u_numerical = u;
    compare_with_exact(result, p);
    return result;
}

}  // namespace lbm
