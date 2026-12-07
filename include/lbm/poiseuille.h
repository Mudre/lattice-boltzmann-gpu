#pragma once

#include <vector>

#include "lbm/grid.h"

namespace lbm {

// Result of one channel-flow (Poiseuille) simulation.
struct PoiseuilleResult {
    int ny;                           // cells across the channel
    long steps;                       // time steps until convergence
    bool converged;                   // false if max_steps was reached first
    std::vector<double> u_numerical;  // u_x in row y = 0 .. ny-1
    std::vector<double> u_exact;      // exact solution at s = y + 0.5
    double l2_error;                  // relative L2 error of u_numerical
};

// Simulates the flow between two walls driven by a constant body force in x:
// nx = 4 (periodic in x), tau = 0.8, u_max = 0.05, force g = 8 nu u_max / ny^2.
// Runs until u changes by less than p.tolerance per step in every row
// (see channel_params for the values in double and in float).
PoiseuilleResult run_poiseuille(int ny);

// --- Pieces shared by the CPU version above and the GPU version -------------

// All numbers that define the channel, so CPU and GPU use the same ones.
struct ChannelParams {
    int nx;
    int ny;
    double tau;
    double nu;         // kinematic viscosity (tau - 0.5) / 3
    double force;      // body force density in x
    double tolerance;  // convergence: largest change of u per step
    long check_every;  // compare u every check_every steps (1 in double)
    long max_steps;    // safety stop
};
ChannelParams channel_params(int ny);

// u_x in every row, read in column x = 0 (all columns are equal because the
// flow does not change along x). fx is needed for Guo's F/2 velocity shift.
std::vector<double> velocity_profile(const Grid& grid, double fx);

// Largest absolute difference between two profiles of the same length.
double max_change(const std::vector<double>& a, const std::vector<double>& b);

// Fills result.u_exact and result.l2_error from result.u_numerical.
void compare_with_exact(PoiseuilleResult& result, const ChannelParams& p);

}  // namespace lbm
