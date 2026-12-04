#pragma once

#include <vector>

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
// Runs until u changes by less than 1e-12 per step in every row.
PoiseuilleResult run_poiseuille(int ny);

}  // namespace lbm
