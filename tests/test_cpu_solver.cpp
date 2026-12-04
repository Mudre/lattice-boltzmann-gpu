#include <cmath>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "lbm/cpu_solver.h"

using namespace lbm;

// One full time step: collision, then streaming.
static void step(Grid& grid, double tau) {
    collide(grid, tau);
    stream(grid);
}

// Collision and streaming only move mass around, they never create or
// destroy it. Start from equilibrium plus a small random disturbance.
TEST(CpuSolver, MassIsConservedOver1000Steps) {
    Grid grid(16, 8);  // nx != ny on purpose
    init_equilibrium(grid, 1.0, 0.02, -0.01);

    std::mt19937 rng(42);  // fixed seed: the test does the same every run
    std::uniform_real_distribution<double> noise(-1e-3, 1e-3);
    for (double& value : grid.f) {
        value *= 1.0 + noise(rng);
    }

    const double mass_before = total_mass(grid);
    for (int t = 0; t < 1000; ++t) {
        step(grid, 0.8);
    }
    const double mass_after = total_mass(grid);

    EXPECT_NEAR(mass_after / mass_before, 1.0, 1e-12);
}

// Direction 5 is (1, 1): one streaming step moves a value one cell
// to the right and one cell up; at the edge it wraps around.
TEST(CpuSolver, StreamingMovesDirection5Diagonally) {
    const int n = 5;

    Grid grid(n, n);  // all values 0
    grid.f[idx(5, 2, 2, n, n)] = 1.0;
    stream(grid);
    EXPECT_EQ(grid.f[idx(5, 3, 3, n, n)], 1.0);
    EXPECT_EQ(total_mass(grid), 1.0);  // nothing else appeared anywhere

    Grid edge(n, n);
    edge.f[idx(5, 4, 4, n, n)] = 1.0;
    stream(edge);
    EXPECT_EQ(edge.f[idx(5, 0, 0, n, n)], 1.0);
    EXPECT_EQ(total_mass(edge), 1.0);
}

// A uniform flow in equilibrium is already the solution: collision keeps
// each cell at equilibrium, and streaming exchanges identical values.
TEST(CpuSolver, UniformEquilibriumStaysUnchanged) {
    Grid grid(8, 6);
    init_equilibrium(grid, 1.0, 0.05, -0.02);
    const std::vector<double> initial = grid.f;

    for (int t = 0; t < 100; ++t) {
        step(grid, 0.8);
    }

    for (std::size_t k = 0; k < initial.size(); ++k) {
        EXPECT_NEAR(grid.f[k], initial[k], 1e-12) << "k=" << k;
    }
}
