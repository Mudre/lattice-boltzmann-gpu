// Built and run only when CUDA is enabled.

#include <algorithm>
#include <cmath>
#include <random>

#include <gtest/gtest.h>

#include "lbm/cpu_solver.h"
#include "lbm/gpu_solver.h"
#include "lbm/poiseuille.h"
#include "lbm/poiseuille_gpu.h"

using namespace lbm;

// CPU and GPU start from the same state and run the same channel for 2000
// steps. They must agree to within rounding.
TEST(GpuSolver, MatchesCpuChannelAfter2000Steps) {
    const ChannelParams p = channel_params(32);  // nx = 4, ny = 32: not square on purpose

    Grid cpu(p.nx, p.ny);
    init_equilibrium(cpu, 1.0, 0.0, 0.0);
    // Small random disturbance, so values differ between cells and
    // directions; an index mix-up then cannot hide behind equal numbers.
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> noise(-1e-3, 1e-3);
    for (double& value : cpu.f) {
        value *= 1.0 + noise(rng);
    }

    GpuSolver gpu(cpu);  // same initial state on the GPU

    for (int t = 0; t < 2000; ++t) {
        collide(cpu, p.tau, p.force, 0.0);
        stream(cpu, true);
        gpu.collide(p.tau, p.force, 0.0);
        gpu.stream(true);
    }

    Grid from_gpu(p.nx, p.ny);
    gpu.download(from_gpu);

    double largest = 0.0;
    for (std::size_t k = 0; k < cpu.f.size(); ++k) {
        largest = std::max(largest, std::abs(cpu.f[k] - from_gpu.f[k]));
    }
    EXPECT_LT(largest, 1e-10);
}

// The fused kernel streams first and collides second. Started from fluid
// at rest, it must reach the same steady channel profile as the CPU
// (collide, then stream), with the velocity read before the collision
// in both. Compared relative to the largest velocity.
TEST(GpuSolver, FusedPoiseuilleMatchesCpu) {
    const PoiseuilleResult cpu = run_poiseuille(32);
    const PoiseuilleResult fused = run_poiseuille_gpu(32, true);
    ASSERT_TRUE(cpu.converged);
    ASSERT_TRUE(fused.converged);
    ASSERT_EQ(cpu.u_numerical.size(), fused.u_numerical.size());

    double u_largest = 0.0;
    double diff_largest = 0.0;
    for (std::size_t y = 0; y < cpu.u_numerical.size(); ++y) {
        u_largest = std::max(u_largest, std::abs(cpu.u_numerical[y]));
        diff_largest = std::max(diff_largest, std::abs(fused.u_numerical[y] - cpu.u_numerical[y]));
    }
    EXPECT_LT(diff_largest / u_largest, 1e-9);
}

// Sets every value to equilibrium times a small random factor, so the
// values all differ and a missed or double-counted value would show.
void fill_with_noise(Grid& grid, unsigned seed) {
    init_equilibrium(grid, 1.0, 0.0, 0.0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> noise(-1e-3, 1e-3);
    for (double& value : grid.f) {
        value *= 1.0 + noise(rng);
    }
}

// The reduction on the GPU must give the same sum as the plain loop on
// the CPU. 300 x 200 x 9 = 540000 values are more than the reduction has
// threads, so the grid-stride loop of stage 1 really runs several rounds,
// and the count is no multiple of the block size.
TEST(GpuSolver, TotalMassMatchesCpu) {
    Grid grid(300, 200);
    fill_with_noise(grid, 11);

    GpuSolver gpu(grid);
    const double mass_cpu = total_mass(grid);
    const double mass_gpu = gpu_total_mass(gpu);

    // Not exactly equal: the GPU adds in a different order (see step 11).
    EXPECT_NEAR(mass_gpu / mass_cpu, 1.0, 1e-10);
}

// Collision and streaming with walls and force only move mass around.
// Same check as the CPU test, now with GPU steps and the GPU reduction.
TEST(GpuSolver, MassIsConservedOver1000Steps) {
    const ChannelParams p = channel_params(32);
    Grid grid(64, p.ny);
    fill_with_noise(grid, 5);

    GpuSolver gpu(grid);
    const double mass_before = gpu_total_mass(gpu);
    for (int t = 0; t < 1000; ++t) {
        gpu.collide(p.tau, p.force, 0.0);
        gpu.stream(true);
    }
    const double mass_after = gpu_total_mass(gpu);

    EXPECT_NEAR(mass_after / mass_before, 1.0, 1e-12);
}
