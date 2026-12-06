// Built and run only when CUDA is enabled.

#include <algorithm>
#include <cmath>
#include <random>

#include <gtest/gtest.h>

#include "lbm/cpu_solver.h"
#include "lbm/gpu_solver.h"
#include "lbm/poiseuille.h"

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
