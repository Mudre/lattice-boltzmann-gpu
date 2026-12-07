// OpenACC solver against the CPU solver. Built only in the OpenACC build
// (build-acc, nvc++), without GoogleTest: the program prints the result and
// returns 1 if the test fails, which is all ctest needs.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "lbm/acc_solver.h"
#include "lbm/cpu_solver.h"
#include "lbm/poiseuille.h"

using namespace lbm;

int main() {
    // Same channel and start state as the CUDA test: walls, force, and a
    // small random disturbance so an index mix-up cannot hide.
    const ChannelParams p = channel_params(32);  // nx = 4, ny = 32
    const int steps = 2000;

    Grid cpu(p.nx, p.ny);
    init_equilibrium(cpu, 1.0, 0.0, 0.0);
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> noise(-1e-3, 1e-3);
    for (double& value : cpu.f) {
        value *= 1.0 + noise(rng);
    }
    Grid gpu = cpu;  // same initial state for the OpenACC run

    for (int t = 0; t < steps; ++t) {
        collide(cpu, p.tau, p.force, 0.0);
        stream(cpu, true);
    }

    // Data region: both buffers go to the GPU once, stay there for all
    // steps, and come back once at the end. Both are copied back, because
    // after the swaps either one can hold the current state.
    double* f = gpu.f.data();
    double* f_new = gpu.f_new.data();
    const std::size_t n = gpu.f.size();
#pragma acc data copy(f[0:n], f_new[0:n])
    {
        for (int t = 0; t < steps; ++t) {
            acc::collide(gpu, p.tau, p.force, 0.0);
            acc::stream(gpu, true);
        }
    }

    double largest = 0.0;
    for (std::size_t k = 0; k < cpu.f.size(); ++k) {
        largest = std::max(largest, std::abs(cpu.f[k] - gpu.f[k]));
    }
    const bool passed = largest < 1e-10;
    std::printf("OpenACC vs CPU after %d steps: largest difference %.3e -> %s\n", steps, largest,
                passed ? "PASSED" : "FAILED");
    return passed ? 0 : 1;
}
