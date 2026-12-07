// OpenACC solver against the CPU solver. Built only in the OpenACC build
// (build-acc, nvc++), without GoogleTest: the program prints the result and
// returns 1 if the test fails, which is all ctest needs.
// Usage: acc_tests two_loops   (acc::collide + acc::stream)
//        acc_tests fused       (acc::fused_step)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "lbm/acc_solver.h"
#include "lbm/cpu_solver.h"
#include "lbm/poiseuille.h"

using namespace lbm;

int main(int argc, char** argv) {
    const bool fused = argc > 1 && std::strcmp(argv[1], "fused") == 0;
    if (argc < 2 || (!fused && std::strcmp(argv[1], "two_loops") != 0)) {
        std::fprintf(stderr, "usage: %s two_loops|fused\n", argv[0]);
        return 1;
    }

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

    // The fused step streams first and collides second. So that both runs
    // end at the same point of the step (just before a collision), the CPU
    // streams once before its steps, and the fused result is streamed once
    // more on the CPU after its steps (see below).
    if (fused) {
        stream(cpu, true);
    }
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
            if (fused) {
                acc::fused_step(gpu, p.tau, p.force, 0.0, true);
            } else {
                acc::collide(gpu, p.tau, p.force, 0.0);
                acc::stream(gpu, true);
            }
        }
    }
    if (fused) {
        stream(gpu, true);  // post-collision -> pre-collision values, on the CPU
    }

    double largest = 0.0;
    for (std::size_t k = 0; k < cpu.f.size(); ++k) {
        largest = std::max(largest, std::abs(cpu.f[k] - gpu.f[k]));
    }
    const bool passed = largest < 1e-10;
    std::printf("OpenACC %s vs CPU after %d steps: largest difference %.3e -> %s\n", argv[1],
                steps, largest, passed ? "PASSED" : "FAILED");
    return passed ? 0 : 1;
}
