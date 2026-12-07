// Speed of the OpenACC solver in MLUPS (million lattice updates per second).
// Usage: benchmark_acc [n]      square channel n x n, default 1024
// Same measurement and output as benchmark_cpu; the threads column says
// "gpu", because the GPU decides how many threads it uses.
// Measures two variants: openacc (acc::collide + acc::stream, two loops per
// step) and openacc_fused (acc::fused_step, one loop per step).
// Prints summary lines starting with '#', then a CSV header and one CSV
// line per variant.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef _OPENACC
#include <openacc.h>
#endif

#include "lbm/acc_solver.h"
#include "lbm/cpu_info.h"
#include "lbm/cpu_solver.h"

namespace {

// Same channel as benchmark_cpu: walls at bottom and top, body force in x.
const double tau = 0.8;
const double u_max = 0.05;

const int warmup_steps = 5;
const int timed_steps = 100;
const int repetitions = 5;  // CLAUDE.md: at least 5 repetitions

void time_step(lbm::Grid& grid, double force, bool fused) {
    if (fused) {
        lbm::acc::fused_step(grid, tau, force, 0.0, true);
    } else {
        lbm::acc::collide(grid, tau, force, 0.0);
        lbm::acc::stream(grid, true);
    }
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    std::size_t mid = values.size() / 2;
    if (values.size() % 2 == 0) {
        return 0.5 * (values[mid - 1] + values[mid]);
    }
    return values[mid];
}

// Name of the GPU the OpenACC runtime uses (the CPU name without OpenACC).
std::string device_name() {
#ifdef _OPENACC
    const acc_device_t type = acc_get_device_type();
    const char* name = acc_get_property_string(acc_get_device_num(type), type, acc_property_name);
    if (name != nullptr) {
        return name;
    }
    return "unknown GPU";
#else
    return lbm::cpu_name();
#endif
}

// MLUPS of every repetition for an n x n channel.
std::vector<double> measure(int n, bool fused) {
    const double nu = (tau - 0.5) / 3.0;
    const double force = 8.0 * nu * u_max / (static_cast<double>(n) * n);

    lbm::Grid grid(n, n);
    lbm::init_equilibrium(grid, 1.0, 0.0, 0.0);

    std::vector<double> mlups;

    // Data region: both buffers go to the GPU once, before the warm-up, and
    // come back once at the end. The timed steps contain no copies between
    // CPU and GPU. Each acc parallel loop waits until the GPU is done, so
    // the CPU clock measures the GPU work.
    double* f = grid.f.data();
    double* f_new = grid.f_new.data();
    const std::size_t size = grid.f.size();
#pragma acc data copy(f[0:size], f_new[0:size])
    {
        // Warm-up: first kernel launches and memory touches are slower.
        for (int t = 0; t < warmup_steps; ++t) {
            time_step(grid, force, fused);
        }

        for (int r = 0; r < repetitions; ++r) {
            auto start = std::chrono::steady_clock::now();
            for (int t = 0; t < timed_steps; ++t) {
                time_step(grid, force, fused);
            }
            auto stop = std::chrono::steady_clock::now();
            double seconds = std::chrono::duration<double>(stop - start).count();
            mlups.push_back(static_cast<double>(n) * n * timed_steps / seconds / 1e6);
        }
    }
    return mlups;
}

}  // namespace

int main(int argc, char** argv) {
    const int n = (argc > 1) ? std::atoi(argv[1]) : 1024;
    if (n < 2) {
        std::fprintf(stderr, "usage: %s [n]   (n >= 2)\n", argv[0]);
        return EXIT_FAILURE;
    }
    const std::string device = device_name();

    std::vector<std::string> csv_lines;
    for (bool fused : {false, true}) {
        const char* variant = fused ? "openacc_fused" : "openacc";
        std::vector<double> mlups = measure(n, fused);
        const double mlups_median = median(mlups);
        const double mlups_min = *std::min_element(mlups.begin(), mlups.end());
        const double mlups_max = *std::max_element(mlups.begin(), mlups.end());

        std::printf("# %s, %s, %d x %d, gpu threads, %d warm-up + %d x %d timed steps\n",
                    device.c_str(), variant, n, n, warmup_steps, repetitions, timed_steps);
        std::printf("# MLUPS median %.2f  min %.2f  max %.2f\n", mlups_median, mlups_min,
                    mlups_max);

        char line[256];
        std::snprintf(line, sizeof(line), "%s,%s,%d,%d,gpu,%.2f,%.2f,%.2f", device.c_str(),
                      variant, n, n, mlups_median, mlups_min, mlups_max);
        csv_lines.push_back(line);
    }

    std::printf("device,variant,nx,ny,threads,mlups_median,mlups_min,mlups_max\n");
    for (const std::string& line : csv_lines) {
        std::printf("%s\n", line.c_str());
    }
    return 0;
}
