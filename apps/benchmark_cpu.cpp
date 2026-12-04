// Speed of the CPU solver in MLUPS (million lattice updates per second).
// Usage: benchmark_cpu [n]      square channel n x n, default 1024
// The number of threads comes from OMP_NUM_THREADS.
// Prints summary lines starting with '#', then a CSV header and one CSV line.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "lbm/cpu_info.h"
#include "lbm/cpu_solver.h"

namespace {

// Same channel as in step 7: walls at bottom and top, body force in x.
const double tau = 0.8;
const double u_max = 0.05;

void time_step(lbm::Grid& grid, double force) {
    lbm::collide(grid, tau, force, 0.0);
    lbm::stream(grid, true);
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    std::size_t mid = values.size() / 2;
    if (values.size() % 2 == 0) {
        return 0.5 * (values[mid - 1] + values[mid]);
    }
    return values[mid];
}

}  // namespace

int main(int argc, char** argv) {
    const int n = (argc > 1) ? std::atoi(argv[1]) : 1024;
    if (n < 2) {
        std::fprintf(stderr, "usage: %s [n]   (n >= 2)\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int nx = n;
    const int ny = n;
    const int warmup_steps = 5;
    const int timed_steps = 100;
    const int repetitions = 5;  // CLAUDE.md: at least 5 repetitions

#ifdef _OPENMP
    const int threads = omp_get_max_threads();
#else
    const int threads = 1;
#endif
#ifdef LBM_AOS
    const char* variant = "aos";
#else
    const char* variant = "soa";
#endif

    const double nu = (tau - 0.5) / 3.0;
    const double force = 8.0 * nu * u_max / (static_cast<double>(ny) * ny);

    lbm::Grid grid(nx, ny);
    lbm::init_equilibrium(grid, 1.0, 0.0, 0.0);

    // Warm-up: first touches of memory, caches and thread start-up
    // are not part of the measurement.
    for (int t = 0; t < warmup_steps; ++t) {
        time_step(grid, force);
    }

    std::vector<double> mlups;
    for (int r = 0; r < repetitions; ++r) {
        auto start = std::chrono::steady_clock::now();
        for (int t = 0; t < timed_steps; ++t) {
            time_step(grid, force);
        }
        auto stop = std::chrono::steady_clock::now();
        double seconds = std::chrono::duration<double>(stop - start).count();
        mlups.push_back(static_cast<double>(nx) * ny * timed_steps / seconds / 1e6);
    }

    const double mlups_median = median(mlups);
    const double mlups_min = *std::min_element(mlups.begin(), mlups.end());
    const double mlups_max = *std::max_element(mlups.begin(), mlups.end());
    const std::string device = lbm::cpu_name();

    std::printf("# %s, %s, %d x %d, %d threads, %d warm-up + %d x %d timed steps\n",
                device.c_str(), variant, nx, ny, threads, warmup_steps, repetitions, timed_steps);
    std::printf("# MLUPS median %.2f  min %.2f  max %.2f\n", mlups_median, mlups_min, mlups_max);
    std::printf("device,variant,nx,ny,threads,mlups_median,mlups_min,mlups_max\n");
    std::printf("%s,%s,%d,%d,%d,%.2f,%.2f,%.2f\n", device.c_str(), variant, nx, ny, threads,
                mlups_median, mlups_min, mlups_max);
    return 0;
}
