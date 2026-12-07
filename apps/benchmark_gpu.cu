// Speed of the GPU solver in MLUPS (million lattice updates per second).
// Usage: benchmark_gpu <bandwidth_gbps> [threads_per_block] [n ...]
//   bandwidth_gbps     measured bandwidth ceiling (best copy kernel result),
//                      the achieved GB/s are given as a percentage of it
//   threads_per_block  multiple of 32 from 32 to 1024 (default: lbm::default_threads_per_block)
//   n ...              edge lengths of the square channel (default: 1024 2048 4096)
// Measures both variants (two_kernels and fused) for every size.
// Prints summary lines starting with '#' per run, then a CSV header and
// one CSV line per size and variant.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "lbm/cpu_solver.h"
#include "lbm/cuda_check.h"
#include "lbm/gpu_solver.h"

namespace {

// Same channel as benchmark_cpu: walls at bottom and top, body force in x.
const double tau = 0.8;
const double u_max = 0.05;

const int warmup_steps = 10;
const int timed_steps = 200;
const int repetitions = 5;  // CLAUDE.md: at least 5 repetitions

// The two ways to do one time step, both measured for every size.
// Bytes moved per cell and time step are a model, not a measurement;
// each value is one lbm::real, 8 bytes as double and 4 bytes as float:
//   two_kernels: collide reads 9 and writes 9, stream reads 9 and
//                writes 9: 2 x (9 + 9) x 8 = 288 (float: 144)
//   fused:       one kernel reads 9 and writes 9: (9 + 9) x 8 = 144 (float: 72)
struct Variant {
    const char* name;
    bool fused;
    double bytes_per_cell_update;
};
const Variant variants[] = {
    {"two_kernels", false, 2.0 * (lbm::Q + lbm::Q) * sizeof(lbm::real)},
    {"fused", true, 1.0 * (lbm::Q + lbm::Q) * sizeof(lbm::real)},
};

// One time step on the GPU in the chosen variant.
void time_step(lbm::GpuSolver& gpu, double force, bool fused) {
    if (fused) {
        gpu.fused_step(tau, force, 0.0, true);
    } else {
        gpu.collide(tau, force, 0.0);
        gpu.stream(true);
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

// Fluid at rest, set up on the CPU and uploaded to the GPU. The CPU grid
// is only needed for this start state, so it lives only inside this
// function and is freed when the GPU has its copy (n = 4096 needs about
// 2.4 GB on the CPU side).
lbm::GpuSolver make_solver(int n, int threads_per_block) {
    lbm::Grid grid(n, n);
    lbm::init_equilibrium(grid, 1.0, 0.0, 0.0);
    return lbm::GpuSolver(grid, threads_per_block);
}

// MLUPS of every repetition for an n x n channel.
std::vector<double> measure(int n, int threads_per_block, bool fused) {
    const double nu = (tau - 0.5) / 3.0;
    const double force = 8.0 * nu * u_max / (static_cast<double>(n) * n);

    lbm::GpuSolver gpu = make_solver(n, threads_per_block);

    // Warm-up: the first kernel launches load the code onto the GPU and
    // are slower; they are not part of the measurement.
    for (int t = 0; t < warmup_steps; ++t) {
        time_step(gpu, force, fused);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // CUDA events are recorded on the GPU itself, so they measure the GPU
    // work and not the time the CPU needs to launch the kernels.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<double> mlups;
    for (int r = 0; r < repetitions; ++r) {
        CUDA_CHECK(cudaEventRecord(start));
        for (int t = 0; t < timed_steps; ++t) {
            time_step(gpu, force, fused);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));  // wait until all steps are done
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        double seconds = ms / 1000.0;
        mlups.push_back(static_cast<double>(n) * n * timed_steps / seconds / 1e6);
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return mlups;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <bandwidth_gbps> [threads_per_block] [n ...]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const double bandwidth_gbps = std::atof(argv[1]);
    const int threads_per_block = (argc > 2) ? std::atoi(argv[2]) : lbm::default_threads_per_block;
    std::vector<int> sizes;
    for (int a = 3; a < argc; ++a) {
        sizes.push_back(std::atoi(argv[a]));
    }
    if (sizes.empty()) {
        sizes = {1024, 2048, 4096};
    }
    if (bandwidth_gbps <= 0.0) {
        std::fprintf(stderr, "bandwidth_gbps must be positive\n");
        return EXIT_FAILURE;
    }
    for (int n : sizes) {
        if (n < 2) {
            std::fprintf(stderr, "every n must be at least 2, got %d\n", n);
            return EXIT_FAILURE;
        }
    }

#ifdef LBM_AOS
    const char* layout = "aos";
#else
    const char* layout = "soa";
#endif
#ifdef LBM_FLOAT
    const char* precision = "float";
#else
    const char* precision = "double";
#endif
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const std::string gpu_name = prop.name;

    std::vector<std::string> csv_lines;
    for (int n : sizes) {
        for (const Variant& variant : variants) {
            std::vector<double> mlups = measure(n, threads_per_block, variant.fused);
            const double mlups_median = median(mlups);
            const double mlups_min = *std::min_element(mlups.begin(), mlups.end());
            const double mlups_max = *std::max_element(mlups.begin(), mlups.end());
            // MLUPS x bytes = million bytes per second; / 1000 gives GB/s.
            const double gbps = mlups_median * variant.bytes_per_cell_update / 1000.0;
            const double percent = 100.0 * gbps / bandwidth_gbps;

            std::printf("# %s, %s, %s, %s, %d x %d, block %d (32 x %d), %d warm-up + %d x %d timed steps\n",
                        gpu_name.c_str(), variant.name, layout, precision, n, n, threads_per_block,
                        threads_per_block / 32, warmup_steps, repetitions, timed_steps);
            std::printf("# MLUPS median %.1f  min %.1f  max %.1f\n", mlups_median, mlups_min,
                        mlups_max);
            std::printf("# bytes per cell update %.0f (model), achieved %.1f GB/s = %.1f %% of %.1f GB/s\n",
                        variant.bytes_per_cell_update, gbps, percent, bandwidth_gbps);

            char line[256];
            std::snprintf(line, sizeof(line), "%s,%s,%s,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%s",
                          gpu_name.c_str(), variant.name, layout, n, threads_per_block,
                          mlups_median, mlups_min, mlups_max, gbps, percent, precision);
            csv_lines.push_back(line);
        }
    }

    std::printf("gpu,variant,layout,n,block,mlups_median,mlups_min,mlups_max,gbps,percent,precision\n");
    for (const std::string& line : csv_lines) {
        std::printf("%s\n", line.c_str());
    }
    return 0;
}
