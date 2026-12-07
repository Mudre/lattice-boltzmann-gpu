// Speed of the MPI + GPU solver (fused kernel, one GPU per process) in MLUPS,
// and the time the halo exchange takes.
// Usage: mpirun -np <p> benchmark_mpi_gpu <nx> <ny> [threads_per_block]
//   nx x ny is the whole channel; it is cut into p strips in y.
//   Strong scaling: same nx, ny for p = 1 and 2. Weak scaling: ny grows with p.
// Rank 0 prints summary lines starting with '#', then a CSV header and one CSV line.

#include <mpi.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "lbm/cpu_solver.h"
#include "lbm/cuda_check.h"
#include "lbm/gpu_strip.h"
#include "lbm/mpi_gpu.h"
#include "lbm/mpi_solver.h"

namespace {

// Same channel as the other benchmarks: walls at bottom and top, body force in x.
const double tau = 0.8;
const double u_max = 0.05;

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
    MPI_Init(&argc, &argv);
    const MPI_Comm comm = MPI_COMM_WORLD;
    int rank = 0;
    int processes = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &processes);

    if (argc < 3 || std::atoi(argv[1]) < 2 || std::atoi(argv[2]) < 2) {
        if (rank == 0) {
            std::fprintf(stderr, "usage: mpirun -np <p> %s <nx> <ny> [threads_per_block]\n",
                         argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    const int nx = std::atoi(argv[1]);
    const int ny = std::atoi(argv[2]);
    const int threads = (argc > 3) ? std::atoi(argv[3]) : lbm::default_threads_per_block;
    const int warmup_steps = 10;
    const int timed_steps = 200;
    const int repetitions = 5;  // CLAUDE.md: at least 5 repetitions

    const int gpu_count = lbm::select_gpu(rank);
    const int gpus_used = std::min(processes, gpu_count);
    const double nu = (tau - 0.5) / 3.0;
    const double force = 8.0 * nu * u_max / (static_cast<double>(ny) * ny);

    const lbm::Strip strip = lbm::make_strip(ny, comm);
    // Start state on the CPU (own rows and halos), then uploaded to the GPU.
    lbm::Grid local(nx, strip.rows + 2);
    lbm::init_equilibrium(local, 1.0, 0.0, 0.0);
    lbm::GpuStrip gpu(local, strip.wall_bottom, strip.wall_top, threads);

    // One time step, with the exchange timed on its own. synchronize() waits
    // for the fused kernel, so the next exchange does not start its clock
    // while the GPU is still computing.
    double exchange_seconds = 0.0;
    auto time_step = [&]() {
        const double start = MPI_Wtime();
        lbm::exchange_halos_gpu(gpu, strip, comm);
        exchange_seconds += MPI_Wtime() - start;
        gpu.fused_step(tau, force, 0.0);
        gpu.synchronize();
    };

    // Warm-up: first kernel launches, first MPI messages.
    for (int t = 0; t < warmup_steps; ++t) {
        time_step();
    }

    std::vector<double> mlups;
    std::vector<double> step_ms;
    std::vector<double> exchange_ms;
    std::vector<double> exchange_percent;
    for (int r = 0; r < repetitions; ++r) {
        MPI_Barrier(comm);  // all processes start the clock together
        exchange_seconds = 0.0;
        const double start = MPI_Wtime();
        for (int t = 0; t < timed_steps; ++t) {
            time_step();
        }
        double seconds = MPI_Wtime() - start;
        // The step is only done when the slowest process is done; the
        // exchange share is taken from the process that waited longest.
        MPI_Allreduce(MPI_IN_PLACE, &seconds, 1, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(MPI_IN_PLACE, &exchange_seconds, 1, MPI_DOUBLE, MPI_MAX, comm);
        mlups.push_back(static_cast<double>(nx) * ny * timed_steps / seconds / 1e6);
        step_ms.push_back(1000.0 * seconds / timed_steps);
        exchange_ms.push_back(1000.0 * exchange_seconds / timed_steps);
        exchange_percent.push_back(100.0 * exchange_seconds / seconds);
    }

    if (rank == 0) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        const double mlups_median = median(mlups);
        const double mlups_min = *std::min_element(mlups.begin(), mlups.end());
        const double mlups_max = *std::max_element(mlups.begin(), mlups.end());

        std::printf("# %s, fused, %d x %d, %d processes on %d GPUs, block %d, "
                    "%d warm-up + %d x %d timed steps\n",
                    prop.name, nx, ny, processes, gpus_used, threads, warmup_steps,
                    repetitions, timed_steps);
        std::printf("# MLUPS median %.1f  min %.1f  max %.1f\n", mlups_median, mlups_min,
                    mlups_max);
        std::printf("# time per step %.3f ms, exchange %.3f ms = %.1f %% (medians)\n",
                    median(step_ms), median(exchange_ms), median(exchange_percent));
        std::printf("gpu,processes,gpus,nx,ny,mlups_median,mlups_min,mlups_max,step_ms,"
                    "exchange_ms,exchange_percent\n");
        std::printf("%s,%d,%d,%d,%d,%.1f,%.1f,%.1f,%.3f,%.3f,%.1f\n", prop.name, processes,
                    gpus_used, nx, ny, mlups_median, mlups_min, mlups_max, median(step_ms),
                    median(exchange_ms), median(exchange_percent));
    }
    MPI_Finalize();
    return EXIT_SUCCESS;
}
