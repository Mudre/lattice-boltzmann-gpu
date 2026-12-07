// Speed of the MPI solver in MLUPS (million lattice updates per second).
// Usage: mpirun -np <p> benchmark_mpi [n]   square channel n x n, default 1024
// The channel is cut into p strips in y (one per process).
// Rank 0 prints summary lines starting with '#', then a CSV header and one CSV line.

#include <mpi.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "lbm/cpu_info.h"
#include "lbm/cpu_solver.h"
#include "lbm/mpi_solver.h"

namespace {

// Same channel as benchmark_cpu: walls at bottom and top, body force in x.
const double tau = 0.8;
const double u_max = 0.05;

void time_step(lbm::Grid& local, const lbm::Strip& strip, double force, MPI_Comm comm) {
    lbm::collide_strip(local, tau, force, 0.0);
    lbm::exchange_halos(local, strip, comm);
    lbm::stream_strip(local, strip);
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
    MPI_Init(&argc, &argv);
    const MPI_Comm comm = MPI_COMM_WORLD;
    int rank = 0;
    int processes = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &processes);

    const int n = (argc > 1) ? std::atoi(argv[1]) : 1024;
    if (n < 2) {
        if (rank == 0) {
            std::fprintf(stderr, "usage: mpirun -np <p> %s [n]   (n >= 2)\n", argv[0]);
        }
        MPI_Finalize();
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

    const lbm::Strip strip = lbm::make_strip(ny, comm);
    lbm::Grid local(nx, strip.rows + 2);
    lbm::init_equilibrium(local, 1.0, 0.0, 0.0);

    // Warm-up: first touches of memory, caches and the first MPI messages
    // are not part of the measurement.
    for (int t = 0; t < warmup_steps; ++t) {
        time_step(local, strip, force, comm);
    }

    std::vector<double> mlups;
    for (int r = 0; r < repetitions; ++r) {
        MPI_Barrier(comm);  // all processes start the clock together
        const double start = MPI_Wtime();
        for (int t = 0; t < timed_steps; ++t) {
            time_step(local, strip, force, comm);
        }
        double seconds = MPI_Wtime() - start;
        // The step is only done when the slowest process is done.
        MPI_Allreduce(MPI_IN_PLACE, &seconds, 1, MPI_DOUBLE, MPI_MAX, comm);
        mlups.push_back(static_cast<double>(nx) * ny * timed_steps / seconds / 1e6);
    }

    if (rank == 0) {
        const double mlups_median = median(mlups);
        const double mlups_min = *std::min_element(mlups.begin(), mlups.end());
        const double mlups_max = *std::max_element(mlups.begin(), mlups.end());
        const std::string device = lbm::cpu_name();

        std::printf("# %s, %s, %d x %d, %d processes x %d threads, %d warm-up + %d x %d timed "
                    "steps\n",
                    device.c_str(), variant, nx, ny, processes, threads, warmup_steps,
                    repetitions, timed_steps);
        std::printf("# MLUPS median %.2f  min %.2f  max %.2f\n", mlups_median, mlups_min,
                    mlups_max);
        std::printf("device,variant,nx,ny,processes,threads,mlups_median,mlups_min,mlups_max\n");
        std::printf("%s,%s,%d,%d,%d,%d,%.2f,%.2f,%.2f\n", device.c_str(), variant, nx, ny,
                    processes, threads, mlups_median, mlups_min, mlups_max);
    }
    MPI_Finalize();
    return EXIT_SUCCESS;
}
