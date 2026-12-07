// Channel flow (Poiseuille) distributed over MPI processes, one GPU per process.
// Usage: mpirun -np <p> poiseuille_mpi_gpu <ny>
// Same decomposition as poiseuille_mpi (strips in y); each process computes
// its strip with the fused kernel on GPU rank % number of GPUs.
// Rank 0 prints the same output as poiseuille (two '#' lines, then the CSV).

#include <mpi.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "lbm/cpu_solver.h"
#include "lbm/gpu_strip.h"
#include "lbm/mpi_gpu.h"
#include "lbm/mpi_solver.h"
#include "lbm/physics.h"
#include "lbm/poiseuille.h"

namespace {

// u_x of the own rows, read in column x = 0 (same as in poiseuille_mpi).
std::vector<double> own_profile(const lbm::Grid& local, int rows, double fx) {
    std::vector<double> u(rows);
    for (int y = 1; y <= rows; ++y) {
        lbm::real f_cell[lbm::Q];
        for (int i = 0; i < lbm::Q; ++i) {
            f_cell[i] = local.f[lbm::idx(i, 0, y, local.nx, local.ny)];
        }
        u[y - 1] = lbm::moments(f_cell, fx, 0.0).ux;
    }
    return u;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    const MPI_Comm comm = MPI_COMM_WORLD;
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (argc != 2 || std::atoi(argv[1]) < 2) {
        if (rank == 0) {
            std::fprintf(stderr, "usage: mpirun -np <p> %s <ny>   (ny >= 2)\n", argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    const int ny = std::atoi(argv[1]);
    const int gpu_count = lbm::select_gpu(rank);  // before any GPU memory is allocated
    const int gpus_used = std::min(size, gpu_count);  // more processes than GPUs share them
    const lbm::ChannelParams p = lbm::channel_params(ny);
    const lbm::Strip strip = lbm::make_strip(ny, comm);

    // Start state on the CPU (own rows and halos), then uploaded to the GPU.
    lbm::Grid local(p.nx, strip.rows + 2);
    lbm::init_equilibrium(local, 1.0, 0.0, 0.0);
    lbm::GpuStrip gpu(local, strip.wall_bottom, strip.wall_top);

    long steps = 0;
    bool converged = false;
    std::vector<double> u = own_profile(local, strip.rows, p.force);
    // The fused kernel pulls from the halo rows, so they must be filled
    // before the first step.
    lbm::exchange_halos_gpu(gpu, strip, comm);
    while (steps < p.max_steps) {
        gpu.fused_step(p.tau, p.force, 0.0);  // stream + collide in one kernel
        ++steps;

        // One exchange per step: the new boundary rows go into the halos.
        // They serve twice: for the extra streaming below and for the next
        // fused_step (nothing changes the state in between).
        lbm::exchange_halos_gpu(gpu, strip, comm);
        if (steps % p.check_every != 0) {
            continue;  // only in float: compare u every check_every steps
        }

        // The state holds post-collision values. As in run_poiseuille_gpu,
        // stream a copy to read u before the collision.
        gpu.download_pre_collision(local);

        // The largest change over all processes decides, so all stop together.
        std::vector<double> u_next = own_profile(local, strip.rows, p.force);
        double change = lbm::max_change(u_next, u) / p.check_every;  // per step
        MPI_Allreduce(MPI_IN_PLACE, &change, 1, MPI_DOUBLE, MPI_MAX, comm);
        u = u_next;
        if (change < p.tolerance) {
            converged = true;
            break;
        }
    }

    // Collect the whole profile on rank 0 (same as poiseuille_mpi).
    std::vector<int> counts(size);
    std::vector<int> offsets(size);
    MPI_Gather(&strip.rows, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
    MPI_Gather(&strip.y_offset, 1, MPI_INT, offsets.data(), 1, MPI_INT, 0, comm);
    std::vector<double> u_global(rank == 0 ? ny : 0);
    MPI_Gatherv(u.data(), strip.rows, MPI_DOUBLE, u_global.data(), counts.data(),
                offsets.data(), MPI_DOUBLE, 0, comm);

    if (rank == 0) {
        lbm::PoiseuilleResult r;
        r.ny = ny;
        r.steps = steps;
        r.converged = converged;
        r.u_numerical = u_global;
        lbm::compare_with_exact(r, p);

        std::printf("# ny=%d processes=%d gpus=%d steps=%ld converged=%s\n", r.ny, size, gpus_used,
                    r.steps, r.converged ? "yes" : "no");
        std::printf("# l2_error=%.6e\n", r.l2_error);
        std::printf("y,u_numerical,u_exact\n");
        for (int y = 0; y < r.ny; ++y) {
            std::printf("%d,%.12e,%.12e\n", y, r.u_numerical[y], r.u_exact[y]);
        }
    }
    MPI_Finalize();
    return converged ? EXIT_SUCCESS : EXIT_FAILURE;
}
