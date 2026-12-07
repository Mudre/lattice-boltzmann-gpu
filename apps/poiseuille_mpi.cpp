// Channel flow (Poiseuille) distributed over MPI processes, strips in y.
// Usage: mpirun -np <p> poiseuille_mpi <ny>
// Same physics, start state and stop rule as the single-process program
// poiseuille; rank 0 prints the same output (two '#' lines, then the CSV).

#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "lbm/cpu_solver.h"
#include "lbm/mpi_solver.h"
#include "lbm/physics.h"
#include "lbm/poiseuille.h"

namespace {

// u_x of the own rows, read in column x = 0 (like lbm::velocity_profile,
// but without the halo rows).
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
    MPI_Comm_rank(comm, &rank);

    if (argc != 2 || std::atoi(argv[1]) < 2) {
        if (rank == 0) {
            std::fprintf(stderr, "usage: mpirun -np <p> %s <ny>   (ny >= 2)\n", argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    const int ny = std::atoi(argv[1]);
    const lbm::ChannelParams p = lbm::channel_params(ny);
    const lbm::Strip strip = lbm::make_strip(ny, comm);

    // Local grid: own rows plus one halo row below and one above.
    lbm::Grid local(p.nx, strip.rows + 2);
    lbm::init_equilibrium(local, 1.0, 0.0, 0.0);  // fluid at rest, halo rows included

    long steps = 0;
    bool converged = false;
    std::vector<double> u = own_profile(local, strip.rows, p.force);
    while (steps < p.max_steps) {
        lbm::collide_strip(local, p.tau, p.force, 0.0);
        lbm::exchange_halos(local, strip, comm);
        lbm::stream_strip(local, strip);
        ++steps;
        if (steps % p.check_every != 0) {
            continue;  // only in float: compare u every check_every steps
        }

        // Each process knows only the change in its own rows. The largest
        // change over all processes decides, so all of them stop together.
        std::vector<double> u_next = own_profile(local, strip.rows, p.force);
        double change = lbm::max_change(u_next, u) / p.check_every;  // per step
        MPI_Allreduce(MPI_IN_PLACE, &change, 1, MPI_DOUBLE, MPI_MAX, comm);
        u = u_next;
        if (change < p.tolerance) {
            converged = true;
            break;
        }
    }

    // Collect the whole profile on rank 0: every process sends its rows,
    // rank 0 puts them at their global position y_offset.
    int size = 1;
    MPI_Comm_size(comm, &size);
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

        std::printf("# ny=%d processes=%d steps=%ld converged=%s\n", r.ny, size, r.steps,
                    r.converged ? "yes" : "no");
        std::printf("# l2_error=%.6e\n", r.l2_error);
        std::printf("y,u_numerical,u_exact\n");
        for (int y = 0; y < r.ny; ++y) {
            std::printf("%d,%.12e,%.12e\n", y, r.u_numerical[y], r.u_exact[y]);
        }
    }
    MPI_Finalize();
    return converged ? EXIT_SUCCESS : EXIT_FAILURE;
}
