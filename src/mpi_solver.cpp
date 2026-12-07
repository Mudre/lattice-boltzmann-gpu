#include "lbm/mpi_solver.h"

#include <cstdio>
#include <utility>
#include <vector>

#include "lbm/physics.h"

namespace lbm {

Strip make_strip(int ny, MPI_Comm comm) {
    Strip s;
    MPI_Comm_rank(comm, &s.rank);
    MPI_Comm_size(comm, &s.size);
    if (ny < s.size) {
        if (s.rank == 0) {
            std::fprintf(stderr, "ny = %d is smaller than the number of processes %d\n", ny,
                         s.size);
        }
        MPI_Abort(comm, 1);
    }
    // Spread the rows as evenly as possible: the first (ny % size) processes
    // get one row more than the others.
    const int base = ny / s.size;
    const int extra = ny % s.size;
    s.rows = base + (s.rank < extra ? 1 : 0);
    s.y_offset = s.rank * base + (s.rank < extra ? s.rank : extra);

    // The channel has walls at the bottom and top, so it is not periodic in y:
    // the first and the last process have no neighbour on their wall side.
    // MPI_PROC_NULL makes MPI_Sendrecv skip that side.
    s.below = (s.rank > 0) ? s.rank - 1 : MPI_PROC_NULL;
    s.above = (s.rank < s.size - 1) ? s.rank + 1 : MPI_PROC_NULL;
    s.wall_bottom = (s.rank == 0);
    s.wall_top = (s.rank == s.size - 1);
    return s;
}

// Same loop as lbm::collide, but only over the own rows 1..rows: the halo rows
// hold copies of the neighbours' rows, which the neighbours collide themselves.
void collide_strip(Grid& local, double tau, double fx, double fy) {
    const int nx = local.nx;
    const int ny = local.ny;  // rows + 2
    for (int y = 1; y <= ny - 2; ++y) {
        for (int x = 0; x < nx; ++x) {
            double f_cell[Q];
            for (int i = 0; i < Q; ++i) {
                f_cell[i] = local.f[idx(i, x, y, nx, ny)];
            }
            collide_cell(f_cell, tau, fx, fy);
            for (int i = 0; i < Q; ++i) {
                local.f[idx(i, x, y, nx, ny)] = f_cell[i];
            }
        }
    }
}

namespace {

// Copies all 9 values of every cell in local row y into one contiguous buffer,
// so a whole row goes out in a single message.
void pack_row(const Grid& local, int y, std::vector<double>& buffer) {
    for (int i = 0; i < Q; ++i) {
        for (int x = 0; x < local.nx; ++x) {
            buffer[static_cast<std::size_t>(i) * local.nx + x] =
                local.f[idx(i, x, y, local.nx, local.ny)];
        }
    }
}

// The reverse of pack_row: writes a received buffer into local row y.
void unpack_row(Grid& local, int y, const std::vector<double>& buffer) {
    for (int i = 0; i < Q; ++i) {
        for (int x = 0; x < local.nx; ++x) {
            local.f[idx(i, x, y, local.nx, local.ny)] =
                buffer[static_cast<std::size_t>(i) * local.nx + x];
        }
    }
}

}  // namespace

void exchange_halos(Grid& local, const Strip& strip, MPI_Comm comm) {
    const int count = Q * local.nx;  // 9 values per cell, one whole row
    const int top_own_row = strip.rows;
    const int upper_halo = strip.rows + 1;
    const int lower_halo = 0;
    const int bottom_own_row = 1;
    std::vector<double> send(count);
    std::vector<double> receive(count);

    // MPI_Sendrecv sends and receives in one call. Because every process sends
    // and receives at the same time, no process waits for another one forever
    // (that could happen with a plain MPI_Send followed by MPI_Recv).
    // With MPI_PROC_NULL as partner nothing is sent or received, and the
    // buffer stays unchanged: then we must not unpack it.

    // 1) Upwards: my top row goes to the process above,
    //    and the process below sends me its top row for my lower halo.
    pack_row(local, top_own_row, send);
    MPI_Sendrecv(send.data(), count, MPI_DOUBLE, strip.above, 0,
                 receive.data(), count, MPI_DOUBLE, strip.below, 0,
                 comm, MPI_STATUS_IGNORE);
    if (strip.below != MPI_PROC_NULL) {
        unpack_row(local, lower_halo, receive);
    }

    // 2) Downwards: my bottom row goes to the process below,
    //    and the process above sends me its bottom row for my upper halo.
    pack_row(local, bottom_own_row, send);
    MPI_Sendrecv(send.data(), count, MPI_DOUBLE, strip.below, 1,
                 receive.data(), count, MPI_DOUBLE, strip.above, 1,
                 comm, MPI_STATUS_IGNORE);
    if (strip.above != MPI_PROC_NULL) {
        unpack_row(local, upper_halo, receive);
    }
}

// Same rule as pull_cell in physics.h:
//   f_new(i, x, y) = f(i, x - cx[i], y - cy[i])
// The only difference is where the walls are. pull_cell puts them at the edge
// of the grid, but here the edge rows are halo rows. A wall exists only below
// the first process (below local row 1) and above the last process (above
// local row rows). Everywhere else the neighbour row is a real row: an own
// row or a halo row that holds the neighbour's values.
void stream_strip(Grid& local, const Strip& strip) {
    const int nx = local.nx;
    const int ny = local.ny;  // rows + 2
    const int lower_halo = 0;
    const int upper_halo = strip.rows + 1;
    for (int y = 1; y <= strip.rows; ++y) {
        for (int x = 0; x < nx; ++x) {
            for (int i = 0; i < Q; ++i) {
                const int x_from = wrap(x - cx(i), nx);
                const int y_from = y - cy(i);
                const bool from_wall = (strip.wall_bottom && y_from == lower_halo) ||
                                       (strip.wall_top && y_from == upper_halo);
                if (from_wall) {
                    // Halfway bounce-back: the value this cell sent towards
                    // the wall comes back in the opposite direction.
                    local.f_new[idx(i, x, y, nx, ny)] = local.f[idx(opposite(i), x, y, nx, ny)];
                } else {
                    local.f_new[idx(i, x, y, nx, ny)] = local.f[idx(i, x_from, y_from, nx, ny)];
                }
            }
        }
    }
    std::swap(local.f, local.f_new);
}

}  // namespace lbm
