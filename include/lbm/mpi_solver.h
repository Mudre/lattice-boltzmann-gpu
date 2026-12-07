#pragma once

#include <mpi.h>

#include "lbm/grid.h"

namespace lbm {

// The MPI type that matches lbm::real, so a message carries exactly the values
// of the grid: MPI_FLOAT in the float build, MPI_DOUBLE otherwise.
#ifdef LBM_FLOAT
const MPI_Datatype mpi_real = MPI_FLOAT;
#else
const MPI_Datatype mpi_real = MPI_DOUBLE;
#endif

// The part of the channel that one MPI process owns: a strip of whole rows.
// The channel is cut in y; every process keeps the full width nx.
//
// Each process stores its strip in a local Grid(nx, rows + 2):
//   local row 0          lower halo: copy of the top row of the process below
//   local rows 1..rows   own rows (global rows y_offset .. y_offset + rows - 1)
//   local row rows + 1   upper halo: copy of the bottom row of the process above
// The halo rows are only read (by streaming), never computed.
struct Strip {
    int rank;          // number of this process (0 .. size-1), rank 0 at the bottom
    int size;          // number of processes
    int y_offset;      // global row of the first own row
    int rows;          // number of own rows
    int below;         // rank of the process below, MPI_PROC_NULL at the bottom wall
    int above;         // rank of the process above, MPI_PROC_NULL at the top wall
    bool wall_bottom;  // true for the first process: the bottom wall is below its strip
    bool wall_top;     // true for the last process: the top wall is above its strip
};

// Splits ny rows over the processes of comm: every process gets ny / size rows,
// the first ny % size processes one more. Needs ny >= size.
Strip make_strip(int ny, MPI_Comm comm);

// BGK collision with Guo forcing in the own rows 1..rows of the local grid
// (in place on local.f). The halo rows are left alone.
void collide_strip(Grid& local, double tau, double fx, double fy);

// Sends the own boundary rows to the neighbours and receives their boundary
// rows into the halo rows. Call it after collide_strip and before stream_strip.
void exchange_halos(Grid& local, const Strip& strip, MPI_Comm comm);

// Pull streaming of the own rows from local.f into local.f_new, then swaps.
// x is periodic. Values that would come from beyond a wall bounce back
// (halfway bounce-back); all other values come from the own rows or a halo row.
void stream_strip(Grid& local, const Strip& strip);

}  // namespace lbm
