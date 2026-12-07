#pragma once

#include <mpi.h>

#include "lbm/gpu_strip.h"
#include "lbm/mpi_solver.h"

namespace lbm {

// Chooses the GPU for this process: rank % number of GPUs. With 2 GPUs,
// rank 0 gets GPU 0 and rank 1 gets GPU 1; with 1 GPU all processes share it.
// Returns the number of GPUs in the machine.
int select_gpu(int rank);

// Halo exchange for a strip on the GPU, through CPU memory (no CUDA-aware MPI):
//   1. copy the own boundary rows GPU -> CPU,
//   2. exchange them with the neighbours (MPI_Sendrecv, as on the CPU),
//   3. copy the received rows CPU -> GPU into the halo rows.
// Call it before every fused_step: the fused kernel pulls from the halo rows.
void exchange_halos_gpu(GpuStrip& gpu, const Strip& strip, MPI_Comm comm);

}  // namespace lbm
