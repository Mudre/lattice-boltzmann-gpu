// MPI part of the GPU version. Compiled by the C++ compiler, not by nvcc:
// MPI's compiler options are meant for the C++ compiler, and this file only
// calls ordinary CUDA runtime functions (no kernels).

#include "lbm/mpi_gpu.h"

#include <cstdio>
#include <vector>

#include <cuda_runtime.h>

#include "lbm/cuda_check.h"

namespace lbm {

int select_gpu(int rank) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) {
        std::fprintf(stderr, "rank %d: no GPU found\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // Must come before the first GPU memory is allocated: every later CUDA
    // call of this process goes to this GPU.
    CUDA_CHECK(cudaSetDevice(rank % count));
    return count;
}

void exchange_halos_gpu(GpuStrip& gpu, const Strip& strip, MPI_Comm comm) {
    const int count = Q * gpu.nx();  // one packed row: 9 values per cell
    const int bottom_own_row = 1;
    const int top_own_row = strip.rows;
    const int lower_halo = 0;
    const int upper_halo = strip.rows + 1;
    std::vector<double> send(count);
    std::vector<double> receive(count);

    // Same two MPI_Sendrecv calls as exchange_halos on the CPU (mpi_solver.cpp),
    // only the rows come from and go to the GPU. A row is copied only if a
    // neighbour on that side wants it: at a wall nothing is sent or received.

    // 1) Upwards: my top row to the process above, the top row of the process
    //    below into my lower halo.
    if (strip.above != MPI_PROC_NULL) {
        gpu.download_row(top_own_row, send);
    }
    MPI_Sendrecv(send.data(), count, MPI_DOUBLE, strip.above, 0,
                 receive.data(), count, MPI_DOUBLE, strip.below, 0,
                 comm, MPI_STATUS_IGNORE);
    if (strip.below != MPI_PROC_NULL) {
        gpu.upload_row(lower_halo, receive);
    }

    // 2) Downwards: my bottom row to the process below, the bottom row of the
    //    process above into my upper halo.
    if (strip.below != MPI_PROC_NULL) {
        gpu.download_row(bottom_own_row, send);
    }
    MPI_Sendrecv(send.data(), count, MPI_DOUBLE, strip.below, 1,
                 receive.data(), count, MPI_DOUBLE, strip.above, 1,
                 comm, MPI_STATUS_IGNORE);
    if (strip.above != MPI_PROC_NULL) {
        gpu.upload_row(upper_halo, receive);
    }
}

}  // namespace lbm
