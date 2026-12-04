// CPU memory bandwidth, following the idea of the STREAM benchmark (triad):
//   a[i] = b[i] + s * c[i]
// Per element it reads b and c and writes a: 3 x 8 = 24 bytes.
// Runs 10 times and reports the fastest run (the bandwidth ceiling).
// The number of threads comes from OMP_NUM_THREADS.
// Prints summary lines starting with '#', then a CSV header and one CSV line.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "lbm/cpu_info.h"

int main() {
    const long n = 20000000;  // 20 million doubles = 160 MB per array,
                              // far larger than any CPU cache
    const int runs = 10;
    const double s = 3.0;

#ifdef _OPENMP
    const int threads = omp_get_max_threads();
#else
    const int threads = 1;
#endif

    std::vector<double> a(n), b(n), c(n);
    // Fill the arrays with the same threads that later use them, so every
    // thread's part of memory is already set up before the timing starts.
#pragma omp parallel for
    for (long i = 0; i < n; ++i) {
        a[i] = 0.0;
        b[i] = 1.0;
        c[i] = 2.0;
    }

    double best_seconds = 1e30;
    for (int r = 0; r < runs; ++r) {
        auto start = std::chrono::steady_clock::now();
#pragma omp parallel for
        for (long i = 0; i < n; ++i) {
            a[i] = b[i] + s * c[i];
        }
        auto stop = std::chrono::steady_clock::now();
        best_seconds = std::min(best_seconds, std::chrono::duration<double>(stop - start).count());
    }

    const double bytes = 24.0 * n;  // read b, read c, write a
    const double gbps_best = bytes / best_seconds / 1e9;
    const std::string device = lbm::cpu_name();

    // Use the result, so the compiler cannot skip the loop. Expected: 1 + 3*2 = 7.
    std::printf("# check a[0] = %.1f (expected 7.0)\n", a[0]);
    std::printf("# %s, triad, %d threads, best of %d runs: %.1f GB/s\n",
                device.c_str(), threads, runs, gbps_best);
    std::printf("device,method,threads,bytes,gbps_best\n");
    std::printf("%s,stream_triad,%d,%.0f,%.1f\n", device.c_str(), threads, bytes, gbps_best);
    return 0;
}
