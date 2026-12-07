#!/usr/bin/env bash
# Measures the MPI solver on the CPU with 1, 2 and 4 processes, one thread each,
# and writes results/mpi_cpu_m1.csv. Warm-up, 5 repetitions and median/min/max
# are done inside benchmark_mpi (same rules as benchmark_cpu).
# Usage (from the repository root): scripts/bench_mpi_cpu.sh [build-folder] [n]
set -euo pipefail

BUILD_DIR="${1:-build}"
N="${2:-1024}"
PROCESSES="1 2 4"
CSV="results/mpi_cpu_m1.csv"

cmake --build "$BUILD_DIR" --target benchmark_mpi -j
mkdir -p results

# One thread per process, so the speed-up comes only from MPI.
export OMP_NUM_THREADS=1

# The program prints '#' summary lines, a CSV header and one CSV line.
# The header is written once, then only the data lines are appended.
echo "device,variant,nx,ny,processes,threads,mlups_median,mlups_min,mlups_max" > "$CSV"
for p in $PROCESSES; do
    echo "benchmark_mpi, $p process(es) ..."
    mpirun -np "$p" "$BUILD_DIR/benchmark_mpi" "$N" | tee /dev/stderr | tail -n 1 >> "$CSV"
done

echo
echo "== $CSV"; cat "$CSV"
