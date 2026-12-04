#!/usr/bin/env bash
# Measures the CPU solver and the CPU memory bandwidth with 1, 2, 4 and 8
# OpenMP threads and writes the CSV files to results/.
# Usage (from the repository root): scripts/bench_cpu.sh [build-folder] [n]
set -euo pipefail

BUILD_DIR="${1:-build}"
N="${2:-1024}"
THREADS="1 2 4 8"
CPU_CSV="results/cpu_m1.csv"
BW_CSV="results/bandwidth_m1.csv"

# Make sure both programs are up to date.
cmake --build "$BUILD_DIR" --target benchmark_cpu stream -j

mkdir -p results

# Each program prints '#' summary lines, a CSV header and one CSV line.
# The header is written once, then only the data lines are appended.
echo "device,variant,nx,ny,threads,mlups_median,mlups_min,mlups_max" > "$CPU_CSV"
echo "device,method,threads,bytes,gbps_best" > "$BW_CSV"

for t in $THREADS; do
    echo "solver, $t thread(s) ..."
    OMP_NUM_THREADS=$t "$BUILD_DIR/benchmark_cpu" "$N" | tee /dev/stderr | tail -n 1 >> "$CPU_CSV"
done

for t in $THREADS; do
    echo "stream, $t thread(s) ..."
    OMP_NUM_THREADS=$t "$BUILD_DIR/stream" | tee /dev/stderr | tail -n 1 >> "$BW_CSV"
done

echo
echo "== $CPU_CSV"; cat "$CPU_CSV"
echo "== $BW_CSV";  cat "$BW_CSV"
