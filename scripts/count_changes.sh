#!/usr/bin/env bash
# Counts how many lines of solver code each programming model needs on top
# of the serial C++ version.
#
# Counting rule
#   - Only solver code counts: the files that compute a time step. Tests,
#     programs in apps/ (benchmarks), CMake, scripts and the notebook do not.
#   - Blank lines and lines that hold only a comment (starting with //) do
#     not count; every other line counts once.
#   - The serial version is src/cpu_solver.cpp without its "#pragma omp" lines.
#   - OpenMP:  the "#pragma omp" lines in src/cpu_solver.cpp.
#   - CUDA:    every line of the files that exist only for the GPU
#              (src/gpu_solver.cu, include/lbm/gpu_solver.h,
#              include/lbm/device_buffer.h, include/lbm/cuda_check.h),
#              plus the lines in the shared headers that mention LBM_HD or
#              __CUDACC__ (the macro and the functions marked with it).
#              gpu_solver.cu holds both CUDA variants (two kernels and fused)
#              and the mass reduction, so both variants get this one number.
#   - OpenACC: the lines of src/acc_solver.cpp that are new or changed
#              compared with the serial version (diff), plus every line of
#              include/lbm/acc_solver.h, plus "#pragma acc" lines in the
#              shared headers. acc_solver.cpp holds both OpenACC variants
#              (two loops and fused), so both get this one number.
#   - MPI (CPU): every line of the files that exist only for MPI
#              (src/mpi_solver.cpp, include/lbm/mpi_solver.h), plus the
#              function pull_cell_strip in physics.h (streaming for a strip).
#   - MPI + GPU: the CUDA number (the GPU solver is needed) plus the MPI (CPU)
#              number (the strips and make_strip are reused) plus every line of
#              the files for strips on the GPU (src/gpu_strip.cu,
#              include/lbm/gpu_strip.h, src/mpi_gpu.cpp, include/lbm/mpi_gpu.h).
#              pull_cell_strip is counted only once, under MPI (CPU), even
#              though it is marked LBM_HD.
#
# Usage: scripts/count_changes.sh      (from any folder)
# Output: CSV lines "model,changed_lines".

set -euo pipefail
cd "$(dirname "$0")/.."

# Reads lines on stdin and prints only the code lines (no blank lines, no
# comment-only lines).
code_lines() {
    grep -v -E '^[[:space:]]*$' | grep -v -E '^[[:space:]]*//' || true
}

count() {
    code_lines | wc -l | tr -d ' '
}

shared_headers=$(ls include/lbm/*.h | grep -v -E 'gpu_solver.h|device_buffer.h|cuda_check.h|acc_solver.h|mpi_solver.h|gpu_strip.h|mpi_gpu.h')

serial=$(mktemp)
trap 'rm -f "$serial"' EXIT
grep -v '#pragma omp' src/cpu_solver.cpp > "$serial"

openmp=$(grep '#pragma omp' src/cpu_solver.cpp | count)

cuda_files=$(cat src/gpu_solver.cu include/lbm/gpu_solver.h include/lbm/device_buffer.h \
                 include/lbm/cuda_check.h | count)
cuda_shared=$(cat $shared_headers | code_lines | grep -E 'LBM_HD|__CUDACC__' \
                  | grep -v 'pull_cell_strip' | wc -l | tr -d ' ')
cuda=$((cuda_files + cuda_shared))

# diff prints new or changed lines of the second file with a leading "> ".
# It returns 1 when the files differ, which is expected here.
acc_diff=$({ diff "$serial" src/acc_solver.cpp || true; } | grep '^> ' | sed 's/^> //' | count)
acc_header=$(count < include/lbm/acc_solver.h)
acc_shared=$(cat $shared_headers | code_lines | grep -c '#pragma acc' || true)
openacc=$((acc_diff + acc_header + acc_shared))

# pull_cell_strip: from its first line to the closing brace at the start of a line.
strip_rule=$(awk '/inline void pull_cell_strip/ {on = 1} on {print} on && /^}/ {on = 0}' \
                 include/lbm/physics.h | count)
mpi_cpu=$(( $(cat src/mpi_solver.cpp include/lbm/mpi_solver.h | count) + strip_rule ))
mpi_gpu_files=$(cat src/gpu_strip.cu include/lbm/gpu_strip.h src/mpi_gpu.cpp \
                    include/lbm/mpi_gpu.h | count)
mpi_gpu=$((cuda + mpi_cpu + mpi_gpu_files))

echo "model,changed_lines"
echo "serial,0"
echo "openmp,$openmp"
echo "cuda,$cuda"
echo "openacc,$openacc"
echo "mpi_cpu,$mpi_cpu"
echo "mpi_gpu,$mpi_gpu"
