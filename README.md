# lattice-boltzmann-gpu

A D2Q9 lattice Boltzmann fluid solver in C++17 (BGK collision, Guo forcing, halfway
bounce-back walls) that runs serially, with OpenMP, CUDA, OpenACC and MPI across GPUs,
validated against the exact channel flow and measured against the measured memory bandwidth.

- **422.3 MLUPS** on one Tesla T4 with the fused CUDA kernel, against 4.44 MLUPS for
  serial C++ on an Apple M1 (1024 x 1024 channel).
- **1.94x speedup** on two Tesla T4 (4096 x 4096, 97 % efficiency); the halo exchange
  through the CPU takes 2.6 % of a time step.
- **86.8 %**: how busy the FP64 pipeline of the T4 is in the collision kernel. On this GPU
  the solver is limited by double-precision arithmetic, not by memory bandwidth; in float
  the fused kernel reaches 3060.7 MLUPS and 96.0 % of the bandwidth, but loses accuracy.

Blog post: [What is my GPU waiting for?](https://mudre.github.io/lattice-boltzmann-gpu/)

## Contents

- [Validation](#validation)
- [Programming models compared](#programming-models-compared)
- [GPU details: two kernels vs fused, SoA vs AoS, block size](#gpu-details)
- [Nsight Compute](#nsight-compute)
- [Roofline](#roofline)
- [double vs float](#double-vs-float)
- [MPI](#mpi)
- [How we measure](#how-we-measure)
- [Reproduce](#reproduce)
- [Conclusion](#conclusion)
- [Next ideas](#next-ideas)

## Validation

Test case: flow between two walls driven by a constant body force (Poiseuille flow),
periodic along the channel. The exact solution is a parabola.

| Velocity profile, ny = 32 | Convergence of the error |
|---|---|
| ![Poiseuille profile](results/poiseuille_profile_ny32.png) | ![Poiseuille convergence](results/poiseuille_convergence.png) |

Relative L2 error against the exact profile (`results/poiseuille_convergence.csv`, Apple M1):

| ny (cells across) | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| L2 error | 2.781390e-03 | 6.953687e-04 | 1.739101e-04 | 4.374907e-05 |

The fitted slope is -2.00: the solver is second-order accurate.

The other versions are checked against the CPU solver (`results/gpu_verification.md`):

- CUDA on a Tesla T4: the same channel converges after the same 18377 steps with the same
  error 6.953687e-04 as on the CPU (ny = 32). `compute-sanitizer` finds 0 memory errors
  and 0 race hazards.
- OpenACC: compared with the CPU solver by the test program `acc_tests` (both variants).
- MPI on two Tesla T4: the profile with 2 processes differs from 1 process by 0.000e+00.

## Programming models compared

All at 1024 x 1024, SoA layout, double precision (`results/comparison.csv`). The float
build is compared separately in [double vs float](#double-vs-float), because it trades
accuracy for speed.
"% of bandwidth" divides the bytes the solver moves (model: 288 bytes per cell update
for two passes over the data, 144 for the fused kernel) by the measured bandwidth of the
device: 58.0 GB/s on the Apple M1 (STREAM triad) and 229.5 GB/s on the Tesla T4
(copy kernel), twice that for two T4. "Changed lines" counts new or changed lines of solver
code compared with the serial version (`scripts/count_changes.sh`).

| Variant | Device | Setting | MLUPS (median) | % of bandwidth | Changed lines |
|---|---|---|---|---|---|
| serial C++ | Apple M1 | 1 thread | 4.44 | 2.2 | 0 |
| OpenMP | Apple M1 | 8 threads | 19.52 | 9.7 | 2 |
| CUDA two kernels | Tesla T4 | block 64 | 331.10 | 41.5 | 248 |
| CUDA fused | Tesla T4 | block 64 | 422.30 | 26.5 | 248 |
| OpenACC | Tesla T4 | nvc++ -acc | 330.05 | 41.4 | 48 |
| OpenACC fused | Tesla T4 | nvc++ -acc | 420.07 | 26.4 | 48 |
| MPI (CPU) | Apple M1 | 4 processes x 1 thread | 18.03 | 9.0 | 132 |
| MPI 2 x T4 fused | Tesla T4 | 2 GPUs, halo via host | 722.50 | 22.7 | 574 |

![Programming models compared](results/comparison.png)

OpenACC reaches the speed of hand-written CUDA for the same method with far fewer
changed lines.

## GPU details

Tesla T4, block 64, latest runs (`results/gpu_tesla_t4.csv`).

### Two kernels vs fused

The two-kernel version runs collision and streaming as separate kernels, so every value is
read and written twice per step (288 bytes per cell update). The fused kernel pulls,
collides and writes in one pass (144 bytes).

| Channel | Two kernels (SoA) | Fused (SoA) |
|---|---|---|
| 1024 x 1024 | 331.1 MLUPS | 422.3 MLUPS |
| 4096 x 4096 | 323.5 MLUPS | 413.6 MLUPS |

Fused is faster, but it uses only 26.5 % of the bandwidth: see [Nsight Compute](#nsight-compute).

### SoA vs AoS

Structure of arrays (SoA, all f_0, then all f_1, ...) against array of structures
(AoS, the 9 values of a cell side by side):

| Variant | Channel | SoA | AoS |
|---|---|---|---|
| two kernels | 1024 x 1024 | 331.1 | 280.8 |
| two kernels | 4096 x 4096 | 323.5 | 253.8 |
| fused | 1024 x 1024 | 422.3 | 411.5 |
| fused | 4096 x 4096 | 413.6 | 386.9 |

(MLUPS, median.) SoA wins in every case. The difference comes from streaming: the
stream kernel takes 645.38 us with SoA and 1.48 ms with AoS (Nsight Compute), because
with SoA the threads of a warp read neighbouring addresses.

### Block size

Sweep at 4096 x 4096, SoA (`results/gpu_block_size_tesla_t4.csv`), MLUPS median:

| Threads per block | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| two kernels | 324.1 | 319.3 | 319.6 | 316.4 |
| fused | 413.6 | 417.2 | 420.1 | 406.2 |

Two kernels are fastest with 64 threads, the fused kernel with 256. The differences are
small; the default is 64.

## Nsight Compute

Profiled on a Tesla T4 (compute capability 7.5) in Google Colab, 1024 x 1024, block 64
(`results/ncu_summary.md`, reports in `results/ncu_*.ncu-rep`). Nsight Compute locks the
SM clock at 585 MHz while it measures, so the numbers show which unit limits a kernel,
not its speed.

| Kernel (SoA) | Memory throughput | DRAM throughput | Compute (SM) throughput | Achieved occupancy |
|---|---|---|---|---|
| collide | 7.84 % | 25.01 GB/s | 86.78 % | 72.61 % |
| stream | 86.90 % | 275.59 GB/s | 12.94 % | 91.50 % |
| fused | 7.98 % | 25.46 GB/s | 86.76 % | 84.04 % |

- The stream kernel is limited by memory. At 275.59 GB/s it moves more than our
  copy-kernel ceiling of 229.5 GB/s, so that ceiling is not the true maximum of the T4.
- Collide and fused are limited by computation. Nsight Compute names the
  **FP64 pipeline** as the busiest unit: 86.8 % in collide, 86.6 % in fused.
- The occupancy of collide is limited to a theoretical 75 % by its register use.

## Roofline

![Roofline](results/roofline.png)

The collision and streaming code performs 368 floating-point operations per cell
update as written in the source (`results/flops.md`), which gives an arithmetic intensity
of 1.28 operations per byte for two passes and 2.56 for the fused kernel.

All Tesla T4 points lie to the right of the point where the T4 bandwidth line meets the
double-precision roof, so the roof above them is FP64 arithmetic, not memory, which
matches the busy FP64 pipeline in Nsight Compute. The Apple M1 point lies far below its
bandwidth line, so the CPU code leaves most of the M1's memory bandwidth unused.

## double vs float

The same solver, built with `-DLBM_FLOAT=ON` (in `build-float`): every distribution value
is a `float` (4 bytes) instead of a `double` (8 bytes). The type `lbm::real` in
`include/lbm/lattice.h` switches it in one place; the default build stays double.

![double vs float](results/precision.png)

Speed on the Tesla T4, double and float measured in the same Colab session, block 64
(`results/gpu_float_tesla_t4.csv`; MLUPS median, % of the 229.5 GB/s copy-kernel ceiling,
with 288 / 144 bytes per cell update in double and 144 / 72 in float):

| Variant | Channel | double | float | Speedup |
|---|---|---|---|---|
| two kernels | 1024 x 1024 | 330.2 (41.4 %) | 1531.2 (96.1 %) | 4.64x |
| fused | 1024 x 1024 | 420.9 (26.4 %) | 3060.7 (96.0 %) | 7.27x |
| two kernels | 4096 x 4096 | 314.2 (39.4 %) | 1537.9 (96.5 %) | 4.89x |
| fused | 4096 x 4096 | 393.8 (24.7 %) | 3166.8 (99.4 %) | 8.04x |

- **Why it is faster:** collide and fused contain 276 FP64 instructions each in double and
  0 in float (`results/fp64_instructions_sm75.csv`, counted with `cuobjdump -sass`). Without
  the small FP64 unit as the limit, memory is the limit again: Nsight Compute shows the
  float fused kernel at 83.75 % DRAM throughput, and its busiest pipeline is now the
  integer ALU (68.3 %), which computes the addresses for streaming
  (`results/ncu_summary.md`).

Accuracy, relative L2 error of the Poiseuille flow (double: `results/poiseuille_convergence.csv`,
float: `results/poiseuille_float_tesla_t4.csv`):

| ny | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| double | 2.781390e-03 | 6.953687e-04 | 1.739101e-04 | 4.374907e-05 |
| float (T4) | 2.813658e-03 | 8.767705e-04 | 1.002945e-03 | 3.047492e-03 |

- **Why it is less accurate:** every f_i stays close to its weight w_i (between 1/36 and
  4/9), while the force changes it by about 1e-6 per step at ny = 128. float keeps about 7
  significant digits, so much of that change is rounded away. From ny = 64 on, the error
  grows instead of falling: at ny = 128 it is about 70 times the double error.
- **Stop rule:** in float the change of u from one step to the next never falls below about
  1.5e-8 to 3e-8 (rounding noise, measured on the M1), so float compares u only every
  1000 steps and divides the change by 1000 (`channel_params` in `src/poiseuille.cpp`).

float is about 7 to 8 times faster for the fused kernel, but in this form only good enough
for coarse grids.

## MPI

The channel is cut into strips of rows, one per process. After every collision, each
process sends its boundary rows to its neighbours with `MPI_Sendrecv`, which fills one halo
row above and one below. On the GPUs the rows go GPU -> CPU -> MPI -> CPU -> GPU, because
the MPI on Kaggle is not CUDA-aware and the two T4 have no peer access.

**CPU** (Apple M1, 1024 x 1024, one thread per process, `results/mpi_cpu_m1.csv`):

| Processes | 1 | 2 | 4 |
|---|---|---|---|
| MLUPS (median) | 5.25 | 10.40 | 18.03 |

**Two Tesla T4 on Kaggle** (fused kernel, `results/mpi_gpu_t4x2.csv`, details in
`results/mpi_gpu_summary.md`):

| Scaling | Channel | GPUs | MLUPS (median) | Speedup | Efficiency | Exchange share |
|---|---|---|---|---|---|---|
| strong | 4096 x 4096 | 1 | 420.3 | 1.00 | 1.00 | 0.1 % |
| strong | 4096 x 4096 | 2 | 816.3 | 1.94 | 0.97 | 2.6 % |
| strong | 1024 x 1024 | 1 | 420.1 | 1.00 | 1.00 | 0.2 % |
| strong | 1024 x 1024 | 2 | 722.5 | 1.72 | 0.86 | 13.1 % |
| weak | 4096 x 4096 per GPU | 1 | 420.3 | 1.00 | 1.00 | 0.1 % |
| weak | 4096 x 4096 per GPU | 2 | 798.5 | 1.90 | 0.95 | 4.8 % |

The large channel scales almost perfectly. The small one scales less well: the work per
step shrinks with the area of the channel, the exchange only with the width of a row, so
the exchange share grows. "Exchange" is measured on the process that waited longest, so
it includes waiting for the other GPU.

## How we measure

- **Warm-up first:** every benchmark runs untimed steps before the timing starts (first
  memory touches, caches, first kernel launches and MPI messages).
- **At least 5 repetitions:** each benchmark then times 5 repetitions of many steps and
  reports the **median**, together with **min** and **max**. The exact step counts are at the
  top of each benchmark in `apps/`; for example, the two-GPU runs use 10 warm-up + 5 x 200
  timed steps.
- **MLUPS** = cells x time steps / time / 10^6. CPU: `std::chrono`; GPU: CUDA events;
  MPI: `MPI_Wtime`, with the time of the slowest process.
- **Bandwidth ceilings** report the best run: STREAM triad on the CPU, a copy kernel on
  the GPU.
- Every result is a CSV in `results/` with the device name. No number in this README
  comes from anywhere else.

## Reproduce

**Mac** (tested on an Apple M1). Needs CMake 3.24+, Homebrew g++ for OpenMP
(`ls /opt/homebrew/bin/g++-*`), Python 3 with matplotlib and numpy, and optionally
Open MPI (`brew install open-mpi`). GoogleTest is downloaded by CMake.

```bash
cmake -S . -B build -DCMAKE_CXX_COMPILER=g++-16   # your Homebrew g++ version
cmake --build build -j
ctest --test-dir build                            # CPU and MPI tests

python3 scripts/plot_poiseuille.py                # validation plots
scripts/bench_cpu.sh                              # serial + OpenMP, STREAM bandwidth
scripts/bench_mpi_cpu.sh                          # MPI on the CPU
python3 scripts/plot_comparison.py                # comparison.csv / .png
python3 scripts/plot_roofline.py                  # roofline.png
python3 scripts/plot_precision.py                 # precision.csv / .png

# float build in its own folder (GoogleTest tests are not built there)
cmake -S . -B build-float -DLBM_FLOAT=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-16
cmake --build build-float -j
./build-float/poiseuille 128 | head -2
```

Without CUDA the GPU parts are skipped and everything else still builds.

**GPU** (Tesla T4): everything runs from one notebook,
[`notebooks/colab.ipynb`](notebooks/colab.ipynb).

- **Google Colab:** [open the notebook in Colab](https://colab.research.google.com/github/Mudre/lattice-boltzmann-gpu/blob/main/notebooks/colab.ipynb),
  choose a T4 GPU runtime. Use Colab for Nsight Compute (sections 20 and 21): Kaggle
  blocks the GPU performance counters.
- **Kaggle:** import the same notebook (File -> Import Notebook -> GitHub) and choose the
  accelerator "GPU T4 x2" for the MPI runs on two GPUs (sections 22 to 25).
- **float run:** sections 26 to 29 build `build-float`, count the FP64 instructions, run the
  Poiseuille flow and both benchmarks; section 29 (Nsight Compute) needs Colab.

## Conclusion

The same D2Q9 solver runs correctly in every programming model: all versions agree with
the CPU solver, and the CPU solver converges to the exact channel flow with second order.
On one Tesla T4 the fused kernel is the fastest single-GPU version, and OpenACC reaches
the speed of hand-written CUDA with far fewer changed lines. The fused kernel uses only
26.5 % of the bandwidth because the T4 is limited by its FP64 unit, not by memory.
In float the same kernel runs 7 to 8 times faster at 96 to 99 % of the bandwidth, but its
error stops falling with finer grids.
With MPI, two T4 run a large channel almost twice as fast; on small channels the halo
exchange through the CPU costs a larger share of each step.

## Next ideas

- **Accurate float:** store f_i - w_i instead of f_i, so float spends its 7 digits on the
  small deviations instead of on the large constant part (not measured yet).
- **CUDA-aware MPI:** `MPI_Sendrecv` directly on GPU memory, without the copies through the
  CPU, on a system whose MPI and GPUs support it.
