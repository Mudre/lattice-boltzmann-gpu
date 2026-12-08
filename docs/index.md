# What is my GPU waiting for?

*A lattice Boltzmann solver from one CPU core to two GPUs, measured at every step.*

The lattice Boltzmann method simulates a fluid by keeping nine numbers per grid cell,
moving them to the neighbouring cells and relaxing them towards an equilibrium in every
time step. It does very little arithmetic for every byte it touches, which makes it the
textbook example of a memory-bound code, and that is exactly why I picked it: I wanted to
see how much faster the same physics gets from one CPU core to two GPUs, and to find out
at every step what the hardware is actually waiting for.

The solver is a D2Q9 model in C++17 (BGK collision, Guo forcing, halfway bounce-back
walls, double precision). I developed it on a MacBook with an Apple M1 and no NVIDIA GPU,
so the CUDA and OpenACC code was written blind and run on a Tesla T4 in Google Colab and
on Kaggle, which offers two T4s. Two rules held throughout: correctness before speed, and
no number that did not come out of a real run into a CSV file.

## Correct first

The test case is Poiseuille flow: fluid between two walls, pushed along the channel by
a constant force. Its exact solution is a parabola, so I can measure the error instead
of judging a picture.

![Velocity profile against the exact solution](images/poiseuille_profile_ny32.png)

As the channel gets more cells across, the relative L2 error falls from 2.781390e-03 at
ny = 16 to 4.374907e-05 at ny = 128. The fitted slope on a log-log plot is -2.00, the
second-order accuracy that the method promises.

![Error against the number of cells](images/poiseuille_convergence.png)

This CPU version became the reference, and every port is tested against it. The CUDA
solver, for example, needs the same 18377 steps to converge and ends with the same
error, 6.953687e-04. A reference I trusted turned every later change into a comparison
instead of a judgement call.

My first MPI test passed suspiciously fast: an empty output compared as "no difference". Since then I break the
code on purpose, for example by removing the halo exchange, and only trust a test after
I have seen it fail.

## The path, one step at a time

All speeds below are in MLUPS (million lattice cell updates per second) on a
1024 x 1024 channel unless I say otherwise. "Percent of bandwidth" compares the bytes the solver has to move
(288 per cell update for two passes over the data, 144 for one pass) with the bandwidth
I measured myself: 58.0 GB/s on the M1 with a STREAM triad, 229.5 GB/s on the T4 with a
copy kernel.

**Serial C++: 4.44 MLUPS.** Every access to the distributions goes through one index
function, so switching the memory layout later touched nothing else. A single core
uses 2.2 % of the measured bandwidth.

**OpenMP: 19.52 MLUPS** with 8 threads, from 2 changed lines: the cheapest speedup of all.

**CUDA, two kernels: 331.1 MLUPS.** One thread per cell, a collision kernel and a
streaming kernel per time step. Blocks are 32 threads wide along x, so the threads of
a warp read neighbouring addresses. The block size hardly matters: between 316.4 and
324.1 MLUPS at 4096 x 4096.

**CUDA, fused: 422.3 MLUPS.** One kernel pulls the nine values from the neighbours,
collides them in registers and writes them once, so it moves 144 bytes per cell update
instead of 288. It streams first and collides second, which first looked like a
different algorithm. It is not: it is the same chain of collide, stream, collide, stream,
only cut into steps at a different place.

Then came the number that did not fit: the fused kernel uses only 26.5 % of the
bandwidth. If memory were the limit, halving the traffic should have helped much more.

**OpenACC: 330.05 MLUPS** (420.07 for the fused variant), from 48 changed lines instead
of the 248 that CUDA needed. The compiler matched my hand-written kernels. The only
trap: the GPU cannot reach into a `std::vector` on the host, so the loops need plain
local copies of the pointers and sizes.

**MPI on two T4s: 816.3 MLUPS** at 4096 x 4096, a speedup of 1.94. The channel is cut
into strips of rows, one per process, and after every collision neighbouring processes
copy their boundary rows into each other's halo rows with `MPI_Sendrecv`. I built this
on the CPU first, where it is easier to debug: four processes on the M1 reach
18.03 MLUPS, against 5.25 with one. On Kaggle the exchange has to go through host memory,
because the MPI there is not CUDA-aware and the two T4s have no peer access. It still takes
only 2.6 % of a time step.

On a 1024 x 1024 channel the speedup drops to 1.72 and the exchange takes 13.1 % of each
step: the work of each GPU shrinks with the area of its strip, the exchange only with the
length of a row. Weak scaling, with 4096 x 4096 cells per GPU, keeps an efficiency of
0.95.

![All programming models compared](images/comparison.png)

## The roofline

To place these numbers, I counted the floating-point operations in the source: 368 per
cell update, all of them in the collision (streaming only moves values). That gives an
arithmetic intensity of 1.28 operations per byte for two passes and 2.56 for the fused
kernel. The count is approximate: the compiler drops some multiplications, and a
division costs several instructions.

![Roofline for the M1 and the T4](images/roofline.png)

All T4 points lie to the right of the point where the bandwidth line meets the
double-precision roof, so the roof above them is FP64 arithmetic, not memory. The M1
point lies far below its bandwidth line: the CPU code leaves most of its memory
bandwidth unused.

## The key insight: the GPU waits on memory, until it doesn't

Nsight Compute (run in Colab, because Kaggle blocks the performance counters) split the
story in two.

The streaming kernel behaves as the textbook says. It keeps the DRAM 86.90 % busy and
moves 275.59 GB/s, more than my own copy-kernel ceiling of 229.5 GB/s. A ceiling you
measure yourself is only the best you managed, not the best the hardware can do. For
this kernel the memory layout decides everything. With a structure of arrays (all values
of direction 0, then all of direction 1, and so on), neighbouring threads read
neighbouring addresses. With an array of structures, where the nine values of a cell sit
side by side, the same kernel takes 1.48 ms instead of 645.38 us. That is why the
two-kernel version drops from 331.1 to 280.8 MLUPS with the array of structures, and why
the gap almost closes for the fused kernel (422.3 against 411.5 MLUPS), which has no
separate streaming pass.

The collision and fused kernels tell a different story. Their memory throughput is only
7.84 % and 7.98 % of the peak, while their compute throughput is 86.78 % and 86.76 %.
Nsight Compute names the unit: the FP64 pipeline, 86.8 % busy in the collision kernel.
The T4 is built for single precision, and 368 operations per cell are enough to fill its
small double-precision unit. So the fused kernel reaches only 26.5 % of the bandwidth
not because its memory access is poor, but because it cannot compute any faster in
double precision.

The test is to take FP64 away. In a float build the collision and fused kernels contain
no FP64 instruction at all, against 276 in double. Measured in the same session, the fused
kernel jumps from 420.9 to 3060.7 MLUPS and uses 96.0 % of the bandwidth, and Nsight
Compute now names DRAM as the busiest part. The price is accuracy: every value stays
close to its weight while the force changes it by about a millionth per step, and float
keeps only seven digits. From ny = 64 on, the error grows instead of falling; at ny = 128
it is 3.047492e-03 against 4.374907e-05 in double.

![double vs float on the T4](images/precision.png)

One more trap: Nsight Compute locks the clock at 585 MHz. Collide and stream took
7.67 ms under the profiler, a whole benchmark step 3.17 ms. The profiler finds the
limiting unit; the benchmark measures speed.

## What would come next

- **float that stays accurate.** Storing f_i - w_i instead of f_i would spend the seven
  digits on the small deviations instead of on the large constant part.
- **Fewer divisions.** The collision has 12 divisions per cell update, 9 of them by the
  same relaxation time: one reciprocal and multiplications would do.
- **A better halo exchange.** CUDA-aware MPI would skip the copies through the host, and
  the interior rows could be computed while the boundary rows travel. I would also like
  to split the 2.017 ms exchange of the weak-scaling run (0.528 ms in strong scaling,
  same row length) into copying and waiting.

## The code

Everything is on GitHub:
[lattice-boltzmann-gpu](https://github.com/Mudre/lattice-boltzmann-gpu): the solver in
all its versions, the tests, the benchmarks, the CSV files and the notebook for Colab and
Kaggle. Every number in this post comes from a file in its `results/` folder.
