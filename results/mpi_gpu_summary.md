# MPI with one GPU per process: scaling on 2 x Tesla T4 (Step 17)

Platform: Kaggle, 2 x Tesla T4 without peer access, Open MPI without CUDA support.
Each process computes one strip of rows with the fused kernel (block 64) on its own GPU.
The boundary rows go GPU -> CPU -> `MPI_Sendrecv` -> CPU -> GPU in every step.
Program: `benchmark_mpi_gpu`, 10 warm-up + 5 x 200 timed steps, median of the 5 runs.
All numbers: `mpi_gpu_t4x2.csv` (notebook cells 24 and 25).

"Exchange" is the time in `exchange_halos_gpu` per step, taken from the process that
waited longest, so it includes waiting for the other GPU.

## Strong scaling: the same channel on 1 and 2 GPUs

| Channel | GPUs | MLUPS (median) | Speedup | Efficiency | Time per step | Exchange | Exchange share |
|---|---|---|---|---|---|---|---|
| 4096 x 4096 | 1 | 420.3 | 1.00 | 100 % | 39.916 ms | 0.036 ms | 0.1 % |
| 4096 x 4096 | 2 | 816.3 | 1.94 | 97 % | 20.553 ms | 0.528 ms | 2.6 % |
| 1024 x 1024 | 1 | 420.1 | 1.00 | 100 % | 2.496 ms | 0.006 ms | 0.2 % |
| 1024 x 1024 | 2 | 722.5 | 1.72 | 86 % | 1.451 ms | 0.190 ms | 13.1 % |

## Weak scaling: 4096 x 4096 cells per GPU

| Channel | GPUs | MLUPS (median) | Efficiency | Time per step | Exchange | Exchange share |
|---|---|---|---|---|---|---|
| 4096 x 4096 | 1 | 420.3 | 100 % | 39.916 ms | 0.036 ms | 0.1 % |
| 4096 x 8192 | 2 | 798.5 | 95 % | 42.023 ms | 2.017 ms | 4.8 % |

Efficiency for weak scaling = MLUPS(2) / (2 x MLUPS(1)).

## What the numbers say

- With 2 GPUs the large channel runs 1.94 times as fast; the exchange through the CPU
  costs only 2.6 % of a step.
- The small channel gains less (1.72 times): the work per step shrinks with the area
  (16 times less than at 4096), the exchange only with the width of a row (4 times less)
  and not at all in its fixed cost per copy. So the exchange share grows to 13.1 %.
- Weak scaling keeps 95 % efficiency: twice the cells on twice the GPUs take only
  2.1 ms longer per step.
- The exchange time in the weak-scaling run (2.017 ms) is about four times that of the
  strong-scaling run at the same row length (0.528 ms). The rows are equally long, so
  the copies should cost the same. Our explanation, not measured separately: the time
  includes waiting for the slower GPU, and with 42 ms per step a small speed difference
  between the two GPUs means more milliseconds of waiting.
- 1 GPU through the MPI program gives the same speed as the plain fused kernel
  (420.1 MLUPS here, 422.3 in `gpu_tesla_t4.csv` at 1024), so the strip kernel costs
  nothing extra.
- Spread: the 2-GPU run at 1024 has one slow repetition (min 526.9, median 722.5);
  the median is hardly affected.
