# GPU solver verification (Step 9)

Device: Tesla T4 on Kaggle. All three checks run from `notebooks/colab.ipynb`.

| Check | Result |
|---|---|
| `GpuSolver.MatchesCpuChannelAfter2000Steps` (CPU vs GPU, 4 x 32 channel, 2000 steps, limit 1e-10) | passed |
| `compute-sanitizer --tool memcheck` on `lbm_gpu_tests` | `ERROR SUMMARY: 0 errors` |
| `poiseuille_gpu 32` against the exact solution | 18377 steps, l2_error 6.953687e-04 |

The Poiseuille run gives the same step count and the same error as the CPU run
on the Apple M1 (`poiseuille_convergence.csv`, ny = 32): the GPU solver computes
the same physics until the steady state.
Numbers in `poiseuille_gpu_tesla_t4.csv`.

# Total mass reduction on the GPU (Step 11)

Device: Tesla T4 on Kaggle.

| Check | Result |
|---|---|
| `GpuSolver.TotalMassMatchesCpu` (GPU reduction vs CPU loop, 300 x 200 grid, limit relative 1e-10) | passed |
| `GpuSolver.MassIsConservedOver1000Steps` (1000 GPU steps with walls and force, limit relative 1e-12) | passed |
| `compute-sanitizer --tool racecheck` on the mass tests | `0 hazards displayed (0 errors, 0 warnings)` |
| `compute-sanitizer --tool memcheck` on all GPU tests | `ERROR SUMMARY: 0 errors` |

# MPI with one GPU per process (Step 17)

Device: 2 x Tesla T4 on Kaggle, Open MPI, halo exchange through host memory.
Test: `tests/test_poiseuille_mpi.sh build/poiseuille_mpi_gpu mpirun "1 2" 1e-10`
(notebook cell 23), channel flow with ny = 30.

| Run | Result |
|---|---|
| 1 process on 1 GPU | 16268 steps, converged |
| 2 processes on 2 GPUs (rank 0 on GPU 0, rank 1 on GPU 1) | 16268 steps, converged |
| Profile 2 processes vs 1 process (limit 1e-10) | largest difference 0.000e+00, passed |

The same step count as the CPU runs with ny = 30 (`poiseuille 30`, `poiseuille_mpi 30`).
