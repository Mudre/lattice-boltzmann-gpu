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
