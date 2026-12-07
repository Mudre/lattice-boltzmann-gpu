# Floating-point operations per cell update

Source: `include/lbm/physics.h`, functions `collide_cell` (with `moments`,
`equilibrium`, `guo_source`) and `pull_cell`.

## How I counted

- Every `+`, `-`, `*` and `/` on a `double` in the source counts as **one operation**,
  exactly as it is written (one `+=` is one addition).
- Not counted: integer arithmetic (loop counters, `cx(i)`, `wrap`, `idx`), table
  look-ups (`w(i)`, `cx(i)`), the conversion of `cx(i)` from int to double, the unary
  minus in `-(f[i] - feq)` and comparisons. None of these is a floating-point operation
  on a `double` result.
- One cell update = `pull_cell` + `collide_cell` for one cell. Both the two-kernel
  and the fused version do exactly this, so they get the same count.

## Count

### moments (once per cell)

| Line | add/sub | mul | div |
|---|---|---|---|
| loop, 9 times: `rho += f[i]` | 9 | | |
| loop, 9 times: `jx += f[i] * cx(i)` | 9 | 9 | |
| loop, 9 times: `jy += f[i] * cy(i)` | 9 | 9 | |
| `(jx + 0.5 * fx) / rho` | 1 | 1 | 1 |
| `(jy + 0.5 * fy) / rho` | 1 | 1 | 1 |
| **sum** | **29** | **20** | **2** |

### collide_cell, once per cell

| Line | add/sub | mul | div |
|---|---|---|---|
| `source_factor = 1.0 - 0.5 / tau` | 1 | | 1 |

### collide_cell loop, per direction i (runs 9 times)

| Line | add/sub | mul | div |
|---|---|---|---|
| equilibrium: `cu = cx*ux + cy*uy` | 1 | 2 | |
| equilibrium: `uu = ux*ux + uy*uy` | 1 | 2 | |
| equilibrium: `w * rho * (1 + 3cu + 4.5 cu cu - 1.5 uu)` | 3 | 6 | |
| guo_source: `cF = cx*fx + cy*fy` | 1 | 2 | |
| guo_source: `uF = ux*fx + uy*fy` | 1 | 2 | |
| guo_source: `cu = cx*ux + cy*uy` | 1 | 2 | |
| guo_source: `w * (3 (cF - uF) + 9 cu cF)` | 2 | 4 | |
| update: `f[i] += -(f[i] - feq) / tau + source_factor * S` | 3 | 1 | 1 |
| **per direction** | **13** | **21** | **1** |
| **times 9** | **117** | **189** | **9** |

### pull_cell

0 floating-point operations: it only computes integer indices and copies 9 values.

### Total per cell update

| | add/sub | mul | div | all |
|---|---|---|---|---|
| moments | 29 | 20 | 2 | 51 |
| source_factor | 1 | 0 | 1 | 2 |
| 9 directions | 117 | 189 | 9 | 315 |
| pull_cell | 0 | 0 | 0 | 0 |
| **total** | **147** | **209** | **12** | **368** |

**368 operations per cell update.** This is the number `scripts/plot_roofline.py` uses.

Arithmetic intensity with the byte model of the benchmarks:

- two passes (collide + stream), 288 bytes: 368 / 288 = 1.28 operations per byte
- fused, 144 bytes: 368 / 144 = 2.56 operations per byte

## What this count is not

The count is what the source code says, not what the hardware executes:

- **Fewer in reality:** `cx(i)` and `cy(i)` are 0, 1 or -1. When the compiler unrolls
  the loop it can drop multiplications by 0 and 1, and it can compute `uu` and `uF`
  once instead of 9 times. A multiply followed by an add can become one FMA
  instruction.
- **More in reality:** a `double` division is not a single instruction on the T4; the
  compiler builds it from several instructions. This code has 12 divisions per cell,
  9 of them by `tau`.

So "GFLOP/s" in the roofline plot means *operations counted in the source per second*.
It shows the order of magnitude, not an exact hardware count.
