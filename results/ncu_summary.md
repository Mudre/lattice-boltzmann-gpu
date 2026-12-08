# Nsight Compute profile of the GPU kernels

Device: Tesla T4 (CC 7.5) in Google Colab. Notebook sections 20 and 21.
Command per kernel and layout (one launch each, the first one after the program start):

    ncu --set full -k regex:<kernel> -c 1 -f -o results/ncu_<kernel>_<layout> benchmark_gpu <bandwidth> 64 1024

Grid 1024 x 1024 cells, block 64 threads (32 x 2), launch grid (32, 512).
Full reports: `results/ncu_<kernel>_<layout>.ncu-rep` (open with `ncu-ui` or
`ncu --import <file> --page details`).

## Important before reading the numbers

Nsight Compute fixes the GPU clock to its base clock while it measures: the
"SM Frequency" line in *GPU Speed Of Light Throughput* shows 585 MHz for every kernel.
Kernels that are limited by computation therefore run slower under ncu than in the
benchmark: collide + stream (SoA) take 7.02 ms + 0.65 ms = 7.67 ms under ncu, while the
benchmark of the same run (331.2 MLUPS for 1,048,576 cells) needs 3.17 ms for one whole
step. The percentages below describe how busy each unit is *at this clock*; they are
the right tool to find the limiting unit, not to replace the benchmark speeds.

## Summary table

| Kernel | Layout | Memory throughput, % of peak<br>(*GPU Speed Of Light Throughput*) | DRAM throughput, GB/s<br>(*Memory Workload Analysis*) | Achieved occupancy, %<br>(*Occupancy*) | Compute (SM) throughput, %<br>(*GPU Speed Of Light Throughput*) | Duration<br>(*GPU Speed Of Light Throughput*) |
|---|---|---|---|---|---|---|
| collide_kernel | SoA | 7.84 | 25.01 | 72.61 | 86.78 | 7.02 ms |
| stream_kernel | SoA | 86.90 | 275.59 | 91.50 | 12.94 | 645.38 us |
| fused_kernel | SoA | 7.98 | 25.46 | 84.04 | 86.76 | 7.04 ms |
| collide_kernel | AoS | 12.92 | 41.31 | 96.62 | 86.62 | 7.04 ms |
| stream_kernel | AoS | 68.47 | 218.50 | 95.67 | 5.53 | 1.48 ms |
| fused_kernel | AoS | 12.79 | 40.79 | 96.61 | 86.45 | 7.05 ms |

"Memory Throughput" in the SOL section equals "DRAM Throughput" for every kernel,
so the busiest memory unit is always the DRAM.

## Nsight Compute's own assessment

| Kernel | Layout | Section | Message (shortened, quoted words in quotes) |
|---|---|---|---|
| collide_kernel | SoA | GPU Speed Of Light Throughput | INF: "utilizing greater than 80.0% of the available compute or memory performance"; start with "Compute Workload Analysis" |
| collide_kernel | SoA | Occupancy | OPT, "Est. Speedup: 13.22%": theoretical occupancy 75 % "is limited by the number of required registers" (6 of 8 warps per scheduler) |
| stream_kernel | SoA | GPU Speed Of Light Throughput | INF: greater than 80 %; start with "DRAM in the Memory Workload Analysis section" |
| fused_kernel | SoA | GPU Speed Of Light Throughput | INF: greater than 80 %; start with "Compute Workload Analysis" |
| collide_kernel | AoS | GPU Speed Of Light Throughput | INF: greater than 80 %; start with "Compute Workload Analysis" |
| stream_kernel | AoS | GPU Speed Of Light Throughput | OPT: "Memory is more heavily utilized than Compute"; "Check memory replay (coalescing) metrics"; "consider ... kernel fusion" |
| fused_kernel | AoS | GPU Speed Of Light Throughput | INF: greater than 80 %; start with "Compute Workload Analysis" |

## Every number in one sentence

**collide_kernel, SoA**
- Memory throughput 7.84 % (SOL): the DRAM is almost idle, because the kernel spends its time computing, not waiting for data.
- DRAM 25.01 GB/s (Memory Workload Analysis): it reads and writes its 9 values per cell, but spread over 7.02 ms, so only a small stream of bytes per second results.
- Achieved occupancy 72.61 % (Occupancy): on average about 23 of the 32 possible warps per SM were active, close to the theoretical 75 % that the register use allows.
- Compute throughput 86.78 % (SOL): the arithmetic units are the busiest part of the GPU, so this kernel is limited by computation, not by memory.

**stream_kernel, SoA**
- Memory throughput 86.90 % (SOL): the DRAM is close to its peak, so this kernel is limited by memory bandwidth, as expected for a kernel that only moves data.
- DRAM 275.59 GB/s (Memory Workload Analysis): this is more than our copy-kernel ceiling of 229.5 GB/s (bandwidth_tesla_t4.csv), so that ceiling is not the true maximum of the T4.
- Achieved occupancy 91.50 % (Occupancy): almost all 32 warp slots per SM are filled, so there are enough warps to hide the memory waits.
- Compute throughput 12.94 % (SOL): the arithmetic units are nearly idle, because pulling values from neighbours needs only index arithmetic.

**fused_kernel, SoA**
- Memory throughput 7.98 % (SOL): like collide, the DRAM waits for the computation, so fusing saved memory traffic that was not the limit for this part.
- DRAM 25.46 GB/s (Memory Workload Analysis): one pass over the data spread over 7.04 ms gives the same low byte rate as collide alone.
- Achieved occupancy 84.04 % (Occupancy): higher than collide, because the register limit allows 14 instead of 12 blocks per SM (theoretical 87.5 %).
- Compute throughput 86.76 % (SOL): the same busy arithmetic units as collide, so fused takes about as long as collide alone and the separate stream pass is the time it saves.

**collide_kernel, AoS**
- Memory throughput 12.92 % (SOL): higher than SoA, because with AoS a warp touches more cache sectors, but still far from the limit.
- DRAM 41.31 GB/s (Memory Workload Analysis): more bytes per second than SoA for the same work, a sign that AoS loads more bytes than it uses.
- Achieved occupancy 96.62 % (Occupancy): the AoS build needs fewer registers (16 blocks allowed by registers), so all warp slots can be filled.
- Compute throughput 86.62 % (SOL): the layout does not change the arithmetic, so collide is compute-bound in both layouts.

**stream_kernel, AoS**
- Memory throughput 68.47 % (SOL): lower than SoA, and the SOL section shows the L1/TEX cache at 97.94 %, so the cache, not the DRAM, is the bottleneck here.
- DRAM 218.50 GB/s (Memory Workload Analysis): less than SoA, and because the kernel takes 1.48 ms instead of 0.65 ms, AoS streaming is about 2.3 times slower.
- Achieved occupancy 95.67 % (Occupancy): occupancy is not the problem, because almost all warp slots are filled.
- Compute throughput 5.53 % (SOL): the arithmetic units wait for the cache, which is busy with the scattered (not coalesced) AoS accesses.

**fused_kernel, AoS**
- Memory throughput 12.79 % (SOL): like AoS collide, the DRAM is not the limit once collision and streaming are in one kernel.
- DRAM 40.79 GB/s (Memory Workload Analysis): almost the same as AoS collide, because the time is again set by the computation.
- Achieved occupancy 96.61 % (Occupancy): all warp slots filled, as in AoS collide.
- Compute throughput 86.45 % (SOL): compute-bound, which is why fused AoS is almost as fast as fused SoA: the slow AoS stream pass is gone.

## What this means

- The fused kernel reaches only about 26 % of the bandwidth (comparison.csv) because it
  is **limited by computation**, not because memory access is poor: Compute (SM)
  throughput is about 87 % for collide and fused in both layouts.
- The full arithmetic unit is the **FP64 pipeline** (double precision), measured for
  collide_kernel and fused_kernel, see the next section. The T4 has only a small FP64 unit.
- SoA matters for streaming (0.65 ms vs 1.48 ms, coalesced vs scattered access),
  and hardly at all for the compute-bound kernels.

## Which compute unit is full (collide_kernel and fused_kernel)

Read from the saved report `ncu_collide_kernel_soa.ncu-rep` with
`ncu --import <file> --page details --section ComputeWorkloadAnalysis` (notebook cell 22).
The kernel name was given with the output; the layout SoA is inferred from
SM Busy 86.80 %, which matches the SoA value of the SOL section (86.78 %, AoS: 86.62 %).

| Metric (*Compute Workload Analysis*) | Value |
|---|---|
| Executed Ipc Active | 0.12 inst/cycle |
| Executed Ipc Elapsed | 0.12 inst/cycle |
| Issue Slots Busy | 2.94 % |
| Issued Ipc Active | 0.12 inst/cycle |
| SM Busy | 86.80 % |

Nsight Compute's assessment (OPT): "FP64 is the highest-utilized pipeline (86.8%) ...
The pipeline is over-utilized and likely a performance bottleneck." and "the overall
pipeline utilization appears to be caused by frequent, low-latency instructions".

- SM Busy 86.80 %: the busiest unit of the SM is 86.8 % busy, and Nsight names it: the FP64 pipeline.
- Issue Slots Busy 2.94 %: the schedulers that hand out instructions are almost idle, because each double instruction keeps the small FP64 unit busy for many cycles.
- Executed/Issued IPC 0.12: on average only 0.12 instructions finish per cycle, which is low for an SM; the FP64 unit cannot take more.
- "Frequent, low-latency instructions": the limit comes from the large number of simple double operations (add, multiply, FMA), not from a few slow ones.

### fused_kernel

Same section and command, report of fused_kernel. The pasted output starts with the
kernel line but does not say the layout: SM Busy 86.57 % lies between the SOL values of
SoA (86.76 %) and AoS (86.45 %), so the layout is not known.

| Metric (*Compute Workload Analysis*) | Value |
|---|---|
| Executed Ipc Active | 0.15 inst/cycle |
| Executed Ipc Elapsed | 0.14 inst/cycle |
| Issue Slots Busy | 3.62 % |
| Issued Ipc Active | 0.15 inst/cycle |
| SM Busy | 86.57 % |

Nsight Compute's assessment (OPT): "FP64 is the highest-utilized pipeline (86.6%) ...
likely a performance bottleneck", again "caused by frequent, low-latency instructions".

- SM Busy 86.57 %: as in collide, the FP64 pipeline is the busiest unit and almost full.
- Issue Slots Busy 3.62 %: slightly more than collide (2.94 %), because the fused kernel also does the streaming index work, but the schedulers are still almost idle.
- Executed/Issued IPC 0.15 (elapsed 0.14): slightly more instructions per cycle than collide for the same reason; the FP64 unit still sets the pace.

So the answer to "why does the fused kernel reach only about 26 % of the bandwidth" is,
now measured: the T4 cannot compute double fast enough, and memory waits for the FP64 unit.

The benchmark lines printed during the ncu runs were measured with the profiler
attached; they are not added to gpu_tesla_t4.csv.

## fused_kernel in float (Step 20)

Notebook cell 29: the same `ncu --set full -k regex:fused_kernel -c 1` run on the float build
(`build-float`, SoA, 1024 x 1024, block 64), sections "GPU Speed Of Light Throughput" and
"Compute Workload Analysis". Report: `ncu_fused_kernel_soa_float.ncu-rep` (stays in Colab,
not copied to the Mac). The profiler again locked the SM clock at 585.06 MHz.

| Metric | double (above; SOL values SoA) | float |
|---|---|---|
| Memory Throughput | 7.98 % | 83.75 % |
| DRAM Throughput | | 83.75 % |
| Compute (SM) Throughput | 86.76 % | 81.89 % |
| L1/TEX Cache Throughput | | 36.40 % |
| L2 Cache Throughput | | 27.83 % |
| Duration | 7.04 ms | 346.27 us |
| Executed Ipc Active | 0.15 inst/cycle | 3.30 inst/cycle |
| Issue Slots Busy | 3.62 % | 81.89 % |
| SM Busy | 86.57 % | 81.89 % |
| Busiest pipeline (Nsight's OPT) | FP64, 86.6 % | ALU, 68.3 % |

Nsight Compute's assessment: INF "utilizing greater than 80.0% of the available compute or
memory performance ... Start by analyzing DRAM in the Memory Workload Analysis section", and
OPT "ALU is the highest-utilized pipeline (68.3%) ... It executes integer and logic
operations ... caused by frequent, low-latency instructions".

- DRAM Throughput 83.75 %: the memory now does ten times more work than in double (7.98 %); the highest of all throughputs, so Nsight points to DRAM first.
- Compute 81.89 % with FP64 gone: the busiest unit is now ALU (integer and logic), which does the index work of streaming (`idx`, `wrap`, the wall tests), not the physics.
- Executed IPC 3.30 instead of 0.15 and Issue Slots Busy 81.89 % instead of 3.62 %: the schedulers are busy now; float instructions finish in one go instead of queueing for the small FP64 unit.

Interpretation (not measured separately): under the profiler the SM runs at 585 MHz while
the DRAM keeps its 4.88 GHz, so compute looks closer to its limit here than in a normal run.
In the benchmark without profiler the fused kernel reaches 228.0 to 230.0 GB/s, 96 to 100 %
of the copy-kernel ceiling (`gpu_float_tesla_t4.csv`): there memory is the limit.

The benchmark lines printed during this ncu run were measured with the profiler attached;
they are not added to gpu_float_tesla_t4.csv.
