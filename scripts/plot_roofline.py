"""Roofline plot: achieved performance against arithmetic intensity, CPU and GPU.

Usage (from any folder):
    python3 scripts/plot_roofline.py

Reads only measured results from results/ (n = 1024, the size measured everywhere):
    cpu_m1.csv              OpenMP, fastest thread count
    gpu_tesla_t4.csv        CUDA two kernels SoA and AoS, CUDA fused SoA (block 64, latest run)
    acc_tesla_t4.csv        OpenACC two loops and fused (latest run)
    bandwidth_m1.csv        M1 ceiling: best STREAM triad result
    bandwidth_tesla_t4.csv  T4 ceiling: best copy kernel result
The operation count per cell update comes from results/flops.md.
The two flat T4 roofs are approximate data-sheet values, not measurements.

Writes results/roofline.png.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files, no window needed
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
N = 1024

# Floating-point operations per cell update, counted in results/flops.md.
OPS_PER_UPDATE = 368

# Bytes moved per cell update (model): two passes over 9 doubles read + written,
# or one pass for the fused kernel.
BYTES_TWO_PASSES = 288
BYTES_FUSED = 144

# Approximate T4 peaks from the data sheet (not measured).
T4_PEAK_FLOAT = 8100.0  # GFLOP/s
T4_PEAK_DOUBLE = 254.0  # GFLOP/s, 1/32 of the float rate

# Colours as in comparison.png: one per device; text and grid in neutral inks.
COLOR_DEVICE = {"Apple M1": "#257de0", "Tesla T4": "#f47230"}
COLOR_TEXT = "#191919"
COLOR_TEXT_SECONDARY = "#666666"
COLOR_GRID = "#e5e5e5"


def read_csv(name):
    with open(RESULTS / name) as file:
        return list(csv.DictReader(file))


def bandwidths():
    """Measured ceilings in GB/s per device (best run, see CLAUDE.md)."""
    m1 = max(float(r["gbps_best"]) for r in read_csv("bandwidth_m1.csv"))
    t4 = max(float(r["gbps_best"]) for r in read_csv("bandwidth_tesla_t4.csv")
             if r["method"] == "copy_kernel")
    return {"Apple M1": m1, "Tesla T4": t4}


def points():
    """One entry per variant: (name, device, MLUPS, bytes per update, marker)."""
    result = []

    cpu = [r for r in read_csv("cpu_m1.csv")
           if int(r["nx"]) == N and r["variant"] == "soa" and int(r["threads"]) > 1]
    best = max(cpu, key=lambda r: float(r["mlups_median"]))
    result.append((f'OpenMP ({best["threads"]} threads)', best["device"],
                   float(best["mlups_median"]), BYTES_TWO_PASSES, "o"))

    gpu = [r for r in read_csv("gpu_tesla_t4.csv") if int(r["n"]) == N and int(r["block"]) == 64]
    for variant, layout, name, bytes_per_update, marker in [
            ("two_kernels", "soa", "CUDA two kernels SoA", BYTES_TWO_PASSES, "s"),
            ("two_kernels", "aos", "CUDA two kernels AoS", BYTES_TWO_PASSES, "D"),
            ("fused", "soa", "CUDA fused SoA", BYTES_FUSED, "^")]:
        latest = [r for r in gpu if r["variant"] == variant and r["layout"] == layout][-1]
        result.append((name, latest["gpu"], float(latest["mlups_median"]), bytes_per_update,
                       marker))

    acc = [r for r in read_csv("acc_tesla_t4.csv") if int(r["nx"]) == N]
    for variant, name, bytes_per_update, marker in [
            ("openacc", "OpenACC two loops", BYTES_TWO_PASSES, "x"),
            ("openacc_fused", "OpenACC fused", BYTES_FUSED, "+")]:
        latest = [r for r in acc if r["variant"] == variant][-1]
        result.append((name, latest["device"], float(latest["mlups_median"]), bytes_per_update,
                       marker))
    return result


def main():
    ceiling = bandwidths()
    x_min, x_max = 0.1, 100.0

    fig, ax = plt.subplots(figsize=(9, 5.5))

    # Sloped roofs: with intensity I (operations per byte) and bandwidth B (GB/s),
    # memory can feed at most I * B GFLOP/s.
    for device, gbps in ceiling.items():
        top = T4_PEAK_FLOAT if device == "Tesla T4" else gbps * x_max
        x_end = top / gbps
        ax.plot([x_min, x_end], [gbps * x_min, top], color=COLOR_DEVICE[device], linewidth=2)
        # Label just below the line, so the line does not cross the text.
        ax.text(0.12, gbps * 0.12 * 0.5, f"{device}: measured bandwidth {gbps:.1f} GB/s",
                fontsize=8, color=COLOR_TEXT_SECONDARY)

    # Flat roofs of the T4 (approximate), drawn from the point where they meet
    # the T4 bandwidth line.
    t4_bw = ceiling["Tesla T4"]
    for peak, label, style in [(T4_PEAK_FLOAT, "T4 float peak ≈ 8.1 TFLOP/s (approx.)", "-"),
                               (T4_PEAK_DOUBLE, "T4 double peak ≈ 254 GFLOP/s (approx.)", "--")]:
        ax.plot([peak / t4_bw, x_max], [peak, peak], color=COLOR_DEVICE["Tesla T4"],
                linewidth=2, linestyle=style)
        ax.text(x_max * 0.9, peak * 1.12, label, ha="right", fontsize=8,
                color=COLOR_TEXT_SECONDARY)

    # Measured points: achieved GFLOP/s = MLUPS * operations / 1000.
    print(f"{'variant':24s} {'intensity':>9s} {'GFLOP/s':>8s}")
    for name, device, mlups, bytes_per_update, marker in points():
        intensity = OPS_PER_UPDATE / bytes_per_update
        gflops = mlups * OPS_PER_UPDATE / 1000.0
        print(f"{name:24s} {intensity:9.2f} {gflops:8.1f}")
        # Filled shapes (o, s, D, ^) are drawn hollow, so the OpenACC x and +
        # stay visible where they land on the same spot as the CUDA points.
        filled = marker in "osD^"
        colors = ({"facecolors": "none", "edgecolors": COLOR_DEVICE[device]} if filled
                  else {"color": COLOR_DEVICE[device]})
        ax.scatter(intensity, gflops, s=90 if filled else 60, marker=marker, linewidths=1.8,
                   **colors,
                   label=f"{name}: {gflops:.0f} GFLOP/s" if gflops >= 10
                   else f"{name}: {gflops:.1f} GFLOP/s", zorder=3)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(1, 20000)
    ax.set_xlabel("arithmetic intensity (operations per byte, log scale)", color=COLOR_TEXT_SECONDARY)
    ax.set_ylabel("achieved performance (GFLOP/s, log scale)", color=COLOR_TEXT_SECONDARY)
    ax.set_title(f"D2Q9 LBM roofline, double precision, {N} x {N}, "
                 f"{OPS_PER_UPDATE} operations per cell update",
                 loc="left", color=COLOR_TEXT, fontsize=11)
    ax.grid(which="major", color=COLOR_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=COLOR_TEXT_SECONDARY)
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=COLOR_TEXT)
    ax.text(x_max * 0.9, 1.3, "no compute roof drawn for the M1", ha="right", fontsize=8,
            color=COLOR_TEXT_SECONDARY)

    fig.tight_layout()
    fig.savefig(RESULTS / "roofline.png", dpi=150)
    print(f"wrote {RESULTS / 'roofline.png'}")


if __name__ == "__main__":
    main()
