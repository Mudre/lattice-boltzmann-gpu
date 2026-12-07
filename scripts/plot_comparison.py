"""Compares the programming models: speed, share of the bandwidth, changed lines.

Usage (from any folder):
    python3 scripts/plot_comparison.py

Reads only measured results from results/ (no number is typed in here):
    cpu_m1.csv             serial C++ (1 thread) and OpenMP (fastest thread count)
    gpu_tesla_t4.csv       CUDA two kernels and CUDA fused (SoA, block 64, latest run)
    acc_tesla_t4.csv       OpenACC two loops and fused (left out with a message if
                           not measured yet)
    mpi_cpu_m1.csv         MPI on the CPU, most processes (one thread each)
    mpi_gpu_t4x2.csv       MPI with the fused kernel on 2 GPUs (left out with a
                           message until it is measured at n = 1024)
    bandwidth_m1.csv       M1 ceiling: best STREAM triad result
    bandwidth_tesla_t4.csv T4 ceiling: best copy kernel result
and the changed lines from scripts/count_changes.sh.
All speeds are for the 1024 x 1024 channel, the size measured on every device.

Writes results/comparison.csv and results/comparison.png.
"""

import csv
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files, no window needed
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
N = 1024

# Bytes moved per cell update (a model, counted from the code):
# two passes over the data (collide + stream) read and write 9 doubles each,
# the fused kernel does one pass.
BYTES_TWO_PASSES = 288
BYTES_FUSED = 144

# Colours: categorical slots 1 and 2 by device; text and grid in neutral inks.
COLOR_DEVICE = {"Apple M1": "#257de0", "Tesla T4": "#f47230"}
COLOR_TEXT = "#191919"
COLOR_TEXT_SECONDARY = "#666666"
COLOR_GRID = "#e5e5e5"


def read_csv(name):
    path = RESULTS / name
    if not path.exists():
        return None
    with open(path) as file:
        return list(csv.DictReader(file))


def changed_lines():
    """Runs count_changes.sh and returns {model: lines}."""
    out = subprocess.run([str(ROOT / "scripts" / "count_changes.sh")],
                         capture_output=True, text=True, check=True)
    rows = csv.DictReader(out.stdout.splitlines())
    return {row["model"]: int(row["changed_lines"]) for row in rows}


def bandwidths():
    """Measured ceilings in GB/s per device (best run, see CLAUDE.md)."""
    m1 = max(float(r["gbps_best"]) for r in read_csv("bandwidth_m1.csv"))
    t4 = max(float(r["gbps_best"]) for r in read_csv("bandwidth_tesla_t4.csv")
             if r["method"] == "copy_kernel")
    return {"Apple M1": m1, "Tesla T4": t4}


def collect():
    """One entry per variant: name, device, MLUPS, bytes per cell, model, setting,
    number of devices (the bandwidth ceiling is per device, so 2 GPUs have twice
    the ceiling of one)."""
    rows = []

    cpu = [r for r in read_csv("cpu_m1.csv") if int(r["nx"]) == N and r["variant"] == "soa"]
    serial = [r for r in cpu if int(r["threads"]) == 1]
    rows.append(("serial C++", serial[-1]["device"], float(serial[-1]["mlups_median"]),
                 BYTES_TWO_PASSES, "serial", "1 thread", 1))
    parallel = [r for r in cpu if int(r["threads"]) > 1]
    best = max(parallel, key=lambda r: float(r["mlups_median"]))
    rows.append(("OpenMP", best["device"], float(best["mlups_median"]),
                 BYTES_TWO_PASSES, "openmp", f'{best["threads"]} threads', 1))

    gpu = [r for r in read_csv("gpu_tesla_t4.csv")
           if int(r["n"]) == N and r["layout"] == "soa" and int(r["block"]) == 64]
    for variant, name, bytes_per_cell in [("two_kernels", "CUDA two kernels", BYTES_TWO_PASSES),
                                          ("fused", "CUDA fused", BYTES_FUSED)]:
        latest = [r for r in gpu if r["variant"] == variant][-1]  # rows are in time order
        rows.append((name, latest["gpu"], float(latest["mlups_median"]), bytes_per_cell,
                     "cuda", "block 64", 1))

    acc = read_csv("acc_tesla_t4.csv")
    if acc is None:
        print("results/acc_tesla_t4.csv not found: OpenACC is left out until it is measured")
    else:
        for variant, name, bytes_per_cell in [("openacc", "OpenACC", BYTES_TWO_PASSES),
                                              ("openacc_fused", "OpenACC fused", BYTES_FUSED)]:
            found = [r for r in acc if int(r["nx"]) == N and r["variant"] == variant]
            if not found:
                print(f"no {variant} result for n = {N} in results/acc_tesla_t4.csv: left out")
                continue
            latest = found[-1]  # rows are in time order
            rows.append((name, latest["device"], float(latest["mlups_median"]), bytes_per_cell,
                         "openacc", "nvc++ -acc", 1))

    # MPI on the CPU: one strip per process, the most processes measured.
    mpi_cpu = [r for r in read_csv("mpi_cpu_m1.csv") if int(r["nx"]) == N]
    most = max(mpi_cpu, key=lambda r: int(r["processes"]))
    rows.append((f'MPI ({most["processes"]} processes)', most["device"],
                 float(most["mlups_median"]), BYTES_TWO_PASSES, "mpi_cpu",
                 f'{most["processes"]} processes x 1 thread', 1))

    # MPI with the fused kernel, one GPU per process.
    mpi_gpu = read_csv("mpi_gpu_t4x2.csv")
    found = [r for r in (mpi_gpu or []) if int(r["nx"]) == N and int(r["ny"]) == N
             and int(r["gpus"]) == 2]
    if not found:
        print(f"no 2-GPU result for n = {N} in results/mpi_gpu_t4x2.csv: MPI 2 x T4 left out")
    else:
        latest = found[-1]
        rows.append(("MPI 2 x T4 fused", latest["gpu"], float(latest["mlups_median"]),
                     BYTES_FUSED, "mpi_gpu", "2 GPUs, halo via host", 2))
    return rows


def main():
    lines = changed_lines()
    ceiling = bandwidths()

    table = []
    for name, device, mlups, bytes_per_cell, model, setting, devices in collect():
        gbps = mlups * bytes_per_cell / 1000.0  # MB/s -> GB/s
        bandwidth = ceiling[device] * devices    # each device brings its own memory
        table.append({
            "variant": name,
            "device": device,
            "setting": setting,
            "n": N,
            "mlups_median": f"{mlups:.2f}",
            "bytes_per_cell_model": bytes_per_cell,
            "gbps": f"{gbps:.1f}",
            "bandwidth_gbps": f"{bandwidth:.1f}",
            "percent_of_bandwidth": f"{100.0 * gbps / bandwidth:.1f}",
            "changed_lines": lines[model],
        })

    with open(RESULTS / "comparison.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)
    print(f"wrote {RESULTS / 'comparison.csv'}")
    plot(table)


def plot(table):
    names = [row["variant"] for row in table]
    colors = [COLOR_DEVICE[row["device"]] for row in table]
    y = list(range(len(table)))[::-1]  # first variant at the top

    fig, (ax_speed, ax_lines) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True,
                                             gridspec_kw={"width_ratios": [1.6, 1]})

    # Left: speed. Log scale, because the variants span two orders of magnitude.
    mlups = [float(row["mlups_median"]) for row in table]
    ax_speed.barh(y, mlups, height=0.6, color=colors)
    ax_speed.set_xscale("log")
    ax_speed.set_xlim(1, max(mlups) * 8)
    for yi, row, value in zip(y, table, mlups):
        shown = f"{value:.1f}" if value < 100 else f"{value:.0f}"
        ax_speed.text(value * 1.1, yi, f'{shown} MLUPS · {row["percent_of_bandwidth"]} % of bandwidth',
                      va="center", fontsize=9, color=COLOR_TEXT)
    ax_speed.set_xlabel("MLUPS (median, 1024 x 1024, log scale)", color=COLOR_TEXT_SECONDARY)
    ax_speed.set_title("Speed", loc="left", color=COLOR_TEXT, fontsize=11)

    # Right: effort, the changed or new lines of solver code.
    changed = [row["changed_lines"] for row in table]
    ax_lines.barh(y, changed, height=0.6, color=colors)
    ax_lines.set_xlim(0, max(changed) * 1.25)
    for yi, value in zip(y, changed):
        ax_lines.text(value + max(changed) * 0.02, yi, str(value), va="center", fontsize=9,
                      color=COLOR_TEXT)
    ax_lines.set_xlabel("changed or new lines vs serial C++", color=COLOR_TEXT_SECONDARY)
    ax_lines.set_title("Code changes", loc="left", color=COLOR_TEXT, fontsize=11)

    ax_speed.set_yticks(y)
    ax_speed.set_yticklabels(names, color=COLOR_TEXT)
    for ax in (ax_speed, ax_lines):
        ax.grid(axis="x", color=COLOR_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(COLOR_GRID)
        ax.tick_params(colors=COLOR_TEXT_SECONDARY, length=0)

    # Legend: colour = device (never colour alone: the names say the model).
    devices = sorted({row["device"] for row in table})
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_DEVICE[d]) for d in devices]
    fig.legend(handles, devices, loc="upper right", frameon=False, ncol=len(devices),
               labelcolor=COLOR_TEXT)
    fig.suptitle("D2Q9 LBM solver: programming models compared", x=0.01, ha="left",
                 color=COLOR_TEXT, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RESULTS / "comparison.png", dpi=150)
    print(f"wrote {RESULTS / 'comparison.png'}")


if __name__ == "__main__":
    main()
