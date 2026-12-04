"""Runs the poiseuille program for several channel widths and plots the results.

Usage (from the repository root, after building):
    python3 scripts/plot_poiseuille.py [--exe build/poiseuille] [--out results]

Writes to the output folder:
    poiseuille_profile_ny32.csv / .png     velocity profile, numerical vs exact
    poiseuille_convergence.csv / .png      relative L2 error vs ny (log-log)
"""

import argparse
import csv
import platform
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files, no window needed
import matplotlib.pyplot as plt
import numpy as np

NY_VALUES = [16, 32, 64, 128]
PROFILE_NY = 32

# Colours: categorical slot 1 for the measured (numerical) data, a neutral
# grey for the reference (exact solution, fitted slope), text inks for text.
COLOR_NUMERICAL = "#257de0"
COLOR_REFERENCE = "#666666"
COLOR_TEXT = "#191919"
COLOR_GRID = "#e5e5e5"


def device_name():
    """CPU name for the CSV files, e.g. 'Apple M1'."""
    if platform.system() == "Darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, check=True)
            return out.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def run_poiseuille(exe, ny):
    """Runs the program once and returns steps, l2 error and the profile."""
    out = subprocess.run([str(exe), str(ny)], capture_output=True, text=True, check=True)
    steps, l2_error = None, None
    rows = []
    for line in out.stdout.splitlines():
        if line.startswith("#"):
            # summary lines like "# ny=32 steps=18377 converged=yes"
            for item in line[1:].split():
                key, value = item.split("=")
                if key == "steps":
                    steps = int(value)
                elif key == "l2_error":
                    l2_error = float(value)
        elif line and line[0].isdigit():
            y, u_num, u_exact = line.split(",")
            rows.append((int(y), float(u_num), float(u_exact)))
    return steps, l2_error, rows


def style_axes(ax):
    """Recessive grid and axes, text in the text colour."""
    ax.grid(True, color=COLOR_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=COLOR_TEXT)


def plot_profile(rows, ny, path):
    s_cells = np.array([y + 0.5 for y, _, _ in rows])  # cell centres
    u_num = np.array([u for _, u, _ in rows])
    u_max = max(u for _, _, u in rows)

    # Exact parabola drawn continuously from wall (s = 0) to wall (s = ny).
    nu = (0.8 - 0.5) / 3.0
    g = 8.0 * nu * 0.05 / ny**2
    s_fine = np.linspace(0.0, ny, 400)
    u_fine = g / (2.0 * nu) * s_fine * (ny - s_fine)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(u_fine, s_fine, color=COLOR_REFERENCE, linewidth=2, label="exact")
    ax.plot(u_num, s_cells, "o", color=COLOR_NUMERICAL, markersize=6,
            markeredgecolor="white", markeredgewidth=1, label="LBM (cell centres)")
    for s_wall in (0.0, ny):
        ax.axhline(s_wall, color=COLOR_TEXT, linewidth=1, linestyle="--")
    ax.text(u_max * 1.02, 0.0, "wall", va="bottom", ha="right", color=COLOR_TEXT, fontsize=9)
    ax.text(u_max * 1.02, ny, "wall", va="top", ha="right", color=COLOR_TEXT, fontsize=9)

    ax.set_xlabel("u_x (lattice units)", color=COLOR_TEXT)
    ax.set_ylabel("s = y + 0.5 (distance from bottom wall)", color=COLOR_TEXT)
    ax.set_title(f"Poiseuille profile, ny = {ny}", color=COLOR_TEXT)
    ax.set_xlim(0.0, u_max * 1.05)
    style_axes(ax)
    ax.legend(frameon=False, labelcolor=COLOR_TEXT, loc="center left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_convergence(ny_values, errors, path):
    log_ny, log_err = np.log(ny_values), np.log(errors)
    slope, intercept = np.polyfit(log_ny, log_err, 1)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    fit = np.exp(intercept) * np.array(ny_values, dtype=float) ** slope
    ax.loglog(ny_values, fit, color=COLOR_REFERENCE, linewidth=2, linestyle="--",
              label=f"fit, slope {slope:.2f}")
    ax.loglog(ny_values, errors, "o-", color=COLOR_NUMERICAL, linewidth=2, markersize=7,
              markeredgecolor="white", markeredgewidth=1, label="measured L2 error")

    ax.set_xticks(ny_values)
    ax.set_xticklabels([str(n) for n in ny_values])
    ax.minorticks_off()
    ax.set_xlabel("ny (cells across the channel)", color=COLOR_TEXT)
    ax.set_ylabel("relative L2 error", color=COLOR_TEXT)
    ax.set_title(f"Poiseuille convergence: measured slope = {slope:.2f}", color=COLOR_TEXT)
    style_axes(ax)
    ax.legend(frameon=False, labelcolor=COLOR_TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return slope


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", default="build/poiseuille", help="path to the poiseuille program")
    parser.add_argument("--out", default="results", help="output folder")
    args = parser.parse_args()

    exe, out = Path(args.exe), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = device_name()

    results = {}
    for ny in NY_VALUES:
        print(f"running ny = {ny} ...", flush=True)
        results[ny] = run_poiseuille(exe, ny)

    # Profile for one width: CSV and image.
    _, _, rows = results[PROFILE_NY]
    with open(out / f"poiseuille_profile_ny{PROFILE_NY}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["device", "ny", "y", "u_numerical", "u_exact"])
        for y, u_num, u_exact in rows:
            writer.writerow([device, PROFILE_NY, y, f"{u_num:.12e}", f"{u_exact:.12e}"])
    plot_profile(rows, PROFILE_NY, out / f"poiseuille_profile_ny{PROFILE_NY}.png")

    # Error vs width: CSV and log-log image.
    errors = [results[ny][1] for ny in NY_VALUES]
    with open(out / "poiseuille_convergence.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["device", "ny", "steps", "l2_error"])
        for ny in NY_VALUES:
            steps, l2_error, _ = results[ny]
            writer.writerow([device, ny, steps, f"{l2_error:.6e}"])
    slope = plot_convergence(NY_VALUES, errors, out / "poiseuille_convergence.png")

    print(f"device: {device}")
    for ny, err in zip(NY_VALUES, errors):
        print(f"ny = {ny:4d}   l2_error = {err:.3e}")
    print(f"measured slope = {slope:.2f}")


if __name__ == "__main__":
    main()
