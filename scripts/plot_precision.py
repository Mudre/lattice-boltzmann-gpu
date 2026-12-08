"""double against float on the Tesla T4: speed and accuracy side by side.

Usage (from any folder):
    python3 scripts/plot_precision.py

Reads only measured results from results/:
    gpu_float_tesla_t4.csv          CUDA two kernels and fused, double and float,
                                    measured in the same Colab session (block 64)
    poiseuille_convergence.csv      L2 error in double (Apple M1; the GPU gives the
                                    same numbers in double, see poiseuille_gpu_tesla_t4.csv)
    poiseuille_float_tesla_t4.csv   L2 error in float on the T4

Writes results/precision.csv and results/precision.png.
comparison.png stays double only: float is a different trade (speed against accuracy).
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files, no window needed
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
N = 1024  # the size of comparison.png

# Colours encode the precision, not the device, so they are not the M1/T4 colours of
# the other plots. Checked with the dataviz palette validator (light mode: all pass;
# the aqua is below 3:1 against white, so every mark also carries a text label).
COLOR_PRECISION = {"double": "#00b894", "float": "#6a4ce2"}
COLOR_TEXT = "#191919"
COLOR_TEXT_SECONDARY = "#666666"
COLOR_GRID = "#e5e5e5"
VARIANT_LABELS = {"two_kernels": "CUDA two kernels", "fused": "CUDA fused"}


def read_csv(name):
    with open(RESULTS / name, newline="") as file:
        return list(csv.DictReader(file))


def speed_rows():
    """One dict per variant and precision at n = N."""
    rows = {}
    for r in read_csv("gpu_float_tesla_t4.csv"):
        if int(r["n"]) == N:
            rows[(r["variant"], r["precision"])] = r
    return rows


def error_rows():
    """{precision: [(ny, l2_error), ...]} sorted by ny."""
    double = [(int(r["ny"]), float(r["l2_error"])) for r in read_csv("poiseuille_convergence.csv")]
    single = [(int(r["ny"]), float(r["l2_error"]))
              for r in read_csv("poiseuille_float_tesla_t4.csv")]
    return {"double": sorted(double), "float": sorted(single)}


def write_csv(speed):
    with open(RESULTS / "precision.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["gpu", "n", "variant", "mlups_double", "mlups_float", "speedup",
                         "percent_double", "percent_float"])
        for variant in VARIANT_LABELS:
            d, f = speed[(variant, "double")], speed[(variant, "float")]
            speedup = float(f["mlups_median"]) / float(d["mlups_median"])
            writer.writerow([d["gpu"], N, variant, d["mlups_median"], f["mlups_median"],
                             f"{speedup:.2f}", d["percent"], f["percent"]])


def style(ax):
    ax.grid(which="major", color=COLOR_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(COLOR_GRID)
    ax.tick_params(colors=COLOR_TEXT_SECONDARY)


def plot_speed(ax, speed):
    width = 0.36
    for k, variant in enumerate(VARIANT_LABELS):
        for j, precision in enumerate(["double", "float"]):
            r = speed[(variant, precision)]
            median = float(r["mlups_median"])
            low, high = float(r["mlups_min"]), float(r["mlups_max"])
            x = k + (j - 0.5) * (width + 0.04)  # small gap between the two bars
            ax.bar(x, median, width, color=COLOR_PRECISION[precision],
                   label=precision if k == 0 else None)
            ax.errorbar(x, median, yerr=[[median - low], [high - median]],
                        color=COLOR_TEXT_SECONDARY, capsize=3, linewidth=1)
            ax.text(x, high + 60, f"{median:.0f}\n{precision}", ha="center", va="bottom",
                    fontsize=8, color=COLOR_TEXT)
        d, f = speed[(variant, "double")], speed[(variant, "float")]
        ax.text(k, -380, f"bandwidth used\n{float(d['percent']):.1f} % → {float(f['percent']):.1f} %",
                ha="center", va="top", fontsize=8, color=COLOR_TEXT_SECONDARY)
    ax.set_xticks(range(len(VARIANT_LABELS)))
    ax.set_xticklabels(VARIANT_LABELS.values(), color=COLOR_TEXT)
    ax.set_ylim(0, 3800)
    ax.set_ylabel("MLUPS (median, bars: min to max)", color=COLOR_TEXT_SECONDARY)
    ax.set_title(f"Speed, {N} x {N}", loc="left", color=COLOR_TEXT, fontsize=10)
    style(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=COLOR_TEXT)


def plot_error(ax, errors):
    labels = {"double": "double (same on M1 and T4)", "float": "float (T4)"}
    for precision, points in errors.items():
        ny = [p[0] for p in points]
        err = [p[1] for p in points]
        ax.plot(ny, err, color=COLOR_PRECISION[precision], linewidth=2, marker="o",
                markersize=8, markeredgecolor="white", markeredgewidth=2, label=labels[precision])
        ax.annotate(precision, (ny[-1], err[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color=COLOR_TEXT)
    # Reference: slope -2 (second order), drawn at half the height of the first double
    # point, because through the point it would hide the double line completely.
    ny0, err0 = errors["double"][0]
    ny_ref = [ny0, errors["double"][-1][0]]
    ax.plot(ny_ref, [0.5 * err0 * (n / ny0) ** -2 for n in ny_ref], color=COLOR_TEXT_SECONDARY,
            linestyle="--", linewidth=1, label="slope −2 (reference)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([p[0] for p in errors["double"]])
    ax.set_xticklabels([str(p[0]) for p in errors["double"]])
    ax.set_xlim(12, 190)
    ax.set_xlabel("cells across the channel (ny)", color=COLOR_TEXT_SECONDARY)
    ax.set_ylabel("relative L2 error (log scale)", color=COLOR_TEXT_SECONDARY)
    ax.set_title("Accuracy, Poiseuille flow", loc="left", color=COLOR_TEXT, fontsize=10)
    style(ax)
    ax.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=COLOR_TEXT)


def main():
    speed = speed_rows()
    errors = error_rows()
    write_csv(speed)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6))
    plot_speed(left, speed)
    plot_error(right, errors)
    gpu = speed[("fused", "float")]["gpu"]
    fig.suptitle(f"double vs float on the {gpu}", x=0.06, ha="left", color=COLOR_TEXT,
                 fontsize=12)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(RESULTS / "precision.png", dpi=150)
    print("wrote", RESULTS / "precision.csv", "and", RESULTS / "precision.png")


if __name__ == "__main__":
    main()
