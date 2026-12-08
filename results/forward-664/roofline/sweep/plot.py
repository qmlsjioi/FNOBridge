"""Plot the complete A100 forward sweep from the per-configuration table."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, StrMethodFormatter

from analyze import PEAK_TB_S, PEAK_TFLOP_S, RIDGE


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "per_configuration.csv").open() as table:
        rows = list(csv.DictReader(table))

    fig, ax = plt.subplots(figsize=(7.4, 5.1))
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.23, top=0.88)
    ax.set_title(f"A100 PCIe roofline  ·  {len(rows)} FNO layer configurations",
                 loc="left", fontsize=14, fontweight="bold", pad=16)
    ax.set(xscale="log", yscale="log", xlim=(1.0, 26), ylim=(1.12, 29),
           xlabel="Estimated arithmetic intensity (FLOP/byte)",
           ylabel="Effective throughput (TFLOP/s)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e5e8", linewidth=0.75)
    for axis, ticks in [(ax.xaxis, [1, 2, 4, 8, 12, 16, 24]),
                        (ax.yaxis, [1.5, 2, 4, 8, 12, 16, 24])]:
        axis.set_ticks(ticks)
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.set_minor_locator(NullLocator())

    navy = "#244b70"
    ax.plot([1, RIDGE, 26], [PEAK_TB_S, PEAK_TFLOP_S, PEAK_TFLOP_S],
            color=navy, linewidth=2.1)
    ax.vlines(RIDGE, 1.12, PEAK_TFLOP_S, color="#85919d",
              linestyles=(0, (3, 3)), linewidth=1)
    ax.scatter(RIDGE, PEAK_TFLOP_S, facecolors="white", edgecolors=navy,
               linewidth=1.25, marker="D", s=40, zorder=3)
    ax.annotate(f"Ridge at {RIDGE:.2f} FLOP/byte", (RIDGE, PEAK_TFLOP_S),
                xytext=(-9, 8), textcoords="offset points", ha="right", fontsize=10)
    ax.text(17.7, 21.0, f"FP32 peak {PEAK_TFLOP_S}", ha="center", color=navy, fontsize=10)
    ax.text(2.0, 4.1, f"Bandwidth roof\n{PEAK_TB_S} TB/s", ha="center", color=navy, fontsize=10)

    for side, color, marker, size, alpha in [
        ("bandwidth", "#16796e", "o", 18, 0.36),
        ("compute", "#93412f", "D", 36, 0.88),
    ]:
        subset = [r for r in rows if r["roofline_side"] == side]
        ax.scatter([float(r["flop_per_byte"]) for r in subset],
                   [float(r["effective_tflop_s"]) for r in subset],
                   color=color, marker=marker, s=size, alpha=alpha, linewidths=0,
                   label=f"{side.capitalize()} side ({len(subset)})")

    fig.legend(loc="lower center", bbox_to_anchor=(0.54, 0.037), frameon=False,
               ncol=2, fontsize=10, handletextpad=0.25, columnspacing=2)
    fig.savefig(directory / "roofline.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
