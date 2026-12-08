"""Render the batch comparison using the event-based analytical roofline."""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator


def main():
    directory = Path(__file__).resolve().parent
    data = json.loads(subprocess.check_output([sys.executable, directory / "analyze.py"]))
    ridge = data["ridge_FLOP_per_byte"]
    peak = data["nominal_FP32_TFLOP_s"]
    bandwidth = data["nominal_bandwidth_TB_s"]
    crossover = data["analytical_crossover_batch_if_schedule_is_fixed"]

    navy = "#244B70"
    green = "#00786F"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(6.8, 4.7))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.23, top=0.83)
    fig.text(0.13, 0.94, "A100 PCIe FP32 roofline", fontsize=15, weight="bold")
    fig.text(0.13, 0.89, "FNO forward   ·   128 × 256 grid   ·   256 channels   ·   32 × 32 modes per band",
             fontsize=9.5)

    left, right = 3.4, 28
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set(xlim=(left, right), ylim=(3.5, 28),
           xlabel="Estimated arithmetic intensity (FLOP/byte)", ylabel="Throughput (TFLOP/s)")
    for axis, ticks in [(ax.xaxis, [4, 6, 8, 12, 16, 24]), (ax.yaxis, [4, 6, 8, 12, 16, 24])]:
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FixedFormatter([str(tick) for tick in ticks]))
        axis.set_minor_locator(NullLocator())
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E6EAED", lw=0.7)
    ax.set_axisbelow(True)
    ax.plot([left, ridge, right], [bandwidth * left, peak, peak], color=navy, lw=2.4)
    ax.vlines(ridge, 3.5, peak, color="#8897A1", ls=(0, (3, 3)), lw=1, zorder=1)
    ax.scatter(ridge, peak, facecolors="white", edgecolors=navy, marker="D", s=45, zorder=4)
    ax.annotate(f"Ridge at {ridge:.2f} FLOP/byte\nModeled near batch {crossover:.0f}",
                (ridge, peak), xytext=(-12, 8), textcoords="offset points", ha="right", fontsize=10,
                linespacing=1.35)
    ax.annotate(f"FP32 peak  {peak:.1f}", (right, peak), xytext=(-2, 7),
                textcoords="offset points", ha="right", color=navy, fontsize=10)
    ax.annotate(f"Bandwidth roof\n{bandwidth:.3f} TB/s", (4.8, 4.8 * bandwidth),
                xytext=(-9, 21), textcoords="offset points", ha="center", color=navy, fontsize=10)

    for index, case in enumerate(data["cases"]):
        x = case["estimated_FLOP_per_byte"]
        y = case["effective_TFLOP_s"]
        ax.scatter(x, y, s=53, color=green, edgecolors="white", linewidth=0.8, zorder=4,
                   label="Effective throughput from measured latency" if index == 0 else None)
        offset = -7 if x < ridge else 7
        ax.annotate(f"Batch {case['batch_size']}   {y:.2f}", (x, y), xytext=(offset, -2),
                    ha="right" if x < ridge else "left", va="center", textcoords="offset points",
                    weight="bold", fontsize=10)
    fig.legend(loc="lower center", bbox_to_anchor=(0.55, 0.006), frameon=False, fontsize=9, handlelength=1)
    fig.savefig(directory / "roofline.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
