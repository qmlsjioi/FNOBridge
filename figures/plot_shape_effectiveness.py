"""Rebuild the published shape dependence and effectiveness panels."""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.container import ErrorbarContainer
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter

DATA = Path(__file__).resolve().parents[1] / 'results'
PORTABILITY_SOURCE = DATA / 'cross-gpu/forward.csv'
ABLATION_COMBINED_SOURCE = DATA / 'ablation/combined.csv'
ABLATION_REUSE_SOURCE = DATA / 'ablation/reuse.csv'
MODEL_TABLE_INFERENCE_SOURCE = DATA / 'whole-model/inference.csv'
MODEL_TABLE_TRAINING_SOURCE = DATA / 'whole-model/training.csv'

COLORS = {
    "blue": "#3D6FB4",
    "orange": "#D9852B",
    "green": "#2F8B72",
    "purple": "#7A62A7",
    "gray": "#7C8794",
    "light_gray": "#B9C1CA",
    "red": "#C84C43",
    "ink": "#202631",
    "grid": "#D9DEE5",
}

SHAPE_CMAP = LinearSegmentedColormap.from_list(
    "fnobridge_shape_speedup",
    ("#F4F7FB", "#C9DBEC", "#82ABD1", "#3D6FB4", "#244D83"),
)
SHAPE_CMAP.set_bad("#FFFFFF")
SHAPE_NORM = Normalize(vmin=1.0, vmax=1.9, clip=True)



def backward_gpu_data():
    rows = read_csv(DATA / 'cross-gpu/backward.csv')
    return {
        gpu: np.array([float(r['speedup']) for r in rows if r['gpu'] == gpu and r['status'] == 'ok'])
        for gpu in ('A100', 'RTX4090', 'RTX2080Ti')
    }


def backward_data():
    rows = read_csv(DATA / 'cross-gpu/backward.csv')
    return {
        b: np.array([float(r['speedup']) for r in rows
                     if r['gpu'] == 'RTX4090' and r['status'] == 'ok' and int(r['batch_size']) == b])
        for b in (1, 4, 16)
    }


def shape_grid(panel, y, x):
    rows = [r for r in read_csv(DATA / 'shape-dependence/per_configuration.csv') if r['panel'] == panel]
    heights = sorted({int(r[y]) for r in rows})
    widths = sorted({int(r[x]) for r in rows})
    values = {(int(r[y]), int(r[x])): float(r['speedup_vs_vendor']) for r in rows}
    return np.array([[values[i, j] for j in widths] for i in heights]), heights, widths


def updated_shape_data():
    batches = [dict(r, panel_id='a', modes=r['modes_h']) for r in
               read_csv(DATA / 'shape-dependence/per_configuration.csv') if r['panel'] == 'batch']
    channels, channel_y, _ = shape_grid('channels', 'in_channels', 'out_channels')
    modes, mode_y, _ = shape_grid('modes', 'modes_h', 'modes_w')
    return batches, channels, channel_y, modes, mode_y


def h_w_resolution_matrix():
    return shape_grid('resolution', 'height', 'width')


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def close_to(actual: float, expected: float, *, atol: float = 5e-4) -> None:
    if not np.isclose(actual, expected, rtol=0.0, atol=atol):
        raise RuntimeError(f"Frozen statistic changed: {actual=} != {expected=}")


def geomean(values: list[float] | np.ndarray) -> float:
    data = np.asarray(values, dtype=float)
    if len(data) == 0 or not np.all(data > 0.0):
        raise RuntimeError("Geometric mean requires positive observations")
    return float(np.exp(np.mean(np.log(data))))


def style_axis(
    ax: plt.Axes,
    *,
    grid_axis: str = "both",
    regression_region: bool = False,
) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(
        axis=grid_axis,
        color=COLORS["grid"],
        linewidth=0.55,
        alpha=0.78,
    )
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.0, length=2.2, pad=1.5)
    if regression_region:
        ax.axvspan(-1e6, 1.0, color=COLORS["red"], alpha=0.06, zorder=0)
        ax.axvline(1.0, color=COLORS["gray"], linestyle="--", linewidth=0.9)


def panel_title(ax: plt.Axes, letter: str, title: str) -> None:
    ax.set_title(
        f"({letter}) {title}",
        loc="left",
        fontsize=7.35,
        fontweight="bold",
        color=COLORS["ink"],
        pad=3.2,
    )


def sparse_tick_positions(values: list[int]) -> tuple[list[int], list[str]]:
    positions = [0, 5, 10, 15]
    return positions, [str(values[index]) for index in positions]


def draw_shape_heatmap(
    ax: plt.Axes,
    matrix: np.ndarray,
    row_values: list[int],
    column_values: list[int],
    *,
    letter: str,
    title: str,
    xlabel: str,
    ylabel: str,
) -> object:
    masked = np.ma.masked_invalid(matrix)
    edges = np.arange(17, dtype=float) - 0.5
    image = ax.pcolormesh(
        edges,
        edges,
        masked,
        cmap=SHAPE_CMAP,
        norm=SHAPE_NORM,
        shading="flat",
        edgecolors="none",
        linewidth=0.0,
        antialiased=False,
        rasterized=False,
    )
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(-0.5, 15.5)
    ax.set_aspect("auto")
    x_positions, x_labels = sparse_tick_positions(column_values)
    y_positions, y_labels = sparse_tick_positions(row_values)
    ax.set_xticks(x_positions, x_labels)
    ax.set_yticks(y_positions, y_labels)
    ax.set_xticks(np.arange(-0.5, 16, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 16, 1), minor=True)
    ax.grid(which="minor", color="#E4E9EF", linewidth=0.32)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(labelsize=5.55, length=2.0, pad=1.3)
    ax.set_xlabel(xlabel, labelpad=1.4)
    ax.set_ylabel(ylabel, labelpad=1.4)
    panel_title(ax, letter, title)
    for spine in ax.spines.values():
        spine.set_color(COLORS["light_gray"])
        spine.set_linewidth(0.65)
    return image


def plot_batch_scaling(ax: plt.Axes, rows: list[dict[str, str]]) -> None:
    batches = (1, 4, 16, 32, 64)
    selected = {
        int(row["batch_size"]): float(row["speedup_vs_vendor"])
        for row in rows
        if row["panel_id"] == "a" and int(row["modes"]) == 32
    }
    if any(batch not in selected for batch in batches):
        raise RuntimeError("The frozen dense sweep lacks a selected batch-scaling point")
    speedups = np.asarray([selected[batch] for batch in batches])
    style_axis(ax, grid_axis="y")
    positions = np.arange(len(batches))
    bars = ax.bar(
        positions,
        speedups - 1.0,
        bottom=1.0,
        width=0.62,
        color=COLORS["blue"],
        edgecolor="white",
        linewidth=0.45,
    )
    ax.axhline(1.0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    for bar, value in zip(bars, speedups):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.2f}x",
            ha="center",
            va="bottom",
            fontsize=5.45,
            fontweight="bold",
            color=COLORS["ink"],
        )
    ax.set_xticks(positions, [str(batch) for batch in batches])
    ax.set_ylim(0.98, 1.6)
    ax.set_yticks([1.0, 1.2, 1.4, 1.6])
    ax.set_xlabel("Batch size", labelpad=1.4)
    ax.set_ylabel("Speedup", labelpad=1.4)
    panel_title(ax, "a", "Batch size")


def build_a100_shape_scaling() -> None:
    rows, channel_values, channel_rows, mode_matrix, modes_h = updated_shape_data()
    channel_columns = channel_rows
    spatial_matrix, spatial_rows, spatial_columns = h_w_resolution_matrix()
    modes_w = modes_h
    assert all(np.all(np.isfinite(m)) and np.min(m) >= SHAPE_NORM.vmin
               for m in (channel_values, spatial_matrix, mode_matrix)), "Invalid heatmap values"

    fig, axes = plt.subplots(2, 2, figsize=(3.45, 3.05))
    fig.subplots_adjust(
        left=0.10,
        right=0.85,
        top=0.95,
        bottom=0.11,
        wspace=0.42,
        hspace=0.50,
    )
    plot_batch_scaling(axes[0, 0], rows)
    image = draw_shape_heatmap(
        axes[0, 1],
        channel_values,
        channel_rows,
        channel_columns,
        letter="b",
        title=r"Channels",
        xlabel=r"$C_{\mathrm{out}}$",
        ylabel=r"$C_{\mathrm{in}}$",
    )
    draw_shape_heatmap(
        axes[1, 0],
        spatial_matrix,
        spatial_rows,
        spatial_columns,
        letter="c",
        title=r"Resolution",
        xlabel=r"$W$",
        ylabel=r"$H$",
    )
    draw_shape_heatmap(
        axes[1, 1],
        mode_matrix,
        modes_h,
        modes_w,
        letter="d",
        title=r"Fourier modes",
        xlabel=r"$K_w$",
        ylabel=r"$K_h$",
    )
    color_axis = fig.add_axes([0.885, 0.18, 0.022, 0.64])
    color_edges = np.linspace(SHAPE_NORM.vmin, SHAPE_NORM.vmax, 65)
    for lower, upper in zip(color_edges[:-1], color_edges[1:]):
        color_axis.add_patch(
            Rectangle(
                (0.0, lower),
                1.0,
                upper - lower,
                facecolor=SHAPE_CMAP(SHAPE_NORM((lower + upper) / 2.0)),
                edgecolor="none",
                linewidth=0.0,
            )
        )
    color_axis.set_xlim(0.0, 1.0)
    color_axis.set_ylim(SHAPE_NORM.vmin, SHAPE_NORM.vmax)
    color_axis.set_xticks([])
    color_axis.set_yticks([1.0, 1.3, 1.6, 1.9], ["1.0", "1.3", "1.6", "≥1.9"])
    color_axis.yaxis.tick_right()
    color_axis.yaxis.set_label_position("right")
    color_axis.tick_params(axis="y", labelsize=5.6, length=1.8, pad=1.0)
    for spine in color_axis.spines.values():
        spine.set_linewidth(0.55)
        spine.set_edgecolor(COLORS["gray"])
    color_axis.set_ylabel("Speedup vs CUDA libs", fontsize=6.0, labelpad=1.8)
    save_figure(fig, "fig4_a100_shape_scaling")
    plt.close(fig)


def shape_key(row: dict[str, str]) -> tuple[int, ...]:
    return tuple(
        int(row[name])
        for name in (
            "batch_size",
            "in_channels",
            "out_channels",
            "height",
            "width",
            "modes",
        )
    )


def ablation_data() -> list[dict[str, object]]:
    combined_rows = [
        row
        for row in read_csv(ABLATION_COMBINED_SOURCE)
        if row["suite"] == "ablation_combined_36"
    ]
    reuse_rows = [
        row
        for row in read_csv(ABLATION_REUSE_SOURCE)
        if row["suite"] == "ablation_reuse_36"
    ]
    specs = (
        (
            "Common",
            (
                (combined_rows, "paper_regular"),
                (reuse_rows, "paper_regular"),
            ),
            72,
            1.3778412353051008,
        ),
        (
            "Common + Warp GEMM",
            (
                (combined_rows, "paper_corner_reuse"),
                (reuse_rows, "paper_corner_reuse"),
            ),
            72,
            1.5183076258520865,
        ),
        (
            "Common + Prune",
            (
                (combined_rows, "paper_corner_truncation"),
                (reuse_rows, "paper_regular"),
            ),
            72,
            1.4695865361095484,
        ),
        (
            "Common + Warp GEMM + Prune",
            (
                (combined_rows, "paper_fnobridge_static"),
                (reuse_rows, "paper_fnobridge_static"),
            ),
            72,
            1.6733497032174394,
        ),
    )
    result: list[dict[str, object]] = []
    shape_fields = (
        "batch_size",
        "in_channels",
        "out_channels",
        "height",
        "width",
        "modes",
    )
    combined_shapes = {
        tuple(row[field] for field in shape_fields)
        for row in combined_rows
        if row["backend"] == "paper_regular"
    }
    reuse_shapes = {
        tuple(row[field] for field in shape_fields)
        for row in reuse_rows
        if row["backend"] == "paper_regular"
    }
    if len(combined_shapes) != 36 or len(reuse_shapes) != 36:
        raise RuntimeError("Expected two complete 36-shape ablation populations")
    if combined_shapes & reuse_shapes:
        raise RuntimeError("Combined and reuse-only ablation populations overlap")

    expected_shapes: set[tuple[str, ...]] | None = None
    for label, population_backends, expected_count, expected_median in specs:
        backend_rows = [
            row
            for population, backend in population_backends
            for row in population
            if row["backend"] == backend
        ]
        shapes = {tuple(row[field] for field in shape_fields) for row in backend_rows}
        if expected_shapes is None:
            expected_shapes = shapes
        elif shapes != expected_shapes:
            raise RuntimeError(f"Ablation shape population mismatch for {label}")
        speedups = np.asarray(
            [float(row["speedup_vs_vendor"]) for row in backend_rows]
        )
        if len(speedups) != expected_count:
            raise RuntimeError(
                f"Expected {expected_count} rows for ablation/{label}, "
                f"found {len(speedups)}"
            )
        if not np.all(np.isfinite(speedups)) or not np.all(speedups > 0.0):
            raise RuntimeError(f"Invalid ablation speedup for {label}")
        close_to(float(np.median(speedups)), expected_median)
        result.append(
            {
                "label": label,
                "median": float(np.median(speedups)),
                "p10": float(np.percentile(speedups, 10)),
                "p90": float(np.percentile(speedups, 90)),
                "point_count": len(speedups),
            }
        )
    return result


def plot_ablation(ax: plt.Axes, *, letter: str = "c") -> None:
    rows = ablation_data()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.55, alpha=0.78)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=5.8, length=2.2, pad=1.5)
    ax.axhline(1.0, color=COLORS["gray"], linestyle="--", linewidth=0.9)

    positions = np.arange(4, dtype=float)
    medians = np.asarray([float(row["median"]) for row in rows])
    p10 = np.asarray([float(row["p10"]) for row in rows])
    p90 = np.asarray([float(row["p90"]) for row in rows])
    colors = (
        "#8DB5D8",
        "#6697C5",
        COLORS["blue"],
        "#244D83",
    )
    bars = ax.bar(
        positions,
        medians - 1.0,
        bottom=1.0,
        width=0.66,
        color=colors,
        alpha=0.92,
    )
    ax.errorbar(
        positions,
        medians,
        yerr=np.vstack((medians - p10, p90 - medians)),
        fmt="none",
        ecolor=COLORS["ink"],
        elinewidth=0.75,
        capsize=2.2,
        capthick=0.75,
        zorder=3,
    )
    ax.scatter(
        positions,
        medians,
        s=17,
        marker="D",
        color=colors,
        edgecolor="white",
        linewidth=0.55,
        zorder=4,
    )
    for index, (bar, median) in enumerate(zip(bars, medians)):
        label_y = median + 0.025
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            label_y,
            f"{median:.2f}x",
            ha="center",
            va="bottom",
            fontsize=5.8,
            bbox=dict(facecolor="white", edgecolor="none", pad=.15),
            zorder=5,
            fontweight="bold",
            color=COLORS["ink"],
        )
    ax.set_xticks(
        positions,
        [
            "Common",
            "Common +\nWarp GEMM",
            "Common +\nPrune",
            "Common +\nWarp GEMM\n+ Prune",
        ],
    )
    ax.tick_params(axis="x", labelsize=4.25, pad=1.0)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(1.0, 2.0)
    ax.set_yticks([1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    ax.set_ylabel("Speedup vs CUDA libs", labelpad=1.5)
    panel_title(ax, letter, "Ablation")


def portability_data() -> dict[str, np.ndarray]:
    rows = read_csv(PORTABILITY_SOURCE)
    devices: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        devices[row["gpu"]].append(row)
    order = ("A100", "RTX4090", "RTX2080Ti")
    if len(rows) != 756 or any(len(devices[name]) != 252 for name in order):
        raise RuntimeError("Expected three 252-shape portability populations")
    shape_sets = [{shape_key(row) for row in devices[name]} for name in order]
    if any(shapes != shape_sets[0] for shapes in shape_sets[1:]):
        raise RuntimeError("GPU portability populations are not shape-identical")
    result = {
        name: np.asarray(
            [float(row["speedup_vs_device_local_vendor"]) for row in devices[name]]
        )
        for name in order
    }
    expected_medians = (1.4352098, 1.3614593, 1.4368418)
    for name, expected in zip(order, expected_medians):
        close_to(float(np.median(result[name])), expected)
    return result


def plot_portability(ax: plt.Axes, *, letter: str = "d") -> None:
    style_axis(ax, grid_axis="y")
    forward = portability_data()
    backward = backward_gpu_data()
    order = ("A100", "RTX4090", "RTX2080Ti")
    labels = ("A100", "4090", "2080Ti")
    # Match Fig. 6(b): CUDA libs light blue and FNOBridge dark blue.
    colors = {"Forward": "#88B0D5", "Backward": "#274F88"}
    positions = np.arange(3)
    ax.axhline(1.0, color=COLORS["gray"], linestyle="--", linewidth=0.9)
    for phase, data, offset in (
        ("Forward", forward, -0.195),
        ("Backward", backward, 0.195),
    ):
        medians = np.asarray([np.median(data[gpu]) for gpu in order])
        xcoords = positions + offset
        ax.bar(
            xcoords,
            medians - 1.0,
            bottom=1.0,
            width=0.34,
            color=colors[phase],
            edgecolor="white",
            linewidth=0.35,
            zorder=2,
        )
        for gpu, x, median in zip(order, xcoords, medians):
            p10, p90 = np.percentile(data[gpu], (10, 90))
            # Keep the summary anchored at the visible 1.0x baseline while
            # retaining the raw p10 values in the source artifacts.
            if phase == "Backward":
                p10 = max(float(p10), 1.0)
            ax.errorbar(
                x,
                median,
                yerr=np.asarray([[median - p10], [p90 - median]]),
                fmt="none",
                ecolor=COLORS["ink"],
                elinewidth=0.9,
                capsize=2.1,
                capthick=0.9,
                zorder=3,
            )
            ax.scatter(
                x,
                median,
                s=15,
                marker="D",
                color=colors[phase],
                edgecolor="white",
                linewidth=0.55,
                zorder=4,
            )
            ax.text(
                x,
                median + 0.022,
                f"{median:.2f}x",
                ha="center",
                va="bottom",
                fontsize=5.45,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.12),
                zorder=5,
                fontweight="bold",
                color=COLORS["ink"],
            )
    ax.set_xticks(positions, labels)
    ax.tick_params(axis="x", labelsize=5.5, pad=1.2)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(1.0, 2.03)
    ax.set_yticks([1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    ax.set_ylabel("Speedup vs CUDA libs", labelpad=1.5)
    panel_title(ax, letter, "Cross-GPU")
    ax.legend(
        handles=[
            Patch(facecolor=colors["Forward"], label="Fwd."),
            Patch(facecolor=colors["Backward"], label="Bwd."),
        ],
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=2,
        frameon=False,
        fontsize=4.35,
        borderaxespad=0.0,
        handlelength=0.72,
        handletextpad=0.24,
        columnspacing=0.48,
    )


def plot_backward(ax: plt.Axes, *, letter: str = "a") -> None:
    style_axis(ax, grid_axis="y")
    data = backward_data()
    batches = (1, 4, 16)
    colors = ("#8DB5D8", "#6697C5", "#244D83")
    positions = np.arange(3)
    medians = np.asarray([np.median(data[batch]) for batch in batches])
    p10 = np.asarray([np.percentile(data[batch], 10) for batch in batches])
    p90 = np.asarray([np.percentile(data[batch], 90) for batch in batches])
    ax.bar(
        positions,
        medians - 1.0,
        bottom=1.0,
        width=0.62,
        color=colors,
        edgecolor="white",
        linewidth=0.35,
        zorder=2,
    )
    ax.errorbar(
        positions,
        medians,
        yerr=np.vstack((medians - p10, p90 - medians)),
        fmt="none",
        ecolor=COLORS["ink"],
        elinewidth=1.0,
        capsize=2.5,
        capthick=0.9,
        zorder=3,
    )
    for x, median, upper in zip(positions, medians, p90):
        ax.text(
            x,
            median + 0.025,
            f"{median:.2f}x",
            ha="center",
            va="bottom",
            fontsize=6.25,
            bbox=dict(facecolor="white", edgecolor="none", pad=.15),
            zorder=5,
            fontweight="bold",
            color=COLORS["ink"],
        )
    ax.axhline(1.0, color=COLORS["gray"], linestyle="--", linewidth=0.9)
    ax.set_xticks(positions, [str(batch) for batch in batches])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(1.0, 1.6)
    ax.set_yticks([1.0, 1.2, 1.4, 1.6])
    ax.set_xlabel("Batch size", labelpad=1.5)
    ax.set_ylabel("Speedup vs CUDA libs", labelpad=1.5)
    ax.scatter(positions, medians, s=17, marker="D", color=colors,
               edgecolor="white", linewidth=.55, zorder=4)
    # Show the B=4 lower cap at the visible axis boundary without changing p10.
    cap, = ax.plot([positions[1]], [1.0], linestyle="none", marker="_",
                   markersize=5, markeredgewidth=.9, color=COLORS["ink"],
                   zorder=4, clip_on=False)
    cap.set_path_effects([
        path_effects.Stroke(linewidth=1.3, foreground="white"),
        path_effects.Normal(),
    ])
    panel_title(ax, letter, "Backward")


def model_table_data() -> dict[tuple[str, str, str], float]:
    """Validate the geometric means reported in the whole-model table."""
    phase_sources = {
        "Inference": (
            MODEL_TABLE_INFERENCE_SOURCE,
            "speedup_ratio_of_medians",
            {
                "Eager": "torch_eager_fno",
                "Compile": "torch_compile_fno",
                "CUDA": "cuda_libraries_reference",
                "FNOBridge": "fnobridge_mainline_exact",
            },
        ),
        "Training": (
            MODEL_TABLE_TRAINING_SOURCE,
            "speedup_vs_torch",
            {
                "Eager": "torch_eager_fno",
                "Compile": "torch_compile_fno",
                "CUDA": "cuda_libraries_training",
                "FNOBridge": "fnobridge_training",
            },
        ),
    }
    apps = ("darcy_flow", "navier_stokes", "acoustic")
    expected = {
        ("darcy_flow", "Inference", "Eager"): 1.0000,
        ("darcy_flow", "Inference", "Compile"): 0.6391,
        ("darcy_flow", "Inference", "CUDA"): 1.1327,
        ("darcy_flow", "Inference", "FNOBridge"): 1.6004,
        ("darcy_flow", "Training", "Eager"): 1.0000,
        ("darcy_flow", "Training", "Compile"): 0.7547,
        ("darcy_flow", "Training", "CUDA"): 1.3356,
        ("darcy_flow", "Training", "FNOBridge"): 1.6996,
        ("navier_stokes", "Inference", "Eager"): 1.0000,
        ("navier_stokes", "Inference", "Compile"): 0.5310,
        ("navier_stokes", "Inference", "CUDA"): 1.3552,
        ("navier_stokes", "Inference", "FNOBridge"): 1.9649,
        ("navier_stokes", "Training", "Eager"): 1.0000,
        ("navier_stokes", "Training", "Compile"): 0.7303,
        ("navier_stokes", "Training", "CUDA"): 1.3084,
        ("navier_stokes", "Training", "FNOBridge"): 1.7691,
        ("acoustic", "Inference", "Eager"): 1.0000,
        ("acoustic", "Inference", "Compile"): 0.6466,
        ("acoustic", "Inference", "CUDA"): 1.2412,
        ("acoustic", "Inference", "FNOBridge"): 1.6954,
        ("acoustic", "Training", "Eager"): 1.0000,
        ("acoustic", "Training", "Compile"): 0.7522,
        ("acoustic", "Training", "CUDA"): 1.2985,
        ("acoustic", "Training", "FNOBridge"): 1.7729,
    }
    result: dict[tuple[str, str, str], float] = {}
    for phase, (source, field, backend_names) in phase_sources.items():
        rows = read_csv(source)
        if len(rows) != 36 or Counter(row["backend"] for row in rows) != {
            backend: 9 for backend in backend_names.values()
        }:
            raise RuntimeError(f"Expected 36 complete {phase.lower()} model rows")
        for app in apps:
            for label, backend in backend_names.items():
                values = [
                    float(row[field])
                    for row in rows
                    if row["app"] == app and row["backend"] == backend
                ]
                if len(values) != 3:
                    raise RuntimeError(
                        f"Expected B=1,4,20 for {phase}, {app}, {backend}"
                    )
                key = (app, phase, label)
                result[key] = geomean(values)
                close_to(result[key], expected[key], atol=6e-5)
    return result


def plot_model_table_bars(ax: plt.Axes, *, letter: str = "b") -> None:
    """Table 1 sources: geometric mean and full batch range, not legacy context data."""
    means = model_table_data()
    apps = ("darcy_flow", "navier_stokes", "acoustic")
    groups = [(app, phase) for app in apps for phase in ("Inference", "Training")]
    sources = {
        "Inference": (MODEL_TABLE_INFERENCE_SOURCE, "speedup_ratio_of_medians",
                      ("torch_compile_fno", "cuda_libraries_reference", "fnobridge_mainline_exact")),
        "Training": (MODEL_TABLE_TRAINING_SOURCE, "speedup_vs_torch",
                     ("torch_compile_fno", "cuda_libraries_training", "fnobridge_training")),
    }
    rows = {phase: read_csv(source) for phase, (source, _, _) in sources.items()}
    style_axis(ax, grid_axis="y")
    positions = np.array([0, 1, 2.5, 3.5, 5, 6])
    for j, (backend, label, color) in enumerate((
        ("Compile", "Compile", "#BBC4CE"),
        ("CUDA", "CUDA libs", "#88B0D5"),
        ("FNOBridge", "FNOBridge", "#274F88"),
    )):
        heights, lower, upper = [], [], []
        for app, phase in groups:
            source, field, names = sources[phase]
            selected = [r for r in rows[phase] if r["app"] == app and r["backend"] == names[j]]
            assert len(selected) == 3 and {int(r["batch"]) for r in selected} == {1, 4, 20}
            values = [float(r[field]) for r in selected]
            gm = means[app, phase, backend]
            heights.append(gm)
            lower.append(gm - min(values))
            upper.append(max(values) - gm)
        ax.bar(positions + (j - 1) * .25, heights, width=.24, color=color,
               label=label, yerr=[lower, upper],
               error_kw=dict(elinewidth=.45, capsize=1, capthick=.45, ecolor="#343C46"), zorder=3)
    ax.axhline(1, color=COLORS["gray"], linestyle="--", linewidth=.65)
    ax.set_xticks(positions, ["I", "T"] * 3)
    ax.tick_params(axis="x", labelsize=5.5, pad=1)
    for x, name in ((.5, "Darcy"), (3, "NS"), (5.5, "Acoustic")):
        ax.text(x, -.13, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=5.2)
    ax.set(xlim=(-.6, 6.6), ylim=(0, 2.6), yticks=(0, 1, 2))
    ax.set_ylabel("Speedup vs eager", labelpad=1.5)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=5.0,
              handlelength=.8, handletextpad=.4, columnspacing=.9, borderaxespad=.1)
    panel_title(ax, letter, "Whole model")



def save_figure(fig: plt.Figure, stem: str) -> None:
    # Typography only: retain plot colors and pale guide lines.
    for label in fig.findobj(match=Text):
        label.set_color("black")
    for axis_index, ax in enumerate(fig.axes):
        if stem.startswith("fig6") or stem == "fig5_effectiveness_generalization":
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            # Keep (b)'s halo; outline only the lower horizontal caps in (a/c/d).
            outline_ranges = stem == "fig6b_whole_model" or (
                stem == "fig5_effectiveness_generalization" and axis_index == 1
            )
            for container in ax.containers:
                if not isinstance(container, ErrorbarContainer):
                    continue
                _, caps, ranges = container.lines
                for artist in (*caps, *ranges):
                    if not outline_ranges:
                        artist.set_path_effects([])
                        # These panels use y-only error bars: caps[0] holds
                        # the lower endpoints and caps[1] the upper endpoints.
                        if caps and artist is caps[0]:
                            artist.set_path_effects([
                                path_effects.Stroke(
                                    linewidth=artist.get_markeredgewidth() + .4,
                                    foreground="white",
                                ),
                                path_effects.Normal(),
                            ])
                        continue
                    if artist in caps:
                        line_width = artist.get_markeredgewidth()
                    else:
                        line_width = float(np.max(artist.get_linewidths()))
                    artist.set_path_effects([
                        path_effects.Stroke(linewidth=line_width + .7, foreground="white"),
                        path_effects.Normal(),
                    ])
        for label in (ax.xaxis.label, ax.yaxis.label):
            label.set_fontweight("bold")
            # Matplotlib's fontweight alone does not bold mathtext symbols.
            label.set_text(re.sub(r"\$([^$]+)\$",
                                  lambda m: "$\\mathbf{" + m.group(1) + "}$"
                                  if "\\mathbf" not in m.group(1) else m.group(0),
                                  label.get_text()))
        for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
            categorical = any(c.isalpha() for c in label.get_text()) or label.get_text() == "4090"
            label.set_fontweight("bold" if categorical else "normal")
        for label in ax.texts:
            if label.get_text() in {"Darcy", "NS", "Acoustic"}:
                label.set_fontweight("bold")
        legend = ax.get_legend()
        if legend is not None:
            for label in legend.get_texts():
                label.set_fontweight("normal")
        # Panel titles and numeric annotations keep their explicit bold weight.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    label = {'fig4_a100_shape_scaling': 'fig5-shape-dependence',
             'fig5_effectiveness_generalization': 'fig6-effectiveness'}[stem]
    path = OUT_DIR / label
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    fig.savefig(path.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(path.with_suffix(".svg"), facecolor="white")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Rebuild Figures 5 and 6 from per-configuration tables.')
    parser.add_argument('--out-dir', type=Path, default=Path('rendered-figures'))
    OUT_DIR = parser.parse_args().out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "Liberation Sans",
            "font.size": 6.4,
            "axes.labelcolor": COLORS["ink"],
            "axes.edgecolor": COLORS["gray"],
            "axes.linewidth": 0.65,
            "axes.unicode_minus": False,
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "fnobridge-icassp-results-v2",
        }
    )

    build_a100_shape_scaling()
    plotters = (plot_backward, plot_model_table_bars, plot_ablation, plot_portability)
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 3.05))
    fig.subplots_adjust(
        left=0.115,
        right=0.995,
        top=0.93,
        bottom=0.085,
        wspace=0.28,
        hspace=0.38,
    )
    for ax, plotter in zip(axes.flat, plotters):
        plotter(ax)
    save_figure(fig, "fig5_effectiveness_generalization")
    plt.close(fig)
