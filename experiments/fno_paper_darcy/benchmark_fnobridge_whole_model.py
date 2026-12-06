#!/usr/bin/env python3
"""Benchmark three frozen four-layer FNO models with FNOBridge compositions.

This is an end-to-end translation check, not a model-zoo claim.  It keeps the
input projection, coordinate construction, four spectral/skip layers, and
output MLP in the timed CUDA Graph.  The only difference is the implementation
of those four FNO layers: explicit vendor composition or the static FNOBridge
composition selected structurally from the workload.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.fno_paper_darcy.benchmark_vendor_library_layer_compare import (
    CudaClockConditioner,
    VendorLibraryReferenceBlock,
    benchmark_cuda_callable,
    capture_cuda_graph,
    clear_global_cuda_caches,
    compare_outputs,
)
from experiments.fno_paper_darcy.fnobridge_static_guard import select_fnobridge_composition
from experiments.fno_paper_darcy.frozen_fno_selector import FNOShape
from fno_backends.autospectral.native_spectral import (
    ExperimentalSeparableFFTLibrarySkipOp,
    NativeHighKSpectralLibrarySkipOp,
)
from fno_backends.autospectral.ops import DFTBasis2D, pack_spectral_weights
from experiments.fno_paper_darcy.train_fno2d_darcy_table4 import FNO2d, SpectralConv2d


VENDOR = "vendor_library_reference"
STATIC = "paper_fnobridge_static"


class FNOBridgeLayer:
    def __init__(
        self,
        *,
        composition: str,
        spectral: SpectralConv2d,
        skip: nn.Conv2d,
        batch_size: int,
        basis: DFTBasis2D,
        apply_gelu: bool,
    ) -> None:
        self.composition = composition
        self.skip_weight = skip.weight
        self.skip_bias = skip.bias
        self.apply_gelu = apply_gelu
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise RuntimeError("Packed complex weights are required")
        self.packed_weight = packed.w_complex.contiguous()
        use_reuse = composition in {"corner_reuse", "corner_combined"}
        use_truncation = composition in {"corner_truncation", "corner_combined"}
        if use_truncation:
            self.op = ExperimentalSeparableFFTLibrarySkipOp(
                batch_size=batch_size,
                in_channels=int(spectral.weights1.shape[0]),
                out_channels=int(spectral.weights1.shape[1]),
                basis=basis,
                device=spectral.weights1.device,
                overlap_skip=False,
                skip_conv_impl="cudnn_out_fused_bias",
                tail_epilogue_impl="flat",
                spectral_mul_impl="bsmall" if use_reuse else "gemm",
            )
        else:
            self.op = NativeHighKSpectralLibrarySkipOp(
                batch_size=batch_size,
                in_channels=int(spectral.weights1.shape[0]),
                out_channels=int(spectral.weights1.shape[1]),
                basis=basis,
                device=spectral.weights1.device,
                highk_gather_impl="tiled32x8",
                highk_scatter_impl="memset_scatter",
                inverse_backend="cufft_c2r",
                inverse_backend_policy="fixed",
                overlap_skip=False,
                skip_conv_impl="cudnn_out_fused_bias",
                tail_epilogue_impl="flat",
                spectral_mul_impl="bsmall" if use_reuse else "gemm",
            )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(
            x,
            self.packed_weight,
            skip_weight=self.skip_weight,
            skip_bias=self.skip_bias,
            apply_gelu=self.apply_gelu,
        )


class FourLayerFNOBackend(nn.Module):
    def __init__(
        self,
        *,
        base_model: FNO2d,
        batch_size: int,
        height: int,
        width: int,
        modes: int,
        backend: str,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        shape = FNOShape(
            batch_size=batch_size,
            in_channels=int(base_model.width),
            out_channels=int(base_model.width),
            height=height,
            width=width,
            modes=modes,
            exact_fp32=True,
        )
        decision = select_fnobridge_composition(shape)
        self.composition = "vendor" if backend == VENDOR else decision.composition
        self.guard_reason = "explicit_vendor_reference" if backend == VENDOR else decision.reason
        basis = DFTBasis2D.build(height, width, modes, modes, next(base_model.parameters()).device)
        layers: list[Callable[[torch.Tensor], torch.Tensor]] = []
        for index, (spectral, skip) in enumerate(zip(base_model.convs, base_model.ws)):
            apply_gelu = index != int(base_model.layers) - 1
            if backend == VENDOR:
                layers.append(
                    VendorLibraryReferenceBlock(
                        spectral=spectral,
                        skip=skip,
                        batch_size=batch_size,
                        basis=basis,
                        apply_gelu=apply_gelu,
                        pack_impl="aten_copy",
                        skip_conv_impl="cudnn_out",
                    )
                )
            elif backend == STATIC:
                layers.append(
                    FNOBridgeLayer(
                        composition=decision.composition,
                        spectral=spectral,
                        skip=skip,
                        batch_size=batch_size,
                        basis=basis,
                        apply_gelu=apply_gelu,
                    )
                )
            else:
                raise ValueError(f"Unsupported backend: {backend}")
        self.fno_layers = layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_h = int(x.shape[1])
        original_w = int(x.shape[2])
        x = torch.cat((x, self.base_model.get_grid(x.shape, x.device)), dim=-1)
        x = self.base_model.fc0(x)
        x = x.permute(0, 3, 1, 2)
        if int(self.base_model.padding) > 0:
            x = F.pad(x, [0, int(self.base_model.padding), 0, int(self.base_model.padding)])
        for layer in self.fno_layers:
            x = layer(x)
        if int(self.base_model.padding) > 0:
            x = x[..., :original_h, :original_w]
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(self.base_model.fc1(x))
        return self.base_model.fc2(x).squeeze(-1)


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if raw["benchmark_kind"] != "whole_model_4layer":
                raise ValueError(f"Unexpected benchmark kind: {raw['benchmark_kind']}")
            rows.append(
                {
                    "point_id": raw["point_id"],
                    "name": raw["control_region"],
                    "batch_size": int(raw["batch_size"]),
                    "channels": int(raw["in_channels"]),
                    "height": int(raw["height"]),
                    "width": int(raw["width"]),
                    "modes": int(raw["modes"]),
                    "expected_composition": raw["expected_composition"],
                }
            )
    return rows


def _build_base_model(row: dict[str, Any], device: torch.device, seed: int) -> FNO2d:
    torch.manual_seed(seed)
    model = FNO2d(
        row["modes"],
        row["modes"],
        row["channels"],
        layers=4,
        padding=0,
    ).to(device)
    model.requires_grad_(False)
    model.eval()
    return model


def _measure_backend(
    *,
    base_model: FNO2d,
    row: dict[str, Any],
    backend: str,
    x: torch.Tensor,
    args: argparse.Namespace,
    clock_conditioner: CudaClockConditioner,
) -> tuple[dict[str, Any], torch.Tensor]:
    model = FourLayerFNOBackend(
        base_model=base_model,
        batch_size=row["batch_size"],
        height=row["height"],
        width=row["width"],
        modes=row["modes"],
        backend=backend,
    ).eval()

    def run() -> torch.Tensor:
        return model(x)

    bench_fn, static_output = capture_cuda_graph(run, warmup=args.warmup, device=x.device)
    timing = benchmark_cuda_callable(
        bench_fn,
        warmup=0,
        runs=args.runs,
        target_ms=args.target_ms,
        min_repeats=args.min_repeats,
        max_repeats=args.max_repeats,
        conditioning_ms=args.conditioning_ms,
        clock_conditioner=clock_conditioner,
        steady_warmup_runs=args.steady_warmup_runs,
    )
    with torch.no_grad():
        output = bench_fn().detach().cpu()
    metadata = {"composition": model.composition, "guard_reason": model.guard_reason}
    del static_output
    del bench_fn
    del model
    gc.collect()
    clear_global_cuda_caches(x.device)
    return {"timing": timing, "metadata": metadata}, output


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--target-ms", type=float, default=100.0)
    parser.add_argument("--min-repeats", type=int, default=10)
    parser.add_argument("--max-repeats", type=int, default=100)
    parser.add_argument("--conditioning-ms", type=float, default=50.0)
    parser.add_argument("--gpu-clock-conditioning-ms", type=float, default=100.0)
    parser.add_argument("--steady-warmup-runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    return parser


def _write_paper_materials(
    out_dir: Path,
    rows: list[dict[str, Any]],
    aggregate: list[dict[str, Any]],
) -> tuple[Path, Path]:
    static_rows = [row for row in aggregate if row["backend"] == STATIC]
    if not static_rows:
        raise RuntimeError("Missing FNOBridge whole-model aggregate rows")
    expected_orders = {
        row["point_id"]: {
            int(replicate_row["replicate"]): str(replicate_row["backend_order"])
            for replicate_row in rows
            if replicate_row["point_id"] == row["point_id"] and replicate_row["backend"] == STATIC
        }
        for row in static_rows
    }
    reverse_order_ok = all(
        orders.get(0) == f"{VENDOR};{STATIC}" and orders.get(1) == f"{STATIC};{VENDOR}"
        for orders in expected_orders.values()
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [str(row["name"]).capitalize() for row in static_rows]
    speedups = [float(row["speedup_vs_vendor"]) for row in static_rows]
    fig, ax = plt.subplots(figsize=(4.7, 2.65), constrained_layout=True)
    colors = ("#0f766e", "#2563eb", "#f59e0b")
    bars = ax.bar(range(len(speedups)), speedups, color=colors[: len(speedups)], width=0.68)
    ax.axhline(1.0, color="#4b5563", linestyle="--", linewidth=0.8)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.6)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("Speedup over vendor whole model")
    ax.set_title("Four-layer FNO end-to-end translation")
    for bar, value in zip(bars, speedups):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}×",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    figure_path = out_dir / "fnobridge_whole_model_speedup.pdf"
    fig.savefig(figure_path)
    fig.savefig(out_dir / "fnobridge_whole_model_speedup.png", dpi=220)
    plt.close(fig)

    lines = [
        "# FNOBridge Four-Layer FNO Evaluation",
        "",
        "The timed CUDA Graph includes coordinate construction, input projection, four FNO layers,",
        "and the output MLP. Only the implementation of the four FNO layers changes.",
        "",
        f"- Reverse backend order verified for every workload: {reverse_order_ok}",
        f"- Maximum mean relative L2 error: {max(float(row['max_mean_rel_l2']) for row in static_rows):.3e}",
        f"- Maximum absolute error: {max(float(row['max_abs']) for row in static_rows):.3e}",
        "",
        "| Workload | Composition | Shape $(B,C,H,W,K)$ | Vendor ms | FNOBridge ms | Speedup |",
        "|---|---|---|---:|---:|---:|",
    ]
    aggregate_by_key = {(row["point_id"], row["backend"]): row for row in aggregate}
    for row in static_rows:
        vendor = aggregate_by_key[(row["point_id"], VENDOR)]
        shape = f"({row['batch_size']},{row['channels']},{row['height']},{row['width']},{row['modes']})"
        lines.append(
            f"| {row['name']} | {row['composition']} | {shape} | "
            f"{float(vendor['median_ms']):.4f} | {float(row['median_ms']):.4f} | "
            f"{float(row['speedup_vs_vendor']):.4f}× |"
        )
    report_path = out_dir / "fnobridge_whole_model_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return figure_path, report_path


def main() -> None:
    args = build_argparser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    clock_conditioner = CudaClockConditioner(device, args.gpu_clock_conditioning_ms)
    workloads = _read_manifest(args.manifest.resolve())
    rows: list[dict[str, Any]] = []
    payload_rows: list[dict[str, Any]] = []
    for workload_index, workload in enumerate(workloads):
        base_model = _build_base_model(workload, device, args.seed + workload_index)
        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed + 10_000 + workload_index)
        x = torch.randn(
            workload["batch_size"],
            workload["height"],
            workload["width"],
            1,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        for replicate in range(args.replicates):
            order = (VENDOR, STATIC) if replicate == 0 else (STATIC, VENDOR)
            measured: dict[str, dict[str, Any]] = {}
            outputs: dict[str, torch.Tensor] = {}
            for backend in order:
                measured[backend], outputs[backend] = _measure_backend(
                    base_model=base_model,
                    row=workload,
                    backend=backend,
                    x=x,
                    args=args,
                    clock_conditioner=clock_conditioner,
                )
            vendor_ms = float(measured[VENDOR]["timing"]["median_ms"])
            for backend in order:
                delta = compare_outputs(outputs[VENDOR], outputs[backend])
                timing = measured[backend]["timing"]
                rows.append(
                    {
                        **workload,
                        "replicate": replicate,
                        "backend_order": ";".join(order),
                        "backend": backend,
                        "composition": measured[backend]["metadata"]["composition"],
                        "guard_reason": measured[backend]["metadata"]["guard_reason"],
                        "median_ms": timing["median_ms"],
                        "p10_ms": timing["p10_ms"],
                        "p90_ms": timing["p90_ms"],
                        "cv_pct": timing["cv_pct"],
                        "speedup_vs_vendor": vendor_ms / float(timing["median_ms"]),
                        "mean_rel_l2": delta["mean_rel_l2"],
                        "max_rel_l2": delta["max_rel_l2"],
                        "max_abs": delta["max_abs"],
                    }
                )
            payload_rows.append(
                {
                    "workload": workload,
                    "replicate": replicate,
                    "backend_order": order,
                    "measurements": measured,
                }
            )
        del x
        del base_model
        gc.collect()
        clear_global_cuda_caches(device)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "fnobridge_whole_model_replicate_rows.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate: list[dict[str, Any]] = []
    for workload in workloads:
        for backend in (VENDOR, STATIC):
            selected = [
                row for row in rows if row["point_id"] == workload["point_id"] and row["backend"] == backend
            ]
            backend_ms = statistics.median(float(row["median_ms"]) for row in selected)
            vendor_selected = [
                row for row in rows if row["point_id"] == workload["point_id"] and row["backend"] == VENDOR
            ]
            vendor_ms = statistics.median(float(row["median_ms"]) for row in vendor_selected)
            aggregate.append(
                {
                    **workload,
                    "backend": backend,
                    "replicate_count": len(selected),
                    "median_ms": backend_ms,
                    "speedup_vs_vendor": vendor_ms / backend_ms,
                    "max_mean_rel_l2": max(float(row["mean_rel_l2"]) for row in selected),
                    "max_rel_l2": max(float(row["max_rel_l2"]) for row in selected),
                    "max_abs": max(float(row["max_abs"]) for row in selected),
                    "composition": selected[0]["composition"],
                }
            )
    aggregate_csv = out_dir / "fnobridge_whole_model_aggregate_rows.csv"
    with aggregate_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)
    out_json = out_dir / "fnobridge_whole_model_raw_results.json"
    out_json.write_text(
        json.dumps(
            {
                "schema_version": "fnobridge-whole-model-v1",
                "cuda_device": torch.cuda.get_device_name(device),
                "tf32": False,
                "protocol": {
                    "replicates": args.replicates,
                    "warmup": args.warmup,
                    "runs": args.runs,
                    "target_ms": args.target_ms,
                    "min_repeats": args.min_repeats,
                    "max_repeats": args.max_repeats,
                    "conditioning_ms": args.conditioning_ms,
                    "gpu_clock_conditioner": clock_conditioner.metadata(),
                    "steady_warmup_runs": args.steady_warmup_runs,
                },
                "results": payload_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    figure_path, report_path = _write_paper_materials(out_dir, rows, aggregate)
    print(
        json.dumps(
            {
                "replicate_csv": str(out_csv),
                "aggregate_csv": str(aggregate_csv),
                "raw_json": str(out_json),
                "figure": str(figure_path),
                "report": str(report_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
