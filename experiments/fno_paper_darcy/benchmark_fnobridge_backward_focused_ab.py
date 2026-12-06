#!/usr/bin/env python3
"""Focused fixed-candidate A/B for Regular dense FNO backward.

Each invocation evaluates one focused mechanism family. Results are aggregated
per global candidate; no per-shape winner is emitted as a headline or sweep
selector.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
from typing import Any, Callable

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.fno_paper_darcy.benchmark_vendor_library_backward_compare import (  # noqa: E402
    CudaClockConditioner,
    ShapeCase,
    assert_no_foreign_compute_processes,
    configure_strict_fp32,
    profile_cases,
    quantile,
    query_idle_gpu,
    write_csv,
    write_json,
)
from experiments.fno_paper_darcy.fnobridge_backward_reference import (  # noqa: E402
    DenseFNOGradients,
    RegularFusedJoinBackwardBackend,
    RegularFusedPlacementJoinBackwardBackend,
    RegularSeparableFrontFusedPlacementJoinBackwardBackend,
    RegularSeparableFFTBackwardBackend,
    RegularSeparableInverseBackwardBackend,
    RegularSplitSkipFusedPlacementJoinBackwardBackend,
    RegularSplitSkipSeparableFFTBackwardBackend,
    RegularCublasSkipWeightSeparableFFTBackwardBackend,
    RegularBackwardMainlineBackend,
    VendorLibraryTrainingBackend,
    compare_gradient_sets,
    make_random_problem,
    tensor_error,
)


DEFAULT_OUT_DIR = REPO_ROOT / "artifacts/fnobridge_backward_rtx4090_20260716"
VALID_CANDIDATES = set(RegularBackwardMainlineBackend.VALID_SCHEDULES) | {
    "fused_join",
    "fused_placement_join",
    "separable_front",
    "separable_front_tiled",
    "separable_front_mode_major",
    "separable_inverse",
    "separable_both",
    "split_skip_fused_placement_join",
    "split_skip_separable_both",
    "cublas_skip_dw_separable_both",
}


def clone_gradients(grads: DenseFNOGradients) -> DenseFNOGradients:
    return DenseFNOGradients(*[tensor.detach().clone() for tensor in grads.tensors().values()])


def timed_block(fn: Callable[[], Any], repeats: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(int(repeats)):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / float(repeats)


def capture_cuda_graph(fn: Callable[[], Any], warmup: int) -> tuple[torch.cuda.CUDAGraph, Callable[[], None]]:
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for _ in range(max(3, int(warmup))):
            fn()
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    return graph, graph.replay


def paired_interleaved_timing(
    *,
    vendor_fn: Callable[[], Any],
    candidate_fn: Callable[[], Any],
    clock_conditioner: CudaClockConditioner,
    warmup: int,
    replicates: int,
    target_ms: float,
    min_repeats: int,
    max_repeats: int,
) -> dict[str, Any]:
    for _ in range(int(warmup)):
        vendor_fn()
        candidate_fn()
    torch.cuda.synchronize()
    probe_repeats = max(2, min(5, int(min_repeats)))
    vendor_probe = timed_block(vendor_fn, probe_repeats)
    candidate_probe = timed_block(candidate_fn, probe_repeats)
    repeats = max(
        int(min_repeats),
        min(
            int(max_repeats),
            int(round(float(target_ms) / max(vendor_probe, candidate_probe, 1.0e-6))),
        ),
    )

    vendor_samples: list[float] = []
    candidate_samples: list[float] = []
    replicate_rows: list[dict[str, Any]] = []
    for replicate in range(int(replicates)):
        order = ["vendor", "candidate"] if replicate % 2 == 0 else ["candidate", "vendor"]
        measured: dict[str, float] = {}
        for backend in order:
            clock_conditioner()
            measured[backend] = timed_block(
                vendor_fn if backend == "vendor" else candidate_fn,
                repeats,
            )
        vendor_samples.append(measured["vendor"])
        candidate_samples.append(measured["candidate"])
        replicate_rows.append(
            {
                "replicate": replicate,
                "order": order,
                "vendor_ms": measured["vendor"],
                "candidate_ms": measured["candidate"],
                "speedup": measured["vendor"] / measured["candidate"],
            }
        )
    speedups = [row["speedup"] for row in replicate_rows]
    return {
        "vendor_probe_ms": vendor_probe,
        "candidate_probe_ms": candidate_probe,
        "repeats": repeats,
        "replicates": replicate_rows,
        "vendor_median_ms": float(statistics.median(vendor_samples)),
        "candidate_median_ms": float(statistics.median(candidate_samples)),
        "speedup_ratio_of_medians": float(statistics.median(vendor_samples))
        / float(statistics.median(candidate_samples)),
        "speedup_median_paired": float(statistics.median(speedups)),
        "speedup_p10_paired": quantile(speedups, 0.10),
        "speedup_min_paired": min(speedups),
        "speedup_max_paired": max(speedups),
    }


def aggregate_schedule(rows: list[dict[str, Any]], schedule: str) -> dict[str, Any]:
    selected = [row for row in rows if row["schedule"] == schedule and row["status"] == "ok"]
    backward = [row["backward"]["speedup_ratio_of_medians"] for row in selected]
    forward_backward = [row["forward_backward"]["speedup_ratio_of_medians"] for row in selected]
    return {
        "schedule": schedule,
        "points": len(selected),
        "backward_speedup_median": float(statistics.median(backward)),
        "backward_speedup_p10": quantile(backward, 0.10),
        "backward_speedup_min": min(backward),
        "backward_speedup_max": max(backward),
        "forward_backward_speedup_median": float(statistics.median(forward_backward)),
        "forward_backward_speedup_p10": quantile(forward_backward, 0.10),
        "forward_backward_speedup_min": min(forward_backward),
        "forward_backward_speedup_max": max(forward_backward),
        "points_backward_gt_1": sum(value > 1.0 for value in backward),
        "points_forward_backward_gt_1": sum(value > 1.0 for value in forward_backward),
    }


def run_case(
    *,
    case: ShapeCase,
    schedule: str,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
    conditioner: CudaClockConditioner,
) -> dict[str, Any]:
    safety_before = assert_no_foreign_compute_processes(args.physical_gpu_index)
    problem = make_random_problem(case.shape, device=device, seed=seed)
    vendor = VendorLibraryTrainingBackend(
        shape=case.shape,
        packed_weight=problem["packed_weight"],
        skip_weight=problem["skip_weight"],
        bias=problem["bias"],
    )
    if schedule == "fused_join":
        candidate = RegularFusedJoinBackwardBackend(
            shape=case.shape,
            packed_weight=problem["packed_weight"],
            skip_weight=problem["skip_weight"],
            bias=problem["bias"],
        )
    elif schedule == "fused_placement_join":
        candidate = RegularFusedPlacementJoinBackwardBackend(
            shape=case.shape,
            packed_weight=problem["packed_weight"],
            skip_weight=problem["skip_weight"],
            bias=problem["bias"],
        )
    elif schedule.startswith("separable_front"):
        frontend_layout = {
            "separable_front": "contig_pack",
            "separable_front_tiled": "contig_pack_tiled",
            "separable_front_mode_major": "mode_major_copy",
        }[schedule]
        candidate = RegularSeparableFrontFusedPlacementJoinBackwardBackend(
            shape=case.shape,
            packed_weight=problem["packed_weight"],
            skip_weight=problem["skip_weight"],
            bias=problem["bias"],
            frontend_layout=frontend_layout,
        )
    elif schedule == "separable_inverse":
        candidate = RegularSeparableInverseBackwardBackend(
            shape=case.shape,
            packed_weight=problem["packed_weight"],
            skip_weight=problem["skip_weight"],
            bias=problem["bias"],
        )
    elif schedule == "separable_both":
        candidate = RegularSeparableFFTBackwardBackend(
            shape=case.shape,
            packed_weight=problem["packed_weight"],
            skip_weight=problem["skip_weight"],
            bias=problem["bias"],
            frontend_layout="contig_pack_tiled",
        )
    elif schedule == "split_skip_fused_placement_join":
        candidate = RegularSplitSkipFusedPlacementJoinBackwardBackend(
            shape=case.shape,
            packed_weight=problem["packed_weight"],
            skip_weight=problem["skip_weight"],
            bias=problem["bias"],
        )
    elif schedule == "split_skip_separable_both":
        candidate = RegularSplitSkipSeparableFFTBackwardBackend(
            shape=case.shape,
            packed_weight=problem["packed_weight"],
            skip_weight=problem["skip_weight"],
            bias=problem["bias"],
            frontend_layout="contig_pack_tiled",
        )
    elif schedule == "cublas_skip_dw_separable_both":
        candidate = RegularCublasSkipWeightSeparableFFTBackwardBackend(
            shape=case.shape,
            packed_weight=problem["packed_weight"],
            skip_weight=problem["skip_weight"],
            bias=problem["bias"],
            frontend_layout="contig_pack_tiled",
        )
    else:
        candidate = RegularBackwardMainlineBackend(
            shape=case.shape,
            packed_weight=problem["packed_weight"],
            skip_weight=problem["skip_weight"],
            bias=problem["bias"],
            schedule=schedule,
        )
    # Let cuDNN select and cache the steady 1x1 backward algorithms before the
    # semantic comparison. First-call autotune may use a different atomic
    # reduction tree for dWskip while remaining exact FP32 semantics.
    for _ in range(max(2, args.warmup)):
        vendor.forward(problem["x"])
        vendor.backward(problem["grad_output"])
        candidate.forward(problem["x"])
        candidate.backward(problem["grad_output"])
    torch.cuda.synchronize(device)
    vendor_output = vendor.forward(problem["x"]).detach().clone()
    vendor_grads = clone_gradients(vendor.backward(problem["grad_output"]))
    candidate_output = candidate.forward(problem["x"])
    candidate_grads = candidate.backward(problem["grad_output"])
    torch.cuda.synchronize(device)
    output_error = tensor_error(vendor_output, candidate_output)
    gradient_errors = compare_gradient_sets(vendor_grads, candidate_grads)
    max_rel = max(metric["rel_l2"] for metric in gradient_errors.values())
    max_abs = max(metric["max_abs"] for metric in gradient_errors.values())
    correctness_passed = (
        output_error["rel_l2"] <= 2.0e-5
        and output_error["max_abs"] <= 3.0e-4
    )
    for gradient_name, metric in gradient_errors.items():
        if gradient_name == "skip_weight":
            correctness_passed = correctness_passed and (
                metric["rel_l2"] <= 2.0e-6 and metric["max_abs"] <= 5.0e-3
            )
        else:
            correctness_passed = correctness_passed and (
                metric["rel_l2"] <= 2.0e-5 and metric["max_abs"] <= 5.0e-4
            )
    if not correctness_passed:
        raise RuntimeError(
            f"Candidate {schedule} failed strict correctness at {case.label}: "
            f"output={output_error}, max_grad_rel={max_rel}, max_grad_abs={max_abs}."
        )

    vendor.forward(problem["x"])
    candidate.forward(problem["x"])
    backward_graphs: list[torch.cuda.CUDAGraph] = []
    if args.execution_mode == "cuda_graph":
        vendor_graph, vendor_backward_fn = capture_cuda_graph(
            lambda: vendor.backward(problem["grad_output"]),
            args.warmup,
        )
        candidate_graph, candidate_backward_fn = capture_cuda_graph(
            lambda: candidate.backward(problem["grad_output"]),
            args.warmup,
        )
        backward_graphs.extend((vendor_graph, candidate_graph))
    else:
        vendor_backward_fn = lambda: vendor.backward(problem["grad_output"])
        candidate_backward_fn = lambda: candidate.backward(problem["grad_output"])
    backward = paired_interleaved_timing(
        vendor_fn=vendor_backward_fn,
        candidate_fn=candidate_backward_fn,
        clock_conditioner=conditioner,
        warmup=args.warmup,
        replicates=args.replicates,
        target_ms=args.target_ms,
        min_repeats=args.min_repeats,
        max_repeats=args.max_repeats,
    )
    if args.execution_mode == "cuda_graph":
        del vendor_backward_fn, candidate_backward_fn
        backward_graphs.clear()
        del vendor_graph, candidate_graph
        gc.collect()
        torch.cuda.empty_cache()

    def vendor_fb() -> torch.Tensor:
        vendor.forward(problem["x"])
        vendor.backward(problem["grad_output"])
        return vendor.grad_input

    def candidate_fb() -> torch.Tensor:
        candidate.forward(problem["x"])
        candidate.backward(problem["grad_output"])
        return candidate.grad_input

    forward_backward_graphs: list[torch.cuda.CUDAGraph] = []
    if args.execution_mode == "cuda_graph":
        vendor_fb_graph, vendor_fb_fn = capture_cuda_graph(vendor_fb, args.warmup)
        candidate_fb_graph, candidate_fb_fn = capture_cuda_graph(candidate_fb, args.warmup)
        forward_backward_graphs.extend((vendor_fb_graph, candidate_fb_graph))
    else:
        vendor_fb_fn = vendor_fb
        candidate_fb_fn = candidate_fb
    forward_backward = paired_interleaved_timing(
        vendor_fn=vendor_fb_fn,
        candidate_fn=candidate_fb_fn,
        clock_conditioner=conditioner,
        warmup=args.warmup,
        replicates=args.replicates,
        target_ms=args.target_ms,
        min_repeats=args.min_repeats,
        max_repeats=args.max_repeats,
    )
    row = {
        **case.row(),
        "seed": seed,
        "schedule": schedule,
        "status": "ok",
        "execution_mode": args.execution_mode,
        "output_error": output_error,
        "gradient_errors": gradient_errors,
        "max_gradient_rel_l2": max_rel,
        "max_gradient_abs": max_abs,
        "correctness_passed": correctness_passed,
        "correctness_thresholds": {
            "default": {"rel_l2": 2.0e-5, "max_abs": 5.0e-4},
            "skip_weight": {"rel_l2": 2.0e-6, "max_abs": 5.0e-3},
            "output": {"rel_l2": 2.0e-5, "max_abs": 3.0e-4},
        },
        "backward": backward,
        "forward_backward": forward_backward,
        "vendor_workspace_bytes": vendor.workspace_bytes(),
        "candidate_workspace_bytes": candidate.workspace_bytes(),
        "workspace_delta_bytes": candidate.workspace_bytes() - vendor.workspace_bytes(),
        "vendor_metadata": vendor.metadata(),
        "candidate_metadata": candidate.metadata(),
        "safety_before": safety_before,
    }
    del candidate, vendor, vendor_grads, vendor_output, problem
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    row["safety_after"] = assert_no_foreign_compute_processes(args.physical_gpu_index)
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--physical-gpu-index", type=int, default=0)
    parser.add_argument(
        "--schedules",
        type=str,
        default="skip_overlap,skip_and_dw_overlap,skip_and_dw_after_dx",
    )
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--replicates", type=int, default=7)
    parser.add_argument("--target-ms", type=float, default=80.0)
    parser.add_argument("--min-repeats", type=int, default=10)
    parser.add_argument("--max-repeats", type=int, default=300)
    parser.add_argument("--gpu-clock-conditioning-ms", type=float, default=100.0)
    parser.add_argument(
        "--execution-mode",
        choices=("eager_static_workspace", "cuda_graph"),
        default="eager_static_workspace",
    )
    parser.add_argument("--max-points", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    schedules = [value.strip() for value in args.schedules.split(",") if value.strip()]
    invalid = set(schedules) - VALID_CANDIDATES
    if invalid:
        raise SystemExit(f"Invalid schedules: {sorted(invalid)}")
    idle = query_idle_gpu(args.physical_gpu_index)
    if not idle.get("passed", False):
        raise SystemExit(f"GPU idle preflight failed: {idle}")
    device = configure_strict_fp32(args.device_index)
    conditioner = CudaClockConditioner(device, args.gpu_clock_conditioning_ms)
    cases = profile_cases()
    if args.max_points is not None:
        cases = cases[: max(0, args.max_points)]
    rows: list[dict[str, Any]] = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for schedule in schedules:
        for index, case in enumerate(cases):
            row = run_case(
                case=case,
                schedule=schedule,
                seed=args.seed + index * 1009,
                args=args,
                device=device,
                conditioner=conditioner,
            )
            rows.append(row)
            print(
                f"focused {schedule} {case.label}: "
                f"bw={row['backward']['speedup_ratio_of_medians']:.4f}x "
                f"fb={row['forward_backward']['speedup_ratio_of_medians']:.4f}x",
                flush=True,
            )
            write_json(args.out_dir / "focused_ab_rows.partial.json", rows)

    summaries = [aggregate_schedule(rows, schedule) for schedule in schedules]
    ranked = sorted(
        summaries,
        key=lambda row: (
            row["backward_speedup_median"],
            row["forward_backward_speedup_median"],
        ),
        reverse=True,
    )
    best = ranked[0]
    result = {
        "hardware_scope": f"{torch.cuda.get_device_name(device)} only",
        "mechanism": (
            "fused C2R/skip join with optional direct endpoint-aware dX placement"
            if schedules in (["fused_join"], ["fused_placement_join"])
            else "fixed multi-stream vendor-gradient branch scheduling"
        ),
        "oracle_selection_prohibited": True,
        "rows": rows,
        "schedule_summaries": summaries,
        "fixed_schedule_recommendation": best["schedule"],
        "go": bool(best["backward_speedup_median"] >= 1.01),
        "go_threshold": 1.01,
        "clock_conditioner": conditioner.metadata(),
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    write_json(args.out_dir / "focused_ab_results.json", result)
    write_csv(args.out_dir / "focused_ab_results.csv", rows)
    write_json(args.out_dir / "focused_ab_summary.json", summaries)
    write_csv(args.out_dir / "focused_ab_summary.csv", summaries)
    print(json.dumps({"best": best, "go": result["go"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
