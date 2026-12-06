#!/usr/bin/env python3
"""Fixed-path stratified RTX 4090 sweep for canonical dense-FNO backward.

The candidate is globally frozen as
``RegularCublasSkipWeightSeparableFFTBackwardBackend``.  No per-row backend
selection or posterior winner is performed.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.fno_paper_darcy.benchmark_fnobridge_backward_focused_ab import (  # noqa: E402
    run_case,
)
from experiments.fno_paper_darcy.benchmark_vendor_library_backward_compare import (  # noqa: E402
    CudaClockConditioner,
    assert_no_foreign_compute_processes,
    collect_environment,
    configure_strict_fp32,
    estimate_vendor_problem_and_backend_bytes,
    quantile,
    query_idle_gpu,
    sweep_cases,
    write_csv,
    write_json,
)


FIXED_CANDIDATE = "cublas_skip_dw_separable_both"
FIXED_BACKEND = "RegularCublasSkipWeightSeparableFFTBackwardBackend"
DEFAULT_OUT_DIR = (
    REPO_ROOT / "artifacts/fnobridge_backward_rtx4090_20260716/fixed_sweep_48"
)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [row for row in rows if row.get("status") == "ok"]
    backward = [row["backward"]["speedup_ratio_of_medians"] for row in ok]
    forward_backward = [
        row["forward_backward"]["speedup_ratio_of_medians"] for row in ok
    ]
    memory_delta = [row["workspace_delta_bytes"] for row in ok]
    gradient_metrics = [
        metric
        for row in ok
        for metric in row.get("gradient_errors", {}).values()
    ]

    def speed_summary(values: list[float]) -> dict[str, Any]:
        if not values:
            return {"count": 0}
        return {
            "count": len(values),
            "median": float(statistics.median(values)),
            "p10": quantile(values, 0.10),
            "min": min(values),
            "max": max(values),
            "points_gt_1": sum(value > 1.0 for value in values),
            "points_ge_1_2": sum(value >= 1.20 for value in values),
        }

    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1
    backward_summary = speed_summary(backward)
    return {
        "hardware_scope": f"{torch.cuda.get_device_name(torch.cuda.current_device())} only",
        "fixed_candidate": FIXED_CANDIDATE,
        "fixed_backend_class": FIXED_BACKEND,
        "oracle_selection": False,
        "point_manifest_count": len(rows),
        "status_counts": status_counts,
        "backward_speedup": backward_summary,
        "forward_backward_speedup": speed_summary(forward_backward),
        "success_gate": {
            "metric": "fixed-path backward speedup median",
            "threshold": 1.20,
            "passed": bool(backward_summary.get("median", 0.0) >= 1.20),
        },
        "peak_owned_storage_delta_bytes": {
            "median": float(statistics.median(memory_delta)) if memory_delta else None,
            "min": min(memory_delta) if memory_delta else None,
            "max": max(memory_delta) if memory_delta else None,
        },
        "max_gradient_rel_l2": max(
            (metric["rel_l2"] for metric in gradient_metrics),
            default=None,
        ),
        "max_gradient_abs": max(
            (metric["max_abs"] for metric in gradient_metrics),
            default=None,
        ),
        "oom_count": status_counts.get("oom", 0),
        "failure_count": status_counts.get("failed", 0),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--physical-gpu-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--target-ms", type=float, default=70.0)
    parser.add_argument("--min-repeats", type=int, default=10)
    parser.add_argument("--max-repeats", type=int, default=300)
    parser.add_argument("--gpu-clock-conditioning-ms", type=float, default=100.0)
    parser.add_argument(
        "--execution-mode",
        choices=("eager_static_workspace", "cuda_graph"),
        default="cuda_graph",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-points", type=int, default=None)
    parser.add_argument("--estimated-memory-limit-gib", type=float, default=18.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    idle = query_idle_gpu(args.physical_gpu_index)
    if not idle.get("passed", False):
        raise SystemExit(f"GPU idle preflight failed: {idle}")
    device = configure_strict_fp32(args.device_index)
    conditioner = CudaClockConditioner(device, args.gpu_clock_conditioning_ms)
    cases = sweep_cases()[max(0, args.start_index) :]
    if args.max_points is not None:
        cases = cases[: max(0, args.max_points)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "environment.json", collect_environment())
    write_json(
        args.out_dir / "protocol.json",
        {
            "fixed_candidate": FIXED_CANDIDATE,
            "fixed_backend_class": FIXED_BACKEND,
            "oracle_selection": False,
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
        },
    )

    rows: list[dict[str, Any]] = []
    memory_limit = int(args.estimated_memory_limit_gib * 2**30)
    for local_index, case in enumerate(cases):
        manifest_index = args.start_index + local_index
        shape = case.shape
        candidate_extra = (
            2 * shape.batch_size * shape.in_channels * shape.height * shape.width * 4
            + shape.out_channels * shape.in_channels * 4
        )
        estimated_bytes = (
            2 * estimate_vendor_problem_and_backend_bytes(shape) + candidate_extra
        )
        base = {
            "manifest_index": manifest_index,
            **case.row(),
            "fixed_candidate": FIXED_CANDIDATE,
            "fixed_backend_class": FIXED_BACKEND,
            "execution_mode": args.execution_mode,
            "estimated_concurrent_bytes": estimated_bytes,
            "estimated_memory_limit_bytes": memory_limit,
        }
        if estimated_bytes > memory_limit:
            row = {
                **base,
                "status": "skipped_memory_guard",
                "error": "Conservative tensor estimate exceeded the fixed safety limit.",
            }
            rows.append(row)
            write_json(args.out_dir / "fixed_sweep_rows.partial.json", rows)
            print(f"fixed {manifest_index:02d} {case.label}: memory guard", flush=True)
            continue
        try:
            result = run_case(
                case=case,
                schedule=FIXED_CANDIDATE,
                seed=args.seed + manifest_index * 1009,
                args=args,
                device=device,
                conditioner=conditioner,
            )
            result.update(base)
            # All final-path tensors are preallocated.  Unique owned/referenced
            # storage is therefore the reproducible per-backend peak footprint;
            # the delta is not allocator-reservation noise.
            result["vendor_peak_owned_storage_bytes"] = result["vendor_workspace_bytes"]
            result["ours_peak_owned_storage_bytes"] = result["candidate_workspace_bytes"]
            result["peak_owned_storage_delta_bytes"] = result["workspace_delta_bytes"]
            row = result
            print(
                f"fixed {manifest_index:02d} {case.label}: "
                f"bw={row['backward']['speedup_ratio_of_medians']:.4f}x "
                f"fb={row['forward_backward']['speedup_ratio_of_medians']:.4f}x "
                f"dmem={row['workspace_delta_bytes'] / 2**20:.1f} MiB",
                flush=True,
            )
        except torch.OutOfMemoryError as exc:
            row = {**base, "status": "oom", "error": f"{type(exc).__name__}: {exc}"}
            print(f"fixed {manifest_index:02d} {case.label}: OOM", flush=True)
        except RuntimeError as exc:
            status = "oom" if "out of memory" in str(exc).lower() else "failed"
            row = {**base, "status": status, "error": f"{type(exc).__name__}: {exc}"}
            print(
                f"fixed {manifest_index:02d} {case.label}: {status}: {str(exc).splitlines()[0]}",
                flush=True,
            )
        rows.append(row)
        write_json(args.out_dir / "fixed_sweep_rows.partial.json", rows)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        # Even failure paths remain fail-closed with respect to other users.
        assert_no_foreign_compute_processes(args.physical_gpu_index)

    summary = summarize(rows)
    result = {
        "summary": summary,
        "rows": rows,
        "fixed_candidate": FIXED_CANDIDATE,
        "oracle_selection": False,
    }
    write_json(args.out_dir / "fixed_sweep_results.json", result)
    write_csv(args.out_dir / "fixed_sweep_results.csv", rows)
    write_json(args.out_dir / "fixed_sweep_summary.json", summary)
    write_csv(args.out_dir / "fixed_sweep_summary.csv", [summary])
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
