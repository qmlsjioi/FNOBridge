#!/usr/bin/env python3
"""Correctness and stage profile for explicit dense 2-D FNO backward.

The script starts with the explicit vendor-library denominator.  Focused
candidate backends are added only after the 12-point profile identifies a
composition opportunity; this keeps baseline, candidate study, and fixed-path
sweep data separate.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Iterable

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.fno_paper_darcy.fnobridge_backward_reference import (  # noqa: E402
    DenseFNOGradients,
    DenseFNOShape,
    VendorLibraryTrainingBackend,
    autograd_reference_gradients,
    compare_gradient_sets,
    make_random_problem,
    run_cpu_double_correctness,
    tensor_error,
)


DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "fnobridge_backward_a100_20260715"


@dataclass(frozen=True)
class ShapeCase:
    label: str
    category: str
    shape: DenseFNOShape

    def row(self) -> dict[str, Any]:
        return {"label": self.label, "category": self.category, **self.shape.as_dict()}


def correctness_cases() -> list[ShapeCase]:
    return [
        ShapeCase("tiny_rect_asym", "small_strict", DenseFNOShape(1, 2, 3, 16, 20, 3, 4)),
        ShapeCase("small_rect_asym", "small_strict", DenseFNOShape(2, 3, 5, 18, 22, 4, 5)),
        ShapeCase("small_square_reverse", "small_strict", DenseFNOShape(1, 7, 4, 32, 32, 6, 7)),
        ShapeCase("medium_rect", "formal_fp32", DenseFNOShape(4, 16, 12, 64, 80, 12, 16)),
        ShapeCase("regular_128", "formal_fp32", DenseFNOShape(4, 32, 32, 128, 128, 16, 16)),
        ShapeCase("asym_128", "formal_fp32", DenseFNOShape(1, 32, 64, 128, 96, 16, 16)),
        ShapeCase("regular_highk", "formal_fp32", DenseFNOShape(4, 64, 64, 128, 128, 32, 32)),
    ]


def profile_cases() -> list[ShapeCase]:
    """Twelve points spanning Regular, small-B, high-resolution/low-K, and wide-C."""

    return [
        ShapeCase("p00_regular", "regular", DenseFNOShape(4, 64, 64, 256, 256, 32, 32)),
        ShapeCase("p01_regular_small", "regular", DenseFNOShape(4, 32, 32, 128, 128, 16, 16)),
        ShapeCase("p02_regular_highk", "regular", DenseFNOShape(4, 64, 64, 128, 128, 32, 32)),
        ShapeCase("p03_small_b", "small_batch", DenseFNOShape(1, 64, 64, 256, 256, 32, 32)),
        ShapeCase("p04_small_b_wide", "small_batch", DenseFNOShape(1, 128, 128, 128, 128, 64, 64)),
        ShapeCase("p05_small_b_asym", "small_batch", DenseFNOShape(1, 64, 128, 256, 128, 32, 32)),
        ShapeCase("p06_highres_lowk", "high_resolution_low_k", DenseFNOShape(1, 32, 32, 512, 512, 16, 16)),
        ShapeCase("p07_highres_rect", "high_resolution_low_k", DenseFNOShape(4, 32, 64, 512, 256, 16, 16)),
        ShapeCase("p08_large_batch", "large_batch", DenseFNOShape(16, 32, 32, 128, 128, 16, 16)),
        ShapeCase("p09_large_batch_asym", "large_batch", DenseFNOShape(16, 64, 32, 256, 128, 32, 32)),
        ShapeCase("p10_wide", "wide_channel", DenseFNOShape(4, 128, 128, 128, 128, 32, 32)),
        ShapeCase("p11_wide_asym_highk", "wide_channel", DenseFNOShape(4, 128, 64, 256, 256, 64, 64)),
    ]


def sweep_cases() -> list[ShapeCase]:
    """Fixed 48-point stratified sweep; no per-row candidate/oracle selection."""

    by_batch: dict[int, list[tuple[int, int, int, int, int, str]]] = {
        1: [
            (32, 32, 128, 128, 16, "regular"),
            (64, 64, 128, 128, 32, "regular"),
            (128, 128, 128, 128, 64, "wide_channel"),
            (32, 64, 128, 256, 16, "asymmetric_rect"),
            (64, 32, 256, 128, 32, "asymmetric_rect"),
            (64, 128, 128, 256, 32, "wide_asymmetric"),
            (128, 64, 256, 128, 64, "wide_asymmetric"),
            (32, 32, 256, 256, 32, "regular"),
            (64, 64, 256, 256, 64, "regular_highk"),
            (128, 128, 256, 256, 32, "wide_channel"),
            (32, 64, 256, 512, 16, "high_resolution_low_k"),
            (64, 32, 512, 256, 32, "high_resolution_rect"),
            (32, 32, 512, 512, 16, "high_resolution_low_k"),
            (64, 64, 512, 512, 32, "high_resolution"),
            (32, 128, 512, 128, 64, "wide_asymmetric_rect"),
            (128, 32, 128, 512, 16, "wide_asymmetric_rect"),
        ],
        4: [
            (32, 32, 128, 128, 16, "regular"),
            (64, 64, 128, 128, 32, "regular"),
            (128, 128, 128, 128, 64, "wide_channel"),
            (32, 64, 128, 256, 16, "asymmetric_rect"),
            (64, 32, 256, 128, 32, "asymmetric_rect"),
            (64, 128, 128, 128, 32, "wide_asymmetric"),
            (128, 64, 128, 128, 64, "wide_asymmetric"),
            (32, 32, 256, 256, 32, "regular"),
            (64, 64, 256, 256, 64, "regular_highk"),
            (128, 128, 256, 256, 32, "wide_channel"),
            (32, 64, 256, 512, 16, "high_resolution_low_k"),
            (64, 32, 512, 256, 32, "high_resolution_rect"),
            (32, 32, 512, 512, 16, "high_resolution_low_k"),
            (64, 64, 512, 512, 32, "high_resolution"),
            (32, 128, 256, 128, 64, "wide_asymmetric_rect"),
            (128, 32, 128, 256, 16, "wide_asymmetric_rect"),
        ],
        # B=16 deliberately avoids 512 grids and the known-dangerous wide 256/high-K cross.
        16: [
            (32, 32, 128, 128, 16, "large_batch"),
            (64, 64, 128, 128, 32, "large_batch"),
            (128, 128, 128, 128, 64, "large_batch_wide"),
            (32, 64, 128, 256, 16, "large_batch_asymmetric_rect"),
            (64, 32, 256, 128, 32, "large_batch_asymmetric_rect"),
            (64, 128, 128, 128, 32, "large_batch_wide_asymmetric"),
            (128, 64, 128, 128, 64, "large_batch_wide_asymmetric"),
            (32, 32, 256, 256, 32, "large_batch"),
            (64, 64, 256, 256, 64, "large_batch_highk"),
            (128, 128, 256, 128, 32, "large_batch_wide_rect"),
            (32, 64, 256, 128, 16, "large_batch_asymmetric_rect"),
            (64, 32, 128, 256, 32, "large_batch_asymmetric_rect"),
            (32, 32, 256, 128, 16, "large_batch_rect"),
            (64, 64, 256, 128, 32, "large_batch_rect"),
            (32, 128, 128, 128, 64, "large_batch_wide_asymmetric"),
            (128, 32, 128, 128, 16, "large_batch_wide_asymmetric"),
        ],
    }
    cases: list[ShapeCase] = []
    for batch_size, rows in by_batch.items():
        for index, (cin, cout, height, width, modes, category) in enumerate(rows):
            cases.append(
                ShapeCase(
                    f"s_b{batch_size}_{index:02d}",
                    category,
                    DenseFNOShape(batch_size, cin, cout, height, width, modes, modes),
                )
            )
    return cases


def estimate_vendor_problem_and_backend_bytes(shape: DenseFNOShape) -> int:
    """Conservative tensor-only estimate used to reject unsafe sweep points pre-allocation."""

    b, ci, co = shape.batch_size, shape.in_channels, shape.out_channels
    h, w, wh, p = shape.height, shape.width, shape.width_half, shape.packed_modes
    real = 4
    complex_ = 8
    problem = (
        b * ci * h * w * real
        + b * co * h * w * real
        + p * ci * co * complex_
        + co * ci * real
        + co * real
    )
    backend = (
        b * ci * h * wh * complex_  # full_x_fft
        + p * b * ci * complex_  # X_K
        + p * b * co * complex_  # Y_K
        + b * co * h * wh * complex_  # full_y_fft
        + 4 * b * co * h * w * real  # spectral, skip, preactivation, output
        + b * co * h * w * real  # dpre
        + b * co * h * wh * complex_  # RFFT(dpre)
        + 2 * p * b * co * complex_  # raw/scaled dY
        + p * b * ci * complex_  # dX modes
        + b * ci * h * wh * complex_  # full dX spectrum
        + 3 * b * ci * h * w * real  # spectral/skip/joined dX
        + p * ci * co * complex_  # dW
        + co * ci * real
        + co * real
        + p * real  # packed multiplicity scale
    )
    return int(problem + backend)


def _run_command(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )
        return {
            "command": command,
            "returncode": int(completed.returncode),
            "output": completed.stdout.strip(),
        }
    except Exception as exc:  # pragma: no cover - diagnostic fallback
        return {"command": command, "error": f"{type(exc).__name__}: {exc}"}


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_environment() -> dict[str, Any]:
    tracked = [
        Path(__file__).resolve(),
        REPO_ROOT / "experiments/fno_paper_darcy/fnobridge_backward_reference.py",
        REPO_ROOT / "experiments/fno_paper_darcy/benchmark_vendor_library_layer_compare.py",
        REPO_ROOT / "fno_backends/autospectral/native_spectral.py",
        REPO_ROOT / "experiments/fno_paper_darcy/csrc/native_spectral_lowmode.cpp",
        REPO_ROOT / "experiments/fno_paper_darcy/csrc/native_spectral_lowmode_kernel.cu",
    ]
    return {
        "timestamp_unix": time.time(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "source_sha256": {str(path.relative_to(REPO_ROOT)): sha256(path) for path in tracked},
        "nvidia_smi": _run_command(["nvidia-smi"]),
        "nvidia_smi_query": _run_command(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ]
        ),
        "nvidia_smi_processes": _run_command(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ]
        ),
        "nvcc": _run_command(["nvcc", "--version"]),
    }


def query_idle_gpu(physical_gpu_index: int) -> dict[str, Any]:
    gpu_query = _run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    process_query = _run_command(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    rows: list[dict[str, Any]] = []
    for line in str(gpu_query.get("output", "")).splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 7:
            continue
        rows.append(
            {
                "index": int(fields[0]),
                "name": fields[1],
                "uuid": fields[2],
                "memory_total_mb": int(fields[3]),
                "memory_used_mb": int(fields[4]),
                "memory_free_mb": int(fields[5]),
                "utilization_gpu_pct": int(fields[6]),
            }
        )
    matches = [row for row in rows if row["index"] == int(physical_gpu_index)]
    if len(matches) != 1:
        return {
            "passed": False,
            "reason": f"Could not identify physical GPU {physical_gpu_index}.",
            "gpu_query": gpu_query,
            "process_query": process_query,
        }
    selected = matches[0]
    processes = []
    for line in str(process_query.get("output", "")).splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4 or fields[0] != selected["uuid"]:
            continue
        processes.append(
            {
                "gpu_uuid": fields[0],
                "pid": int(fields[1]),
                "process_name": fields[2],
                "used_memory_mb": int(fields[3]),
            }
        )
    # Xorg typically accounts for a few MiB but is not a compute-app row.
    passed = (
        selected["utilization_gpu_pct"] <= 5
        and selected["memory_used_mb"] <= 512
        and not processes
    )
    return {
        "passed": bool(passed),
        "reason": "idle" if passed else "GPU has utilization, memory, or compute-process occupancy",
        "selected_gpu": selected,
        "compute_processes": processes,
        "thresholds": {"max_utilization_pct": 5, "max_memory_used_mb": 512},
    }


def assert_no_foreign_compute_processes(physical_gpu_index: int) -> dict[str, Any]:
    """Fail closed if another process appears after this benchmark takes the GPU."""

    snapshot = query_idle_gpu(physical_gpu_index)
    selected = snapshot.get("selected_gpu")
    if not isinstance(selected, dict):
        raise RuntimeError(
            f"Cannot identify physical GPU {physical_gpu_index} during safety check."
        )
    own_pid = os.getpid()
    foreign = [
        process
        for process in snapshot.get("compute_processes", [])
        if int(process.get("pid", -1)) != own_pid
    ]
    result = {
        "timestamp_unix": time.time(),
        "physical_gpu_index": int(physical_gpu_index),
        "own_pid": int(own_pid),
        "selected_gpu": selected,
        "foreign_compute_processes": foreign,
        "passed": not foreign,
    }
    if foreign:
        raise RuntimeError(
            "Foreign compute process appeared on the selected GPU; stopping without "
            f"signalling it: {foreign}"
        )
    return result


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def flatten_dict(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    row: dict[str, Any] = {}
    for key, item in value.items():
        joined = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            row.update(flatten_dict(item, joined))
        elif isinstance(item, (list, tuple)):
            row[joined] = json.dumps(item, separators=(",", ":"))
        else:
            row[joined] = item
    return row


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    flat_rows = [flatten_dict(row) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not flat_rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in flat_rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return float("nan")
    if len(ordered) == 1:
        return ordered[0]
    position = min(max(float(q), 0.0), 1.0) * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize_samples(samples_ms: list[float]) -> dict[str, Any]:
    mean = float(statistics.fmean(samples_ms))
    std = float(statistics.pstdev(samples_ms)) if len(samples_ms) > 1 else 0.0
    return {
        "median_ms": float(statistics.median(samples_ms)),
        "mean_ms": mean,
        "min_ms": float(min(samples_ms)),
        "max_ms": float(max(samples_ms)),
        "p10_ms": quantile(samples_ms, 0.10),
        "p90_ms": quantile(samples_ms, 0.90),
        "std_ms": std,
        "cv_pct": 100.0 * std / max(mean, 1.0e-12),
        "samples_ms": [float(value) for value in samples_ms],
    }


class CudaClockConditioner:
    """Unmeasured strict-FP32 GEMM burn matching the established forward protocol."""

    def __init__(self, device: torch.device, target_ms: float, matrix_size: int = 2048) -> None:
        self.device = device
        self.target_ms = float(target_ms)
        self.matrix_size = int(matrix_size)
        self.repeats = 0
        self.probe_ms = 0.0
        self.a: torch.Tensor | None = None
        self.b: torch.Tensor | None = None
        self.output: torch.Tensor | None = None
        if self.target_ms <= 0.0:
            return
        self.a = torch.ones((matrix_size, matrix_size), device=device, dtype=torch.float32)
        self.b = torch.ones_like(self.a)
        self.output = torch.empty_like(self.a)
        for _ in range(3):
            torch.mm(self.a, self.b, out=self.output)
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            torch.mm(self.a, self.b, out=self.output)
        end.record()
        torch.cuda.synchronize(device)
        self.probe_ms = float(start.elapsed_time(end)) / 5.0
        self.repeats = max(1, min(2000, int(math.ceil(self.target_ms / max(self.probe_ms, 1e-6)))))

    def __call__(self) -> None:
        if self.repeats <= 0:
            return
        assert self.a is not None and self.b is not None and self.output is not None
        for _ in range(self.repeats):
            torch.mm(self.a, self.b, out=self.output)
        torch.cuda.synchronize(self.device)

    def metadata(self) -> dict[str, Any]:
        return {
            "target_ms": self.target_ms,
            "matrix_size": self.matrix_size,
            "probe_ms": self.probe_ms,
            "repeats": self.repeats,
        }


def event_benchmark(
    fn: Callable[[], Any],
    *,
    warmup: int,
    samples: int,
    repeats: int,
    clock_conditioner: Callable[[], None] | None = None,
) -> dict[str, Any]:
    for _ in range(max(0, int(warmup))):
        fn()
    torch.cuda.synchronize()
    rows: list[float] = []
    for _ in range(int(samples)):
        if clock_conditioner is not None:
            clock_conditioner()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(int(repeats)):
            fn()
        end.record()
        torch.cuda.synchronize()
        rows.append(float(start.elapsed_time(end)) / float(repeats))
    return {**summarize_samples(rows), "warmup": int(warmup), "repeats": int(repeats)}


def clone_gradients(grads: DenseFNOGradients) -> DenseFNOGradients:
    return DenseFNOGradients(*[tensor.detach().clone() for tensor in grads.tensors().values()])


def configure_strict_fp32(device_index: int) -> torch.device:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device(f"cuda:{int(device_index)}")
    torch.cuda.set_device(device)
    return device


def clear_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


def measure_backend_memory(
    *,
    case: ShapeCase,
    problem: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[VendorLibraryTrainingBackend, dict[str, Any]]:
    clear_cuda(device)
    before_construct = int(torch.cuda.memory_allocated(device))
    backend = VendorLibraryTrainingBackend(
        shape=case.shape,
        packed_weight=problem["packed_weight"],
        skip_weight=problem["skip_weight"],
        bias=problem["bias"],
        apply_gelu=True,
    )
    after_construct = int(torch.cuda.memory_allocated(device))
    backend.forward(problem["x"])
    backend.backward(problem["grad_output"])
    torch.cuda.synchronize(device)
    after_warmup = int(torch.cuda.memory_allocated(device))
    torch.cuda.reset_peak_memory_stats(device)
    backend.forward(problem["x"])
    backend.backward(problem["grad_output"])
    torch.cuda.synchronize(device)
    peak = int(torch.cuda.max_memory_allocated(device))
    return backend, {
        "problem_baseline_bytes": before_construct,
        "construct_delta_bytes": after_construct - before_construct,
        "post_warmup_delta_bytes": after_warmup - before_construct,
        "runtime_peak_extra_bytes": max(0, peak - after_warmup),
        "total_peak_delta_bytes": max(0, peak - before_construct),
        "backend_unique_storage_bytes": backend.workspace_bytes(),
    }


def run_gpu_correctness(
    *,
    out_dir: Path,
    device: torch.device,
    seed: int,
    max_points: int | None,
    physical_gpu_index: int,
) -> list[dict[str, Any]]:
    cases = correctness_cases()
    if max_points is not None:
        cases = cases[: max(0, max_points)]
    rows: list[dict[str, Any]] = []
    thresholds = {
        "default": {"rel_l2": 2.0e-5, "max_abs": 3.0e-4},
        # cuDNN may select a different, still exact-FP32 reduction tree for the
        # out= weight-gradient path than eager autograd.  Keep a strict rel-L2
        # gate and allow two additional FP32 accumulation ULPs only for dWskip.
        "skip_weight": {"rel_l2": 2.0e-5, "max_abs": 5.0e-4},
        "rationale": "per-tensor FP32 tolerance; skip dW permits cuDNN reduction-order ULPs",
    }
    for index, case in enumerate(cases):
        safety_before = assert_no_foreign_compute_processes(physical_gpu_index)
        point_seed = int(seed + index * 1009)
        problem = make_random_problem(case.shape, device=device, seed=point_seed)
        backend, memory = measure_backend_memory(
            case=case,
            problem=problem,
            device=device,
        )
        explicit_output = backend.forward(problem["x"]).detach().clone()
        explicit_grads = clone_gradients(backend.backward(problem["grad_output"]))
        eager_output, eager_grads = autograd_reference_gradients(
            x=problem["x"],
            packed_weight=problem["packed_weight"],
            skip_weight=problem["skip_weight"],
            bias=problem["bias"],
            grad_output=problem["grad_output"],
            shape=case.shape,
            apply_gelu=True,
        )
        output_error = tensor_error(eager_output, explicit_output)
        gradient_errors = compare_gradient_sets(eager_grads, explicit_grads)
        named_metrics = {"output": output_error, **gradient_errors}
        passed = True
        for metric_name, metric in named_metrics.items():
            metric_threshold = thresholds.get(metric_name, thresholds["default"])
            if not isinstance(metric_threshold, dict):
                metric_threshold = thresholds["default"]
            passed = passed and (
                metric["rel_l2"] <= metric_threshold["rel_l2"]
                and metric["max_abs"] <= metric_threshold["max_abs"]
            )
        row = {
            **case.row(),
            "seed": point_seed,
            "backend": "explicit_vendor_library_reference",
            "output_error": output_error,
            "gradient_errors": gradient_errors,
            "thresholds": thresholds,
            "passed": bool(passed),
            "memory": memory,
            "backend_metadata": backend.metadata(),
            "safety_before": safety_before,
        }
        rows.append(row)
        print(
            f"correctness {case.label}: passed={passed} "
            f"max_grad_rel_l2={max(v['rel_l2'] for v in gradient_errors.values()):.3e} "
            f"max_grad_abs={max(v['max_abs'] for v in gradient_errors.values()):.3e}",
            flush=True,
        )
        del eager_output, eager_grads, explicit_output, explicit_grads, backend, problem
        clear_cuda(device)
        row["safety_after"] = assert_no_foreign_compute_processes(physical_gpu_index)
    write_json(out_dir / "correctness_fp32.json", rows)
    write_csv(out_dir / "correctness_fp32.csv", rows)
    if not all(bool(row["passed"]) for row in rows):
        raise RuntimeError("Strict FP32 correctness failed; performance phases are prohibited.")
    return rows


def profile_stage_samples(
    backend: VendorLibraryTrainingBackend,
    grad_output: torch.Tensor,
    *,
    warmup: int,
    samples: int,
    clock_conditioner: Callable[[], None] | None,
) -> dict[str, Any]:
    for _ in range(max(0, int(warmup))):
        backend.backward(grad_output)
    torch.cuda.synchronize()
    stage_rows: dict[str, list[float]] = {
        name: [] for name in backend.BACKWARD_STAGE_NAMES
    }
    total_rows: list[float] = []
    for _ in range(int(samples)):
        if clock_conditioner is not None:
            clock_conditioner()
        events = backend.record_backward_profiled_once(grad_output)
        torch.cuda.synchronize()
        elapsed = [
            float(events[index].elapsed_time(events[index + 1]))
            for index in range(len(events) - 1)
        ]
        for name, value in zip(backend.BACKWARD_STAGE_NAMES, elapsed, strict=True):
            stage_rows[name].append(value)
        total_rows.append(sum(elapsed))
    return {
        "stages": {name: summarize_samples(values) for name, values in stage_rows.items()},
        "event_boundary_total": summarize_samples(total_rows),
        "warmup": int(warmup),
        "samples": int(samples),
    }


def run_vendor_profile(
    *,
    out_dir: Path,
    device: torch.device,
    seed: int,
    warmup: int,
    samples: int,
    repeats: int,
    max_points: int | None,
    physical_gpu_index: int,
    clock_conditioner: CudaClockConditioner,
) -> list[dict[str, Any]]:
    cases = profile_cases()
    if max_points is not None:
        cases = cases[: max(0, max_points)]
    rows: list[dict[str, Any]] = []
    stage_csv_rows: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        safety_before = assert_no_foreign_compute_processes(physical_gpu_index)
        point_seed = int(seed + index * 1009)
        problem = make_random_problem(case.shape, device=device, seed=point_seed)
        backend, memory = measure_backend_memory(
            case=case,
            problem=problem,
            device=device,
        )
        backend.forward(problem["x"])
        stage_profile = profile_stage_samples(
            backend,
            problem["grad_output"],
            warmup=warmup,
            samples=samples,
            clock_conditioner=clock_conditioner,
        )
        backward_timing = event_benchmark(
            lambda: backend.backward(problem["grad_output"]),
            warmup=warmup,
            samples=samples,
            repeats=repeats,
            clock_conditioner=clock_conditioner,
        )

        def forward_backward() -> torch.Tensor:
            backend.forward(problem["x"])
            backend.backward(problem["grad_output"])
            return backend.grad_input

        forward_backward_timing = event_benchmark(
            forward_backward,
            warmup=warmup,
            samples=samples,
            repeats=repeats,
            clock_conditioner=clock_conditioner,
        )
        row = {
            **case.row(),
            "seed": point_seed,
            "backend": "explicit_vendor_library_reference",
            "execution_mode": "eager_static_workspace",
            "backward_timing": backward_timing,
            "forward_backward_timing": forward_backward_timing,
            "stage_profile": stage_profile,
            "memory": memory,
            "backend_metadata": backend.metadata(),
            "gpu_clock_conditioner": clock_conditioner.metadata(),
            "safety_before": safety_before,
        }
        rows.append(row)
        for stage_name, stage_stats in stage_profile["stages"].items():
            stage_csv_rows.append(
                {
                    **case.row(),
                    "backend": row["backend"],
                    "stage": stage_name,
                    **stage_stats,
                    "share_of_event_total": stage_stats["median_ms"]
                    / max(stage_profile["event_boundary_total"]["median_ms"], 1.0e-12),
                }
            )
        print(
            f"profile {case.label}: backward={backward_timing['median_ms']:.4f} ms "
            f"f+b={forward_backward_timing['median_ms']:.4f} ms "
            f"peak_delta={memory['total_peak_delta_bytes'] / 2**30:.3f} GiB",
            flush=True,
        )
        del backend, problem
        clear_cuda(device)
        row["safety_after"] = assert_no_foreign_compute_processes(physical_gpu_index)
    write_json(out_dir / "profile_12point_vendor.json", rows)
    write_csv(out_dir / "profile_12point_vendor.csv", rows)
    write_csv(out_dir / "profile_12point_stages.csv", stage_csv_rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=["emit-shapes", "cpu-check", "correctness", "profile", "baseline-all"],
        default="baseline-all",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--physical-gpu-index", type=int, default=0)
    parser.add_argument("--skip-idle-check", action="store_true")
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--gpu-clock-conditioning-ms", type=float, default=200.0)
    parser.add_argument("--max-points", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "environment.json", collect_environment())
    write_json(args.out_dir / "protocol_args.json", vars(args) | {"out_dir": str(args.out_dir)})

    if args.phase == "emit-shapes":
        manifest = [
            {
                **case.row(),
                "estimated_vendor_problem_and_backend_bytes": estimate_vendor_problem_and_backend_bytes(
                    case.shape
                ),
            }
            for case in sweep_cases()
        ]
        write_json(args.out_dir / "sweep_shape_manifest.json", manifest)
        write_csv(args.out_dir / "sweep_shape_manifest.csv", manifest)
        print(f"Wrote {len(manifest)} fixed sweep shapes.", flush=True)
        return

    if args.phase in {"cpu-check", "baseline-all"}:
        cpu_result = run_cpu_double_correctness(seed=args.seed)
        write_json(args.out_dir / "correctness_cpu_double.json", cpu_result)
        write_csv(args.out_dir / "correctness_cpu_finite_difference.csv", cpu_result["finite_difference"])
        print("CPU double/finite-difference correctness passed.", flush=True)
        if args.phase == "cpu-check":
            return

    idle = query_idle_gpu(args.physical_gpu_index)
    write_json(args.out_dir / "gpu_idle_preflight.json", idle)
    if not args.skip_idle_check and not idle.get("passed", False):
        raise SystemExit(
            f"GPU idle preflight rejected physical GPU {args.physical_gpu_index}: {idle.get('reason')}"
        )

    device = configure_strict_fp32(args.device_index)
    device_metadata = {
        "logical_device": str(device),
        "name": torch.cuda.get_device_name(device),
        "capability": torch.cuda.get_device_capability(device),
        "total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
    }
    write_json(args.out_dir / "device.json", device_metadata)

    if args.phase in {"correctness", "baseline-all"}:
        run_gpu_correctness(
            out_dir=args.out_dir,
            device=device,
            seed=args.seed,
            max_points=args.max_points,
            physical_gpu_index=args.physical_gpu_index,
        )
    if args.phase in {"profile", "baseline-all"}:
        correctness_path = args.out_dir / "correctness_fp32.json"
        if not correctness_path.is_file():
            raise SystemExit(
                "profile requires correctness_fp32.json from a successful correctness phase."
            )
        correctness = json.loads(correctness_path.read_text(encoding="utf-8"))
        if not correctness or not all(bool(row.get("passed")) for row in correctness):
            raise SystemExit("profile prohibited because strict FP32 correctness has not passed.")
        clock_conditioner = CudaClockConditioner(device, args.gpu_clock_conditioning_ms)
        run_vendor_profile(
            out_dir=args.out_dir,
            device=device,
            seed=args.seed,
            warmup=args.warmup,
            samples=args.samples,
            repeats=args.repeats,
            max_points=args.max_points,
            physical_gpu_index=args.physical_gpu_index,
            clock_conditioner=clock_conditioner,
        )


if __name__ == "__main__":
    main()
