#!/usr/bin/env python3
"""Auditable eager/compiled-PyTorch/CUDA-libraries/FNOBridge application benchmark.

Darcy uses the official 421-grid data and trained checkpoint already present in
the repository. Navier--Stokes uses the canonical original FNO model shape and
a deterministic input because no Navier--Stokes dataset/checkpoint is present.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "whole_model_inference"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments/fno_paper_darcy"))

from experiments.fno_paper_darcy.benchmark_vendor_library_layer_compare import (  # noqa: E402
    CudaClockConditioner,
    VendorLibraryReferenceBlock,
    benchmark_cuda_callable,
    capture_cuda_graph,
)
from fno_backends.autospectral.native_spectral import (  # noqa: E402
    NativeHighKSpectralLibrarySkipOp,
)
from fno_backends.autospectral.ops import DFTBasis2D, pack_spectral_weights  # noqa: E402


BASELINE = "torch_eager_fno"
COMPILED = "torch_compile_fno"
CUDA_LIBS = "cuda_libraries_reference"
OURS = "fnobridge_mainline_exact"
BACKENDS = (BASELINE, COMPILED, CUDA_LIBS, OURS)
COMPILE_OPTIONS = {
    "backend": "inductor",
    "mode": "default",
    "fullgraph": True,
    "dynamic": False,
}


@dataclass(frozen=True)
class AppConfig:
    app: str
    result_level: str
    external_h: int
    external_w: int
    padding: int
    input_features: int
    output_features: int
    channels: int
    modes1: int
    modes2: int
    layers: int
    lifting_channels: int | None
    projection_channels: int
    headline_batch: int
    batches: tuple[int, ...]
    source: str
    source_detail: str
    data_path: str | None
    checkpoint_path: str | None

    @property
    def internal_h(self) -> int:
        return self.external_h + self.padding

    @property
    def internal_w(self) -> int:
        return self.external_w + self.padding


CONFIGS = (
    AppConfig(
        app="darcy_flow",
        result_level="dataset-level application inference",
        external_h=85,
        external_w=85,
        padding=9,
        input_features=1,
        output_features=1,
        channels=32,
        modes1=12,
        modes2=12,
        layers=4,
        lifting_channels=None,
        projection_channels=128,
        headline_batch=20,
        batches=(1, 4, 20),
        source="Li et al. FNO Darcy Table 4 / repository train_fno2d_darcy_table4.py",
        source_detail="resolution=85, stride=5 from 421, width=32, modes=12, layers=4, padding=9, canonical batch=20",
        data_path="data/piececonst_r421_N1024_smooth2.mat",
        checkpoint_path="checkpoints/fno_paper_darcy/s85_modes12_width32_table4/best.pt",
    ),
    AppConfig(
        app="navier_stokes",
        result_level="model-shape only (deterministic input; dataset/checkpoint absent)",
        external_h=64,
        external_w=64,
        padding=2,
        input_features=10,
        output_features=1,
        channels=20,
        modes1=12,
        modes2=12,
        layers=4,
        lifting_channels=None,
        projection_channels=128,
        headline_batch=20,
        batches=(1, 4, 20),
        source="Li et al. FNO canonical 2D Navier--Stokes autoregressive configuration",
        source_detail="64x64, T_in=10, one-step output, width=20, modes=12, layers=4, padding=2, canonical batch=20",
        data_path=None,
        checkpoint_path=None,
    ),
    AppConfig(
        app="acoustic",
        result_level=(
            "dense model-shape configuration adapted from Middleton et al., "
            "Acta Acustica 9:20 (2025)"
        ),
        external_h=64,
        external_w=64,
        padding=0,
        input_features=16,
        output_features=64,
        channels=32,
        modes1=16,
        modes2=17,
        layers=4,
        lifting_channels=256,
        projection_channels=256,
        headline_batch=20,
        batches=(1, 4, 20),
        source="Middleton et al., Acta Acustica 9:20 (2025)",
        source_detail=(
            "dense adaptation; 64x64, T_in=16, T_out=64, width=32, "
            "n_modes=(32,32), layers=4, lifting/projection width=256"
        ),
        data_path=None,
        checkpoint_path=None,
    ),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_command(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        return {
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    except Exception as exc:  # pragma: no cover - environment capture
        return {"command": command, "error": repr(exc)}


def query_compute_pids() -> list[dict[str, str]]:
    result = run_command(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    rows: list[dict[str, str]] = []
    for raw in result.get("stdout", "").splitlines():
        parts = [item.strip() for item in raw.split(",")]
        if len(parts) == 4:
            rows.append(dict(zip(("gpu_uuid", "pid", "process_name", "used_memory_mib"), parts)))
    return rows


def fail_on_foreign_gpu_processes(stage: str) -> None:
    own_pid = str(os.getpid())
    rows = query_compute_pids()
    foreign = [row for row in rows if row["pid"] != own_pid]
    audit_path = ARTIFACT_DIR / "logs" / "gpu_pid_audit.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": time.time(), "stage": stage, "own_pid": own_pid, "rows": rows}) + "\n")
    if foreign:
        raise RuntimeError(f"Fail-closed: foreign GPU compute processes at {stage}: {foreign}")


class SpectralConv2d(nn.Module):
    """Canonical dense FP32/complex64 PyTorch eager FNO spectral convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int,
        modes2: int,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale
            * torch.rand(
                in_channels,
                out_channels,
                modes1,
                modes2,
                dtype=torch.cfloat,
            )
        )
        self.weights2 = nn.Parameter(
            scale
            * torch.rand(
                in_channels,
                out_channels,
                modes1,
                modes2,
                dtype=torch.cfloat,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(
            x.shape[0],
            self.out_channels,
            x.shape[-2],
            x.shape[-1] // 2 + 1,
            dtype=torch.complex64,
            device=x.device,
        )
        out_ft[:, :, : self.modes1, : self.modes2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, : self.modes1, : self.modes2], self.weights1
        )
        out_ft[:, :, -self.modes1 :, : self.modes2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, -self.modes1 :, : self.modes2], self.weights2
        )
        return torch.fft.irfft2(out_ft, s=(x.shape[-2], x.shape[-1]))


class CanonicalFNO2d(nn.Module):
    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        if config.lifting_channels is None:
            self.lift = None
            self.fc0 = nn.Linear(config.input_features + 2, config.channels)
        else:
            self.lift = nn.Linear(config.input_features + 2, config.lifting_channels)
            self.fc0 = nn.Linear(config.lifting_channels, config.channels)
        self.convs = nn.ModuleList(
            [
                SpectralConv2d(
                    config.channels,
                    config.channels,
                    config.modes1,
                    config.modes2,
                )
                for _ in range(config.layers)
            ]
        )
        self.ws = nn.ModuleList([nn.Conv2d(config.channels, config.channels, 1) for _ in range(config.layers)])
        self.fc1 = nn.Linear(config.channels, config.projection_channels)
        self.fc2 = nn.Linear(config.projection_channels, config.output_features)

    @staticmethod
    def grid(shape: torch.Size, device: torch.device) -> torch.Tensor:
        b, h, w = int(shape[0]), int(shape[1]), int(shape[2])
        gx = torch.linspace(0, 1, h, dtype=torch.float32, device=device).reshape(1, h, 1, 1).repeat(b, 1, w, 1)
        gy = torch.linspace(0, 1, w, dtype=torch.float32, device=device).reshape(1, 1, w, 1).repeat(b, h, 1, 1)
        return torch.cat((gx, gy), dim=-1)

    def project_input(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat((x, self.grid(x.shape, x.device)), dim=-1)
        if self.lift is not None:
            x = F.gelu(self.lift(x), approximate="none")
        x = self.fc0(x).permute(0, 3, 1, 2)
        if self.config.padding:
            x = F.pad(x, [0, self.config.padding, 0, self.config.padding])
        return x

    def project_output(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.padding:
            x = x[..., : self.config.external_h, : self.config.external_w]
        x = x.permute(0, 2, 3, 1)
        return self.fc2(F.gelu(self.fc1(x), approximate="none"))

    def layer(self, index: int, x: torch.Tensor) -> torch.Tensor:
        x = self.convs[index](x) + self.ws[index](x)
        if index != self.config.layers - 1:
            x = F.gelu(x, approximate="none")
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project_input(x)
        for index in range(self.config.layers):
            x = self.layer(index, x)
        return self.project_output(x)


class FNOBridgeLayer:
    def __init__(self, spectral: SpectralConv2d, skip: nn.Conv2d, batch: int, h: int, w: int, apply_gelu: bool) -> None:
        self.apply_gelu = apply_gelu
        basis = DFTBasis2D.build(h, w, spectral.modes1, spectral.modes2, spectral.weights1.device)
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise RuntimeError("complex packed weight missing")
        self.packed_weight = packed.w_complex.contiguous()
        self.skip_weight = skip.weight
        self.skip_bias = skip.bias
        # This is the current regular exact mainline composition used by the
        # frozen whole-model bridge. Small batches use the exact B-small reuse
        # kernel, matching the current mainline policy.
        spectral_mul = "bsmall" if batch <= 4 else "gemm"
        self.op = NativeHighKSpectralLibrarySkipOp(
            batch_size=batch,
            in_channels=spectral.in_channels,
            out_channels=spectral.out_channels,
            basis=basis,
            device=spectral.weights1.device,
            highk_gather_impl="tiled32x8",
            highk_scatter_impl="memset_scatter",
            inverse_backend="cufft_c2r",
            inverse_backend_policy="fixed",
            overlap_skip=False,
            skip_conv_impl="cudnn_out_fused_bias",
            tail_epilogue_impl="flat",
            spectral_mul_impl=spectral_mul,
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(
            x,
            self.packed_weight,
            skip_weight=self.skip_weight,
            skip_bias=self.skip_bias,
            apply_gelu=self.apply_gelu,
        )

    def metadata(self) -> dict[str, Any]:
        keys = (
            "last_runtime_gather_impl",
            "last_runtime_scatter_impl",
            "last_runtime_spectral_mul_impl",
            "last_runtime_inverse_backend",
            "last_resolved_skip_conv_impl",
            "last_frontend_specialization",
        )
        return {key: getattr(self.op, key, None) for key in keys}


class FNOBridgeModel:
    def __init__(self, base: CanonicalFNO2d, batch: int) -> None:
        self.base = base
        cfg = base.config
        self.layers = [
            FNOBridgeLayer(
                spectral,
                skip,
                batch,
                cfg.internal_h,
                cfg.internal_w,
                index != cfg.layers - 1,
            )
            for index, (spectral, skip) in enumerate(zip(base.convs, base.ws))
        ]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = self.base.project_input(x)
        for layer in self.layers:
            x = layer(x)
        return self.base.project_output(x)

    def metadata(self) -> list[dict[str, Any]]:
        return [layer.metadata() for layer in self.layers]


class CudaLibrariesModel:
    """Unoptimized explicit CUDA-library composition of the same FNO model.

    The FFTs, batched complex GEMM, and skip projection dispatch to
    cuFFT/cuBLAS/cuDNN.  Retained-mode packing and inverse placement use
    generic tensor copies, and the endpoint is left unfused.  In particular,
    this path does not use FNOBridge's tiled gather, memset-scatter, B-small
    reuse, separable transforms, pruning, or fused endpoint implementations.
    """

    def __init__(self, base: CanonicalFNO2d, batch: int) -> None:
        self.base = base
        cfg = base.config
        basis = DFTBasis2D.build(
            cfg.internal_h,
            cfg.internal_w,
            cfg.modes1,
            cfg.modes2,
            next(base.parameters()).device,
        )
        self.layers = [
            VendorLibraryReferenceBlock(
                spectral=spectral,
                skip=skip,
                batch_size=batch,
                basis=basis,
                apply_gelu=index != cfg.layers - 1,
                pack_impl="aten_copy",
                gather_impl="aten_copy",
                scatter_impl="aten_copy",
                skip_conv_impl="cudnn_out",
                fuse_endpoint=False,
            )
            for index, (spectral, skip) in enumerate(zip(base.convs, base.ws))
        ]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = self.base.project_input(x)
        for layer in self.layers:
            x = layer(x)
        return self.base.project_output(x)

    def metadata(self) -> list[dict[str, Any]]:
        return [
            {
                "major_primitives": ["cuFFT R2C/C2R", "cuBLAS batched complex GEMM", "cuDNN Conv2d"],
                "gather_impl": layer.gather_impl,
                "scatter_impl": layer.scatter_impl,
                "skip_conv_impl": layer.skip_conv_impl,
                "fuse_endpoint": layer.fuse_endpoint,
            }
            for layer in self.layers
        ]


def cpu_state_for_app(config: AppConfig, seed: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    torch.manual_seed(seed)
    model = CanonicalFNO2d(config)
    metadata: dict[str, Any] = {"weight_source": "deterministic_random", "seed": seed}
    if config.checkpoint_path:
        checkpoint_path = REPO_ROOT / config.checkpoint_path
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        metadata = {
            "weight_source": "trained_checkpoint",
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256(checkpoint_path),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "checkpoint_best_test_l2": checkpoint.get("best_test_l2"),
        }
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    del model
    return state, metadata


def load_inputs(
    config: AppConfig,
    max_batch: int,
    seed: int,
    darcy_data: Path | None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if config.app == "darcy_flow":
        if darcy_data is not None:
            with np.load(darcy_data, allow_pickle=False) as payload:
                x = torch.from_numpy(np.asarray(payload["x"], dtype=np.float32))
                provenance = {
                    key: str(payload[key].item())
                    for key in ("source_mat_sha256", "checkpoint_sha256", "normalization")
                    if key in payload
                }
            if x.ndim == 3:
                x = x.unsqueeze(-1)
            expected = (
                max_batch,
                config.external_h,
                config.external_w,
                config.input_features,
            )
            if x.shape[0] < max_batch or tuple(x[:max_batch].shape) != expected:
                raise ValueError(f"Darcy NPZ shape {tuple(x.shape)} does not provide {expected}.")
            return x[:max_batch].contiguous(), {
                "input_source": "normalized official Darcy coefficients (compact NPZ)",
                "data_path": str(darcy_data),
                "data_sha256": sha256(darcy_data),
                "sample_indices": [0, max_batch - 1],
                "normalization": "trained checkpoint x_normalizer",
                "provenance": provenance,
            }
        data_path = REPO_ROOT / str(config.data_path)
        checkpoint_path = REPO_ROOT / str(config.checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        # The official files are MATLAB v5; variable_names avoids loading the
        # equally large solution array. Shape is [N,421,421].
        coeff = scipy.io.loadmat(data_path, variable_names=["coeff"])["coeff"][:max_batch, ::5, ::5]
        coeff = torch.from_numpy(np.asarray(coeff[:, :85, :85], dtype=np.float32))
        normalizer = checkpoint["x_normalizer"]
        coeff = (coeff - normalizer["mean"]) / (normalizer["std"] + float(normalizer["eps"]))
        x = coeff.unsqueeze(-1).contiguous()
        return x, {
            "input_source": "official Darcy test coefficients",
            "data_path": str(data_path),
            "data_sha256": sha256(data_path),
            "sample_indices": [0, max_batch - 1],
            "normalization": "trained checkpoint x_normalizer",
        }
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x = torch.randn(
        max_batch,
        config.external_h,
        config.external_w,
        config.input_features,
        generator=generator,
        dtype=torch.float32,
    )
    return x, {
        "input_source": "deterministic random model-shape input",
        "seed": seed,
        "dataset_available": False,
        "dataset_blocker": (
            f"No {config.app} dataset or checkpoint is used by this "
            "deterministic model-shape benchmark."
        ),
    }


def build_models(
    config: AppConfig,
    state: dict[str, torch.Tensor],
    batch: int,
    device: torch.device,
) -> tuple[CanonicalFNO2d, nn.Module, CudaLibrariesModel, FNOBridgeModel]:
    baseline = CanonicalFNO2d(config).to(device)
    baseline.load_state_dict(state, strict=True)
    baseline.eval().requires_grad_(False)
    compiled_base = CanonicalFNO2d(config).to(device)
    compiled_base.load_state_dict(state, strict=True)
    compiled_base.eval().requires_grad_(False)
    compiled = torch.compile(compiled_base, **COMPILE_OPTIONS)
    cuda_libs_base = CanonicalFNO2d(config).to(device)
    cuda_libs_base.load_state_dict(state, strict=True)
    cuda_libs_base.eval().requires_grad_(False)
    cuda_libs = CudaLibrariesModel(cuda_libs_base, batch)
    ours_base = CanonicalFNO2d(config).to(device)
    ours_base.load_state_dict(state, strict=True)
    ours_base.eval().requires_grad_(False)
    ours = FNOBridgeModel(ours_base, batch)
    return baseline, compiled, cuda_libs, ours


def compare(ref: torch.Tensor, cand: torch.Tensor) -> dict[str, float]:
    diff = (cand - ref).reshape(ref.shape[0], -1).double()
    base = ref.reshape(ref.shape[0], -1).double()
    rel = torch.linalg.vector_norm(diff, dim=1) / torch.linalg.vector_norm(base, dim=1).clamp_min(1e-30)
    return {
        "mean_rel_l2": float(rel.mean()),
        "max_rel_l2": float(rel.max()),
        "max_abs": float((cand.double() - ref.double()).abs().max()),
    }


def quantile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def aggregate_timing(replicate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    medians = [float(row["median_ms"]) for row in replicate_rows]
    mean = statistics.fmean(medians)
    std = statistics.pstdev(medians) if len(medians) > 1 else 0.0
    return {
        "replicate_count": len(medians),
        "median_ms": statistics.median(medians),
        "mean_ms": mean,
        "p10_ms": quantile(medians, 0.10),
        "min_ms": min(medians),
        "max_ms": max(medians),
        "variance_ms2": statistics.pvariance(medians) if len(medians) > 1 else 0.0,
        "std_ms": std,
        "cv_pct": 100.0 * std / max(mean, 1e-30),
    }


def measure_memory(fn: Callable[[], torch.Tensor], device: torch.device) -> dict[str, int]:
    torch.cuda.synchronize(device)
    allocated_before = torch.cuda.memory_allocated(device)
    reserved_before = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        output = fn()
    torch.cuda.synchronize(device)
    result = {
        "allocated_before_bytes": int(allocated_before),
        "reserved_before_bytes": int(reserved_before),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "forward_peak_incremental_allocated_bytes": int(torch.cuda.max_memory_allocated(device) - allocated_before),
        "forward_peak_incremental_reserved_bytes": int(torch.cuda.max_memory_reserved(device) - reserved_before),
    }
    del output
    return result


def environment_payload(source_paths: list[Path]) -> dict[str, Any]:
    git = run_command(["git", "-C", str(REPO_ROOT / "TurboFNO"), "rev-parse", "HEAD"])
    git_status = run_command(["git", "-C", str(REPO_ROOT / "TurboFNO"), "status", "--short"])
    return {
        "timestamp_unix": time.time(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "python": sys.version,
        "virtual_env": os.environ.get("VIRTUAL_ENV"),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": torch.cuda.get_device_capability(0),
        "nvidia_smi": run_command(["nvidia-smi"]),
        "nvidia_smi_query": run_command(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,driver_version,memory.total,pstate,clocks.sm,clocks.mem,power.limit",
                "--format=csv,noheader,nounits",
            ]
        ),
        "nvcc": run_command(["nvcc", "--version"]),
        "turbofno_git_head": git.get("stdout", "").strip(),
        "turbofno_git_status": git_status.get("stdout", ""),
        "source_sha256": {str(path.relative_to(REPO_ROOT)): sha256(path) for path in source_paths if path.exists()},
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    global ARTIFACT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--darcy-data", type=Path)
    parser.add_argument("--apps", default="darcy_flow,navier_stokes")
    parser.add_argument("--backends", default=",".join(BACKENDS))
    parser.add_argument("--scopes", default="model")
    parser.add_argument(
        "--batches",
        default="",
        help="Optional comma-separated batch override; otherwise use each app config.",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true", help="Secondary symmetric CUDA Graph protocol")
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--target-ms", type=float, default=100.0)
    parser.add_argument("--conditioning-ms", type=float, default=100.0)
    parser.add_argument("--clock-conditioning-ms", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=20260716)
    args = parser.parse_args()
    ARTIFACT_DIR = args.out_dir.resolve()
    selected_apps = tuple(item for item in args.apps.split(",") if item)
    selected_backends = tuple(item for item in args.backends.split(",") if item)
    selected_scopes = tuple(item for item in args.scopes.split(",") if item)
    config_by_app = {config.app: config for config in CONFIGS}
    unknown_apps = set(selected_apps) - set(config_by_app)
    if unknown_apps:
        parser.error(f"Unknown apps: {sorted(unknown_apps)}")
    unknown_backends = set(selected_backends) - set(BACKENDS)
    if unknown_backends:
        parser.error(f"Unknown backends: {sorted(unknown_backends)}")
    if any(backend not in selected_backends for backend in BACKENDS):
        parser.error(
            "Formal protocol requires eager, torch.compile, CUDA-libraries, and FNOBridge backends."
        )
    unknown_scopes = set(selected_scopes) - {"layer", "model"}
    if unknown_scopes:
        parser.error(f"Unknown scopes: {sorted(unknown_scopes)}")
    if args.cuda_graph and COMPILED in selected_backends:
        parser.error("The torch.compile protocol is measured without an outer CUDA Graph.")
    selected_configs = tuple(config_by_app[app] for app in selected_apps)
    batch_override = tuple(
        int(item) for item in args.batches.split(",") if item
    )

    if args.smoke:
        args.replicates = 1
        args.runs = 2
        args.warmup = 3
        args.target_ms = 5.0
        args.conditioning_ms = 5.0
        args.clock_conditioning_ms = 10.0

    (ARTIFACT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    fail_on_foreign_gpu_processes("process_start_before_cuda_context")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0")
    clock = CudaClockConditioner(device, args.clock_conditioning_ms)

    protocol = {
        "schema": "fnobridge-real-apps-v4",
        "baseline": "standard PyTorch eager dense FNO; torch.fft + einsum + explicit zero-filled spectrum + Conv2d + exact GELU",
        "torch_compile": COMPILE_OPTIONS,
        "cuda_libraries_reference": (
            "same complete FNO model; cuFFT R2C/C2R, cuBLAS batched complex GEMM, "
            "cuDNN 1x1 projection, generic retained-mode copies and placement, and "
            "an unfused endpoint; no FNOBridge reuse, pruning, separable transforms, "
            "specialized gather/scatter, or endpoint fusion"
        ),
        "dynamo_cache_reset_per_app_batch": True,
        "compilation_timing": "first invocation wall time recorded separately; excluded from steady-state CUDA-event latency",
        "ours": "current FNOBridge regular exact composition; B<=4 exact B-small reuse, otherwise GEMM",
        "dtype": "float32 weights/activations, complex64 spectral values",
        "tf32": False,
        "gelu": "exact erf (approximate='none')",
        "cuda_graph": bool(args.cuda_graph),
        "timing": "CUDA events; warm steady-state; cyclic backend order",
        "replicates": args.replicates,
        "runs_per_replicate": args.runs,
        "warmup": args.warmup,
        "target_ms_per_sample": args.target_ms,
        "in_protocol_conditioning_ms": args.conditioning_ms,
        "gpu_clock_conditioner": clock.metadata(),
        "speedup_primary": "ratio of aggregate backend medians, including FNOBridge versus CUDA-libraries",
        "speedup_secondary": "median of paired replicate ratios",
        "scopes": list(selected_scopes),
        "backends": list(selected_backends),
        "backends_use_identical_weights_inputs_math_dtype": True,
        "selected_apps": list(selected_apps),
        "batch_override": list(batch_override),
    }
    protocol_name = "protocol_smoke.json" if args.smoke else ("protocol_cudagraph.json" if args.cuda_graph else "protocol.json")
    (ARTIFACT_DIR / protocol_name).write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    (ARTIFACT_DIR / "application_configs.json").write_text(
        json.dumps([asdict(config) | {"internal_h": config.internal_h, "internal_w": config.internal_w} for config in selected_configs], indent=2)
        + "\n",
        encoding="utf-8",
    )

    replicate_rows: list[dict[str, Any]] = []
    raw_payload: list[dict[str, Any]] = []
    correctness_rows: list[dict[str, Any]] = []
    memory_rows: list[dict[str, Any]] = []
    dispatch_rows: list[dict[str, Any]] = []
    compilation_rows: list[dict[str, Any]] = []
    app_metadata: dict[str, Any] = {}

    for config_index, config in enumerate(selected_configs):
        fail_on_foreign_gpu_processes(f"before_{config.app}_input_load")
        state, weight_meta = cpu_state_for_app(config, args.seed + config_index)
        configured_batches = batch_override or config.batches
        inputs_cpu, input_meta = load_inputs(
            config,
            max(configured_batches),
            args.seed + 1000 + config_index,
            args.darcy_data,
        )
        app_metadata[config.app] = {"weights": weight_meta, "input": input_meta}
        batches = (configured_batches[0],) if args.smoke else configured_batches
        for batch in batches:
            fail_on_foreign_gpu_processes(f"before_{config.app}_b{batch}")
            torch._dynamo.reset()
            x = inputs_cpu[:batch].to(device)
            baseline, compiled, cuda_libs, ours = build_models(config, state, batch, device)
            with torch.inference_mode():
                layer_input = baseline.project_input(x)
                timed_fns: dict[tuple[str, str], Callable[[], torch.Tensor]] = {
                    (BASELINE, "layer"): lambda: baseline.layer(0, layer_input),
                    (CUDA_LIBS, "layer"): lambda: cuda_libs.layers[0](layer_input),
                    (OURS, "layer"): lambda: ours.layers[0](layer_input),
                    (BASELINE, "model"): lambda: baseline(x),
                    (COMPILED, "model"): lambda: compiled(x),
                    (CUDA_LIBS, "model"): lambda: cuda_libs(x),
                    (OURS, "model"): lambda: ours(x),
                }

                if "model" in selected_scopes:
                    torch.cuda.synchronize(device)
                    compile_start = time.perf_counter()
                    first_compiled_output = timed_fns[(COMPILED, "model")]()
                    torch.cuda.synchronize(device)
                    compilation_rows.append(
                        {
                            "app": config.app,
                            "batch": batch,
                            "backend": COMPILED,
                            "first_invocation_wall_s": time.perf_counter() - compile_start,
                            "compile_options": json.dumps(COMPILE_OPTIONS, sort_keys=True),
                        }
                    )
                    del first_compiled_output

                # Fully materialize library plans, extension paths, and cuDNN
                # autotuning before correctness/memory/timing.
                for _ in range(args.warmup):
                    for scope in selected_scopes:
                        active_backends = (
                            selected_backends
                            if scope == "model"
                            else tuple(backend for backend in selected_backends if backend != COMPILED)
                        )
                        for backend in active_backends:
                            timed_fns[(backend, scope)]()
                torch.cuda.synchronize(device)

                for scope in selected_scopes:
                    active_backends = (
                        selected_backends
                        if scope == "model"
                        else tuple(backend for backend in selected_backends if backend != COMPILED)
                    )
                    ref = timed_fns[(BASELINE, scope)]().detach()
                    for backend in active_backends:
                        if backend == BASELINE:
                            continue
                        cand = timed_fns[(backend, scope)]().detach()
                        torch.cuda.synchronize(device)
                        delta = compare(ref, cand)
                        correctness_rows.append(
                            {
                                "app": config.app,
                                "result_level": config.result_level,
                                "batch": batch,
                                "scope": scope,
                                "backend": backend,
                                "reference_backend": BASELINE,
                                **delta,
                                "finite": bool(torch.isfinite(cand).all()),
                            }
                        )
                        del cand
                    del ref

                    for backend in active_backends:
                        memory_rows.append(
                            {
                                "app": config.app,
                                "result_level": config.result_level,
                                "batch": batch,
                                "backend": backend,
                                "scope": scope,
                                **measure_memory(timed_fns[(backend, scope)], device),
                            }
                        )

                dispatch_rows.append(
                    {
                        "app": config.app,
                        "batch": batch,
                        "internal_h": config.internal_h,
                        "internal_w": config.internal_w,
                        "channels": config.channels,
                        "modes1": config.modes1,
                        "modes2": config.modes2,
                        "cuda_libraries_layers": cuda_libs.metadata(),
                        "fnobridge_layers": ours.metadata(),
                    }
                )

                graph_holders: list[torch.Tensor] = []
                if args.cuda_graph:
                    for key, fn in list(timed_fns.items()):
                        graph_fn, holder = capture_cuda_graph(fn, warmup=args.warmup, device=device)
                        timed_fns[key] = graph_fn
                        graph_holders.append(holder)

                for scope in selected_scopes:
                    active_backends = (
                        selected_backends
                        if scope == "model"
                        else tuple(backend for backend in selected_backends if backend != COMPILED)
                    )
                    for replicate in range(args.replicates):
                        fail_on_foreign_gpu_processes(f"timing_{config.app}_b{batch}_{scope}_r{replicate}")
                        offset = replicate % len(active_backends)
                        order = active_backends[offset:] + active_backends[:offset]
                        measured: dict[str, dict[str, Any]] = {}
                        for backend in order:
                            timing = benchmark_cuda_callable(
                                timed_fns[(backend, scope)],
                                warmup=0 if args.cuda_graph else max(3, args.warmup // 3),
                                runs=args.runs,
                                target_ms=args.target_ms,
                                min_repeats=5,
                                max_repeats=2000,
                                conditioning_ms=args.conditioning_ms,
                                clock_conditioner=clock,
                                steady_warmup_runs=1,
                            )
                            measured[backend] = timing
                            replicate_rows.append(
                                {
                                    "app": config.app,
                                    "result_level": config.result_level,
                                    "batch": batch,
                                    "external_h": config.external_h,
                                    "external_w": config.external_w,
                                    "internal_h": config.internal_h,
                                    "internal_w": config.internal_w,
                                    "channels": config.channels,
                                    "modes1": config.modes1,
                                    "modes2": config.modes2,
                                    "layers": config.layers,
                                    "scope": scope,
                                    "backend": backend,
                                    "replicate": replicate,
                                    "backend_order": ";".join(order),
                                    "median_ms": timing["median_ms"],
                                    "p10_ms": timing["p10_ms"],
                                    "min_ms": timing["min_ms"],
                                    "max_ms": timing["max_ms"],
                                    "variance_ms2": timing["std_ms"] ** 2,
                                    "cv_pct": timing["cv_pct"],
                                    "median_wall_ms": timing["median_wall_ms"],
                                }
                            )
                            print(
                                f"{config.app} B={batch} {scope} r={replicate} {backend}: "
                                f"{timing['median_ms']:.4f} ms",
                                flush=True,
                            )
                        raw_payload.append(
                            {
                                "app": config.app,
                                "batch": batch,
                                "scope": scope,
                                "replicate": replicate,
                                "backend_order": order,
                                "measurements": measured,
                            }
                        )

                write_csv(ARTIFACT_DIR / "replicate_results.partial.csv", replicate_rows)
                write_csv(ARTIFACT_DIR / "correctness.partial.csv", correctness_rows)
                write_csv(ARTIFACT_DIR / "compilation.partial.csv", compilation_rows)

            del baseline, compiled, cuda_libs, ours, layer_input, x
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

    aggregate_rows: list[dict[str, Any]] = []
    for config in selected_configs:
        configured_batches = batch_override or config.batches
        for batch in ((configured_batches[0],) if args.smoke else configured_batches):
            for scope in selected_scopes:
                active_backends = (
                    selected_backends
                    if scope == "model"
                    else tuple(backend for backend in selected_backends if backend != COMPILED)
                )
                by_backend: dict[str, dict[str, Any]] = {}
                for backend in active_backends:
                    selected = [
                        row
                        for row in replicate_rows
                        if row["app"] == config.app
                        and row["batch"] == batch
                        and row["scope"] == scope
                        and row["backend"] == backend
                    ]
                    by_backend[backend] = aggregate_timing(selected)
                base_ms = by_backend[BASELINE]["median_ms"]
                for backend in active_backends:
                    stats = by_backend[backend]
                    paired = []
                    for replicate in range(args.replicates):
                        base_row = next(
                            row
                            for row in replicate_rows
                            if row["app"] == config.app
                            and row["batch"] == batch
                            and row["scope"] == scope
                            and row["backend"] == BASELINE
                            and row["replicate"] == replicate
                        )
                        current_row = next(
                            row
                            for row in replicate_rows
                            if row["app"] == config.app
                            and row["batch"] == batch
                            and row["scope"] == scope
                            and row["backend"] == backend
                            and row["replicate"] == replicate
                        )
                        paired.append(
                            float(base_row["median_ms"]) / float(current_row["median_ms"])
                        )
                    corr = (
                        {"mean_rel_l2": 0.0, "max_abs": 0.0}
                        if backend == BASELINE
                        else next(
                            row
                            for row in correctness_rows
                            if row["app"] == config.app
                            and row["batch"] == batch
                            and row["scope"] == scope
                            and row["backend"] == backend
                        )
                    )
                    mem = next(
                        row
                        for row in memory_rows
                        if row["app"] == config.app
                        and row["batch"] == batch
                        and row["scope"] == scope
                        and row["backend"] == backend
                    )
                    aggregate_rows.append(
                        {
                            "app": config.app,
                            "result_level": config.result_level,
                            "headline_batch": config.headline_batch,
                            "batch": batch,
                            "external_h": config.external_h,
                            "external_w": config.external_w,
                            "internal_h": config.internal_h,
                            "internal_w": config.internal_w,
                            "channels": config.channels,
                            "modes1": config.modes1,
                            "modes2": config.modes2,
                            "layers": config.layers,
                            "scope": scope,
                            "backend": backend,
                            **stats,
                            "throughput_samples_per_s": 1000.0 * batch / stats["median_ms"],
                            "speedup_ratio_of_medians": base_ms / stats["median_ms"],
                            "paired_median_speedup": statistics.median(paired),
                            "paired_p10_speedup": quantile(paired, 0.10),
                            "meets_1_4x": bool(base_ms / stats["median_ms"] >= 1.4),
                            "mean_rel_l2_vs_baseline": corr["mean_rel_l2"],
                            "max_abs_vs_baseline": corr["max_abs"],
                            "peak_allocated_mib": mem["peak_allocated_bytes"] / (1024**2),
                            "peak_reserved_mib": mem["peak_reserved_bytes"] / (1024**2),
                            "forward_peak_incremental_allocated_mib": mem["forward_peak_incremental_allocated_bytes"] / (1024**2),
                        }
                    )

    suffix = "_smoke" if args.smoke else ("_cudagraph" if args.cuda_graph else "")
    write_csv(ARTIFACT_DIR / f"per_shape_or_per_model_results{suffix}.csv", aggregate_rows)
    (ARTIFACT_DIR / f"per_shape_or_per_model_results{suffix}.json").write_text(
        json.dumps(aggregate_rows, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(ARTIFACT_DIR / f"replicate_results{suffix}.csv", replicate_rows)
    (ARTIFACT_DIR / f"raw_timing{suffix}.json").write_text(json.dumps(raw_payload, indent=2) + "\n", encoding="utf-8")
    write_csv(ARTIFACT_DIR / f"correctness{suffix}.csv", correctness_rows)
    (ARTIFACT_DIR / f"correctness{suffix}.json").write_text(json.dumps(correctness_rows, indent=2) + "\n", encoding="utf-8")
    write_csv(ARTIFACT_DIR / f"memory{suffix}.csv", memory_rows)
    write_csv(ARTIFACT_DIR / f"compilation{suffix}.csv", compilation_rows)
    (ARTIFACT_DIR / f"dispatch_metadata{suffix}.json").write_text(json.dumps(dispatch_rows, indent=2) + "\n", encoding="utf-8")
    (ARTIFACT_DIR / "application_input_and_weight_metadata.json").write_text(
        json.dumps(app_metadata, indent=2) + "\n", encoding="utf-8"
    )

    source_paths = [
        Path(__file__).resolve(),
        REPO_ROOT / "fno_backends/autospectral/native_spectral.py",
        REPO_ROOT / "fno_backends/autospectral/ops.py",
        REPO_ROOT / "experiments/fno_paper_darcy/csrc/native_spectral_lowmode.cpp",
        REPO_ROOT / "experiments/fno_paper_darcy/csrc/native_spectral_lowmode_kernel.cu",
        REPO_ROOT / "experiments/fno_paper_darcy/train_fno2d_darcy_table4.py",
    ]
    environment = environment_payload(source_paths)
    (ARTIFACT_DIR / f"environment{suffix}.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")

    headline: list[dict[str, Any]] = []
    if not args.smoke:
        for config in selected_configs:
            for scope in selected_scopes:
                ours_row = next(
                    row
                    for row in aggregate_rows
                    if row["app"] == config.app
                    and row["batch"] == config.headline_batch
                    and row["scope"] == scope
                    and row["backend"] == OURS
                )
                base_row = next(
                    row
                    for row in aggregate_rows
                    if row["app"] == config.app
                    and row["batch"] == config.headline_batch
                    and row["scope"] == scope
                    and row["backend"] == BASELINE
                )
                compiled_row = (
                    next(
                        row
                        for row in aggregate_rows
                        if row["app"] == config.app
                        and row["batch"] == config.headline_batch
                        and row["scope"] == scope
                        and row["backend"] == COMPILED
                    )
                    if scope == "model"
                    else None
                )
                cuda_libs_row = next(
                    row
                    for row in aggregate_rows
                    if row["app"] == config.app
                    and row["batch"] == config.headline_batch
                    and row["scope"] == scope
                    and row["backend"] == CUDA_LIBS
                )
                headline.append(
                    {
                        "app": config.app,
                        "result_level": config.result_level,
                        "scope": scope,
                        "batch": config.headline_batch,
                        "torch_ms": base_row["median_ms"],
                        "torch_compile_ms": None if compiled_row is None else compiled_row["median_ms"],
                        "cuda_libraries_ms": cuda_libs_row["median_ms"],
                        "ours_ms": ours_row["median_ms"],
                        "ours_speedup_vs_eager": ours_row["speedup_ratio_of_medians"],
                        "ours_speedup_vs_torch_compile": (
                            None
                            if compiled_row is None
                            else compiled_row["median_ms"] / ours_row["median_ms"]
                        ),
                        "ours_speedup_vs_cuda_libraries": (
                            cuda_libs_row["median_ms"] / ours_row["median_ms"]
                        ),
                        "torch_compile_speedup_vs_eager": (
                            None
                            if compiled_row is None
                            else compiled_row["speedup_ratio_of_medians"]
                        ),
                        "paired_median_speedup": ours_row["paired_median_speedup"],
                        "torch_throughput_samples_per_s": base_row["throughput_samples_per_s"],
                        "ours_throughput_samples_per_s": ours_row["throughput_samples_per_s"],
                        "torch_peak_allocated_mib": base_row["peak_allocated_mib"],
                        "ours_peak_allocated_mib": ours_row["peak_allocated_mib"],
                        "mean_rel_l2": ours_row["mean_rel_l2_vs_baseline"],
                        "max_abs": ours_row["max_abs_vs_baseline"],
                        "meets_1_4x": ours_row["meets_1_4x"],
                    }
                )
        final = {
            "schema": "fnobridge-real-apps-final-v4",
            "protocol": "secondary symmetric CUDA Graph" if args.cuda_graph else "primary eager/no-CUDA-Graph",
            "headline": headline,
            "dataset_blockers": {
                app: metadata["input"]["dataset_blocker"]
                for app, metadata in app_metadata.items()
                if "dataset_blocker" in metadata["input"]
            },
            "all_correctness_finite": all(row["finite"] for row in correctness_rows),
            "max_mean_rel_l2": max(row["mean_rel_l2"] for row in correctness_rows),
            "max_abs": max(row["max_abs"] for row in correctness_rows),
        }
        (ARTIFACT_DIR / ("final_summary_cudagraph.json" if args.cuda_graph else "final_summary.json")).write_text(
            json.dumps(final, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(final, indent=2))
    else:
        print(json.dumps({"smoke": True, "rows": len(aggregate_rows), "correctness": correctness_rows}, indent=2))


if __name__ == "__main__":
    main()
