#!/usr/bin/env python3
"""Whole-model FNO training-step throughput on real/canonical applications.

The timed unit is one complete optimizer step:

    zero_grad -> forward -> MSE loss -> backward -> optimizer.step

Four implementations are measured with identical model mathematics, inputs,
initial weights, optimizer, and precision:

* ``torch_eager_fno``: canonical PyTorch FNO with torch.fft/einsum/autograd;
* ``torch_compile_fno``: the same canonical model compiled by TorchInductor;
* ``cuda_libraries_training``: unoptimized cuFFT/cuBLAS/cuDNN forward and
  exact backward with generic retained-mode copies and placement, exposed to
  the surrounding model through autograd;
* ``fnobridge_training``: the same vendor-backed forward and FNOBridge's exact
  separable/placement/skip-gradient backward organization.

Darcy can consume a compact NPZ containing real coefficient/solution samples.
Navier--Stokes remains a canonical model-shape workload unless a real dataset
is supplied in a future extension; that distinction is recorded in every row.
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
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.fno_paper_darcy.benchmark_vendor_library_layer_compare import (  # noqa: E402
    CudaClockConditioner,
    benchmark_cuda_callable,
)
from experiments.fno_paper_darcy.fnobridge_backward_reference import (  # noqa: E402
    DenseFNOShape,
    RegularCublasSkipWeightSeparableFFTBackwardBackend,
    RegularFusedPlacementJoinBackwardBackend,
    RegularSeparableFFTBackwardBackend,
    RegularSeparableFrontFusedPlacementJoinBackwardBackend,
    RegularSeparableInverseBackwardBackend,
    RegularSplitSkipFusedPlacementJoinBackwardBackend,
    RegularSplitSkipSeparableFFTBackwardBackend,
    VendorLibraryTrainingBackend,
    pack_top_bottom_weights,
    tensor_error,
    unpack_top_bottom_weights,
)


TORCH = "torch_eager_fno"
COMPILED = "torch_compile_fno"
VENDOR = "cuda_libraries_training"
OURS = "fnobridge_training"
BACKENDS = (TORCH, COMPILED, VENDOR, OURS)
COMPILE_OPTIONS = {
    "backend": "inductor",
    "mode": "default",
    "fullgraph": True,
    "dynamic": False,
}
OURS_BACKWARD_SPECS: dict[
    str,
    tuple[type[VendorLibraryTrainingBackend], dict[str, Any]],
] = {
    "vendor_fallback": (VendorLibraryTrainingBackend, {}),
    "fused_placement_join": (RegularFusedPlacementJoinBackwardBackend, {}),
    "separable_front_placement": (
        RegularSeparableFrontFusedPlacementJoinBackwardBackend,
        {"frontend_layout": "contig_pack_tiled"},
    ),
    "separable_inverse": (RegularSeparableInverseBackwardBackend, {}),
    "separable_fft": (
        RegularSeparableFFTBackwardBackend,
        {"frontend_layout": "contig_pack_tiled"},
    ),
    "split_skip_placement": (RegularSplitSkipFusedPlacementJoinBackwardBackend, {}),
    "split_skip_separable_fft": (
        RegularSplitSkipSeparableFFTBackwardBackend,
        {"frontend_layout": "contig_pack_tiled"},
    ),
    "cublas_skip_separable_fft": (
        RegularCublasSkipWeightSeparableFFTBackwardBackend,
        {"frontend_layout": "contig_pack_tiled"},
    ),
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
    layers: int = 4
    lifting_channels: int | None = None
    projection_channels: int = 128

    @property
    def internal_h(self) -> int:
        return self.external_h + self.padding

    @property
    def internal_w(self) -> int:
        return self.external_w + self.padding


CONFIGS = {
    "darcy_flow": AppConfig(
        app="darcy_flow",
        result_level="real Darcy samples; deterministic training initialization",
        external_h=85,
        external_w=85,
        padding=9,
        input_features=1,
        output_features=1,
        channels=32,
        modes1=12,
        modes2=12,
    ),
    "navier_stokes": AppConfig(
        app="navier_stokes",
        result_level="canonical model-shape training; deterministic synthetic input/target",
        external_h=64,
        external_w=64,
        padding=2,
        input_features=10,
        output_features=1,
        channels=20,
        modes1=12,
        modes2=12,
    ),
    "acoustic": AppConfig(
        app="acoustic",
        result_level=(
            "dense configuration adapted from Middleton et al., Acta Acustica "
            "9:20 (2025); deterministic model-shape input/target"
        ),
        external_h=64,
        external_w=64,
        padding=0,
        input_features=16,
        output_features=64,
        channels=32,
        # neuralop n_modes=(32,32) retains 16 negative + 16 non-negative
        # height modes and 32//2+1 one-sided width modes.
        modes1=16,
        modes2=17,
        lifting_channels=256,
        projection_channels=256,
    ),
}


def run_command(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        return {
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    except Exception as exc:  # pragma: no cover - environment capture only
        return {"command": command, "error": repr(exc)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def query_compute_processes() -> list[dict[str, str]]:
    result = run_command(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    rows: list[dict[str, str]] = []
    for line in result.get("stdout", "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3:
            rows.append(dict(zip(("pid", "process_name", "used_memory_mib"), parts)))
    return rows


def assert_no_foreign_gpu_processes(stage: str, audit_path: Path) -> None:
    own_pid = str(os.getpid())
    rows = query_compute_processes()
    foreign = [row for row in rows if row["pid"] != own_pid]
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {"time": time.time(), "stage": stage, "own_pid": own_pid, "rows": rows}
            )
            + "\n"
        )
    if foreign:
        raise RuntimeError(f"Foreign GPU process detected at {stage}: {foreign}")


class CanonicalSpectralBlock(nn.Module):
    """Canonical dense PyTorch FNO block with two height-frequency bands."""

    def __init__(self, channels: int, modes1: int, modes2: int, apply_gelu: bool) -> None:
        super().__init__()
        scale = 1.0 / float(channels * channels)
        self.channels = int(channels)
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        self.apply_gelu = bool(apply_gelu)
        self.weights1 = nn.Parameter(
            scale
            * torch.rand(
                channels,
                channels,
                modes1,
                modes2,
                dtype=torch.complex64,
            )
        )
        self.weights2 = nn.Parameter(
            scale
            * torch.rand(
                channels,
                channels,
                modes1,
                modes2,
                dtype=torch.complex64,
            )
        )
        self.skip = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ft = torch.fft.rfft2(x, norm="backward")
        out_ft = torch.zeros(
            x.shape[0],
            self.channels,
            x.shape[-2],
            x.shape[-1] // 2 + 1,
            device=x.device,
            dtype=torch.complex64,
        )
        out_ft[:, :, : self.modes1, : self.modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, : self.modes1, : self.modes2],
            self.weights1,
        )
        out_ft[:, :, -self.modes1 :, : self.modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, -self.modes1 :, : self.modes2],
            self.weights2,
        )
        value = torch.fft.irfft2(
            out_ft,
            s=(int(x.shape[-2]), int(x.shape[-1])),
            norm="backward",
        ) + self.skip(x)
        return F.gelu(value, approximate="none") if self.apply_gelu else value


class CanonicalFNOTrainingModel(nn.Module):
    def __init__(self, config: AppConfig, batch: int) -> None:
        super().__init__()
        self.config = config
        self.batch = int(batch)
        if config.lifting_channels is None:
            self.lift = None
            self.fc0 = nn.Linear(config.input_features + 2, config.channels)
        else:
            self.lift = nn.Linear(config.input_features + 2, config.lifting_channels)
            self.fc0 = nn.Linear(config.lifting_channels, config.channels)
        self.blocks = nn.ModuleList(
            [
                CanonicalSpectralBlock(
                    config.channels,
                    config.modes1,
                    config.modes2,
                    apply_gelu=index != config.layers - 1,
                )
                for index in range(config.layers)
            ]
        )
        self.fc1 = nn.Linear(config.channels, config.projection_channels)
        self.fc2 = nn.Linear(config.projection_channels, config.output_features)
        self.register_buffer("grid", make_grid(config, batch), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = torch.cat((x, self.grid), dim=-1)
        if self.lift is not None:
            value = F.gelu(self.lift(value), approximate="none")
        value = self.fc0(value).permute(0, 3, 1, 2)
        if self.config.padding:
            value = F.pad(value, [0, self.config.padding, 0, self.config.padding])
        value = value.contiguous()
        for block in self.blocks:
            value = block(value)
        if self.config.padding:
            value = value[..., : self.config.external_h, : self.config.external_w]
        value = value.permute(0, 2, 3, 1)
        value = F.gelu(self.fc1(value), approximate="none")
        return self.fc2(value)


class _ExplicitFNOBlockFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        skip_weight: torch.Tensor,
        bias: torch.Tensor,
        backend: VendorLibraryTrainingBackend,
    ) -> torch.Tensor:
        del packed_weight, skip_weight, bias
        ctx.backend = backend
        return backend.forward(x)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        gradients = ctx.backend.backward(grad_output.contiguous())
        return (
            gradients.input,
            gradients.packed_weight,
            gradients.skip_weight,
            gradients.bias,
            None,
        )


class CudaLibrariesTrainingBackend(VendorLibraryTrainingBackend):
    """Unoptimized CUDA-library reference with generic mode copies.

    The major numerical stages dispatch to cuFFT, cuBLAS, and cuDNN through
    PyTorch/ATen.  Retained-mode packing and inverse placement use ordinary
    tensor copies and zero filling.  This intentionally excludes FNOBridge's
    specialized gather/scatter, reuse, pruning, separable transforms, and
    fused endpoint/backward schedules.
    """

    def _pack_from_full(self, full: torch.Tensor, packed: torch.Tensor) -> None:
        shape = self.shape
        packed_view = packed.view(
            2,
            shape.modes1,
            shape.modes2,
            shape.batch_size,
            int(packed.shape[-1]),
        )
        packed_view[0].copy_(
            full[:, :, : shape.modes1, : shape.modes2].permute(2, 3, 0, 1)
        )
        packed_view[1].copy_(
            full[:, :, -shape.modes1 :, : shape.modes2].permute(2, 3, 0, 1)
        )

    def _scatter_to_full(self, packed: torch.Tensor, full: torch.Tensor) -> None:
        shape = self.shape
        channels = int(full.shape[1])
        packed_view = packed.view(
            2,
            shape.modes1,
            shape.modes2,
            shape.batch_size,
            channels,
        )
        full.zero_()
        full[:, :, : shape.modes1, : shape.modes2].copy_(
            packed_view[0].permute(2, 3, 0, 1)
        )
        full[:, :, -shape.modes1 :, : shape.modes2].copy_(
            packed_view[1].permute(2, 3, 0, 1)
        )

    def _rfft_and_pack(self, x: torch.Tensor, full: torch.Tensor, packed: torch.Tensor) -> None:
        torch.fft.rfft2(x, norm="backward", out=full)
        self._pack_from_full(full, packed)

    def _scatter_and_irfft(
        self,
        packed: torch.Tensor,
        full: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        self._scatter_to_full(packed, full)
        torch.fft.irfft2(
            full,
            s=(self.shape.height, self.shape.width),
            norm="backward",
            out=output,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected = (
            self.shape.batch_size,
            self.shape.in_channels,
            self.shape.height,
            self.shape.width,
        )
        if tuple(x.shape) != expected or x.dtype != torch.float32 or x.device != self.device:
            raise ValueError(
                f"Input must be float32 {expected} on {self.device}, got "
                f"{x.dtype} {tuple(x.shape)} on {x.device}."
            )
        if not x.is_contiguous():
            raise ValueError("Input must be contiguous for the explicit cuFFT path.")
        self.saved_x = x
        self._rfft_and_pack(x, self.full_x_fft, self.x_modes)
        torch.bmm(self.x_modes, self.packed_weight, out=self.y_modes)
        self._scatter_and_irfft(self.y_modes, self.full_y_fft, self.spectral_output)
        self._skip_forward(x)
        self.preactivation.copy_(self.spectral_output)
        self.preactivation.add_(self.skip_output)
        self.preactivation.add_(self.bias.reshape(1, -1, 1, 1))
        if self.apply_gelu:
            torch.ops.aten.gelu.out(
                self.preactivation,
                approximate="none",
                out=self.output,
            )
        else:
            self.output.copy_(self.preactivation)
        return self.output

    def _spectral_backward_front(self) -> None:
        torch.fft.rfft2(self.dpre, norm="backward", out=self.full_dpre_fft)
        self._pack_from_full(self.full_dpre_fft, self.dy_modes_raw)

    def _scatter_project_dx(self) -> None:
        self._scatter_to_full(self.dx_modes_raw, self.full_dx_fft)
        endpoint_columns = [0]
        if self.shape.width % 2 == 0 and self.shape.modes2 == self.shape.width_half:
            endpoint_columns.append(self.shape.width // 2)
        for width_index in endpoint_columns:
            column = self.full_dx_fft[..., width_index]
            torch.index_select(
                column,
                -1,
                self.negative_height_index,
                out=self.endpoint_column_workspace,
            )
            self.endpoint_column_workspace.conj_physical_()
            column.add_(self.endpoint_column_workspace).mul_(0.5)

    def _spectral_backward_tail(self) -> None:
        self._scatter_project_dx()
        torch.fft.irfft2(
            self.full_dx_fft,
            s=(self.shape.height, self.shape.width),
            norm="backward",
            out=self.dx_spectral,
        )

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata.update(
            {
                "backend": "cuda_libraries_unoptimized_reference",
                "fft_interface": "torch.fft out= dispatch to cuFFT",
                "spectral_gemm": "torch.bmm out= dispatch to cuBLAS",
                "skip_projection": "aten.cudnn_convolution.out",
                "mode_pack": "generic aten copy",
                "inverse_placement": "generic zero + aten copy",
                "fnobridge_optimizations": [],
            }
        )
        return metadata


class PackedExplicitBlock(nn.Module):
    def __init__(
        self,
        config: AppConfig,
        batch: int,
        apply_gelu: bool,
        backend_name: str,
        ours_backward_policy: str,
        device: torch.device,
    ) -> None:
        super().__init__()
        shape = DenseFNOShape(
            batch,
            config.channels,
            config.channels,
            config.internal_h,
            config.internal_w,
            config.modes1,
            config.modes2,
        )
        scale = 1.0 / float(config.channels * config.channels)
        self.packed_weight = nn.Parameter(
            scale
            * torch.rand(
                shape.packed_modes,
                config.channels,
                config.channels,
                dtype=torch.complex64,
                device=device,
            )
        )
        self.skip_weight = nn.Parameter(
            torch.empty(
                config.channels,
                config.channels,
                1,
                1,
                dtype=torch.float32,
                device=device,
            )
        )
        self.bias = nn.Parameter(torch.empty(config.channels, device=device))
        nn.init.kaiming_uniform_(self.skip_weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(config.channels)
        nn.init.uniform_(self.bias, -bound, bound)
        if backend_name == VENDOR:
            backend_class = CudaLibrariesTrainingBackend
            backend_extra_kwargs: dict[str, Any] = {}
        elif backend_name == OURS:
            backend_class, backend_extra_kwargs = OURS_BACKWARD_SPECS[
                ours_backward_policy
            ]
        else:
            raise ValueError(f"Unsupported explicit backend: {backend_name}")
        kwargs: dict[str, Any] = {
            "shape": shape,
            "packed_weight": self.packed_weight,
            "skip_weight": self.skip_weight,
            "bias": self.bias,
            "apply_gelu": apply_gelu,
        }
        kwargs.update(backend_extra_kwargs)
        self.runtime = backend_class(**kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _ExplicitFNOBlockFunction.apply(
            x,
            self.packed_weight,
            self.skip_weight,
            self.bias,
            self.runtime,
        )


class PackedExplicitFNOTrainingModel(nn.Module):
    def __init__(
        self,
        config: AppConfig,
        batch: int,
        backend_name: str,
        ours_backward_policy: str,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.config = config
        self.batch = int(batch)
        self.backend_name = backend_name
        if config.lifting_channels is None:
            self.lift = None
            self.fc0 = nn.Linear(config.input_features + 2, config.channels, device=device)
        else:
            self.lift = nn.Linear(
                config.input_features + 2,
                config.lifting_channels,
                device=device,
            )
            self.fc0 = nn.Linear(config.lifting_channels, config.channels, device=device)
        self.blocks = nn.ModuleList(
            [
                PackedExplicitBlock(
                    config,
                    batch,
                    apply_gelu=index != config.layers - 1,
                    backend_name=backend_name,
                    ours_backward_policy=ours_backward_policy,
                    device=device,
                )
                for index in range(config.layers)
            ]
        )
        self.fc1 = nn.Linear(config.channels, config.projection_channels, device=device)
        self.fc2 = nn.Linear(config.projection_channels, config.output_features, device=device)
        self.register_buffer("grid", make_grid(config, batch, device=device), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = torch.cat((x, self.grid), dim=-1)
        if self.lift is not None:
            value = F.gelu(self.lift(value), approximate="none")
        value = self.fc0(value).permute(0, 3, 1, 2)
        if self.config.padding:
            value = F.pad(value, [0, self.config.padding, 0, self.config.padding])
        value = value.contiguous()
        for block in self.blocks:
            value = block(value)
        if self.config.padding:
            value = value[..., : self.config.external_h, : self.config.external_w]
        value = value.permute(0, 2, 3, 1)
        value = F.gelu(self.fc1(value), approximate="none")
        return self.fc2(value)

    def backend_metadata(self) -> list[dict[str, Any]]:
        return [block.runtime.metadata() for block in self.blocks]


def make_grid(
    config: AppConfig,
    batch: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    gx = torch.linspace(0, 1, config.external_h, device=device, dtype=torch.float32)
    gx = gx.reshape(1, config.external_h, 1, 1).expand(
        batch, config.external_h, config.external_w, 1
    )
    gy = torch.linspace(0, 1, config.external_w, device=device, dtype=torch.float32)
    gy = gy.reshape(1, 1, config.external_w, 1).expand(
        batch, config.external_h, config.external_w, 1
    )
    return torch.cat((gx, gy), dim=-1).contiguous()


def canonical_state(config: AppConfig, seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    model = CanonicalFNOTrainingModel(config, batch=1)
    state = {
        key: tensor.detach().cpu().clone()
        for key, tensor in model.state_dict().items()
        if key != "grid"
    }
    del model
    return state


def load_canonical_state_into_packed(
    model: PackedExplicitFNOTrainingModel,
    state: dict[str, torch.Tensor],
) -> None:
    with torch.no_grad():
        linear_names = ["fc0.weight", "fc0.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
        if model.lift is not None:
            linear_names = ["lift.weight", "lift.bias"] + linear_names
        for name in linear_names:
            module_name, parameter_name = name.split(".")
            getattr(getattr(model, module_name), parameter_name).copy_(state[name])
        for index, block in enumerate(model.blocks):
            block.packed_weight.copy_(
                pack_top_bottom_weights(
                    state[f"blocks.{index}.weights1"],
                    state[f"blocks.{index}.weights2"],
                )
            )
            block.skip_weight.copy_(state[f"blocks.{index}.skip.weight"])
            block.bias.copy_(state[f"blocks.{index}.skip.bias"])


def build_model(
    backend: str,
    config: AppConfig,
    batch: int,
    state: dict[str, torch.Tensor],
    device: torch.device,
    ours_backward_policy: str,
) -> nn.Module:
    if backend in (TORCH, COMPILED):
        model = CanonicalFNOTrainingModel(config, batch).to(device)
        model.load_state_dict(state, strict=True)
        model.train()
        if backend == COMPILED:
            return torch.compile(model, **COMPILE_OPTIONS)
        return model
    model = PackedExplicitFNOTrainingModel(
        config,
        batch,
        backend,
        ours_backward_policy,
        device,
    )
    load_canonical_state_into_packed(model, state)
    return model.train()


def logical_tensors(model: nn.Module) -> dict[str, torch.Tensor]:
    model = getattr(model, "_orig_mod", model)
    result: dict[str, torch.Tensor] = {}
    linear_names = ["fc0.weight", "fc0.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
    if getattr(model, "lift", None) is not None:
        linear_names = ["lift.weight", "lift.bias"] + linear_names
    for name in linear_names:
        module_name, parameter_name = name.split(".")
        result[name] = getattr(getattr(model, module_name), parameter_name)
    if isinstance(model, CanonicalFNOTrainingModel):
        for index, block in enumerate(model.blocks):
            result[f"blocks.{index}.weights1"] = block.weights1
            result[f"blocks.{index}.weights2"] = block.weights2
            result[f"blocks.{index}.skip.weight"] = block.skip.weight
            result[f"blocks.{index}.skip.bias"] = block.skip.bias
    elif isinstance(model, PackedExplicitFNOTrainingModel):
        for index, block in enumerate(model.blocks):
            top, bottom = unpack_top_bottom_weights(block.packed_weight, block.runtime.shape)
            result[f"blocks.{index}.weights1"] = top
            result[f"blocks.{index}.weights2"] = bottom
            result[f"blocks.{index}.skip.weight"] = block.skip_weight
            result[f"blocks.{index}.skip.bias"] = block.bias
    else:  # pragma: no cover - defensive
        raise TypeError(type(model))
    return result


def logical_gradients(model: nn.Module) -> dict[str, torch.Tensor]:
    model = getattr(model, "_orig_mod", model)
    result: dict[str, torch.Tensor] = {}
    linear_names = ["fc0.weight", "fc0.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
    if getattr(model, "lift", None) is not None:
        linear_names = ["lift.weight", "lift.bias"] + linear_names
    for name in linear_names:
        module_name, parameter_name = name.split(".")
        grad = getattr(getattr(model, module_name), parameter_name).grad
        if grad is None:
            raise RuntimeError(f"Missing gradient for {name}")
        result[name] = grad
    if isinstance(model, CanonicalFNOTrainingModel):
        for index, block in enumerate(model.blocks):
            entries = {
                f"blocks.{index}.weights1": block.weights1.grad,
                f"blocks.{index}.weights2": block.weights2.grad,
                f"blocks.{index}.skip.weight": block.skip.weight.grad,
                f"blocks.{index}.skip.bias": block.skip.bias.grad,
            }
            if any(value is None for value in entries.values()):
                raise RuntimeError(f"Missing canonical block gradient at layer {index}")
            result.update(entries)  # type: ignore[arg-type]
    elif isinstance(model, PackedExplicitFNOTrainingModel):
        for index, block in enumerate(model.blocks):
            if block.packed_weight.grad is None or block.skip_weight.grad is None or block.bias.grad is None:
                raise RuntimeError(f"Missing explicit block gradient at layer {index}")
            top, bottom = unpack_top_bottom_weights(
                block.packed_weight.grad,
                block.runtime.shape,
            )
            result[f"blocks.{index}.weights1"] = top
            result[f"blocks.{index}.weights2"] = bottom
            result[f"blocks.{index}.skip.weight"] = block.skip_weight.grad
            result[f"blocks.{index}.skip.bias"] = block.bias.grad
    else:  # pragma: no cover - defensive
        raise TypeError(type(model))
    return result


def clone_payload(payload: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in payload.items()}


def compare_payloads(
    reference: dict[str, torch.Tensor],
    candidate: dict[str, torch.Tensor],
) -> dict[str, Any]:
    rows: dict[str, dict[str, float]] = {}
    for name in reference:
        rows[name] = tensor_error(reference[name], candidate[name])
    return {
        "tensors": rows,
        "max_rel_l2": max(row["rel_l2"] for row in rows.values()),
        "max_abs": max(row["max_abs"] for row in rows.values()),
    }


def make_optimizer(model: nn.Module, learning_rate: float) -> torch.optim.Optimizer:
    return torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        foreach=False,
        fused=False,
    )


def complete_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    output = model(x)
    loss = F.mse_loss(output, target, reduction="mean")
    loss.backward()
    optimizer.step()
    return loss.detach()


def correctness_run(
    backend: str,
    config: AppConfig,
    batch: int,
    state: dict[str, torch.Tensor],
    x: torch.Tensor,
    target: torch.Tensor,
    learning_rate: float,
    device: torch.device,
    ours_backward_policy: str,
) -> dict[str, Any]:
    model = build_model(
        backend,
        config,
        batch,
        state,
        device,
        ours_backward_policy,
    )
    optimizer = make_optimizer(model, learning_rate)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    first_step_start = time.perf_counter()
    output = model(x)
    loss = F.mse_loss(output, target, reduction="mean")
    loss.backward()
    gradients = clone_payload(logical_gradients(model))
    optimizer.step()
    parameters = clone_payload(logical_tensors(model))
    torch.cuda.synchronize(device)
    first_step_wall_s = time.perf_counter() - first_step_start
    original_model = getattr(model, "_orig_mod", model)
    result = {
        "backend": backend,
        "output": output.detach().cpu().clone(),
        "loss": float(loss.detach().item()),
        "gradients": gradients,
        "parameters_after_step": parameters,
        "first_step_wall_s": first_step_wall_s,
        "metadata": (
            original_model.backend_metadata()
            if isinstance(original_model, PackedExplicitFNOTrainingModel)
            else {
                "backend": backend,
                "autograd": True,
                "torch_compile": COMPILE_OPTIONS if backend == COMPILED else None,
                "optimizer_compiled": False,
            }
        ),
    }
    del output, loss, optimizer, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    return result


def measure_memory(
    backend: str,
    config: AppConfig,
    batch: int,
    state: dict[str, torch.Tensor],
    x: torch.Tensor,
    target: torch.Tensor,
    learning_rate: float,
    device: torch.device,
    ours_backward_policy: str,
) -> dict[str, Any]:
    model = build_model(
        backend,
        config,
        batch,
        state,
        device,
        ours_backward_policy,
    )
    optimizer = make_optimizer(model, learning_rate)
    for _ in range(2):
        complete_step(model, optimizer, x, target)
    torch.cuda.synchronize(device)
    allocated_before = int(torch.cuda.memory_allocated(device))
    reserved_before = int(torch.cuda.memory_reserved(device))
    torch.cuda.reset_peak_memory_stats(device)
    complete_step(model, optimizer, x, target)
    torch.cuda.synchronize(device)
    row = {
        "backend": backend,
        "allocated_before_bytes": allocated_before,
        "reserved_before_bytes": reserved_before,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "step_incremental_peak_bytes": int(
            torch.cuda.max_memory_allocated(device) - allocated_before
        ),
    }
    del optimizer, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    return row


def load_inputs(
    config: AppConfig,
    max_batch: int,
    darcy_data: Path | None,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    if config.app == "darcy_flow" and darcy_data is not None:
        with np.load(darcy_data) as payload:
            x_np = np.asarray(payload["x"], dtype=np.float32)
            y_np = np.asarray(payload["y"], dtype=np.float32)
            provenance = {
                key: str(payload[key].item())
                for key in ("source_mat_sha256", "checkpoint_sha256", "normalization")
                if key in payload
            }
        if x_np.shape[0] < max_batch or y_np.shape[0] < max_batch:
            raise ValueError(
                f"Darcy data contains {x_np.shape[0]} samples, need {max_batch}."
            )
        x = torch.from_numpy(x_np[:max_batch])
        y = torch.from_numpy(y_np[:max_batch])
        if x.ndim == 3:
            x = x.unsqueeze(-1)
        if y.ndim == 3:
            y = y.unsqueeze(-1)
        expected_x = (
            max_batch,
            config.external_h,
            config.external_w,
            config.input_features,
        )
        expected_y = (
            max_batch,
            config.external_h,
            config.external_w,
            config.output_features,
        )
        if tuple(x.shape) != expected_x or tuple(y.shape) != expected_y:
            raise ValueError(
                f"Darcy NPZ shapes {tuple(x.shape)}, {tuple(y.shape)} != {expected_x}, {expected_y}."
            )
        return x.contiguous(), y.contiguous(), {
            "source": "official Darcy coefficient/solution samples",
            "path": str(darcy_data),
            "sha256": sha256(darcy_data),
            "sample_count": max_batch,
            "provenance": provenance,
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
    y = torch.randn(
        max_batch,
        config.external_h,
        config.external_w,
        config.output_features,
        generator=generator,
        dtype=torch.float32,
    )
    return x, y, {
        "source": "deterministic synthetic model-shape input/target",
        "seed": seed,
        "real_dataset": False,
    }


def quantile(values: Iterable[float], q: float) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    return float(np.quantile(array, q))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def environment_payload(source_path: Path, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "timestamp_unix": time.time(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_executable": os.sys.executable,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": torch.cuda.get_device_capability(0),
        "nvidia_smi": run_command(["nvidia-smi"]),
        "nvcc": run_command(["nvcc", "--version"]),
        "source_sha256": sha256(source_path),
        "backward_source_sha256": sha256(
            REPO_ROOT / "experiments/fno_paper_darcy/fnobridge_backward_reference.py"
        ),
        "arguments": vars(args) | {
            "out_dir": str(args.out_dir),
            "darcy_data": None if args.darcy_data is None else str(args.darcy_data),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--darcy-data", type=Path)
    parser.add_argument("--apps", default="darcy_flow,navier_stokes")
    parser.add_argument("--batches", default="1,4,20")
    parser.add_argument("--backends", default=",".join(BACKENDS))
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--target-ms", type=float, default=50.0)
    parser.add_argument("--min-repeats", type=int, default=3)
    parser.add_argument("--max-repeats", type=int, default=30)
    parser.add_argument("--conditioning-ms", type=float, default=25.0)
    parser.add_argument("--clock-conditioning-ms", type=float, default=75.0)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument(
        "--ours-backward-policy",
        choices=tuple(OURS_BACKWARD_SPECS),
        default="cublas_skip_separable_fft",
    )
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.apps = tuple(item for item in args.apps.split(",") if item)
    args.batches = tuple(int(item) for item in args.batches.split(",") if item)
    args.backends = tuple(item for item in args.backends.split(",") if item)
    unknown_apps = set(args.apps) - set(CONFIGS)
    unknown_backends = set(args.backends) - set(BACKENDS)
    if unknown_apps:
        parser.error(f"Unknown apps: {sorted(unknown_apps)}")
    if unknown_backends:
        parser.error(f"Unknown backends: {sorted(unknown_backends)}")
    if any(backend not in args.backends for backend in BACKENDS):
        parser.error("Formal protocol requires all four backends.")
    if args.smoke:
        args.batches = (1,)
        args.replicates = 1
        args.runs = 2
        args.warmup = 1
        args.target_ms = 5.0
        args.min_repeats = 1
        args.max_repeats = 2
        args.conditioning_ms = 0.0
        args.clock_conditioning_ms = 10.0
    return args


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.out_dir / "gpu_process_audit.jsonl"
    assert_no_foreign_gpu_processes("before_cuda_context", audit_path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    clock = CudaClockConditioner(device, args.clock_conditioning_ms)

    protocol = {
        "schema": "fnobridge-whole-model-training-v3",
        "timed_unit": "zero_grad(set_to_none=True) -> forward -> mean MSE -> backward -> Adam.step",
        "data_resident_on_gpu": True,
        "dataloader_and_host_io_excluded": True,
        "dtype": "strict FP32 activations/real weights and complex64 spectral weights",
        "tf32": False,
        "optimizer": "Adam(foreach=False,fused=False)",
        "torch_compile": COMPILE_OPTIONS,
        "cuda_libraries_reference": (
            "cuFFT/cuBLAS/cuDNN major primitives with generic ATen mode copies, "
            "zero-filled placement, and unfused endpoint/backward organization; "
            "no FNOBridge reuse, pruning, separable transforms, specialized "
            "gather/scatter, or fusion"
        ),
        "dynamo_cache_reset_per_app_batch": True,
        "compiled_scope": "canonical model forward/backward; optimizer remains eager",
        "ours_backward_policy": args.ours_backward_policy,
        "learning_rate": args.learning_rate,
        "gradient_accumulation": False,
        "backends": list(args.backends),
        "batches": list(args.batches),
        "replicate_backend_order": "cyclic rotation",
        "timing": "CUDA events over steady-state complete steps; compilation is excluded and recorded separately",
        "speedup_denominators": [TORCH, COMPILED, VENDOR],
        "clock_conditioner": clock.metadata(),
    }
    (args.out_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "environment.json").write_text(
        json.dumps(environment_payload(Path(__file__), args), indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    replicate_rows: list[dict[str, Any]] = []
    correctness_rows: list[dict[str, Any]] = []
    correctness_detail: dict[str, Any] = {}
    memory_rows: list[dict[str, Any]] = []
    data_metadata: dict[str, Any] = {}

    for app_index, app in enumerate(args.apps):
        config = CONFIGS[app]
        state = canonical_state(config, args.seed + 10000 * app_index)
        inputs_cpu, targets_cpu, input_meta = load_inputs(
            config,
            max(args.batches),
            args.darcy_data,
            args.seed + 20000 * app_index,
        )
        data_metadata[app] = input_meta
        for batch in args.batches:
            assert_no_foreign_gpu_processes(f"before_{app}_b{batch}", audit_path)
            torch._dynamo.reset()
            x = inputs_cpu[:batch].to(device).contiguous()
            target = targets_cpu[:batch].to(device).contiguous()

            backend_correctness: dict[str, dict[str, Any]] = {}
            for backend in args.backends:
                backend_correctness[backend] = correctness_run(
                    backend,
                    config,
                    batch,
                    state,
                    x,
                    target,
                    args.learning_rate,
                    device,
                    args.ours_backward_policy,
                )
            reference = backend_correctness[TORCH]
            key = f"{app}_b{batch}"
            correctness_detail[key] = {}
            for backend in (candidate for candidate in args.backends if candidate != TORCH):
                candidate = backend_correctness[backend]
                output_error = tensor_error(reference["output"], candidate["output"])
                gradient_error = compare_payloads(
                    reference["gradients"], candidate["gradients"]
                )
                parameter_error = compare_payloads(
                    reference["parameters_after_step"], candidate["parameters_after_step"]
                )
                loss_abs = abs(float(reference["loss"]) - float(candidate["loss"]))
                row = {
                    "app": app,
                    "result_level": config.result_level,
                    "batch": batch,
                    "backend": backend,
                    "reference_backend": TORCH,
                    "reference_loss": reference["loss"],
                    "candidate_loss": candidate["loss"],
                    "first_step_wall_s": candidate["first_step_wall_s"],
                    "loss_abs_error": loss_abs,
                    "output_rel_l2": output_error["rel_l2"],
                    "output_max_abs": output_error["max_abs"],
                    "gradient_max_rel_l2": gradient_error["max_rel_l2"],
                    "gradient_max_abs": gradient_error["max_abs"],
                    "post_step_parameter_max_rel_l2": parameter_error["max_rel_l2"],
                    "post_step_parameter_max_abs": parameter_error["max_abs"],
                    "finite": bool(
                        math.isfinite(float(candidate["loss"]))
                        and all(torch.isfinite(value).all() for value in candidate["gradients"].values())
                    ),
                }
                correctness_rows.append(row)
                correctness_detail[key][backend] = {
                    "summary": row,
                    "output": output_error,
                    "gradients": gradient_error,
                    "parameters_after_step": parameter_error,
                    "metadata": candidate["metadata"],
                }
            del backend_correctness

            for backend in args.backends:
                memory_rows.append(
                    {
                        "app": app,
                        "result_level": config.result_level,
                        "batch": batch,
                        **measure_memory(
                            backend,
                            config,
                            batch,
                            state,
                            x,
                            target,
                            args.learning_rate,
                            device,
                            args.ours_backward_policy,
                        ),
                    }
                )

            for replicate in range(args.replicates):
                offset = replicate % len(args.backends)
                order = args.backends[offset:] + args.backends[:offset]
                for backend in order:
                    assert_no_foreign_gpu_processes(
                        f"timing_{app}_b{batch}_r{replicate}_{backend}", audit_path
                    )
                    model = build_model(
                        backend,
                        config,
                        batch,
                        state,
                        device,
                        args.ours_backward_policy,
                    )
                    optimizer = make_optimizer(model, args.learning_rate)

                    def step() -> torch.Tensor:
                        return complete_step(model, optimizer, x, target)

                    timing = benchmark_cuda_callable(
                        step,
                        warmup=args.warmup,
                        runs=args.runs,
                        target_ms=args.target_ms,
                        min_repeats=args.min_repeats,
                        max_repeats=args.max_repeats,
                        conditioning_ms=args.conditioning_ms,
                        clock_conditioner=clock,
                        steady_warmup_runs=1,
                    )
                    replicate_rows.append(
                        {
                            "app": app,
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
                            "backend": backend,
                            "replicate": replicate,
                            "backend_order": ";".join(order),
                            "median_step_ms": timing["median_ms"],
                            "mean_step_ms": timing["mean_ms"],
                            "p10_step_ms": timing["p10_ms"],
                            "p90_step_ms": timing["p90_ms"],
                            "min_step_ms": timing["min_ms"],
                            "max_step_ms": timing["max_ms"],
                            "cv_pct": timing["cv_pct"],
                            "median_wall_ms": timing["median_wall_ms"],
                            "samples_per_second": 1000.0 * batch / timing["median_ms"],
                            "repeats": int(timing["repeats"]),
                        }
                    )
                    print(
                        f"{app} B={batch} r={replicate} {backend}: "
                        f"{timing['median_ms']:.4f} ms, "
                        f"{1000.0 * batch / timing['median_ms']:.2f} samples/s",
                        flush=True,
                    )
                    del optimizer, model
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize(device)
                write_csv(args.out_dir / "replicate_results.partial.csv", replicate_rows)

            del x, target
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

    aggregate_rows: list[dict[str, Any]] = []
    for app in args.apps:
        config = CONFIGS[app]
        for batch in args.batches:
            stats_by_backend: dict[str, dict[str, float]] = {}
            for backend in args.backends:
                selected = [
                    row
                    for row in replicate_rows
                    if row["app"] == app
                    and row["batch"] == batch
                    and row["backend"] == backend
                ]
                medians = [float(row["median_step_ms"]) for row in selected]
                stats_by_backend[backend] = {
                    "median_ms": statistics.median(medians),
                    "mean_ms": statistics.fmean(medians),
                    "p10_ms": quantile(medians, 0.10),
                    "p90_ms": quantile(medians, 0.90),
                    "min_ms": min(medians),
                    "max_ms": max(medians),
                    "cv_pct": 100.0
                    * (statistics.pstdev(medians) if len(medians) > 1 else 0.0)
                    / max(statistics.fmean(medians), 1.0e-30),
                }
            torch_ms = stats_by_backend[TORCH]["median_ms"]
            compiled_ms = stats_by_backend[COMPILED]["median_ms"]
            vendor_ms = stats_by_backend[VENDOR]["median_ms"]
            for backend in args.backends:
                stats = stats_by_backend[backend]
                paired_vs_torch = []
                paired_vs_vendor = []
                for replicate in range(args.replicates):
                    current = next(
                        row
                        for row in replicate_rows
                        if row["app"] == app
                        and row["batch"] == batch
                        and row["backend"] == backend
                        and row["replicate"] == replicate
                    )
                    torch_row = next(
                        row
                        for row in replicate_rows
                        if row["app"] == app
                        and row["batch"] == batch
                        and row["backend"] == TORCH
                        and row["replicate"] == replicate
                    )
                    vendor_row = next(
                        row
                        for row in replicate_rows
                        if row["app"] == app
                        and row["batch"] == batch
                        and row["backend"] == VENDOR
                        and row["replicate"] == replicate
                    )
                    paired_vs_torch.append(
                        float(torch_row["median_step_ms"])
                        / float(current["median_step_ms"])
                    )
                    paired_vs_vendor.append(
                        float(vendor_row["median_step_ms"])
                        / float(current["median_step_ms"])
                    )
                memory = next(
                    row
                    for row in memory_rows
                    if row["app"] == app
                    and row["batch"] == batch
                    and row["backend"] == backend
                )
                aggregate_rows.append(
                    {
                        "app": app,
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
                        "backend": backend,
                        "median_step_ms": stats["median_ms"],
                        "mean_step_ms": stats["mean_ms"],
                        "p10_step_ms": stats["p10_ms"],
                        "p90_step_ms": stats["p90_ms"],
                        "min_step_ms": stats["min_ms"],
                        "max_step_ms": stats["max_ms"],
                        "replicate_cv_pct": stats["cv_pct"],
                        "samples_per_second": 1000.0 * batch / stats["median_ms"],
                        "speedup_vs_torch": torch_ms / stats["median_ms"],
                        "speedup_vs_torch_compile": compiled_ms / stats["median_ms"],
                        "speedup_vs_vendor": vendor_ms / stats["median_ms"],
                        "paired_median_speedup_vs_torch": statistics.median(paired_vs_torch),
                        "paired_median_speedup_vs_vendor": statistics.median(paired_vs_vendor),
                        "peak_allocated_mib": memory["peak_allocated_bytes"] / (1024.0**2),
                        "peak_reserved_mib": memory["peak_reserved_bytes"] / (1024.0**2),
                    }
                )

    write_csv(args.out_dir / "replicate_results.csv", replicate_rows)
    write_csv(args.out_dir / "summary.csv", aggregate_rows)
    write_csv(args.out_dir / "correctness.csv", correctness_rows)
    write_csv(args.out_dir / "memory.csv", memory_rows)
    (args.out_dir / "correctness_detail.json").write_text(
        json.dumps(correctness_detail, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "data_metadata.json").write_text(
        json.dumps(data_metadata, indent=2) + "\n", encoding="utf-8"
    )
    final = {
        "protocol": protocol,
        "summary": aggregate_rows,
        "correctness": correctness_rows,
        "memory": memory_rows,
        "data": data_metadata,
    }
    (args.out_dir / "results.json").write_text(
        json.dumps(final, indent=2) + "\n", encoding="utf-8"
    )

    ours_rows = [row for row in aggregate_rows if row["backend"] == OURS]
    print("\nFNOBridge whole-model training summary", flush=True)
    for row in ours_rows:
        print(
            f"{row['app']} B={row['batch']}: {row['samples_per_second']:.2f} samples/s, "
            f"{row['speedup_vs_torch']:.4f}x vs torch, "
            f"{row['speedup_vs_torch_compile']:.4f}x vs torch.compile, "
            f"{row['speedup_vs_vendor']:.4f}x vs vendor",
            flush=True,
        )


if __name__ == "__main__":
    main()
