from __future__ import annotations

import gc
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F

from .candidate_generator import make_planner_rule_spec
from .autotuner import AutoSpectralAutoTuner, AutoTuneConfig, AutoTuneDecision
from .template_autotuner import TemplateAutoTuneDecision
from .fused_block import HybridSpectralBlockRunner
from .cufft import load_cufft_low_mode_extension
from .device_caps import DeviceCaps, detect_device_caps
from .native_spectral import (
    ExperimentalInverseDataflowV1Op,
    ExperimentalSeparableFFTLibrarySkipOp,
    NativeHighKSpectralLibrarySkipOp,
    NativeSpectralConv2dOp,
)
from .ops import DFTBasis2D, pack_spectral_weights
from .planner import AutoSpectralPlanner, PlannerResult
from .profile_db import ProfileDB, SpectralOpSpec, load_profile_db
from .planner_rules import PlannerRuleSet, classify_memory_budget
from .selector import (
    DirectBmmLayoutGatherSelectorConfig,
    InverseSelectorConfig,
    SelectionResult,
    SelectorConfig,
    select_backend,
)
from .wisdom_cache import WisdomCache, load_wisdom_cache, make_empty_wisdom_cache, save_wisdom_cache


def _normalize_fft_size_override(fft_size_override: int | tuple[int, int] | list[int] | None) -> tuple[int, int] | None:
    if fft_size_override is None:
        return None
    if isinstance(fft_size_override, int):
        if fft_size_override <= 0:
            raise ValueError(f"fft_size_override must be positive, got {fft_size_override}.")
        return (fft_size_override, fft_size_override)
    if isinstance(fft_size_override, (tuple, list)) and len(fft_size_override) == 2:
        fft_h = int(fft_size_override[0])
        fft_w = int(fft_size_override[1])
        if fft_h <= 0 or fft_w <= 0:
            raise ValueError(f"fft_size_override entries must be positive, got {(fft_h, fft_w)}.")
        return (fft_h, fft_w)
    raise TypeError(f"Unsupported fft_size_override: {fft_size_override!r}")


def _resolve_fft_size(
    input_h: int,
    input_w: int,
    model_padding: int,
    fft_size_override: tuple[int, int] | None,
) -> tuple[int, int]:
    native_h = input_h + model_padding
    native_w = input_w + model_padding
    if fft_size_override is None:
        return (native_h, native_w)
    fft_h, fft_w = fft_size_override
    if fft_h < native_h or fft_w < native_w:
        raise ValueError(
            f"fft_size_override={(fft_h, fft_w)} must be >= native padded size {(native_h, native_w)}."
        )
    return (fft_h, fft_w)


def _maybe_pad_to_fft_size(x: torch.Tensor, fft_h: int, fft_w: int) -> torch.Tensor:
    pad_h = fft_h - int(x.shape[-2])
    pad_w = fft_w - int(x.shape[-1])
    if pad_h < 0 or pad_w < 0:
        raise ValueError(
            f"Target fft size {(fft_h, fft_w)} is smaller than current tensor shape {tuple(x.shape[-2:])}."
        )
    if pad_h == 0 and pad_w == 0:
        return x
    return F.pad(x, [0, pad_w, 0, pad_h])


def _dtype_tag(dtype: torch.dtype) -> str:
    if dtype == torch.float32:
        return "fp32"
    if dtype == torch.float64:
        return "fp64"
    if dtype == torch.float16:
        return "fp16"
    if dtype == torch.bfloat16:
        return "bf16"
    return str(dtype).replace("torch.", "")


def _device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return str(torch.cuda.get_device_name(device))
    return device.type


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _is_fft_friendly_size(value: int, *, radices: tuple[int, ...] = (2, 3, 5)) -> bool:
    if value <= 0:
        return False
    remaining = int(value)
    for radix in radices:
        while remaining % int(radix) == 0:
            remaining //= int(radix)
    return remaining == 1


def _next_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (int(value) - 1).bit_length()


def _next_fft_friendly_size(value: int, *, radices: tuple[int, ...] = (2, 3, 5)) -> int:
    candidate = max(1, int(value))
    while not _is_fft_friendly_size(candidate, radices=radices):
        candidate += 1
    return candidate


EXACT_MAINLINE_SELECTOR_RULE = "exact_mainline_only"
PRIME_PADDED_EXEC_SELECTOR_RULE = "prime_padded_exec_v0"
EXACT_MAINLINE_SUPPORT_ENVELOPE = "exact_mainline"
PRIME_PADDED_EXEC_SUPPORT_ENVELOPE = "prime_non_fft_friendly_inflation_safe"


@dataclass(frozen=True)
class ExecutionShapeDecision:
    logical_padded_height: int
    logical_padded_width: int
    execution_padded_height: int
    execution_padded_width: int
    exact_mode: bool
    policy: str
    target: str
    applied: bool
    reason: str
    selector_rule: str
    support_envelope: str

    @property
    def execution_mode(self) -> str:
        return "exact" if self.exact_mode else "padded_exec"

    @property
    def inflation_ratio_h(self) -> float:
        return float(self.execution_padded_height) / max(float(self.logical_padded_height), 1.0)

    @property
    def inflation_ratio_w(self) -> float:
        return float(self.execution_padded_width) / max(float(self.logical_padded_width), 1.0)

    @property
    def inflation_ratio_max(self) -> float:
        return max(self.inflation_ratio_h, self.inflation_ratio_w)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "execution_mode": self.execution_mode,
            "policy": self.policy,
            "target": self.target,
            "applied": bool(self.applied),
            "reason": self.reason,
            "selector_rule": self.selector_rule,
            "support_envelope": self.support_envelope,
            "logical_fft_size": [int(self.logical_padded_height), int(self.logical_padded_width)],
            "execution_fft_size": [int(self.execution_padded_height), int(self.execution_padded_width)],
            "inflation_ratio_h": float(self.inflation_ratio_h),
            "inflation_ratio_w": float(self.inflation_ratio_w),
            "inflation_ratio_max": float(self.inflation_ratio_max),
        }


@dataclass
class BackendPlan:
    backend: str
    implementation: str
    exact: bool = True
    profile_key: str | None = None
    selection_mode: str | None = None
    runtime_state: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SpectralModelBackend(Protocol):
    name: str
    implementation: str

    def supports(self, model: nn.Module, spec: SpectralOpSpec) -> bool:
        ...

    def prepare(self, model: nn.Module, spec: SpectralOpSpec) -> BackendPlan:
        ...

    def run(self, model: nn.Module, x: torch.Tensor, plan: BackendPlan) -> torch.Tensor:
        ...


class BackendRegistry:
    def __init__(self, backends: list[SpectralModelBackend]):
        self._by_name = {backend.name: backend for backend in backends}

    def names(self) -> tuple[str, ...]:
        return tuple(self._by_name.keys())

    def get(self, name: str) -> SpectralModelBackend | None:
        return self._by_name.get(name)


class FullFFTModelBackend:
    name = "full_fft"
    implementation = "torch_fft_model_forward"

    def supports(self, model: nn.Module, spec: SpectralOpSpec) -> bool:
        return True

    def prepare(self, model: nn.Module, spec: SpectralOpSpec) -> BackendPlan:
        device = next(model.parameters()).device
        grid_shape = torch.Size((spec.batch_size, spec.height, spec.width, 1))
        grid = model.get_grid(grid_shape, device)
        return BackendPlan(
            backend=self.name,
            implementation=self.implementation,
            runtime_state={"grid": grid, "fft_size": (spec.padded_height, spec.padded_width)},
            metadata={"workload": spec.workload, "scope": spec.scope},
        )

    def run(self, model: nn.Module, x: torch.Tensor, plan: BackendPlan) -> torch.Tensor:
        orig_h = int(x.shape[1])
        orig_w = int(x.shape[2])
        grid = plan.runtime_state["grid"]
        fft_h, fft_w = plan.runtime_state["fft_size"]
        if grid.shape[0] != x.shape[0]:
            grid = model.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = model.fc0(x)
        x = x.permute(0, 3, 1, 2)
        x = F.pad(x, [0, model.padding, 0, model.padding])
        x = _maybe_pad_to_fft_size(x, fft_h, fft_w)

        for layer_idx, (spectral, skip) in enumerate(zip(model.convs, model.ws)):
            x = spectral(x) + skip(x)
            if layer_idx != model.layers - 1:
                x = F.gelu(x)

        x = x[..., :orig_h, :orig_w]
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(model.fc1(x))
        x = model.fc2(x)
        return x.squeeze(-1)


class _BasePackedLowModeBackend:
    _basis_cache: dict[tuple[Any, ...], DFTBasis2D]

    def __init__(
        self,
        spectral_mul_impl: str = "bmm_complex",
        spectral_mode_layout: str = "bmm_batched",
        inverse_backend_policy: str = "auto",
        inverse_selector_config: InverseSelectorConfig | None = None,
        overlap_skip: bool = False,
        fuse_skip_in_idft_epilogue: bool = False,
        fuse_skip_conv_in_idft_epilogue: bool = False,
        direct_idft_skip_conv_epilogue: bool = False,
        direct_bmm_layout_gather: bool | str = False,
        direct_bmm_selector_config: DirectBmmLayoutGatherSelectorConfig | None = None,
    ) -> None:
        self._basis_cache = {}
        self.spectral_mul_impl = spectral_mul_impl
        self.spectral_mode_layout = spectral_mode_layout
        self.inverse_backend_policy = inverse_backend_policy
        self.inverse_selector_config = inverse_selector_config or InverseSelectorConfig()
        self.overlap_skip = bool(overlap_skip)
        self.fuse_skip_in_idft_epilogue = bool(fuse_skip_in_idft_epilogue)
        self.fuse_skip_conv_in_idft_epilogue = bool(fuse_skip_conv_in_idft_epilogue)
        self.direct_idft_skip_conv_epilogue = bool(direct_idft_skip_conv_epilogue)
        self.direct_bmm_layout_gather = direct_bmm_layout_gather
        self.direct_bmm_selector_config = direct_bmm_selector_config or DirectBmmLayoutGatherSelectorConfig()

    def _basis_key(self, device: torch.device, spec: SpectralOpSpec) -> tuple[Any, ...]:
        return (device.type, device.index, spec.padded_height, spec.padded_width, spec.modes_h, spec.modes_w)

    def _get_basis(self, device: torch.device, spec: SpectralOpSpec) -> DFTBasis2D:
        key = self._basis_key(device, spec)
        basis = self._basis_cache.get(key)
        if basis is None:
            basis = DFTBasis2D.build(spec.padded_height, spec.padded_width, spec.modes_h, spec.modes_w, device)
            self._basis_cache[key] = basis
        return basis

    @staticmethod
    def _make_grid(model: nn.Module, spec: SpectralOpSpec, device: torch.device) -> torch.Tensor:
        grid_shape = torch.Size((spec.batch_size, spec.height, spec.width, 1))
        return model.get_grid(grid_shape, device)

    def prepare(self, model: nn.Module, spec: SpectralOpSpec) -> BackendPlan:
        device = next(model.parameters()).device
        basis = self._get_basis(device, spec)
        grid = self._make_grid(model, spec, device)
        runner = self._make_block_runner(basis)
        return BackendPlan(
            backend=self.name,
            implementation=self.implementation,
            runtime_state={
                "basis": basis,
                "grid": grid,
                "runner": runner,
                "fft_size": (spec.padded_height, spec.padded_width),
            },
            metadata={"workload": spec.workload, "scope": spec.scope},
        )

    def _make_block_runner(self, basis: DFTBasis2D) -> HybridSpectralBlockRunner:
        raise NotImplementedError

    def _run_impl(
        self,
        model: nn.Module,
        x: torch.Tensor,
        grid: torch.Tensor,
        runner: HybridSpectralBlockRunner,
        fft_size: tuple[int, int],
    ) -> torch.Tensor:
        orig_h = int(x.shape[1])
        orig_w = int(x.shape[2])
        if grid.shape[0] != x.shape[0]:
            grid = model.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = model.fc0(x)
        x = x.permute(0, 3, 1, 2)
        x = F.pad(x, [0, model.padding, 0, model.padding])
        x = _maybe_pad_to_fft_size(x, fft_size[0], fft_size[1])

        for layer_idx, skip in enumerate(model.ws):
            spectral = model.convs[layer_idx]
            x = runner.run_block(
                x,
                spectral=spectral,
                skip=skip,
                apply_gelu=(layer_idx != model.layers - 1),
            )

        x = x[..., :orig_h, :orig_w]
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(model.fc1(x))
        x = model.fc2(x)
        return x.squeeze(-1)

    def run(self, model: nn.Module, x: torch.Tensor, plan: BackendPlan) -> torch.Tensor:
        grid = plan.runtime_state["grid"]
        runner = plan.runtime_state["runner"]
        fft_size = plan.runtime_state["fft_size"]
        out = self._run_impl(model, x, grid, runner, fft_size)
        plan.metadata["last_inverse_selection"] = runner.last_inverse_selection
        plan.metadata["last_direct_bmm_selection"] = runner.last_direct_bmm_selection
        return out


class HybridFFTGatherModelBackend(_BasePackedLowModeBackend):
    name = "hybrid_fft_gather"

    def __init__(
        self,
        spectral_mul_impl: str = "bmm_complex",
        spectral_mode_layout: str = "bmm_batched",
        inverse_backend_policy: str = "auto",
        inverse_selector_config: InverseSelectorConfig | None = None,
        overlap_skip: bool = False,
        fuse_skip_in_idft_epilogue: bool = False,
        fuse_skip_conv_in_idft_epilogue: bool = False,
        direct_idft_skip_conv_epilogue: bool = False,
        direct_bmm_layout_gather: bool | str = False,
        direct_bmm_selector_config: DirectBmmLayoutGatherSelectorConfig | None = None,
    ) -> None:
        super().__init__(
            spectral_mul_impl=spectral_mul_impl,
            spectral_mode_layout=spectral_mode_layout,
            inverse_backend_policy=inverse_backend_policy,
            inverse_selector_config=inverse_selector_config,
            overlap_skip=overlap_skip,
            fuse_skip_in_idft_epilogue=fuse_skip_in_idft_epilogue,
            fuse_skip_conv_in_idft_epilogue=fuse_skip_conv_in_idft_epilogue,
            direct_idft_skip_conv_epilogue=direct_idft_skip_conv_epilogue,
            direct_bmm_layout_gather=direct_bmm_layout_gather,
            direct_bmm_selector_config=direct_bmm_selector_config,
        )
        overlap_suffix = "__overlap_skip" if overlap_skip else ""
        fused_suffix = "__fused_skip_idft_epilogue" if fuse_skip_in_idft_epilogue else ""
        fused_skip_conv_suffix = "__fused_skip_conv_idft_epilogue" if fuse_skip_conv_in_idft_epilogue else ""
        direct_skip_conv_suffix = "__direct_idft_fused_skip_conv_epilogue" if direct_idft_skip_conv_epilogue else ""
        inverse_suffix = f"__inverse_{inverse_backend_policy}"
        self.implementation = (
            f"torch_fft_gather_low_mode_inverse__{spectral_mul_impl}__{spectral_mode_layout}"
            f"{inverse_suffix}{overlap_suffix}{fused_suffix}{fused_skip_conv_suffix}{direct_skip_conv_suffix}"
        )

    def supports(self, model: nn.Module, spec: SpectralOpSpec) -> bool:
        return _dtype_tag(next(model.parameters()).dtype) == "fp32"

    def _make_block_runner(self, basis: DFTBasis2D) -> HybridSpectralBlockRunner:
        return HybridSpectralBlockRunner(
            basis=basis,
            gather_impl="torch_fft",
            spectral_mul_impl=self.spectral_mul_impl,
            spectral_mode_layout=self.spectral_mode_layout,
            inverse_backend_policy=self.inverse_backend_policy,
            inverse_selector_config=self.inverse_selector_config,
            overlap_skip=self.overlap_skip,
            fuse_skip_in_idft_epilogue=self.fuse_skip_in_idft_epilogue,
            fuse_skip_conv_in_idft_epilogue=self.fuse_skip_conv_in_idft_epilogue,
            direct_idft_skip_conv_epilogue=self.direct_idft_skip_conv_epilogue,
            direct_bmm_layout_gather=self.direct_bmm_layout_gather,
            direct_bmm_selector_config=self.direct_bmm_selector_config,
        )


class CuFFTFusedGatherModelBackend(_BasePackedLowModeBackend):
    name = "fft_fused_gather"

    def __init__(
        self,
        name: str = "fft_fused_gather",
        spectral_mul_impl: str = "bmm_complex",
        spectral_mode_layout: str = "bmm_batched",
        inverse_backend_policy: str = "auto",
        inverse_selector_config: InverseSelectorConfig | None = None,
        overlap_skip: bool = False,
        fuse_skip_in_idft_epilogue: bool = False,
        fuse_skip_conv_in_idft_epilogue: bool = False,
        direct_idft_skip_conv_epilogue: bool = False,
        direct_bmm_layout_gather: bool | str = False,
        direct_bmm_selector_config: DirectBmmLayoutGatherSelectorConfig | None = None,
        fused_gather_mul: bool = False,
    ) -> None:
        self.name = str(name)
        self.fused_gather_mul = bool(fused_gather_mul)
        super().__init__(
            spectral_mul_impl=spectral_mul_impl,
            spectral_mode_layout=spectral_mode_layout,
            inverse_backend_policy=inverse_backend_policy,
            inverse_selector_config=inverse_selector_config,
            overlap_skip=overlap_skip,
            fuse_skip_in_idft_epilogue=fuse_skip_in_idft_epilogue,
            fuse_skip_conv_in_idft_epilogue=fuse_skip_conv_in_idft_epilogue,
            direct_idft_skip_conv_epilogue=direct_idft_skip_conv_epilogue,
            direct_bmm_layout_gather=direct_bmm_layout_gather,
            direct_bmm_selector_config=direct_bmm_selector_config,
        )
        overlap_suffix = "__overlap_skip" if overlap_skip else ""
        fused_suffix = "__fused_skip_idft_epilogue" if fuse_skip_in_idft_epilogue else ""
        fused_skip_conv_suffix = "__fused_skip_conv_idft_epilogue" if fuse_skip_conv_in_idft_epilogue else ""
        direct_skip_conv_suffix = "__direct_idft_fused_skip_conv_epilogue" if direct_idft_skip_conv_epilogue else ""
        inverse_suffix = f"__inverse_{inverse_backend_policy}"
        direct_bmm_gather_suffix = ""
        if spectral_mul_impl == "bmm_complex" and spectral_mode_layout == "bmm_batched":
            if direct_bmm_layout_gather in {True, "on"}:
                direct_bmm_gather_suffix = "__direct_bmm_layout_gather"
            elif direct_bmm_layout_gather == "off":
                direct_bmm_gather_suffix = "__legacy_bmm_layout_gather"
            elif direct_bmm_layout_gather == "auto":
                direct_bmm_gather_suffix = "__auto_bmm_layout_gather"
        fused_gather_mul_suffix = "__fused_gather_mul" if self.fused_gather_mul else ""
        self.implementation = (
            f"cufft_fused_gather_low_mode_inverse__{spectral_mul_impl}__{spectral_mode_layout}"
            f"{inverse_suffix}{overlap_suffix}{fused_suffix}{fused_skip_conv_suffix}{direct_skip_conv_suffix}"
            f"{direct_bmm_gather_suffix}{fused_gather_mul_suffix}"
        )

    def supports(self, model: nn.Module, spec: SpectralOpSpec) -> bool:
        device = next(model.parameters()).device
        return device.type == "cuda" and _dtype_tag(next(model.parameters()).dtype) == "fp32"

    def prepare(self, model: nn.Module, spec: SpectralOpSpec) -> BackendPlan:
        load_cufft_low_mode_extension()
        return super().prepare(model, spec)

    def _make_block_runner(self, basis: DFTBasis2D) -> HybridSpectralBlockRunner:
        return HybridSpectralBlockRunner(
            basis=basis,
            gather_impl="cufft_fused_gather",
            spectral_mul_impl=self.spectral_mul_impl,
            spectral_mode_layout=self.spectral_mode_layout,
            inverse_backend_policy=self.inverse_backend_policy,
            inverse_selector_config=self.inverse_selector_config,
            overlap_skip=self.overlap_skip,
            fuse_skip_in_idft_epilogue=self.fuse_skip_in_idft_epilogue,
            fuse_skip_conv_in_idft_epilogue=self.fuse_skip_conv_in_idft_epilogue,
            direct_idft_skip_conv_epilogue=self.direct_idft_skip_conv_epilogue,
            direct_bmm_layout_gather=self.direct_bmm_layout_gather,
            direct_bmm_selector_config=self.direct_bmm_selector_config,
            fused_gather_mul=self.fused_gather_mul,
        )


class NativeSpectralMainlineModelBackend:
    """
    Native CUDA spectral backend.

    Planner responsibility stops at selecting this backend. The selected backend
    then executes spectral internals behind one native extension boundary:
      cuFFT R2C -> low-mode gather(pack) -> batched complex GEMM -> native iDFT
    """

    def __init__(
        self,
        name: str = "native_spectral_mainline",
        kernel_impl: str = "baseline",
        highk_irfft_variant: str = "default",
        inverse_backend_policy: str = "auto",
        inverse_selector_config: InverseSelectorConfig | None = None,
        overlap_skip: bool = False,
    ) -> None:
        self.name = name
        self.kernel_impl = kernel_impl
        self.highk_irfft_variant = highk_irfft_variant
        self.inverse_backend_policy = inverse_backend_policy
        self.inverse_selector_config = inverse_selector_config or InverseSelectorConfig()
        self.overlap_skip = bool(overlap_skip)
        base_implementation = {
            "baseline": "native_cufft_gather_bmm_idft",
            "tiled_idft": "native_cufft_gather_bmm_idft_tiled",
            "fused_cgemm_idft_height": "native_cufft_gather_cgemm_idft_height_fused",
            "tiled_skip_epilogue": "native_cufft_gather_bmm_idft_tiled_skip_epilogue",
            "tiled_skip_epilogue_oc_tiled": "native_cufft_gather_bmm_idft_tiled_skip_epilogue_oc_tiled",
            "tiled_skip_epilogue_wvec": "native_cufft_gather_bmm_idft_tiled_skip_epilogue_wvec",
            "tiled_skip_epilogue_fixed32x12": "native_cufft_gather_bmm_idft_tiled_skip_epilogue_fixed32x12",
            "highk_irfft_skip_epilogue": "native_cufft_gather_bmm_scatter_irfft_skip_epilogue",
            "highk_library_skip": "native_cufft_gather_bmm_scatter_irfft_library_skip",
            "experimental_inverse_dataflow_v1": "experimental_inverse_dataflow_v1",
            "experimental_separable_fft_library_skip": "experimental_separable_fft_library_skip",
        }[kernel_impl]
        if self.kernel_impl == "highk_library_skip" and self.overlap_skip:
            base_implementation += "__overlap_skip"
        self.implementation = base_implementation

    @staticmethod
    def _uniform_conv_shape(model: nn.Module) -> tuple[int, int] | None:
        if not hasattr(model, "convs") or len(model.convs) == 0:
            return None
        first = model.convs[0]
        if not hasattr(first, "weights1") or not hasattr(first, "weights2"):
            return None
        cin = int(first.weights1.shape[0])
        cout = int(first.weights1.shape[1])
        ref_shape = tuple(first.weights1.shape)
        for spectral in model.convs:
            if tuple(spectral.weights1.shape) != ref_shape or tuple(spectral.weights2.shape) != ref_shape:
                return None
        return (cin, cout)

    def supports(self, model: nn.Module, spec: SpectralOpSpec) -> bool:
        device = next(model.parameters()).device
        conv_shape = self._uniform_conv_shape(model)
        if self.kernel_impl in {"tiled_skip_epilogue_wvec", "tiled_skip_epilogue_fixed32x12"}:
            if conv_shape is None or conv_shape[0] != 32 or spec.modes_w != 12:
                return False
        return (
            device.type == "cuda"
            and _dtype_tag(next(model.parameters()).dtype) == "fp32"
            and conv_shape is not None
        )

    def prepare(self, model: nn.Module, spec: SpectralOpSpec) -> BackendPlan:
        device = next(model.parameters()).device
        basis = DFTBasis2D.build(spec.padded_height, spec.padded_width, spec.modes_h, spec.modes_w, device)
        grid_shape = torch.Size((spec.batch_size, spec.height, spec.width, 1))
        grid = model.get_grid(grid_shape, device)
        conv_shape = self._uniform_conv_shape(model)
        if conv_shape is None:
            raise ValueError("native_spectral_mainline requires uniform spectral layer shapes.")
        in_channels, out_channels = conv_shape
        if self.kernel_impl == "highk_library_skip":
            spectral_op = NativeHighKSpectralLibrarySkipOp(
                batch_size=spec.batch_size,
                in_channels=in_channels,
                out_channels=out_channels,
                basis=basis,
                device=device,
                highk_gather_impl="auto",
                highk_scatter_impl="auto",
                inverse_backend_policy=self.inverse_backend_policy,
                inverse_selector_config=self.inverse_selector_config,
                overlap_skip=self.overlap_skip,
            )
        elif self.kernel_impl == "experimental_inverse_dataflow_v1":
            spectral_op = ExperimentalInverseDataflowV1Op(
                batch_size=spec.batch_size,
                in_channels=in_channels,
                out_channels=out_channels,
                basis=basis,
                device=device,
                highk_gather_impl="auto",
                highk_scatter_impl="auto",
                inverse_backend="cufft_c2r",
                overlap_skip=False,
                skip_conv_impl="cudnn_out_fused_bias",
                tail_epilogue_impl="flat",
            )
        elif self.kernel_impl == "experimental_separable_fft_library_skip":
            spectral_op = ExperimentalSeparableFFTLibrarySkipOp(
                batch_size=spec.batch_size,
                in_channels=in_channels,
                out_channels=out_channels,
                basis=basis,
                device=device,
                skip_conv_impl="auto",
                tail_epilogue_impl="flat",
            )
        else:
            spectral_op = NativeSpectralConv2dOp(
                batch_size=spec.batch_size,
                in_channels=in_channels,
                out_channels=out_channels,
                basis=basis,
                device=device,
                impl=self.kernel_impl,
                highk_irfft_variant=self.highk_irfft_variant,
            )
        packed_weights: list[torch.Tensor] = []
        skip_weights: list[torch.Tensor] = []
        skip_biases: list[torch.Tensor | None] = []
        for spectral in model.convs:
            packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
            if packed.w_complex is None:
                raise ValueError("Missing packed complex spectral weights for native_spectral_mainline.")
            packed_weights.append(packed.w_complex.contiguous())
        for skip in model.ws:
            skip_weights.append(skip.weight.reshape(skip.weight.shape[0], skip.weight.shape[1]).contiguous())
            skip_biases.append(None if skip.bias is None else skip.bias.reshape(-1).contiguous())
        return BackendPlan(
            backend=self.name,
            implementation=self.implementation,
            runtime_state={
                "basis": basis,
                "in_channels": in_channels,
                "out_channels": out_channels,
                "grid": grid,
                "fft_size": (spec.padded_height, spec.padded_width),
                "spectral_op": spectral_op,
                "packed_weights": packed_weights,
                "skip_weights": skip_weights,
                "skip_biases": skip_biases,
            },
            metadata={
                "workload": spec.workload,
                "scope": spec.scope,
                "highk_irfft_variant": getattr(spectral_op, "highk_irfft_variant", None),
            },
        )

    def run(self, model: nn.Module, x: torch.Tensor, plan: BackendPlan) -> torch.Tensor:
        orig_h = int(x.shape[1])
        orig_w = int(x.shape[2])
        grid = plan.runtime_state["grid"]
        fft_h, fft_w = plan.runtime_state["fft_size"]
        spectral_op = plan.runtime_state["spectral_op"]
        packed_weights: list[torch.Tensor] = plan.runtime_state["packed_weights"]
        skip_weights: list[torch.Tensor] = plan.runtime_state["skip_weights"]
        skip_biases: list[torch.Tensor | None] = plan.runtime_state["skip_biases"]

        if grid.shape[0] != x.shape[0]:
            grid = model.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = model.fc0(x)
        x = x.permute(0, 3, 1, 2)
        x = F.pad(x, [0, model.padding, 0, model.padding])
        x = _maybe_pad_to_fft_size(x, fft_h, fft_w)

        for layer_idx, skip in enumerate(model.ws):
            skip_in = x.contiguous()
            if self.kernel_impl in {
                "tiled_skip_epilogue",
                "tiled_skip_epilogue_oc_tiled",
                "tiled_skip_epilogue_wvec",
                "tiled_skip_epilogue_fixed32x12",
                "highk_irfft_skip_epilogue",
                "highk_library_skip",
                "experimental_inverse_dataflow_v1",
            }:
                x = spectral_op(
                    skip_in,
                    packed_weights[layer_idx],
                    skip_weight=skip_weights[layer_idx],
                    skip_bias=skip_biases[layer_idx],
                    apply_gelu=(layer_idx != model.layers - 1),
                )
                if self.kernel_impl in {"highk_library_skip", "experimental_inverse_dataflow_v1"}:
                    plan.metadata["last_inverse_selection"] = getattr(spectral_op, "last_inverse_selection", None)
                if self.kernel_impl == "experimental_inverse_dataflow_v1":
                    plan.metadata["last_inverse_dataflow_family"] = getattr(
                        spectral_op,
                        "last_inverse_dataflow_family",
                        None,
                    )
                    plan.metadata["last_inverse_dataflow_path"] = getattr(
                        spectral_op,
                        "last_inverse_dataflow_path",
                        None,
                    )
            else:
                spectral_out = spectral_op(skip_in, packed_weights[layer_idx])
                x = spectral_out + skip(skip_in)
                if layer_idx != model.layers - 1:
                    x = F.gelu(x)

        x = x[..., :orig_h, :orig_w]
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(model.fc1(x))
        x = model.fc2(x)
        return x.squeeze(-1)


class AutoSpectralFNO2d(nn.Module):
    """Dispatch FNO model forward through an AutoSpectral backend selected from a profile DB."""

    def __init__(
        self,
        base_model: nn.Module,
        profile_db: ProfileDB | str | Path | None = None,
        selector_config: SelectorConfig | None = None,
        planner_rules: PlannerRuleSet | str | Path | None = None,
        autotune_config: AutoTuneConfig | None = None,
        wisdom_cache: WisdomCache | str | Path | None = None,
        operator_version: str = "autospectral_runtime_v1",
        autotune_probe_warmup: int = 1,
        autotune_probe_repeats: int = 2,
        inject_backend_failure_once: str | None = None,
        backend_override: str | None = None,
        include_cufft_fused: bool = True,
        fft_size_override: int | tuple[int, int] | list[int] | None = None,
        non_exact_policy: str = "disabled",
        padded_exec_target: str = "radix235",
        padded_exec_max_inflation: float = 1.25,
        spectral_mul_impl: str = "bmm_complex",
        spectral_mode_layout: str = "bmm_batched",
        inverse_backend_policy: str = "auto",
        inverse_selector_config: InverseSelectorConfig | None = None,
        overlap_skip: bool = False,
        fuse_skip_in_idft_epilogue: bool = False,
        fuse_skip_conv_in_idft_epilogue: bool = False,
        direct_idft_skip_conv_epilogue: bool = False,
        direct_bmm_layout_gather: bool | str = False,
        direct_bmm_selector_config: DirectBmmLayoutGatherSelectorConfig | None = None,
    ):
        super().__init__()
        self.base_model = base_model
        self.backend_override = backend_override
        self.selector_config = selector_config or SelectorConfig()
        self.profile_db = self._load_profile_db(profile_db)
        self.planner_rules = self._load_planner_rules(planner_rules)
        self.autotune_config = autotune_config or AutoTuneConfig()
        self.operator_version = str(operator_version)
        self.autotune_probe_warmup = int(autotune_probe_warmup)
        self.autotune_probe_repeats = int(autotune_probe_repeats)
        self.inject_backend_failure_once = None if inject_backend_failure_once is None else str(inject_backend_failure_once)
        self._injected_failure_consumed = False
        self.fft_size_override = _normalize_fft_size_override(fft_size_override)
        self.non_exact_policy = str(non_exact_policy)
        self.padded_exec_target = str(padded_exec_target)
        self.padded_exec_max_inflation = float(padded_exec_max_inflation)
        if self.non_exact_policy not in {"disabled", "prime_padded_exec"}:
            raise ValueError(f"Unsupported non_exact_policy={self.non_exact_policy!r}.")
        if self.padded_exec_target not in {"radix235", "power2"}:
            raise ValueError(f"Unsupported padded_exec_target={self.padded_exec_target!r}.")
        if self.padded_exec_max_inflation < 1.0:
            raise ValueError(
                f"padded_exec_max_inflation must be >= 1.0, got {self.padded_exec_max_inflation}."
            )
        self.spectral_mul_impl = spectral_mul_impl
        self.spectral_mode_layout = spectral_mode_layout
        self.inverse_backend_policy = inverse_backend_policy
        self.inverse_selector_config = inverse_selector_config or InverseSelectorConfig()
        self.overlap_skip = bool(overlap_skip)
        self.fuse_skip_in_idft_epilogue = bool(fuse_skip_in_idft_epilogue)
        self.fuse_skip_conv_in_idft_epilogue = bool(fuse_skip_conv_in_idft_epilogue)
        self.direct_idft_skip_conv_epilogue = bool(direct_idft_skip_conv_epilogue)
        self.direct_bmm_layout_gather = direct_bmm_layout_gather
        self.direct_bmm_selector_config = direct_bmm_selector_config or DirectBmmLayoutGatherSelectorConfig()
        self._autotuner = AutoSpectralAutoTuner(self.autotune_config)
        self._wisdom_cache_path: Path | None = None
        self._wisdom_cache = self._load_wisdom_cache(wisdom_cache)
        backends: list[SpectralModelBackend] = [
            NativeSpectralMainlineModelBackend("native_spectral_mainline", "baseline"),
            NativeSpectralMainlineModelBackend("native_spectral_mainline_tiled", "tiled_idft"),
            NativeSpectralMainlineModelBackend(
                "native_spectral_mainline_fused_height",
                "fused_cgemm_idft_height",
            ),
            NativeSpectralMainlineModelBackend(
                "native_spectral_mainline_tiled_skip_epilogue",
                "tiled_skip_epilogue",
            ),
            NativeSpectralMainlineModelBackend(
                "native_spectral_mainline_tiled_skip_epilogue_oc_tiled",
                "tiled_skip_epilogue_oc_tiled",
            ),
            NativeSpectralMainlineModelBackend(
                "native_spectral_mainline_tiled_skip_epilogue_wvec",
                "tiled_skip_epilogue_wvec",
            ),
            NativeSpectralMainlineModelBackend(
                "native_spectral_mainline_tiled_skip_epilogue_fixed32x12",
                "tiled_skip_epilogue_fixed32x12",
            ),
            NativeSpectralMainlineModelBackend(
                "native_spectral_mainline_highk_irfft_skip_epilogue",
                "highk_irfft_skip_epilogue",
            ),
            NativeSpectralMainlineModelBackend(
                "native_spectral_mainline_highk_library_skip",
                "highk_library_skip",
                inverse_backend_policy=inverse_backend_policy,
                inverse_selector_config=self.inverse_selector_config,
                overlap_skip=self.overlap_skip,
            ),
            NativeSpectralMainlineModelBackend(
                "experimental_inverse_dataflow_v1",
                "experimental_inverse_dataflow_v1",
            ),
            NativeSpectralMainlineModelBackend(
                "experimental_separable_fft_library_skip",
                "experimental_separable_fft_library_skip",
            ),
            FullFFTModelBackend(),
            HybridFFTGatherModelBackend(
                spectral_mul_impl=spectral_mul_impl,
                spectral_mode_layout=spectral_mode_layout,
                inverse_backend_policy=inverse_backend_policy,
                inverse_selector_config=self.inverse_selector_config,
                overlap_skip=self.overlap_skip,
                fuse_skip_in_idft_epilogue=self.fuse_skip_in_idft_epilogue,
                fuse_skip_conv_in_idft_epilogue=self.fuse_skip_conv_in_idft_epilogue,
                direct_idft_skip_conv_epilogue=self.direct_idft_skip_conv_epilogue,
                direct_bmm_layout_gather=self.direct_bmm_layout_gather,
                direct_bmm_selector_config=self.direct_bmm_selector_config,
            ),
        ]
        if include_cufft_fused:
            backends.append(
                CuFFTFusedGatherModelBackend(
                    spectral_mul_impl=spectral_mul_impl,
                    spectral_mode_layout=spectral_mode_layout,
                    inverse_backend_policy=inverse_backend_policy,
                    inverse_selector_config=self.inverse_selector_config,
                    overlap_skip=self.overlap_skip,
                    fuse_skip_in_idft_epilogue=self.fuse_skip_in_idft_epilogue,
                    fuse_skip_conv_in_idft_epilogue=self.fuse_skip_conv_in_idft_epilogue,
                    direct_idft_skip_conv_epilogue=self.direct_idft_skip_conv_epilogue,
                    direct_bmm_layout_gather=self.direct_bmm_layout_gather,
                    direct_bmm_selector_config=self.direct_bmm_selector_config,
                )
            )
            backends.append(
                CuFFTFusedGatherModelBackend(
                    name="fft_fused_gather_cuda_irfft2",
                    spectral_mul_impl="bmm_complex",
                    spectral_mode_layout="bmm_batched",
                    inverse_backend_policy="cuda_irfft2",
                    inverse_selector_config=self.inverse_selector_config,
                    overlap_skip=False,
                    fuse_skip_in_idft_epilogue=False,
                    fuse_skip_conv_in_idft_epilogue=False,
                    direct_idft_skip_conv_epilogue=False,
                    direct_bmm_layout_gather=True,
                    direct_bmm_selector_config=self.direct_bmm_selector_config,
                )
            )
            backends.append(
                CuFFTFusedGatherModelBackend(
                    name="fft_fused_gather_mul_cuda_irfft2",
                    spectral_mul_impl="bmm_complex",
                    spectral_mode_layout="bmm_batched",
                    inverse_backend_policy="cuda_irfft2",
                    inverse_selector_config=self.inverse_selector_config,
                    overlap_skip=False,
                    fuse_skip_in_idft_epilogue=False,
                    fuse_skip_conv_in_idft_epilogue=False,
                    direct_idft_skip_conv_epilogue=False,
                    direct_bmm_layout_gather=True,
                    direct_bmm_selector_config=self.direct_bmm_selector_config,
                    fused_gather_mul=True,
                )
            )
        self.registry = BackendRegistry(backends)
        self._plan_cache: dict[tuple[Any, ...], tuple[SpectralModelBackend, BackendPlan]] = {}
        self._fast_signature: tuple[Any, ...] | None = None
        self._fast_backend: SpectralModelBackend | None = None
        self._fast_plan: BackendPlan | None = None
        self._forced_forward_candidate: Any | None = None
        self._detected_device_caps: DeviceCaps | None = None
        self._planner_runtime: AutoSpectralPlanner | None = None
        self.last_selection: SelectionResult | None = None
        self.last_backend_name: str | None = None
        self.last_backend_impl: str | None = None
        self.last_plan_selection_mode: str | None = None
        self.last_planner_result: PlannerResult | None = None
        self.last_inverse_backend_name: str | None = None
        self.last_inverse_selection_mode: str | None = None
        self.last_inverse_selection_reason: str | None = None
        self.last_inverse_dataflow_family: str | None = None
        self.last_inverse_dataflow_path: str | None = None
        self.last_direct_bmm_enabled: bool | None = None
        self.last_direct_bmm_selection_mode: str | None = None
        self.last_direct_bmm_selection_reason: str | None = None
        self.last_planner_allowed_backends: tuple[str, ...] | None = None
        self.last_planner_rule_set_name: str | None = None
        self.last_memory_budget_class: str | None = None
        self.last_planner_native_template_name: str | None = None
        self.last_planner_native_template_backend: str | None = None
        self.last_planner_selected_backend_family: str | None = None
        self.last_planner_fallback_chain: tuple[str, ...] | None = None
        self.last_planner_autotune_required: bool | None = None
        self.last_autotune_result: AutoTuneDecision | None = None
        self.last_family_local_autotune_result: TemplateAutoTuneDecision | None = None
        self.last_wisdom_hit: bool | None = None
        self.last_wisdom_key: str | None = None
        self.last_autotune_selected_backend_family: str | None = None
        self.last_autotune_measurements: tuple[dict[str, Any], ...] | None = None
        self.last_runtime_failure: str | None = None
        self.last_runtime_failure_backend_family: str | None = None
        self.last_runtime_retry_count: int | None = None
        self.last_runtime_fallback_used: bool | None = None
        self.last_execution_mode: str | None = None
        self.last_execution_fft_size: tuple[int, int] | None = None
        self.last_logical_fft_size: tuple[int, int] | None = None
        self.last_execution_reason: str | None = None
        self.last_execution_selector_rule: str | None = None
        self.last_execution_support_envelope: str | None = None
        self.last_padded_exec_policy: str | None = None
        self.last_padded_exec_applied: bool | None = None
        self.last_execution_batch_chunk_size: int | None = None
        self.last_execution_num_chunks: int | None = None
        self.last_execution_chunk_sizes: tuple[int, ...] | None = None

        if self.planner_rules is not None or self.non_exact_policy != "disabled":
            self._planner_runtime = AutoSpectralPlanner(rule_set=self.planner_rules)

    @staticmethod
    def _load_profile_db(profile_db: ProfileDB | str | Path | None) -> ProfileDB | None:
        if profile_db is None:
            return None
        if isinstance(profile_db, ProfileDB):
            return profile_db
        return load_profile_db(Path(profile_db))

    @staticmethod
    def _load_planner_rules(planner_rules: PlannerRuleSet | str | Path | None) -> PlannerRuleSet | None:
        if planner_rules is None:
            return None
        if isinstance(planner_rules, PlannerRuleSet):
            return planner_rules
        return PlannerRuleSet.load(Path(planner_rules))

    def _load_wisdom_cache(self, wisdom_cache: WisdomCache | str | Path | None) -> WisdomCache:
        if wisdom_cache is None:
            return make_empty_wisdom_cache(created_by="autospectral_runtime")
        if isinstance(wisdom_cache, WisdomCache):
            return wisdom_cache
        path = Path(wisdom_cache)
        self._wisdom_cache_path = path
        return load_wisdom_cache(path)

    def _spec_metadata(self) -> dict[str, Any]:
        convs = getattr(self.base_model, "convs", None)
        if not convs:
            width = int(getattr(self.base_model, "width", 0))
            return {"cin": width, "cout": width}
        first = convs[0]
        if hasattr(first, "weights1"):
            cin = int(first.weights1.shape[0])
            cout = int(first.weights1.shape[1])
            return {"cin": cin, "cout": cout}
        width = int(getattr(self.base_model, "width", 0))
        return {"cin": width, "cout": width}

    def _make_execution_shape_decision(
        self,
        *,
        logical_h: int,
        logical_w: int,
        exec_h: int,
        exec_w: int,
        exact_mode: bool,
        applied: bool,
        reason: str,
        selector_rule: str,
        support_envelope: str,
        policy: str | None = None,
    ) -> ExecutionShapeDecision:
        return ExecutionShapeDecision(
            logical_padded_height=int(logical_h),
            logical_padded_width=int(logical_w),
            execution_padded_height=int(exec_h),
            execution_padded_width=int(exec_w),
            exact_mode=bool(exact_mode),
            policy=str(self.non_exact_policy if policy is None else policy),
            target=str(self.padded_exec_target),
            applied=bool(applied),
            reason=str(reason),
            selector_rule=str(selector_rule),
            support_envelope=str(support_envelope),
        )

    def _resolve_execution_shape_decision(self, input_h: int, input_w: int) -> ExecutionShapeDecision:
        logical_h = int(input_h) + int(self.base_model.padding)
        logical_w = int(input_w) + int(self.base_model.padding)
        if self.fft_size_override is not None:
            fft_h, fft_w = _resolve_fft_size(
                int(input_h),
                int(input_w),
                int(self.base_model.padding),
                self.fft_size_override,
            )
            return self._make_execution_shape_decision(
                logical_h=logical_h,
                logical_w=logical_w,
                exec_h=int(fft_h),
                exec_w=int(fft_w),
                exact_mode=True,
                applied=False,
                reason="explicit_fft_size_override",
                selector_rule=EXACT_MAINLINE_SELECTOR_RULE,
                support_envelope=EXACT_MAINLINE_SUPPORT_ENVELOPE,
                policy="disabled",
            )

        if self.non_exact_policy != "prime_padded_exec":
            return self._make_execution_shape_decision(
                logical_h=logical_h,
                logical_w=logical_w,
                exec_h=logical_h,
                exec_w=logical_w,
                exact_mode=True,
                applied=False,
                reason="non_exact_policy_disabled",
                selector_rule=EXACT_MAINLINE_SELECTOR_RULE,
                support_envelope=EXACT_MAINLINE_SUPPORT_ENVELOPE,
            )

        if _is_fft_friendly_size(logical_h) and _is_fft_friendly_size(logical_w):
            return self._make_execution_shape_decision(
                logical_h=logical_h,
                logical_w=logical_w,
                exec_h=logical_h,
                exec_w=logical_w,
                exact_mode=True,
                applied=False,
                reason="already_fft_friendly",
                selector_rule=PRIME_PADDED_EXEC_SELECTOR_RULE,
                support_envelope=EXACT_MAINLINE_SUPPORT_ENVELOPE,
            )

        if self.padded_exec_target == "power2":
            exec_h = _next_power_of_two(logical_h)
            exec_w = _next_power_of_two(logical_w)
        else:
            exec_h = _next_fft_friendly_size(logical_h)
            exec_w = _next_fft_friendly_size(logical_w)

        inflation_h = float(exec_h) / max(float(logical_h), 1.0)
        inflation_w = float(exec_w) / max(float(logical_w), 1.0)
        if max(inflation_h, inflation_w) > float(self.padded_exec_max_inflation):
            return self._make_execution_shape_decision(
                logical_h=logical_h,
                logical_w=logical_w,
                exec_h=logical_h,
                exec_w=logical_w,
                exact_mode=True,
                applied=False,
                reason="inflation_limit_exceeded",
                selector_rule=PRIME_PADDED_EXEC_SELECTOR_RULE,
                support_envelope=EXACT_MAINLINE_SUPPORT_ENVELOPE,
            )

        applied = (int(exec_h) != logical_h) or (int(exec_w) != logical_w)
        return self._make_execution_shape_decision(
            logical_h=logical_h,
            logical_w=logical_w,
            exec_h=int(exec_h),
            exec_w=int(exec_w),
            exact_mode=not applied,
            applied=applied,
            reason="prime_non_fft_friendly_padded_exec" if applied else "already_target_shape",
            selector_rule=PRIME_PADDED_EXEC_SELECTOR_RULE,
            support_envelope=(
                PRIME_PADDED_EXEC_SUPPORT_ENVELOPE
                if applied
                else EXACT_MAINLINE_SUPPORT_ENVELOPE
            ),
        )

    def _build_spec(self, x: torch.Tensor) -> tuple[SpectralOpSpec, ExecutionShapeDecision]:
        device = next(self.base_model.parameters()).device
        execution_decision = self._resolve_execution_shape_decision(int(x.shape[1]), int(x.shape[2]))
        fft_h = int(execution_decision.execution_padded_height)
        fft_w = int(execution_decision.execution_padded_width)
        metadata = self._spec_metadata()
        provisional = SpectralOpSpec(
            dim="2d",
            scope="model_forward",
            batch_size=int(x.shape[0]),
            channels=int(self.base_model.width),
            height=int(x.shape[1]),
            width=int(x.shape[2]),
            padded_height=fft_h,
            padded_width=fft_w,
            modes_h=int(self.base_model.modes1),
            modes_w=int(self.base_model.modes2),
            dtype=_dtype_tag(next(self.base_model.parameters()).dtype),
            device_name=_device_name(device),
            workload="darcy_fno",
            layers=int(self.base_model.layers),
        )
        memory_budget_class = classify_memory_budget(provisional, metadata=metadata)
        spec = SpectralOpSpec(
            dim="2d",
            scope="model_forward",
            batch_size=int(x.shape[0]),
            channels=int(self.base_model.width),
            height=int(x.shape[1]),
            width=int(x.shape[2]),
            padded_height=fft_h,
            padded_width=fft_w,
            modes_h=int(self.base_model.modes1),
            modes_w=int(self.base_model.modes2),
            dtype=_dtype_tag(next(self.base_model.parameters()).dtype),
            device_name=_device_name(device),
            memory_budget_class=memory_budget_class,
            workload="darcy_fno",
            layers=int(self.base_model.layers),
        )
        return spec, execution_decision

    def _effective_selector_config(self) -> SelectorConfig:
        allowed = self.registry.names()
        if self.planner_rules is not None:
            metadata = self._spec_metadata()
            # this method only has static model metadata; dynamic shape-dependent
            # candidate pruning is applied in _resolve_backend once spec exists
            pass
        return replace(self.selector_config, allowed_backends=allowed)

    @staticmethod
    def _input_signature(x: torch.Tensor) -> tuple[Any, ...]:
        return (tuple(x.shape), str(x.dtype), x.device.type, x.device.index)

    def _get_device_caps(self) -> DeviceCaps:
        if self._detected_device_caps is not None:
            return self._detected_device_caps
        device = next(self.base_model.parameters()).device
        self._detected_device_caps = detect_device_caps(device)
        return self._detected_device_caps

    @staticmethod
    def _planner_backend_family_group(backend_family: str) -> str:
        family = str(backend_family)
        if family in {"native_highk_library_skip", "native_highk_library_skip_chunked"}:
            return "native_highk_library_skip"
        if family in {"padded_exec_native_highk_library_skip", "padded_exec_native_highk_library_skip_chunked"}:
            return "padded_exec_native_highk_library_skip"
        if family in {"full_fft", "safe_full_fft_chunked"}:
            return "full_fft"
        if family == "padded_exec_full_fft":
            return "padded_exec_full_fft"
        return family

    @staticmethod
    def _planner_backend_to_registry_name(backend_family: str) -> str:
        mapping = {
            "full_fft": "full_fft",
            "padded_exec_full_fft": "full_fft",
            "hybrid_fft_gather": "hybrid_fft_gather",
            "fft_fused_gather_cuda_irfft2": "fft_fused_gather_cuda_irfft2",
            "fft_fused_gather_mul_cuda_irfft2": "fft_fused_gather_mul_cuda_irfft2",
            "experimental_separable_fft_library_skip": "experimental_separable_fft_library_skip",
            "native_highk_library_skip": "native_spectral_mainline_highk_library_skip",
            "native_highk_library_skip_chunked": "native_spectral_mainline_highk_library_skip",
            "padded_exec_native_highk_library_skip": "native_spectral_mainline_highk_library_skip",
            "padded_exec_native_highk_library_skip_chunked": "native_spectral_mainline_highk_library_skip",
            "safe_full_fft_chunked": "full_fft",
        }
        return mapping.get(backend_family, backend_family)

    def _runtime_workload_from_spec(
        self,
        spec: SpectralOpSpec,
        *,
        exact_mode: bool,
    ) -> Any:
        metadata = self._spec_metadata()
        from .plan_types import WorkloadSpec

        return WorkloadSpec(
            batch_size=int(spec.batch_size),
            cin=int(metadata.get("cin", spec.channels)),
            cout=int(metadata.get("cout", spec.channels)),
            height=int(spec.height),
            width=int(spec.width),
            padded_height=int(spec.padded_height),
            padded_width=int(spec.padded_width),
            modes_h=int(spec.modes_h),
            modes_w=int(spec.modes_w),
            dtype=str(spec.dtype),
            exact_mode=bool(exact_mode),
            workload=str(spec.workload),
        )

    def _is_executable_planner_candidate(self, backend_family: str) -> bool:
        registry_name = self._planner_backend_to_registry_name(backend_family)
        return self.registry.get(registry_name) is not None

    @staticmethod
    def _replace_spec_batch(spec: SpectralOpSpec, batch_size: int) -> SpectralOpSpec:
        return replace(spec, batch_size=int(batch_size))

    def _release_backend_plan_resources(
        self,
        plan: BackendPlan | None,
        *,
        _seen: set[int] | None = None,
    ) -> None:
        if plan is None:
            return
        if _seen is None:
            _seen = set()
        plan_id = id(plan)
        if plan_id in _seen:
            return
        _seen.add(plan_id)

        metadata = getattr(plan, "metadata", None)
        if isinstance(metadata, dict):
            subplans = metadata.get("execution_subplan_cache")
            if isinstance(subplans, dict):
                for subplan in list(subplans.values()):
                    if isinstance(subplan, BackendPlan):
                        self._release_backend_plan_resources(subplan, _seen=_seen)
                subplans.clear()
            metadata.clear()

        runtime_state = getattr(plan, "runtime_state", None)
        if isinstance(runtime_state, dict):
            runtime_state.clear()
        else:
            clear = getattr(runtime_state, "clear", None)
            if callable(clear):
                try:
                    clear()
                except Exception:
                    pass
        plan.runtime_state = None

    def _clear_runtime_caches(self) -> None:
        seen: set[int] = set()
        for _, cached_plan in list(self._plan_cache.values()):
            self._release_backend_plan_resources(cached_plan, _seen=seen)
        self._release_backend_plan_resources(self._fast_plan, _seen=seen)
        self._plan_cache.clear()
        self._fast_signature = None
        self._fast_backend = None
        self._fast_plan = None

    @contextmanager
    def force_candidate_through_forward(self, candidate: Any) -> Iterator["AutoSpectralFNO2d"]:
        previous = self._forced_forward_candidate
        self._forced_forward_candidate = candidate
        self._clear_runtime_caches()
        try:
            yield self
        finally:
            self._forced_forward_candidate = previous
            self._clear_runtime_caches()

    def _prepare_backend_plan_from_planner_candidate(
        self,
        backend: SpectralModelBackend,
        spec: SpectralOpSpec,
        chosen: Any,
        planner_result: PlannerResult,
        *,
        prepared_batch_size: int,
    ) -> BackendPlan:
        prepared_spec = self._replace_spec_batch(spec, prepared_batch_size)
        plan = backend.prepare(self.base_model, prepared_spec)
        plan.selection_mode = chosen.selection_mode
        plan.metadata["planner_choice"] = chosen
        plan.metadata["planner_result"] = planner_result
        plan.metadata["planner_fallback_chain"] = tuple(
            row.candidate.backend_family for row in planner_result.fallback_chain
        )
        plan.metadata["planner_autotune_required"] = bool(planner_result.autotune_required)
        plan.metadata["planner_allowed_backends"] = tuple(planner_result.generation.coarse_backends)
        plan.metadata["planner_rule_set_name"] = planner_result.rule_set_name
        plan.metadata["memory_budget_class"] = planner_result.generation.workload_memory_budget_class
        plan.metadata["planner_native_template"] = planner_result.generation.narrow_template_name
        plan.metadata["resolved_spec"] = spec
        plan.metadata["prepared_spec"] = prepared_spec
        plan.metadata["prepared_batch_size"] = int(prepared_batch_size)
        execution_chunk_size = int(getattr(chosen.candidate, "batch_chunk_size", 0))
        plan.metadata["execution_batch_chunk_size"] = execution_chunk_size
        plan.metadata["execution_subplan_cache"] = {}
        self._apply_planner_candidate_overrides(backend, plan, prepared_spec, chosen.candidate, planner_result)
        return plan

    def _get_or_create_chunk_subplan(
        self,
        backend: SpectralModelBackend,
        plan: BackendPlan,
        batch_size: int,
    ) -> BackendPlan:
        prepared_batch_size = int(plan.metadata.get("prepared_batch_size", 0) or 0)
        if prepared_batch_size == int(batch_size):
            return plan
        cache = plan.metadata.get("execution_subplan_cache")
        if not isinstance(cache, dict):
            cache = {}
            plan.metadata["execution_subplan_cache"] = cache
        cached = cache.get(int(batch_size))
        if cached is not None:
            return cached

        chosen = plan.metadata.get("planner_choice")
        planner_result = plan.metadata.get("planner_result")
        base_spec = plan.metadata.get("resolved_spec")
        if chosen is None or planner_result is None or base_spec is None:
            raise RuntimeError("Chunked execution requires planner_choice, planner_result, and resolved_spec.")
        subplan = self._prepare_backend_plan_from_planner_candidate(
            backend,
            base_spec,
            chosen,
            planner_result,
            prepared_batch_size=int(batch_size),
        )
        cache[int(batch_size)] = subplan
        return subplan

    def _run_backend_with_optional_chunking(
        self,
        backend: SpectralModelBackend,
        plan: BackendPlan,
        x: torch.Tensor,
    ) -> torch.Tensor:
        chunk_size = int(plan.metadata.get("execution_batch_chunk_size", 0) or 0)
        if chunk_size <= 0 or int(x.shape[0]) <= chunk_size:
            self.last_plan_selection_mode = plan.selection_mode
            self.last_execution_batch_chunk_size = 0
            self.last_execution_num_chunks = 1
            self.last_execution_chunk_sizes = (int(x.shape[0]),)
            return backend.run(self.base_model, x, plan)

        outputs: list[torch.Tensor] = []
        batch = int(x.shape[0])
        last_subplan: BackendPlan | None = None
        chunk_sizes: list[int] = []
        for start in range(0, batch, chunk_size):
            end = min(batch, start + chunk_size)
            x_chunk = x[start:end]
            chunk_sizes.append(int(x_chunk.shape[0]))
            subplan = self._get_or_create_chunk_subplan(backend, plan, int(x_chunk.shape[0]))
            self.last_plan_selection_mode = subplan.selection_mode
            outputs.append(backend.run(self.base_model, x_chunk, subplan))
            last_subplan = subplan
        self.last_execution_batch_chunk_size = int(chunk_size)
        self.last_execution_num_chunks = len(chunk_sizes)
        self.last_execution_chunk_sizes = tuple(chunk_sizes)
        if last_subplan is not None:
            if "last_inverse_selection" in last_subplan.metadata:
                plan.metadata["last_inverse_selection"] = last_subplan.metadata.get("last_inverse_selection")
            if "last_direct_bmm_selection" in last_subplan.metadata:
                plan.metadata["last_direct_bmm_selection"] = last_subplan.metadata.get("last_direct_bmm_selection")
        return torch.cat(outputs, dim=0)

    def _save_wisdom_cache_if_needed(self) -> None:
        if self._wisdom_cache_path is None:
            return
        save_wisdom_cache(self._wisdom_cache, self._wisdom_cache_path)

    def _measure_candidate_runtime_ms(
        self,
        backend: SpectralModelBackend,
        plan: BackendPlan,
        x: torch.Tensor,
    ) -> float:
        if x.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Runtime probe requires CUDA input.")
        try:
            with torch.no_grad():
                for _ in range(max(self.autotune_probe_warmup, 0)):
                    _ = self._run_backend_with_optional_chunking(backend, plan, x)
                torch.cuda.synchronize()

                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                for _ in range(max(self.autotune_probe_repeats, 1)):
                    _ = self._run_backend_with_optional_chunking(backend, plan, x)
                end_event.record()
                torch.cuda.synchronize()
            return float(start_event.elapsed_time(end_event)) / float(max(self.autotune_probe_repeats, 1))
        finally:
            self._release_backend_plan_resources(plan)
            gc.collect()
            if x.device.type == "cuda":
                torch.cuda.empty_cache()

    def _maybe_inject_backend_failure(self, plan: BackendPlan) -> None:
        target = self.inject_backend_failure_once
        if target is None or self._injected_failure_consumed:
            return
        candidate = plan.metadata.get("planner_choice")
        backend_family = None
        if candidate is not None:
            backend_family = str(candidate.candidate.backend_family)
        else:
            backend_family = str(plan.metadata.get("selected_backend_family", ""))
        if backend_family == target:
            self._injected_failure_consumed = True
            raise RuntimeError(f"injected_backend_failure:{backend_family}")

    def _probe_runner_for_input(self, spec: SpectralOpSpec, x: torch.Tensor):
        def _runner(planner_result: PlannerResult, candidate: Any) -> float:
            chosen = self._materialize_choice_for_candidate(planner_result, candidate)
            if chosen is None:
                raise RuntimeError("Candidate missing from planner_result fallback_chain.")
            try:
                with self.force_candidate_through_forward(candidate):
                    with torch.no_grad():
                        for _ in range(max(self.autotune_probe_warmup, 0)):
                            _ = self(x)
                    torch.cuda.synchronize()
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record()
                    with torch.no_grad():
                        for _ in range(max(self.autotune_probe_repeats, 1)):
                            _ = self(x)
                    end_event.record()
                    torch.cuda.synchronize()
                    return float(start_event.elapsed_time(end_event)) / float(max(self.autotune_probe_repeats, 1))
            finally:
                self._clear_runtime_caches()
                gc.collect()
                if x.device.type == "cuda":
                    torch.cuda.empty_cache()

        return _runner

    def _planner_executable_rows(self, planner_result: PlannerResult) -> list[Any]:
        return [
            row for row in planner_result.fallback_chain
            if self._is_executable_planner_candidate(row.candidate.backend_family)
        ]

    @staticmethod
    def _planner_choice_matches_candidate(choice: Any, candidate: Any) -> bool:
        if choice.candidate == candidate:
            return True
        return (
            str(choice.candidate.backend_family) == str(candidate.backend_family)
            and int(getattr(choice.candidate, "batch_chunk_size", 0) or 0)
            == int(getattr(candidate, "batch_chunk_size", 0) or 0)
        )

    def _planner_choice_matches_candidate_family_group(
        self,
        choice: Any,
        candidate: Any,
    ) -> bool:
        return (
            self._planner_backend_family_group(str(choice.candidate.backend_family))
            == self._planner_backend_family_group(str(candidate.backend_family))
        )

    def _materialize_choice_for_candidate(
        self,
        planner_result: PlannerResult,
        candidate: Any,
    ) -> Any | None:
        exact = next((row for row in planner_result.fallback_chain if row.candidate == candidate), None)
        if exact is not None:
            return exact
        family_match = next(
            (row for row in planner_result.fallback_chain if self._planner_choice_matches_candidate(row, candidate)),
            None,
        )
        if family_match is not None:
            return replace(family_match, candidate=candidate)
        family_group_and_chunk = next(
            (
                row for row in planner_result.fallback_chain
                if self._planner_choice_matches_candidate_family_group(row, candidate)
                and int(getattr(row.candidate, "batch_chunk_size", 0) or 0)
                == int(getattr(candidate, "batch_chunk_size", 0) or 0)
            ),
            None,
        )
        if family_group_and_chunk is not None:
            return replace(family_group_and_chunk, candidate=candidate)
        family_group = next(
            (row for row in planner_result.fallback_chain if self._planner_choice_matches_candidate_family_group(row, candidate)),
            None,
        )
        if family_group is not None:
            return replace(family_group, candidate=candidate)
        return None

    def _choose_planner_row_order(
        self,
        planner_result: PlannerResult,
        selected_candidate: Any,
    ) -> list[Any]:
        executable_rows = self._planner_executable_rows(planner_result)
        preferred = self._materialize_choice_for_candidate(planner_result, selected_candidate)
        preferred_rows: list[Any] = []
        if preferred is not None:
            preferred_rows.append(preferred)
        return preferred_rows + [
            row for row in executable_rows
            if not self._planner_choice_matches_candidate(row, selected_candidate)
        ]

    def _make_plan_from_planner_row(
        self,
        spec: SpectralOpSpec,
        chosen: Any,
        planner_result: PlannerResult,
        autotune_decision: AutoTuneDecision,
        family_local_decision: TemplateAutoTuneDecision | None = None,
    ) -> tuple[SpectralModelBackend, BackendPlan] | None:
        if family_local_decision is not None and family_local_decision.selected_candidate is not None:
            if self._planner_choice_matches_candidate(chosen, family_local_decision.selected_candidate):
                chosen = replace(chosen, candidate=family_local_decision.selected_candidate)
        backend_name = self._planner_backend_to_registry_name(chosen.candidate.backend_family)
        backend = self.registry.get(backend_name)
        if backend is None or not backend.supports(self.base_model, spec):
            return None
        prepared_batch_size = int(spec.batch_size)
        candidate_chunk = int(getattr(chosen.candidate, "batch_chunk_size", 0) or 0)
        if candidate_chunk > 0:
            prepared_batch_size = min(int(spec.batch_size), candidate_chunk)
        plan = self._prepare_backend_plan_from_planner_candidate(
            backend,
            spec,
            chosen,
            planner_result,
            prepared_batch_size=prepared_batch_size,
        )
        if chosen.candidate == autotune_decision.selected_candidate:
            plan.selection_mode = autotune_decision.mode
        if family_local_decision is not None and family_local_decision.selected_candidate is not None:
            plan.metadata["family_local_autotune_decision"] = family_local_decision
        plan.metadata["autotune_decision"] = autotune_decision
        plan.metadata["autotune_selected_candidate"] = autotune_decision.selected_candidate
        plan.metadata["autotune_wisdom_hit"] = bool(autotune_decision.wisdom_hit)
        plan.metadata["autotune_measurements"] = self.last_autotune_measurements
        plan.metadata["selected_backend_family"] = str(chosen.candidate.backend_family)
        return backend, plan

    def _select_backend_from_planner(
        self,
        spec: SpectralOpSpec,
        x: torch.Tensor,
        execution_decision: ExecutionShapeDecision,
    ) -> tuple[SpectralModelBackend, BackendPlan] | None:
        if self._planner_runtime is None:
            return None

        workload = self._runtime_workload_from_spec(spec, exact_mode=bool(execution_decision.exact_mode))
        device_caps = self._get_device_caps()
        planner_result = self._planner_runtime.plan(workload, device_caps)
        self.last_planner_result = planner_result
        self.last_planner_selected_backend_family = planner_result.selected.candidate.backend_family
        self.last_planner_fallback_chain = tuple(
            row.candidate.backend_family for row in planner_result.fallback_chain
        )
        self.last_planner_autotune_required = bool(planner_result.autotune_required)
        forced_candidate = self._forced_forward_candidate
        family_local_decision: TemplateAutoTuneDecision | None = None
        if forced_candidate is not None:
            autotune_decision = AutoTuneDecision(
                mode="forced_candidate_forward",
                selected_candidate=forced_candidate,
                planner_default_candidate=planner_result.selected.candidate,
                measurements=(),
                cache_key="",
                autotune_attempted=False,
                wisdom_hit=False,
                notes=("forced_candidate_through_forward",),
            )
        else:
            autotune_decision = self._autotuner.choose(
                planner_result=planner_result,
                operator_version=self.operator_version,
                wisdom_cache=self._wisdom_cache,
                probe_runner=self._probe_runner_for_input(spec, x),
            )
            family_local_decision = self._autotuner.choose_family_local(
                planner_result=planner_result,
                planner_decision=autotune_decision,
                operator_version=self.operator_version,
                wisdom_cache=self._wisdom_cache,
                probe_runner=self._probe_runner_for_input(spec, x),
            )
            if family_local_decision.selected_candidate is not None:
                autotune_decision = AutoTuneDecision(
                    mode=family_local_decision.mode,
                    selected_candidate=family_local_decision.selected_candidate,
                    planner_default_candidate=autotune_decision.planner_default_candidate,
                    measurements=autotune_decision.measurements + family_local_decision.measurements,
                    cache_key=autotune_decision.cache_key,
                    autotune_attempted=True,
                    wisdom_hit=autotune_decision.wisdom_hit,
                    notes=autotune_decision.notes + family_local_decision.notes,
                )
        self.last_autotune_result = autotune_decision
        self.last_family_local_autotune_result = family_local_decision
        self.last_wisdom_hit = bool(autotune_decision.wisdom_hit)
        self.last_wisdom_key = autotune_decision.cache_key
        self.last_autotune_selected_backend_family = autotune_decision.selected_candidate.backend_family
        self.last_autotune_measurements = tuple(
            {
                "backend_family": row.candidate.backend_family,
                "measured_latency_ms": float(row.measured_latency_ms),
                "source": row.source,
                "notes": row.notes,
                "metadata": dict(row.metadata),
            }
            for row in autotune_decision.measurements
        )
        if forced_candidate is None:
            self._save_wisdom_cache_if_needed()

        selected_candidate = autotune_decision.selected_candidate

        executable_rows = self._planner_executable_rows(planner_result)
        if not executable_rows:
            return None

        self.last_selection = None
        for chosen in self._choose_planner_row_order(planner_result, selected_candidate):
            prepared = self._make_plan_from_planner_row(
                spec,
                chosen,
                planner_result,
                autotune_decision,
                family_local_decision,
            )
            if prepared is None:
                continue
            backend, plan = prepared
            self.last_plan_selection_mode = plan.selection_mode
            return backend, plan
        return None

    def _resolve_backend(
        self,
        spec: SpectralOpSpec,
        x: torch.Tensor,
        execution_decision: ExecutionShapeDecision,
    ) -> tuple[SpectralModelBackend, BackendPlan]:
        key = spec.key_parts()
        cached = self._plan_cache.get(key)
        if cached is not None:
            return cached

        backend: SpectralModelBackend
        plan: BackendPlan

        metadata = self._spec_metadata()
        effective_cfg = self._effective_selector_config()
        planner_allowed_backends = effective_cfg.allowed_backends
        planner_native_template = None
        if self.planner_rules is not None and execution_decision.exact_mode:
            device_caps = self._get_device_caps()
            planner_allowed_backends = self.planner_rules.candidate_backends(
                spec,
                metadata=metadata,
                device_caps=device_caps,
            )
            planner_native_template = self.planner_rules.resolve_native_template(
                spec,
                metadata=metadata,
                device_caps=device_caps,
            )
            effective_cfg = replace(effective_cfg, allowed_backends=planner_allowed_backends)

        if self.backend_override is not None:
            backend = self.registry.get(self.backend_override) or FullFFTModelBackend()
            plan = backend.prepare(self.base_model, spec)
            plan.selection_mode = "override"
            self.last_plan_selection_mode = plan.selection_mode
            self.last_planner_result = None
            self.last_planner_selected_backend_family = None
            self.last_planner_fallback_chain = None
            self.last_planner_autotune_required = None
            self.last_autotune_result = None
            self.last_family_local_autotune_result = None
            self.last_wisdom_hit = None
            self.last_wisdom_key = None
            self.last_autotune_selected_backend_family = None
            self.last_autotune_measurements = None
        elif self.profile_db is None:
            planner_resolution = self._select_backend_from_planner(spec, x, execution_decision)
            if planner_resolution is not None:
                backend, plan = planner_resolution
            else:
                backend = self.registry.get("full_fft") or FullFFTModelBackend()
                plan = backend.prepare(self.base_model, spec)
                plan.selection_mode = "no_profile_db"
                self.last_plan_selection_mode = plan.selection_mode
                self.last_planner_result = None
                self.last_planner_selected_backend_family = None
                self.last_planner_fallback_chain = None
                self.last_planner_autotune_required = None
                self.last_autotune_result = None
                self.last_family_local_autotune_result = None
                self.last_wisdom_hit = None
                self.last_wisdom_key = None
                self.last_autotune_selected_backend_family = None
                self.last_autotune_measurements = None
        else:
            planner_resolution = self._select_backend_from_planner(spec, x, execution_decision)
            if planner_resolution is not None:
                backend, plan = planner_resolution
            else:
                backend = self._select_backend_from_db(spec, effective_cfg)
                plan = backend.prepare(self.base_model, spec)
                self.last_plan_selection_mode = plan.selection_mode
                self.last_planner_result = None
                self.last_planner_selected_backend_family = None
                self.last_planner_fallback_chain = None
                self.last_planner_autotune_required = None
                self.last_autotune_result = None
                self.last_family_local_autotune_result = None
                self.last_wisdom_hit = None
                self.last_wisdom_key = None
                self.last_autotune_selected_backend_family = None
                self.last_autotune_measurements = None
                plan.metadata["memory_budget_class"] = spec.memory_budget_class
                plan.metadata["planner_allowed_backends"] = tuple(planner_allowed_backends or ())
                plan.metadata["planner_rule_set_name"] = None if self.planner_rules is None else self.planner_rules.name
                plan.metadata["planner_native_template"] = planner_native_template
                self._apply_planner_native_template_overrides(backend, plan, spec, planner_native_template)

        if "memory_budget_class" not in plan.metadata:
            plan.metadata["memory_budget_class"] = spec.memory_budget_class
        if "planner_allowed_backends" not in plan.metadata:
            plan.metadata["planner_allowed_backends"] = tuple(planner_allowed_backends or ())
        if "planner_rule_set_name" not in plan.metadata:
            plan.metadata["planner_rule_set_name"] = None if self.planner_rules is None else self.planner_rules.name
        if "planner_native_template" not in plan.metadata:
            plan.metadata["planner_native_template"] = planner_native_template
        plan.metadata["execution_shape_decision"] = execution_decision.summary_dict()
        plan.metadata["execution_mode"] = execution_decision.execution_mode
        plan.metadata["execution_exact_mode"] = bool(execution_decision.exact_mode)
        plan.metadata["execution_reason"] = str(execution_decision.reason)
        plan.metadata["execution_selector_rule"] = str(execution_decision.selector_rule)
        plan.metadata["execution_support_envelope"] = str(execution_decision.support_envelope)
        plan.metadata["logical_fft_size"] = (
            int(execution_decision.logical_padded_height),
            int(execution_decision.logical_padded_width),
        )
        plan.metadata["runtime_fft_size"] = (
            int(execution_decision.execution_padded_height),
            int(execution_decision.execution_padded_width),
        )
        plan.metadata["padded_exec_policy"] = str(execution_decision.policy)
        plan.metadata["padded_exec_applied"] = bool(execution_decision.applied)
        self.last_execution_mode = execution_decision.execution_mode
        self.last_execution_fft_size = (
            int(execution_decision.execution_padded_height),
            int(execution_decision.execution_padded_width),
        )
        self.last_logical_fft_size = (
            int(execution_decision.logical_padded_height),
            int(execution_decision.logical_padded_width),
        )
        self.last_execution_reason = str(execution_decision.reason)
        self.last_execution_selector_rule = str(execution_decision.selector_rule)
        self.last_execution_support_envelope = str(execution_decision.support_envelope)
        self.last_padded_exec_policy = str(execution_decision.policy)
        self.last_padded_exec_applied = bool(execution_decision.applied)
        self._plan_cache[key] = (backend, plan)
        return backend, plan

    def _apply_planner_candidate_overrides(
        self,
        backend: SpectralModelBackend,
        plan: BackendPlan,
        spec: SpectralOpSpec,
        candidate: Any,
        planner_result: PlannerResult,
    ) -> None:
        if not isinstance(backend, NativeSpectralMainlineModelBackend):
            return
        if backend.kernel_impl != "highk_library_skip":
            return
        if str(candidate.backend_family) not in {
            "native_highk_library_skip",
            "native_highk_library_skip_chunked",
            "padded_exec_native_highk_library_skip",
            "padded_exec_native_highk_library_skip_chunked",
        }:
            return

        runtime_state = plan.runtime_state
        basis = runtime_state.get("basis")
        in_channels = runtime_state.get("in_channels")
        out_channels = runtime_state.get("out_channels")
        spectral_op = runtime_state.get("spectral_op")
        if basis is None or in_channels is None or out_channels is None or spectral_op is None:
            return

        device = next(self.base_model.parameters()).device
        override_inverse_backend = str(getattr(candidate, "inverse_backend", "cufft_c2r"))
        device_caps = self._get_device_caps()
        is_irregular_padded_fft = not (
            spec.padded_height > 0
            and (int(spec.padded_height) & (int(spec.padded_height) - 1)) == 0
            and spec.padded_width > 0
            and (int(spec.padded_width) & (int(spec.padded_width) - 1)) == 0
        )
        if (
            str(device_caps.device_family) == "ada_4090"
            and is_irregular_padded_fft
            and override_inverse_backend in {"cufft_c2r", "cufft_c2r_defer_skip_tail"}
        ):
            override_inverse_backend = "direct_idft"
        runtime_state["spectral_op"] = NativeHighKSpectralLibrarySkipOp(
            batch_size=spec.batch_size,
            in_channels=int(in_channels),
            out_channels=int(out_channels),
            basis=basis,
            device=device,
            highk_gather_impl=str(getattr(candidate, "gather_impl", "auto")),
            highk_scatter_impl=str(getattr(candidate, "scatter_impl", "auto")),
            inverse_backend_policy="fixed",
            inverse_backend=override_inverse_backend,
            overlap_skip=self.overlap_skip,
            skip_conv_impl=str(getattr(candidate, "skip_conv_impl", "auto")),
            tail_epilogue_impl=str(getattr(candidate, "tail_epilogue_impl", "flat")),
        )
        plan.metadata["planner_native_template_applied"] = True
        plan.metadata["planner_native_template_config"] = {
            "name": planner_result.generation.narrow_template_name or "",
            "backend": str(candidate.backend_family),
            "gather_impl": str(getattr(candidate, "gather_impl", "auto")),
            "scatter_impl": str(getattr(candidate, "scatter_impl", "auto")),
            "inverse_backend": override_inverse_backend,
            "overlap_skip": bool(self.overlap_skip),
            "skip_conv_impl": str(getattr(candidate, "skip_conv_impl", "auto")),
            "tail_epilogue_impl": str(getattr(candidate, "tail_epilogue_impl", "flat")),
            "batch_chunk_size": int(getattr(candidate, "batch_chunk_size", 0)),
        }

    def _apply_planner_native_template_overrides(
        self,
        backend: SpectralModelBackend,
        plan: BackendPlan,
        spec: SpectralOpSpec,
        planner_native_template: Any,
    ) -> None:
        if planner_native_template is None:
            return
        if not isinstance(backend, NativeSpectralMainlineModelBackend):
            return
        if backend.kernel_impl != "highk_library_skip":
            return
        template_backend = str(getattr(planner_native_template, "backend", ""))
        if template_backend not in {
            "",
            backend.name,
            "native_highk_library_skip",
            "native_spectral_mainline_highk_library_skip",
        }:
            return

        runtime_state = plan.runtime_state
        basis = runtime_state.get("basis")
        in_channels = runtime_state.get("in_channels")
        out_channels = runtime_state.get("out_channels")
        spectral_op = runtime_state.get("spectral_op")
        if basis is None or in_channels is None or out_channels is None or spectral_op is None:
            return

        device = next(self.base_model.parameters()).device
        override_inverse_backend = str(getattr(planner_native_template, "inverse_backend", "cufft_c2r"))
        override_overlap_skip = bool(getattr(planner_native_template, "overlap_skip", backend.overlap_skip))
        runtime_state["spectral_op"] = NativeHighKSpectralLibrarySkipOp(
            batch_size=spec.batch_size,
            in_channels=int(in_channels),
            out_channels=int(out_channels),
            basis=basis,
            device=device,
            highk_gather_impl=str(getattr(planner_native_template, "gather_impl", "auto")),
            highk_scatter_impl=str(getattr(planner_native_template, "scatter_impl", "auto")),
            inverse_backend_policy="fixed",
            inverse_backend=override_inverse_backend,
            overlap_skip=override_overlap_skip,
            skip_conv_impl=str(getattr(planner_native_template, "skip_conv_impl", "auto")),
            tail_epilogue_impl=str(getattr(planner_native_template, "tail_epilogue_impl", "flat")),
        )
        plan.metadata["planner_native_template_applied"] = True
        plan.metadata["planner_native_template_config"] = {
            "name": str(getattr(planner_native_template, "name", "")),
            "backend": template_backend,
            "gather_impl": str(getattr(planner_native_template, "gather_impl", "auto")),
            "scatter_impl": str(getattr(planner_native_template, "scatter_impl", "auto")),
            "inverse_backend": override_inverse_backend,
            "overlap_skip": override_overlap_skip,
            "skip_conv_impl": str(getattr(planner_native_template, "skip_conv_impl", "auto")),
            "tail_epilogue_impl": str(getattr(planner_native_template, "tail_epilogue_impl", "flat")),
        }

    def _select_backend_from_db(self, spec: SpectralOpSpec, cfg: SelectorConfig) -> SpectralModelBackend:
        fallback = self.registry.get("full_fft") or FullFFTModelBackend()
        try:
            selection = select_backend(self.profile_db, spec, cfg)
        except LookupError:
            self.last_selection = None
            return fallback

        self.last_selection = selection
        backend = self.registry.get(selection.selected.backend_name)
        if backend is None or not backend.supports(self.base_model, spec):
            return fallback
        return backend

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        call_failure_message: str | None = None
        call_failure_backend_family: str | None = None
        call_retry_count = 0
        call_fallback_used = False
        signature = self._input_signature(x)
        if self._fast_signature == signature and self._fast_backend is not None and self._fast_plan is not None:
            self.last_backend_name = self._fast_backend.name
            self.last_backend_impl = self._fast_plan.implementation
            try:
                self._maybe_inject_backend_failure(self._fast_plan)
                out = self._run_backend_with_optional_chunking(self._fast_backend, self._fast_plan, x)
                self.last_runtime_failure = call_failure_message
                self.last_runtime_failure_backend_family = call_failure_backend_family
                self.last_runtime_retry_count = call_retry_count
                self.last_runtime_fallback_used = call_fallback_used
                self._refresh_last_inverse_selection(self._fast_plan)
                return out
            except Exception as exc:
                call_failure_message = str(exc)
                cached_choice = self._fast_plan.metadata.get("planner_choice")
                call_failure_backend_family = None if cached_choice is None else str(cached_choice.candidate.backend_family)
                self._release_backend_plan_resources(self._fast_plan)
                self._fast_signature = None
                self._fast_backend = None
                self._fast_plan = None

        spec, execution_decision = self._build_spec(x)
        backend, plan = self._resolve_backend(spec, x, execution_decision)
        planner_result = plan.metadata.get("planner_result")
        autotune_decision = plan.metadata.get("autotune_decision")
        candidate_rows = None
        if planner_result is not None and autotune_decision is not None:
            candidate_rows = self._choose_planner_row_order(planner_result, autotune_decision.selected_candidate)
        family_local_decision = plan.metadata.get("family_local_autotune_decision")

        retry_count = 0
        current_backend = backend
        current_plan = plan
        candidate_index = 0
        while True:
            self.last_backend_name = current_backend.name
            self.last_backend_impl = current_plan.implementation
            try:
                self._maybe_inject_backend_failure(current_plan)
                out = self._run_backend_with_optional_chunking(current_backend, current_plan, x)
                self._fast_signature = signature
                self._fast_backend = current_backend
                self._fast_plan = current_plan
                self.last_runtime_failure = call_failure_message
                self.last_runtime_failure_backend_family = call_failure_backend_family
                self.last_runtime_retry_count = retry_count
                self.last_runtime_fallback_used = bool(call_fallback_used or retry_count > 0)
                self._refresh_last_inverse_selection(current_plan)
                return out
            except Exception as exc:
                call_failure_message = str(exc)
                failed_choice = current_plan.metadata.get("planner_choice")
                failed_family = None if failed_choice is None else str(failed_choice.candidate.backend_family)
                call_failure_backend_family = failed_family
                if self.last_wisdom_key is not None:
                    self._wisdom_cache.invalidate(
                        self.last_wisdom_key,
                        reason=f"runtime_failure:{failed_family or 'unknown'}",
                    )
                    self._wisdom_cache.mark_failure(self.last_wisdom_key, notes=str(exc))
                    self._save_wisdom_cache_if_needed()
                if candidate_rows is None:
                    self._release_backend_plan_resources(current_plan)
                    self.last_runtime_failure = call_failure_message
                    self.last_runtime_failure_backend_family = call_failure_backend_family
                    self.last_runtime_retry_count = retry_count
                    self.last_runtime_fallback_used = call_fallback_used
                    raise
                self._release_backend_plan_resources(current_plan)
                candidate_index += 1
                retry_count += 1
                call_retry_count = retry_count
                call_fallback_used = True
                if candidate_index >= len(candidate_rows):
                    self.last_runtime_failure = call_failure_message
                    self.last_runtime_failure_backend_family = call_failure_backend_family
                    self.last_runtime_retry_count = retry_count
                    self.last_runtime_fallback_used = call_fallback_used
                    raise
                prepared = self._make_plan_from_planner_row(
                    spec,
                    candidate_rows[candidate_index],
                    planner_result,
                    autotune_decision,
                    family_local_decision,
                )
                if prepared is None:
                    continue
                current_backend, current_plan = prepared

    def _refresh_last_inverse_selection(self, plan: BackendPlan) -> None:
        planner_allowed = plan.metadata.get("planner_allowed_backends")
        if planner_allowed is None:
            self.last_planner_allowed_backends = None
        else:
            self.last_planner_allowed_backends = tuple(str(name) for name in planner_allowed)
        autotune_decision = plan.metadata.get("autotune_decision")
        self.last_autotune_result = autotune_decision
        self.last_family_local_autotune_result = plan.metadata.get("family_local_autotune_decision")
        autotune_wisdom_hit = plan.metadata.get("autotune_wisdom_hit")
        self.last_wisdom_hit = None if autotune_wisdom_hit is None else bool(autotune_wisdom_hit)
        selected_candidate = plan.metadata.get("autotune_selected_candidate")
        self.last_autotune_selected_backend_family = None if selected_candidate is None else str(selected_candidate.backend_family)
        autotune_measurements = plan.metadata.get("autotune_measurements")
        self.last_autotune_measurements = None if autotune_measurements is None else tuple(autotune_measurements)
        if autotune_decision is None:
            self.last_wisdom_key = None
        else:
            self.last_wisdom_key = str(autotune_decision.cache_key)
        planner_rule_name = plan.metadata.get("planner_rule_set_name")
        self.last_planner_rule_set_name = None if planner_rule_name is None else str(planner_rule_name)
        memory_budget_class = plan.metadata.get("memory_budget_class")
        self.last_memory_budget_class = None if memory_budget_class is None else str(memory_budget_class)
        planner_native_template = plan.metadata.get("planner_native_template")
        if planner_native_template is None:
            self.last_planner_native_template_name = None
            self.last_planner_native_template_backend = None
        elif isinstance(planner_native_template, str):
            self.last_planner_native_template_name = planner_native_template
            config = plan.metadata.get("planner_native_template_config", {})
            backend_name = config.get("backend")
            self.last_planner_native_template_backend = None if backend_name is None else str(backend_name)
        else:
            self.last_planner_native_template_name = planner_native_template.name
            self.last_planner_native_template_backend = planner_native_template.backend
        execution_batch_chunk_size = plan.metadata.get("execution_batch_chunk_size")
        if execution_batch_chunk_size is None:
            self.last_execution_batch_chunk_size = None
        elif int(execution_batch_chunk_size) <= 0:
            self.last_execution_batch_chunk_size = 0
        else:
            self.last_execution_batch_chunk_size = int(execution_batch_chunk_size)

        selection = plan.metadata.get("last_inverse_selection")
        if selection is None:
            self.last_inverse_backend_name = None
            self.last_inverse_selection_mode = None
            self.last_inverse_selection_reason = None
        else:
            self.last_inverse_backend_name = selection.selected_backend
            self.last_inverse_selection_mode = selection.selection_mode
            self.last_inverse_selection_reason = selection.reason
        inverse_dataflow_family = plan.metadata.get("last_inverse_dataflow_family")
        inverse_dataflow_path = plan.metadata.get("last_inverse_dataflow_path")
        self.last_inverse_dataflow_family = None if inverse_dataflow_family is None else str(inverse_dataflow_family)
        self.last_inverse_dataflow_path = None if inverse_dataflow_path is None else str(inverse_dataflow_path)

        direct_bmm_selection = plan.metadata.get("last_direct_bmm_selection")
        if direct_bmm_selection is None:
            self.last_direct_bmm_enabled = None
            self.last_direct_bmm_selection_mode = None
            self.last_direct_bmm_selection_reason = None
            return
        self.last_direct_bmm_enabled = bool(direct_bmm_selection.enabled)
        self.last_direct_bmm_selection_mode = direct_bmm_selection.selection_mode
        self.last_direct_bmm_selection_reason = direct_bmm_selection.reason
