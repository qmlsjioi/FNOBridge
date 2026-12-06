"""
Benchmark AutoSpectral layer backends against an explicit vendor-library reference.

The vendor reference is intentionally not the standard ``spectral(x) + skip(x)``
PyTorch eager block. Instead it executes the standard FNO block contract through
an explicit vendor-backed path:

  cuFFT R2C(full spectrum)
    -> low-mode pack
    -> cuBLAS batched complex GEMM
    -> scatter back to full spectrum
    -> cuFFT C2R
    -> cuDNN 1x1 skip conv
    -> add + GELU

The goal is to separate "wins over PyTorch orchestration" from "wins over an
explicit library-backed reference". ``torch_eager`` can still be included as a
supplementary comparison, but all reported speedups are normalized to
``vendor_library_reference``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from dataclasses import asdict
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fno_backends.autospectral import (
    AutoSpectralAutoTuner,
    AutoSpectralPlanner,
    AutoTuneConfig,
    PlannerRuleSet,
    WorkloadSpec,
    detect_device_caps,
)
from fno_backends.autospectral.fused_block import HybridSpectralBlockRunner
from fno_backends.autospectral.native_spectral import (
    ExperimentalCustomDataflowV3Op,
    ExperimentalSeparableFFTLibrarySkipOp,
    ExperimentalSeparableFrontNativeInverseOp,
    ExperimentalVendorDataflowV2Op,
    NativeHighKSpectralLibrarySkipOp,
    direct_batched_complex_gemm_out,
    gather_mode_major_low_modes_bs1_out,
    highk_add_skip_bias_gelu_out,
    highk_add_skip_gelu_out,
    highk_gather_from_full_out,
    highk_irfft2_from_full_out,
    highk_rfft2_full_out,
    highk_rfft2_low_mode_gather_batched_out,
    highk_scatter_irfft2_skip_bias_out,
    highk_scatter_low_modes_batched_to_full_out,
    irfft2_mode_major_bs1_out,
    irfft2_mode_major_bs1_skip_bias_out,
    rfft2_mode_major_bs1_out,
    scatter_mode_major_low_modes_bs1_out,
)
from fno_backends.autospectral.ops import DFTBasis2D, pack_spectral_weights
from experiments.fno_paper_darcy.fnobridge_static_guard import (
    PAPER_BACKEND_CORNER_COMBINED,
    PAPER_BACKEND_CORNER_REUSE,
    PAPER_BACKEND_CORNER_TRUNCATION,
    PAPER_BACKEND_REGULAR,
    bs1_lowk_v2_predicate,
    bs1_lowk_v3_predicate,
    select_fnobridge_composition,
    select_fnobridge_composition_v2,
    select_fnobridge_composition_v3,
)
from experiments.fno_paper_darcy.frozen_fno_selector import FNOShape, select_family
from experiments.fno_paper_darcy.pairwise_fno_selector import (
    DEFAULT_PAIRWISE_COEFFICIENTS,
    delegate_backend_for_family,
    select_pairwise_family,
    select_static_policy_family,
)
from experiments.fno_paper_darcy.train_fno2d_darcy_table4 import SpectralConv2d


DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "vendor_library_layer_compare"
DEFAULT_PLANNER_RULES = REPO_ROOT / "manifests" / "planner_rules.json"


def cuda_memory_snapshot(device: torch.device) -> dict[str, float | str]:
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    used_bytes = total_bytes - free_bytes
    gb = 1024.0 ** 3
    return {
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(device),
        "free_gb": float(free_bytes / gb),
        "used_gb": float(used_bytes / gb),
        "total_gb": float(total_bytes / gb),
    }


def resolve_persisting_l2_window_for_capability(
    requested_window_bytes: int | None,
    capability: tuple[int, int],
) -> tuple[int | None, str | None]:
    """Resolve an optional persisting-L2 hint without timing the device.

    CUDA's persisting-L2 access-policy window is available on Ampere and
    newer GPUs.  Turing reports a zero-sized window, so requesting one would
    reject an otherwise valid OC2 kernel before the benchmark starts.  Keep
    the kernel and its shape rule unchanged and disable only the unsupported
    cache-residency hint.
    """

    if requested_window_bytes is None:
        return None, None
    major, minor = (int(capability[0]), int(capability[1]))
    if major < 8:
        return None, f"sm{major}{minor}_has_no_persisting_l2_access_policy"
    return int(requested_window_bytes), None


def enforce_clean_gpu_preflight(
    *,
    device: torch.device,
    out_dir: Path,
    require_min_free_gb: float,
) -> dict[str, float | str | bool]:
    snapshot = cuda_memory_snapshot(device)
    snapshot["require_min_free_gb"] = float(require_min_free_gb)
    snapshot["passed"] = bool(float(snapshot["free_gb"]) >= float(require_min_free_gb))
    if require_min_free_gb > 0.0 and not snapshot["passed"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        failed_path = out_dir / "preflight_failed.json"
        failed_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        raise SystemExit(
            "CUDA preflight rejected benchmark: "
            f"free={snapshot['free_gb']:.2f}GB < required={require_min_free_gb:.2f}GB. "
            f"Wrote {failed_path}."
        )
    return snapshot


class StandardFNOBlock(nn.Module):
    def __init__(self, spectral: SpectralConv2d, skip: nn.Conv2d, apply_gelu: bool) -> None:
        super().__init__()
        self.spectral = spectral
        self.skip = skip
        self.apply_gelu = bool(apply_gelu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.spectral(x) + self.skip(x)
        return F.gelu(y) if self.apply_gelu else y


class VendorLibraryReferenceBlock:
    """
    Explicit vendor-backed reference for a standard FNO block.

    FFT/IFFT are routed through the native cuFFT wrappers already used by the
    repo. Spectral multiply uses ``at::bmm_out`` inside the native extension,
    which dispatches to the library GEMM path. Skip 1x1 uses explicit
    ``aten.cudnn_convolution.out``.

    Two low-mode pack/scatter policies are supported:
      - ``aten_copy``: no custom gather/scatter kernels in the reference path
      - ``native_copy``: use the repo's copy-only gather/scatter helpers
    """

    def __init__(
        self,
        *,
        spectral: SpectralConv2d,
        skip: nn.Conv2d,
        batch_size: int,
        basis: DFTBasis2D,
        apply_gelu: bool,
        pack_impl: str = "aten_copy",
        skip_conv_impl: str = "cudnn_out",
        gather_impl: str | None = None,
        scatter_impl: str | None = None,
        fuse_endpoint: bool = False,
    ) -> None:
        if pack_impl not in {"aten_copy", "native_copy"}:
            raise ValueError(f"Unsupported pack_impl={pack_impl!r}.")
        if skip_conv_impl not in {"cudnn_out", "aten_out", "functional"}:
            raise ValueError(f"Unsupported skip_conv_impl={skip_conv_impl!r}.")
        resolved_gather_impl = pack_impl if gather_impl is None else gather_impl
        resolved_scatter_impl = pack_impl if scatter_impl is None else scatter_impl
        if resolved_gather_impl not in {"aten_copy", "native_copy", "native_tiled"}:
            raise ValueError(f"Unsupported gather_impl={resolved_gather_impl!r}.")
        if resolved_scatter_impl not in {
            "aten_copy",
            "native_copy",
            "native_memset_scatter",
            "native_zero_full",
        }:
            raise ValueError(f"Unsupported scatter_impl={resolved_scatter_impl!r}.")

        self.spectral = spectral
        self.skip = skip
        self.batch_size = int(batch_size)
        self.basis = basis
        self.apply_gelu = bool(apply_gelu)
        self.pack_impl = pack_impl
        self.skip_conv_impl = skip_conv_impl
        self.gather_impl = resolved_gather_impl
        self.scatter_impl = resolved_scatter_impl
        self.fuse_endpoint = bool(fuse_endpoint)

        self.device = spectral.weights1.device
        self.in_channels = int(spectral.weights1.shape[0])
        self.out_channels = int(spectral.weights1.shape[1])
        self.height = int(basis.height)
        self.width = int(basis.width)
        self.modes1 = int(basis.modes1)
        self.modes2 = int(basis.modes2)
        self.packed_modes = 2 * self.modes1 * self.modes2
        self.width_half = self.width // 2 + 1

        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError("Packed complex weights are required for vendor reference.")
        self.packed_weight = packed.w_complex.contiguous()

        self.skip_weight_4d = skip.weight.contiguous()
        self.skip_bias = None if skip.bias is None else skip.bias.reshape(-1).contiguous()

        self.full_in_workspace = torch.empty(
            (self.batch_size, self.in_channels, self.height, self.width_half),
            device=self.device,
            dtype=torch.complex64,
        )
        self.full_out_workspace = torch.empty(
            (self.batch_size, self.out_channels, self.height, self.width_half),
            device=self.device,
            dtype=torch.complex64,
        )
        self.x_modes_workspace = torch.empty(
            (self.packed_modes, self.batch_size, self.in_channels),
            device=self.device,
            dtype=torch.complex64,
        )
        self.y_modes_workspace = torch.empty(
            (self.packed_modes, self.batch_size, self.out_channels),
            device=self.device,
            dtype=torch.complex64,
        )
        self.spectral_real_workspace = torch.empty(
            (self.batch_size, self.out_channels, self.height, self.width),
            device=self.device,
            dtype=torch.float32,
        )
        self.skip_workspace = torch.empty_like(self.spectral_real_workspace)
        self.output_workspace = torch.empty_like(self.spectral_real_workspace)

    def _pack_low_modes(self) -> None:
        if self.gather_impl in {"native_copy", "native_tiled"}:
            highk_gather_from_full_out(
                self.full_in_workspace,
                self.x_modes_workspace,
                self.modes1,
                self.modes2,
                gather_impl="tiled32x8" if self.gather_impl == "native_tiled" else "auto",
            )
            return

        x_view = self.x_modes_workspace.view(
            2,
            self.modes1,
            self.modes2,
            self.batch_size,
            self.in_channels,
        )
        x_view[0].copy_(
            self.full_in_workspace[:, :, : self.modes1, : self.modes2].permute(2, 3, 0, 1)
        )
        x_view[1].copy_(
            self.full_in_workspace[:, :, -self.modes1 :, : self.modes2].permute(2, 3, 0, 1)
        )

    def _scatter_low_modes(self) -> None:
        if self.scatter_impl in {"native_memset_scatter", "native_zero_full"}:
            highk_scatter_low_modes_batched_to_full_out(
                self.y_modes_workspace,
                self.full_out_workspace,
                self.modes1,
                self.modes2,
                scatter_impl=(
                    "memset_scatter"
                    if self.scatter_impl == "native_memset_scatter"
                    else "zero_full"
                ),
            )
            return
        if self.scatter_impl == "native_copy":
            self.full_out_workspace.zero_()
            highk_scatter_low_modes_batched_to_full_out(
                self.y_modes_workspace,
                self.full_out_workspace,
                self.modes1,
                self.modes2,
                scatter_impl="write_low_only",
            )
            return

        self.full_out_workspace.zero_()
        y_view = self.y_modes_workspace.view(
            2,
            self.modes1,
            self.modes2,
            self.batch_size,
            self.out_channels,
        )
        self.full_out_workspace[:, :, : self.modes1, : self.modes2].copy_(
            y_view[0].permute(2, 3, 0, 1)
        )
        self.full_out_workspace[:, :, -self.modes1 :, : self.modes2].copy_(
            y_view[1].permute(2, 3, 0, 1)
        )

    def _compute_skip(self, x: torch.Tensor) -> torch.Tensor:
        if self.skip_conv_impl == "functional":
            self.skip_workspace.copy_(F.conv2d(x, self.skip_weight_4d, bias=self.skip.bias))
            return self.skip_workspace

        if self.skip_conv_impl == "aten_out":
            torch.ops.aten.convolution.out(
                x,
                self.skip_weight_4d,
                None,
                [1, 1],
                [0, 0],
                [1, 1],
                False,
                [0, 0],
                1,
                out=self.skip_workspace,
            )
        else:
            torch.ops.aten.cudnn_convolution.out(
                x,
                self.skip_weight_4d,
                [0, 0],
                [1, 1],
                [1, 1],
                1,
                torch.backends.cudnn.benchmark,
                torch.backends.cudnn.deterministic,
                torch.backends.cudnn.allow_tf32,
                out=self.skip_workspace,
            )
        if self.skip_bias is not None and not self.fuse_endpoint:
            self.skip_workspace.add_(self.skip_bias.view(1, -1, 1, 1))
        return self.skip_workspace

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        highk_rfft2_full_out(x.contiguous(), self.full_in_workspace)
        self._pack_low_modes()
        direct_batched_complex_gemm_out(
            self.x_modes_workspace,
            self.packed_weight,
            self.y_modes_workspace,
        )
        self._scatter_low_modes()
        highk_irfft2_from_full_out(self.full_out_workspace, self.spectral_real_workspace)
        skip_out = self._compute_skip(x)
        if self.fuse_endpoint:
            if self.skip_bias is not None:
                return highk_add_skip_bias_gelu_out(
                    self.spectral_real_workspace,
                    skip_out,
                    self.skip_bias,
                    apply_gelu=self.apply_gelu,
                    tail_epilogue_impl="flat",
                )
            return highk_add_skip_gelu_out(
                self.spectral_real_workspace,
                skip_out,
                apply_gelu=self.apply_gelu,
                tail_epilogue_impl="flat",
            )
        self.output_workspace.copy_(self.spectral_real_workspace)
        self.output_workspace.add_(skip_out)
        if self.apply_gelu:
            # aten::gelu_ only accepts `approximate` as a keyword argument.
            torch.ops.aten.gelu_.default(self.output_workspace, approximate="none")
        return self.output_workspace

    def record_profiled_once(self, x: torch.Tensor) -> list[torch.cuda.Event]:
        """Run once and return CUDA-event boundaries for the seven layer stages.

        This is intentionally the exact same implementation as ``__call__``;
        it exists only to attribute time to the two bridge boundaries and the
        endpoint without substituting a different profiling implementation.
        Boundary order is R2C, pack, GEMM, scatter, C2R, skip, endpoint.
        """

        boundaries = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
        x_in = x.contiguous()
        boundaries[0].record()
        highk_rfft2_full_out(x_in, self.full_in_workspace)
        boundaries[1].record()
        self._pack_low_modes()
        boundaries[2].record()
        direct_batched_complex_gemm_out(
            self.x_modes_workspace,
            self.packed_weight,
            self.y_modes_workspace,
        )
        boundaries[3].record()
        self._scatter_low_modes()
        boundaries[4].record()
        highk_irfft2_from_full_out(self.full_out_workspace, self.spectral_real_workspace)
        boundaries[5].record()
        skip_out = self._compute_skip(x_in)
        boundaries[6].record()
        if self.fuse_endpoint:
            if self.skip_bias is not None:
                highk_add_skip_bias_gelu_out(
                    self.spectral_real_workspace,
                    skip_out,
                    self.skip_bias,
                    apply_gelu=self.apply_gelu,
                    tail_epilogue_impl="flat",
                )
            else:
                highk_add_skip_gelu_out(
                    self.spectral_real_workspace,
                    skip_out,
                    apply_gelu=self.apply_gelu,
                    tail_epilogue_impl="flat",
                )
        else:
            self.output_workspace.copy_(self.spectral_real_workspace)
            self.output_workspace.add_(skip_out)
            if self.apply_gelu:
                torch.ops.aten.gelu_.default(self.output_workspace, approximate="none")
        boundaries[7].record()
        return boundaries


def clear_global_cuda_caches(device: torch.device) -> None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize(device)
    except Exception:
        pass
    torch.cuda.empty_cache()
    ipc_collect = getattr(torch.cuda, "ipc_collect", None)
    if callable(ipc_collect):
        try:
            ipc_collect()
        except Exception:
            pass
    cuda_backends = getattr(torch.backends, "cuda", None)
    clear_plan_cache = None if cuda_backends is None else getattr(cuda_backends, "cufft_plan_cache", None)
    if clear_plan_cache is not None:
        clear_fn = getattr(clear_plan_cache, "clear", None)
        if callable(clear_fn):
            try:
                clear_fn()
            except Exception:
                pass
    clear_cublas_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if callable(clear_cublas_workspaces):
        try:
            clear_cublas_workspaces()
        except Exception:
            pass


class AutoSpectralLayerAutoBlock:
    def __init__(
        self,
        *,
        x: torch.Tensor,
        spectral: SpectralConv2d,
        skip: nn.Conv2d,
        basis: DFTBasis2D,
        apply_gelu: bool,
        planner_rules: Path,
        selection_mode: str,
        max_probe_candidates: int,
        max_family_local_probe_candidates: int,
        autotune_probe_warmup: int,
        autotune_probe_repeats: int,
        operator_version: str,
    ) -> None:
        if selection_mode not in {"planner_default", "planner_level", "final"}:
            raise ValueError(f"Unsupported selection_mode={selection_mode!r}.")

        self.x = x
        self.spectral = spectral
        self.skip = skip
        self.basis = basis
        self.apply_gelu = bool(apply_gelu)
        self.selection_mode = str(selection_mode)
        self.device = x.device
        self.autotune_probe_warmup = int(autotune_probe_warmup)
        self.autotune_probe_repeats = int(autotune_probe_repeats)
        self.operator_version = str(operator_version)

        self.batch_size = int(x.shape[0])
        self.in_channels = int(spectral.weights1.shape[0])
        self.out_channels = int(spectral.weights1.shape[1])
        self.height = int(basis.height)
        self.width = int(basis.width)
        self.modes_h = int(basis.modes1)
        self.modes_w = int(basis.modes2)

        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError("Packed complex weights are required for AutoSpectral layer auto backend.")
        self.packed_weight = packed.w_complex.contiguous()

        self.rule_set = PlannerRuleSet.load(planner_rules)
        self.planner = AutoSpectralPlanner(rule_set=self.rule_set)
        self.autotuner = AutoSpectralAutoTuner(
            AutoTuneConfig(
                max_probe_candidates=int(max_probe_candidates),
                force_probe_without_wisdom=False,
                enable_family_local_tuning=True,
                max_family_local_probe_candidates=int(max_family_local_probe_candidates),
            )
        )
        self.device_caps = detect_device_caps(self.device)

        self._hybrid_runner_cache: dict[tuple[Any, ...], HybridSpectralBlockRunner] = {}
        self._native_op_cache: dict[tuple[Any, ...], NativeHighKSpectralLibrarySkipOp] = {}
        self._separable_op_cache: dict[tuple[Any, ...], ExperimentalSeparableFFTLibrarySkipOp] = {}
        self._selected_candidate: Any | None = None
        self._metadata: dict[str, Any] = {}

    def _candidate_key(self, candidate: Any) -> tuple[Any, ...]:
        return candidate.key_parts()

    def _chunk_slices(self, candidate: Any) -> list[tuple[int, int]]:
        chunk_size = int(getattr(candidate, "batch_chunk_size", 0) or 0)
        if chunk_size <= 0 or chunk_size >= self.batch_size:
            return [(0, self.batch_size)]
        slices: list[tuple[int, int]] = []
        for start in range(0, self.batch_size, chunk_size):
            end = min(self.batch_size, start + chunk_size)
            slices.append((start, end))
        return slices

    def _execution_meta(self, candidate: Any) -> dict[str, int]:
        slices = self._chunk_slices(candidate)
        first = slices[0]
        return {
            "execution_batch_chunk_size": int(first[1] - first[0]) if len(slices) > 1 else 0,
            "execution_num_chunks": int(len(slices)),
        }

    @staticmethod
    def _candidate_family_group(candidate: Any) -> str:
        family = str(getattr(candidate, "backend_family", ""))
        if "native_highk_library_skip" in family:
            return "native_highk_library_skip"
        if "full_fft" in family:
            return "full_fft"
        if "hybrid_fft_gather" in family:
            return "hybrid_fft_gather"
        if "fft_fused_gather" in family:
            return "fft_fused_gather"
        return family

    def _benchmark_safe_candidate(self, planner_result: Any, candidate: Any) -> tuple[Any, bool]:
        if int(getattr(candidate, "batch_chunk_size", 0) or 0) <= 0:
            return candidate, False

        candidate_group = self._candidate_family_group(candidate)
        for row in planner_result.fallback_chain:
            row_candidate = row.candidate
            if int(getattr(row_candidate, "batch_chunk_size", 0) or 0) > 0:
                continue
            if self._candidate_family_group(row_candidate) == candidate_group:
                return row_candidate, True

        for row in planner_result.fallback_chain:
            row_candidate = row.candidate
            if int(getattr(row_candidate, "batch_chunk_size", 0) or 0) <= 0:
                return row_candidate, True
        return candidate, False

    def _release_candidate_runtime_artifacts(self, candidate: Any | None = None) -> None:
        if candidate is None:
            self._hybrid_runner_cache.clear()
            self._native_op_cache.clear()
            self._separable_op_cache.clear()
        else:
            candidate_key = self._candidate_key(candidate)
            self._hybrid_runner_cache.pop(candidate_key, None)
            self._separable_op_cache.pop(candidate_key, None)
            self._native_op_cache = {
                key: value
                for key, value in self._native_op_cache.items()
                if key[: len(candidate_key)] != candidate_key
            }
        gc.collect()
        clear_global_cuda_caches(self.device)

    def _workload(self) -> WorkloadSpec:
        return WorkloadSpec(
            batch_size=int(self.batch_size),
            cin=int(self.in_channels),
            cout=int(self.out_channels),
            height=int(self.height),
            width=int(self.width),
            padded_height=int(self.height),
            padded_width=int(self.width),
            modes_h=int(self.modes_h),
            modes_w=int(self.modes_w),
            dtype="fp32",
            exact_mode=True,
            workload="fno_spectral_block_layer",
        )

    def _run_full_fft(self, x: torch.Tensor) -> torch.Tensor:
        out = self.spectral(x) + self.skip(x)
        if self.apply_gelu:
            out = torch.nn.functional.gelu(out)
        return out

    def _make_hybrid_runner(self, candidate: Any) -> HybridSpectralBlockRunner:
        key = self._candidate_key(candidate)
        cached = self._hybrid_runner_cache.get(key)
        if cached is not None:
            return cached
        family = str(getattr(candidate, "backend_family", ""))
        inverse_policy = "cuda_irfft2"
        if str(getattr(candidate, "inverse_backend", "auto")) == "direct_idft":
            inverse_policy = "direct"
        gather_impl = "cufft_fused_gather" if family.startswith("fft_fused_gather") else "torch_fft"
        direct_bmm_layout_gather: bool | str = "off"
        if family.startswith("fft_fused_gather"):
            direct_bmm_layout_gather = True
        fused_gather_mul = family == "fft_fused_gather_mul_cuda_irfft2"
        runner = HybridSpectralBlockRunner(
            basis=self.basis,
            gather_impl=gather_impl,
            spectral_mul_impl="bmm_complex",
            spectral_mode_layout="bmm_batched",
            inverse_backend_policy=inverse_policy,
            overlap_skip=False,
            fuse_skip_in_idft_epilogue=False,
            fuse_skip_conv_in_idft_epilogue=False,
            direct_idft_skip_conv_epilogue=False,
            direct_bmm_layout_gather=direct_bmm_layout_gather,
            fused_gather_mul=fused_gather_mul,
        )
        self._hybrid_runner_cache[key] = runner
        return runner

    def _run_hybrid(self, candidate: Any, x: torch.Tensor) -> torch.Tensor:
        runner = self._make_hybrid_runner(candidate)
        return runner.run_block(x, spectral=self.spectral, skip=self.skip, apply_gelu=self.apply_gelu)

    def _make_native_op(self, candidate: Any, actual_batch_size: int) -> NativeHighKSpectralLibrarySkipOp:
        key = self._candidate_key(candidate) + (int(actual_batch_size),)
        cached = self._native_op_cache.get(key)
        if cached is not None:
            return cached
        inverse_backend = str(getattr(candidate, "inverse_backend", "auto"))
        inverse_policy = "fixed"
        if inverse_backend == "auto":
            inverse_backend = "cufft_c2r"
            inverse_policy = "auto"
        op = NativeHighKSpectralLibrarySkipOp(
            batch_size=int(actual_batch_size),
            in_channels=int(self.in_channels),
            out_channels=int(self.out_channels),
            basis=self.basis,
            device=self.device,
            highk_gather_impl=str(getattr(candidate, "gather_impl", "auto")),
            highk_scatter_impl=str(getattr(candidate, "scatter_impl", "auto")),
            inverse_backend=inverse_backend,
            inverse_backend_policy=inverse_policy,
            overlap_skip=False,
            skip_conv_impl=str(getattr(candidate, "skip_conv_impl", "auto")),
            tail_epilogue_impl=str(getattr(candidate, "tail_epilogue_impl", "auto")),
        )
        self._native_op_cache[key] = op
        return op

    def _run_native(self, candidate: Any, x: torch.Tensor) -> torch.Tensor:
        outputs: list[torch.Tensor] = []
        for start, end in self._chunk_slices(candidate):
            if start == 0 and end == int(x.shape[0]):
                x_chunk = x
            else:
                x_chunk = x[start:end].contiguous()
            op = self._make_native_op(candidate, int(x_chunk.shape[0]))
            out = op(
                x_chunk,
                self.packed_weight,
                skip_weight=self.skip.weight,
                skip_bias=self.skip.bias,
                apply_gelu=self.apply_gelu,
            )
            outputs.append(out)
        if len(outputs) == 1:
            return outputs[0]
        return torch.cat(outputs, dim=0)

    def _make_separable_op(self, candidate: Any) -> ExperimentalSeparableFFTLibrarySkipOp:
        key = self._candidate_key(candidate)
        cached = self._separable_op_cache.get(key)
        if cached is not None:
            return cached
        op = ExperimentalSeparableFFTLibrarySkipOp(
            batch_size=int(self.batch_size),
            in_channels=int(self.in_channels),
            out_channels=int(self.out_channels),
            basis=self.basis,
            device=self.device,
            skip_conv_impl=str(getattr(candidate, "skip_conv_impl", "auto")),
            tail_epilogue_impl=str(getattr(candidate, "tail_epilogue_impl", "flat")),
        )
        self._separable_op_cache[key] = op
        return op

    def _run_separable(self, candidate: Any, x: torch.Tensor) -> torch.Tensor:
        op = self._make_separable_op(candidate)
        return op(
            x,
            self.packed_weight,
            skip_weight=self.skip.weight,
            skip_bias=self.skip.bias,
            apply_gelu=self.apply_gelu,
        )

    def run_candidate(self, candidate: Any) -> torch.Tensor:
        family = str(getattr(candidate, "backend_family"))
        if family in {"full_fft", "safe_full_fft_chunked"}:
            outputs: list[torch.Tensor] = []
            for start, end in self._chunk_slices(candidate):
                outputs.append(self._run_full_fft(self.x[start:end].contiguous()))
            return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        if family == "hybrid_fft_gather":
            return self._run_hybrid(candidate, self.x)
        if family in {"fft_fused_gather_cuda_irfft2", "fft_fused_gather_mul_cuda_irfft2"}:
            return self._run_hybrid(candidate, self.x)
        if family in {
            "native_highk_library_skip",
            "native_highk_library_skip_chunked",
            "padded_exec_native_highk_library_skip",
            "padded_exec_native_highk_library_skip_chunked",
        }:
            return self._run_native(candidate, self.x)
        if family == "experimental_separable_fft_library_skip":
            return self._run_separable(candidate, self.x)
        raise ValueError(f"Unsupported backend family in AutoSpectral layer auto block: {family}")

    def _probe_runner(self, planner_result: Any, candidate: Any) -> float:
        del planner_result
        try:
            with torch.no_grad():
                for _ in range(max(self.autotune_probe_warmup, 0)):
                    _ = self.run_candidate(candidate)
            torch.cuda.synchronize()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            with torch.no_grad():
                for _ in range(max(self.autotune_probe_repeats, 1)):
                    _ = self.run_candidate(candidate)
            end_event.record()
            torch.cuda.synchronize()
            return float(start_event.elapsed_time(end_event)) / float(max(self.autotune_probe_repeats, 1))
        finally:
            self._release_candidate_runtime_artifacts(candidate)

    def _resolve_selection(self) -> None:
        if self._selected_candidate is not None:
            return

        planner_result = self.planner.plan(self._workload(), self.device_caps)
        planner_default_candidate, planner_default_demoted = self._benchmark_safe_candidate(
            planner_result,
            planner_result.selected.candidate,
        )

        planner_level_decision = None
        family_local_decision = None
        final_candidate = planner_default_candidate
        final_mode = "planner_default"
        planner_level_demoted = False
        family_local_demoted = False

        if self.selection_mode in {"planner_level", "final"}:
            planner_level_decision = self.autotuner.choose(
                planner_result=planner_result,
                operator_version=f"{self.operator_version}__planner_level",
                wisdom_cache=None,
                probe_runner=self._probe_runner,
            )
            final_candidate, planner_level_demoted = self._benchmark_safe_candidate(
                planner_result,
                planner_level_decision.selected_candidate,
            )
            final_mode = str(planner_level_decision.mode)

        if self.selection_mode == "final" and planner_level_decision is not None:
            family_local_decision = self.autotuner.choose_family_local(
                planner_result=planner_result,
                planner_decision=planner_level_decision,
                operator_version=f"{self.operator_version}__family_local",
                wisdom_cache=None,
                probe_runner=self._probe_runner,
            )
            if family_local_decision.selected_candidate is not None:
                final_candidate, family_local_demoted = self._benchmark_safe_candidate(
                    planner_result,
                    family_local_decision.selected_candidate,
                )
                final_mode = str(family_local_decision.mode)

        self._selected_candidate = final_candidate
        execution_meta = self._execution_meta(final_candidate)
        self._metadata = {
            "selection_mode": self.selection_mode,
            "planner_result": planner_result.summary_dict(),
            "planner_selected_candidate": asdict(planner_default_candidate),
            "planner_selected_candidate_raw": asdict(planner_result.selected.candidate),
            "planner_selected_candidate_demoted_from_chunked": bool(planner_default_demoted),
            "planner_autotune_required": bool(planner_result.autotune_required),
            "planner_fallback_chain": [asdict(row.candidate) for row in planner_result.fallback_chain],
            "planner_level_mode": None if planner_level_decision is None else str(planner_level_decision.mode),
            "planner_level_selected_candidate": (
                None if planner_level_decision is None else asdict(final_candidate if self.selection_mode in {"planner_level", "final"} and planner_level_demoted and family_local_decision is None else planner_level_decision.selected_candidate)
            ),
            "planner_level_selected_candidate_raw": (
                None if planner_level_decision is None else asdict(planner_level_decision.selected_candidate)
            ),
            "planner_level_selected_candidate_demoted_from_chunked": bool(planner_level_demoted),
            "planner_level_measurements": (
                []
                if planner_level_decision is None
                else [
                    {
                        "candidate": asdict(row.candidate),
                        "measured_latency_ms": float(row.measured_latency_ms),
                        "source": str(row.source),
                        "notes": row.notes,
                    }
                    for row in planner_level_decision.measurements
                ]
            ),
            "family_local_mode": None if family_local_decision is None else str(family_local_decision.mode),
            "family_local_selected_candidate": (
                None
                if family_local_decision is None or family_local_decision.selected_candidate is None
                else asdict(final_candidate if family_local_demoted else family_local_decision.selected_candidate)
            ),
            "family_local_selected_candidate_raw": (
                None
                if family_local_decision is None or family_local_decision.selected_candidate is None
                else asdict(family_local_decision.selected_candidate)
            ),
            "family_local_selected_candidate_demoted_from_chunked": bool(family_local_demoted),
            "family_local_measurements": (
                []
                if family_local_decision is None
                else [
                    {
                        "candidate": asdict(row.candidate),
                        "measured_latency_ms": float(row.measured_latency_ms),
                        "source": str(row.source),
                        "notes": row.notes,
                    }
                    for row in family_local_decision.measurements
                ]
            ),
            "final_selection_mode": final_mode,
            "final_selected_candidate": asdict(final_candidate),
            "final_selected_candidate_demoted_from_chunked": bool(
                planner_default_demoted or planner_level_demoted or family_local_demoted
            ),
            "final_selected_backend_family": str(final_candidate.backend_family),
            "execution_batch_chunk_size": int(execution_meta["execution_batch_chunk_size"]),
            "execution_num_chunks": int(execution_meta["execution_num_chunks"]),
            "cuda_device": torch.cuda.get_device_name(self.device),
        }

    def benchmark_metadata(self) -> dict[str, Any]:
        self._resolve_selection()
        return dict(self._metadata)

    def cleanup(self) -> None:
        self._release_candidate_runtime_artifacts(None)

    def __call__(self) -> torch.Tensor:
        self._resolve_selection()
        return self.run_candidate(self._selected_candidate)


def parse_int_list(text: str) -> list[int]:
    values: list[int] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        value = int(chunk)
        if value <= 0:
            raise ValueError(f"Expected positive integer, got {value}.")
        values.append(value)
    if not values:
        raise ValueError("Expected at least one integer.")
    return values


def parse_str_list(text: str) -> list[str]:
    values = [chunk.strip() for chunk in text.split(",") if chunk.strip()]
    if not values:
        raise ValueError("Expected at least one string.")
    return values


def parse_fft_shapes(text: str | None, fallback_fft_sizes: list[int]) -> list[tuple[int, int]]:
    if text is None or not text.strip():
        return [(int(size), int(size)) for size in fallback_fft_sizes]
    shapes: list[tuple[int, int]] = []
    for chunk in text.split(","):
        value = chunk.strip().lower()
        if not value:
            continue
        if "x" in value:
            height_text, width_text = value.split("x", 1)
            height = int(height_text)
            width = int(width_text)
        else:
            height = width = int(value)
        if height <= 0 or width <= 0:
            raise ValueError(f"Expected positive FFT shape, got {chunk!r}.")
        shapes.append((height, width))
    if not shapes:
        raise ValueError("Expected at least one FFT shape.")
    return shapes


def resolve_mode_pairs(
    *,
    modes: list[int],
    modes_h: list[int] | None,
    modes_w: list[int] | None,
) -> list[tuple[int, int]]:
    """Return explicit (Kh, Kw) pairs while preserving the legacy K sweep."""

    if modes_h is None and modes_w is None:
        return [(value, value) for value in modes]
    if modes_h is None or modes_w is None:
        raise ValueError("`--modes-h` and `--modes-w` must be provided together.")
    return [(kh, kw) for kh in modes_h for kw in modes_w]


def valid_modes_for_fft_shape(
    height: int,
    width: int,
    modes_h: int,
    modes_w: int,
) -> bool:
    return 0 < 2 * modes_h <= height and 0 < modes_w <= (width // 2 + 1)


def compare_outputs(ref: torch.Tensor, cand: torch.Tensor) -> dict[str, float]:
    diff = (cand - ref).reshape(ref.shape[0], -1)
    base = ref.reshape(ref.shape[0], -1)
    rel = torch.linalg.vector_norm(diff, dim=1) / torch.linalg.vector_norm(base, dim=1).clamp_min(1e-12)
    return {
        "mean_rel_l2": float(rel.mean().item()),
        "max_rel_l2": float(rel.max().item()),
        "max_abs": float((cand - ref).abs().max().item()),
    }


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return float("nan")
    if len(ordered) == 1:
        return ordered[0]
    position = max(0.0, min(1.0, float(q))) * float(len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - float(lower)
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


class CudaClockConditioner:
    """Raise the GPU to a repeatable active clock state outside timed regions."""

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
        self.a = torch.ones(
            (self.matrix_size, self.matrix_size), device=device, dtype=torch.float32
        )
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
        self.repeats = max(1, min(2_000, int(math.ceil(self.target_ms / max(self.probe_ms, 1e-6)))))

    def __call__(self) -> None:
        if self.repeats <= 0:
            return
        assert self.a is not None and self.b is not None and self.output is not None
        for _ in range(self.repeats):
            torch.mm(self.a, self.b, out=self.output)
        torch.cuda.synchronize(self.device)

    def metadata(self) -> dict[str, float | int]:
        return {
            "target_ms": self.target_ms,
            "matrix_size": self.matrix_size,
            "probe_ms": self.probe_ms,
            "repeats": self.repeats,
        }


def benchmark_cuda_callable(
    fn: Callable[[], torch.Tensor],
    warmup: int,
    runs: int,
    target_ms: float,
    min_repeats: int,
    max_repeats: int,
    conditioning_ms: float = 0.0,
    clock_conditioner: Callable[[], None] | None = None,
    steady_warmup_runs: int = 0,
) -> dict[str, Any]:
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()

    if clock_conditioner is not None:
        clock_conditioner()
    probe_iters = min_repeats
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(probe_iters):
        _ = fn()
    end.record()
    torch.cuda.synchronize()
    probe_ms_per_call = float(start.elapsed_time(end)) / float(probe_iters)

    conditioning_repeats = 0
    if conditioning_ms > 0.0:
        conditioning_repeats = max(
            min_repeats,
            min(20_000, int(math.ceil(conditioning_ms / max(probe_ms_per_call, 1e-6)))),
        )
        for _ in range(conditioning_repeats):
            _ = fn()
        torch.cuda.synchronize()

        # Re-estimate only after clocks, graph replay, and library state have
        # reached the same steady condition for every backend.
        if clock_conditioner is not None:
            clock_conditioner()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(probe_iters):
            _ = fn()
        end.record()
        torch.cuda.synchronize()
        probe_ms_per_call = float(start.elapsed_time(end)) / float(probe_iters)
    repeats = max(min_repeats, min(max_repeats, int(round(target_ms / max(probe_ms_per_call, 1e-6)))))

    for _ in range(max(0, int(steady_warmup_runs))):
        if clock_conditioner is not None:
            clock_conditioner()
        for _ in range(repeats):
            _ = fn()
        torch.cuda.synchronize()

    rows: list[float] = []
    wall_rows: list[float] = []
    for _ in range(runs):
        if clock_conditioner is not None:
            clock_conditioner()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()
        start.record()
        for _ in range(repeats):
            _ = fn()
        end.record()
        torch.cuda.synchronize()
        total_ms = float(start.elapsed_time(end))
        rows.append(total_ms / float(repeats))
        wall_rows.append((time.perf_counter() - wall_start) * 1000.0 / float(repeats))

    mean_ms = float(statistics.fmean(rows))
    std_ms = float(statistics.pstdev(rows)) if len(rows) > 1 else 0.0
    return {
        "probe_ms_per_call": probe_ms_per_call,
        "conditioning_ms": float(conditioning_ms),
        "conditioning_repeats": float(conditioning_repeats),
        "gpu_clock_conditioned": bool(clock_conditioner is not None),
        "steady_warmup_runs": int(steady_warmup_runs),
        "repeats": float(repeats),
        "median_ms": float(statistics.median(rows)),
        "mean_ms": mean_ms,
        "min_ms": float(min(rows)),
        "max_ms": float(max(rows)),
        "p10_ms": _quantile(rows, 0.10),
        "p90_ms": _quantile(rows, 0.90),
        "std_ms": std_ms,
        "cv_pct": 100.0 * std_ms / max(mean_ms, 1.0e-12),
        "samples_ms": [float(value) for value in rows],
        "median_wall_ms": float(statistics.median(wall_rows)),
        "wall_samples_ms": [float(value) for value in wall_rows],
    }


def capture_cuda_graph(
    fn: Callable[[], torch.Tensor],
    *,
    warmup: int,
    device: torch.device,
) -> tuple[Callable[[], torch.Tensor], torch.Tensor]:
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(max(warmup, 1)):
            static_output = fn()
    torch.cuda.current_stream(device).wait_stream(side_stream)
    torch.cuda.synchronize()

    graph_configurer = getattr(fn, "configure_cuda_graph", None)
    try:
        graph = torch.cuda.CUDAGraph(keep_graph=callable(graph_configurer))
    except TypeError as exc:
        # PyTorch 2.5 and earlier expose only the no-argument constructor and
        # do not allow deferred graph instantiation.  Plain CUDA-graph capture
        # remains semantically identical for every mainline backend.  Reject
        # only experimental callables that explicitly require post-capture
        # graph-node configuration instead of failing all vendor/mainline runs.
        if callable(graph_configurer):
            raise RuntimeError(
                "This backend requires deferred CUDA-graph configuration, "
                "which is unavailable in the installed PyTorch version."
            ) from exc
        graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        static_output = fn()
    torch.cuda.synchronize()
    if callable(graph_configurer):
        graph_configurer(graph.raw_cuda_graph())
        graph.instantiate()

    def replay() -> torch.Tensor:
        graph.replay()
        return static_output

    return replay, static_output


def build_point(
    batch_size: int,
    in_channels: int,
    out_channels: int,
    height: int,
    width: int,
    modes_h: int,
    modes_w: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, SpectralConv2d, nn.Conv2d]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    x = torch.randn(batch_size, in_channels, height, width, generator=gen, dtype=torch.float32).to(device)
    spectral = SpectralConv2d(in_channels, out_channels, modes_h, modes_w).to(device)
    skip = nn.Conv2d(in_channels, out_channels, kernel_size=1).to(device)
    spectral.requires_grad_(False)
    skip.requires_grad_(False)
    spectral.eval()
    skip.eval()
    return x, spectral, skip


def resolve_channel_pairs(
    *,
    channels: list[int],
    in_channels: list[int] | None,
    out_channels: list[int] | None,
) -> list[tuple[int, int]]:
    if in_channels is None and out_channels is None:
        return [(value, value) for value in channels]
    if in_channels is None or out_channels is None:
        raise ValueError("`--in-channels` and `--out-channels` must be provided together.")
    pairs: list[tuple[int, int]] = []
    for cin in in_channels:
        for cout in out_channels:
            pairs.append((cin, cout))
    return pairs


def make_backend_callable(
    backend: str,
    *,
    x: torch.Tensor,
    spectral: SpectralConv2d,
    skip: nn.Conv2d,
    basis: DFTBasis2D,
    apply_gelu: bool,
    vendor_pack_impl: str,
    vendor_skip_conv_impl: str,
    native_gather_impl: str,
    native_scatter_impl: str,
    native_inverse_backend_policy: str,
    native_overlap_skip: bool,
    native_skip_conv_impl: str,
    native_tail_epilogue_impl: str,
    autospectral_planner_rules: Path,
    autospectral_max_probe_candidates: int,
    autospectral_max_family_local_probe_candidates: int,
    autospectral_autotune_probe_warmup: int,
    autospectral_autotune_probe_repeats: int,
    autospectral_operator_version: str,
    pairwise_selector_coefficients: Path,
    execution_overrides: dict[str, Any] | None = None,
) -> Callable[[], torch.Tensor]:
    low42_policy_backend = None
    if backend == "experimental_low42_static_v1":
        batch, cin, height, width = map(int, x.shape)
        cout = int(spectral.weights1.shape[1])
        kh, kw = map(int, spectral.weights1.shape[-2:])
        if batch == 1:
            if cin == 128 and cout == 32 and kh == 64 and kw == 64:
                backend = "native_highk_library_skip_mm_out_cublaslt_algo1_overlap_after_frontend_graph_l2p18"
            elif cin <= 128 and cin >= 64 and cout >= 64:
                backend = "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_u8_l2p18_overlap_after_frontend"
            elif cin >= 256:
                backend = "native_highk_library_skip_cublaslt_skip_gemv_bs1_oc2_cg_u8_sm16_spectral_first"
            else:
                backend = "native_highk_library_skip_mm_out_overlap_after_frontend"
        elif 1 < batch <= 4:
            backend = "native_highk_library_skip_bsmall"
        else:
            backend = "native_highk_library_skip_force_gemm_cublaslt_strided"
        low42_policy_backend = backend
    graph_l2_requested_backend = backend
    for tail_suffix, tail_impl in (("__tailv1", "channel_vec1"), ("__tailv2", "channel_vec2"), ("__tailv4", "channel_vec4")):
        if backend.endswith(tail_suffix):
            backend = backend[:-len(tail_suffix)]
            native_tail_epilogue_impl = tail_impl
            break
    cta_unroll_override = None
    if backend.endswith("__cta128"):
        backend = backend[:-len("__cta128")]
        cta_unroll_override = 64
    elif backend.endswith("__cta32"):
        backend = backend[:-len("__cta32")]
        cta_unroll_override = 128
    kernel_l2_window_bytes = None
    if backend.startswith("native_highk_library_skip_") and "__spectral_l2p" in backend:
        backend, window_text = backend.rsplit("__spectral_l2p", 1)
        if not window_text.isdigit() or not 1 <= int(window_text) <= 25:
            raise ValueError("Experimental spectral L2 window must be 1--25 MiB.")
        kernel_l2_window_bytes = int(window_text) << 20
    graph_l2_window_bytes = None
    if backend.startswith("native_highk_library_skip_") and "_graph_l2p" in backend:
        backend, window_text = backend.rsplit("_graph_l2p", 1)
        if not window_text.isdigit() or not 1 <= int(window_text) <= 25:
            raise ValueError("Experimental graph L2 window must be 1--25 MiB.")
        graph_l2_window_bytes = int(window_text) << 20

    def attach_metadata(
        fn: Callable[[], torch.Tensor],
        metadata_getter: Callable[[], dict[str, Any]],
    ) -> Callable[[], torch.Tensor]:
        setattr(fn, "benchmark_metadata", metadata_getter)
        return fn

    def current_shape() -> FNOShape:
        modes_h = int(spectral.weights1.shape[-2])
        modes_w = int(spectral.weights1.shape[-1])
        return FNOShape(
            batch_size=int(x.shape[0]),
            in_channels=int(spectral.weights1.shape[0]),
            out_channels=int(spectral.weights1.shape[1]),
            height=int(x.shape[-2]),
            width=int(x.shape[-1]),
            modes=min(modes_h, modes_w),
            exact_fp32=True,
        )

    paper_boundary_ablations = {
        "paper_ablate_forward_bridge": ("native_tiled", "aten_copy", False),
        "paper_ablate_inverse_bridge": ("aten_copy", "native_memset_scatter", False),
        "paper_ablate_both_boundaries": ("native_tiled", "native_memset_scatter", False),
        "paper_ablate_both_boundaries_fused_endpoint": (
            "native_tiled",
            "native_memset_scatter",
            True,
        ),
    }
    if backend in paper_boundary_ablations:
        gather_impl, scatter_impl, fuse_endpoint = paper_boundary_ablations[backend]
        block = VendorLibraryReferenceBlock(
            spectral=spectral,
            skip=skip,
            batch_size=int(x.shape[0]),
            basis=basis,
            apply_gelu=apply_gelu,
            pack_impl="aten_copy",
            skip_conv_impl="cudnn_out",
            gather_impl=gather_impl,
            scatter_impl=scatter_impl,
            fuse_endpoint=fuse_endpoint,
        )

        def paper_boundary_ablation_metadata() -> dict[str, Any]:
            return {
                "backend_family": backend,
                "paper_composition": "regular_mechanism_ablation",
                "paper_delegate_backend": "vendor_reference_block",
                "paper_guard_reason": "forced_mechanism_ablation",
                "paper_reuse_enabled": False,
                "paper_truncation_enabled": False,
                "runtime_gather_impl": gather_impl,
                "runtime_scatter_impl": scatter_impl,
                "resolved_skip_conv_impl": "cudnn_out",
                "tail_epilogue_impl": "fused_flat" if fuse_endpoint else "aten_separate",
                "tail_has_bias_fused": bool(fuse_endpoint and skip.bias is not None),
            }

        return attach_metadata(lambda: block(x), paper_boundary_ablation_metadata)

    paper_compositions = {
        PAPER_BACKEND_REGULAR: (
            "regular",
            "native_highk_library_skip_force_gemm",
            "tiled32x8",
            "memset_scatter",
        ),
        PAPER_BACKEND_CORNER_REUSE: (
            "corner_reuse",
            "native_highk_library_skip_bsmall",
            "tiled32x8",
            "memset_scatter",
        ),
        PAPER_BACKEND_CORNER_TRUNCATION: (
            "corner_truncation",
            "experimental_separable_fft_library_skip",
            "tiled32x8",
            "memset_scatter",
        ),
        PAPER_BACKEND_CORNER_COMBINED: (
            "corner_combined",
            "experimental_separable_fft_library_skip_bsmall",
            "tiled32x8",
            "memset_scatter",
        ),
    }
    if backend in paper_compositions:
        composition, delegate_backend, gather_impl, scatter_impl = paper_compositions[backend]
        delegate = make_backend_callable(
            delegate_backend,
            execution_overrides=execution_overrides,
            x=x,
            spectral=spectral,
            skip=skip,
            basis=basis,
            apply_gelu=apply_gelu,
            vendor_pack_impl=vendor_pack_impl,
            vendor_skip_conv_impl=vendor_skip_conv_impl,
            native_gather_impl=gather_impl,
            native_scatter_impl=scatter_impl,
            native_inverse_backend_policy="fixed",
            native_overlap_skip=False,
            native_skip_conv_impl="cudnn_out_fused_bias",
            native_tail_epilogue_impl="flat",
            autospectral_planner_rules=autospectral_planner_rules,
            autospectral_max_probe_candidates=autospectral_max_probe_candidates,
            autospectral_max_family_local_probe_candidates=autospectral_max_family_local_probe_candidates,
            autospectral_autotune_probe_warmup=autospectral_autotune_probe_warmup,
            autospectral_autotune_probe_repeats=autospectral_autotune_probe_repeats,
            autospectral_operator_version=autospectral_operator_version,
            pairwise_selector_coefficients=pairwise_selector_coefficients,
        )
        delegate_meta_getter = getattr(delegate, "benchmark_metadata", None)

        def paper_composition_metadata() -> dict[str, Any]:
            delegate_meta = delegate_meta_getter() if callable(delegate_meta_getter) else {}
            out = dict(delegate_meta)
            out["delegate_backend_family"] = delegate_meta.get("backend_family")
            out.update(
                {
                    "backend_family": backend,
                    "paper_composition": composition,
                    "paper_delegate_backend": delegate_backend,
                    "paper_guard_reason": "forced_composition",
                    "paper_reuse_enabled": composition in {"corner_reuse", "corner_combined"},
                    "paper_truncation_enabled": composition in {"corner_truncation", "corner_combined"},
                }
            )
            return out

        return attach_metadata(delegate, paper_composition_metadata)

    if backend in {
        "paper_fnobridge_static",
        "paper_fnobridge_static_v2",
        "paper_fnobridge_static_v3",
        "experimental_fnobridge_switches_v1",
        "experimental_fnobridge_switches_projection_v1",
        "experimental_fnobridge_switches_projection_only_v1",
        "experimental_fnobridge_switches_overlap_only_v1",
        "experimental_fnobridge_switches_smallfront_v1",
        "experimental_fnobridge_switches_priority_v1",
        "experimental_fnobridge_switches_priority24_v1",
        "experimental_fnobridge_switches_clear_v1",
        "experimental_fnobridge_switches_frozen_complement_v1",
        "experimental_fnobridge_switches_complement_nolt_v1",
        "experimental_fnobridge_switches_complement_noclear_v1",
        "experimental_fnobridge_switches_complement_guard_v2",
    }:
        paper_static_version = (
            3
            if backend == "paper_fnobridge_static_v3" or backend.startswith("experimental_fnobridge_switches_")
            else (2 if backend == "paper_fnobridge_static_v2" else 1)
        )
        paper_v2_enabled = paper_static_version == 2
        paper_v3_enabled = paper_static_version == 3
        shape = current_shape()
        paper_v2_rule_applied = paper_v2_enabled and bs1_lowk_v2_predicate(shape)
        paper_v3_rule_applied = paper_v3_enabled and bs1_lowk_v3_predicate(shape)
        decision = (
            select_fnobridge_composition_v3(shape)
            if paper_v3_enabled
            else (
                select_fnobridge_composition_v2(shape)
                if paper_v2_enabled
                else select_fnobridge_composition(shape)
            )
        )
        switch_plan = None
        if backend.startswith("experimental_fnobridge_switches_"):
            from experiments.fno_paper_darcy.fnobridge_execution_switches import ExecutionSwitches, select_execution_plan
            switch_plan = select_execution_plan(shape, ExecutionSwitches(
                specialized_projection=backend in {"experimental_fnobridge_switches_projection_v1",
                    "experimental_fnobridge_switches_projection_only_v1", "experimental_fnobridge_switches_overlap_only_v1"},
                spatial_mm=backend != "experimental_fnobridge_switches_overlap_only_v1",
                overlap=backend != "experimental_fnobridge_switches_projection_only_v1",
                full_inverse_clear=backend in {"experimental_fnobridge_switches_clear_v1", "experimental_fnobridge_switches_frozen_complement_v1",
                    "experimental_fnobridge_switches_complement_nolt_v1", "experimental_fnobridge_switches_complement_guard_v2"},
                corner_overlap=backend in {"experimental_fnobridge_switches_frozen_complement_v1",
                    "experimental_fnobridge_switches_complement_nolt_v1", "experimental_fnobridge_switches_complement_noclear_v1",
                    "experimental_fnobridge_switches_complement_guard_v2"},
                large_batch_cublaslt=backend != "experimental_fnobridge_switches_complement_nolt_v1",
                guard_full_inverse_clear=backend == "experimental_fnobridge_switches_complement_guard_v2",
                small_full_frontend=backend == "experimental_fnobridge_switches_smallfront_v1",
                spectral_priority=backend in {"experimental_fnobridge_switches_priority_v1", "experimental_fnobridge_switches_priority24_v1"},
                priority_sm_target=24 if backend == "experimental_fnobridge_switches_priority24_v1" else 16))
            assert switch_plan.base == decision
            execution_overrides = switch_plan.overrides
        # The frozen B=1 candidate matrices used the zero-mode-slab inverse
        # placement.  Keep that implementation choice inside each versioned
        # backend so behavior does not depend on a benchmark-wide CLI flag.
        delegate_native_scatter_impl = (
            "zero_mode_slab"
            if paper_v2_rule_applied or paper_v3_rule_applied
            else native_scatter_impl
        )
        delegate = make_backend_callable(
            decision.delegate_backend,
            execution_overrides=execution_overrides,
            x=x,
            spectral=spectral,
            skip=skip,
            basis=basis,
            apply_gelu=apply_gelu,
            vendor_pack_impl=vendor_pack_impl,
            vendor_skip_conv_impl=vendor_skip_conv_impl,
            native_gather_impl=native_gather_impl,
            native_scatter_impl=delegate_native_scatter_impl,
            native_inverse_backend_policy=native_inverse_backend_policy,
            native_overlap_skip=native_overlap_skip,
            native_skip_conv_impl=native_skip_conv_impl,
            native_tail_epilogue_impl=native_tail_epilogue_impl,
            autospectral_planner_rules=autospectral_planner_rules,
            autospectral_max_probe_candidates=autospectral_max_probe_candidates,
            autospectral_max_family_local_probe_candidates=autospectral_max_family_local_probe_candidates,
            autospectral_autotune_probe_warmup=autospectral_autotune_probe_warmup,
            autospectral_autotune_probe_repeats=autospectral_autotune_probe_repeats,
            autospectral_operator_version=autospectral_operator_version,
            pairwise_selector_coefficients=pairwise_selector_coefficients,
        )
        delegate_meta_getter = getattr(delegate, "benchmark_metadata", None)

        def paper_fnobridge_static_metadata() -> dict[str, Any]:
            delegate_meta = delegate_meta_getter() if callable(delegate_meta_getter) else {}
            out = dict(delegate_meta)
            out["delegate_backend_family"] = delegate_meta.get("backend_family")
            out.update(
                {
                    "backend_family": backend,
                    "paper_composition": decision.composition,
                    "paper_delegate_backend": decision.delegate_backend,
                    "paper_guard_reason": decision.reason,
                    "paper_reuse_enabled": decision.reuse_enabled,
                    "paper_truncation_enabled": decision.truncation_enabled,
                    "paper_v2_enabled": paper_v2_enabled,
                    "paper_v2_rule_applied": paper_v2_rule_applied,
                    "paper_v3_enabled": paper_v3_enabled,
                    "paper_v3_rule_applied": paper_v3_rule_applied,
                    "paper_static_version": paper_static_version,
                    "execution_switches": None if switch_plan is None else switch_plan.overrides,
                    "execution_switch_reasons": None if switch_plan is None else switch_plan.reasons,
                    "paper_native_scatter_override": (
                        delegate_native_scatter_impl
                        if paper_v2_rule_applied or paper_v3_rule_applied
                        else None
                    ),
                }
            )
            return out

        return attach_metadata(delegate, paper_fnobridge_static_metadata)

    if backend == "paper_frozen_rule_selector":
        shape = current_shape()
        decision = select_family(shape)
        delegate_backend = {
            "native+gemm": "native_highk_library_skip_force_gemm",
            "native+bsmall": "native_highk_library_skip_bsmall",
            "separable": "experimental_separable_fft_library_skip",
        }[decision.family]
        delegate = make_backend_callable(
            delegate_backend,
            x=x,
            spectral=spectral,
            skip=skip,
            basis=basis,
            apply_gelu=apply_gelu,
            vendor_pack_impl=vendor_pack_impl,
            vendor_skip_conv_impl=vendor_skip_conv_impl,
            native_gather_impl=native_gather_impl,
            native_scatter_impl=native_scatter_impl,
            native_inverse_backend_policy=native_inverse_backend_policy,
            native_overlap_skip=native_overlap_skip,
            native_skip_conv_impl=native_skip_conv_impl,
            native_tail_epilogue_impl=native_tail_epilogue_impl,
            autospectral_planner_rules=autospectral_planner_rules,
            autospectral_max_probe_candidates=autospectral_max_probe_candidates,
            autospectral_max_family_local_probe_candidates=autospectral_max_family_local_probe_candidates,
            autospectral_autotune_probe_warmup=autospectral_autotune_probe_warmup,
            autospectral_autotune_probe_repeats=autospectral_autotune_probe_repeats,
            autospectral_operator_version=autospectral_operator_version,
            pairwise_selector_coefficients=pairwise_selector_coefficients,
        )
        delegate_meta_getter = getattr(delegate, "benchmark_metadata", None)

        def paper_frozen_rule_selector_metadata() -> dict[str, Any]:
            delegate_meta = delegate_meta_getter() if callable(delegate_meta_getter) else {}
            out = dict(delegate_meta)
            out["delegate_backend_family"] = delegate_meta.get("backend_family")
            out.update({
                "backend_family": "paper_frozen_rule_selector",
                "frozen_selector_family": decision.family,
                "frozen_selector_reason": decision.reason,
                "frozen_selector_delegate_backend": delegate_backend,
                "frozen_selector_transform_pressure": decision.features.transform_pressure,
                "frozen_selector_spectral_weight_pressure": decision.features.spectral_weight_pressure,
                "frozen_selector_batch_reuse": decision.features.batch_reuse,
                "frozen_selector_supported_envelope": bool(decision.features.supported_envelope),
            })
            return out

        return attach_metadata(delegate, paper_frozen_rule_selector_metadata)

    if backend == "paper_pairwise_selector":
        shape = current_shape()
        decision = select_pairwise_family(
            shape,
            coefficients_csv=pairwise_selector_coefficients,
        )
        delegate = make_backend_callable(
            decision.delegate_backend,
            x=x,
            spectral=spectral,
            skip=skip,
            basis=basis,
            apply_gelu=apply_gelu,
            vendor_pack_impl=vendor_pack_impl,
            vendor_skip_conv_impl=vendor_skip_conv_impl,
            native_gather_impl=native_gather_impl,
            native_scatter_impl=native_scatter_impl,
            native_inverse_backend_policy=native_inverse_backend_policy,
            native_overlap_skip=native_overlap_skip,
            native_skip_conv_impl=native_skip_conv_impl,
            native_tail_epilogue_impl=native_tail_epilogue_impl,
            autospectral_planner_rules=autospectral_planner_rules,
            autospectral_max_probe_candidates=autospectral_max_probe_candidates,
            autospectral_max_family_local_probe_candidates=autospectral_max_family_local_probe_candidates,
            autospectral_autotune_probe_warmup=autospectral_autotune_probe_warmup,
            autospectral_autotune_probe_repeats=autospectral_autotune_probe_repeats,
            autospectral_operator_version=autospectral_operator_version,
            pairwise_selector_coefficients=pairwise_selector_coefficients,
        )
        delegate_meta_getter = getattr(delegate, "benchmark_metadata", None)

        def paper_pairwise_selector_metadata() -> dict[str, Any]:
            delegate_meta = delegate_meta_getter() if callable(delegate_meta_getter) else {}
            out = dict(delegate_meta)
            out["delegate_backend_family"] = delegate_meta.get("backend_family")
            out.update({
                "backend_family": "paper_pairwise_selector",
                "pairwise_selector_family": decision.family,
                "pairwise_selector_reason": decision.reason,
                "pairwise_selector_delegate_backend": decision.delegate_backend,
                "pairwise_gain_separable_vs_gemm_ms": decision.gain_separable_vs_gemm_ms,
                "pairwise_gain_bsmall_vs_gemm_ms": decision.gain_bsmall_vs_gemm_ms,
                "pairwise_coefficients_source": decision.coefficients_source,
            })
            return out

        return attach_metadata(delegate, paper_pairwise_selector_metadata)

    if backend == "experimental_mode_major_full_bmm_bs1":
        if int(x.shape[0]) != 1:
            raise ValueError("experimental_mode_major_full_bmm_bs1 requires batch size == 1.")
        height = int(x.shape[-2])
        width = int(x.shape[-1])
        width_half = width // 2 + 1
        modes1 = int(spectral.weights1.shape[-2])
        modes2 = int(spectral.weights1.shape[-1])
        in_channels = int(spectral.weights1.shape[0])
        out_channels = int(spectral.weights1.shape[1])
        if not (2 * modes1 == height and modes2 == width // 2):
            raise ValueError(
                "experimental_mode_major_full_bmm_bs1 is only intended for near-full spectra "
                "(2*modes1 == H and modes2 == W/2)."
            )
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError("Packed complex weights are required for experimental_mode_major_full_bmm_bs1.")
        packed_weight = packed.w_complex.contiguous()
        full_modes = height * width_half
        x_mode_major_workspace = torch.empty(
            (full_modes, 1, in_channels),
            device=x.device,
            dtype=torch.complex64,
        )
        y_mode_major_workspace = torch.empty(
            (full_modes, 1, out_channels),
            device=x.device,
            dtype=torch.complex64,
        )
        full_weight = torch.zeros(
            (full_modes, in_channels, out_channels),
            device=x.device,
            dtype=torch.complex64,
        )
        full_indices_host: list[int] = []
        for kh_packed in range(2 * modes1):
            dst_h = kh_packed if kh_packed < modes1 else height - modes1 + (kh_packed - modes1)
            for kw in range(modes2):
                full_indices_host.append(dst_h * width_half + kw)
        full_indices = torch.tensor(full_indices_host, device=x.device, dtype=torch.long)
        full_weight.index_copy_(0, full_indices, packed_weight)
        full_weight = full_weight.contiguous()
        spectral_real_workspace = torch.empty(
            (1, out_channels, height, width),
            device=x.device,
            dtype=torch.float32,
        )
        skip_workspace = torch.empty_like(spectral_real_workspace)
        skip_weight_4d = skip.weight.contiguous()
        skip_bias_1d = None if skip.bias is None else skip.bias.reshape(-1).contiguous()

        def run_experimental_mode_major_full_bmm_bs1() -> torch.Tensor:
            rfft2_mode_major_bs1_out(x.contiguous(), x_mode_major_workspace)
            direct_batched_complex_gemm_out(
                x_mode_major_workspace,
                full_weight,
                y_mode_major_workspace,
            )
            irfft2_mode_major_bs1_out(y_mode_major_workspace, spectral_real_workspace)
            torch.ops.aten.cudnn_convolution.out(
                x,
                skip_weight_4d,
                [0, 0],
                [1, 1],
                [1, 1],
                1,
                torch.backends.cudnn.benchmark,
                torch.backends.cudnn.deterministic,
                torch.backends.cudnn.allow_tf32,
                out=skip_workspace,
            )
            if skip_bias_1d is not None:
                return highk_add_skip_bias_gelu_out(
                    spectral_real_workspace,
                    skip_workspace,
                    skip_bias_1d,
                    apply_gelu=apply_gelu,
                    tail_epilogue_impl=native_tail_epilogue_impl,
                )
            return highk_add_skip_gelu_out(
                spectral_real_workspace,
                skip_workspace,
                apply_gelu=apply_gelu,
                tail_epilogue_impl=native_tail_epilogue_impl,
            )

        def experimental_mode_major_full_bmm_bs1_metadata() -> dict[str, Any]:
            return {
                "backend_family": backend,
                "requested_gather_impl": "mode_major_cufft",
                "runtime_gather_impl": "mode_major_cufft",
                "requested_scatter_impl": "mode_major_cufft",
                "runtime_scatter_impl": "mode_major_cufft",
                "requested_spectral_mul_impl": "full_mode_bmm",
                "runtime_spectral_mul_impl": "full_mode_bmm",
                "frontend_specialization": "mode_major_full_spectrum_bmm_bs1",
                "frontend_spectral_mul_path": "full_mode_bmm",
                "runtime_inverse_backend": "mode_major_cufft_c2r",
                "resolved_skip_conv_impl": "cudnn_out_fused_bias_tail",
                "tail_epilogue_impl": native_tail_epilogue_impl,
                "tail_has_bias_fused": bool(skip_bias_1d is not None),
                "use_cufft_tail": True,
            }

        return attach_metadata(
            run_experimental_mode_major_full_bmm_bs1,
            experimental_mode_major_full_bmm_bs1_metadata,
        )

    if backend in {
        "experimental_mode_major_packed_bmm_bs1",
        "experimental_mode_major_packed_bmm_bs1_overlap",
        "experimental_mode_major_front_packed_bmm_bs1_overlap",
        "experimental_mode_major_inverse_packed_bmm_bs1_overlap",
    }:
        if int(x.shape[0]) != 1:
            raise ValueError(f"{backend} requires batch size == 1.")
        height = int(x.shape[-2])
        width = int(x.shape[-1])
        width_half = width // 2 + 1
        modes1 = int(spectral.weights1.shape[-2])
        modes2 = int(spectral.weights1.shape[-1])
        in_channels = int(spectral.weights1.shape[0])
        out_channels = int(spectral.weights1.shape[1])
        if not (0 < 2 * modes1 <= height and 0 < modes2 <= width_half):
            raise ValueError(
                f"{backend} requires 0 < 2*modes1 <= H and 0 < modes2 <= W/2+1."
            )
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError(f"Packed complex weights are required for {backend}.")
        packed_weight = packed.w_complex.contiguous()
        full_modes = height * width_half
        packed_modes = 2 * modes1 * modes2
        use_mode_major_front = "mode_major_inverse" not in backend
        use_mode_major_inverse = "mode_major_front" not in backend
        full_in_mode_major = torch.empty(
            (full_modes, 1, in_channels),
            device=x.device,
            dtype=torch.complex64,
        )
        x_modes_workspace = torch.empty(
            (packed_modes, 1, in_channels),
            device=x.device,
            dtype=torch.complex64,
        )
        y_modes_workspace = torch.empty(
            (packed_modes, 1, out_channels),
            device=x.device,
            dtype=torch.complex64,
        )
        full_out_mode_major = torch.empty(
            (full_modes, 1, out_channels),
            device=x.device,
            dtype=torch.complex64,
        )
        standard_full_in = torch.empty(
            (1, in_channels, height, width_half),
            device=x.device,
            dtype=torch.complex64,
        )
        standard_full_out = torch.empty(
            (1, out_channels, height, width_half),
            device=x.device,
            dtype=torch.complex64,
        )
        output_workspace = torch.empty(
            (1, out_channels, height, width),
            device=x.device,
            dtype=torch.float32,
        )
        skip_workspace = torch.empty_like(output_workspace)
        skip_weight_4d = skip.weight.contiguous()
        if skip.bias is None:
            raise ValueError(f"{backend} currently requires a skip bias for its fused exact tail.")
        skip_bias_1d = skip.bias.reshape(-1).contiguous()
        use_overlap = backend.endswith("_overlap")
        skip_stream = torch.cuda.Stream(device=x.device) if use_overlap else None

        def run_skip_conv() -> None:
            torch.ops.aten.cudnn_convolution.out(
                x,
                skip_weight_4d,
                [0, 0],
                [1, 1],
                [1, 1],
                1,
                torch.backends.cudnn.benchmark,
                torch.backends.cudnn.deterministic,
                torch.backends.cudnn.allow_tf32,
                out=skip_workspace,
            )

        def run_experimental_mode_major_packed_bmm_bs1() -> torch.Tensor:
            current_stream = torch.cuda.current_stream(device=x.device)
            if skip_stream is not None:
                skip_stream.wait_stream(current_stream)
                with torch.cuda.stream(skip_stream):
                    run_skip_conv()
            if use_mode_major_front:
                rfft2_mode_major_bs1_out(x.contiguous(), full_in_mode_major)
                gather_mode_major_low_modes_bs1_out(
                    full_in_mode_major,
                    x_modes_workspace,
                    height,
                    modes1,
                    modes2,
                )
            else:
                highk_rfft2_low_mode_gather_batched_out(
                    x.contiguous(),
                    standard_full_in,
                    x_modes_workspace,
                    modes1,
                    modes2,
                    gather_impl=native_gather_impl,
                )
            direct_batched_complex_gemm_out(
                x_modes_workspace,
                packed_weight,
                y_modes_workspace,
            )
            if use_mode_major_inverse:
                scatter_mode_major_low_modes_bs1_out(
                    y_modes_workspace,
                    full_out_mode_major,
                    height,
                    modes1,
                    modes2,
                )
            if skip_stream is None:
                run_skip_conv()
            else:
                current_stream.wait_stream(skip_stream)
            if use_mode_major_inverse:
                return irfft2_mode_major_bs1_skip_bias_out(
                    full_out_mode_major,
                    skip_workspace,
                    output_workspace,
                    skip_bias_1d,
                    apply_gelu=apply_gelu,
                    tail_epilogue_impl=native_tail_epilogue_impl,
                )
            return highk_scatter_irfft2_skip_bias_out(
                y_modes_workspace,
                standard_full_out,
                skip_workspace,
                output_workspace,
                skip_bias_1d,
                modes1,
                modes2,
                scatter_impl=native_scatter_impl,
                apply_gelu=apply_gelu,
                tail_epilogue_impl=native_tail_epilogue_impl,
            )

        def experimental_mode_major_packed_bmm_bs1_metadata() -> dict[str, Any]:
            return {
                "backend_family": backend,
                "requested_gather_impl": "mode_major_pitched_copy",
                "runtime_gather_impl": (
                    "mode_major_pitched_copy" if use_mode_major_front else native_gather_impl
                ),
                "requested_scatter_impl": "mode_major_memset_pitched_copy",
                "runtime_scatter_impl": (
                    "mode_major_memset_pitched_copy" if use_mode_major_inverse else native_scatter_impl
                ),
                "requested_spectral_mul_impl": "gemm",
                "runtime_spectral_mul_impl": "gemm",
                "frontend_specialization": "mode_major_packed_bmm_bs1",
                "frontend_spectral_mul_path": "packed_low_mode_bmm",
                "runtime_inverse_backend": (
                    "mode_major_cufft_c2r_fused_tail"
                    if use_mode_major_inverse
                    else "channel_major_cufft_c2r_fused_tail"
                ),
                "resolved_skip_conv_impl": "cudnn_out_fused_bias",
                "tail_epilogue_impl": native_tail_epilogue_impl,
                "tail_has_bias_fused": True,
                "use_cufft_tail": True,
                "overlap_skip": use_overlap,
            }

        return attach_metadata(
            run_experimental_mode_major_packed_bmm_bs1,
            experimental_mode_major_packed_bmm_bs1_metadata,
        )

    cublaslt_algo_prefix = "native_highk_library_skip_force_gemm_cublaslt_algo"
    cublaslt_algo_suffix = "_overlap"
    cublaslt_algo_index: int | None = None
    cublaslt_algo_mm_out = False
    zero_mode_slab_config_by_backend = {
        "native_highk_library_skip_mm_out_cublaslt_algo1_overlap_after_frontend_zero_mode_slab_ct4": (1, "zero_mode_slab_ct4"),
        "native_highk_library_skip_mm_out_cublaslt_algo1_overlap_after_frontend_zero_mode_slab": (1, "zero_mode_slab"),
        "native_highk_library_skip_mm_out_cublaslt_algo1_overlap_after_frontend_zero_mode_slab_ct16": (1, "zero_mode_slab_ct16"),
        "native_highk_library_skip_mm_out_cublaslt_algo1_overlap_after_frontend_zero_mode_slab_ct32": (1, "zero_mode_slab_ct32"),
        "native_highk_library_skip_mm_out_cublaslt_algo1_overlap_after_frontend_zero_mode_slab_split": (1, "zero_mode_slab_split"),
        "native_highk_library_skip_cublaslt_out_cublaslt_algo1_overlap_after_frontend_zero_mode_slab": (1, "zero_mode_slab"),
        "native_highk_library_skip_mm_out_cublaslt_algo6_overlap_after_frontend_zero_mode_slab": (6, "zero_mode_slab"),
        "native_highk_library_skip_mm_out_cublaslt_algo6_overlap_after_frontend_zero_mode_slab_split": (6, "zero_mode_slab_split"),
    }
    use_zero_mode_slab = backend in zero_mode_slab_config_by_backend
    use_cublaslt_skip_out = (
        backend == "native_highk_library_skip_cublaslt_out_cublaslt_algo1_overlap_after_frontend_zero_mode_slab"
    )
    zero_mode_slab_impl: str | None = None
    if use_zero_mode_slab:
        cublaslt_algo_index, zero_mode_slab_impl = zero_mode_slab_config_by_backend[backend]
        cublaslt_algo_mm_out = True
    use_spectral_first_overlap = (
        backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_overlap_spectral_first"
    )
    use_rfft_store_callback = False
    use_cufft_store_callback = backend in {
        "native_highk_library_skip_mm_out_cufft_store_callback_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_cufft_store_callback_overlap_after_frontend",
    }
    use_cublas_full_io = (
        backend == "native_highk_library_skip_mm_out_cublas_full_io_overlap_after_frontend"
    )
    use_cublas_full_io_load_mask = (
        backend == "native_highk_library_skip_mm_out_cublas_full_io_load_mask_overlap_after_frontend"
    )
    use_cublas_full_io_parallel_zero = (
        backend == "native_highk_library_skip_mm_out_cublas_full_io_parallel_zero_overlap_after_frontend"
    )
    use_any_cublas_full_io = (
        use_cublas_full_io
        or use_cublas_full_io_load_mask
        or use_cublas_full_io_parallel_zero
    )
    if backend.startswith(cublaslt_algo_prefix) and backend.endswith(cublaslt_algo_suffix):
        algo_text = backend[len(cublaslt_algo_prefix) : -len(cublaslt_algo_suffix)]
        if algo_text.isdigit():
            cublaslt_algo_index = int(algo_text)
    cublaslt_mm_algo_prefix = "native_highk_library_skip_mm_out_cublaslt_algo"
    cublaslt_mm_algo_suffix = "_overlap_after_frontend"
    if backend.startswith(cublaslt_mm_algo_prefix) and backend.endswith(cublaslt_mm_algo_suffix):
        algo_text = backend[len(cublaslt_mm_algo_prefix) : -len(cublaslt_mm_algo_suffix)]
        if algo_text.isdigit():
            cublaslt_algo_index = int(algo_text)
            cublaslt_algo_mm_out = True
    cublaslt_spectral_first_suffix = "_overlap_spectral_first"
    if backend.startswith(cublaslt_mm_algo_prefix) and backend.endswith(cublaslt_spectral_first_suffix):
        algo_text = backend[len(cublaslt_mm_algo_prefix) : -len(cublaslt_spectral_first_suffix)]
        if algo_text.isdigit():
            cublaslt_algo_index = int(algo_text)
            cublaslt_algo_mm_out = True
            use_spectral_first_overlap = True
    callback_cublaslt_algo_prefix = (
        "native_highk_library_skip_mm_out_cufft_store_callback_cublaslt_algo"
    )
    if backend.startswith(callback_cublaslt_algo_prefix) and backend.endswith(cublaslt_mm_algo_suffix):
        algo_text = backend[len(callback_cublaslt_algo_prefix) : -len(cublaslt_mm_algo_suffix)]
        if algo_text.isdigit():
            cublaslt_algo_index = int(algo_text)
            cublaslt_algo_mm_out = True
            use_cufft_store_callback = True
    rfft_store_callback_algo_prefix = (
        "native_highk_library_skip_mm_out_rfft_store_callback_cublaslt_algo"
    )
    if backend.startswith(rfft_store_callback_algo_prefix) and backend.endswith(cublaslt_mm_algo_suffix):
        algo_text = backend[len(rfft_store_callback_algo_prefix) : -len(cublaslt_mm_algo_suffix)]
        if algo_text.isdigit():
            cublaslt_algo_index = int(algo_text)
            cublaslt_algo_mm_out = True
            use_rfft_store_callback = True
    mm_chunk_prefix = "native_highk_library_skip_mm_out_chunk"
    mm_chunk_suffix = "_overlap_after_frontend"
    skip_mm_chunk_size: int | None = None
    if backend.startswith(mm_chunk_prefix) and backend.endswith(mm_chunk_suffix):
        chunk_text = backend[len(mm_chunk_prefix) : -len(mm_chunk_suffix)]
        if chunk_text.isdigit():
            skip_mm_chunk_size = int(chunk_text)
    mode_group_prefix = "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_mgroup"
    mode_group_suffix = "_overlap_after_frontend"
    mode_group_factor: int | None = None
    if backend.startswith(mode_group_prefix) and backend.endswith(mode_group_suffix):
        group_text = backend[len(mode_group_prefix) : -len(mode_group_suffix)]
        if group_text.isdigit() and int(group_text) in {2, 4, 8, 16}:
            mode_group_factor = int(group_text)
    oc2_unroll_prefix = "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_u"
    oc2_unroll_suffix = "_overlap_after_frontend"
    oc2_unroll_factor: int | None = None
    if backend.startswith(oc2_unroll_prefix) and backend.endswith(oc2_unroll_suffix):
        unroll_text = backend[len(oc2_unroll_prefix) : -len(oc2_unroll_suffix)]
        if unroll_text.isdigit() and int(unroll_text) in {1, 2, 8, 16}:
            oc2_unroll_factor = int(unroll_text)
    oc2_swizzle_prefix = "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_u8_sw"
    if backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_ilp4_overlap_after_frontend":
        oc2_unroll_factor = 32  # Internal experimental ILP4 dispatch code.
    if backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_u8t128_overlap_after_frontend":
        oc2_unroll_factor = 64  # u8, 128-thread CTA.
    if backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_u8t32_overlap_after_frontend":
        oc2_unroll_factor = 128  # u8, 32-thread CTA.
    oc2_swizzle_suffix = "_overlap_after_frontend"
    oc2_swizzle_stride: int | None = None
    if backend.startswith(oc2_swizzle_prefix) and backend.endswith(oc2_swizzle_suffix):
        swizzle_text = backend[len(oc2_swizzle_prefix) : -len(oc2_swizzle_suffix)]
        if swizzle_text.isdigit() and int(swizzle_text) in {3, 5, 17, 65, 257}:
            oc2_swizzle_stride = int(swizzle_text)
    skip_sm_prefix = "native_highk_library_skip_cublaslt_skip_gemv_bs1_oc2_cg_u8_sm"
    skip_sm_suffix = "_overlap_after_frontend"
    skip_cublaslt_sm_count_target: int | None = None
    if backend.startswith(skip_sm_prefix) and backend.endswith(skip_sm_suffix):
        sm_text = backend[len(skip_sm_prefix) : -len(skip_sm_suffix)]
        if sm_text.isdigit() and int(sm_text) in {8, 12, 16, 24, 32, 48, 64, 80, 96, 108}:
            skip_cublaslt_sm_count_target = int(sm_text)
            oc2_unroll_factor = 8
    spectral_first_skip_sm = {
        "native_highk_library_skip_cublaslt_skip_gemv_bs1_oc2_cg_u8_sm16_spectral_first": 16,
        "native_highk_library_skip_cublaslt_skip_gemv_bs1_oc2_cg_u8_sm24_spectral_first": 24,
    }
    if backend in spectral_first_skip_sm:
        skip_cublaslt_sm_count_target = spectral_first_skip_sm[backend]
        oc2_unroll_factor = 8
        use_spectral_first_overlap = True
    l2_persist_prefix = "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_u8_l2p"
    l2_persist_suffix = "_overlap_after_frontend"
    spectral_l2_persisting_window_bytes: int | None = None
    if backend.startswith(l2_persist_prefix) and backend.endswith(l2_persist_suffix):
        l2_mib_text = backend[len(l2_persist_prefix) : -len(l2_persist_suffix)]
        if l2_mib_text.isdigit() and int(l2_mib_text) in {
            8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25
        }:
            spectral_l2_persisting_window_bytes = int(l2_mib_text) << 20
            oc2_unroll_factor = 8
    if cta_unroll_override is not None:
        if spectral_l2_persisting_window_bytes is not None or kernel_l2_window_bytes is not None:
            raise ValueError("CTA experiment does not support L2 hints.")
        oc2_unroll_factor = cta_unroll_override
    if kernel_l2_window_bytes is not None:
        spectral_l2_persisting_window_bytes = kernel_l2_window_bytes
    if graph_l2_window_bytes is not None:
        spectral_l2_persisting_window_bytes = graph_l2_window_bytes
    requested_spectral_l2_persisting_window_bytes = spectral_l2_persisting_window_bytes
    (
        spectral_l2_persisting_window_bytes,
        spectral_l2_capability_fallback_reason,
    ) = resolve_persisting_l2_window_for_capability(
        spectral_l2_persisting_window_bytes,
        torch.cuda.get_device_capability(x.device),
    )
    channel_tail_prefix = "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_tail_"
    channel_tail_suffix = "_overlap_after_frontend"
    backend_tail_epilogue_impl: str | None = None
    backend_gather_impl: str | None = None
    if backend.startswith(channel_tail_prefix) and backend.endswith(channel_tail_suffix):
        tail_text = backend[len(channel_tail_prefix) : -len(channel_tail_suffix)]
        if tail_text in {"channel_vec1", "channel_vec2", "channel_vec4"}:
            backend_tail_epilogue_impl = tail_text
    if backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_u8_tail_channel_vec1_overlap_after_frontend":
        oc2_unroll_factor = 8
        backend_tail_epilogue_impl = "channel_vec1"
    if backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_u8_gather_tiled8x32_overlap_after_frontend":
        oc2_unroll_factor = 8
        backend_gather_impl = "tiled8x32"

    if backend in {
        "paper_prefer_bsmall_when_valid_else_gemm",
        "paper_prefer_separable_when_valid_else_gemm",
    }:
        shape = current_shape()
        policy = {
            "paper_prefer_bsmall_when_valid_else_gemm": "prefer_bsmall_when_valid_else_gemm",
            "paper_prefer_separable_when_valid_else_gemm": "prefer_separable_when_valid_else_gemm",
        }[backend]
        family = select_static_policy_family(shape, policy)
        delegate_backend = delegate_backend_for_family(family)
        delegate = make_backend_callable(
            delegate_backend,
            x=x,
            spectral=spectral,
            skip=skip,
            basis=basis,
            apply_gelu=apply_gelu,
            vendor_pack_impl=vendor_pack_impl,
            vendor_skip_conv_impl=vendor_skip_conv_impl,
            native_gather_impl=native_gather_impl,
            native_scatter_impl=native_scatter_impl,
            native_inverse_backend_policy=native_inverse_backend_policy,
            native_overlap_skip=native_overlap_skip,
            native_skip_conv_impl=native_skip_conv_impl,
            native_tail_epilogue_impl=native_tail_epilogue_impl,
            autospectral_planner_rules=autospectral_planner_rules,
            autospectral_max_probe_candidates=autospectral_max_probe_candidates,
            autospectral_max_family_local_probe_candidates=autospectral_max_family_local_probe_candidates,
            autospectral_autotune_probe_warmup=autospectral_autotune_probe_warmup,
            autospectral_autotune_probe_repeats=autospectral_autotune_probe_repeats,
            autospectral_operator_version=autospectral_operator_version,
            pairwise_selector_coefficients=pairwise_selector_coefficients,
        )
        delegate_meta_getter = getattr(delegate, "benchmark_metadata", None)

        def paper_static_policy_metadata() -> dict[str, Any]:
            delegate_meta = delegate_meta_getter() if callable(delegate_meta_getter) else {}
            out = dict(delegate_meta)
            out["delegate_backend_family"] = delegate_meta.get("backend_family")
            out.update({
                "backend_family": backend,
                "static_policy_name": policy,
                "static_policy_family": family,
                "static_policy_delegate_backend": delegate_backend,
            })
            return out

        return attach_metadata(delegate, paper_static_policy_metadata)

    if backend == "vendor_library_reference":
        block = VendorLibraryReferenceBlock(
            spectral=spectral,
            skip=skip,
            batch_size=int(x.shape[0]),
            basis=basis,
            apply_gelu=apply_gelu,
            pack_impl=vendor_pack_impl,
            skip_conv_impl=vendor_skip_conv_impl,
        )
        return lambda: block(x)

    if backend == "torch_eager":
        block = StandardFNOBlock(spectral, skip, apply_gelu=apply_gelu)
        return lambda: block(x)

    if backend == "hybrid_fft_gather":
        runner = HybridSpectralBlockRunner(
            basis=basis,
            gather_impl="torch_fft",
            spectral_mul_impl="bmm_complex",
            spectral_mode_layout="bmm_batched",
            inverse_backend_policy="auto",
            overlap_skip=False,
            fuse_skip_in_idft_epilogue=False,
            fuse_skip_conv_in_idft_epilogue=False,
            direct_idft_skip_conv_epilogue=False,
            direct_bmm_layout_gather=False,
        )
        return lambda: runner.run_block(x, spectral=spectral, skip=skip, apply_gelu=apply_gelu)

    if backend == "fft_fused_gather_legacy_layout":
        runner = HybridSpectralBlockRunner(
            basis=basis,
            gather_impl="cufft_fused_gather",
            spectral_mul_impl="bmm_complex",
            spectral_mode_layout="bmm_batched",
            inverse_backend_policy="auto",
            overlap_skip=False,
            fuse_skip_in_idft_epilogue=False,
            fuse_skip_conv_in_idft_epilogue=False,
            direct_idft_skip_conv_epilogue=False,
            direct_bmm_layout_gather="off",
        )
        return lambda: runner.run_block(x, spectral=spectral, skip=skip, apply_gelu=apply_gelu)

    if backend in {"fft_fused_gather", "fft_fused_gather_cuda_irfft2", "fft_fused_gather_mul_cuda_irfft2"}:
        inverse_policy = "cuda_irfft2" if backend in {"fft_fused_gather_cuda_irfft2", "fft_fused_gather_mul_cuda_irfft2"} else "auto"
        runner = HybridSpectralBlockRunner(
            basis=basis,
            gather_impl="cufft_fused_gather",
            spectral_mul_impl="bmm_complex",
            spectral_mode_layout="bmm_batched",
            inverse_backend_policy=inverse_policy,
            overlap_skip=False,
            fuse_skip_in_idft_epilogue=False,
            fuse_skip_conv_in_idft_epilogue=False,
            direct_idft_skip_conv_epilogue=False,
            direct_bmm_layout_gather=True,
            fused_gather_mul=(backend == "fft_fused_gather_mul_cuda_irfft2"),
        )
        return lambda: runner.run_block(x, spectral=spectral, skip=skip, apply_gelu=apply_gelu)

    if cublaslt_algo_index is not None or skip_mm_chunk_size is not None or mode_group_factor is not None or oc2_unroll_factor is not None or oc2_swizzle_stride is not None or skip_cublaslt_sm_count_target is not None or backend_tail_epilogue_impl is not None or use_cufft_store_callback or use_any_cublas_full_io or backend in {
        "native_highk_library_skip",
        "native_highk_library_skip_overlap",
        "native_highk_library_skip_bsmall",
        "native_highk_library_skip_bsmall2",
        "native_highk_library_skip_bsmall4",
        "native_highk_library_skip_bsmall_cb",
        "native_highk_library_skip_bsmall_oc4",
        "native_highk_library_skip_force_gemm",
        "native_highk_library_skip_force_gemv_cublas_strided",
        "native_highk_library_skip_force_gemm_cublas_strided",
        "native_highk_library_skip_force_gemm_cublaslt_strided",
        "native_highk_library_skip_mm_out",
        "native_highk_library_skip_mm_out_overlap",
        "native_highk_library_skip_mm_out_overlap_after_frontend",
        "native_highk_library_skip_mm_out_overlap_after_rfft",
        "native_highk_library_skip_mm_out_cublaslt_overlap",
        "native_highk_library_skip_mm_out_cublaslt_overlap_after_frontend",
        "native_highk_library_skip_mm_out_cublaslt_overlap_after_rfft",
        "native_highk_library_skip_mm_out_defer_tail_overlap_after_frontend",
        "native_highk_library_skip_mm_out_pruned_height_cufft_width_overlap_after_frontend",
        "native_highk_library_skip_mm_out_cublas_strided_overlap_after_frontend",
        "native_highk_library_skip_mm_out_cublas_gemv_strided_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_fused_gather_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc1_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_inplace_c2r_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad8_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad16_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad32_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad64_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad128_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist1_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist2_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist4_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist8_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist12_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist16_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group2_direct_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group4_direct_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group8_direct_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend_priority",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_scatter_slab_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc8_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc16_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc64_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_rfft",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_early",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cs_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cgp_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_csp_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc4t32_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc4t32_cg_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc4t32_cs_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2_overlap_spectral_first",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2t32_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc4mw2_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc4mw4_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_splitk32_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2wg2_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_oc2wg4_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_persistent_overlap_after_frontend",
        "native_highk_library_skip_mm_out_gemv_bs1_splitk8_overlap_after_frontend",
    }:
        if mode_group_factor is not None:
            spectral_mul_impl = f"gemv_bs1_oc2_cg_mgroup{mode_group_factor}"
        elif oc2_swizzle_stride is not None:
            spectral_mul_impl = f"gemv_bs1_oc2_cg_u8_sw{oc2_swizzle_stride}"
        elif oc2_unroll_factor is not None:
            spectral_mul_impl = f"gemv_bs1_oc2_cg_u{oc2_unroll_factor}"
        elif backend_tail_epilogue_impl is not None:
            spectral_mul_impl = "gemv_bs1_oc2_cg"
        elif use_any_cublas_full_io:
            spectral_mul_impl = (
                "cublas_full_io_load_mask"
                if use_cublas_full_io_load_mask
                else (
                    "cublas_full_io_parallel_zero"
                    if use_cublas_full_io_parallel_zero
                    else "cublas_full_io"
                )
            )
        elif backend == "native_highk_library_skip_bsmall":
            spectral_mul_impl = "bsmall"
        elif backend == "native_highk_library_skip_bsmall2":
            spectral_mul_impl = "bsmall2"
        elif backend == "native_highk_library_skip_bsmall4":
            spectral_mul_impl = "bsmall4"
        elif backend == "native_highk_library_skip_bsmall_cb":
            spectral_mul_impl = "bsmall_cb"
        elif backend == "native_highk_library_skip_bsmall_oc4":
            spectral_mul_impl = "bsmall_oc4"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_fused_gather_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_fused_gather"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_oc1_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_oc1"
        elif backend in {
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_overlap_after_frontend",
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_overlap_spectral_first",
        }:
            spectral_mul_impl = "gemv_bs1_oc2"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_scatter_slab_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_oc2_cg_scatter_slab"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_inplace_c2r_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_oc2_cg"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_cufft_store_callback_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_oc2_cg"
        elif backend in {
            "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_overlap_after_frontend",
            "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc8_overlap_after_frontend",
            "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc16_overlap_after_frontend",
            "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc64_overlap_after_frontend",
        }:
            spectral_mul_impl = {
                "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_overlap_after_frontend": "gemv_bs1_mode_lane_direct",
                "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc8_overlap_after_frontend": "gemv_bs1_mode_lane_direct_oc8",
                "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc16_overlap_after_frontend": "gemv_bs1_mode_lane_direct_oc16",
                "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc64_overlap_after_frontend": "gemv_bs1_mode_lane_direct_oc64",
            }[backend]
        elif backend in {
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad8_overlap_after_frontend",
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad16_overlap_after_frontend",
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad32_overlap_after_frontend",
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad64_overlap_after_frontend",
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad128_overlap_after_frontend",
        }:
            pad_text = backend.split("_cg_pad", 1)[1].split("_", 1)[0]
            spectral_mul_impl = f"gemv_bs1_oc2_cg_pad{int(pad_text)}"
        elif backend.startswith(
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist"
        ) and backend.endswith("_overlap_after_frontend"):
            persist_text = backend.split("_cg_persist", 1)[1].split("_", 1)[0]
            if int(persist_text) not in {1, 2, 4, 8, 12, 16}:
                raise ValueError(f"Unsupported OC2-CG persistent backend {backend!r}.")
            spectral_mul_impl = f"gemv_bs1_oc2_cg_persist{int(persist_text)}"
        elif backend in {
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group2_direct_overlap_after_frontend",
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group4_direct_overlap_after_frontend",
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group8_direct_overlap_after_frontend",
        }:
            group_text = backend.split("_cg_group", 1)[1].split("_", 1)[0]
            spectral_mul_impl = f"gemv_bs1_oc2_cg_group{int(group_text)}_direct"
        elif backend.startswith("native_highk_library_skip_mm_out_gemv_bs1_oc2_") and backend.endswith(
            "_overlap_after_frontend"
        ):
            policy_name = backend[
                len("native_highk_library_skip_mm_out_gemv_bs1_oc2_") : -len("_overlap_after_frontend")
            ]
            if policy_name in {"cg", "cs", "cgp", "csp"}:
                spectral_mul_impl = f"gemv_bs1_oc2_{policy_name}"
            else:
                raise ValueError(f"Unsupported OC2 cache policy backend {backend!r}.")
        elif backend in {
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_rfft",
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_early",
            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend_priority",
        }:
            spectral_mul_impl = "gemv_bs1_oc2_cg"
        elif backend.startswith("native_highk_library_skip_mm_out_gemv_bs1_oc4t32") and backend.endswith(
            "_overlap_after_frontend"
        ):
            variant_name = backend[
                len("native_highk_library_skip_mm_out_gemv_bs1_") : -len("_overlap_after_frontend")
            ]
            spectral_mul_impl = f"gemv_bs1_{variant_name}"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2t32_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_oc2t32"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_oc4mw2_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_oc4mw2"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_oc4mw4_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_oc4mw4"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_splitk32_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_splitk32"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2wg2_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_oc2wg2"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2wg4_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_oc2wg4"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_persistent_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_persistent"
        elif backend == "native_highk_library_skip_mm_out_gemv_bs1_splitk8_overlap_after_frontend":
            spectral_mul_impl = "gemv_bs1_splitk8"
        elif backend in {
            "native_highk_library_skip_force_gemv_cublas_strided",
            "native_highk_library_skip_mm_out_cublas_gemv_strided_overlap_after_frontend",
        }:
            spectral_mul_impl = "cublas_gemv_strided"
        elif backend in {
            "native_highk_library_skip_force_gemm_cublas_strided",
            "native_highk_library_skip_mm_out_cublas_strided_overlap_after_frontend",
        }:
            spectral_mul_impl = "cublas_strided"
        elif cublaslt_algo_index is not None or backend in {
            "native_highk_library_skip_force_gemm_cublaslt_strided",
            "native_highk_library_skip_mm_out_cublaslt_overlap",
            "native_highk_library_skip_mm_out_cublaslt_overlap_after_frontend",
            "native_highk_library_skip_mm_out_cublaslt_overlap_after_rfft",
        }:
            spectral_mul_impl = "cublaslt_strided"
        elif backend == "native_highk_library_skip_force_gemm":
            spectral_mul_impl = "gemm"
        else:
            spectral_mul_impl = "auto"
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError(f"Packed complex weights are required for {backend}.")
        op_config = dict(
            batch_size=int(x.shape[0]),
            in_channels=int(spectral.weights1.shape[0]),
            out_channels=int(spectral.weights1.shape[1]),
            basis=basis,
            device=x.device,
            highk_gather_impl=(backend_gather_impl or native_gather_impl),
            highk_scatter_impl=(zero_mode_slab_impl if use_zero_mode_slab else native_scatter_impl),
            inverse_backend=(
                "cufft_c2r_store_callback"
                if use_cufft_store_callback
                else (
                    "cufft_c2r_inplace"
                    if backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_inplace_c2r_overlap_after_frontend"
                    else (
                    "pruned_height_cufft_width"
                    if backend == "native_highk_library_skip_mm_out_pruned_height_cufft_width_overlap_after_frontend"
                    else (
                        "cufft_c2r_defer_skip_tail"
                        if backend == "native_highk_library_skip_mm_out_defer_tail_overlap_after_frontend"
                        else "cufft_c2r"
                    )
                    )
                )
            ),
            inverse_backend_policy=(
                "fixed"
                if use_cufft_store_callback
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_inplace_c2r_overlap_after_frontend"
                else native_inverse_backend_policy
            ),
            overlap_skip=(
                native_overlap_skip
                or backend == "native_highk_library_skip_overlap"
                or backend == "native_highk_library_skip_mm_out_overlap"
                or backend == "native_highk_library_skip_mm_out_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_overlap_after_rfft"
                or backend == "native_highk_library_skip_mm_out_cublaslt_overlap"
                or backend == "native_highk_library_skip_mm_out_cublaslt_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_cublaslt_overlap_after_rfft"
                or backend == "native_highk_library_skip_mm_out_defer_tail_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_pruned_height_cufft_width_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_cublas_strided_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_cublas_gemv_strided_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_fused_gather_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_oc1_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_overlap_after_frontend"
                or backend in {
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_inplace_c2r_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad8_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad16_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad32_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad64_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad128_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist1_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist2_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist4_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist8_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist12_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist16_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group2_direct_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group4_direct_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group8_direct_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend_priority",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_scatter_slab_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc8_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc16_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc64_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_rfft",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_early",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cs_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cgp_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_csp_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc4t32_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc4t32_cg_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc4t32_cs_overlap_after_frontend",
                }
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_overlap_spectral_first"
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2t32_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_oc4mw2_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_oc4mw4_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_splitk32_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2wg2_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2wg4_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_persistent_overlap_after_frontend"
                or backend == "native_highk_library_skip_mm_out_gemv_bs1_splitk8_overlap_after_frontend"
                or cublaslt_algo_index is not None
                or skip_mm_chunk_size is not None
                or mode_group_factor is not None
                or oc2_unroll_factor is not None
                or oc2_swizzle_stride is not None
                or backend_tail_epilogue_impl is not None
                or use_cufft_store_callback
                or use_any_cublas_full_io
            ),
            overlap_skip_stage=(
                "after_frontend_spectral_priority"
                if backend == "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend_priority"
                else (
                "spectral_first"
                if use_spectral_first_overlap
                else (
                    "after_rfft"
                    if backend in {
                        "native_highk_library_skip_mm_out_overlap_after_rfft",
                        "native_highk_library_skip_mm_out_cublaslt_overlap_after_rfft",
                        "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_rfft",
                    }
                    else (
                        "after_frontend"
                        if backend in {
                            "native_highk_library_skip_mm_out_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_cublaslt_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_defer_tail_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_pruned_height_cufft_width_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_cublas_strided_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_cublas_gemv_strided_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_fused_gather_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc1_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_inplace_c2r_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad8_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad16_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad32_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad64_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad128_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist1_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist2_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist4_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist8_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist12_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist16_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group2_direct_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group4_direct_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group8_direct_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_scatter_slab_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc8_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc16_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc64_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cs_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_cgp_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2_csp_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc4t32_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc4t32_cg_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc4t32_cs_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2t32_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc4mw2_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc4mw4_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_splitk32_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2wg2_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_oc2wg4_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_persistent_overlap_after_frontend",
                            "native_highk_library_skip_mm_out_gemv_bs1_splitk8_overlap_after_frontend",
                        }
                        or cublaslt_algo_mm_out
                        or skip_mm_chunk_size is not None
                        or mode_group_factor is not None
                        or oc2_unroll_factor is not None
                        or oc2_swizzle_stride is not None
                        or backend_tail_epilogue_impl is not None
                        or use_cufft_store_callback
                        or use_any_cublas_full_io
                        else "early"
                    )
                ))
            ),
            skip_conv_impl=(
                "cublaslt_out"
                if use_cublaslt_skip_out or skip_cublaslt_sm_count_target is not None
                else (
                "mm_out"
                if cublaslt_algo_mm_out or skip_mm_chunk_size is not None or mode_group_factor is not None or oc2_unroll_factor is not None or oc2_swizzle_stride is not None or backend_tail_epilogue_impl is not None or use_cufft_store_callback or use_any_cublas_full_io or backend in {
                    "native_highk_library_skip_mm_out",
                    "native_highk_library_skip_mm_out_overlap",
                    "native_highk_library_skip_mm_out_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_overlap_after_rfft",
                    "native_highk_library_skip_mm_out_cublaslt_overlap",
                    "native_highk_library_skip_mm_out_cublaslt_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_cublaslt_overlap_after_rfft",
                    "native_highk_library_skip_mm_out_defer_tail_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_pruned_height_cufft_width_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_cublas_strided_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_cublas_gemv_strided_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_fused_gather_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc1_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_inplace_c2r_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad8_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad16_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad32_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad64_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_pad128_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist1_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist2_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist4_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist8_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist12_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_persist16_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group2_direct_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group4_direct_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_group8_direct_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend_priority",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_scatter_slab_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc8_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc16_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_mode_lane_direct_oc64_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_after_rfft",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_overlap_early",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cs_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cgp_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_csp_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc4t32_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc4t32_cg_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc4t32_cs_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2_overlap_spectral_first",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2t32_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc4mw2_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc4mw4_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_splitk32_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2wg2_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_oc2wg4_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_persistent_overlap_after_frontend",
                    "native_highk_library_skip_mm_out_gemv_bs1_splitk8_overlap_after_frontend",
                }
                else native_skip_conv_impl
                )
            ),
            tail_epilogue_impl=(backend_tail_epilogue_impl or native_tail_epilogue_impl),
            spectral_mul_impl=spectral_mul_impl,
            cublaslt_algo_index=cublaslt_algo_index,
            skip_mm_chunk_size=skip_mm_chunk_size,
            skip_cublaslt_sm_count_target=skip_cublaslt_sm_count_target,
            spectral_l2_persisting_window_bytes=spectral_l2_persisting_window_bytes,
            rfft_store_callback=use_rfft_store_callback,
        )
        if execution_overrides:
            allowed = {'skip_conv_impl', 'overlap_skip', 'overlap_skip_stage',
                       'spectral_mul_impl', 'spectral_l2_persisting_window_bytes', 'skip_cublaslt_sm_count_target', 'highk_scatter_impl'}
            if set(execution_overrides) - allowed:
                raise ValueError('Unknown execution switch override')
            op_config.update(execution_overrides)
        op = NativeHighKSpectralLibrarySkipOp(**op_config)
        spectral_mul_impl = op.spectral_mul_impl
        spectral_l2_persisting_window_bytes = op.spectral_l2_persisting_window_bytes
        packed_weight = packed.w_complex.contiguous()
        if spectral_mul_impl.startswith("gemv_bs1_oc2_cg_pad"):
            op.prepare_padded_mode_weight(
                packed_weight,
                int(spectral_mul_impl.rsplit("pad", 1)[1]),
            )
        if spectral_mul_impl.startswith("gemv_bs1_oc2_cg_mgroup"):
            op.prepare_mode_group_weight(
                packed_weight,
                int(spectral_mul_impl.rsplit("mgroup", 1)[1]),
            )
        if spectral_mul_impl.startswith("gemv_bs1_mode_lane_direct"):
            op.prepare_mode_lane_weight(packed_weight)
        if spectral_l2_persisting_window_bytes is not None:
            op.prepare_l2_persisting_weight(packed_weight)
        def run_native_highk_library_skip() -> torch.Tensor:
            return op(
                x,
                packed_weight,
                skip_weight=skip.weight,
                skip_bias=skip.bias,
                apply_gelu=apply_gelu,
            )

        def native_highk_library_skip_metadata() -> dict[str, Any]:
            selection = op.last_inverse_selection
            return {
                "backend_family": backend,
                "graph_l2_requested_backend": graph_l2_requested_backend,
                "low42_static_v1_delegate": low42_policy_backend,
                "graph_l2_config": op.last_l2_persisting_graph_config,
                "requested_gather_impl": op.highk_gather_impl_requested,
                "resolved_default_gather_impl": op.highk_gather_impl,
                "runtime_gather_impl": op.last_runtime_gather_impl,
                "requested_scatter_impl": op.highk_scatter_impl_requested,
                "resolved_default_scatter_impl": op.highk_scatter_impl,
                "runtime_scatter_impl": op.last_runtime_scatter_impl,
                "requested_spectral_mul_impl": op.spectral_mul_impl,
                "runtime_spectral_mul_impl": op.last_runtime_spectral_mul_impl,
                "cublaslt_algo_index": op.cublaslt_algo_index,
                "skip_mm_chunk_size": op.skip_mm_chunk_size,
                "skip_cublaslt_sm_count_target": op.skip_cublaslt_sm_count_target,
                "requested_spectral_l2_persisting_window_bytes": (
                    requested_spectral_l2_persisting_window_bytes
                ),
                "spectral_l2_persisting_window_bytes": op.spectral_l2_persisting_window_bytes,
                "spectral_l2_persisting_config": op.last_l2_persisting_config,
                "spectral_l2_capability_fallback_reason": (
                    spectral_l2_capability_fallback_reason
                ),
                "frontend_specialization": op.last_frontend_specialization,
                "frontend_spectral_mul_path": op.last_frontend_spectral_mul_path,
                "rfft_store_callback": bool(op.rfft_store_callback),
                "inverse_backend_policy": op.inverse_backend_policy,
                "configured_inverse_backend": op.inverse_backend,
                "runtime_inverse_backend": op.last_runtime_inverse_backend,
                "overlap_skip": bool(op.overlap_skip),
                "overlap_skip_stage": op.overlap_skip_stage,
                "inverse_selection_mode": None if selection is None else str(selection.selection_mode),
                "inverse_selection_reason": None if selection is None else str(selection.reason),
                "resolved_skip_conv_impl": op.last_resolved_skip_conv_impl,
                "tail_epilogue_impl": op.tail_epilogue_impl,
                "tail_has_bias_fused": bool(op.last_tail_has_bias_fused),
                "use_cufft_tail": bool(op.last_use_cufft_tail),
            }

        if graph_l2_window_bytes is not None and spectral_l2_persisting_window_bytes is not None:
            def configure_native_graph_l2(raw_graph_handle: int) -> dict[str, object]:
                return op.configure_l2_persisting_graph(raw_graph_handle, packed_weight)
            setattr(run_native_highk_library_skip, "configure_cuda_graph", configure_native_graph_l2)
        setattr(run_native_highk_library_skip, "cleanup", op.cleanup)
        return attach_metadata(
            run_native_highk_library_skip,
            native_highk_library_skip_metadata,
        )

    separable_algo_prefix = "experimental_separable_fft_library_skip_mm_out_cublaslt_algo"
    hybrid_inverse_candidates = {
        "experimental_fullfront_separable_inverse_mm_gemm": ("gemm", None),
        "experimental_fullfront_separable_inverse_mm_u8": ("gemv_bs1_oc2_cg_u8", None),
        "experimental_fullfront_separable_inverse_mm_u8_l2p18": ("gemv_bs1_oc2_cg_u8", 18 << 20),
    }
    hybrid_inverse = hybrid_inverse_candidates.get(backend)
    separable_algo_suffix = "_overlap_after_frontend"
    separable_cublaslt_algo_index: int | None = None
    if backend.startswith(separable_algo_prefix) and backend.endswith(separable_algo_suffix):
        algo_text = backend[len(separable_algo_prefix) : -len(separable_algo_suffix)]
        if algo_text.isdigit():
            separable_cublaslt_algo_index = int(algo_text)

    if hybrid_inverse is not None or separable_cublaslt_algo_index is not None or backend in {
        "experimental_separable_fft_library_skip",
        "experimental_separable_fft_library_skip_overlap",
        "experimental_separable_fft_library_skip_cublaslt",
        "experimental_separable_fft_library_skip_cublaslt_overlap",
        "experimental_separable_fft_library_skip_bsmall",
        "experimental_separable_fft_library_skip_bsmall2",
        "experimental_separable_fft_library_skip_bsmall4",
        "experimental_separable_fft_library_skip_mm_out_overlap",
        "experimental_separable_fft_library_skip_cublaslt_mm_out_overlap",
        "experimental_separable_fft_library_skip_mm_out_overlap_after_frontend",
    }:
        if hybrid_inverse is not None:
            separable_fft_spectral_mul_impl = hybrid_inverse[0]
        elif backend.endswith("_bsmall"):
            separable_fft_spectral_mul_impl = "bsmall"
        elif backend.endswith("_bsmall2"):
            separable_fft_spectral_mul_impl = "bsmall2"
        elif backend.endswith("_bsmall4"):
            separable_fft_spectral_mul_impl = "bsmall4"
        elif "cublaslt" in backend:
            separable_fft_spectral_mul_impl = "cublaslt_strided"
        else:
            separable_fft_spectral_mul_impl = "gemm"
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError(f"Packed complex weights are required for {backend}.")
        op = ExperimentalSeparableFFTLibrarySkipOp(
            batch_size=int(x.shape[0]),
            in_channels=int(spectral.weights1.shape[0]),
            out_channels=int(spectral.weights1.shape[1]),
            basis=basis,
            device=x.device,
            overlap_skip=(
                hybrid_inverse is not None or native_overlap_skip
                or backend == "experimental_separable_fft_library_skip_overlap"
                or backend == "experimental_separable_fft_library_skip_cublaslt_overlap"
                or backend == "experimental_separable_fft_library_skip_mm_out_overlap"
                or backend == "experimental_separable_fft_library_skip_cublaslt_mm_out_overlap"
                or backend == "experimental_separable_fft_library_skip_mm_out_overlap_after_frontend"
                or separable_cublaslt_algo_index is not None
            ),
            overlap_skip_stage=(
                "after_frontend"
                if hybrid_inverse is not None or backend == "experimental_separable_fft_library_skip_mm_out_overlap_after_frontend"
                or separable_cublaslt_algo_index is not None
                else "early"
            ),
            skip_conv_impl=(
                "mm_out"
                if hybrid_inverse is not None or backend in {
                    "experimental_separable_fft_library_skip_mm_out_overlap",
                    "experimental_separable_fft_library_skip_cublaslt_mm_out_overlap",
                    "experimental_separable_fft_library_skip_mm_out_overlap_after_frontend",
                }
                or separable_cublaslt_algo_index is not None
                else native_skip_conv_impl
            ),
            tail_epilogue_impl=native_tail_epilogue_impl,
            spectral_mul_impl=separable_fft_spectral_mul_impl,
            cublaslt_algo_index=separable_cublaslt_algo_index,
            full_fft_frontend=hybrid_inverse is not None,
            spectral_l2_persisting_window_bytes=None if hybrid_inverse is None else hybrid_inverse[1],
        )
        packed_weight = packed.w_complex.contiguous()
        if hybrid_inverse is not None and hybrid_inverse[1] is not None:
            op.prepare_l2_persisting_weight(packed_weight)

        def run_experimental_separable_fft_library_skip() -> torch.Tensor:
            return op(
                x,
                packed_weight,
                skip_weight=skip.weight,
                skip_bias=skip.bias,
                apply_gelu=apply_gelu,
            )

        def experimental_separable_fft_library_skip_metadata() -> dict[str, Any]:
            return {
                "backend_family": backend,
                "requested_gather_impl": "separable_pruned_fft",
                "resolved_default_gather_impl": "separable_pruned_fft",
                "runtime_gather_impl": op.last_runtime_gather_impl,
                "requested_scatter_impl": "separable_pruned_fft",
                "resolved_default_scatter_impl": "separable_pruned_fft",
                "runtime_scatter_impl": op.last_runtime_scatter_impl,
                "requested_spectral_mul_impl": separable_fft_spectral_mul_impl,
                "runtime_spectral_mul_impl": op.last_runtime_spectral_mul_impl,
                "frontend_specialization": op.last_frontend_specialization,
                "frontend_spectral_mul_path": op.last_frontend_spectral_mul_path,
                "inverse_backend_policy": "fixed",
                "configured_inverse_backend": "separable_fft_fused_tail",
                "runtime_inverse_backend": op.last_runtime_inverse_backend,
                "overlap_skip": bool(op.overlap_skip),
                "inverse_selection_mode": "configured_default",
                "inverse_selection_reason": "experimental_separable_fft_fused_tail",
                "resolved_skip_conv_impl": op.last_resolved_skip_conv_impl,
                "tail_epilogue_impl": op.tail_epilogue_impl,
                "tail_has_bias_fused": bool(op.last_tail_has_bias_fused),
                "use_cufft_tail": bool(op.last_use_cufft_tail),
            }

        setattr(run_experimental_separable_fft_library_skip, "cleanup", op.cleanup)
        return attach_metadata(
            run_experimental_separable_fft_library_skip,
            experimental_separable_fft_library_skip_metadata,
        )

    separable_front_algo_prefix = "experimental_separable_front_native_inverse_mm_out_cublaslt_algo"
    separable_front_algo_suffix = "_overlap_after_frontend"
    separable_front_algo_early_suffix = "_overlap_early"
    separable_front_cublaslt_algo_index: int | None = None
    separable_front_algo_stage: str | None = None
    separable_front_oc2_u8 = (
        backend
        == "experimental_separable_front_native_inverse_mm_out_gemv_bs1_oc2_cg_u8_overlap_after_frontend"
    )
    separable_front_l2_prefix = (
        "experimental_separable_front_native_inverse_mm_out_gemv_bs1_oc2_cg_u8_l2p"
    )
    separable_front_l2_suffix = "_overlap_after_frontend"
    separable_front_l2_window_bytes: int | None = None
    separable_front_cublaslt_l2 = False
    if backend.startswith(separable_front_l2_prefix) and backend.endswith(separable_front_l2_suffix):
        l2_mib_text = backend[
            len(separable_front_l2_prefix) : -len(separable_front_l2_suffix)
        ]
        if l2_mib_text.isdigit() and int(l2_mib_text) in {
            8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25
        }:
            separable_front_l2_window_bytes = int(l2_mib_text) << 20
    separable_front_cublaslt_l2_prefix = (
        "experimental_separable_front_native_inverse_mm_out_cublaslt_algo1_l2p"
    )
    if (
        backend.startswith(separable_front_cublaslt_l2_prefix)
        and backend.endswith(separable_front_l2_suffix)
    ):
        l2_mib_text = backend[
            len(separable_front_cublaslt_l2_prefix) : -len(separable_front_l2_suffix)
        ]
        if l2_mib_text.isdigit() and int(l2_mib_text) in {
            8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25
        }:
            separable_front_l2_window_bytes = int(l2_mib_text) << 20
            separable_front_cublaslt_l2 = True
            separable_front_cublaslt_algo_index = 1
            separable_front_algo_stage = "after_frontend"
    separable_front_mode_major = (
        backend
        == "experimental_separable_front_native_inverse_mm_out_cublaslt_algo1_mode_major_overlap_after_frontend"
    )
    separable_front_tiled_columns = (
        backend
        == "experimental_separable_front_native_inverse_mm_out_cublaslt_algo1_tiled_columns_overlap_after_frontend"
    )
    separable_front_cufft_store_callback = (
        backend
        == "experimental_separable_front_native_inverse_mm_out_cublaslt_algo1_cufft_store_callback_overlap_after_frontend"
    )
    if separable_front_mode_major:
        separable_front_cublaslt_algo_index = 1
        separable_front_algo_stage = "after_frontend"
    if separable_front_tiled_columns:
        separable_front_cublaslt_algo_index = 1
        separable_front_algo_stage = "after_frontend"
    if separable_front_cufft_store_callback:
        separable_front_cublaslt_algo_index = 1
        separable_front_algo_stage = "after_frontend"
    if backend.startswith(separable_front_algo_prefix) and backend.endswith(separable_front_algo_suffix):
        algo_text = backend[len(separable_front_algo_prefix) : -len(separable_front_algo_suffix)]
        if algo_text.isdigit():
            separable_front_cublaslt_algo_index = int(algo_text)
            separable_front_algo_stage = "after_frontend"
    elif backend.startswith(separable_front_algo_prefix) and backend.endswith(separable_front_algo_early_suffix):
        algo_text = backend[len(separable_front_algo_prefix) : -len(separable_front_algo_early_suffix)]
        if algo_text.isdigit():
            separable_front_cublaslt_algo_index = int(algo_text)
            separable_front_algo_stage = "early"

    if (
        separable_front_cublaslt_algo_index is not None
        or separable_front_l2_window_bytes is not None
        or separable_front_oc2_u8
        or backend in {
        "experimental_separable_front_native_inverse",
        "experimental_separable_front_native_inverse_overlap",
        "experimental_separable_front_native_inverse_cublaslt",
        "experimental_separable_front_native_inverse_cublaslt_overlap",
        "experimental_separable_front_native_inverse_mm_out_overlap",
        "experimental_separable_front_native_inverse_cublaslt_mm_out_overlap",
        "experimental_separable_front_native_inverse_mm_out_overlap_after_frontend",
        "experimental_separable_front_native_inverse_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend",
        }
    ):
        separable_front_spectral_mul_impl = (
            "cublaslt_strided"
            if separable_front_cublaslt_l2
            else (
                "gemv_bs1_oc2_cg_u8"
                if separable_front_oc2_u8 or separable_front_l2_window_bytes is not None
                else (
                    "gemv_bs1_oc2_cg"
                    if backend == "experimental_separable_front_native_inverse_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend"
                    else ("cublaslt_strided" if "cublaslt" in backend else "gemm")
                )
            )
        )
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError(f"Packed complex weights are required for {backend}.")
        separable_op_config = dict(
            batch_size=int(x.shape[0]),
            in_channels=int(spectral.weights1.shape[0]),
            out_channels=int(spectral.weights1.shape[1]),
            basis=basis,
            device=x.device,
            highk_scatter_impl=native_scatter_impl,
            inverse_backend=(
                "cufft_c2r_store_callback"
                if separable_front_cufft_store_callback
                else "cufft_c2r"
            ),
            inverse_backend_policy=(
                "fixed"
                if separable_front_cufft_store_callback
                or backend == "experimental_separable_front_native_inverse_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend"
                or separable_front_oc2_u8
                or separable_front_l2_window_bytes is not None
                else native_inverse_backend_policy
            ),
            overlap_skip=(
                native_overlap_skip
                or backend == "experimental_separable_front_native_inverse_overlap"
                or backend == "experimental_separable_front_native_inverse_cublaslt_overlap"
                or backend == "experimental_separable_front_native_inverse_mm_out_overlap"
                or backend == "experimental_separable_front_native_inverse_cublaslt_mm_out_overlap"
                or backend == "experimental_separable_front_native_inverse_mm_out_overlap_after_frontend"
                or backend == "experimental_separable_front_native_inverse_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend"
                or separable_front_oc2_u8
                or separable_front_l2_window_bytes is not None
                or separable_front_cublaslt_algo_index is not None
            ),
            overlap_skip_stage=(
                "after_frontend"
                if backend in {
                    "experimental_separable_front_native_inverse_mm_out_overlap_after_frontend",
                    "experimental_separable_front_native_inverse_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend",
                }
                or separable_front_oc2_u8
                or separable_front_l2_window_bytes is not None
                or separable_front_algo_stage == "after_frontend"
                else "early"
            ),
            skip_conv_impl=(
                "mm_out"
                if backend in {
                    "experimental_separable_front_native_inverse_mm_out_overlap",
                    "experimental_separable_front_native_inverse_cublaslt_mm_out_overlap",
                    "experimental_separable_front_native_inverse_mm_out_overlap_after_frontend",
                    "experimental_separable_front_native_inverse_mm_out_gemv_bs1_oc2_cg_overlap_after_frontend",
                }
                or separable_front_oc2_u8
                or separable_front_l2_window_bytes is not None
                or separable_front_cublaslt_algo_index is not None
                else native_skip_conv_impl
            ),
            tail_epilogue_impl=native_tail_epilogue_impl,
            spectral_mul_impl=separable_front_spectral_mul_impl,
            cublaslt_algo_index=separable_front_cublaslt_algo_index,
            spectral_l2_persisting_window_bytes=separable_front_l2_window_bytes,
            frontend_layout=(
                "mode_major_copy"
                if separable_front_mode_major
                else ("contig_pack_tiled" if separable_front_tiled_columns else "contig_pack")
            ),
        )
        if execution_overrides:
            allowed = {'frontend_layout', 'skip_conv_impl', 'overlap_skip', 'overlap_skip_stage',
                       'spectral_mul_impl', 'spectral_l2_persisting_window_bytes'}
            if set(execution_overrides) - allowed:
                raise ValueError('Unsupported separable frontend execution switch')
            separable_op_config.update(execution_overrides)
        op = ExperimentalSeparableFrontNativeInverseOp(**separable_op_config)
        separable_front_spectral_mul_impl = op.separable_front_spectral_mul_impl
        separable_front_l2_window_bytes = op.spectral_l2_persisting_window_bytes
        packed_weight = packed.w_complex.contiguous()
        if separable_front_l2_window_bytes is not None:
            op.prepare_l2_persisting_weight(packed_weight)

        def run_experimental_separable_front_native_inverse() -> torch.Tensor:
            return op(
                x,
                packed_weight,
                skip_weight=skip.weight,
                skip_bias=skip.bias,
                apply_gelu=apply_gelu,
            )

        if separable_front_l2_window_bytes is not None:
            def configure_experimental_separable_front_graph(raw_graph_handle: int) -> dict[str, object]:
                return op.configure_l2_persisting_graph(raw_graph_handle, packed_weight)

            setattr(
                run_experimental_separable_front_native_inverse,
                "configure_cuda_graph",
                configure_experimental_separable_front_graph,
            )

        def experimental_separable_front_native_inverse_metadata() -> dict[str, Any]:
            selection = op.last_inverse_selection
            return {
                "backend_family": backend,
                "requested_gather_impl": "separable_pruned_front",
                "resolved_default_gather_impl": "separable_pruned_front",
                "runtime_gather_impl": op.last_runtime_gather_impl,
                "requested_scatter_impl": op.highk_scatter_impl_requested,
                "resolved_default_scatter_impl": op.highk_scatter_impl,
                "runtime_scatter_impl": op.last_runtime_scatter_impl,
                "requested_spectral_mul_impl": separable_front_spectral_mul_impl,
                "runtime_spectral_mul_impl": op.last_runtime_spectral_mul_impl,
                "spectral_l2_persisting_window_bytes": op.spectral_l2_persisting_window_bytes,
                "spectral_l2_persisting_config": op.last_l2_persisting_config,
                "spectral_l2_persisting_graph_config": op.last_l2_persisting_graph_config,
                "frontend_specialization": op.last_frontend_specialization,
                "frontend_spectral_mul_path": op.last_frontend_spectral_mul_path,
                "inverse_backend_policy": op.inverse_backend_policy,
                "configured_inverse_backend": op.inverse_backend,
                "runtime_inverse_backend": op.last_runtime_inverse_backend,
                "overlap_skip": bool(op.overlap_skip),
                "inverse_selection_mode": None if selection is None else str(selection.selection_mode),
                "inverse_selection_reason": None if selection is None else str(selection.reason),
                "resolved_skip_conv_impl": op.last_resolved_skip_conv_impl,
                "tail_epilogue_impl": op.tail_epilogue_impl,
                "tail_has_bias_fused": bool(op.last_tail_has_bias_fused),
                "use_cufft_tail": bool(op.last_use_cufft_tail),
            }

        setattr(run_experimental_separable_front_native_inverse, "cleanup", op.cleanup)
        return attach_metadata(
            run_experimental_separable_front_native_inverse,
            experimental_separable_front_native_inverse_metadata,
        )

    if backend in {
        "native_highk_library_skip_force_gemv_bs1",
        "native_highk_library_skip_force_gemv_bs1_oc1",
        "native_highk_library_skip_force_gemv_bs1_oc2",
        "native_highk_library_skip_force_gemv_bs1_oc2wg2",
        "native_highk_library_skip_force_gemv_bs1_oc2wg4",
        "native_highk_library_skip_force_gemv_bs1_persistent",
        "native_highk_library_skip_force_gemv_bs1_splitk32",
        "native_highk_library_skip_force_gemv_bs1_splitk8",
        "native_highk_library_skip_force_gemv_bs1_scatter_full",
        "native_highk_library_skip_force_gemv_bs1_splitk32_scatter_full",
        "native_highk_library_skip_force_gemv_bs1_fused_gather",
        "native_highk_library_skip_force_gemv_bs1_fused_gather_scatter_full",
    }:
        if int(x.shape[0]) != 1:
            raise ValueError(f"{backend} requires batch size == 1.")
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError(f"Packed complex weights are required for {backend}.")
        if backend.endswith("_oc1"):
            spectral_mul_impl = "gemv_bs1_oc1"
        elif backend.endswith("_oc2"):
            spectral_mul_impl = "gemv_bs1_oc2"
        elif backend.endswith("_oc2wg2"):
            spectral_mul_impl = "gemv_bs1_oc2wg2"
        elif backend.endswith("_oc2wg4"):
            spectral_mul_impl = "gemv_bs1_oc2wg4"
        elif backend.endswith("_persistent"):
            spectral_mul_impl = "gemv_bs1_persistent"
        elif backend.endswith("_fused_gather"):
            spectral_mul_impl = "gemv_bs1_fused_gather"
        elif backend.endswith("_fused_gather_scatter_full"):
            spectral_mul_impl = "gemv_bs1_fused_gather_scatter_full"
        elif backend.endswith("_scatter_full"):
            if backend.endswith("_splitk32_scatter_full"):
                spectral_mul_impl = "gemv_bs1_splitk32_scatter_full"
            else:
                spectral_mul_impl = "gemv_bs1_scatter_full"
        elif backend.endswith("_splitk8"):
            spectral_mul_impl = "gemv_bs1_splitk8"
        elif backend.endswith("_splitk32"):
            spectral_mul_impl = "gemv_bs1_splitk32"
        else:
            spectral_mul_impl = "gemv_bs1"
        op = NativeHighKSpectralLibrarySkipOp(
            batch_size=int(x.shape[0]),
            in_channels=int(spectral.weights1.shape[0]),
            out_channels=int(spectral.weights1.shape[1]),
            basis=basis,
            device=x.device,
            highk_gather_impl=native_gather_impl,
            highk_scatter_impl=native_scatter_impl,
            inverse_backend="cufft_c2r",
            inverse_backend_policy=native_inverse_backend_policy,
            overlap_skip=False,
            skip_conv_impl=native_skip_conv_impl,
            tail_epilogue_impl=native_tail_epilogue_impl,
            spectral_mul_impl=spectral_mul_impl,
        )
        packed_weight = packed.w_complex.contiguous()
        def run_native_highk_library_skip_force_gemv_bs1() -> torch.Tensor:
            return op(
                x,
                packed_weight,
                skip_weight=skip.weight,
                skip_bias=skip.bias,
                apply_gelu=apply_gelu,
            )

        def native_highk_library_skip_force_gemv_bs1_metadata() -> dict[str, Any]:
            selection = op.last_inverse_selection
            return {
                "backend_family": backend,
                "requested_gather_impl": op.highk_gather_impl_requested,
                "resolved_default_gather_impl": op.highk_gather_impl,
                "runtime_gather_impl": op.last_runtime_gather_impl,
                "requested_scatter_impl": op.highk_scatter_impl_requested,
                "resolved_default_scatter_impl": op.highk_scatter_impl,
                "runtime_scatter_impl": op.last_runtime_scatter_impl,
                "requested_spectral_mul_impl": op.spectral_mul_impl,
                "runtime_spectral_mul_impl": op.last_runtime_spectral_mul_impl,
                "frontend_specialization": op.last_frontend_specialization,
                "frontend_spectral_mul_path": op.last_frontend_spectral_mul_path,
                "inverse_backend_policy": op.inverse_backend_policy,
                "configured_inverse_backend": op.inverse_backend,
                "runtime_inverse_backend": op.last_runtime_inverse_backend,
                "inverse_selection_mode": None if selection is None else str(selection.selection_mode),
                "inverse_selection_reason": None if selection is None else str(selection.reason),
                "resolved_skip_conv_impl": op.last_resolved_skip_conv_impl,
                "tail_epilogue_impl": op.tail_epilogue_impl,
                "tail_has_bias_fused": bool(op.last_tail_has_bias_fused),
                "use_cufft_tail": bool(op.last_use_cufft_tail),
            }

        return attach_metadata(
            run_native_highk_library_skip_force_gemv_bs1,
            native_highk_library_skip_force_gemv_bs1_metadata,
        )

    if backend == "native_highk_library_skip_force_gemv_bs1_tiled8x32":
        if int(x.shape[0]) != 1:
            raise ValueError("native_highk_library_skip_force_gemv_bs1_tiled8x32 requires batch size == 1.")
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError("Packed complex weights are required for native_highk_library_skip_force_gemv_bs1_tiled8x32.")
        op = NativeHighKSpectralLibrarySkipOp(
            batch_size=int(x.shape[0]),
            in_channels=int(spectral.weights1.shape[0]),
            out_channels=int(spectral.weights1.shape[1]),
            basis=basis,
            device=x.device,
            highk_gather_impl="tiled8x32",
            highk_scatter_impl=native_scatter_impl,
            inverse_backend="cufft_c2r",
            inverse_backend_policy=native_inverse_backend_policy,
            overlap_skip=False,
            skip_conv_impl=native_skip_conv_impl,
            tail_epilogue_impl=native_tail_epilogue_impl,
            spectral_mul_impl="gemv_bs1",
        )
        packed_weight = packed.w_complex.contiguous()
        def run_native_highk_library_skip_force_gemv_bs1_tiled8x32() -> torch.Tensor:
            return op(
                x,
                packed_weight,
                skip_weight=skip.weight,
                skip_bias=skip.bias,
                apply_gelu=apply_gelu,
            )

        def native_highk_library_skip_force_gemv_bs1_tiled8x32_metadata() -> dict[str, Any]:
            selection = op.last_inverse_selection
            return {
                "backend_family": "native_highk_library_skip_force_gemv_bs1_tiled8x32",
                "requested_gather_impl": op.highk_gather_impl_requested,
                "resolved_default_gather_impl": op.highk_gather_impl,
                "runtime_gather_impl": op.last_runtime_gather_impl,
                "requested_scatter_impl": op.highk_scatter_impl_requested,
                "resolved_default_scatter_impl": op.highk_scatter_impl,
                "runtime_scatter_impl": op.last_runtime_scatter_impl,
                "requested_spectral_mul_impl": op.spectral_mul_impl,
                "runtime_spectral_mul_impl": op.last_runtime_spectral_mul_impl,
                "frontend_specialization": op.last_frontend_specialization,
                "frontend_spectral_mul_path": op.last_frontend_spectral_mul_path,
                "inverse_backend_policy": op.inverse_backend_policy,
                "configured_inverse_backend": op.inverse_backend,
                "runtime_inverse_backend": op.last_runtime_inverse_backend,
                "inverse_selection_mode": None if selection is None else str(selection.selection_mode),
                "inverse_selection_reason": None if selection is None else str(selection.reason),
                "resolved_skip_conv_impl": op.last_resolved_skip_conv_impl,
                "tail_epilogue_impl": op.tail_epilogue_impl,
                "tail_has_bias_fused": bool(op.last_tail_has_bias_fused),
                "use_cufft_tail": bool(op.last_use_cufft_tail),
            }

        return attach_metadata(
            run_native_highk_library_skip_force_gemv_bs1_tiled8x32,
            native_highk_library_skip_force_gemv_bs1_tiled8x32_metadata,
        )

    if backend == "native_highk_library_skip_force_gemv_bs1_transposed":
        if int(x.shape[0]) != 1:
            raise ValueError("native_highk_library_skip_force_gemv_bs1_transposed requires batch size == 1.")
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError("Packed complex weights are required for native_highk_library_skip_force_gemv_bs1_transposed.")
        op = NativeHighKSpectralLibrarySkipOp(
            batch_size=int(x.shape[0]),
            in_channels=int(spectral.weights1.shape[0]),
            out_channels=int(spectral.weights1.shape[1]),
            basis=basis,
            device=x.device,
            highk_gather_impl=native_gather_impl,
            highk_scatter_impl=native_scatter_impl,
            inverse_backend="cufft_c2r",
            inverse_backend_policy=native_inverse_backend_policy,
            overlap_skip=False,
            skip_conv_impl=native_skip_conv_impl,
            tail_epilogue_impl=native_tail_epilogue_impl,
            spectral_mul_impl="gemv_bs1_transposed",
        )
        packed_weight_transposed = packed.w_complex.permute(0, 2, 1).contiguous()

        def run_native_highk_library_skip_force_gemv_bs1_transposed() -> torch.Tensor:
            return op(
                x,
                packed_weight_transposed,
                skip_weight=skip.weight,
                skip_bias=skip.bias,
                apply_gelu=apply_gelu,
            )

        def native_highk_library_skip_force_gemv_bs1_transposed_metadata() -> dict[str, Any]:
            selection = op.last_inverse_selection
            return {
                "backend_family": "native_highk_library_skip_force_gemv_bs1_transposed",
                "requested_gather_impl": op.highk_gather_impl_requested,
                "resolved_default_gather_impl": op.highk_gather_impl,
                "runtime_gather_impl": op.last_runtime_gather_impl,
                "requested_scatter_impl": op.highk_scatter_impl_requested,
                "resolved_default_scatter_impl": op.highk_scatter_impl,
                "runtime_scatter_impl": op.last_runtime_scatter_impl,
                "requested_spectral_mul_impl": op.spectral_mul_impl,
                "runtime_spectral_mul_impl": op.last_runtime_spectral_mul_impl,
                "frontend_specialization": op.last_frontend_specialization,
                "frontend_spectral_mul_path": op.last_frontend_spectral_mul_path,
                "inverse_backend_policy": op.inverse_backend_policy,
                "configured_inverse_backend": op.inverse_backend,
                "runtime_inverse_backend": op.last_runtime_inverse_backend,
                "inverse_selection_mode": None if selection is None else str(selection.selection_mode),
                "inverse_selection_reason": None if selection is None else str(selection.reason),
                "resolved_skip_conv_impl": op.last_resolved_skip_conv_impl,
                "tail_epilogue_impl": op.tail_epilogue_impl,
                "tail_has_bias_fused": bool(op.last_tail_has_bias_fused),
                "use_cufft_tail": bool(op.last_use_cufft_tail),
            }

        return attach_metadata(
            run_native_highk_library_skip_force_gemv_bs1_transposed,
            native_highk_library_skip_force_gemv_bs1_transposed_metadata,
        )

    if backend in {
        "native_highk_pruned_fft",
        "native_highk_pruned_height_direct_width",
        "native_highk_direct_idft",
        "native_highk_split_quad_pruned_fft",
    }:
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError(f"Packed complex weights are required for {backend}.")
        inverse_backend = {
            "native_highk_pruned_fft": "pruned_fft",
            "native_highk_pruned_height_direct_width": "pruned_height_direct_width",
            "native_highk_direct_idft": "direct_idft",
            "native_highk_split_quad_pruned_fft": "split_quad_pruned_fft",
        }[backend]
        op = NativeHighKSpectralLibrarySkipOp(
            batch_size=int(x.shape[0]),
            in_channels=int(spectral.weights1.shape[0]),
            out_channels=int(spectral.weights1.shape[1]),
            basis=basis,
            device=x.device,
            highk_gather_impl=native_gather_impl,
            highk_scatter_impl=native_scatter_impl,
            inverse_backend=inverse_backend,
            inverse_backend_policy="fixed",
            overlap_skip=False,
            skip_conv_impl=native_skip_conv_impl,
            tail_epilogue_impl=native_tail_epilogue_impl,
        )
        packed_weight = packed.w_complex.contiguous()

        def run_native_highk_fixed_inverse() -> torch.Tensor:
            return op(
                x,
                packed_weight,
                skip_weight=skip.weight,
                skip_bias=skip.bias,
                apply_gelu=apply_gelu,
            )

        def native_highk_fixed_inverse_metadata() -> dict[str, Any]:
            selection = op.last_inverse_selection
            return {
                "backend_family": backend,
                "requested_gather_impl": op.highk_gather_impl_requested,
                "resolved_default_gather_impl": op.highk_gather_impl,
                "runtime_gather_impl": op.last_runtime_gather_impl,
                "requested_scatter_impl": op.highk_scatter_impl_requested,
                "resolved_default_scatter_impl": op.highk_scatter_impl,
                "runtime_scatter_impl": op.last_runtime_scatter_impl,
                "requested_spectral_mul_impl": op.spectral_mul_impl,
                "runtime_spectral_mul_impl": op.last_runtime_spectral_mul_impl,
                "frontend_specialization": op.last_frontend_specialization,
                "frontend_spectral_mul_path": op.last_frontend_spectral_mul_path,
                "inverse_backend_policy": op.inverse_backend_policy,
                "configured_inverse_backend": op.inverse_backend,
                "runtime_inverse_backend": op.last_runtime_inverse_backend,
                "inverse_selection_mode": None if selection is None else str(selection.selection_mode),
                "inverse_selection_reason": None if selection is None else str(selection.reason),
                "resolved_skip_conv_impl": op.last_resolved_skip_conv_impl,
                "tail_epilogue_impl": op.tail_epilogue_impl,
                "tail_has_bias_fused": bool(op.last_tail_has_bias_fused),
                "use_cufft_tail": bool(op.last_use_cufft_tail),
            }

        return attach_metadata(run_native_highk_fixed_inverse, native_highk_fixed_inverse_metadata)

    if backend == "native_highk_library_skip_defer_tail":
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError("Packed complex weights are required for native_highk_library_skip_defer_tail.")
        op = NativeHighKSpectralLibrarySkipOp(
            batch_size=int(x.shape[0]),
            in_channels=int(spectral.weights1.shape[0]),
            out_channels=int(spectral.weights1.shape[1]),
            basis=basis,
            device=x.device,
            highk_gather_impl=native_gather_impl,
            highk_scatter_impl=native_scatter_impl,
            inverse_backend="cufft_c2r_defer_skip_tail",
            inverse_backend_policy="fixed",
            overlap_skip=False,
            skip_conv_impl=native_skip_conv_impl,
            tail_epilogue_impl=native_tail_epilogue_impl,
        )
        packed_weight = packed.w_complex.contiguous()
        return lambda: op(
            x,
            packed_weight,
            skip_weight=skip.weight,
            skip_bias=skip.bias,
            apply_gelu=apply_gelu,
        )

    if backend in {
        "experimental_vendor_v2_fused_mainline",
        "experimental_vendor_v2_front_split",
        "experimental_vendor_v2_tail_then_epilogue",
        "experimental_vendor_v2_tail_split",
        "experimental_vendor_v2_cublaslt_tail",
        "experimental_vendor_v2_front_split_tail_split",
    }:
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError(f"Packed complex weights are required for {backend}.")
        frontend_dataflow = "fused_r2c_gather"
        inverse_dataflow = "fused_scatter_irfft_skip"
        if backend == "experimental_vendor_v2_front_split":
            frontend_dataflow = "split_r2c_then_gather"
        elif backend == "experimental_vendor_v2_tail_then_epilogue":
            inverse_dataflow = "scatter_irfft_then_tail"
        elif backend == "experimental_vendor_v2_tail_split":
            inverse_dataflow = "split_scatter_irfft_then_tail"
        elif backend == "experimental_vendor_v2_cublaslt_tail":
            inverse_dataflow = "scatter_irfft_then_cublaslt_skip"
        elif backend == "experimental_vendor_v2_front_split_tail_split":
            frontend_dataflow = "split_r2c_then_gather"
            inverse_dataflow = "split_scatter_irfft_then_tail"
        op = ExperimentalVendorDataflowV2Op(
            batch_size=int(x.shape[0]),
            in_channels=int(spectral.weights1.shape[0]),
            out_channels=int(spectral.weights1.shape[1]),
            basis=basis,
            device=x.device,
            highk_gather_impl=native_gather_impl,
            highk_scatter_impl=native_scatter_impl,
            frontend_dataflow=frontend_dataflow,
            spectral_mul_impl="gemm",
            inverse_dataflow=inverse_dataflow,
            skip_conv_impl=native_skip_conv_impl,
            tail_epilogue_impl=native_tail_epilogue_impl,
        )
        packed_weight = packed.w_complex.contiguous()
        return lambda: op(
            x,
            packed_weight,
            skip_weight=skip.weight,
            skip_bias=skip.bias,
            apply_gelu=apply_gelu,
        )

    if backend in {
        "experimental_custom_v3_direct_gemm_triton_width",
        "experimental_custom_v3_split_gemm_triton_width",
        "experimental_custom_v3_libraryfused_gemm_triton_width",
        "experimental_custom_v3_direct_fusedheight_triton_width",
    }:
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl="bmm_complex")
        if packed.w_complex is None:
            raise ValueError(f"Packed complex weights are required for {backend}.")
        frontend_dataflow = "direct_rfft_gather"
        spectral_core_impl = "gemm"
        if backend == "experimental_custom_v3_split_gemm_triton_width":
            frontend_dataflow = "split_rfft_then_gather"
        elif backend == "experimental_custom_v3_libraryfused_gemm_triton_width":
            frontend_dataflow = "library_fused_gather"
        elif backend == "experimental_custom_v3_direct_fusedheight_triton_width":
            frontend_dataflow = "direct_rfft_gather"
            spectral_core_impl = "fused_cgemm_idft_height"
        op = ExperimentalCustomDataflowV3Op(
            batch_size=int(x.shape[0]),
            in_channels=int(spectral.weights1.shape[0]),
            out_channels=int(spectral.weights1.shape[1]),
            basis=basis,
            device=x.device,
            highk_gather_impl=native_gather_impl,
            frontend_dataflow=frontend_dataflow,
            spectral_core_impl=spectral_core_impl,
            inverse_backend="triton_width_fused_skip_conv",
            skip_conv_impl=native_skip_conv_impl,
        )
        packed_weight = packed.w_complex.contiguous()
        return lambda: op(
            x,
            packed_weight,
            skip_weight=skip.weight,
            skip_bias=skip.bias,
            apply_gelu=apply_gelu,
        )

    if backend in {"autospectral_planner_default", "autospectral_planner_level", "autospectral_auto"}:
        selection_mode = {
            "autospectral_planner_default": "planner_default",
            "autospectral_planner_level": "planner_level",
            "autospectral_auto": "final",
        }[backend]
        return AutoSpectralLayerAutoBlock(
            x=x,
            spectral=spectral,
            skip=skip,
            basis=basis,
            apply_gelu=apply_gelu,
            planner_rules=autospectral_planner_rules,
            selection_mode=selection_mode,
            max_probe_candidates=int(autospectral_max_probe_candidates),
            max_family_local_probe_candidates=int(autospectral_max_family_local_probe_candidates),
            autotune_probe_warmup=int(autospectral_autotune_probe_warmup),
            autotune_probe_repeats=int(autospectral_autotune_probe_repeats),
            operator_version=str(autospectral_operator_version),
        )

    raise ValueError(f"Unsupported backend {backend!r}.")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark standard FNO layer backends against an explicit vendor-library reference "
            "(cuFFT + cuBLAS + cuDNN), not just PyTorch eager."
        )
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-sizes", type=str, default="1,4,16")
    parser.add_argument("--channels", type=str, default="32,64,128")
    parser.add_argument(
        "--in-channels",
        type=str,
        default=None,
        help="Optional comma-separated input-channel list. If set with --out-channels, overrides symmetric --channels.",
    )
    parser.add_argument(
        "--out-channels",
        type=str,
        default=None,
        help="Optional comma-separated output-channel list. If set with --in-channels, overrides symmetric --channels.",
    )
    parser.add_argument("--fft-sizes", type=str, default="128,256,512,1024")
    parser.add_argument(
        "--fft-shapes",
        type=str,
        default=None,
        help=(
            "Optional comma-separated FFT shapes such as 128x256,256x128. "
            "If omitted, --fft-sizes keeps the legacy square NxN behavior."
        ),
    )
    parser.add_argument("--modes", type=str, default="8,16,24,32,48,64")
    parser.add_argument(
        "--modes-h",
        type=str,
        default=None,
        help=(
            "Optional comma-separated retained-mode counts along height. Must be used "
            "with --modes-w; their Cartesian product replaces the diagonal --modes sweep."
        ),
    )
    parser.add_argument(
        "--modes-w",
        type=str,
        default=None,
        help=(
            "Optional comma-separated retained-mode counts along rFFT width. Must be used "
            "with --modes-h; their Cartesian product replaces the diagonal --modes sweep."
        ),
    )
    parser.add_argument(
        "--backends",
        type=str,
        default="vendor_library_reference,hybrid_fft_gather,fft_fused_gather,native_highk_library_skip",
        help="Comma-separated list of backends to benchmark. `vendor_library_reference` must be included.",
    )
    parser.add_argument("--autospectral-planner-rules", type=Path, default=DEFAULT_PLANNER_RULES)
    parser.add_argument("--autospectral-max-probe-candidates", type=int, default=4)
    parser.add_argument("--autospectral-max-family-local-probe-candidates", type=int, default=4)
    parser.add_argument("--autospectral-autotune-probe-warmup", type=int, default=1)
    parser.add_argument("--autospectral-autotune-probe-repeats", type=int, default=2)
    parser.add_argument(
        "--autospectral-operator-version",
        type=str,
        default="vendor_library_layer_compare_auto_v1",
    )
    parser.add_argument(
        "--pairwise-selector-coefficients",
        type=Path,
        default=DEFAULT_PAIRWISE_COEFFICIENTS,
        help="Coefficient CSV for `paper_pairwise_selector`.",
    )
    parser.add_argument("--include-torch-eager", action="store_true")
    parser.add_argument("--vendor-pack-impl", type=str, default="aten_copy", choices=["aten_copy", "native_copy"])
    parser.add_argument("--vendor-skip-conv-impl", type=str, default="cudnn_out", choices=["cudnn_out", "aten_out", "functional"])
    parser.add_argument(
        "--native-gather-impl",
        type=str,
        default="auto",
        choices=["auto", "generic", "tiled32x8", "tiled32x16", "tiled64x8", "tiled32x8_vec2", "tiled16x16", "tiled8x32"],
    )
    parser.add_argument(
        "--native-scatter-impl",
        type=str,
        default="auto",
        choices=[
            "auto",
            "memset_scatter",
            "zero_full",
            "write_low_only",
            "write_low_only_async_reset",
            "zero_mode_slab",
            "zero_mode_slab_ct4",
            "zero_mode_slab_ct16",
            "zero_mode_slab_ct32",
            "zero_mode_slab_split",
        ],
    )
    parser.add_argument("--native-inverse-backend-policy", type=str, default="auto", choices=["fixed", "auto"])
    parser.add_argument("--native-overlap-skip", action="store_true")
    parser.add_argument("--native-skip-conv-impl", type=str, default="auto", choices=["auto", "functional", "aten_out", "cudnn_out_fused_bias"])
    parser.add_argument(
        "--native-tail-epilogue-impl",
        type=str,
        default="flat",
        choices=["auto", "flat", "rowvec", "channel_vec1", "channel_vec2", "channel_vec4"],
    )
    parser.add_argument("--execution-mode", type=str, default="cudagraph", choices=["eager", "cudagraph"])
    parser.add_argument("--apply-gelu", action="store_true")
    parser.add_argument("--no-apply-gelu", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--target-ms", type=float, default=80.0)
    parser.add_argument("--min-repeats", type=int, default=20)
    parser.add_argument("--max-repeats", type=int, default=400)
    parser.add_argument(
        "--conditioning-ms",
        type=float,
        default=50.0,
        help="Unmeasured per-backend GPU conditioning before the steady-state timing probe.",
    )
    parser.add_argument(
        "--gpu-clock-conditioning-ms",
        type=float,
        default=100.0,
        help="Unmeasured FP32 GEMM burn before each probe/sample to remove backend-order DVFS bias.",
    )
    parser.add_argument(
        "--steady-warmup-runs",
        type=int,
        default=1,
        help="Unrecorded target-length batches after repeat calibration and before formal samples.",
    )
    parser.add_argument(
        "--skip-output-compare",
        action="store_true",
        help="Skip copying full outputs back to CPU for correctness deltas. Useful for very large timing sweeps.",
    )
    parser.add_argument("--seed", type=int, default=20260528)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda"])
    parser.add_argument(
        "--require-min-free-gb",
        type=float,
        default=0.0,
        help=(
            "Optional clean-GPU preflight gate. If positive, the benchmark exits "
            "before allocating tensors unless torch.cuda.mem_get_info reports at "
            "least this many free GiB on the selected visible CUDA device."
        ),
    )
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        help=(
            "Allow TF32 in cuBLAS/cuDNN paths. Disabled by default so exact fp32 "
            "benchmarks do not silently use precision-lowering Tensor Core paths."
        ),
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    torch.set_float32_matmul_precision("high" if args.allow_tf32 else "highest")

    device = torch.device(args.device)
    preflight_cuda_memory = enforce_clean_gpu_preflight(
        device=device,
        out_dir=args.out_dir,
        require_min_free_gb=float(args.require_min_free_gb),
    )
    batch_sizes = parse_int_list(args.batch_sizes)
    channels_list = parse_int_list(args.channels)
    in_channels_list = None if args.in_channels is None else parse_int_list(args.in_channels)
    out_channels_list = None if args.out_channels is None else parse_int_list(args.out_channels)
    channel_pairs = resolve_channel_pairs(
        channels=channels_list,
        in_channels=in_channels_list,
        out_channels=out_channels_list,
    )
    fft_sizes = parse_int_list(args.fft_sizes)
    fft_shapes = parse_fft_shapes(args.fft_shapes, fft_sizes)
    modes_list = parse_int_list(args.modes)
    modes_h_list = None if args.modes_h is None else parse_int_list(args.modes_h)
    modes_w_list = None if args.modes_w is None else parse_int_list(args.modes_w)
    mode_pairs = resolve_mode_pairs(
        modes=modes_list,
        modes_h=modes_h_list,
        modes_w=modes_w_list,
    )
    backends = parse_str_list(args.backends)
    clock_conditioner = CudaClockConditioner(device, args.gpu_clock_conditioning_ms)
    apply_gelu = False if args.no_apply_gelu else True
    if args.include_torch_eager and "torch_eager" not in backends:
        backends.append("torch_eager")
    if "vendor_library_reference" not in backends:
        raise ValueError("`vendor_library_reference` must be included in --backends.")
    if any(
        backend in {"autospectral_planner_default", "autospectral_planner_level", "autospectral_auto"}
        for backend in backends
    ) and not args.autospectral_planner_rules.exists():
        raise ValueError(
            f"AutoSpectral planner rules not found: {args.autospectral_planner_rules}."
        )

    results: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for batch_size in batch_sizes:
        for in_channels, out_channels in channel_pairs:
            for height, width in fft_shapes:
                for modes_h, modes_w in mode_pairs:
                    modes = min(modes_h, modes_w)
                    fft_size = height if height == width else None
                    fft_shape = f"{height}x{width}"
                    if not valid_modes_for_fft_shape(height, width, modes_h, modes_w):
                        skipped.append(
                            {
                                "batch_size": batch_size,
                                "in_channels": in_channels,
                                "out_channels": out_channels,
                                "fft_size": fft_size,
                                "height": height,
                                "width": width,
                                "fft_shape": fft_shape,
                                "modes": modes,
                                "modes_h": modes_h,
                                "modes_w": modes_w,
                                "reason": "invalid_modes_for_fft_shape",
                            }
                        )
                        continue

                    point_seed = (
                        args.seed
                        + batch_size * 100000
                        + in_channels * 1000
                        + out_channels * 100
                        + height * 10
                        + width * 17
                        + modes_h * 19
                        + modes_w * 23
                    )
                    x = None
                    spectral = None
                    skip = None
                    basis = None
                    point_rows: dict[str, dict[str, Any]] = {}
                    output_rows: dict[str, torch.Tensor] = {}
                    try:
                        x, spectral, skip = build_point(
                            batch_size=batch_size,
                            in_channels=in_channels,
                            out_channels=out_channels,
                            height=height,
                            width=width,
                            modes_h=modes_h,
                            modes_w=modes_w,
                            device=device,
                            seed=point_seed,
                        )
                        basis = DFTBasis2D.build(height, width, modes_h, modes_w, device)

                        for backend in backends:
                            fn = None
                            bench_fn = None
                            static_output = None
                            try:
                                fn = make_backend_callable(
                                    backend,
                                    x=x,
                                    spectral=spectral,
                                    skip=skip,
                                    basis=basis,
                                    apply_gelu=apply_gelu,
                                    vendor_pack_impl=args.vendor_pack_impl,
                                    vendor_skip_conv_impl=args.vendor_skip_conv_impl,
                                    native_gather_impl=args.native_gather_impl,
                                    native_scatter_impl=args.native_scatter_impl,
                                    native_inverse_backend_policy=args.native_inverse_backend_policy,
                                    native_overlap_skip=args.native_overlap_skip,
                                    native_skip_conv_impl=args.native_skip_conv_impl,
                                    native_tail_epilogue_impl=args.native_tail_epilogue_impl,
                                    autospectral_planner_rules=args.autospectral_planner_rules,
                                    autospectral_max_probe_candidates=args.autospectral_max_probe_candidates,
                                    autospectral_max_family_local_probe_candidates=args.autospectral_max_family_local_probe_candidates,
                                    autospectral_autotune_probe_warmup=args.autospectral_autotune_probe_warmup,
                                    autospectral_autotune_probe_repeats=args.autospectral_autotune_probe_repeats,
                                    autospectral_operator_version=args.autospectral_operator_version,
                                    pairwise_selector_coefficients=args.pairwise_selector_coefficients,
                                )
                                bench_fn = fn
                                if args.execution_mode == "cudagraph":
                                    bench_fn, static_output = capture_cuda_graph(
                                        fn,
                                        warmup=args.warmup,
                                        device=device,
                                    )
                                else:
                                    if not args.skip_output_compare:
                                        output_rows[backend] = fn().detach().cpu()
                                timing = benchmark_cuda_callable(
                                    bench_fn,
                                    args.warmup if args.execution_mode == "eager" else 0,
                                    args.runs,
                                    args.target_ms,
                                    args.min_repeats,
                                    args.max_repeats,
                                    args.conditioning_ms,
                                    clock_conditioner,
                                    args.steady_warmup_runs,
                                )
                                if args.execution_mode == "cudagraph":
                                    if not args.skip_output_compare:
                                        with torch.no_grad():
                                            output_rows[backend] = bench_fn().detach().cpu()
                                metadata_getter = getattr(fn, "benchmark_metadata", None)
                                backend_metadata = None
                                if callable(metadata_getter):
                                    backend_metadata = metadata_getter()
                                point_rows[backend] = {
                                    "timing": timing,
                                    "execution_mode": args.execution_mode,
                                }
                                if backend_metadata is not None:
                                    point_rows[backend]["backend_metadata"] = backend_metadata
                            except Exception as exc:
                                point_rows[backend] = {
                                    "execution_mode": args.execution_mode,
                                    "error": str(exc),
                                }
                            finally:
                                cleanup_fn = getattr(fn, "cleanup", None)
                                if callable(cleanup_fn):
                                    try:
                                        cleanup_fn()
                                    except Exception:
                                        pass
                                del static_output
                                del bench_fn
                                del fn
                                gc.collect()
                                clear_global_cuda_caches(device)

                        vendor_row = point_rows.get("vendor_library_reference", {})
                        if "timing" not in vendor_row or (
                            not args.skip_output_compare and "vendor_library_reference" not in output_rows
                        ):
                            skipped.append(
                                {
                                    "batch_size": batch_size,
                                    "in_channels": in_channels,
                                    "out_channels": out_channels,
                                    "fft_size": fft_size,
                                    "height": height,
                                    "width": width,
                                    "fft_shape": fft_shape,
                                    "modes": modes,
                                    "modes_h": modes_h,
                                    "modes_w": modes_w,
                                    "reason": "vendor_library_reference_failed",
                                    "error": vendor_row.get("error", "missing_vendor_reference_timing"),
                                }
                            )
                            continue

                        vendor_ms = float(vendor_row["timing"]["median_ms"])
                        for backend in backends:
                            if "timing" not in point_rows.get(backend, {}):
                                continue
                            timing = point_rows[backend]["timing"]
                            point_rows[backend]["speedup_vs_vendor_library_reference"] = vendor_ms / max(
                                float(timing["median_ms"]),
                                1e-12,
                            )
                            if args.skip_output_compare:
                                point_rows[backend]["output_delta_vs_vendor_library_reference"] = {
                                    "mean_rel_l2": float("nan"),
                                    "max_rel_l2": float("nan"),
                                    "max_abs": float("nan"),
                                }
                            else:
                                vendor_out = output_rows["vendor_library_reference"]
                                backend_out = output_rows[backend]
                                point_rows[backend]["output_delta_vs_vendor_library_reference"] = compare_outputs(
                                    vendor_out,
                                    backend_out,
                                )

                        row = {
                            "batch_size": batch_size,
                            "in_channels": in_channels,
                            "out_channels": out_channels,
                            "fft_size": fft_size,
                            "height": height,
                            "width": width,
                            "fft_shape": fft_shape,
                            "modes": modes,
                            "modes_h": modes_h,
                            "modes_w": modes_w,
                            "apply_gelu": bool(apply_gelu),
                            "execution_mode": args.execution_mode,
                            "vendor_pack_impl": args.vendor_pack_impl,
                            "vendor_skip_conv_impl": args.vendor_skip_conv_impl,
                            "native_gather_impl": args.native_gather_impl,
                            "native_scatter_impl": args.native_scatter_impl,
                            "native_inverse_backend_policy": args.native_inverse_backend_policy,
                            "native_skip_conv_impl": args.native_skip_conv_impl,
                            "native_tail_epilogue_impl": args.native_tail_epilogue_impl,
                            "backends": point_rows,
                        }
                        results.append(row)

                        for backend in backends:
                            if "timing" not in point_rows.get(backend, {}):
                                continue
                            timing = point_rows[backend]["timing"]
                            delta = point_rows[backend]["output_delta_vs_vendor_library_reference"]
                            backend_metadata = point_rows[backend].get("backend_metadata", {})
                            final_selected_backend_family = backend_metadata.get("final_selected_backend_family")
                            final_selection_mode = backend_metadata.get("final_selection_mode")
                            planner_autotune_required = backend_metadata.get("planner_autotune_required")
                            flat_rows.append(
                                {
                                    "batch_size": batch_size,
                                    "in_channels": in_channels,
                                    "out_channels": out_channels,
                                    "fft_size": fft_size,
                                    "height": height,
                                    "width": width,
                                    "fft_shape": fft_shape,
                                    "modes": modes,
                                    "modes_h": modes_h,
                                    "modes_w": modes_w,
                                    "backend": backend,
                                    "execution_mode": args.execution_mode,
                                    "median_ms": float(timing["median_ms"]),
                                    "p10_ms": float(timing["p10_ms"]),
                                    "p90_ms": float(timing["p90_ms"]),
                                    "cv_pct": float(timing["cv_pct"]),
                                    "speedup_vs_vendor_library_reference": float(
                                        point_rows[backend]["speedup_vs_vendor_library_reference"]
                                    ),
                                    "mean_rel_l2_vs_vendor_library_reference": float(delta["mean_rel_l2"]),
                                    "max_rel_l2_vs_vendor_library_reference": float(delta["max_rel_l2"]),
                                    "max_abs_vs_vendor_library_reference": float(delta["max_abs"]),
                                    "autospectral_final_selected_backend_family": final_selected_backend_family,
                                    "autospectral_final_selection_mode": final_selection_mode,
                                    "autospectral_planner_autotune_required": planner_autotune_required,
                                    "native_runtime_gather_impl": backend_metadata.get("runtime_gather_impl"),
                                    "native_runtime_scatter_impl": backend_metadata.get("runtime_scatter_impl"),
                                    "native_runtime_spectral_mul_impl": backend_metadata.get("runtime_spectral_mul_impl"),
                                    "native_frontend_specialization": backend_metadata.get("frontend_specialization"),
                                    "native_frontend_spectral_mul_path": backend_metadata.get("frontend_spectral_mul_path"),
                                    "native_runtime_inverse_backend": backend_metadata.get("runtime_inverse_backend"),
                                    "native_resolved_skip_conv_impl": backend_metadata.get("resolved_skip_conv_impl"),
                                    "native_tail_epilogue_impl": backend_metadata.get("tail_epilogue_impl"),
                                    "native_tail_has_bias_fused": backend_metadata.get("tail_has_bias_fused"),
                                    "frozen_selector_family": backend_metadata.get("frozen_selector_family"),
                                    "frozen_selector_reason": backend_metadata.get("frozen_selector_reason"),
                                    "frozen_selector_delegate_backend": backend_metadata.get("frozen_selector_delegate_backend"),
                                    "frozen_selector_transform_pressure": backend_metadata.get("frozen_selector_transform_pressure"),
                                    "frozen_selector_spectral_weight_pressure": backend_metadata.get("frozen_selector_spectral_weight_pressure"),
                                    "frozen_selector_batch_reuse": backend_metadata.get("frozen_selector_batch_reuse"),
                                    "frozen_selector_supported_envelope": backend_metadata.get("frozen_selector_supported_envelope"),
                                    "pairwise_selector_family": backend_metadata.get("pairwise_selector_family"),
                                    "pairwise_selector_reason": backend_metadata.get("pairwise_selector_reason"),
                                    "pairwise_selector_delegate_backend": backend_metadata.get("pairwise_selector_delegate_backend"),
                                    "pairwise_gain_separable_vs_gemm_ms": backend_metadata.get("pairwise_gain_separable_vs_gemm_ms"),
                                    "pairwise_gain_bsmall_vs_gemm_ms": backend_metadata.get("pairwise_gain_bsmall_vs_gemm_ms"),
                                    "pairwise_coefficients_source": backend_metadata.get("pairwise_coefficients_source"),
                                    "static_policy_name": backend_metadata.get("static_policy_name"),
                                    "static_policy_family": backend_metadata.get("static_policy_family"),
                                    "static_policy_delegate_backend": backend_metadata.get("static_policy_delegate_backend"),
                                    "paper_composition": backend_metadata.get("paper_composition"),
                                    "paper_delegate_backend": backend_metadata.get("paper_delegate_backend"),
                                    "paper_guard_reason": backend_metadata.get("paper_guard_reason"),
                                    "paper_reuse_enabled": backend_metadata.get("paper_reuse_enabled"),
                                    "paper_truncation_enabled": backend_metadata.get("paper_truncation_enabled"),
                                    "paper_v2_enabled": backend_metadata.get("paper_v2_enabled"),
                                    "paper_v2_rule_applied": backend_metadata.get("paper_v2_rule_applied"),
                                    "paper_native_scatter_override": backend_metadata.get(
                                        "paper_native_scatter_override"
                                    ),
                                }
                            )
                    except RuntimeError as exc:
                        text = str(exc).lower()
                        if "out of memory" in text or "cuda error: out of memory" in text:
                            skipped.append(
                                {
                                    "batch_size": batch_size,
                                    "in_channels": in_channels,
                                    "out_channels": out_channels,
                                    "fft_size": fft_size,
                                    "height": height,
                                    "width": width,
                                    "fft_shape": fft_shape,
                                    "modes": modes,
                                    "modes_h": modes_h,
                                    "modes_w": modes_w,
                                    "reason": "oom",
                                    "error": str(exc),
                                }
                            )
                            clear_global_cuda_caches(device)
                            continue
                        if "cufft error code" in text:
                            skipped.append(
                                {
                                    "batch_size": batch_size,
                                    "in_channels": in_channels,
                                    "out_channels": out_channels,
                                    "fft_size": fft_size,
                                    "height": height,
                                    "width": width,
                                    "fft_shape": fft_shape,
                                    "modes": modes,
                                    "modes_h": modes_h,
                                    "modes_w": modes_w,
                                    "reason": "cufft_resource_error",
                                    "error": str(exc),
                                }
                            )
                            clear_global_cuda_caches(device)
                            continue
                        raise
                    finally:
                        output_rows.clear()
                        del x
                        del spectral
                        del skip
                        del basis
                        gc.collect()
                        clear_global_cuda_caches(device)

    summary_by_backend: dict[str, dict[str, float]] = {}
    for backend in backends:
        rows = [row for row in flat_rows if row["backend"] == backend]
        if not rows:
            summary_by_backend[backend] = {
                "count": 0.0,
                "median_ms": float("nan"),
                "median_speedup_vs_vendor_library_reference": float("nan"),
                "min_speedup_vs_vendor_library_reference": float("nan"),
                "max_speedup_vs_vendor_library_reference": float("nan"),
            }
            continue
        summary_by_backend[backend] = {
            "count": float(len(rows)),
            "median_ms": float(statistics.median(row["median_ms"] for row in rows)),
            "median_speedup_vs_vendor_library_reference": float(
                statistics.median(row["speedup_vs_vendor_library_reference"] for row in rows)
            ),
            "min_speedup_vs_vendor_library_reference": float(
                min(row["speedup_vs_vendor_library_reference"] for row in rows)
            ),
            "max_speedup_vs_vendor_library_reference": float(
                max(row["speedup_vs_vendor_library_reference"] for row in rows)
            ),
        }

    payload = {
        "benchmark_scope": (
            "Standard FNO layer: spectral branch + skip 1x1 conv + add + GELU. "
            "Speedups are normalized to vendor_library_reference "
            "(explicit cuFFT + cuBLAS + cuDNN path), not torch eager."
        ),
        "config": {
            "batch_sizes": batch_sizes,
            "channels": channels_list,
            "in_channels": in_channels_list,
            "out_channels": out_channels_list,
            "channel_pairs": channel_pairs,
            "fft_sizes": fft_sizes,
            "fft_shapes": fft_shapes,
            "modes": modes_list,
            "modes_h": modes_h_list,
            "modes_w": modes_w_list,
            "mode_pairs": mode_pairs,
            "backends": backends,
            "execution_mode": args.execution_mode,
            "apply_gelu": bool(apply_gelu),
            "vendor_pack_impl": args.vendor_pack_impl,
            "vendor_skip_conv_impl": args.vendor_skip_conv_impl,
            "native_gather_impl": args.native_gather_impl,
            "native_scatter_impl": args.native_scatter_impl,
            "native_inverse_backend_policy": args.native_inverse_backend_policy,
            "native_overlap_skip": bool(args.native_overlap_skip),
            "native_skip_conv_impl": args.native_skip_conv_impl,
            "native_tail_epilogue_impl": args.native_tail_epilogue_impl,
            "autospectral_planner_rules": str(args.autospectral_planner_rules),
            "autospectral_max_probe_candidates": int(args.autospectral_max_probe_candidates),
            "autospectral_max_family_local_probe_candidates": int(args.autospectral_max_family_local_probe_candidates),
            "autospectral_autotune_probe_warmup": int(args.autospectral_autotune_probe_warmup),
            "autospectral_autotune_probe_repeats": int(args.autospectral_autotune_probe_repeats),
            "autospectral_operator_version": str(args.autospectral_operator_version),
            "pairwise_selector_coefficients": str(args.pairwise_selector_coefficients),
            "warmup": args.warmup,
            "runs": args.runs,
            "target_ms": args.target_ms,
            "min_repeats": args.min_repeats,
            "max_repeats": args.max_repeats,
            "conditioning_ms": args.conditioning_ms,
            "gpu_clock_conditioner": clock_conditioner.metadata(),
            "steady_warmup_runs": args.steady_warmup_runs,
            "allow_tf32": bool(args.allow_tf32),
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
            "seed": args.seed,
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(device),
            "require_min_free_gb": float(args.require_min_free_gb),
            "preflight_cuda_memory": preflight_cuda_memory,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_device_capability": list(torch.cuda.get_device_capability(device)),
            "cuda_device_total_memory_bytes": int(torch.cuda.get_device_properties(device).total_memory),
        },
        "summary_by_backend": summary_by_backend,
        "results": results,
        "flat_rows": flat_rows,
        "skipped": skipped,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mode_tag = "gelu" if apply_gelu else "linear"
    fft_tag = "-".join(f"{height}x{width}" for height, width in fft_shapes)
    if modes_h_list is None:
        modes_tag = f"m{'-'.join(map(str, modes_list))}"
    else:
        modes_tag = (
            f"kh{'-'.join(map(str, modes_h_list))}_"
            f"kw{'-'.join(map(str, modes_w_list or []))}"
        )
    out_json = args.out_dir / (
        f"vendor_library_layer_compare_{args.execution_mode}_{mode_tag}_"
        f"bs{'-'.join(map(str, batch_sizes))}_"
        f"cin{'-'.join(map(str, sorted({pair[0] for pair in channel_pairs})))}_"
        f"cout{'-'.join(map(str, sorted({pair[1] for pair in channel_pairs})))}_"
        f"fft{fft_tag}_{modes_tag}.json"
    )
    out_csv = out_json.with_suffix(".csv")
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "batch_size",
                "in_channels",
                "out_channels",
                "fft_size",
                "height",
                "width",
                "fft_shape",
                "modes",
                "modes_h",
                "modes_w",
                "backend",
                "execution_mode",
                "median_ms",
                "p10_ms",
                "p90_ms",
                "cv_pct",
                "speedup_vs_vendor_library_reference",
                "mean_rel_l2_vs_vendor_library_reference",
                "max_rel_l2_vs_vendor_library_reference",
                "max_abs_vs_vendor_library_reference",
                "autospectral_final_selected_backend_family",
                "autospectral_final_selection_mode",
                "autospectral_planner_autotune_required",
                "native_runtime_gather_impl",
                "native_runtime_scatter_impl",
                "native_runtime_spectral_mul_impl",
                "native_frontend_specialization",
                "native_frontend_spectral_mul_path",
                "native_runtime_inverse_backend",
                "native_resolved_skip_conv_impl",
                "native_tail_epilogue_impl",
                "native_tail_has_bias_fused",
                "frozen_selector_family",
                "frozen_selector_reason",
                "frozen_selector_delegate_backend",
                "frozen_selector_transform_pressure",
                "frozen_selector_spectral_weight_pressure",
                "frozen_selector_batch_reuse",
                "frozen_selector_supported_envelope",
                "pairwise_selector_family",
                "pairwise_selector_reason",
                "pairwise_selector_delegate_backend",
                "pairwise_gain_separable_vs_gemm_ms",
                "pairwise_gain_bsmall_vs_gemm_ms",
                "pairwise_coefficients_source",
                "static_policy_name",
                "static_policy_family",
                "static_policy_delegate_backend",
                "paper_composition",
                "paper_delegate_backend",
                "paper_guard_reason",
                "paper_reuse_enabled",
                "paper_truncation_enabled",
                "paper_v2_enabled",
                "paper_v2_rule_applied",
                "paper_native_scatter_override",
            ],
        )
        writer.writeheader()
        writer.writerows(flat_rows)

    print(
        json.dumps(
            {
                "result_json": str(out_json),
                "result_csv": str(out_csv),
                "summary_by_backend": summary_by_backend,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
