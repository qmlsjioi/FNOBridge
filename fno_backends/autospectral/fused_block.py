from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable

import torch
import torch.nn.functional as F

from .cufft import rfft2_low_mode_gather_out
from .cufft import rfft2_low_mode_gather_batched_out
from .cufft import rfft2_low_mode_gather_batched_mul_out
from .ops import (
    DFTBasis2D,
    inverse_from_packed_modes_fused_skip_conv,
    inverse_from_batched_modes_height,
    inverse_from_packed_modes,
    inverse_from_packed_modes_height,
    inverse_from_packed_modes_irfft2,
    inverse_from_packed_modes_width,
    inverse_from_packed_modes_width_fused_skip,
    inverse_from_packed_modes_width_fused_skip_conv,
    pack_low_modes_from_rfft2,
    pack_low_modes_from_rfft2_batched,
    pack_spectral_weights,
    packed_modes_to_batched,
    packed_spectral_mul,
    PackedSpectralWeights2D,
)
from .selector import (
    DirectBmmLayoutGatherSelectionResult,
    DirectBmmLayoutGatherSelectionSpec,
    DirectBmmLayoutGatherSelectorConfig,
    InverseSelectionResult,
    InverseSelectionSpec,
    InverseSelectorConfig,
    select_direct_bmm_layout_gather,
    select_inverse_backend,
)


@dataclass(frozen=True)
class SpectralBlockStageOutputs:
    x_ft: torch.Tensor | None
    x_modes: torch.Tensor | None
    y_modes: torch.Tensor
    y_height: torch.Tensor | None
    spectral_out: torch.Tensor
    skip_out: torch.Tensor | None
    block_out: torch.Tensor


class HybridSpectralBlockRunner:
    """
    Block-level runner for the current FFT-centric AutoSpectral path.

    This is the stable insertion point for future fused kernels:
      rfft2 -> low-mode gather/pack -> complex spectral multiply
      -> inverse low-mode reconstruction -> skip -> add/gelu
    """

    def __init__(
        self,
        basis: DFTBasis2D,
        gather_impl: str = "torch_fft",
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
        fused_gather_mul: bool | None = None,
    ) -> None:
        if gather_impl not in {"torch_fft", "cufft_fused_gather"}:
            raise ValueError(f"Unsupported gather_impl: {gather_impl}")
        fused_modes = int(bool(fuse_skip_in_idft_epilogue)) + int(bool(fuse_skip_conv_in_idft_epilogue)) + int(
            bool(direct_idft_skip_conv_epilogue)
        )
        if fused_modes > 1:
            raise ValueError("Only one skip/idft fused mode can be enabled at a time.")
        if overlap_skip and fused_modes > 0:
            raise ValueError("overlap_skip cannot be combined with fused skip/idft epilogues.")
        self.basis = basis
        self.gather_impl = gather_impl
        self._workspace_cache: dict[tuple[int, int, int, int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self._y_workspace_cache: dict[tuple[int, int, int, int, int, int, torch.device], torch.Tensor] = {}
        self._irfft_workspace_cache: dict[tuple[int, int, int, int, torch.device], torch.Tensor] = {}
        self.spectral_mul_impl = "einsum"
        self.spectral_mode_layout = "packed"
        self.inverse_backend_policy = "direct"
        self.inverse_selector_config = inverse_selector_config or InverseSelectorConfig()
        self.overlap_skip = bool(overlap_skip)
        self.fuse_skip_in_idft_epilogue = bool(fuse_skip_in_idft_epilogue)
        self.fuse_skip_conv_in_idft_epilogue = bool(fuse_skip_conv_in_idft_epilogue)
        self.direct_idft_skip_conv_epilogue = bool(direct_idft_skip_conv_epilogue)
        self.direct_bmm_layout_gather_requested = direct_bmm_layout_gather
        self.direct_bmm_selector_config = direct_bmm_selector_config or DirectBmmLayoutGatherSelectorConfig()
        self._packed_weight_cache: dict[tuple[int, int, int, int, str], PackedSpectralWeights2D] = {}
        self._skip_stream_cache: dict[tuple[str, int | None], torch.cuda.Stream] = {}
        if fused_gather_mul is None:
            self._fused_gather_mul = os.environ.get("AUTOSPECTRAL_FUSED_GATHER_MUL", "0") == "1"
        else:
            self._fused_gather_mul = bool(fused_gather_mul)
        self.set_spectral_mul_impl(spectral_mul_impl)
        self.set_spectral_mode_layout(spectral_mode_layout)
        self.set_inverse_backend_policy(inverse_backend_policy)
        self.last_inverse_selection: InverseSelectionResult | None = None
        self.last_direct_bmm_selection: DirectBmmLayoutGatherSelectionResult | None = None

    def set_spectral_mul_impl(self, impl: str) -> None:
        if impl not in {"einsum", "bmm_complex", "bmm_real"}:
            raise ValueError(f"Unsupported spectral_mul_impl: {impl}")
        self.spectral_mul_impl = impl

    def set_spectral_mode_layout(self, layout: str) -> None:
        if layout not in {"packed", "bmm_batched"}:
            raise ValueError(f"Unsupported spectral_mode_layout: {layout}")
        self.spectral_mode_layout = layout

    def set_inverse_backend_policy(self, policy: str) -> None:
        if policy not in {"direct", "cuda_irfft2", "auto"}:
            raise ValueError(f"Unsupported inverse_backend_policy: {policy}")
        self.inverse_backend_policy = policy

    def _packed_weight_key(self, spectral: torch.nn.Module) -> tuple[int, int, int, int, str]:
        weights1 = spectral.weights1
        weights2 = spectral.weights2
        return (
            int(weights1.data_ptr()),
            int(weights2.data_ptr()),
            int(getattr(weights1, "_version", 0)),
            int(getattr(weights2, "_version", 0)),
            self.spectral_mul_impl,
        )

    def _get_packed_weights(self, spectral: torch.nn.Module) -> PackedSpectralWeights2D | None:
        if self.spectral_mul_impl == "einsum":
            return None
        key = self._packed_weight_key(spectral)
        cached = self._packed_weight_cache.get(key)
        if cached is not None:
            return cached
        packed = pack_spectral_weights(spectral.weights1, spectral.weights2, impl=self.spectral_mul_impl)
        self._packed_weight_cache[key] = packed
        return packed

    def _get_skip_stream(self, device: torch.device) -> torch.cuda.Stream:
        key = (device.type, device.index)
        stream = self._skip_stream_cache.get(key)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._skip_stream_cache[key] = stream
        return stream

    def _get_cufft_workspaces(
        self,
        x: torch.Tensor,
        spectral: torch.nn.Module,
        *,
        batched_layout: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, channels, height, width = x.shape
        key = (batch, channels, height, width, spectral.modes1, spectral.modes2, x.device, "batched" if batched_layout else "packed")
        cached = self._workspace_cache.get(key)
        if cached is not None:
            full_workspace, packed_out = cached
            if full_workspace.device == x.device and packed_out.device == x.device:
                return full_workspace, packed_out
        width_half = width // 2 + 1
        full_workspace = torch.empty(
            (batch, channels, height, width_half),
            device=x.device,
            dtype=torch.complex64,
        )
        if batched_layout:
            packed_out = torch.empty(
                (2 * spectral.modes1 * spectral.modes2, batch, channels),
                device=x.device,
                dtype=torch.complex64,
            )
        else:
            packed_out = torch.empty(
                (batch, channels, 2 * spectral.modes1, spectral.modes2),
                device=x.device,
                dtype=torch.complex64,
            )
        self._workspace_cache[key] = (full_workspace, packed_out)
        return full_workspace, packed_out

    def _build_direct_bmm_selection_spec(
        self,
        x: torch.Tensor,
        spectral: torch.nn.Module,
    ) -> DirectBmmLayoutGatherSelectionSpec:
        device_name = None
        if x.is_cuda and torch.cuda.is_available():
            try:
                device_name = str(torch.cuda.get_device_name(x.device))
            except Exception:
                device_name = None
        return DirectBmmLayoutGatherSelectionSpec(
            batch_size=int(x.shape[0]),
            channels=int(x.shape[1]),
            padded_height=int(x.shape[2]),
            padded_width=int(x.shape[3]),
            modes_h=int(spectral.modes1),
            modes_w=int(spectral.modes2),
            device_name=device_name,
        )

    def _resolve_direct_bmm_layout_gather(
        self,
        x: torch.Tensor,
        spectral: torch.nn.Module,
    ) -> DirectBmmLayoutGatherSelectionResult:
        spec = self._build_direct_bmm_selection_spec(x, spectral)
        if self.gather_impl != "cufft_fused_gather":
            selection = DirectBmmLayoutGatherSelectionResult(
                spec=spec,
                enabled=False,
                selection_mode="unsupported",
                reason="direct_bmm_requires_cufft_fused_gather",
            )
            self.last_direct_bmm_selection = selection
            return selection
        if self.spectral_mul_impl != "bmm_complex" or self.spectral_mode_layout != "bmm_batched":
            selection = DirectBmmLayoutGatherSelectionResult(
                spec=spec,
                enabled=False,
                selection_mode="unsupported",
                reason="direct_bmm_requires_bmm_complex_batched_layout",
            )
            self.last_direct_bmm_selection = selection
            return selection

        requested = self.direct_bmm_layout_gather_requested
        if requested is True:
            selection = DirectBmmLayoutGatherSelectionResult(
                spec=spec,
                enabled=True,
                selection_mode="configured_default",
                reason="direct_bmm_forced_on",
            )
        elif requested is False or requested == "off" or requested == "default":
            selection = DirectBmmLayoutGatherSelectionResult(
                spec=spec,
                enabled=False,
                selection_mode="configured_default",
                reason="direct_bmm_forced_off",
            )
        elif requested == "on":
            selection = DirectBmmLayoutGatherSelectionResult(
                spec=spec,
                enabled=True,
                selection_mode="configured_default",
                reason="direct_bmm_forced_on",
            )
        elif requested == "auto":
            selection = select_direct_bmm_layout_gather(spec, self.direct_bmm_selector_config)
        else:
            raise ValueError(f"Unsupported direct_bmm_layout_gather setting: {requested!r}")

        self.last_direct_bmm_selection = selection
        return selection

    def extract_low_modes(self, x: torch.Tensor, spectral: torch.nn.Module) -> tuple[torch.Tensor | None, torch.Tensor]:
        if self.gather_impl == "cufft_fused_gather":
            direct_selection = self._resolve_direct_bmm_layout_gather(x, spectral)
            use_direct_batched_gather = direct_selection.enabled
            full_workspace, packed_out = self._get_cufft_workspaces(
                x,
                spectral,
                batched_layout=use_direct_batched_gather,
            )
            if use_direct_batched_gather:
                x_modes = rfft2_low_mode_gather_batched_out(
                    x.contiguous(),
                    full_workspace,
                    packed_out,
                    spectral.modes1,
                    spectral.modes2,
                )
                return None, x_modes
            x_modes = rfft2_low_mode_gather_out(
                x.contiguous(),
                full_workspace,
                packed_out,
                spectral.modes1,
                spectral.modes2,
            )
            if self.spectral_mode_layout == "bmm_batched" and self.spectral_mul_impl == "bmm_complex":
                return None, packed_modes_to_batched(x_modes, spectral.modes1)
            return None, x_modes
        x_ft = torch.fft.rfft2(x)
        if self.spectral_mode_layout == "bmm_batched" and self.spectral_mul_impl == "bmm_complex":
            x_modes = pack_low_modes_from_rfft2_batched(x_ft, spectral.modes1, spectral.modes2)
        else:
            x_modes = pack_low_modes_from_rfft2(x_ft, spectral.modes1, spectral.modes2)
        return x_ft, x_modes

    def _can_extract_and_multiply_fused(
        self,
        x: torch.Tensor,
        spectral: torch.nn.Module,
    ) -> bool:
        direct_selection = self._resolve_direct_bmm_layout_gather(x, spectral)
        return (
            self._fused_gather_mul
            and direct_selection.enabled
        )

    def _get_cufft_mul_workspace(self, x: torch.Tensor, spectral: torch.nn.Module) -> torch.Tensor:
        batch = int(x.shape[0])
        out_channels = int(spectral.weights1.shape[1])
        key = (
            batch,
            out_channels,
            int(x.shape[2]),
            int(x.shape[3]),
            spectral.modes1,
            spectral.modes2,
            x.device,
        )
        cached = self._y_workspace_cache.get(key)
        if cached is not None and cached.device == x.device:
            return cached
        y_out = torch.empty(
            (2 * spectral.modes1 * spectral.modes2, batch, out_channels),
            device=x.device,
            dtype=torch.complex64,
        )
        self._y_workspace_cache[key] = y_out
        return y_out

    def _get_irfft_workspace(self, y_modes: torch.Tensor) -> torch.Tensor:
        if y_modes.ndim == 3:
            batch = int(y_modes.shape[1])
            channels = int(y_modes.shape[2])
        else:
            batch = int(y_modes.shape[0])
            channels = int(y_modes.shape[1])
        key = (
            batch,
            channels,
            self.basis.height,
            self.basis.width,
            y_modes.device,
        )
        cached = self._irfft_workspace_cache.get(key)
        width_half = self.basis.width // 2 + 1
        if cached is not None and cached.device == y_modes.device:
            return cached
        full = torch.empty(
            (batch, channels, self.basis.height, width_half),
            device=y_modes.device,
            dtype=torch.cfloat,
        )
        self._irfft_workspace_cache[key] = full
        return full

    def extract_and_multiply_fused(self, x: torch.Tensor, spectral: torch.nn.Module) -> torch.Tensor | None:
        if not self._can_extract_and_multiply_fused(x, spectral):
            return None
        packed = self._get_packed_weights(spectral)
        if packed is None or packed.w_complex is None:
            return None
        full_workspace, _packed_out = self._get_cufft_workspaces(
            x,
            spectral,
            batched_layout=True,
        )
        y_out = self._get_cufft_mul_workspace(x, spectral)
        return rfft2_low_mode_gather_batched_mul_out(
            x.contiguous(),
            full_workspace,
            packed.w_complex,
            y_out,
            spectral.modes1,
            spectral.modes2,
        )

    def spectral_multiply(self, x_modes: torch.Tensor, spectral: torch.nn.Module) -> torch.Tensor:
        return packed_spectral_mul(
            x_modes,
            spectral.weights1,
            spectral.weights2,
            impl=self.spectral_mul_impl,
            packed_weights=self._get_packed_weights(spectral),
        )

    def inverse_height(self, y_modes: torch.Tensor) -> torch.Tensor:
        if y_modes.ndim == 3:
            return inverse_from_batched_modes_height(y_modes, self.basis)
        return inverse_from_packed_modes_height(y_modes, self.basis)

    def inverse_width(self, y_height: torch.Tensor) -> torch.Tensor:
        return inverse_from_packed_modes_width(y_height, self.basis)

    def inverse_irfft2(self, y_modes: torch.Tensor) -> torch.Tensor:
        return inverse_from_packed_modes_irfft2(
            y_modes,
            self.basis,
            full_scratch=self._get_irfft_workspace(y_modes),
        )

    def inverse_width_fused_skip(self, y_height: torch.Tensor, skip_out: torch.Tensor, apply_gelu: bool) -> torch.Tensor:
        return inverse_from_packed_modes_width_fused_skip(y_height, self.basis, skip_out, apply_gelu)

    def inverse_width_fused_skip_conv(
        self,
        y_height: torch.Tensor,
        x: torch.Tensor,
        skip: torch.nn.Module,
        apply_gelu: bool,
    ) -> torch.Tensor:
        return inverse_from_packed_modes_width_fused_skip_conv(
            y_height,
            self.basis,
            x,
            skip.weight,
            skip.bias,
            apply_gelu,
        )

    def inverse_fused_skip_conv(
        self,
        y_modes: torch.Tensor,
        x: torch.Tensor,
        skip: torch.nn.Module,
        apply_gelu: bool,
    ) -> torch.Tensor:
        return inverse_from_packed_modes_fused_skip_conv(
            y_modes,
            self.basis,
            x,
            skip.weight,
            skip.bias,
            apply_gelu,
        )

    def inverse(self, y_modes: torch.Tensor) -> torch.Tensor:
        if y_modes.ndim == 3:
            return self.inverse_width(self.inverse_height(y_modes))
        return inverse_from_packed_modes(y_modes, self.basis)

    def _build_inverse_selection_spec(self, y_modes: torch.Tensor) -> InverseSelectionSpec:
        if y_modes.ndim == 3:
            batch = int(y_modes.shape[1])
            channels = int(y_modes.shape[2])
        else:
            batch = int(y_modes.shape[0])
            channels = int(y_modes.shape[1])
        return InverseSelectionSpec(
            batch_size=batch,
            channels=channels,
            padded_height=self.basis.height,
            padded_width=self.basis.width,
            modes_h=self.basis.modes1,
            modes_w=self.basis.modes2,
        )

    def select_inverse_backend(self, y_modes: torch.Tensor) -> InverseSelectionResult:
        if self.inverse_backend_policy == "direct":
            selection = InverseSelectionResult(
                spec=self._build_inverse_selection_spec(y_modes),
                selected_backend="direct_idft",
                selection_mode="configured_default",
                reason="inverse_policy_forced_direct",
            )
        elif self.inverse_backend_policy == "cuda_irfft2":
            selection = InverseSelectionResult(
                spec=self._build_inverse_selection_spec(y_modes),
                selected_backend="cuda_irfft2",
                selection_mode="configured_default",
                reason="inverse_policy_forced_cuda_irfft2",
            )
        else:
            selection = select_inverse_backend(
                self._build_inverse_selection_spec(y_modes),
                self.inverse_selector_config,
            )
        self.last_inverse_selection = selection
        return selection

    def inverse_selected(
        self,
        y_modes: torch.Tensor,
        selection: InverseSelectionResult | None = None,
    ) -> torch.Tensor:
        resolved = selection or self.select_inverse_backend(y_modes)
        if resolved.selected_backend == "cuda_irfft2":
            return self.inverse_irfft2(y_modes)
        return self.inverse(y_modes)

    def _launch_skip(
        self,
        x: torch.Tensor,
        skip: torch.nn.Module,
    ) -> tuple[torch.Tensor, torch.cuda.Stream | None]:
        if not self.overlap_skip or not x.is_cuda:
            return skip(x), None
        current_stream = torch.cuda.current_stream(device=x.device)
        skip_stream = self._get_skip_stream(x.device)
        skip_stream.wait_stream(current_stream)
        with torch.cuda.stream(skip_stream):
            skip_out = skip(x)
        return skip_out, skip_stream

    @staticmethod
    def _join_skip(skip_stream: torch.cuda.Stream | None, device: torch.device) -> None:
        if skip_stream is None:
            return
        torch.cuda.current_stream(device=device).wait_stream(skip_stream)

    def run_block(
        self,
        x: torch.Tensor,
        spectral: torch.nn.Module,
        skip: torch.nn.Module,
        apply_gelu: bool,
    ) -> torch.Tensor:
        precomputed_y_modes: torch.Tensor | None = None
        precomputed_inverse_selection: InverseSelectionResult | None = None
        if self.direct_idft_skip_conv_epilogue:
            y_modes = self.extract_and_multiply_fused(x, spectral)
            if y_modes is None:
                _, x_modes = self.extract_low_modes(x, spectral)
                y_modes = self.spectral_multiply(x_modes, spectral)
            precomputed_y_modes = y_modes
            precomputed_inverse_selection = self.select_inverse_backend(y_modes)
            if precomputed_inverse_selection.selected_backend == "direct_idft":
                return self.inverse_fused_skip_conv(y_modes, x, skip, apply_gelu)
        if self.fuse_skip_conv_in_idft_epilogue:
            if precomputed_y_modes is None:
                y_modes = self.extract_and_multiply_fused(x, spectral)
                if y_modes is None:
                    _, x_modes = self.extract_low_modes(x, spectral)
                    y_modes = self.spectral_multiply(x_modes, spectral)
                precomputed_y_modes = y_modes
                precomputed_inverse_selection = self.select_inverse_backend(y_modes)
            if precomputed_inverse_selection is not None and precomputed_inverse_selection.selected_backend == "direct_idft":
                y_height = self.inverse_height(precomputed_y_modes)
                return self.inverse_width_fused_skip_conv(y_height, x, skip, apply_gelu)
        if self.fuse_skip_in_idft_epilogue:
            if precomputed_y_modes is None:
                y_modes = self.extract_and_multiply_fused(x, spectral)
                if y_modes is None:
                    _, x_modes = self.extract_low_modes(x, spectral)
                    y_modes = self.spectral_multiply(x_modes, spectral)
                precomputed_y_modes = y_modes
                precomputed_inverse_selection = self.select_inverse_backend(y_modes)
            if precomputed_inverse_selection is not None and precomputed_inverse_selection.selected_backend == "direct_idft":
                skip_out = skip(x)
                y_height = self.inverse_height(precomputed_y_modes)
                return self.inverse_width_fused_skip(y_height, skip_out, apply_gelu)
        skip_out, skip_stream = self._launch_skip(x, skip)
        y_modes = precomputed_y_modes
        if y_modes is None:
            y_modes = self.extract_and_multiply_fused(x, spectral)
        if y_modes is None:
            _, x_modes = self.extract_low_modes(x, spectral)
            y_modes = self.spectral_multiply(x_modes, spectral)
        inverse_selection = precomputed_inverse_selection or self.select_inverse_backend(y_modes)
        spectral_out = self.inverse_selected(y_modes, inverse_selection)
        self._join_skip(skip_stream, x.device)
        out = spectral_out + skip_out
        if apply_gelu:
            out = F.gelu(out)
        return out

    def run_block_staged(
        self,
        x: torch.Tensor,
        spectral: torch.nn.Module,
        skip: torch.nn.Module,
        apply_gelu: bool,
        stage_call: Callable[..., Any],
        stage_prefix: str,
    ) -> SpectralBlockStageOutputs:
        x_ft: torch.Tensor | None = None
        x_modes: torch.Tensor | None = None
        precomputed_y_modes: torch.Tensor | None = None
        precomputed_inverse_selection: InverseSelectionResult | None = None

        if self.direct_idft_skip_conv_epilogue or self.fuse_skip_conv_in_idft_epilogue or self.fuse_skip_in_idft_epilogue:
            if self._can_extract_and_multiply_fused(x, spectral):
                x_ft, x_modes = None, None
                precomputed_y_modes = stage_call(
                    f"{stage_prefix}.gather_mul_fused",
                    "spectral_gather_mul_fused",
                    lambda: self.extract_and_multiply_fused(x, spectral),
                )
            else:
                x_ft, x_modes = stage_call(
                    f"{stage_prefix}.low_mode_extract",
                    "spectral_low_mode_extract",
                    lambda: self.extract_low_modes(x, spectral),
                )
                precomputed_y_modes = stage_call(
                    f"{stage_prefix}.spectral_mul",
                    "spectral_mul",
                    lambda: self.spectral_multiply(x_modes, spectral),
                )
            precomputed_inverse_selection = self.select_inverse_backend(precomputed_y_modes)

            if self.direct_idft_skip_conv_epilogue and precomputed_inverse_selection.selected_backend == "direct_idft":
                block_out = stage_call(
                    f"{stage_prefix}.direct_idft_fused_skip_conv_epilogue",
                    "spectral_direct_idft_fused_skip_conv_epilogue",
                    lambda: self.inverse_fused_skip_conv(precomputed_y_modes, x, skip, apply_gelu),
                )
                return SpectralBlockStageOutputs(
                    x_ft=x_ft,
                    x_modes=x_modes,
                    y_modes=precomputed_y_modes,
                    y_height=None,
                    spectral_out=block_out,
                    skip_out=None,
                    block_out=block_out,
                )

            if self.fuse_skip_conv_in_idft_epilogue and precomputed_inverse_selection.selected_backend == "direct_idft":
                y_height = stage_call(
                    f"{stage_prefix}.idft_height",
                    "spectral_idft_height",
                    lambda: self.inverse_height(precomputed_y_modes),
                )
                block_out = stage_call(
                    f"{stage_prefix}.idft_width_fused_skip_conv_epilogue",
                    "spectral_idft_width_fused_skip_conv_epilogue",
                    lambda: self.inverse_width_fused_skip_conv(y_height, x, skip, apply_gelu),
                )
                return SpectralBlockStageOutputs(
                    x_ft=x_ft,
                    x_modes=x_modes,
                    y_modes=precomputed_y_modes,
                    y_height=y_height,
                    spectral_out=block_out,
                    skip_out=None,
                    block_out=block_out,
                )

            if self.fuse_skip_in_idft_epilogue and precomputed_inverse_selection.selected_backend == "direct_idft":
                skip_out = stage_call(
                    f"{stage_prefix}.skip",
                    "skip",
                    lambda: skip(x),
                )
                y_height = stage_call(
                    f"{stage_prefix}.idft_height",
                    "spectral_idft_height",
                    lambda: self.inverse_height(precomputed_y_modes),
                )
                block_out = stage_call(
                    f"{stage_prefix}.idft_width_fused_skip_epilogue",
                    "spectral_idft_width_fused_skip_epilogue",
                    lambda: self.inverse_width_fused_skip(y_height, skip_out, apply_gelu),
                )
                return SpectralBlockStageOutputs(
                    x_ft=x_ft,
                    x_modes=x_modes,
                    y_modes=precomputed_y_modes,
                    y_height=y_height,
                    spectral_out=block_out,
                    skip_out=skip_out,
                    block_out=block_out,
                )

        skip_out: torch.Tensor
        skip_stream: torch.cuda.Stream | None = None
        if self.overlap_skip and x.is_cuda:
            current_stream = torch.cuda.current_stream(device=x.device)
            skip_stream = self._get_skip_stream(x.device)
            skip_stream.wait_stream(current_stream)
            skip_out = stage_call(
                f"{stage_prefix}.skip",
                "skip",
                lambda: skip(x),
                stream=skip_stream,
            )
        else:
            skip_out = stage_call(
                f"{stage_prefix}.skip",
                "skip",
                lambda: skip(x),
            )
        y_modes = precomputed_y_modes
        if y_modes is None:
            if self._can_extract_and_multiply_fused(x, spectral):
                x_ft, x_modes = None, None
                y_modes = stage_call(
                    f"{stage_prefix}.gather_mul_fused",
                    "spectral_gather_mul_fused",
                    lambda: self.extract_and_multiply_fused(x, spectral),
                )
            else:
                x_ft, x_modes = stage_call(
                    f"{stage_prefix}.low_mode_extract",
                    "spectral_low_mode_extract",
                    lambda: self.extract_low_modes(x, spectral),
                )
                y_modes = stage_call(
                    f"{stage_prefix}.spectral_mul",
                    "spectral_mul",
                    lambda: self.spectral_multiply(x_modes, spectral),
                )
        inverse_selection = precomputed_inverse_selection or self.select_inverse_backend(y_modes)
        if inverse_selection.selected_backend == "cuda_irfft2":
            y_height = None
            spectral_out = stage_call(
                f"{stage_prefix}.idft_full_irfft2",
                "spectral_idft_full_irfft2",
                lambda: self.inverse_irfft2(y_modes),
            )
        else:
            y_height = stage_call(
                f"{stage_prefix}.idft_height",
                "spectral_idft_height",
                lambda: self.inverse_height(y_modes),
            )
            spectral_out = stage_call(
                f"{stage_prefix}.idft_width",
                "spectral_idft_width",
                lambda: self.inverse_width(y_height),
            )
        self._join_skip(skip_stream, x.device)
        block_out = stage_call(
            f"{stage_prefix}.epilogue",
            "block_epilogue",
            lambda: F.gelu(spectral_out + skip_out) if apply_gelu else (spectral_out + skip_out),
        )
        return SpectralBlockStageOutputs(
            x_ft=x_ft,
            x_modes=x_modes,
            y_modes=y_modes,
            y_height=y_height,
            spectral_out=spectral_out,
            skip_out=skip_out,
            block_out=block_out,
        )
