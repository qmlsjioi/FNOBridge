from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .native_spectral import highk_irfft2_from_full_out, highk_rfft2_full_out
from .native_spectral import (
    highk_rfft2_low_mode_gather_batched_out,
    highk_scatter_irfft2_skip_bias_out,
    highk_scatter_irfft2_skip_out,
    lowrank_spectral_core_c64_r16_out,
)
from .ops import DFTBasis2D


def make_native_lowrank_factors(
    packed_modes: int,
    cin: int,
    cout: int,
    rank: int,
    *,
    decay: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create native low-rank factors and their dense materialization."""
    rank = max(1, min(rank, cin, cout))
    a = torch.randn(packed_modes, cin, rank, device=device, dtype=torch.complex64) / math.sqrt(cin)
    b = torch.randn(packed_modes, rank, cout, device=device, dtype=torch.complex64) / math.sqrt(rank)
    scales = torch.exp(-torch.arange(rank, device=device, dtype=torch.float32) / max(decay, 1e-6))
    a = (a * scales.reshape(1, 1, rank)).contiguous()
    b = b.contiguous()
    return a, b, torch.bmm(a, b).contiguous()


def assign_packed_weight_to_spectral(
    spectral: object,
    packed_weight: torch.Tensor,
    modes: int,
) -> None:
    """Assign packed [2*K*K, Cin, Cout] complex weights to a SpectralConv2d-like module."""
    weights1 = getattr(spectral, "weights1")
    weights2 = getattr(spectral, "weights2")
    cin = int(weights1.shape[0])
    cout = int(weights1.shape[1])
    view = packed_weight.view(2, modes, modes, cin, cout)
    with torch.no_grad():
        weights1.copy_(view[0].permute(2, 3, 0, 1).contiguous())
        weights2.copy_(view[1].permute(2, 3, 0, 1).contiguous())


class ModelAwareLowRankBlock:
    """Whole-layer FNO block for native low-rank spectral weights.

    This block implements the model-aware path
    ``y[p] = (x[p] @ A[p]) @ B[p]``. It is exact relative to the corresponding
    materialized low-rank dense spectral weights, up to floating-point
    associativity. It is not an arbitrary-dense strict-FP32 backend.
    """

    def __init__(
        self,
        *,
        factors_a: torch.Tensor,
        factors_b: torch.Tensor,
        skip: nn.Conv2d,
        batch_size: int,
        basis: DFTBasis2D,
        apply_gelu: bool,
        skip_conv_impl: str = "cudnn_out",
    ) -> None:
        if skip_conv_impl not in {"cudnn_out", "aten_out", "functional"}:
            raise ValueError(f"Unsupported skip_conv_impl={skip_conv_impl!r}.")
        self.factors_a = factors_a.contiguous()
        if factors_b.ndim not in (2, 3):
            raise ValueError(
                f"factors_b must be shared [R,Cout] or per-mode [P,R,Cout], got {factors_b.shape}"
            )
        self.factors_b = factors_b.contiguous()
        self.shared_output_factor = factors_b.ndim == 2
        self.skip = skip
        self.batch_size = int(batch_size)
        self.basis = basis
        self.apply_gelu = bool(apply_gelu)
        self.skip_conv_impl = skip_conv_impl

        self.device = factors_a.device
        self.in_channels = int(factors_a.shape[1])
        self.rank = int(factors_a.shape[2])
        self.out_channels = int(factors_b.shape[-1])
        self.height = int(basis.height)
        self.width = int(basis.width)
        self.modes1 = int(basis.modes1)
        self.modes2 = int(basis.modes2)
        self.packed_modes = 2 * self.modes1 * self.modes2
        self.width_half = self.width // 2 + 1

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
        self.tmp_modes_workspace = torch.empty(
            (self.packed_modes, self.batch_size, self.rank),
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
        if self.skip_bias is not None:
            self.skip_workspace.add_(self.skip_bias.view(1, -1, 1, 1))
        return self.skip_workspace

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        highk_rfft2_full_out(x.contiguous(), self.full_in_workspace)
        self._pack_low_modes()
        torch.bmm(self.x_modes_workspace, self.factors_a, out=self.tmp_modes_workspace)
        if self.shared_output_factor:
            torch.mm(
                self.tmp_modes_workspace.reshape(-1, self.rank),
                self.factors_b,
                out=self.y_modes_workspace.reshape(-1, self.out_channels),
            )
        else:
            torch.bmm(self.tmp_modes_workspace, self.factors_b, out=self.y_modes_workspace)
        self._scatter_low_modes()
        highk_irfft2_from_full_out(self.full_out_workspace, self.spectral_real_workspace)
        skip_out = self._compute_skip(x)
        self.output_workspace.copy_(self.spectral_real_workspace)
        self.output_workspace.add_(skip_out)
        if self.apply_gelu:
            torch.ops.aten.gelu_.default(self.output_workspace, approximate="none")
        return self.output_workspace


class OptimizedModelAwareLowRankBlock:
    """Model-aware low-rank path with native FNO dataflow boundaries.

    This keeps the same factorized spectral math as ``ModelAwareLowRankBlock``:

        y[p] = (x[p] @ A[p]) @ B[p]

    but uses the high-k native frontend and inverse-tail helpers so the
    low-mode gather layout and scatter/C2R/skip/tail lifecycle match the main
    native FNO dataflow more closely. It is still exact only relative to the
    corresponding materialized low-rank dense layer, not arbitrary dense
    weights.
    """

    def __init__(
        self,
        *,
        factors_a: torch.Tensor,
        factors_b: torch.Tensor,
        skip: nn.Conv2d,
        batch_size: int,
        basis: DFTBasis2D,
        apply_gelu: bool,
        gather_impl: str = "auto",
        scatter_impl: str = "auto",
        tail_epilogue_impl: str = "flat",
        overlap_skip: bool = False,
        spectral_core_impl: str = "bmm_out",
    ) -> None:
        self.factors_a = factors_a.contiguous()
        if factors_b.ndim not in (2, 3):
            raise ValueError(
                f"factors_b must be shared [R,Cout] or per-mode [P,R,Cout], got {factors_b.shape}"
            )
        self.factors_b = factors_b.contiguous()
        self.shared_output_factor = factors_b.ndim == 2
        self.skip = skip
        self.batch_size = int(batch_size)
        self.basis = basis
        self.apply_gelu = bool(apply_gelu)
        self.gather_impl = gather_impl
        if scatter_impl == "write_low_only":
            raise ValueError(
                "OptimizedModelAwareLowRankBlock does not support raw write_low_only scatter; "
                "cuFFT C2R can modify the inverse workspace. Use write_low_only_async_reset instead."
            )
        self.scatter_impl = scatter_impl
        self._use_async_reset_scatter = scatter_impl == "write_low_only_async_reset"
        self.tail_epilogue_impl = tail_epilogue_impl
        self.overlap_skip = bool(overlap_skip)
        if spectral_core_impl not in {"bmm_out", "einsum_split", "native_c64_r16"}:
            raise ValueError(f"Unsupported spectral_core_impl={spectral_core_impl!r}.")
        self.spectral_core_impl = spectral_core_impl
        self._skip_stream: torch.cuda.Stream | None = None
        self._inverse_reset_stream: torch.cuda.Stream | None = None
        self._inverse_workspace_cursor = 0
        self._inverse_reset_events: list[torch.cuda.Event | None] = [None, None]

        self.device = factors_a.device
        self.in_channels = int(factors_a.shape[1])
        self.rank = int(factors_a.shape[2])
        self.out_channels = int(factors_b.shape[-1])
        self.height = int(basis.height)
        self.width = int(basis.width)
        self.modes1 = int(basis.modes1)
        self.modes2 = int(basis.modes2)
        self.packed_modes = 2 * self.modes1 * self.modes2
        self.width_half = self.width // 2 + 1

        self.skip_weight_4d = skip.weight.contiguous()
        self.skip_bias = None if skip.bias is None else skip.bias.reshape(-1).contiguous()

        self.full_in_workspace = torch.empty(
            (self.batch_size, self.in_channels, self.height, self.width_half),
            device=self.device,
            dtype=torch.complex64,
        )
        self.inverse_workspace = torch.zeros(
            (self.batch_size, self.out_channels, self.height, self.width_half),
            device=self.device,
            dtype=torch.complex64,
        )
        self.inverse_workspaces = [
            self.inverse_workspace,
            torch.zeros(
                (self.batch_size, self.out_channels, self.height, self.width_half),
                device=self.device,
                dtype=torch.complex64,
            ),
        ]
        self.x_modes_workspace = torch.empty(
            (self.packed_modes, self.batch_size, self.in_channels),
            device=self.device,
            dtype=torch.complex64,
        )
        self.tmp_modes_workspace = torch.empty(
            (self.packed_modes, self.batch_size, self.rank),
            device=self.device,
            dtype=torch.complex64,
        )
        self.y_modes_workspace = torch.empty(
            (self.packed_modes, self.batch_size, self.out_channels),
            device=self.device,
            dtype=torch.complex64,
        )
        self.skip_workspace = torch.empty(
            (self.batch_size, self.out_channels, self.height, self.width),
            device=self.device,
            dtype=torch.float32,
        )
        self.output_workspace = torch.empty_like(self.skip_workspace)

    def _get_skip_stream(self) -> torch.cuda.Stream:
        if self._skip_stream is None:
            self._skip_stream = torch.cuda.Stream(device=self.device)
        return self._skip_stream

    def _get_inverse_reset_stream(self) -> torch.cuda.Stream:
        if self._inverse_reset_stream is None:
            self._inverse_reset_stream = torch.cuda.Stream(device=self.device)
        return self._inverse_reset_stream

    def _runtime_scatter_impl(self) -> str:
        if self._use_async_reset_scatter:
            return "write_low_only"
        return self.scatter_impl

    def _is_current_stream_capturing(self) -> bool:
        if self.device.type != "cuda":
            return False
        capture_query = getattr(torch.cuda, "is_current_stream_capturing", None)
        if capture_query is None:
            return False
        try:
            return bool(capture_query())
        except Exception:
            return False

    def _acquire_inverse_workspace(self, current_stream: torch.cuda.Stream) -> tuple[torch.Tensor, int | None]:
        if not self._use_async_reset_scatter:
            return self.inverse_workspace, None
        if self._is_current_stream_capturing():
            return self.inverse_workspace, -1
        index = self._inverse_workspace_cursor
        event = self._inverse_reset_events[index]
        if event is not None:
            current_stream.wait_event(event)
        self._inverse_workspace_cursor = (index + 1) % len(self.inverse_workspaces)
        return self.inverse_workspaces[index], index

    def _schedule_inverse_workspace_reset(
        self,
        *,
        current_stream: torch.cuda.Stream,
        workspace_index: int | None,
    ) -> None:
        if workspace_index is None:
            return
        if workspace_index < 0:
            self.inverse_workspace.zero_()
            return
        ready_event = torch.cuda.Event()
        ready_event.record(current_stream)
        reset_stream = self._get_inverse_reset_stream()
        with torch.cuda.stream(reset_stream):
            reset_stream.wait_event(ready_event)
            self.inverse_workspaces[workspace_index].zero_()
            done_event = torch.cuda.Event()
            done_event.record(reset_stream)
        self._inverse_reset_events[workspace_index] = done_event

    def _compute_skip_no_bias(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.aten.cudnn_convolution.out(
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

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        exec_stream = torch.cuda.current_stream(device=x.device)
        inverse_workspace, inverse_workspace_index = self._acquire_inverse_workspace(exec_stream)
        runtime_scatter_impl = self._runtime_scatter_impl()
        current_stream: torch.cuda.Stream | None = None
        skip_stream: torch.cuda.Stream | None = None
        skip_out: torch.Tensor | None = None
        if self.overlap_skip and x.is_cuda:
            current_stream = torch.cuda.current_stream(device=x.device)
            skip_stream = self._get_skip_stream()
            skip_stream.wait_stream(current_stream)
            with torch.cuda.stream(skip_stream):
                skip_out = self._compute_skip_no_bias(x)

        highk_rfft2_low_mode_gather_batched_out(
            x.contiguous(),
            self.full_in_workspace,
            self.x_modes_workspace,
            self.modes1,
            self.modes2,
            gather_impl=self.gather_impl,
        )
        if self.spectral_core_impl == "native_c64_r16":
            if self.shared_output_factor:
                raise ValueError("native_c64_r16 does not support a shared output factor.")
            lowrank_spectral_core_c64_r16_out(
                self.x_modes_workspace,
                self.factors_a,
                self.factors_b,
                self.y_modes_workspace,
            )
        elif self.spectral_core_impl == "einsum_split":
            tmp_modes = torch.einsum("pbc,pcr->pbr", self.x_modes_workspace, self.factors_a)
            if self.shared_output_factor:
                y_modes = torch.einsum("pbr,ro->pbo", tmp_modes, self.factors_b)
            else:
                y_modes = torch.einsum("pbr,pro->pbo", tmp_modes, self.factors_b)
            self.y_modes_workspace.copy_(y_modes)
        else:
            torch.bmm(self.x_modes_workspace, self.factors_a, out=self.tmp_modes_workspace)
            if self.shared_output_factor:
                torch.mm(
                    self.tmp_modes_workspace.reshape(-1, self.rank),
                    self.factors_b,
                    out=self.y_modes_workspace.reshape(-1, self.out_channels),
                )
            else:
                torch.bmm(self.tmp_modes_workspace, self.factors_b, out=self.y_modes_workspace)
        if skip_out is None:
            skip_out = self._compute_skip_no_bias(x)
        else:
            assert current_stream is not None
            assert skip_stream is not None
            current_stream.wait_stream(skip_stream)
        output: torch.Tensor
        if self.skip_bias is not None:
            output = highk_scatter_irfft2_skip_bias_out(
                self.y_modes_workspace,
                inverse_workspace,
                skip_out,
                self.output_workspace,
                self.skip_bias,
                self.modes1,
                self.modes2,
                scatter_impl=runtime_scatter_impl,
                apply_gelu=self.apply_gelu,
                tail_epilogue_impl=self.tail_epilogue_impl,
            )
        else:
            output = highk_scatter_irfft2_skip_out(
                self.y_modes_workspace,
                inverse_workspace,
                skip_out,
                self.output_workspace,
                self.modes1,
                self.modes2,
                scatter_impl=runtime_scatter_impl,
                apply_gelu=self.apply_gelu,
                tail_epilogue_impl=self.tail_epilogue_impl,
            )
        self._schedule_inverse_workspace_reset(
            current_stream=exec_stream,
            workspace_index=inverse_workspace_index,
        )
        return output
