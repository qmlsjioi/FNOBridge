"""Exact dense 2-D FNO training reference and explicit vendor backward.

This file is deliberately independent of the frozen FNOBridge forward selector.
The CUDA backend uses the repository's explicit cuFFT wrappers, cuBLAS-backed
batched complex GEMMs, and ``aten.convolution_backward.out`` (cuDNN on CUDA).
No autograd is used inside :class:`VendorLibraryTrainingBackend.backward`.

Canonical transform convention
------------------------------

``torch.fft.rfft2`` / cuFFT R2C is unnormalised and ``irfft2`` / cuFFT C2R is
normalised by ``1 / (H * W)``.  The adjoint of C2R therefore is R2C multiplied
by ``m(k_w) / (H * W)``, where ``m`` is one at DC (and Nyquist for even W) and
two at interior one-sided frequencies.  The adjoint of R2C is the matching C2R
with the reciprocal multiplicity.  In the full spectral chain these factors
cancel for the input gradient, so the exact formulas are

``dX_K_raw = RFFT(dpre)_K @ W_K^H`` and
``dx_spec = IRFFT(endpoint_project(scatter(dX_K_raw)))``,

while the weight gradient retains the one-sided factor

``dW_K = X_K^H @ (RFFT(dpre)_K * m(k_w) / (H * W))``.

The endpoint projection is required because the width-DC column (and Nyquist
when retained) stores a full height spectrum.  An arbitrary complex dX is not
necessarily Hermitian there, while the real RFFT adjoint must take
``0.5 * (q[h] + conj(q[-h]))`` before C2R.  Interior-width multiplicities still
cancel exactly.

The top and bottom height bands are packed in the same order as
``fno_backends.autospectral.ops.pack_spectral_weights``:
``[side, k_h, k_w, ...]`` with side 0 top and side 1 bottom.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DenseFNOShape:
    batch_size: int
    in_channels: int
    out_channels: int
    height: int
    width: int
    modes1: int
    modes2: int

    def __post_init__(self) -> None:
        values = asdict(self)
        for name, value in values.items():
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if 2 * self.modes1 > self.height:
            raise ValueError(
                f"Top/bottom bands overlap: 2*modes1={2 * self.modes1} > H={self.height}."
            )
        if self.modes2 > self.width_half:
            raise ValueError(
                f"modes2={self.modes2} exceeds one-sided width {self.width_half}."
            )

    @property
    def width_half(self) -> int:
        return self.width // 2 + 1

    @property
    def packed_modes(self) -> int:
        return 2 * self.modes1 * self.modes2

    @property
    def spatial_size(self) -> int:
        return self.height * self.width

    def as_dict(self) -> dict[str, int]:
        return {name: int(value) for name, value in asdict(self).items()}


@dataclass
class DenseFNOGradients:
    input: torch.Tensor
    packed_weight: torch.Tensor
    skip_weight: torch.Tensor
    bias: torch.Tensor

    def tensors(self) -> dict[str, torch.Tensor]:
        return {
            "input": self.input,
            "packed_weight": self.packed_weight,
            "skip_weight": self.skip_weight,
            "bias": self.bias,
        }


def pack_top_bottom_weights(weights1: torch.Tensor, weights2: torch.Tensor) -> torch.Tensor:
    """Pack ``[Cin,Cout,K1,K2]`` top/bottom weights to ``[P,Cin,Cout]``."""

    if weights1.shape != weights2.shape or weights1.ndim != 4:
        raise ValueError(
            f"Expected matching rank-4 top/bottom weights, got {weights1.shape} and {weights2.shape}."
        )
    cin, cout, modes1, modes2 = map(int, weights1.shape)
    return (
        torch.stack((weights1, weights2), dim=0)
        .permute(0, 3, 4, 1, 2)
        .reshape(2 * modes1 * modes2, cin, cout)
        .contiguous()
    )


def unpack_top_bottom_weights(
    packed_weight: torch.Tensor,
    shape: DenseFNOShape,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return top/bottom ``[Cin,Cout,K1,K2]`` views of packed weights."""

    expected = (shape.packed_modes, shape.in_channels, shape.out_channels)
    if tuple(packed_weight.shape) != expected:
        raise ValueError(f"Packed weight shape {tuple(packed_weight.shape)} != {expected}.")
    sides = packed_weight.reshape(
        2,
        shape.modes1,
        shape.modes2,
        shape.in_channels,
        shape.out_channels,
    )
    top = sides[0].permute(2, 3, 0, 1)
    bottom = sides[1].permute(2, 3, 0, 1)
    return top, bottom


def pack_low_modes(x_ft: torch.Tensor, shape: DenseFNOShape) -> torch.Tensor:
    """Pack top/bottom low modes from ``[B,C,H,W//2+1]`` to mode-major form."""

    if x_ft.ndim != 4:
        raise ValueError(f"Expected rank-4 spectrum, got shape {tuple(x_ft.shape)}.")
    top = x_ft[:, :, : shape.modes1, : shape.modes2]
    bottom = x_ft[:, :, -shape.modes1 :, : shape.modes2]
    return (
        torch.stack((top, bottom), dim=2)
        .permute(2, 3, 4, 0, 1)
        .reshape(shape.packed_modes, x_ft.shape[0], x_ft.shape[1])
        .contiguous()
    )


def scatter_low_modes(
    packed: torch.Tensor,
    *,
    batch_size: int,
    channels: int,
    shape: DenseFNOShape,
) -> torch.Tensor:
    """Scatter mode-major low modes into a zero-filled one-sided spectrum."""

    expected = (shape.packed_modes, batch_size, channels)
    if tuple(packed.shape) != expected:
        raise ValueError(f"Packed mode shape {tuple(packed.shape)} != {expected}.")
    full = torch.zeros(
        (batch_size, channels, shape.height, shape.width_half),
        dtype=packed.dtype,
        device=packed.device,
    )
    sides = packed.reshape(2, shape.modes1, shape.modes2, batch_size, channels)
    full[:, :, : shape.modes1, : shape.modes2] = sides[0].permute(2, 3, 0, 1)
    full[:, :, -shape.modes1 :, : shape.modes2] = sides[1].permute(2, 3, 0, 1)
    return full


def project_rfft_endpoint_columns(
    full_spectrum: torch.Tensor,
    shape: DenseFNOShape,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Project C2R endpoint columns onto their height-Hermitian subspace.

    RFFT compresses only the final (width) frequency axis. At width DC and,
    for even widths, Nyquist, the full height column must itself satisfy
    ``q[h] = conj(q[-h])``. The adjoint for arbitrary complex gradients is the
    orthogonal projection ``0.5 * (q[h] + conj(q[-h]))``. Without this step,
    directly feeding arbitrary endpoint values to C2R is backend/plan
    dependent and is not the exact RFFT adjoint.
    """

    expected_tail = (shape.height, shape.width_half)
    if full_spectrum.ndim != 4 or tuple(full_spectrum.shape[-2:]) != expected_tail:
        raise ValueError(
            f"Expected spectrum tail {expected_tail}, got {tuple(full_spectrum.shape)}."
        )
    projected = full_spectrum if inplace else full_spectrum.clone()
    negative_height = (-torch.arange(shape.height, device=projected.device)) % shape.height
    endpoint_columns = [0]
    if shape.width % 2 == 0 and shape.modes2 == shape.width_half:
        endpoint_columns.append(shape.width // 2)
    for width_index in endpoint_columns:
        column = projected[..., width_index]
        paired = column.index_select(-1, negative_height).conj()
        column.copy_(0.5 * (column + paired))
    return projected


def one_sided_multiplicity(
    shape: DenseFNOShape,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    packed: bool = False,
) -> torch.Tensor:
    """Return width-frequency Hermitian multiplicity (DC/Nyquist=1, interior=2)."""

    width_scale = torch.full((shape.width_half,), 2.0, device=device, dtype=dtype)
    width_scale[0] = 1.0
    if shape.width % 2 == 0:
        width_scale[-1] = 1.0
    if not packed:
        return width_scale
    retained = width_scale[: shape.modes2]
    return retained.repeat(2 * shape.modes1).reshape(shape.packed_modes, 1, 1)


def canonical_dense_fno_forward_parts(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    skip_weight: torch.Tensor,
    bias: torch.Tensor,
    shape: DenseFNOShape,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable canonical forward returning ``(preactivation, X_K, spectral)``."""

    x_ft = torch.fft.rfft2(x, s=(shape.height, shape.width), norm="backward")
    x_modes = pack_low_modes(x_ft, shape)
    y_modes = torch.bmm(x_modes, packed_weight)
    y_ft = scatter_low_modes(
        y_modes,
        batch_size=shape.batch_size,
        channels=shape.out_channels,
        shape=shape,
    )
    spectral = torch.fft.irfft2(y_ft, s=(shape.height, shape.width), norm="backward")
    skip = F.conv2d(x, skip_weight, bias=None)
    preactivation = spectral + skip + bias.reshape(1, -1, 1, 1)
    return preactivation, x_modes, spectral


def canonical_dense_fno_forward(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    skip_weight: torch.Tensor,
    bias: torch.Tensor,
    shape: DenseFNOShape,
    *,
    apply_gelu: bool = True,
) -> torch.Tensor:
    preactivation, _, _ = canonical_dense_fno_forward_parts(
        x,
        packed_weight,
        skip_weight,
        bias,
        shape,
    )
    if apply_gelu:
        return F.gelu(preactivation, approximate="none")
    return preactivation


def explicit_dense_fno_backward_math(
    *,
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    skip_weight: torch.Tensor,
    preactivation: torch.Tensor,
    saved_x_modes: torch.Tensor,
    grad_output: torch.Tensor,
    shape: DenseFNOShape,
    apply_gelu: bool = True,
) -> DenseFNOGradients:
    """Autograd-free exact formula, usable on CPU double and CUDA FP32."""

    if apply_gelu:
        dpre = torch.ops.aten.gelu_backward.default(
            grad_output,
            preactivation,
            approximate="none",
        )
    else:
        dpre = grad_output.clone()

    grad_fft = torch.fft.rfft2(dpre, s=(shape.height, shape.width), norm="backward")
    dy_raw = pack_low_modes(grad_fft, shape)
    dx_modes_raw = torch.bmm(dy_raw, packed_weight.conj().transpose(1, 2))
    scale = one_sided_multiplicity(
        shape,
        device=dy_raw.device,
        dtype=dy_raw.real.dtype,
        packed=True,
    ) / float(shape.spatial_size)
    grad_packed_weight = torch.bmm(
        saved_x_modes.conj().transpose(1, 2),
        dy_raw * scale,
    )
    dx_ft = scatter_low_modes(
        dx_modes_raw,
        batch_size=shape.batch_size,
        channels=shape.in_channels,
        shape=shape,
    )
    project_rfft_endpoint_columns(dx_ft, shape, inplace=True)
    dx_spectral = torch.fft.irfft2(
        dx_ft,
        s=(shape.height, shape.width),
        norm="backward",
    )

    # A 1x1, stride-1, ungrouped skip convolution has these exact contractions.
    skip_2d = skip_weight.reshape(shape.out_channels, shape.in_channels)
    dx_skip = torch.einsum("bohw,oi->bihw", dpre, skip_2d)
    grad_skip_weight = torch.einsum("bohw,bihw->oi", dpre, x).reshape_as(skip_weight)
    grad_bias = dpre.sum(dim=(0, 2, 3))
    return DenseFNOGradients(
        input=dx_spectral + dx_skip,
        packed_weight=grad_packed_weight,
        skip_weight=grad_skip_weight,
        bias=grad_bias,
    )


def tensor_error(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    """Stable absolute/relative metrics for real or complex tensors."""

    ref = reference.detach()
    cand = candidate.detach()
    delta = cand - ref
    ref_norm = torch.linalg.vector_norm(ref.reshape(-1)).double()
    delta_norm = torch.linalg.vector_norm(delta.reshape(-1)).double()
    denom = max(float(ref_norm.item()), 1.0e-30)
    ref_abs = ref.abs()
    elementwise_rel = delta.abs() / ref_abs.clamp_min(1.0e-12)
    return {
        "max_abs": float(delta.abs().max().item()),
        "rel_l2": float(delta_norm.item() / denom),
        "max_rel": float(elementwise_rel.max().item()),
        "reference_l2": float(ref_norm.item()),
    }


def compare_gradient_sets(
    reference: DenseFNOGradients,
    candidate: DenseFNOGradients,
) -> dict[str, dict[str, float]]:
    result = {
        name: tensor_error(reference.tensors()[name], candidate.tensors()[name])
        for name in reference.tensors()
    }
    ref_top, ref_bottom = _split_packed_gradient(reference.packed_weight)
    cand_top, cand_bottom = _split_packed_gradient(candidate.packed_weight)
    result["spectral_top_weight"] = tensor_error(ref_top, cand_top)
    result["spectral_bottom_weight"] = tensor_error(ref_bottom, cand_bottom)
    return result


def _split_packed_gradient(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if packed.shape[0] % 2 != 0:
        raise ValueError("Packed spectral gradient has an odd mode count.")
    midpoint = packed.shape[0] // 2
    return packed[:midpoint], packed[midpoint:]


def autograd_reference_gradients(
    *,
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    skip_weight: torch.Tensor,
    bias: torch.Tensor,
    grad_output: torch.Tensor,
    shape: DenseFNOShape,
    apply_gelu: bool = True,
) -> tuple[torch.Tensor, DenseFNOGradients]:
    """Supplementary eager oracle used only to validate the explicit reference."""

    x_var = x.detach().clone().requires_grad_(True)
    packed_var = packed_weight.detach().clone().requires_grad_(True)
    skip_var = skip_weight.detach().clone().requires_grad_(True)
    bias_var = bias.detach().clone().requires_grad_(True)
    output = canonical_dense_fno_forward(
        x_var,
        packed_var,
        skip_var,
        bias_var,
        shape,
        apply_gelu=apply_gelu,
    )
    grads = torch.autograd.grad(
        output,
        (x_var, packed_var, skip_var, bias_var),
        grad_outputs=grad_output,
        retain_graph=False,
        create_graph=False,
    )
    return output.detach(), DenseFNOGradients(*[grad.detach() for grad in grads])


def make_random_problem(
    shape: DenseFNOShape,
    *,
    device: torch.device | str,
    real_dtype: torch.dtype = torch.float32,
    seed: int = 20260715,
) -> dict[str, torch.Tensor]:
    """Create deterministic, moderately scaled tensors for correctness/benchmarking."""

    if real_dtype == torch.float64:
        complex_dtype = torch.complex128
    elif real_dtype == torch.float32:
        complex_dtype = torch.complex64
    else:
        raise ValueError(f"Only float32/float64 are supported, got {real_dtype}.")
    generator_device = torch.device(device).type
    generator = torch.Generator(device=generator_device)
    generator.manual_seed(int(seed))
    weight_scale = 1.0 / math.sqrt(max(shape.in_channels, 1))
    skip_scale = 1.0 / math.sqrt(max(shape.in_channels, 1))
    return {
        "x": torch.randn(
            shape.batch_size,
            shape.in_channels,
            shape.height,
            shape.width,
            device=device,
            dtype=real_dtype,
            generator=generator,
        ),
        "packed_weight": (
            torch.randn(
                shape.packed_modes,
                shape.in_channels,
                shape.out_channels,
                device=device,
                dtype=complex_dtype,
                generator=generator,
            )
            * weight_scale
        ),
        "skip_weight": (
            torch.randn(
                shape.out_channels,
                shape.in_channels,
                1,
                1,
                device=device,
                dtype=real_dtype,
                generator=generator,
            )
            * skip_scale
        ),
        "bias": torch.randn(
            shape.out_channels,
            device=device,
            dtype=real_dtype,
            generator=generator,
        )
        * 0.1,
        "grad_output": torch.randn(
            shape.batch_size,
            shape.out_channels,
            shape.height,
            shape.width,
            device=device,
            dtype=real_dtype,
            generator=generator,
        ),
    }


def _finite_difference(
    closure: Any,
    tensor: torch.Tensor,
    index: tuple[int, ...],
    *,
    epsilon: float,
    imaginary: bool = False,
) -> float:
    original = tensor[index].detach().clone()
    direction: complex | float = 1.0j if imaginary else 1.0
    with torch.no_grad():
        tensor[index] = original + epsilon * direction
    plus = float(closure().item())
    with torch.no_grad():
        tensor[index] = original - epsilon * direction
    minus = float(closure().item())
    with torch.no_grad():
        tensor[index] = original
    return (plus - minus) / (2.0 * epsilon)


def run_cpu_double_correctness(
    *,
    epsilon: float = 1.0e-6,
    seed: int = 20260715,
) -> dict[str, Any]:
    """Double/autograd comparison plus selected central finite differences."""

    shape = DenseFNOShape(2, 2, 3, 6, 8, 2, 3)
    problem = make_random_problem(shape, device="cpu", real_dtype=torch.float64, seed=seed)
    preactivation, x_modes, _ = canonical_dense_fno_forward_parts(
        problem["x"],
        problem["packed_weight"],
        problem["skip_weight"],
        problem["bias"],
        shape,
    )
    explicit = explicit_dense_fno_backward_math(
        x=problem["x"],
        packed_weight=problem["packed_weight"],
        skip_weight=problem["skip_weight"],
        preactivation=preactivation,
        saved_x_modes=x_modes,
        grad_output=problem["grad_output"],
        shape=shape,
        apply_gelu=True,
    )
    _, eager = autograd_reference_gradients(
        x=problem["x"],
        packed_weight=problem["packed_weight"],
        skip_weight=problem["skip_weight"],
        bias=problem["bias"],
        grad_output=problem["grad_output"],
        shape=shape,
        apply_gelu=True,
    )
    explicit_errors = compare_gradient_sets(eager, explicit)

    x = problem["x"].detach().clone()
    packed_weight = problem["packed_weight"].detach().clone()
    skip_weight = problem["skip_weight"].detach().clone()
    bias = problem["bias"].detach().clone()

    def objective() -> torch.Tensor:
        output = canonical_dense_fno_forward(
            x,
            packed_weight,
            skip_weight,
            bias,
            shape,
            apply_gelu=True,
        )
        return (output * problem["grad_output"]).sum()

    probes = [
        ("input", x, (0, 1, 2, 3), False, explicit.input[0, 1, 2, 3]),
        (
            "spectral_top_weight_real",
            packed_weight,
            (0, 1, 2),
            False,
            explicit.packed_weight[0, 1, 2].real,
        ),
        (
            "spectral_bottom_weight_imag",
            packed_weight,
            (shape.packed_modes - 1, 0, 1),
            True,
            explicit.packed_weight[shape.packed_modes - 1, 0, 1].imag,
        ),
        (
            "skip_weight",
            skip_weight,
            (2, 1, 0, 0),
            False,
            explicit.skip_weight[2, 1, 0, 0],
        ),
        ("bias", bias, (1,), False, explicit.bias[1]),
    ]
    finite_difference_rows: list[dict[str, float | str]] = []
    for name, tensor, index, imaginary, analytical in probes:
        numerical = _finite_difference(
            objective,
            tensor,
            index,
            epsilon=epsilon,
            imaginary=imaginary,
        )
        analytical_value = float(analytical.item())
        finite_difference_rows.append(
            {
                "name": name,
                "analytical": analytical_value,
                "numerical": numerical,
                "abs_error": abs(analytical_value - numerical),
                "relative_error": abs(analytical_value - numerical)
                / max(abs(analytical_value), abs(numerical), 1.0e-15),
            }
        )

    return {
        "shape": shape.as_dict(),
        "dtype": "float64/complex128",
        "epsilon": float(epsilon),
        "explicit_vs_autograd": explicit_errors,
        "finite_difference": finite_difference_rows,
    }


class VendorLibraryTrainingBackend:
    """Static-workspace explicit CUDA forward/backward reference.

    All large operations are explicit vendor primitives.  The class is a direct
    benchmark backend rather than an ``nn.Module`` so repeated measurements do
    not include Python autograd traversal or gradient accumulation.  Its tensors
    are fixed-address and suitable for CUDA Graph capture after cuFFT/cuDNN warmup.
    """

    BACKWARD_STAGE_NAMES = (
        "tail_backward",
        "skip_backward",
        "rfft_dpre",
        "pack_dy",
        "dx_gemm",
        "dw_gemm",
        "dx_placement_irfft",
        "input_gradient_join",
    )

    def __init__(
        self,
        *,
        shape: DenseFNOShape,
        packed_weight: torch.Tensor,
        skip_weight: torch.Tensor,
        bias: torch.Tensor,
        apply_gelu: bool = True,
        gather_impl: str = "tiled32x8",
        scatter_impl: str = "memset_scatter",
    ) -> None:
        if not packed_weight.is_cuda:
            raise ValueError("VendorLibraryTrainingBackend requires CUDA tensors.")
        if packed_weight.dtype != torch.complex64:
            raise ValueError(f"packed_weight must be complex64, got {packed_weight.dtype}.")
        if skip_weight.dtype != torch.float32 or bias.dtype != torch.float32:
            raise ValueError("skip_weight and bias must be float32.")
        self.shape = shape
        self.device = packed_weight.device
        self.packed_weight = packed_weight.contiguous()
        self.skip_weight = skip_weight.contiguous()
        self.bias = bias.contiguous()
        self.apply_gelu = bool(apply_gelu)
        self.gather_impl = str(gather_impl)
        self.scatter_impl = str(scatter_impl)
        self.saved_x: torch.Tensor | None = None

        b = shape.batch_size
        ci = shape.in_channels
        co = shape.out_channels
        h = shape.height
        w = shape.width
        wh = shape.width_half
        p = shape.packed_modes
        real = dict(device=self.device, dtype=torch.float32)
        complex_ = dict(device=self.device, dtype=torch.complex64)

        # Forward workspaces. X_K is intentionally retained for dW.
        self.full_x_fft = torch.empty((b, ci, h, wh), **complex_)
        self.x_modes = torch.empty((p, b, ci), **complex_)
        self.y_modes = torch.empty((p, b, co), **complex_)
        self.full_y_fft = torch.empty((b, co, h, wh), **complex_)
        self.spectral_output = torch.empty((b, co, h, w), **real)
        self.skip_output = torch.empty((b, co, h, w), **real)
        self.preactivation = torch.empty((b, co, h, w), **real)
        self.output = torch.empty((b, co, h, w), **real)

        # Backward workspaces and returned gradients.
        self.dpre = torch.empty((b, co, h, w), **real)
        self.full_dpre_fft = torch.empty((b, co, h, wh), **complex_)
        self.dy_modes_raw = torch.empty((p, b, co), **complex_)
        self.dy_modes_scaled = torch.empty((p, b, co), **complex_)
        self.dx_modes_raw = torch.empty((p, b, ci), **complex_)
        self.full_dx_fft = torch.empty((b, ci, h, wh), **complex_)
        self.endpoint_column_workspace = torch.empty((b, ci, h), **complex_)
        self.negative_height_index = (
            (-torch.arange(h, device=self.device, dtype=torch.long)) % h
        ).contiguous()
        self.dx_spectral = torch.empty((b, ci, h, w), **real)
        self.dx_skip = torch.empty((b, ci, h, w), **real)
        self.grad_input = torch.empty((b, ci, h, w), **real)
        self.grad_packed_weight = torch.empty((p, ci, co), **complex_)
        self.grad_skip_weight = torch.empty_like(self.skip_weight)
        self.grad_bias = torch.empty_like(self.bias)
        self.mode_scale = (
            one_sided_multiplicity(
                shape,
                device=self.device,
                dtype=torch.float32,
                packed=True,
            )
            / float(shape.spatial_size)
        ).contiguous()

    def _native_ops(self) -> tuple[Any, ...]:
        # Lazy import keeps CPU correctness independent of extension/CUDA setup.
        from fno_backends.autospectral.native_spectral import (
            direct_batched_complex_gemm_cublas_strided_out,
            highk_gather_from_full_out,
            highk_irfft2_from_full_out,
            highk_rfft2_full_out,
            highk_scatter_low_modes_batched_to_full_out,
        )

        return (
            direct_batched_complex_gemm_cublas_strided_out,
            highk_gather_from_full_out,
            highk_irfft2_from_full_out,
            highk_rfft2_full_out,
            highk_scatter_low_modes_batched_to_full_out,
        )

    def _rfft_and_pack(self, x: torch.Tensor, full: torch.Tensor, packed: torch.Tensor) -> None:
        _, gather, _, rfft, _ = self._native_ops()
        rfft(x, full)
        gather(
            full,
            packed,
            self.shape.modes1,
            self.shape.modes2,
            gather_impl=self.gather_impl,
        )

    def _scatter_and_irfft(
        self,
        packed: torch.Tensor,
        full: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        _, _, irfft, _, scatter = self._native_ops()
        scatter(
            packed,
            full,
            self.shape.modes1,
            self.shape.modes2,
            scatter_impl=self.scatter_impl,
        )
        irfft(full, output)

    def _skip_forward(self, x: torch.Tensor) -> None:
        torch.ops.aten.cudnn_convolution.out(
            x,
            self.skip_weight,
            [0, 0],
            [1, 1],
            [1, 1],
            1,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.allow_tf32,
            out=self.skip_output,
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
                f"Input must be float32 {expected} on {self.device}, got {x.dtype} {tuple(x.shape)} on {x.device}."
            )
        if not x.is_contiguous():
            raise ValueError("Input must be contiguous for the explicit cuFFT path.")
        self.saved_x = x
        gemm, _, _, _, _ = self._native_ops()
        self._rfft_and_pack(x, self.full_x_fft, self.x_modes)
        gemm(self.x_modes, self.packed_weight, self.y_modes)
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

    def _tail_backward(self, grad_output: torch.Tensor) -> None:
        if self.apply_gelu:
            torch.ops.aten.gelu_backward.grad_input(
                grad_output,
                self.preactivation,
                approximate="none",
                grad_input=self.dpre,
            )
        else:
            self.dpre.copy_(grad_output)

    def _skip_backward(self) -> None:
        if self.saved_x is None:
            raise RuntimeError("forward must run before backward.")
        torch.ops.aten.convolution_backward.out(
            self.dpre,
            self.saved_x,
            self.skip_weight,
            [self.shape.out_channels],
            [1, 1],
            [0, 0],
            [1, 1],
            False,
            [0, 0],
            1,
            [True, True, True],
            out0=self.dx_skip,
            out1=self.grad_skip_weight,
            out2=self.grad_bias,
        )

    def _spectral_backward_front(self) -> None:
        _, gather, _, rfft, _ = self._native_ops()
        rfft(self.dpre, self.full_dpre_fft)
        gather(
            self.full_dpre_fft,
            self.dy_modes_raw,
            self.shape.modes1,
            self.shape.modes2,
            gather_impl=self.gather_impl,
        )

    def _dx_gemm(self) -> None:
        # A single cuBLAS-backed bmm; conjugate-transpose is represented as a view.
        torch.bmm(
            self.dy_modes_raw,
            self.packed_weight.conj().transpose(1, 2),
            out=self.dx_modes_raw,
        )

    def _dw_gemm(self) -> None:
        torch.mul(self.dy_modes_raw, self.mode_scale, out=self.dy_modes_scaled)
        torch.bmm(
            self.x_modes.conj().transpose(1, 2),
            self.dy_modes_scaled,
            out=self.grad_packed_weight,
        )

    def _scatter_project_dx(self) -> None:
        _, _, _, _, scatter = self._native_ops()
        scatter(
            self.dx_modes_raw,
            self.full_dx_fft,
            self.shape.modes1,
            self.shape.modes2,
            scatter_impl=self.scatter_impl,
        )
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
        _, _, irfft, _, _ = self._native_ops()
        self._scatter_project_dx()
        irfft(self.full_dx_fft, self.dx_spectral)

    def _join_input_gradient(self) -> None:
        torch.add(self.dx_spectral, self.dx_skip, out=self.grad_input)

    def backward(self, grad_output: torch.Tensor) -> DenseFNOGradients:
        if tuple(grad_output.shape) != tuple(self.output.shape):
            raise ValueError(
                f"grad_output shape {tuple(grad_output.shape)} != output shape {tuple(self.output.shape)}."
            )
        self._tail_backward(grad_output)
        self._skip_backward()
        self._spectral_backward_front()
        self._dx_gemm()
        self._dw_gemm()
        self._spectral_backward_tail()
        self._join_input_gradient()
        return self.gradients()

    def gradients(self) -> DenseFNOGradients:
        return DenseFNOGradients(
            input=self.grad_input,
            packed_weight=self.grad_packed_weight,
            skip_weight=self.grad_skip_weight,
            bias=self.grad_bias,
        )

    def record_backward_profiled_once(self, grad_output: torch.Tensor) -> list[torch.cuda.Event]:
        """Run the exact backward and return event boundaries for eight stages."""

        events = [torch.cuda.Event(enable_timing=True) for _ in range(9)]
        events[0].record()
        self._tail_backward(grad_output)
        events[1].record()
        self._skip_backward()
        events[2].record()
        _, gather, _, rfft, _ = self._native_ops()
        rfft(self.dpre, self.full_dpre_fft)
        events[3].record()
        gather(
            self.full_dpre_fft,
            self.dy_modes_raw,
            self.shape.modes1,
            self.shape.modes2,
            gather_impl=self.gather_impl,
        )
        events[4].record()
        self._dx_gemm()
        events[5].record()
        self._dw_gemm()
        events[6].record()
        self._spectral_backward_tail()
        events[7].record()
        self._join_input_gradient()
        events[8].record()
        return events

    def workspace_tensors(self) -> Iterable[torch.Tensor]:
        for value in vars(self).values():
            if isinstance(value, torch.Tensor):
                yield value

    def workspace_bytes(self) -> int:
        """Unique tensor-storage bytes owned/referenced by this backend."""

        seen: set[tuple[int, int]] = set()
        total = 0
        for tensor in self.workspace_tensors():
            storage = tensor.untyped_storage()
            key = (int(storage.data_ptr()), int(storage.nbytes()))
            if key in seen:
                continue
            seen.add(key)
            total += int(storage.nbytes())
        return total

    def metadata(self) -> dict[str, Any]:
        return {
            "backend": "explicit_vendor_library_reference",
            "shape": self.shape.as_dict(),
            "apply_gelu": self.apply_gelu,
            "gelu_approximate": "none",
            "fft_norm": "backward",
            "gather_impl": self.gather_impl,
            "scatter_impl": self.scatter_impl,
            "saved_forward_state": ["input_reference", "packed_low_modes_X_K", "preactivation"],
            "rfft_adjoint_endpoint_projection": "height Hermitian projection at width DC/Nyquist",
            "major_primitives": [
                "cuFFT R2C/C2R",
                "cuBLAS complex batched GEMM",
                "cuDNN convolution backward",
            ],
            "workspace_bytes": self.workspace_bytes(),
            "cuda_graph_fixed_address": True,
        }


class RegularBackwardMainlineBackend(VendorLibraryTrainingBackend):
    """Operator-aware Regular backward with fixed multi-stream branch scheduling.

    The mathematical operations and vendor primitives are identical to
    :class:`VendorLibraryTrainingBackend`.  Only independent gradient branches
    are scheduled concurrently:

    * cuDNN skip dX/dW/db starts after exact GELU backward;
    * cuFFT R2C and low-mode pack remain the shared spectral prefix;
    * optional cuBLAS dW runs beside cuBLAS-dX -> endpoint projection -> C2R.

    No per-shape selector is used.  ``schedule`` is fixed for an entire study
    or sweep and is recorded in metadata.
    """

    VALID_SCHEDULES = {
        "skip_overlap",
        "skip_and_dw_overlap",
        "skip_and_dw_after_dx",
    }

    def __init__(self, *args: Any, schedule: str = "skip_and_dw_overlap", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if schedule not in self.VALID_SCHEDULES:
            raise ValueError(f"Unsupported Regular backward schedule: {schedule!r}.")
        self.schedule = str(schedule)
        self.skip_stream = torch.cuda.Stream(device=self.device)
        self.dw_stream = torch.cuda.Stream(device=self.device)

    def backward(self, grad_output: torch.Tensor) -> DenseFNOGradients:
        if tuple(grad_output.shape) != tuple(self.output.shape):
            raise ValueError(
                f"grad_output shape {tuple(grad_output.shape)} != output shape {tuple(self.output.shape)}."
            )
        current_stream = torch.cuda.current_stream(self.device)
        self._tail_backward(grad_output)

        # Skip input/weight/bias gradients depend only on dpre and saved x.
        self.skip_stream.wait_stream(current_stream)
        with torch.cuda.stream(self.skip_stream):
            self._skip_backward()

        # Shared spectral prefix: raw RFFT(dpre) and canonical top/bottom pack.
        self._spectral_backward_front()

        dw_on_side_stream = self.schedule != "skip_overlap"
        if self.schedule == "skip_and_dw_overlap":
            self.dw_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.dw_stream):
                self._dw_gemm()
            self._dx_gemm()
        elif self.schedule == "skip_and_dw_after_dx":
            self._dx_gemm()
            self.dw_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.dw_stream):
                self._dw_gemm()
        else:
            self._dx_gemm()
            self._dw_gemm()

        self._spectral_backward_tail()
        current_stream.wait_stream(self.skip_stream)
        self._join_input_gradient()
        if dw_on_side_stream:
            current_stream.wait_stream(self.dw_stream)
        return self.gradients()

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata.update(
            {
                "backend": "regular_backward_mainline_multistream",
                "schedule": self.schedule,
                "fixed_path": True,
                "concurrent_branches": (
                    ["skip", "spectral"]
                    if self.schedule == "skip_overlap"
                    else ["skip", "spectral_dx", "spectral_dw"]
                ),
                "vendor_primitives_unchanged": True,
            }
        )
        return metadata


class RegularFusedJoinBackwardBackend(VendorLibraryTrainingBackend):
    """Sequential Regular backward with fused C2R normalisation + skip-dX join.

    This reuses the existing native cuFFT tail epilogue primitive.  The vendor
    FFT and cuDNN/cuBLAS operations are unchanged; only the two pointwise passes
    (C2R scale, then ``dx_spectral + dx_skip``) become one epilogue pass.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.empty_bias = torch.empty((0,), device=self.device, dtype=torch.float32)

    def _fused_spectral_tail_and_join(self) -> None:
        from fno_backends.autospectral.native_spectral import (
            highk_irfft2_skip_bias_from_full_out,
        )

        self._scatter_project_dx()
        highk_irfft2_skip_bias_from_full_out(
            self.full_dx_fft,
            self.dx_skip,
            self.grad_input,
            self.empty_bias,
            apply_gelu=False,
            tail_epilogue_impl="flat",
        )

    def backward(self, grad_output: torch.Tensor) -> DenseFNOGradients:
        if tuple(grad_output.shape) != tuple(self.output.shape):
            raise ValueError(
                f"grad_output shape {tuple(grad_output.shape)} != output shape {tuple(self.output.shape)}."
            )
        self._tail_backward(grad_output)
        self._skip_backward()
        self._spectral_backward_front()
        self._dx_gemm()
        self._dw_gemm()
        self._fused_spectral_tail_and_join()
        return self.gradients()

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata.update(
            {
                "backend": "regular_backward_mainline_fused_join",
                "schedule": "sequential",
                "fixed_path": True,
                "focused_mechanism": "fused C2R normalisation and skip input-gradient join",
                "vendor_primitives_unchanged": True,
            }
        )
        return metadata


class RegularFusedPlacementJoinBackwardBackend(RegularFusedJoinBackwardBackend):
    """Regular backward with direct endpoint-aware dX placement and fused join."""

    def _scatter_project_dx(self) -> None:
        from experiments.fno_paper_darcy.fnobridge_backward_native import (
            fused_scatter_project_dx_out,
        )

        fused_scatter_project_dx_out(
            self.dx_modes_raw,
            self.full_dx_fft,
            self.shape.modes1,
            self.shape.modes2,
            self.shape.width,
        )

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata.update(
            {
                "backend": "regular_backward_mainline_fused_placement_join",
                "focused_mechanism": (
                    "direct endpoint-Hermitian low-mode dX placement plus fused C2R/skip join"
                ),
                "placement_kernels": "cudaMemsetAsync + one fused scatter/project kernel",
            }
        )
        return metadata


class RegularSeparableFrontFusedPlacementJoinBackwardBackend(
    RegularFusedPlacementJoinBackwardBackend
):
    """Regular backward with an exact low-mode-only separable cuFFT frontend.

    The baseline executes one full 2-D R2C transform of ``dpre`` even though
    the spectral weight contractions consume only the first ``modes2`` width
    frequencies.  This path reuses the existing exact vendor-library
    frontend: a batched width R2C, a compact retained-column transpose, and a
    batched height C2C.  Both transforms remain cuFFT operations; the small
    CUDA kernels only organize data between vendor primitives.

    ``frontend_layout`` is fixed for a complete candidate study.  It is not a
    per-shape winner selector.
    """

    VALID_FRONTEND_LAYOUTS = {"contig_pack", "contig_pack_tiled", "mode_major_copy"}

    def __init__(
        self,
        *args: Any,
        frontend_layout: str = "contig_pack_tiled",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if frontend_layout not in self.VALID_FRONTEND_LAYOUTS:
            raise ValueError(f"Unsupported separable backward frontend: {frontend_layout!r}.")
        self.frontend_layout = str(frontend_layout)
        self.separable_height_workspace = torch.empty(
            (
                self.shape.batch_size,
                self.shape.out_channels,
                self.shape.modes2,
                self.shape.height,
            ),
            device=self.device,
            dtype=torch.complex64,
        )

    def _spectral_backward_front(self) -> None:
        from fno_backends.autospectral.native_spectral import (
            highk_separable_rfft2_low_mode_gather_batched_out,
            highk_separable_rfft2_low_mode_gather_batched_tiled_out,
            highk_separable_rfft2_low_mode_mode_major_out,
        )

        if self.frontend_layout == "contig_pack_tiled":
            frontend = highk_separable_rfft2_low_mode_gather_batched_tiled_out
        elif self.frontend_layout == "mode_major_copy":
            frontend = highk_separable_rfft2_low_mode_mode_major_out
        else:
            frontend = highk_separable_rfft2_low_mode_gather_batched_out
        frontend(
            self.dpre,
            self.full_dpre_fft,
            self.separable_height_workspace,
            self.dy_modes_raw,
            self.shape.modes1,
            self.shape.modes2,
        )

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata.update(
            {
                "backend": "regular_backward_mainline_separable_front_fused_placement_join",
                "focused_mechanism": (
                    "low-mode-only separable cuFFT R2C/C2C frontend plus direct "
                    "endpoint placement and fused C2R/skip join"
                ),
                "separable_frontend_layout": self.frontend_layout,
                "separable_frontend_primitives": [
                    "cuFFT width R2C",
                    "retained-column organization",
                    "cuFFT height C2C",
                ],
                "fixed_path": True,
            }
        )
        return metadata


class RegularSeparableInverseBackwardBackend(VendorLibraryTrainingBackend):
    """Regular backward with an exact separable cuFFT inverse and fused join.

    Only ``modes2`` width columns contain spectral input-gradient data.  The
    inverse therefore runs cuFFT C2C along height for those retained columns,
    organizes them into a width workspace, then runs cuFFT C2R along width.
    The width C2R consumes only the real component of its DC/Nyquist inputs;
    after the height inverse this is exactly the endpoint-Hermitian projection
    required by the RFFT adjoint.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.separable_inverse_height_workspace = torch.empty(
            (
                self.shape.batch_size,
                self.shape.in_channels,
                self.shape.modes2,
                self.shape.height,
            ),
            device=self.device,
            dtype=torch.complex64,
        )
        self.separable_inverse_modes1 = (
            self.shape.modes1 + 1
            if 2 * (self.shape.modes1 + 1) <= self.shape.height
            else self.shape.modes1
        )
        self.projected_dx_modes = torch.empty(
            (
                2 * self.separable_inverse_modes1 * self.shape.modes2,
                self.shape.batch_size,
                self.shape.in_channels,
            ),
            device=self.device,
            dtype=torch.complex64,
        )

    def _separable_inverse_and_join(self) -> None:
        from fno_backends.autospectral.native_spectral import (
            highk_separable_irfft2_skip_out,
        )
        from experiments.fno_paper_darcy.fnobridge_backward_native import (
            project_packed_rfft_endpoints_out,
        )

        project_packed_rfft_endpoints_out(
            self.dx_modes_raw,
            self.projected_dx_modes,
            self.shape.modes1,
            self.separable_inverse_modes1,
            self.shape.modes2,
            self.shape.height,
            self.shape.width,
        )

        highk_separable_irfft2_skip_out(
            self.projected_dx_modes,
            self.separable_inverse_height_workspace,
            self.full_dx_fft,
            self.dx_skip,
            self.grad_input,
            self.separable_inverse_modes1,
            self.shape.modes2,
            apply_gelu=False,
            tail_epilogue_impl="flat",
        )

    def backward(self, grad_output: torch.Tensor) -> DenseFNOGradients:
        if tuple(grad_output.shape) != tuple(self.output.shape):
            raise ValueError(
                f"grad_output shape {tuple(grad_output.shape)} != output shape {tuple(self.output.shape)}."
            )
        self._tail_backward(grad_output)
        self._skip_backward()
        self._spectral_backward_front()
        self._dx_gemm()
        self._dw_gemm()
        self._separable_inverse_and_join()
        return self.gradients()

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata.update(
            {
                "backend": "regular_backward_mainline_separable_inverse",
                "focused_mechanism": (
                    "retained-column cuFFT height C2C plus cuFFT width C2R and fused skip join"
                ),
                "rfft_adjoint_endpoint_projection": (
                    "packed Hermitian projection with one-row support closure before separable inverse"
                ),
                "separable_inverse_modes1": self.separable_inverse_modes1,
                "fixed_path": True,
            }
        )
        return metadata


class RegularSeparableFFTBackwardBackend(RegularSeparableInverseBackwardBackend):
    """Regular backward using separable cuFFT paths at both spectral ends."""

    VALID_FRONTEND_LAYOUTS = {"contig_pack", "contig_pack_tiled", "mode_major_copy"}

    def __init__(
        self,
        *args: Any,
        frontend_layout: str = "contig_pack_tiled",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if frontend_layout not in self.VALID_FRONTEND_LAYOUTS:
            raise ValueError(f"Unsupported separable backward frontend: {frontend_layout!r}.")
        self.frontend_layout = str(frontend_layout)
        self.separable_front_height_workspace = torch.empty(
            (
                self.shape.batch_size,
                self.shape.out_channels,
                self.shape.modes2,
                self.shape.height,
            ),
            device=self.device,
            dtype=torch.complex64,
        )

    def _spectral_backward_front(self) -> None:
        from fno_backends.autospectral.native_spectral import (
            highk_separable_rfft2_low_mode_gather_batched_out,
            highk_separable_rfft2_low_mode_gather_batched_tiled_out,
            highk_separable_rfft2_low_mode_mode_major_out,
        )

        if self.frontend_layout == "contig_pack_tiled":
            frontend = highk_separable_rfft2_low_mode_gather_batched_tiled_out
        elif self.frontend_layout == "mode_major_copy":
            frontend = highk_separable_rfft2_low_mode_mode_major_out
        else:
            frontend = highk_separable_rfft2_low_mode_gather_batched_out
        frontend(
            self.dpre,
            self.full_dpre_fft,
            self.separable_front_height_workspace,
            self.dy_modes_raw,
            self.shape.modes1,
            self.shape.modes2,
        )

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata.update(
            {
                "backend": "regular_backward_mainline_separable_cufft_both_ends",
                "focused_mechanism": (
                    "retained-column separable cuFFT forward/inverse spectral gradients "
                    "with fused skip join"
                ),
                "separable_frontend_layout": self.frontend_layout,
            }
        )
        return metadata


class _SplitVendorSkipBackwardMixin:
    """Organize exact 1x1 skip gradients as fixed vendor operations."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.skip_weight_transposed = self.skip_weight.transpose(0, 1).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = super().forward(x)
        # Training updates happen between iterations, never between this copy
        # and its paired backward.  Keeping the transpose in forward makes the
        # backward-only path reuse saved operator state without stale weights.
        self.skip_weight_transposed.copy_(self.skip_weight.transpose(0, 1))
        return output

    def _skip_backward(self) -> None:
        if self.saved_x is None:
            raise RuntimeError("forward must run before backward.")
        from experiments.fno_paper_darcy.fnobridge_backward_native import (
            skip_convolution_backward_weight_out,
        )

        # For a stride-one 1x1 convolution, backward-input is exactly a cuDNN
        # forward convolution with the channel-transposed filter.
        torch.ops.aten.cudnn_convolution.out(
            self.dpre,
            self.skip_weight_transposed,
            [0, 0],
            [1, 1],
            [1, 1],
            1,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.allow_tf32,
            out=self.dx_skip,
        )
        skip_convolution_backward_weight_out(
            self.dpre,
            self.saved_x,
            self.skip_weight,
            self.grad_skip_weight,
        )
        torch.sum(self.dpre, dim=(0, 2, 3), out=self.grad_bias)

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata.update(
            {
                "skip_backward_organization": (
                    "cuDNN forward-as-backward-input + cuDNN weight-only + bias reduction"
                ),
                "saved_skip_weight_transpose": True,
                "fixed_path": True,
            }
        )
        return metadata


class RegularSplitSkipFusedPlacementJoinBackwardBackend(
    _SplitVendorSkipBackwardMixin,
    RegularFusedPlacementJoinBackwardBackend,
):
    """Fused placement/join path plus split vendor 1x1 skip gradients."""

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata["backend"] = "regular_backward_split_skip_fused_placement_join"
        return metadata


class RegularSplitSkipSeparableFFTBackwardBackend(
    _SplitVendorSkipBackwardMixin,
    RegularSeparableFFTBackwardBackend,
):
    """Separable cuFFT at both ends plus split vendor 1x1 skip gradients."""

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata["backend"] = "regular_backward_split_skip_separable_cufft_both_ends"
        return metadata


class _CublasSkipWeightBackwardMixin(_SplitVendorSkipBackwardMixin):
    """Use one large cuBLAS SGEMM for the exact 1x1 skip-weight gradient."""

    CUDNN_REDUCTION_GUARD_ELEMENTS = 1 << 20

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.use_cudnn_skip_weight_reduction = (
            self.shape.batch_size * self.shape.height * self.shape.width
            >= self.CUDNN_REDUCTION_GUARD_ELEMENTS
        )
        if self.use_cudnn_skip_weight_reduction:
            self.saved_x_channels_last = None
            self.dpre_channels_last = None
            self.saved_x_channel_matrix = None
            self.dpre_channel_matrix = None
            return
        self.saved_x_channels_last = torch.empty_like(
            self.output.new_empty(
                (
                    self.shape.batch_size,
                    self.shape.in_channels,
                    self.shape.height,
                    self.shape.width,
                )
            ),
            memory_format=torch.channels_last,
        )
        self.dpre_channels_last = torch.empty_like(
            self.dpre,
            memory_format=torch.channels_last,
        )
        self.saved_x_channel_matrix = self.saved_x_channels_last.permute(0, 2, 3, 1).reshape(
            -1,
            self.shape.in_channels,
        )
        self.dpre_channel_matrix = self.dpre_channels_last.permute(0, 2, 3, 1).reshape(
            -1,
            self.shape.out_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = super().forward(x)
        if self.saved_x_channels_last is not None:
            self.saved_x_channels_last.copy_(x)
        return output

    def _skip_backward(self) -> None:
        if self.saved_x is None:
            raise RuntimeError("forward must run before backward.")
        torch.ops.aten.cudnn_convolution.out(
            self.dpre,
            self.skip_weight_transposed,
            [0, 0],
            [1, 1],
            [1, 1],
            1,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.allow_tf32,
            out=self.dx_skip,
        )
        if self.use_cudnn_skip_weight_reduction:
            from experiments.fno_paper_darcy.fnobridge_backward_native import (
                skip_convolution_backward_weight_out,
            )

            skip_convolution_backward_weight_out(
                self.dpre,
                self.saved_x,
                self.skip_weight,
                self.grad_skip_weight,
            )
        else:
            assert self.dpre_channels_last is not None
            assert self.dpre_channel_matrix is not None
            assert self.saved_x_channel_matrix is not None
            self.dpre_channels_last.copy_(self.dpre)
            torch.mm(
                self.dpre_channel_matrix.transpose(0, 1),
                self.saved_x_channel_matrix,
                out=self.grad_skip_weight.view(
                    self.shape.out_channels,
                    self.shape.in_channels,
                ),
            )
        torch.sum(self.dpre, dim=(0, 2, 3), out=self.grad_bias)

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata.update(
            {
                "skip_backward_organization": (
                    "cuDNN forward-as-backward-input + saved channels-last x + "
                    "channels-last dpre organization + cuBLAS SGEMM dW + bias reduction"
                ),
                "saved_forward_state": metadata.get("saved_forward_state", [])
                + ["channels_last_input_for_skip_dW"],
                "skip_weight_gradient_fixed_policy": (
                    "cuBLAS SGEMM below the reduction guard; cuDNN weight-only at/above it"
                ),
                "skip_weight_gradient_runtime_primitive": (
                    "cuDNN weight-only"
                    if self.use_cudnn_skip_weight_reduction
                    else "cuBLAS SGEMM"
                ),
                "skip_weight_reduction_guard": {
                    "metric": "batch_size * height * width",
                    "threshold_elements": self.CUDNN_REDUCTION_GUARD_ELEMENTS,
                    "predicate": ">=",
                    "reason": "strict FP32 large-reduction numerical stability",
                },
            }
        )
        return metadata


class RegularCublasSkipWeightSeparableFFTBackwardBackend(
    _CublasSkipWeightBackwardMixin,
    RegularSeparableFFTBackwardBackend,
):
    """Fixed Regular path combining separable cuFFT and cuBLAS skip dW."""

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata["backend"] = "regular_backward_cublas_skip_dw_separable_cufft_both_ends"
        return metadata
