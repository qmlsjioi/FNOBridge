from __future__ import annotations

import math
from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None


@dataclass(frozen=True)
class DFTBasis2D:
    """Inverse low-mode synthesis basis for packed FNO spectral modes."""

    height: int
    width: int
    modes1: int
    modes2: int
    inv_h: torch.Tensor
    inv_h_real: torch.Tensor
    inv_h_imag: torch.Tensor
    inv_w_real: torch.Tensor
    inv_w_imag: torch.Tensor

    @staticmethod
    def build(height: int, width: int, modes1: int, modes2: int, device: torch.device) -> "DFTBasis2D":
        kh_indices = torch.cat(
            (
                torch.arange(modes1, device=device),
                torch.arange(height - modes1, height, device=device),
            )
        ).float()
        kw_indices = torch.arange(modes2, device=device).float()

        inv_h_coords = torch.arange(height, device=device).float().reshape(1, height)
        inv_w_coords = torch.arange(width, device=device).float().reshape(1, width)

        theta_inv_h = 2.0 * math.pi * kh_indices.reshape(-1, 1) * inv_h_coords / float(height)
        theta_inv_w = 2.0 * math.pi * kw_indices.reshape(-1, 1) * inv_w_coords / float(width)

        inv_h = torch.complex(torch.cos(theta_inv_h), torch.sin(theta_inv_h)).to(torch.cfloat)

        width_real = torch.cos(theta_inv_w)
        width_imag = -torch.sin(theta_inv_w)
        if modes2 > 1:
            width_real[1:] *= 2.0
            width_imag[1:] *= 2.0
        width_imag[0].zero_()
        return DFTBasis2D(
            height=height,
            width=width,
            modes1=modes1,
            modes2=modes2,
            inv_h=inv_h,
            inv_h_real=inv_h.real.float().contiguous(),
            inv_h_imag=inv_h.imag.float().contiguous(),
            inv_w_real=width_real.float(),
            inv_w_imag=width_imag.float(),
        )


@dataclass(frozen=True)
class PackedSpectralWeights2D:
    """Prepacked spectral weights for batched low-mode complex GEMM."""

    modes1: int
    modes2: int
    in_channels: int
    out_channels: int
    impl: str
    w_complex: torch.Tensor | None = None
    w_real: torch.Tensor | None = None
    w_imag: torch.Tensor | None = None


if triton is not None:
    _FP32_PACKED_IDFT_WIDTH_CONFIGS = [
        triton.Config({"block_n": 32, "block_w": 64}, num_warps=4),
        triton.Config({"block_n": 32, "block_w": 128}, num_warps=4),
        triton.Config({"block_n": 64, "block_w": 64}, num_warps=4),
        triton.Config({"block_n": 64, "block_w": 128}, num_warps=8),
    ]

    @triton.autotune(
        configs=_FP32_PACKED_IDFT_WIDTH_CONFIGS,
        key=["n_total", "height", "width", "kw"],
    )
    @triton.jit
    def _packed_idft_width_fused_skip_fp32_kernel(
        zr_ptr,
        zi_ptr,
        inv_w_r_ptr,
        inv_w_i_ptr,
        skip_ptr,
        out_ptr,
        n_total: tl.constexpr,
        channels: tl.constexpr,
        height: tl.constexpr,
        width: tl.constexpr,
        kw: tl.constexpr,
        norm: tl.constexpr,
        apply_gelu: tl.constexpr,
        block_n: tl.constexpr,
        block_w: tl.constexpr,
    ) -> None:
        n_offsets = tl.program_id(0) * block_n + tl.arange(0, block_n)
        w_offsets = tl.program_id(1) * block_w + tl.arange(0, block_w)
        n_mask = n_offsets < n_total
        h_idx = n_offsets % height
        c_idx = (n_offsets // height) % channels
        b_idx = n_offsets // (height * channels)

        acc = tl.zeros((block_n, block_w), dtype=tl.float32)
        for k in tl.static_range(0, kw):
            z_offset = ((b_idx * channels + c_idx) * height + h_idx) * kw + k
            zr = tl.load(zr_ptr + z_offset, mask=n_mask, other=0.0).to(tl.float32)
            zi = tl.load(zi_ptr + z_offset, mask=n_mask, other=0.0).to(tl.float32)
            br = tl.load(inv_w_r_ptr + k * width + w_offsets, mask=w_offsets < width, other=0.0).to(tl.float32)
            bi = tl.load(inv_w_i_ptr + k * width + w_offsets, mask=w_offsets < width, other=0.0).to(tl.float32)
            acc += zr[:, None] * br[None, :] + zi[:, None] * bi[None, :]

        out_offsets = ((b_idx[:, None] * channels + c_idx[:, None]) * height + h_idx[:, None]) * width + w_offsets[None, :]
        out_mask = n_mask[:, None] & (w_offsets[None, :] < width)
        x = acc * norm + tl.load(skip_ptr + out_offsets, mask=out_mask, other=0.0)
        if apply_gelu:
            x = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
        tl.store(out_ptr + out_offsets, x, mask=out_mask)

    @triton.autotune(
        configs=_FP32_PACKED_IDFT_WIDTH_CONFIGS,
        key=["n_total", "height", "width", "kw", "in_channels"],
    )
    @triton.jit
    def _packed_idft_width_fused_skip_conv_fp32_kernel(
        zr_ptr,
        zi_ptr,
        inv_w_r_ptr,
        inv_w_i_ptr,
        x_ptr,
        skip_w_ptr,
        skip_b_ptr,
        out_ptr,
        n_total: tl.constexpr,
        out_channels: tl.constexpr,
        in_channels: tl.constexpr,
        height: tl.constexpr,
        width: tl.constexpr,
        kw: tl.constexpr,
        norm: tl.constexpr,
        apply_gelu: tl.constexpr,
        has_bias: tl.constexpr,
        block_n: tl.constexpr,
        block_w: tl.constexpr,
    ) -> None:
        n_offsets = tl.program_id(0) * block_n + tl.arange(0, block_n)
        w_offsets = tl.program_id(1) * block_w + tl.arange(0, block_w)
        n_mask = n_offsets < n_total
        h_idx = n_offsets % height
        oc_idx = (n_offsets // height) % out_channels
        b_idx = n_offsets // (height * out_channels)

        acc = tl.zeros((block_n, block_w), dtype=tl.float32)
        for k in tl.static_range(0, kw):
            z_offset = ((b_idx * out_channels + oc_idx) * height + h_idx) * kw + k
            zr = tl.load(zr_ptr + z_offset, mask=n_mask, other=0.0).to(tl.float32)
            zi = tl.load(zi_ptr + z_offset, mask=n_mask, other=0.0).to(tl.float32)
            br = tl.load(inv_w_r_ptr + k * width + w_offsets, mask=w_offsets < width, other=0.0).to(tl.float32)
            bi = tl.load(inv_w_i_ptr + k * width + w_offsets, mask=w_offsets < width, other=0.0).to(tl.float32)
            acc += zr[:, None] * br[None, :] + zi[:, None] * bi[None, :]

        acc *= norm
        if has_bias:
            bias = tl.load(skip_b_ptr + oc_idx, mask=n_mask, other=0.0).to(tl.float32)
            acc += bias[:, None]

        out_mask = n_mask[:, None] & (w_offsets[None, :] < width)
        for ic in tl.static_range(0, in_channels):
            x_offset = ((b_idx[:, None] * in_channels + ic) * height + h_idx[:, None]) * width + w_offsets[None, :]
            x_vals = tl.load(x_ptr + x_offset, mask=out_mask, other=0.0).to(tl.float32)
            w_vals = tl.load(skip_w_ptr + oc_idx * in_channels + ic, mask=n_mask, other=0.0).to(tl.float32)
            acc += x_vals * w_vals[:, None]

        if apply_gelu:
            acc = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865476))

        out_offsets = ((b_idx[:, None] * out_channels + oc_idx[:, None]) * height + h_idx[:, None]) * width + w_offsets[None, :]
        tl.store(out_ptr + out_offsets, acc, mask=out_mask)

    _FP32_PACKED_DIRECT_IDFT_SKIP_CONV_CONFIGS = [
        triton.Config({"block_n": 8, "block_w": 64}, num_warps=4),
        triton.Config({"block_n": 8, "block_w": 128}, num_warps=4),
        triton.Config({"block_n": 16, "block_w": 64}, num_warps=4),
        triton.Config({"block_n": 16, "block_w": 128}, num_warps=8),
    ]

    @triton.autotune(
        configs=_FP32_PACKED_DIRECT_IDFT_SKIP_CONV_CONFIGS,
        key=["n_total", "height", "width", "kh", "kw", "in_channels"],
    )
    @triton.jit
    def _packed_direct_idft_fused_skip_conv_fp32_kernel(
        yr_ptr,
        yi_ptr,
        inv_h_r_ptr,
        inv_h_i_ptr,
        inv_w_r_ptr,
        inv_w_i_ptr,
        x_ptr,
        skip_w_ptr,
        skip_b_ptr,
        out_ptr,
        n_total: tl.constexpr,
        out_channels: tl.constexpr,
        in_channels: tl.constexpr,
        height: tl.constexpr,
        width: tl.constexpr,
        kh: tl.constexpr,
        kw: tl.constexpr,
        norm: tl.constexpr,
        apply_gelu: tl.constexpr,
        has_bias: tl.constexpr,
        block_n: tl.constexpr,
        block_w: tl.constexpr,
    ) -> None:
        n_offsets = tl.program_id(0) * block_n + tl.arange(0, block_n)
        w_offsets = tl.program_id(1) * block_w + tl.arange(0, block_w)
        n_mask = n_offsets < n_total
        h_idx = n_offsets % height
        oc_idx = (n_offsets // height) % out_channels
        b_idx = n_offsets // (height * out_channels)

        acc = tl.zeros((block_n, block_w), dtype=tl.float32)
        for hk in tl.static_range(0, kh):
            hr = tl.load(inv_h_r_ptr + hk * height + h_idx, mask=n_mask, other=0.0).to(tl.float32)
            hi = tl.load(inv_h_i_ptr + hk * height + h_idx, mask=n_mask, other=0.0).to(tl.float32)
            for wk in tl.static_range(0, kw):
                y_offset = ((b_idx * out_channels + oc_idx) * kh + hk) * kw + wk
                yr = tl.load(yr_ptr + y_offset, mask=n_mask, other=0.0).to(tl.float32)
                yi = tl.load(yi_ptr + y_offset, mask=n_mask, other=0.0).to(tl.float32)
                zr = yr * hr - yi * hi
                zi = yr * hi + yi * hr
                wr = tl.load(inv_w_r_ptr + wk * width + w_offsets, mask=w_offsets < width, other=0.0).to(tl.float32)
                wi = tl.load(inv_w_i_ptr + wk * width + w_offsets, mask=w_offsets < width, other=0.0).to(tl.float32)
                acc += zr[:, None] * wr[None, :] + zi[:, None] * wi[None, :]

        acc *= norm
        if has_bias:
            bias = tl.load(skip_b_ptr + oc_idx, mask=n_mask, other=0.0).to(tl.float32)
            acc += bias[:, None]

        out_mask = n_mask[:, None] & (w_offsets[None, :] < width)
        for ic in tl.static_range(0, in_channels):
            x_offset = ((b_idx[:, None] * in_channels + ic) * height + h_idx[:, None]) * width + w_offsets[None, :]
            x_vals = tl.load(x_ptr + x_offset, mask=out_mask, other=0.0).to(tl.float32)
            w_vals = tl.load(skip_w_ptr + oc_idx * in_channels + ic, mask=n_mask, other=0.0).to(tl.float32)
            acc += x_vals * w_vals[:, None]

        if apply_gelu:
            acc = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865476))

        out_offsets = ((b_idx[:, None] * out_channels + oc_idx[:, None]) * height + h_idx[:, None]) * width + w_offsets[None, :]
        tl.store(out_ptr + out_offsets, acc, mask=out_mask)

    @triton.jit
    def _packed_direct_idft_fused_skip_conv_fp32_fixed_kernel(
        yr_ptr,
        yi_ptr,
        inv_h_r_ptr,
        inv_h_i_ptr,
        inv_w_r_ptr,
        inv_w_i_ptr,
        x_ptr,
        skip_w_ptr,
        skip_b_ptr,
        out_ptr,
        n_total: tl.constexpr,
        out_channels: tl.constexpr,
        in_channels: tl.constexpr,
        height: tl.constexpr,
        width: tl.constexpr,
        kh: tl.constexpr,
        kw: tl.constexpr,
        norm: tl.constexpr,
        apply_gelu: tl.constexpr,
        has_bias: tl.constexpr,
        block_n: tl.constexpr,
        block_w: tl.constexpr,
    ) -> None:
        n_offsets = tl.program_id(0) * block_n + tl.arange(0, block_n)
        w_offsets = tl.program_id(1) * block_w + tl.arange(0, block_w)
        n_mask = n_offsets < n_total
        h_idx = n_offsets % height
        oc_idx = (n_offsets // height) % out_channels
        b_idx = n_offsets // (height * out_channels)

        acc = tl.zeros((block_n, block_w), dtype=tl.float32)
        for hk in tl.static_range(0, kh):
            hr = tl.load(inv_h_r_ptr + hk * height + h_idx, mask=n_mask, other=0.0).to(tl.float32)
            hi = tl.load(inv_h_i_ptr + hk * height + h_idx, mask=n_mask, other=0.0).to(tl.float32)
            for wk in tl.static_range(0, kw):
                y_offset = ((b_idx * out_channels + oc_idx) * kh + hk) * kw + wk
                yr = tl.load(yr_ptr + y_offset, mask=n_mask, other=0.0).to(tl.float32)
                yi = tl.load(yi_ptr + y_offset, mask=n_mask, other=0.0).to(tl.float32)
                zr = yr * hr - yi * hi
                zi = yr * hi + yi * hr
                wr = tl.load(inv_w_r_ptr + wk * width + w_offsets, mask=w_offsets < width, other=0.0).to(tl.float32)
                wi = tl.load(inv_w_i_ptr + wk * width + w_offsets, mask=w_offsets < width, other=0.0).to(tl.float32)
                acc += zr[:, None] * wr[None, :] + zi[:, None] * wi[None, :]

        acc *= norm
        if has_bias:
            bias = tl.load(skip_b_ptr + oc_idx, mask=n_mask, other=0.0).to(tl.float32)
            acc += bias[:, None]

        out_mask = n_mask[:, None] & (w_offsets[None, :] < width)
        for ic in tl.static_range(0, in_channels):
            x_offset = ((b_idx[:, None] * in_channels + ic) * height + h_idx[:, None]) * width + w_offsets[None, :]
            x_vals = tl.load(x_ptr + x_offset, mask=out_mask, other=0.0).to(tl.float32)
            w_vals = tl.load(skip_w_ptr + oc_idx * in_channels + ic, mask=n_mask, other=0.0).to(tl.float32)
            acc += x_vals * w_vals[:, None]

        if apply_gelu:
            acc = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865476))

        out_offsets = ((b_idx[:, None] * out_channels + oc_idx[:, None]) * height + h_idx[:, None]) * width + w_offsets[None, :]
        tl.store(out_ptr + out_offsets, acc, mask=out_mask)


def pack_low_modes_from_rfft2(x_ft: torch.Tensor, modes1: int, modes2: int) -> torch.Tensor:
    return torch.cat(
        (
            x_ft[:, :, :modes1, :modes2],
            x_ft[:, :, -modes1:, :modes2],
        ),
        dim=2,
    ).contiguous()


def low_modes_from_torch_fft(x: torch.Tensor, modes1: int, modes2: int) -> torch.Tensor:
    return pack_low_modes_from_rfft2(torch.fft.rfft2(x), modes1, modes2)


def _pack_spectral_inputs_batched(x_modes: torch.Tensor, modes1: int) -> torch.Tensor:
    batch, channels, packed_modes_h, modes2 = x_modes.shape
    if packed_modes_h != 2 * modes1:
        raise ValueError(f"Expected packed low modes height {2 * modes1}, got {packed_modes_h}.")
    return (
        x_modes.reshape(batch, channels, 2, modes1, modes2)
        .permute(2, 3, 4, 0, 1)
        .reshape(2 * modes1 * modes2, batch, channels)
        .contiguous()
    )


def packed_modes_to_batched(x_modes: torch.Tensor, modes1: int | None = None) -> torch.Tensor:
    packed_modes1 = int(x_modes.shape[2] // 2) if modes1 is None else int(modes1)
    return _pack_spectral_inputs_batched(x_modes, packed_modes1)


def _unpack_spectral_outputs_batched(y_batched: torch.Tensor, batch: int, out_channels: int, modes1: int, modes2: int) -> torch.Tensor:
    return (
        y_batched.reshape(2, modes1, modes2, batch, out_channels)
        .permute(3, 4, 0, 1, 2)
        .reshape(batch, out_channels, 2 * modes1, modes2)
        .contiguous()
    )


def pack_low_modes_from_rfft2_batched(x_ft: torch.Tensor, modes1: int, modes2: int) -> torch.Tensor:
    x1 = x_ft[:, :, :modes1, :modes2]
    x2 = x_ft[:, :, -modes1:, :modes2]
    return (
        torch.stack((x1, x2), dim=2)
        .permute(2, 3, 4, 0, 1)
        .reshape(2 * modes1 * modes2, x_ft.shape[0], x_ft.shape[1])
        .contiguous()
    )


def pack_spectral_weights(
    weights1: torch.Tensor,
    weights2: torch.Tensor,
    impl: str = "bmm_real",
) -> PackedSpectralWeights2D:
    if impl not in {"bmm_complex", "bmm_real"}:
        raise ValueError(f"Unsupported packed spectral weight impl: {impl}")
    if weights1.shape != weights2.shape:
        raise ValueError(f"weights1/weights2 shape mismatch: {tuple(weights1.shape)} vs {tuple(weights2.shape)}")

    in_channels, out_channels, modes1, modes2 = map(int, weights1.shape)
    w_packed = (
        torch.stack((weights1, weights2), dim=0)
        .permute(0, 3, 4, 1, 2)
        .reshape(2 * modes1 * modes2, in_channels, out_channels)
        .contiguous()
    )
    if impl == "bmm_complex":
        return PackedSpectralWeights2D(
            modes1=modes1,
            modes2=modes2,
            in_channels=in_channels,
            out_channels=out_channels,
            impl=impl,
            w_complex=w_packed,
        )
    return PackedSpectralWeights2D(
        modes1=modes1,
        modes2=modes2,
        in_channels=in_channels,
        out_channels=out_channels,
        impl=impl,
        w_real=w_packed.real.contiguous(),
        w_imag=w_packed.imag.contiguous(),
    )


def packed_spectral_mul(
    x_modes: torch.Tensor,
    weights1: torch.Tensor,
    weights2: torch.Tensor,
    *,
    impl: str = "einsum",
    packed_weights: PackedSpectralWeights2D | None = None,
) -> torch.Tensor:
    modes1 = int(weights1.shape[2])
    modes2 = int(weights1.shape[3])
    if impl == "einsum":
        x1 = x_modes[:, :, :modes1, :]
        x2 = x_modes[:, :, modes1:, :]
        y1 = torch.einsum("bixy,ioxy->boxy", x1, weights1)
        y2 = torch.einsum("bixy,ioxy->boxy", x2, weights2)
        return torch.cat((y1, y2), dim=2)

    if packed_weights is None:
        packed_weights = pack_spectral_weights(weights1, weights2, impl=impl)
    elif packed_weights.impl != impl:
        raise ValueError(f"Packed weights impl mismatch: expected {impl}, got {packed_weights.impl}")

    x_batched = x_modes if x_modes.ndim == 3 else _pack_spectral_inputs_batched(x_modes, modes1)
    batch = int(x_modes.shape[1]) if x_modes.ndim == 3 else int(x_modes.shape[0])
    out_channels = int(weights1.shape[1])

    if impl == "bmm_complex":
        if packed_weights.w_complex is None:
            raise ValueError("Packed complex weights are missing.")
        y_batched = torch.bmm(x_batched, packed_weights.w_complex)
        if x_modes.ndim == 3:
            return y_batched
        return _unpack_spectral_outputs_batched(y_batched, batch, out_channels, modes1, modes2)

    if impl == "bmm_real":
        if packed_weights.w_real is None or packed_weights.w_imag is None:
            raise ValueError("Packed real/imag weights are missing.")
        xr = x_batched.real.contiguous()
        xi = x_batched.imag.contiguous()
        yr = torch.bmm(xr, packed_weights.w_real) - torch.bmm(xi, packed_weights.w_imag)
        yi = torch.bmm(xr, packed_weights.w_imag) + torch.bmm(xi, packed_weights.w_real)
        y_batched = torch.complex(yr, yi)
        return _unpack_spectral_outputs_batched(y_batched, batch, out_channels, modes1, modes2)

    raise ValueError(f"Unsupported spectral multiply impl: {impl}")


def inverse_from_packed_modes_height(y_modes: torch.Tensor, basis: DFTBasis2D) -> torch.Tensor:
    batch, channels, kh, kw = y_modes.shape
    z = torch.matmul(
        y_modes.permute(0, 1, 3, 2).reshape(batch * channels * kw, kh),
        basis.inv_h,
    )
    return z.reshape(batch, channels, kw, basis.height).permute(0, 1, 3, 2).contiguous()


def inverse_from_batched_modes_height(y_batched: torch.Tensor, basis: DFTBasis2D) -> torch.Tensor:
    expected_batches = 2 * basis.modes1 * basis.modes2
    if y_batched.ndim != 3 or int(y_batched.shape[0]) != expected_batches:
        raise ValueError(
            f"Expected batched modes shape [{expected_batches}, batch, channels], got {tuple(y_batched.shape)}."
        )
    _n_batches, batch, channels = y_batched.shape
    rows = (
        y_batched.reshape(2, basis.modes1, basis.modes2, batch, channels)
        .permute(3, 4, 2, 0, 1)
        .reshape(batch * channels * basis.modes2, 2 * basis.modes1)
    )
    z = torch.matmul(rows, basis.inv_h)
    return z.reshape(batch, channels, basis.modes2, basis.height).permute(0, 1, 3, 2).contiguous()


def inverse_from_packed_modes_width(z: torch.Tensor, basis: DFTBasis2D) -> torch.Tensor:
    batch, channels, height, kw = z.shape
    out = torch.matmul(z.real.reshape(batch * channels * basis.height, kw), basis.inv_w_real)
    out = out + torch.matmul(z.imag.reshape(batch * channels * basis.height, kw), basis.inv_w_imag)
    return out.reshape(batch, channels, basis.height, basis.width) / float(basis.height * basis.width)


def inverse_from_packed_modes_width_fused_skip(
    z: torch.Tensor,
    basis: DFTBasis2D,
    skip_out: torch.Tensor,
    apply_gelu: bool,
) -> torch.Tensor:
    if (
        triton is None
        or not z.is_cuda
        or z.dtype != torch.cfloat
        or skip_out.dtype != torch.float32
        or not skip_out.is_cuda
    ):
        out = inverse_from_packed_modes_width(z, basis) + skip_out
        return torch.nn.functional.gelu(out) if apply_gelu else out

    batch, channels, height, kw = z.shape
    if height != basis.height or kw != basis.modes2:
        out = inverse_from_packed_modes_width(z, basis) + skip_out
        return torch.nn.functional.gelu(out) if apply_gelu else out

    zr = z.real.contiguous()
    zi = z.imag.contiguous()
    skip = skip_out.contiguous()
    out = torch.empty_like(skip)
    n_total = batch * channels * height
    grid = lambda meta: (triton.cdiv(n_total, meta["block_n"]), triton.cdiv(basis.width, meta["block_w"]))
    _packed_idft_width_fused_skip_fp32_kernel[grid](
        zr,
        zi,
        basis.inv_w_real.contiguous(),
        basis.inv_w_imag.contiguous(),
        skip,
        out,
        n_total=n_total,
        channels=channels,
        height=height,
        width=basis.width,
        kw=kw,
        norm=1.0 / float(basis.height * basis.width),
        apply_gelu=apply_gelu,
    )
    return out


def inverse_from_packed_modes_width_fused_skip_conv(
    z: torch.Tensor,
    basis: DFTBasis2D,
    x: torch.Tensor,
    skip_weight: torch.Tensor,
    skip_bias: torch.Tensor | None,
    apply_gelu: bool,
) -> torch.Tensor:
    skip_weight_2d = skip_weight.reshape(skip_weight.shape[0], skip_weight.shape[1]).contiguous()
    skip_bias_1d = None if skip_bias is None else skip_bias.reshape(-1).contiguous()
    if (
        triton is None
        or not z.is_cuda
        or z.dtype != torch.cfloat
        or not x.is_cuda
        or x.dtype != torch.float32
        or skip_weight_2d.dtype != torch.float32
        or (skip_bias_1d is not None and skip_bias_1d.dtype != torch.float32)
    ):
        out = inverse_from_packed_modes_width(z, basis)
        skip_out = torch.nn.functional.conv2d(x, skip_weight_2d.unsqueeze(-1).unsqueeze(-1), skip_bias_1d)
        out = out + skip_out
        return torch.nn.functional.gelu(out) if apply_gelu else out

    batch, out_channels, height, kw = z.shape
    if (
        height != basis.height
        or kw != basis.modes2
        or int(x.shape[0]) != batch
        or int(x.shape[2]) != height
        or int(x.shape[3]) != basis.width
        or int(skip_weight_2d.shape[0]) != out_channels
    ):
        out = inverse_from_packed_modes_width(z, basis)
        skip_out = torch.nn.functional.conv2d(x, skip_weight_2d.unsqueeze(-1).unsqueeze(-1), skip_bias_1d)
        out = out + skip_out
        return torch.nn.functional.gelu(out) if apply_gelu else out

    zr = z.real.contiguous()
    zi = z.imag.contiguous()
    x_in = x.contiguous()
    out = torch.empty((batch, out_channels, height, basis.width), device=x.device, dtype=torch.float32)
    n_total = batch * out_channels * height
    grid = lambda meta: (triton.cdiv(n_total, meta["block_n"]), triton.cdiv(basis.width, meta["block_w"]))
    bias = torch.empty(1, device=x.device, dtype=torch.float32) if skip_bias_1d is None else skip_bias_1d
    _packed_idft_width_fused_skip_conv_fp32_kernel[grid](
        zr,
        zi,
        basis.inv_w_real.contiguous(),
        basis.inv_w_imag.contiguous(),
        x_in,
        skip_weight_2d,
        bias,
        out,
        n_total=n_total,
        out_channels=out_channels,
        in_channels=int(x.shape[1]),
        height=height,
        width=basis.width,
        kw=kw,
        norm=1.0 / float(basis.height * basis.width),
        apply_gelu=apply_gelu,
        has_bias=skip_bias_1d is not None,
    )
    return out


def inverse_from_packed_modes_fused_skip_conv(
    y_modes: torch.Tensor,
    basis: DFTBasis2D,
    x: torch.Tensor,
    skip_weight: torch.Tensor,
    skip_bias: torch.Tensor | None,
    apply_gelu: bool,
) -> torch.Tensor:
    if y_modes.ndim == 3:
        expected_batches = 2 * basis.modes1 * basis.modes2
        if int(y_modes.shape[0]) != expected_batches:
            raise ValueError(
                f"Expected batched modes shape [{expected_batches}, batch, channels], got {tuple(y_modes.shape)}."
            )
        _packed_batches, batch, out_channels = y_modes.shape
        y_modes = (
            y_modes.reshape(2, basis.modes1, basis.modes2, batch, out_channels)
            .permute(3, 4, 0, 1, 2)
            .reshape(batch, out_channels, 2 * basis.modes1, basis.modes2)
            .contiguous()
        )

    skip_weight_2d = skip_weight.reshape(skip_weight.shape[0], skip_weight.shape[1]).contiguous()
    skip_bias_1d = None if skip_bias is None else skip_bias.reshape(-1).contiguous()
    if (
        triton is None
        or not y_modes.is_cuda
        or y_modes.dtype != torch.cfloat
        or not x.is_cuda
        or x.dtype != torch.float32
        or skip_weight_2d.dtype != torch.float32
        or (skip_bias_1d is not None and skip_bias_1d.dtype != torch.float32)
    ):
        z = inverse_from_packed_modes_height(y_modes, basis)
        return inverse_from_packed_modes_width_fused_skip_conv(z, basis, x, skip_weight_2d, skip_bias_1d, apply_gelu)

    batch, out_channels, kh, kw = y_modes.shape
    if (
        kh != 2 * basis.modes1
        or kw != basis.modes2
        or int(x.shape[0]) != batch
        or int(x.shape[2]) != basis.height
        or int(x.shape[3]) != basis.width
        or int(skip_weight_2d.shape[0]) != out_channels
    ):
        z = inverse_from_packed_modes_height(y_modes, basis)
        return inverse_from_packed_modes_width_fused_skip_conv(z, basis, x, skip_weight_2d, skip_bias_1d, apply_gelu)

    yr = y_modes.real.contiguous()
    yi = y_modes.imag.contiguous()
    x_in = x.contiguous()
    out = torch.empty((batch, out_channels, basis.height, basis.width), device=x.device, dtype=torch.float32)
    n_total = batch * out_channels * basis.height
    grid = lambda meta: (triton.cdiv(n_total, meta["block_n"]), triton.cdiv(basis.width, meta["block_w"]))
    bias = torch.empty(1, device=x.device, dtype=torch.float32) if skip_bias_1d is None else skip_bias_1d
    _packed_direct_idft_fused_skip_conv_fp32_kernel[grid](
        yr,
        yi,
        basis.inv_h_real.contiguous(),
        basis.inv_h_imag.contiguous(),
        basis.inv_w_real.contiguous(),
        basis.inv_w_imag.contiguous(),
        x_in,
        skip_weight_2d,
        bias,
        out,
        n_total=n_total,
        out_channels=out_channels,
        in_channels=int(x.shape[1]),
        height=basis.height,
        width=basis.width,
        kh=kh,
        kw=kw,
        norm=1.0 / float(basis.height * basis.width),
        apply_gelu=apply_gelu,
        has_bias=skip_bias_1d is not None,
    )
    return out


def inverse_from_packed_modes_fused_skip_conv_fixed(
    y_modes: torch.Tensor,
    basis: DFTBasis2D,
    x: torch.Tensor,
    skip_weight: torch.Tensor,
    skip_bias: torch.Tensor | None,
    apply_gelu: bool,
    *,
    block_n: int = 8,
    block_w: int = 64,
    num_warps: int = 4,
) -> torch.Tensor:
    if y_modes.ndim == 3:
        expected_batches = 2 * basis.modes1 * basis.modes2
        if int(y_modes.shape[0]) != expected_batches:
            raise ValueError(
                f"Expected batched modes shape [{expected_batches}, batch, channels], got {tuple(y_modes.shape)}."
            )
        _packed_batches, batch, out_channels = y_modes.shape
        y_modes = (
            y_modes.reshape(2, basis.modes1, basis.modes2, batch, out_channels)
            .permute(3, 4, 0, 1, 2)
            .reshape(batch, out_channels, 2 * basis.modes1, basis.modes2)
            .contiguous()
        )

    skip_weight_2d = skip_weight.reshape(skip_weight.shape[0], skip_weight.shape[1]).contiguous()
    skip_bias_1d = None if skip_bias is None else skip_bias.reshape(-1).contiguous()
    if (
        triton is None
        or not y_modes.is_cuda
        or y_modes.dtype != torch.cfloat
        or not x.is_cuda
        or x.dtype != torch.float32
        or skip_weight_2d.dtype != torch.float32
        or (skip_bias_1d is not None and skip_bias_1d.dtype != torch.float32)
    ):
        return inverse_from_packed_modes_fused_skip_conv(y_modes, basis, x, skip_weight_2d, skip_bias_1d, apply_gelu)

    batch, out_channels, kh, kw = y_modes.shape
    if (
        kh != 2 * basis.modes1
        or kw != basis.modes2
        or int(x.shape[0]) != batch
        or int(x.shape[2]) != basis.height
        or int(x.shape[3]) != basis.width
        or int(skip_weight_2d.shape[0]) != out_channels
    ):
        return inverse_from_packed_modes_fused_skip_conv(y_modes, basis, x, skip_weight_2d, skip_bias_1d, apply_gelu)

    yr = y_modes.real.contiguous()
    yi = y_modes.imag.contiguous()
    x_in = x.contiguous()
    out = torch.empty((batch, out_channels, basis.height, basis.width), device=x.device, dtype=torch.float32)
    n_total = batch * out_channels * basis.height
    grid = lambda meta: (triton.cdiv(n_total, meta["block_n"]), triton.cdiv(basis.width, meta["block_w"]))
    bias = torch.empty(1, device=x.device, dtype=torch.float32) if skip_bias_1d is None else skip_bias_1d
    _packed_direct_idft_fused_skip_conv_fp32_fixed_kernel[grid](
        yr,
        yi,
        basis.inv_h_real.contiguous(),
        basis.inv_h_imag.contiguous(),
        basis.inv_w_real.contiguous(),
        basis.inv_w_imag.contiguous(),
        x_in,
        skip_weight_2d,
        bias,
        out,
        n_total=n_total,
        out_channels=out_channels,
        in_channels=int(x.shape[1]),
        height=basis.height,
        width=basis.width,
        kh=kh,
        kw=kw,
        norm=1.0 / float(basis.height * basis.width),
        apply_gelu=apply_gelu,
        has_bias=skip_bias_1d is not None,
        block_n=block_n,
        block_w=block_w,
        num_warps=num_warps,
    )
    return out


def inverse_from_packed_modes(y_modes: torch.Tensor, basis: DFTBasis2D) -> torch.Tensor:
    z = inverse_from_packed_modes_height(y_modes, basis)
    return inverse_from_packed_modes_width(z, basis)


def packed_modes_to_full_spectrum(
    y_modes: torch.Tensor,
    basis: DFTBasis2D,
    full_scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    if y_modes.ndim == 3:
        expected_batches = 2 * basis.modes1 * basis.modes2
        if int(y_modes.shape[0]) != expected_batches:
            raise ValueError(
                f"Expected batched modes shape [{expected_batches}, batch, channels], got {tuple(y_modes.shape)}."
            )
        _packed_batches, batch, out_channels = y_modes.shape
        y_modes = (
            y_modes.reshape(2, basis.modes1, basis.modes2, batch, out_channels)
            .permute(3, 4, 0, 1, 2)
            .reshape(batch, out_channels, 2 * basis.modes1, basis.modes2)
            .contiguous()
        )

    batch, channels, packed_h, kw = y_modes.shape
    if packed_h != 2 * basis.modes1 or kw != basis.modes2:
        raise ValueError(
            f"Expected packed low modes shape [B, C, {2 * basis.modes1}, {basis.modes2}], got {tuple(y_modes.shape)}."
        )

    width_half = basis.width // 2 + 1
    if full_scratch is None:
        full = torch.zeros(
            batch,
            channels,
            basis.height,
            width_half,
            device=y_modes.device,
            dtype=torch.cfloat,
        )
    else:
        if tuple(full_scratch.shape) != (batch, channels, basis.height, width_half):
            raise ValueError(
                "full_scratch shape mismatch: "
                f"expected {(batch, channels, basis.height, width_half)}, got {tuple(full_scratch.shape)}."
            )
        if full_scratch.dtype != torch.cfloat:
            raise ValueError(f"Expected full_scratch dtype torch.cfloat, got {full_scratch.dtype}.")
        full = full_scratch
        full.zero_()

    full[:, :, : basis.modes1, : basis.modes2].copy_(y_modes[:, :, : basis.modes1, :])
    full[:, :, -basis.modes1 :, : basis.modes2].copy_(y_modes[:, :, basis.modes1 :, :])
    return full


def inverse_from_packed_modes_irfft2(
    y_modes: torch.Tensor,
    basis: DFTBasis2D,
    full_scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    full = packed_modes_to_full_spectrum(y_modes, basis, full_scratch=full_scratch)
    return torch.fft.irfft2(full, s=(basis.height, basis.width))
