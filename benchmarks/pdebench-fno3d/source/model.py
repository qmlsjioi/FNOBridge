"""Equivalent differentiable spectral paths for the pinned PDEBench FNO3d."""

import copy
import math
import sys
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upstream"))
from fno import FNO3d


# Internal mode order (positive/positive, positive/negative, negative/positive,
# negative/negative). PDEBench's second and third tensors use the reverse order.
QUADRANTS = ("weights1", "weights3", "weights2", "weights4")


@lru_cache(maxsize=32)
def geometry(spatial, modes, device):
    d, h, w = spatial
    kd, kh, kw = modes
    if 2 * kd > d or 2 * kh > h or kw > w // 2 + 1:
        raise ValueError("retained frequency quadrants must be disjoint")
    ds = torch.cat((torch.arange(kd, device=device), torch.arange(d - kd, d, device=device)))
    hs = torch.cat((torch.arange(kh, device=device), torch.arange(h - kh, h, device=device)))
    ws = torch.arange(kw, device=device)
    coord = torch.meshgrid(ds, hs, ws, indexing="ij")
    def internal_order(a):
        return a.reshape(2, kd, 2, kh, kw).permute(0, 2, 1, 3, 4).reshape(-1)
    ix, iy, iz = (internal_order(a) for a in coord)
    full = (ix * h + iy) * (w // 2 + 1) + iz
    endpoint = (iz == 0) | ((w % 2 == 0) & (iz == w // 2))
    multiplicity = torch.where(endpoint, 1., 2.).reshape(-1, 1, 1)
    return full, (multiplicity / math.prod(spatial)), multiplicity.reciprocal()


@lru_cache(maxsize=32)
def plans(spatial, modes, batch, channels, device):
    from ops import FFT
    d, h, w = spatial
    kw = modes[-1]
    return (FFT((w,), batch * channels * d * h, FFT.R2C),
            FFT((d, h), batch * channels * kw, FFT.C2C),
            FFT((w,), batch * channels * d * h, FFT.C2R))


def transfer_width(wide, narrow, gather):
    import triton
    from ops import _transpose_width
    b, c, d, h, wf = wide.shape
    kw = narrow.size(2)
    grid = (triton.cdiv(d * h, 32), triton.cdiv(kw if gather else wf, 16), b * c)
    _transpose_width[grid](wide.view(torch.int64), narrow.view(torch.int64),
                           d * h, wf, kw, gather, 32, 16, num_warps=4)


def selected_fft(x, spatial, modes):
    import triton
    from ops import _copy_dh
    b, c, d, h, w = x.shape
    kd, kh, kw = modes
    fwd, dh, _ = plans(spatial, modes, b, c, x.device)
    wide = x.new_empty((b, c, d, h, w // 2 + 1), dtype=torch.complex64)
    narrow = wide.new_empty((b, c, kw, d, h))
    packed = wide.new_empty((4 * kd * kh * kw, b, c))
    fwd.run(x.contiguous(), wide)
    transfer_width(wide, narrow, True)
    dh.run(narrow, narrow)
    grid = (triton.cdiv(len(packed), 16), triton.cdiv(c, 16), b)
    _copy_dh[grid](narrow.view(torch.int64), packed.view(torch.int64),
                   b, c, d, h, kd, kh, kw, True, 16, 16)
    return packed


def selected_ifft(packed, spatial, modes):
    import triton
    from ops import _narrow_scatter
    _, b, c = packed.shape
    d, h, w = spatial
    kd, kh, kw = modes
    _, dh, inv = plans(spatial, modes, b, c, packed.device)
    narrow = packed.new_empty((b, c, kw, d, h))
    wide = packed.new_empty((b, c, d, h, w // 2 + 1))
    output = packed.new_empty((b, c, d, h, w), dtype=torch.float32)
    grid = (triton.cdiv(kw * d * h, 32), triton.cdiv(c, 8), b)
    p = packed.resolve_conj().contiguous()
    _narrow_scatter[grid](narrow.view(torch.int64), p.view(torch.int64),
                          b, c, d, h, kd, kh, kw, 32, 8)
    dh.run(narrow, narrow, True)
    transfer_width(wide, narrow, False)
    inv.run(wide, output)
    return output  # unnormalized cuFFT


class Analysis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, spatial, modes):
        ctx.spatial, ctx.modes = spatial, modes
        return selected_fft(x, spatial, modes)

    @staticmethod
    def backward(ctx, derivative):
        _, _, inverse_multiplicity = geometry(ctx.spatial, ctx.modes, derivative.device)
        return selected_ifft(derivative * inverse_multiplicity, ctx.spatial, ctx.modes), None, None


class Synthesis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, spatial, modes):
        ctx.spatial, ctx.modes = spatial, modes
        return selected_ifft(z / math.prod(spatial), spatial, modes)

    @staticmethod
    def backward(ctx, derivative):
        _, normalized_multiplicity, _ = geometry(ctx.spatial, ctx.modes, derivative.device)
        return selected_fft(derivative, ctx.spatial, ctx.modes) * normalized_multiplicity, None, None


class Spectrum(nn.Module):
    def __init__(self, source, schedule):
        super().__init__()
        self.schedule = schedule
        self.modes = (source.modes1, source.modes2, source.modes3)
        quadrants = torch.stack([getattr(source, n).detach() for n in QUADRANTS])
        self.weight = nn.Parameter(quadrants.permute(0, 3, 4, 5, 1, 2).reshape(
            -1, source.in_channels, source.out_channels).contiguous())

    def forward(self, x):
        b, c, *dims = x.shape
        spatial = tuple(dims)
        if self.schedule == "bridge":
            selected = Analysis.apply(x, spatial, self.modes)
            return Synthesis.apply(torch.bmm(selected, self.weight), spatial, self.modes)
        idx, _, _ = geometry(spatial, self.modes, x.device)
        spec = torch.fft.rfftn(x, dim=(-3, -2, -1))
        selected = spec.reshape(b, c, -1).index_select(-1, idx).permute(2, 0, 1).contiguous()
        mix = torch.bmm(selected, self.weight).permute(1, 2, 0)
        full = spec.new_zeros((b, mix.size(1), math.prod(spec.shape[-3:])))
        full.index_copy_(-1, idx, mix)
        return torch.fft.irfftn(full.reshape(b, mix.size(1), *spec.shape[-3:]), s=spatial)


class Pointwise(nn.Conv3d):
    """The existing 3-D policy uses one spatial GEMM at batch one."""
    def forward(self, x):
        if x.size(0) != 1:
            return super().forward(x)
        result = torch.addmm(self.bias[:, None], self.weight[:, :, 0, 0, 0],
                             x.reshape(x.size(1), -1))
        return result.view(1, self.out_channels, *x.shape[-3:])


def model_from(reference, arm):
    if arm == "upstream":
        return copy.deepcopy(reference)
    model = copy.deepcopy(reference)
    for i in range(4):
        name = f"conv{i}"
        setattr(model, name, Spectrum(getattr(reference, name), arm))
        if arm == "bridge":
            pointwise = Pointwise(reference.width, reference.width, 1)
            pointwise.load_state_dict(getattr(reference, f"w{i}").state_dict())
            setattr(model, f"w{i}", pointwise)
    return model


def gradients_by_upstream_name(model, gradients):
    result = {}
    for (name, _), derivative in zip(model.named_parameters(), gradients):
        prefix, suffix = name.split(".")
        if prefix.startswith("conv") and suffix == "weight":
            module = getattr(model, prefix)
            by_quadrant = derivative.reshape(4, *module.modes, *derivative.shape[-2:])
            for quadrant, qname in zip(by_quadrant.unbind(0), QUADRANTS):
                result[f"{prefix}.{qname}"] = quadrant.permute(3, 4, 0, 1, 2)
        else:
            result[name] = derivative
    return result
