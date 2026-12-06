"""Direct, preplanned cuFFT schedules for the dense four-quadrant 3D FNO layer."""
import ctypes
import math
from pathlib import Path

import torch
import triton
import triton.language as tl

import benchmark_fnobridge_3d_forward as base


class FFT:
    lib = None
    R2C, C2R, C2C = 0x2a, 0x2c, 0x29

    def __init__(self, dims, batch, kind):
        if FFT.lib is None:
            # PyTorch has already selected a CUDA runtime and cuFFT library.
            path = next((line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                         if '/libcufft.so.' in line and line.split()[-1].startswith('/')), 'libcufft.so.12')
            FFT.lib = ctypes.CDLL(path)
        self.handle = ctypes.c_int()
        self.kind = kind
        dims_arg = (ctypes.c_int * len(dims))(*dims)
        self.check(self.lib.cufftPlanMany(ctypes.byref(self.handle), len(dims), dims_arg,
                    None, 1, 0, None, 1, 0, kind, batch), 'creating plan')

    @staticmethod
    def check(code, operation):
        if code:
            raise RuntimeError(f'cuFFT status {code} while {operation}')

    def run(self, x, y, inverse=False):
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.lib.cufftSetStream(self.handle, stream), 'setting stream')
        args = [self.handle, ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(y.data_ptr())]
        if self.kind == self.C2C:
            code = self.lib.cufftExecC2C(*args, 1 if inverse else -1)
        elif self.kind == self.C2R:
            code = self.lib.cufftExecC2R(*args)
        else:
            code = self.lib.cufftExecR2C(*args)
        self.check(code, 'executing FFT')

    def __del__(self):
        if getattr(self, 'handle', None) and self.handle.value:
            self.lib.cufftDestroy(self.handle)


@triton.jit
def _transpose_width(full, narrow, DH: tl.constexpr, WF: tl.constexpr,
                     KW: tl.constexpr, GATHER: tl.constexpr, TS: tl.constexpr, TW: tl.constexpr):
    row = tl.program_id(0) * TS + tl.arange(0, TS)
    col = tl.program_id(1) * TW + tl.arange(0, TW)
    bc = tl.program_id(2)
    foff = (bc * DH + row[:, None]) * WF + col[None, :]
    poff = (bc * KW + col[None, :]) * DH + row[:, None]
    mask = (row[:, None] < DH) & (col[None, :] < KW)
    if GATHER:
        val = tl.load(full + foff, mask, 0)
        tl.store(narrow + poff, val, mask)
    else:
        val = tl.load(narrow + poff, mask, 0)
        tl.store(full + foff, val, (row[:, None] < DH) & (col[None, :] < WF))


@triton.jit
def _copy_dh(spectrum, packed, B: tl.constexpr, C: tl.constexpr, D: tl.constexpr,
             H: tl.constexpr, KD: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
             GATHER: tl.constexpr, TM: tl.constexpr, TC: tl.constexpr):
    p = tl.program_id(0) * TM + tl.arange(0, TM)
    c = tl.program_id(1) * TC + tl.arange(0, TC)
    b = tl.program_id(2)
    band = p // (KD * KH * KW)
    d = (p // (KH * KW)) % KD + (band // 2) * (D - KD)
    h = (p // KW) % KH + (band % 2) * (H - KH)
    w = p % KW
    idx = ((b*C+c[None, :])*KW+w[:,None])*(D*H)+d[:,None]*H+h[:,None]
    pos = (p[:,None]*B+b)*C+c[None,:]
    mask = (p[:,None]<4*KD*KH*KW) & (c[None,:]<C)
    if GATHER:
        tl.store(packed+pos, tl.load(spectrum+idx, mask, 0), mask)
    else:
        tl.store(spectrum+idx, tl.load(packed+pos, mask, 0), mask)


class Direct(base.Forward):
    def __init__(self, s, x, weight, skip_weight, bias, name):
        super().__init__(s, x, weight, skip_weight, bias, base.COMMON)
        self.name = name
        self.prune = 'pruned' in name
        self.use_bmm = 'sgemm' in name
        self.kw = s.kw
        self.dh = s.depth * s.height
        self.wf = s.width // 2 + 1
        bci, bco = s.batch*s.cin, s.batch*s.cout
        if self.prune:
            self.fwd = FFT((s.width,), bci*self.dh, FFT.R2C)
            self.inv = FFT((s.width,), bco*self.dh, FFT.C2R)
            self.fdh = FFT((s.depth, s.height), bci*s.kw, FFT.C2C)
            self.idh = FFT((s.depth, s.height), bco*s.kw, FFT.C2C)
            shape = (s.batch, s.cin, s.kw, s.depth, s.height)
            self.narrow_x = torch.empty(shape, dtype=torch.complex64, device=x.device)
            self.narrow_y = torch.empty((s.batch, s.cout, *shape[2:]), dtype=torch.complex64, device=x.device)
        else:
            self.fwd = FFT(s.spatial, bci, FFT.R2C)
            self.inv = FFT(s.spatial, bco, FFT.C2R)
        self.skip_matrix = skip_weight.reshape(1, s.cout, s.cin).expand(s.batch, -1, -1)
        self.x_matrix = x.flatten(2)
        self.skip_result = self.skip.flatten(2)

    def transpose_width(self, full, narrow, gather):
        bins = self.kw if gather else self.wf
        grid = (triton.cdiv(self.dh, 32), triton.cdiv(bins, 16), full.shape[0]*full.shape[1])
        _transpose_width[grid](full.view(torch.int64), narrow.view(torch.int64),
                               self.dh, self.wf, self.kw, gather, 32, 16, num_warps=4)

    def copy_dh(self, spectrum, packed, gather):
        s = self.s
        c = packed.size(-1)
        grid = (triton.cdiv(s.p, 16), triton.cdiv(c, 16), s.batch)
        _copy_dh[grid](spectrum.view(torch.int64), packed.view(torch.int64), s.batch, c,
                        s.depth, s.height, s.kd, s.kh, s.kw, gather, 16, 16)

    def run(self):
        s = self.s
        self.fwd.run(self.x, self.xfull)
        if self.prune:
            self.transpose_width(self.xfull, self.narrow_x, True)
            self.fdh.run(self.narrow_x, self.narrow_x)
            self.copy_dh(self.narrow_x, self.xp, True)
        else:
            self.copy_modes(self.xfull, self.xp, True)
        torch.bmm(self.xp, self.weight, out=self.yp)
        if self.prune:
            self.narrow_y.zero_()
            self.copy_dh(self.narrow_y, self.yp, False)
            self.idh.run(self.narrow_y, self.narrow_y, True)
            self.transpose_width(self.yfull, self.narrow_y, False)
        else:
            self.yfull.zero_()
            self.copy_modes(self.yfull, self.yp, False)
        self.inv.run(self.yfull, self.spectral)
        if self.use_bmm:
            torch.bmm(self.skip_matrix, self.x_matrix, out=self.skip_result)
        else:
            torch.ops.aten.cudnn_convolution.out(self.x, self.skip_weight, [0]*3, [1]*3,
                [1]*3, 1, False, True, False, out=self.skip)
        n = self.output.numel()
        base._join[(triton.cdiv(n, 256),)](self.spectral, self.skip, self.bias, self.output,
                    n, math.prod(s.spatial), s.cout, self.inv_scale, 256, num_warps=4)
        return self.output
