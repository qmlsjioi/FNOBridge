"""cuFFT plans and mapping kernels reused from the frozen FNOBridge 3-D prototype."""

import ctypes

from pathlib import Path

import torch

import triton

import triton.language as tl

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

@triton.jit
def _narrow_scatter(full,packed,B:tl.constexpr,C:tl.constexpr,D:tl.constexpr,H:tl.constexpr,
                    KD:tl.constexpr,KH:tl.constexpr,KW:tl.constexpr,M:tl.constexpr,NC:tl.constexpr):
    v=tl.program_id(0)*M+tl.arange(0,M)
    c=tl.program_id(1)*NC+tl.arange(0,NC)
    b=tl.program_id(2)
    w=v//(D*H)
    d=v//H%D
    h=v%H
    dh=d>=D-KD
    hh=h>=H-KH
    p=(((2*dh.to(tl.int32)+hh.to(tl.int32))*KD+tl.where(dh,d-(D-KD),d))*KH+tl.where(hh,h-(H-KH),h))*KW+w
    keep=((d<KD)|dh)&((h<KH)|hh)&(w<KW)
    val=tl.load(packed+(p[:,None]*B+b)*C+c[None,:],keep[:,None]&(c[None,:]<C),0)
    tl.store(full+(b*C+c[None,:])*(KW*D*H)+v[:,None],val,(v[:,None]<KW*D*H)&(c[None,:]<C))
