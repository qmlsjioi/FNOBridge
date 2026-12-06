"""Stream-aware bindings to the matched 2D_D and pruned C2C paths."""

import ctypes as ct
from pathlib import Path

import torch


class SpectralLibrary:
    def __init__(self, path=None):
        self.path = Path(path or Path(__file__).with_name("full_layer_spectral.so")).resolve()
        self.raw = ct.CDLL(str(self.path))
        self.raw.create.argtypes = [ct.c_int] * 4
        self.raw.create.restype = ct.c_void_p
        self.raw.run.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 4
        self.raw.run.restype = ct.c_int
        self.raw.destroy.argtypes = [ct.c_void_p]
        self.raw.destroy.restype = None
        self.raw.last_error.argtypes = []
        self.raw.last_error.restype = ct.c_char_p

    def context(self, batch, side, cin, cout):
        return SpectralContext(self.raw, batch, side, cin, cout)


class SpectralContext:
    """Share one serial workspace across the two arms and their CUDA graph replays."""

    def __init__(self, library, batch, side, cin, cout):
        self.raw = library
        self.handle = library.create(batch, side, cin, cout)
        if not self.handle:
            raise RuntimeError(library.last_error().decode())

    def run(self, backend, x, weight, out):
        """Enqueue the spectral operator into preallocated contiguous native-layout tensors.

        Inputs and output are complex64. x uses [Cin,B,H,H], weight [Cout,Cin],
        and out [Cout,B,H,H]. Arm 0 is TurboFNO and arm 2 is FNOBridge.
        """
        if not self.handle:
            raise RuntimeError("Spectral context is closed")
        status = self.raw.run(self.handle, backend, x.data_ptr(), weight.data_ptr(),
                              out.data_ptr(), torch.cuda.current_stream(x.device).cuda_stream)
        if status:
            raise RuntimeError(self.raw.last_error().decode())
        return out

    def close(self):
        if self.handle:
            self.raw.destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
