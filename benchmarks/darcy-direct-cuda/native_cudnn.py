"""Direct cuDNN C API for a strict-FP32, dense 1x1 spatial projection."""
import ctypes as ct
import ctypes.util
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import torch


_P = ct.c_void_p
_I = ct.c_int
_S = ct.c_size_t
_F = ct.c_float
_FMA = 3  # CUDNN_FMA_MATH
_DETERMINISTIC = 1


class _Perf(ct.Structure):
    # cuDNN's forward, backward-data and backward-filter v7 structs have the same ABI.
    _fields_ = [
        ("algo", _I), ("status", _I), ("time", _F), ("memory", _S),
        ("determinism", _I), ("math_type", _I), ("reserved", _I * 3),
    ]


@lru_cache(maxsize=1)
def _cudnn():
    torch.backends.cudnn.version()
    candidates = [line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                  if "/libcudnn.so." in line and line.split()[-1].startswith("/")]
    name = next(iter(candidates), None) or ctypes.util.find_library("cudnn") or "libcudnn.so.9"
    lib = ct.CDLL(name)
    lib.cudnnGetErrorString.argtypes = [_I]
    lib.cudnnGetErrorString.restype = ct.c_char_p
    lib.cudnnGetVersion.argtypes = []
    lib.cudnnGetVersion.restype = _S

    def checked(status, function, args):
        if status:
            message = lib.cudnnGetErrorString(status).decode()
            raise RuntimeError(f"{function.__name__}: {message} ({status})")
        return status

    def bind(symbol, argtypes):
        fn = getattr(lib, "cudnn" + symbol)
        fn.argtypes = argtypes
        fn.restype = _I
        fn.errcheck = checked

    for kind in ("", "TensorDescriptor", "FilterDescriptor", "ConvolutionDescriptor"):
        bind("Create" + kind, [ct.POINTER(_P)])
        bind("Destroy" + kind, [_P])
    bind("SetStream", [_P, _P])
    bind("SetTensor4dDescriptor", [_P] + [_I] * 6)
    bind("SetFilter4dDescriptor", [_P] + [_I] * 6)
    bind("SetConvolution2dDescriptor", [_P] + [_I] * 8)
    bind("SetConvolutionMathType", [_P, _I])
    for stage in ("Forward", "BackwardData", "BackwardFilter"):
        bind("GetConvolution" + stage + "AlgorithmMaxCount", [_P, ct.POINTER(_I)])
        bind("GetConvolution" + stage + "Algorithm_v7", [_P] * 5 + [_I, ct.POINTER(_I), ct.POINTER(_Perf)])
        bind("GetConvolution" + stage + "WorkspaceSize", [_P] * 5 + [_I, ct.POINTER(_S)])
        bind("Convolution" + stage, [_P] * 7 + [_I, _P, _S, _P, _P, _P])
    bind("ConvolutionBackwardBias", [_P] * 7)
    return lib


class DirectConv2d:
    """Fixed descriptors and scratch space; use one object per sequential block."""

    def __init__(self, shape, device):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("DirectConv2d requires a CUDA device.")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.lib = _cudnn()
        self._resources = ExitStack()
        self._one, self._zero = _F(1), _F(0)
        b, ci, co, h, w = (shape.batch_size, shape.in_channels, shape.out_channels, shape.height, shape.width)
        self._xshape, self._yshape = (b, ci, h, w), (b, co, h, w)
        self._wshape, self._bshape = (co, ci, 1, 1), (co,)
        try:
            with torch.cuda.device(self.device):
                self._handle = self._create("")
                self._bind_stream()
                self._x = self._tensor_descriptor(self._xshape)
                self._y = self._tensor_descriptor(self._yshape)
                self._bias = self._tensor_descriptor((1, co, 1, 1))
                self._weight = self._create("FilterDescriptor")
                # FP32 NCHW source/destination, OIHW filter, stride 1, zero padding.
                self.lib.cudnnSetFilter4dDescriptor(self._weight, 0, 0, *self._wshape)
                self._conv = self._create("ConvolutionDescriptor")
                self.lib.cudnnSetConvolution2dDescriptor(self._conv, 0, 0, 1, 1, 1, 1, 1, 0)
                self.lib.cudnnSetConvolutionMathType(self._conv, _FMA)
                self._plans = {
                    "Forward": self._select("Forward", self._x, self._weight, self._y),
                    "BackwardData": self._select("BackwardData", self._weight, self._y, self._x),
                    "BackwardFilter": self._select("BackwardFilter", self._x, self._y, self._weight),
                }
                self._capacity = max(size for algo, size in self._plans.values())
                self._workspace = torch.empty(self._capacity, dtype=torch.uint8, device=self.device)
        except Exception:
            self.close()
            raise

    def _create(self, kind):
        handle = _P()
        getattr(self.lib, "cudnnCreate" + kind)(ct.byref(handle))
        self._resources.callback(getattr(self.lib, "cudnnDestroy" + kind), handle)
        return handle

    def _tensor_descriptor(self, shape):
        descriptor = self._create("TensorDescriptor")
        self.lib.cudnnSetTensor4dDescriptor(descriptor, 0, 0, *shape)
        return descriptor

    def _select(self, stage, input1, input2, output):
        prefix = "cudnnGetConvolution" + stage
        count, actual = _I(), _I()
        descriptors = (self._handle, input1, input2, self._conv, output)
        getattr(self.lib, prefix + "AlgorithmMaxCount")(self._handle, ct.byref(count))
        entries = (_Perf * count.value)()
        getattr(self.lib, prefix + "Algorithm_v7")(*descriptors, count, ct.byref(actual), entries)
        for perf in entries[:actual.value]:
            if perf.status == 0 and perf.determinism == _DETERMINISTIC and perf.math_type in (0, _FMA):
                size = _S()
                getattr(self.lib, prefix + "WorkspaceSize")(*descriptors, perf.algo, ct.byref(size))
                return perf.algo, size.value
        raise RuntimeError(f"No deterministic FP32 cuDNN {stage} algorithm for the given shape.")

    def _bind_stream(self):
        self.lib.cudnnSetStream(self._handle, torch.cuda.current_stream(self.device).cuda_stream)

    def _ptr(self, tensor, expected):
        if (tensor.device != self.device or tensor.dtype != torch.float32 or tensor.shape != expected
                or not tensor.is_contiguous()):
            raise ValueError(f"Expected a contiguous FP32 tensor of shape {expected} on {self.device}.")
        return tensor.data_ptr()

    def forward(self, x, w, out):
        with torch.cuda.device(self.device):
            self._bind_stream()
            algo, size = self._plans["Forward"]
            self.lib.cudnnConvolutionForward(
                self._handle, ct.byref(self._one), self._x, self._ptr(x, self._xshape),
                self._weight, self._ptr(w, self._wshape), self._conv, algo,
                self._workspace.data_ptr(), size, ct.byref(self._zero), self._y, self._ptr(out, self._yshape))

    def backward(self, x, w, dy, dx, dw, db):
        with torch.cuda.device(self.device):
            self._bind_stream()
            dy_ptr = self._ptr(dy, self._yshape)
            algo, size = self._plans["BackwardData"]
            self.lib.cudnnConvolutionBackwardData(
                self._handle, ct.byref(self._one), self._weight, self._ptr(w, self._wshape),
                self._y, dy_ptr, self._conv, algo, self._workspace.data_ptr(), size,
                ct.byref(self._zero), self._x, self._ptr(dx, self._xshape))
            algo, size = self._plans["BackwardFilter"]
            self.lib.cudnnConvolutionBackwardFilter(
                self._handle, ct.byref(self._one), self._x, self._ptr(x, self._xshape),
                self._y, dy_ptr, self._conv, algo, self._workspace.data_ptr(), size,
                ct.byref(self._zero), self._weight, self._ptr(dw, self._wshape))
            self.lib.cudnnConvolutionBackwardBias(self._handle, ct.byref(self._one), self._y, dy_ptr,
                                                  ct.byref(self._zero), self._bias, self._ptr(db, self._bshape))

    def metadata(self):
        return {"library": "cuDNN C API", "version": self.lib.cudnnGetVersion(),
                "math_type": "CUDNN_FMA_MATH", "layout": "NCHW",
                "selection": "first deterministic non-tensor-op algorithm from cuDNN v7 heuristics",
                "stages": {stage: {"id": algo, "workspace_bytes": size}
                           for stage, (algo, size) in self._plans.items()}}

    def close(self):
        with torch.cuda.device(self.device):
            self._resources.close()

    def __del__(self):
        if getattr(self, "_resources", None) is not None:
            try:
                self.close()
            except Exception:
                pass  # The driver may have already shut down at process exit.
