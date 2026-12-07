"""Direct cuFFT, cuBLAS and cuDNN primitives for the Darcy FNO training reference."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch
from experiments.fno_paper_darcy import benchmark_fnobridge_whole_model_training as driver
from fno_backends.autospectral import native_spectral
from native_cudnn import DirectConv2d


@lru_cache(maxsize=1)
def complex_gemm():
    # Reuse the same shared object and stream-associated handle as PyTorch.
    lib_path = next((row.split()[-1] for row in Path("/proc/self/maps").read_text().splitlines()
                     if "/libcublas.so." in row and row.split()[-1].startswith("/")), None)
    if lib_path is None:
        raise RuntimeError("No loaded cuBLAS library found for this CUDA runtime")
    routine = ctypes.CDLL(lib_path).cublasCgemmStridedBatched
    ptr, i, stride = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
    routine.restype = i
    routine.argtypes = [ptr, i, i, i, i, i, ptr, ptr, i, stride, ptr, i, stride,
                        ptr, ptr, i, stride, i]
    return routine


class DirectCudaTrainingBackend(driver.CudaLibrariesTrainingBackend):
    """Ordinary full 2-D FFTs, generic mode copies and unfused spatial endpoint."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.spatial = DirectConv2d(self.shape, self.device)
        self.cgemm = complex_gemm()
        cu_complex = ctypes.c_float * 2
        self.alpha = cu_complex(1, 0)
        self.beta = cu_complex(0, 0)

    # The parent's native forward calls cublasCgemmStridedBatched for x @ weight.
    # It uses the storage, packing and endpoint routines of this runtime.
    forward = driver.VendorLibraryTrainingBackend.forward

    def _rfft_and_pack(self, x, full, packed):
        native_spectral.highk_rfft2_full_out(x, full)
        self._pack_from_full(full, packed)

    def _scatter_and_irfft(self, packed, full, output):
        self._scatter_to_full(packed, full)
        native_spectral.highk_irfft2_from_full_out(full, output)

    def _spectral_backward_front(self):
        self._rfft_and_pack(self.dpre, self.full_dpre_fft, self.dy_modes_raw)

    def _spectral_backward_tail(self):
        self._scatter_project_dx()
        native_spectral.highk_irfft2_from_full_out(self.full_dx_fft, self.dx_spectral)

    def _skip_forward(self, x):
        self.spatial.forward(x, self.skip_weight, self.skip_output)

    def _skip_backward(self):
        self.spatial.backward(self.saved_x, self.skip_weight, self.dpre, self.dx_skip,
                              self.grad_skip_weight, self.grad_bias)

    def _gradient_gemm(self, left, right, out, op_right, op_left, inner):
        # Row-major C=L@R is column-major C.T=R.T@L.T. CUBLAS_OP_C
        # conjugate-transposes the physical operand directly, without a copy.
        status = self.cgemm(torch.cuda.current_blas_handle(), op_right, op_left,
                            out.size(2), out.size(1), inner, self.alpha,
                            right.data_ptr(), right.size(2), right.stride(0),
                            left.data_ptr(), left.size(2), left.stride(0), self.beta,
                            out.data_ptr(), out.size(2), out.stride(0), out.size(0))
        if status:
            raise RuntimeError(f"cublasCgemmStridedBatched failed with status {status}")

    def _dx_gemm(self):
        # dX = dY @ W.H
        self._gradient_gemm(self.dy_modes_raw, self.packed_weight, self.dx_modes_raw,
                            op_right=2, op_left=0, inner=self.shape.out_channels)

    def _dw_gemm(self):
        # dW = X.H @ scaled_dY
        torch.mul(self.dy_modes_raw, self.mode_scale, out=self.dy_modes_scaled)
        self._gradient_gemm(self.x_modes, self.dy_modes_scaled, self.grad_packed_weight,
                            op_right=0, op_left=2, inner=self.shape.batch_size)

    def metadata(self):
        meta = super().metadata()
        meta.update(backend="direct_cuda_vendor_apis", fft_interface="cufftExecR2C / cufftExecC2R",
                    spectral_gemm="cublasCgemmStridedBatched, including both gradient GEMMs",
                    skip_projection=self.spatial.metadata(), gather_impl="aten_copy",
                    scatter_impl="generic zero and aten copy")
        return meta


def make_direct_model(config, batch, state, device):
    """Construct the usual four-block model with each FNO block using direct APIs."""
    name = "direct_cuda_vendor_apis"
    driver.OURS_BACKWARD_SPECS[name] = (DirectCudaTrainingBackend, {})
    model = driver.build_model(driver.OURS, config, batch, state, device, name)
    model.backend_name = name
    return model
