"""Experimental strict-FP32 training forwards for the four-block Darcy workload."""
import torch

from experiments.fno_paper_darcy import benchmark_fnobridge_whole_model_training as driver
from fno_backends.autospectral import native_spectral as ops


POLICIES = {
    "full_fused": (False, False),
    "sep_front": (True, False),
    "sep_inverse": (False, True),
    "sep_both": (True, True),
}


class DarcyTrainingBlock(driver.RegularCublasSkipWeightSeparableFFTBackwardBackend):
    """Reuse the old training backward's saved state and gradient implementation."""

    def __init__(self, *args, forward_policy, **kwargs):
        super().__init__(*args, **kwargs)
        self.separate_front, self.separate_inverse = POLICIES[forward_policy]
        shape = self.shape
        if (shape.in_channels, shape.out_channels, shape.height, shape.width,
            shape.modes1, shape.modes2) != (32, 32, 94, 94, 12, 12):
            raise ValueError("The experimental Darcy backend expects C=32, H=W=94, K=12.")

    def forward(self, x):
        if (x.shape != self.full_x_fft.shape[:-1] + (self.shape.width,)
                or not x.is_contiguous() or x.dtype != torch.float32 or x.device != self.device):
            raise ValueError("Expected a contiguous FP32 Darcy field on the configured GPU.")
        k1, k2 = self.shape.modes1, self.shape.modes2
        self.saved_x = x
        if self.separate_front:
            ops.highk_separable_rfft2_low_mode_gather_batched_tiled_out(
                x, self.full_x_fft, self.separable_front_height_workspace, self.x_modes, k1, k2)
        else:
            self._rfft_and_pack(x, self.full_x_fft, self.x_modes)
        ops.direct_batched_complex_gemm_cublas_strided_out(
            self.x_modes, self.packed_weight, self.y_modes)
        self._skip_forward(x)
        if self.separate_inverse:
            ops.highk_separable_irfft2_skip_bias_out(
                self.y_modes, self.separable_inverse_height_workspace, self.full_y_fft,
                self.skip_output, self.preactivation, self.bias, k1, k2, apply_gelu=False)
        else:
            ops.highk_scatter_low_modes_batched_to_full_out(
                self.y_modes, self.full_y_fft, k1, k2, scatter_impl=self.scatter_impl)
            ops.highk_irfft2_skip_bias_from_full_out(
                self.full_y_fft, self.skip_output, self.preactivation, self.bias, apply_gelu=False)
        self.skip_weight_transposed.copy_(self.skip_weight.transpose(0, 1))
        if self.saved_x_channels_last is not None:
            self.saved_x_channels_last.copy_(x)
        if not self.apply_gelu:
            return self.preactivation
        torch.ops.aten.gelu.out(self.preactivation, approximate="none", out=self.output)
        return self.output


def make_new_model(config, batch, state, device, policy="sep_both"):
    if policy not in POLICIES:
        raise ValueError(f"Unknown Darcy forward policy {policy}")
    key = "darcy_training_forward_" + policy
    driver.OURS_BACKWARD_SPECS[key] = (
        DarcyTrainingBlock, dict(frontend_layout="contig_pack_tiled", forward_policy=policy))
    return driver.build_model(driver.OURS, config, batch, state, device, key)
