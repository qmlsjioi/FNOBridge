"""Loader for isolated experimental FNOBridge backward dataflow kernels."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


REPO_ROOT = Path(__file__).resolve().parents[2]
CSRC_DIR = REPO_ROOT / "experiments/fno_paper_darcy/csrc"


@lru_cache(maxsize=1)
def load_fnobridge_backward_extension() -> object:
    if not os.environ.get("TORCH_CUDA_ARCH_LIST") and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    return load(
        name="fnobridge_backward_ext_v1",
        sources=[
            str(CSRC_DIR / "fnobridge_backward.cpp"),
            str(CSRC_DIR / "fnobridge_backward_kernel.cu"),
        ],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def fused_scatter_project_dx_out(
    dx_modes: torch.Tensor,
    full_spectrum: torch.Tensor,
    modes1: int,
    modes2: int,
    width: int,
) -> torch.Tensor:
    extension = load_fnobridge_backward_extension()
    return extension.fused_scatter_project_dx_out(
        dx_modes,
        full_spectrum,
        int(modes1),
        int(modes2),
        int(width),
    )


def project_packed_rfft_endpoints_out(
    dx_modes: torch.Tensor,
    projected_modes: torch.Tensor,
    input_modes1: int,
    output_modes1: int,
    modes2: int,
    height: int,
    width: int,
) -> torch.Tensor:
    extension = load_fnobridge_backward_extension()
    return extension.project_packed_rfft_endpoints_out(
        dx_modes,
        projected_modes,
        int(input_modes1),
        int(output_modes1),
        int(modes2),
        int(height),
        int(width),
    )


def skip_convolution_backward_input_out(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    grad_input: torch.Tensor,
) -> None:
    extension = load_fnobridge_backward_extension()
    extension.skip_convolution_backward_input_out(grad_output, input, weight, grad_input)


def skip_convolution_backward_weight_bias_out(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    grad_weight: torch.Tensor,
    grad_bias: torch.Tensor,
) -> None:
    extension = load_fnobridge_backward_extension()
    extension.skip_convolution_backward_weight_bias_out(
        grad_output,
        input,
        weight,
        grad_weight,
        grad_bias,
    )


def skip_convolution_backward_weight_out(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    grad_weight: torch.Tensor,
) -> None:
    extension = load_fnobridge_backward_extension()
    extension.skip_convolution_backward_weight_out(
        grad_output,
        input,
        weight,
        grad_weight,
    )
