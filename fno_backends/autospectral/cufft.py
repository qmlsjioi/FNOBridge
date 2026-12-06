from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import shutil

import torch
from torch.utils.cpp_extension import load


REPO_ROOT = Path(__file__).resolve().parents[2]
CSRC_DIR = REPO_ROOT / "experiments" / "fno_paper_darcy" / "csrc"


def _ensure_ninja_on_path() -> None:
    if shutil.which("ninja") is not None:
        return
    try:
        import ninja  # type: ignore
    except ImportError:
        return
    bin_dir = getattr(ninja, "BIN_DIR", None)
    if not bin_dir:
        return
    path = os.environ.get("PATH", "")
    entries = path.split(os.pathsep) if path else []
    if bin_dir not in entries:
        os.environ["PATH"] = bin_dir if not path else f"{bin_dir}{os.pathsep}{path}"


@lru_cache(maxsize=1)
def load_cufft_low_mode_extension():
    _ensure_ninja_on_path()
    return load(
        name="cufft_low_mode_gather_ext",
        sources=[
            str(CSRC_DIR / "cufft_low_mode_gather.cpp"),
            str(CSRC_DIR / "cufft_low_mode_gather_kernel.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        extra_ldflags=["-lcufft"],
        verbose=False,
    )


def rfft2_low_mode_gather(x: torch.Tensor, modes1: int, modes2: int) -> torch.Tensor:
    ext = load_cufft_low_mode_extension()
    return ext.rfft2_low_mode_gather(x, int(modes1), int(modes2))


def rfft2_low_mode_gather_batched(x: torch.Tensor, modes1: int, modes2: int) -> torch.Tensor:
    ext = load_cufft_low_mode_extension()
    return ext.rfft2_low_mode_gather_batched(x, int(modes1), int(modes2))


def rfft2_low_mode_gather_out(
    x: torch.Tensor,
    full_workspace: torch.Tensor,
    packed_out: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_cufft_low_mode_extension()
    return ext.rfft2_low_mode_gather_out(
        x,
        full_workspace,
        packed_out,
        int(modes1),
        int(modes2),
    )


def rfft2_low_mode_gather_batched_out(
    x: torch.Tensor,
    full_workspace: torch.Tensor,
    packed_out: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_cufft_low_mode_extension()
    return ext.rfft2_low_mode_gather_batched_out(
        x,
        full_workspace,
        packed_out,
        int(modes1),
        int(modes2),
    )


def rfft2_low_mode_gather_batched_mul_out(
    x: torch.Tensor,
    full_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_out: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_cufft_low_mode_extension()
    return ext.rfft2_low_mode_gather_batched_mul_out(
        x,
        full_workspace,
        packed_weight,
        y_out,
        int(modes1),
        int(modes2),
    )
