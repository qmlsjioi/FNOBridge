from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import CUDA_HOME, get_default_build_root, load

from .ops import (
    DFTBasis2D,
    inverse_from_packed_modes_width,
    inverse_from_batched_modes_height,
    inverse_from_packed_modes_fused_skip_conv_fixed,
    inverse_from_packed_modes_fused_skip_conv,
    inverse_from_packed_modes_width_fused_skip_conv,
)
from .selector import (
    InverseSelectionResult,
    InverseSelectionSpec,
    InverseSelectorConfig,
    select_native_highk_inverse_backend,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
CSRC_DIR = REPO_ROOT / "experiments" / "fno_paper_darcy" / "csrc"
LEGACY_R2C_PACK_BUILD_DIR = Path(os.environ.get("TORCH_EXTENSIONS_DIR", get_default_build_root())) / "legacy_cufft_r2c_pack_v1"
LEGACY_R2C_PACK_SOURCE = CSRC_DIR / "legacy_cufft_r2c_pack.cu"

_HIGHK_VARIANT_CODES = {
    "default": 0,
    "c64_wvec": 3,
    "chunked_wvec128": 1,
    "regblock_oc128": 2,
    "bigc_chunked": 4,
    "bigc_chunked64": 5,
    "bigc_chunked_oc8": 6,
    "bigc_regblock": 7,
    "bigc_chunked_oc8_wpack": 8,
}
_HIGHK_GATHER_IMPL_CODES = {
    "generic": 0,
    "tiled32x8": 1,
    "tiled32x16": 2,
    "tiled64x8": 3,
    "tiled32x8_vec2": 4,
    "tiled16x16": 5,
    "tiled8x32": 6,
}
_HIGHK_SCATTER_IMPL_CODES = {
    "memset_scatter": 0,
    "zero_full": 1,
    "write_low_only": 2,
    "write_low_only_async_reset": 2,
    "zero_mode_slab": 3,
    "zero_mode_slab_ct4": 4,
    "zero_mode_slab_ct16": 5,
    "zero_mode_slab_ct32": 6,
    "zero_mode_slab_split": 7,
}
_TAIL_EPILOGUE_IMPL_CODES = {
    "auto": -1,
    "flat": 0,
    "rowvec": 1,
    "channel_vec1": 2,
    "channel_vec2": 3,
    "channel_vec4": 4,
}
_PRUNED_IFFT_HEIGHT_VARIANT_CODES = {
    "auto": -1,
    "baseline": 0,
    "active_frontier": 1,
    "split_frontier_highk": 2,
}
_PRUNED_IFFT_WIDTH_VARIANT_CODES = {
    "baseline": 0,
    "active_frontier": 1,
}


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


def _ensure_cuda_arch_list() -> None:
    if os.environ.get("TORCH_CUDA_ARCH_LIST"):
        return
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        return
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0;8.6;8.9"


@lru_cache(maxsize=1)
def load_native_spectral_extension():
    _ensure_ninja_on_path()
    _ensure_cuda_arch_list()
    return load(
        name="native_spectral_lowmode_ext_v31",
        sources=[
            str(CSRC_DIR / "native_spectral_lowmode.cpp"),
            str(CSRC_DIR / "native_spectral_lowmode_kernel.cu"),
        ],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-std=c++17", "--use_fast_math"],
        extra_ldflags=["-lcufft", "-lcublasLt", "-lcublas"],
        verbose=False,
    )


@lru_cache(maxsize=1)
def _load_legacy_r2c_pack_function():
    LEGACY_R2C_PACK_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    library_path = LEGACY_R2C_PACK_BUILD_DIR / "liblegacy_cufft_r2c_pack.so"
    needs_build = (
        not library_path.exists()
        or library_path.stat().st_mtime_ns < LEGACY_R2C_PACK_SOURCE.stat().st_mtime_ns
    )
    if needs_build:
        cuda_home = Path(CUDA_HOME or "/usr/local/cuda")
        nvcc = cuda_home / "bin" / "nvcc"
        if not nvcc.exists():
            raise RuntimeError(f"nvcc was not found at {nvcc}.")
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"
        command = [
            str(nvcc),
            "-O3",
            "-std=c++17",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            "-shared",
            "-Xcompiler=-fPIC",
            "-rdc=true",
            str(LEGACY_R2C_PACK_SOURCE),
            "-lcufft_static",
            "-lculibos",
            "-Xlinker",
            "--exclude-libs,ALL",
            "-o",
            str(library_path),
        ]
        subprocess.run(command, check=True, cwd=str(REPO_ROOT))
    library = ctypes.CDLL(str(library_path))
    function = library.fnobridge_legacy_r2c_pack
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    function.restype = ctypes.c_int
    function._fnobridge_library = library
    return function


def highk_variant_code(name: str) -> int:
    try:
        return _HIGHK_VARIANT_CODES[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported high-k irfft variant: {name}") from exc


def highk_gather_impl_code(name: str) -> int:
    try:
        return _HIGHK_GATHER_IMPL_CODES[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported high-k gather impl: {name}") from exc


def highk_scatter_impl_code(name: str) -> int:
    try:
        return _HIGHK_SCATTER_IMPL_CODES[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported high-k scatter impl: {name}") from exc


def tail_epilogue_impl_code(name: str) -> int:
    try:
        return _TAIL_EPILOGUE_IMPL_CODES[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported tail epilogue impl: {name}") from exc


def pruned_ifft_height_variant_code(name: str) -> int:
    try:
        return _PRUNED_IFFT_HEIGHT_VARIANT_CODES[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported pruned iFFT height variant: {name}") from exc


def pruned_ifft_width_variant_code(name: str) -> int:
    try:
        return _PRUNED_IFFT_WIDTH_VARIANT_CODES[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported pruned iFFT width variant: {name}") from exc


def resolve_matmul_allow_tf32(requested: bool | None = None) -> bool:
    if requested is not None:
        return bool(requested)
    return bool(torch.backends.cuda.matmul.allow_tf32)


def resolve_pruned_ifft_height_variant(
    requested: str,
    *,
    batch_size: int,
    channels: int,
    height: int,
    modes1: int,
) -> str:
    if requested != "auto":
        if requested == "auto":
            return requested
        pruned_ifft_height_variant_code(requested)
        return requested

    work = int(batch_size) * int(channels)
    if height >= 1024 and modes1 >= 32:
        return "split_frontier_highk"
    if height == 512 and modes1 >= 48 and work >= 256:
        return "split_frontier_highk"
    return "baseline"


def resolve_highk_gather_impl(
    requested: str,
    *,
    channels: int,
    modes2: int,
    height: int | None = None,
    width: int | None = None,
    batch_size: int | None = None,
) -> str:
    if requested != "auto":
        highk_gather_impl_code(requested)
        return requested
    # 2026-06-01 low-FFT C32 vendor-relative follow-up on A100:
    # switching C32 from generic -> tiled32x8 is small but consistently
    # positive on the active whole-layer path, especially through fft256.
    if channels == 32:
        return "tiled32x8"
    # Updated A100 boundary measurements show tiled32x8 dominates generic not
    # only at K<=64, but also through the tested K=96/128 region for C>=64.
    # Keep generic only for smaller channel counts until that regime is
    # separately re-measured.
    if channels >= 64:
        return "tiled32x8"
    return "generic"


def resolve_highk_scatter_impl(
    requested: str,
    *,
    channels: int,
    modes2: int,
    batch_size: int | None = None,
) -> str:
    if requested != "auto":
        highk_scatter_impl_code(requested)
        return requested
    # Current A100 evidence keeps bs16 on memset_scatter, but exposes two
    # stable small-batch zero_full zones:
    # - bs1 at dense K (measured positive from K>=96)
    # - bs4 starting at K=64 (K=48 still negative on both C64 and C128)
    #
    # Keep the rule narrow and explicitly measured:
    # - do not generalize to bs2/bs3 yet
    # - do not enable K=48
    if batch_size is not None and channels >= 64:
        if batch_size == 1 and modes2 >= 96:
            return "zero_full"
        if batch_size == 4 and modes2 >= 64:
            return "zero_full"
    return "memset_scatter"


def resolve_highk_scatter_impl_library_skip(
    requested: str,
    *,
    in_channels: int | None = None,
    channels: int,
    height: int,
    width: int,
    modes2: int,
    batch_size: int,
) -> str:
    if requested != "auto":
        highk_scatter_impl_code(requested)
        return requested
    # Low-FFT library-skip safe win-zones observed on A100 after the
    # correctness fix, using interleaved A/B on the whole library-skip op:
    # - bs=1, square fft=128, C=32, K<=32
    # - bs=1, square fft=128, C=64, K in {24, 32} from the older focused rerun
    # - follow-up focused grid on 2026-06-01 extended the C=64 win-zone:
    #   - bs=1, fft=128, K>=32
    #   - bs=16, fft=128, K>=32
    # - 2026-06-02 retest extended the Cout=128 square fft=128 zone for
    #   K>=32 across bs={1,4,16}; K=24 remained marginally negative.
    # - 2026-06-04 current weak-row follow-up found bs16, fft=128, K>=48
    #   wins across C={32,64,128}; K32/Cout32 remained neutral/negative, so
    #   keep this broad bs16 rule at K>=48 only.
    # Keep the rule narrow and explicitly measured.
    if height == 128 and width == 128:
        if batch_size == 16 and modes2 >= 48:
            return "zero_full"
        if channels == 32 and batch_size == 1 and modes2 <= 32:
            return "zero_full"
        # 2026-06-04 strict-fp32 interleaved A/B found that the square bs1
        # C32 fft128 K48/K64 rows also prefer zero_full. Do not generalize
        # this to rectangular C*->32 rows; previous C128->32 probes did not
        # show a broad whole-layer win.
        if in_channels == 32 and channels == 32 and batch_size == 1 and modes2 >= 48:
            return "zero_full"
        if channels == 64 and batch_size == 1 and modes2 >= 24:
            return "zero_full"
        if channels == 64 and batch_size == 16 and modes2 >= 32:
            return "zero_full"
        if channels == 128 and batch_size in {1, 4, 16} and modes2 >= 32:
            return "zero_full"
    if batch_size == 1 and channels <= 64 and height == 128 and width == 128 and modes2 <= 32:
        return "memset_scatter"
    # 2026-06-03 focused cudagraph validation found a tiny but stable
    # bs16/fft256/K64 zero_full win across C={32,64,128}. K48 was negative,
    # so keep the rule at the measured boundary only.
    if height == 256 and width == 256 and batch_size == 16 and modes2 == 64:
        return "zero_full"
    # 2026-06-01 high-FFT/library-skip follow-up on A100:
    # after making async-reset capture-safe under CUDA graph replay, a narrow
    # bs4 high-FFT zone became consistently positive in vendor-relative checks.
    # Keep it explicitly measured and avoid extrapolating beyond the verified
    # square power-of-two region.
    if batch_size == 4 and channels >= 64 and height == width:
        if height == 512 and modes2 >= 64:
            return "write_low_only_async_reset"
        if height == 1024 and modes2 >= 32:
            return "write_low_only_async_reset"
    # Keep the same safe auto choice as the spectral-only path. The
    # full-spectrum workspace is reused across forwards and the cuFFT C2R
    # path does not preserve a guaranteed zeroed high-frequency region, so
    # `write_low_only` is not correctness-safe in steady state.
    return resolve_highk_scatter_impl(
        "auto",
        channels=channels,
        modes2=modes2,
        batch_size=batch_size,
    )


def resolve_skip_conv_impl(
    requested: str,
    *,
    out_channels: int,
    batch_size: int,
    overlap_skip: bool,
    has_skip_bias: bool,
    use_cufft_tail: bool,
) -> str:
    if requested != "auto":
        if requested not in {"functional", "aten_out", "cudnn_out_fused_bias", "mm_out", "bmm_out", "cublaslt_out"}:
            raise ValueError(f"Unsupported skip_conv_impl: {requested}")
        return requested
    if not has_skip_bias or not use_cufft_tail:
        return "functional"
    if out_channels <= 32:
        return "cudnn_out_fused_bias"
    if out_channels == 64:
        return "cudnn_out_fused_bias"
    if out_channels >= 128:
        return "cudnn_out_fused_bias"
    if overlap_skip and out_channels >= 64:
        return "cudnn_out_fused_bias"
    return "functional"


def select_highk_irfft_variant(
    *,
    in_channels: int,
    batch_size: int,
    height: int,
    width: int,
    modes2: int,
    device_name: str | None,
) -> str:
    if in_channels == 64:
        if device_name and "A100" in device_name:
            return "c64_wvec"
        return "default"
    if in_channels > 128:
        return "bigc_chunked_oc8"
    if in_channels != 128:
        return "default"
    # Current A100 retune shows the default c128 path dominates both
    # chunked_wvec128 and regblock_oc128 on the tested square negative region:
    # fft={256,512,1024}, batch={1,4,16}, modes2={16,32,64}. Keep auto simple
    # and conservative until a new c128 kernel beats it consistently.
    return "default"


def resolve_highk_irfft_variant(
    requested: str,
    *,
    in_channels: int,
    batch_size: int,
    height: int,
    width: int,
    modes2: int,
    device: torch.device | str,
) -> str:
    if requested != "auto":
        highk_variant_code(requested)
        return requested
    device_name = None
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            device_name = torch.cuda.get_device_name(device)
        except Exception:
            device_name = None
    return select_highk_irfft_variant(
        in_channels=in_channels,
        batch_size=batch_size,
        height=height,
        width=width,
        modes2=modes2,
        device_name=device_name,
    )


def select_native_library_skip_frontend_specialization(
    *,
    requested_gather_impl: str,
    batch_size: int,
    in_channels: int,
    out_channels: int,
    height: int,
    width: int,
    modes1: int,
    modes2: int,
    device_name: str | None,
) -> dict[str, str] | None:
    if requested_gather_impl != "auto":
        return None
    if device_name is None:
        return None
    if int(batch_size) != 1:
        return None
    if int(in_channels) != int(out_channels):
        return None
    if int(height) != 128 or int(width) != 128:
        return None
    if int(modes1) != int(modes2):
        return None
    if "2080 Ti" not in device_name:
        return None
    gather_map = {
        (32, 8): "tiled32x16",
        (32, 16): "generic",
        (64, 8): "tiled32x8_vec2",
        (64, 16): "tiled32x16",
        (64, 32): "tiled32x16",
        (128, 16): "tiled32x8_vec2",
    }
    gather_impl = gather_map.get((int(in_channels), int(modes2)))
    if gather_impl is None:
        return None
    return {
        "name": f"gemv_bs1__{gather_impl}",
        "gather_impl": gather_impl,
        "spectral_mul_impl": "gemv_bs1",
    }


def prepare_skip_weight_for_variant(skip_weight: torch.Tensor, variant: str) -> torch.Tensor:
    skip_weight_2d = skip_weight.reshape(skip_weight.shape[0], skip_weight.shape[1]).contiguous()
    if variant == "bigc_chunked_oc8_wpack":
        return skip_weight_2d.transpose(0, 1).contiguous()
    return skip_weight_2d


def highk_rfft2_low_mode_gather_batched_out(
    input: torch.Tensor,
    full_workspace: torch.Tensor,
    packed_out: torch.Tensor,
    modes1: int,
    modes2: int,
    gather_impl: str = "auto",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    resolved = resolve_highk_gather_impl(
        gather_impl,
        channels=int(input.shape[1]),
        modes2=int(modes2),
        height=int(input.shape[2]),
        width=int(input.shape[3]),
        batch_size=int(input.shape[0]),
    )
    return ext.highk_rfft2_low_mode_gather_batched_out(
        input,
        full_workspace,
        packed_out,
        int(modes1),
        int(modes2),
        highk_gather_impl_code(resolved),
    )


def highk_rfft2_full_out(
    input: torch.Tensor,
    full_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.highk_rfft2_full_out(
        input,
        full_workspace,
    )


def highk_rfft2_low_mode_store_callback_out(
    input: torch.Tensor,
    full_workspace: torch.Tensor,
    packed_out: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    function = _load_legacy_r2c_pack_function()
    device_index = input.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    stream_pointer = torch.cuda.current_stream(device=input.device).cuda_stream
    result = function(
        input.data_ptr(),
        full_workspace.data_ptr(),
        packed_out.data_ptr(),
        int(device_index),
        int(input.shape[0]),
        int(input.shape[1]),
        int(input.shape[2]),
        int(input.shape[3]),
        int(modes1),
        int(modes2),
        stream_pointer,
    )
    if int(result) != 0:
        raise RuntimeError(f"legacy cuFFT R2C pack callback failed with code {result}.")
    return packed_out


def rfft2_mode_major_bs1_out(
    input: torch.Tensor,
    mode_major_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.rfft2_mode_major_bs1_out(
        input,
        mode_major_workspace,
    )


def gather_mode_major_low_modes_bs1_out(
    mode_major_workspace: torch.Tensor,
    packed_out: torch.Tensor,
    height: int,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.gather_mode_major_low_modes_bs1_out(
        mode_major_workspace,
        packed_out,
        int(height),
        int(modes1),
        int(modes2),
    )


def highk_separable_rfft2_low_mode_gather_batched_out(
    input: torch.Tensor,
    row_workspace: torch.Tensor,
    height_workspace: torch.Tensor,
    packed_out: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.highk_separable_rfft2_low_mode_gather_batched_out(
        input,
        row_workspace,
        height_workspace,
        packed_out,
        int(modes1),
        int(modes2),
    )


def highk_separable_rfft2_low_mode_gather_batched_tiled_out(
    input: torch.Tensor,
    row_workspace: torch.Tensor,
    height_workspace: torch.Tensor,
    packed_out: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.highk_separable_rfft2_low_mode_gather_batched_tiled_out(
        input,
        row_workspace,
        height_workspace,
        packed_out,
        int(modes1),
        int(modes2),
    )


def highk_separable_rfft2_low_mode_mode_major_out(
    input: torch.Tensor,
    row_workspace: torch.Tensor,
    height_workspace: torch.Tensor,
    packed_out: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.highk_separable_rfft2_low_mode_mode_major_out(
        input,
        row_workspace,
        height_workspace,
        packed_out,
        int(modes1),
        int(modes2),
    )


def highk_gather_from_full_out(
    full_workspace: torch.Tensor,
    packed_out: torch.Tensor,
    modes1: int,
    modes2: int,
    gather_impl: str = "auto",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    resolved = resolve_highk_gather_impl(
        gather_impl,
        channels=int(full_workspace.shape[1]),
        modes2=int(modes2),
        height=int(full_workspace.shape[2]),
        width=int((full_workspace.shape[3] - 1) * 2),
        batch_size=int(full_workspace.shape[0]),
    )
    return ext.highk_gather_from_full_out(
        full_workspace,
        packed_out,
        int(modes1),
        int(modes2),
        highk_gather_impl_code(resolved),
    )


def highk_scatter_low_modes_batched_to_full_out(
    y_modes: torch.Tensor,
    full_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
    scatter_impl: str = "auto",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    resolved = resolve_highk_scatter_impl(
        scatter_impl,
        channels=int(y_modes.shape[2]),
        modes2=int(modes2),
        batch_size=int(y_modes.shape[1]),
    )
    return ext.highk_scatter_low_modes_batched_to_full_out(
        y_modes,
        full_workspace,
        int(modes1),
        int(modes2),
        highk_scatter_impl_code(resolved),
    )


def highk_scatter_irfft2_out(
    y_modes: torch.Tensor,
    full_workspace: torch.Tensor,
    output: torch.Tensor,
    modes1: int,
    modes2: int,
    scatter_impl: str = "auto",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    resolved = resolve_highk_scatter_impl(
        scatter_impl,
        channels=int(y_modes.shape[2]),
        modes2=int(modes2),
        batch_size=int(y_modes.shape[1]),
    )
    return ext.highk_scatter_irfft2_out(
        y_modes,
        full_workspace,
        output,
        int(modes1),
        int(modes2),
        highk_scatter_impl_code(resolved),
    )


def highk_scatter_irfft2_cb_out(
    y_modes_cb: torch.Tensor,
    full_workspace: torch.Tensor,
    output: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.highk_scatter_irfft2_cb_out(
        y_modes_cb,
        full_workspace,
        output,
        int(modes1),
        int(modes2),
    )


def highk_irfft2_from_full_out(
    full_workspace: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.highk_irfft2_from_full_out(
        full_workspace,
        output,
    )


def irfft2_mode_major_bs1_out(
    mode_major_workspace: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.irfft2_mode_major_bs1_out(
        mode_major_workspace,
        output,
    )


def scatter_mode_major_low_modes_bs1_out(
    packed_modes: torch.Tensor,
    mode_major_workspace: torch.Tensor,
    height: int,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.scatter_mode_major_low_modes_bs1_out(
        packed_modes,
        mode_major_workspace,
        int(height),
        int(modes1),
        int(modes2),
    )


def irfft2_mode_major_bs1_skip_bias_out(
    mode_major_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    skip_bias: torch.Tensor,
    *,
    apply_gelu: bool = True,
    tail_epilogue_impl: str = "flat",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.irfft2_mode_major_bs1_skip_bias_out(
        mode_major_workspace,
        skip_out,
        output,
        skip_bias,
        bool(apply_gelu),
        tail_epilogue_impl_code(tail_epilogue_impl),
    )


def pruned_height_cufft_width_skip_bias_out(
    y_modes: torch.Tensor,
    z_workspace: torch.Tensor,
    width_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    skip_bias: torch.Tensor,
    modes1: int,
    modes2: int,
    *,
    pruned_height_variant: str = "baseline",
    apply_gelu: bool = True,
    tail_epilogue_impl: str = "flat",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.pruned_height_cufft_width_skip_bias_out(
        y_modes,
        z_workspace,
        width_workspace,
        skip_out,
        output,
        skip_bias,
        int(modes1),
        int(modes2),
        pruned_ifft_height_variant_code(pruned_height_variant),
        bool(apply_gelu),
        tail_epilogue_impl_code(tail_epilogue_impl),
    )


def highk_separable_irfft2_from_modes_out(
    y_modes: torch.Tensor,
    height_workspace: torch.Tensor,
    width_workspace: torch.Tensor,
    output: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.highk_separable_irfft2_from_modes_out(
        y_modes,
        height_workspace,
        width_workspace,
        output,
        int(modes1),
        int(modes2),
    )


def highk_separable_irfft2_skip_out(
    y_modes: torch.Tensor,
    height_workspace: torch.Tensor,
    width_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    modes1: int,
    modes2: int,
    apply_gelu: bool = True,
    tail_epilogue_impl: str = "flat",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.highk_separable_irfft2_skip_out(
        y_modes,
        height_workspace,
        width_workspace,
        skip_out,
        output,
        int(modes1),
        int(modes2),
        bool(apply_gelu),
        tail_epilogue_impl_code(tail_epilogue_impl),
    )


def highk_separable_irfft2_skip_bias_out(
    y_modes: torch.Tensor,
    height_workspace: torch.Tensor,
    width_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    skip_bias: torch.Tensor,
    modes1: int,
    modes2: int,
    has_skip_bias: bool = True,
    apply_gelu: bool = True,
    tail_epilogue_impl: str = "flat",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    skip_bias_1d = skip_bias.reshape(-1).contiguous()
    return ext.highk_separable_irfft2_skip_bias_out(
        y_modes,
        height_workspace,
        width_workspace,
        skip_out,
        output,
        skip_bias_1d,
        int(modes1),
        int(modes2),
        bool(has_skip_bias and skip_bias_1d.numel() > 0),
        bool(apply_gelu),
        tail_epilogue_impl_code(tail_epilogue_impl),
    )


def highk_add_skip_gelu_out(
    output: torch.Tensor,
    skip_out: torch.Tensor,
    apply_gelu: bool = True,
    tail_epilogue_impl: str = "flat",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.highk_add_skip_gelu_out(
        output,
        skip_out,
        bool(apply_gelu),
        tail_epilogue_impl_code(tail_epilogue_impl),
    )


def highk_add_skip_bias_gelu_out(
    output: torch.Tensor,
    skip_out: torch.Tensor,
    skip_bias: torch.Tensor,
    apply_gelu: bool = True,
    tail_epilogue_impl: str = "flat",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    skip_bias_1d = skip_bias.reshape(-1).contiguous()
    return ext.highk_add_skip_bias_gelu_out(
        output,
        skip_out,
        skip_bias_1d,
        bool(skip_bias_1d.numel() > 0),
        bool(apply_gelu),
        tail_epilogue_impl_code(tail_epilogue_impl),
    )


def highk_scatter_irfft2_skip_out(
    y_modes: torch.Tensor,
    full_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    modes1: int,
    modes2: int,
    scatter_impl: str = "auto",
    apply_gelu: bool = True,
    tail_epilogue_impl: str = "flat",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    resolved = resolve_highk_scatter_impl(
        scatter_impl,
        channels=int(y_modes.shape[2]),
        modes2=int(modes2),
        batch_size=int(y_modes.shape[1]),
    )
    return ext.highk_scatter_irfft2_skip_out(
        y_modes,
        full_workspace,
        skip_out,
        output,
        int(modes1),
        int(modes2),
        highk_scatter_impl_code(resolved),
        bool(apply_gelu),
        tail_epilogue_impl_code(tail_epilogue_impl),
    )


def zero_non_low_modes_out(
    full_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.zero_non_low_modes_out(
        full_workspace,
        int(modes1),
        int(modes2),
    )


def highk_scatter_irfft2_skip_bias_out(
    y_modes: torch.Tensor,
    full_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    skip_bias: torch.Tensor,
    modes1: int,
    modes2: int,
    scatter_impl: str = "auto",
    apply_gelu: bool = True,
    tail_epilogue_impl: str = "flat",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    resolved = resolve_highk_scatter_impl(
        scatter_impl,
        channels=int(y_modes.shape[2]),
        modes2=int(modes2),
        batch_size=int(y_modes.shape[1]),
    )
    skip_bias_1d = skip_bias.reshape(-1).contiguous()
    return ext.highk_scatter_irfft2_skip_bias_out(
        y_modes,
        full_workspace,
        skip_out,
        output,
        skip_bias_1d,
        int(modes1),
        int(modes2),
        highk_scatter_impl_code(resolved),
        bool(skip_bias_1d.numel() > 0),
        bool(apply_gelu),
        tail_epilogue_impl_code(tail_epilogue_impl),
    )


def highk_scatter_irfft2_inplace_skip_bias_out(
    y_modes: torch.Tensor,
    full_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    skip_bias: torch.Tensor,
    modes1: int,
    modes2: int,
    apply_gelu: bool = True,
) -> torch.Tensor:
    """Experimental exact in-place cuFFT C2R plus pitched fused tail."""
    ext = load_native_spectral_extension()
    skip_bias_1d = skip_bias.reshape(-1).contiguous()
    if skip_bias_1d.numel() == 0:
        raise ValueError("in-place cuFFT C2R currently requires skip bias.")
    return ext.highk_scatter_irfft2_inplace_skip_bias_out(
        y_modes,
        full_workspace,
        skip_out,
        output,
        skip_bias_1d,
        int(modes1),
        int(modes2),
        bool(apply_gelu),
    )


def highk_scatter_irfft2_skip_bias_callback_out(
    y_modes: torch.Tensor,
    full_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    skip_bias: torch.Tensor,
    modes1: int,
    modes2: int,
    scatter_impl: str = "auto",
    apply_gelu: bool = True,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    resolved = resolve_highk_scatter_impl(
        scatter_impl,
        channels=int(y_modes.shape[2]),
        modes2=int(modes2),
        batch_size=int(y_modes.shape[1]),
    )
    skip_bias_1d = skip_bias.reshape(-1).contiguous()
    return ext.highk_scatter_irfft2_skip_bias_callback_out(
        y_modes,
        full_workspace,
        skip_out,
        output,
        skip_bias_1d,
        int(modes1),
        int(modes2),
        highk_scatter_impl_code(resolved),
        bool(skip_bias_1d.numel() > 0),
        bool(apply_gelu),
    )


def highk_irfft2_skip_bias_from_full_out(
    full_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    skip_bias: torch.Tensor,
    apply_gelu: bool = True,
    tail_epilogue_impl: str = "flat",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    skip_bias_1d = skip_bias.reshape(-1).contiguous()
    return ext.highk_irfft2_skip_bias_from_full_out(
        full_workspace,
        skip_out,
        output,
        skip_bias_1d,
        bool(skip_bias_1d.numel() > 0),
        bool(apply_gelu),
        tail_epilogue_impl_code(tail_epilogue_impl),
    )


def highk_irfft2_skip_bias_from_full_load_mask_out(
    full_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    skip_bias: torch.Tensor,
    modes1: int,
    modes2: int,
    apply_gelu: bool = True,
    tail_epilogue_impl: str = "flat",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    skip_bias_1d = skip_bias.reshape(-1).contiguous()
    return ext.highk_irfft2_skip_bias_from_full_load_mask_out(
        full_workspace,
        skip_out,
        output,
        skip_bias_1d,
        int(modes1),
        int(modes2),
        bool(skip_bias_1d.numel() > 0),
        bool(apply_gelu),
        tail_epilogue_impl_code(tail_epilogue_impl),
    )


def highk_direct_idft2_skip_out(
    y_modes: torch.Tensor,
    inv_h: torch.Tensor,
    inv_w_real: torch.Tensor,
    inv_w_imag: torch.Tensor,
    z_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    apply_gelu: bool = True,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.highk_direct_idft2_skip_out(
        y_modes,
        inv_h,
        inv_w_real,
        inv_w_imag,
        z_workspace,
        skip_out,
        output,
        bool(apply_gelu),
    )


def highk_pruned_inverse_fft_skip_out(
    y_modes: torch.Tensor,
    inv_h: torch.Tensor,
    z_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    apply_gelu: bool = True,
    pruned_ifft_height_variant: str = "auto",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    packed_kh = int(inv_h.shape[0])
    modes1 = packed_kh // 2
    resolved_variant = resolve_pruned_ifft_height_variant(
        pruned_ifft_height_variant,
        batch_size=int(y_modes.shape[1]),
        channels=int(y_modes.shape[2]),
        height=int(inv_h.shape[1]),
        modes1=modes1,
    )
    return ext.highk_pruned_inverse_fft_skip_out(
        y_modes,
        inv_h,
        z_workspace,
        skip_out,
        output,
        bool(apply_gelu),
        pruned_ifft_height_variant_code(resolved_variant),
    )


def highk_pruned_height_direct_width_skip_out(
    y_modes: torch.Tensor,
    inv_h: torch.Tensor,
    inv_w_real: torch.Tensor,
    inv_w_imag: torch.Tensor,
    z_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    apply_gelu: bool = True,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.highk_pruned_height_direct_width_skip_out(
        y_modes,
        inv_h,
        inv_w_real,
        inv_w_imag,
        z_workspace,
        skip_out,
        output,
        bool(apply_gelu),
    )


def highk_split_quad_pruned_inverse_fft_skip_out(
    y_modes: torch.Tensor,
    z_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    apply_gelu: bool = True,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.highk_split_quad_pruned_inverse_fft_skip_out(
        y_modes,
        z_workspace,
        skip_out,
        output,
        bool(apply_gelu),
    )


def width_idft_skip_conv_gelu_out(
    z_workspace: torch.Tensor,
    inv_w_real: torch.Tensor,
    inv_w_imag: torch.Tensor,
    input: torch.Tensor,
    skip_weight: torch.Tensor,
    skip_bias: torch.Tensor | None,
    output: torch.Tensor,
    apply_gelu: bool = True,
    has_bias: bool | None = None,
    variant: str = "default",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    if has_bias is None:
        has_bias = skip_bias is not None
    bias = skip_bias
    if bias is None:
        bias = torch.empty(0, device=input.device, dtype=torch.float32)
    return ext.width_idft_skip_conv_gelu_out(
        z_workspace,
        inv_w_real,
        inv_w_imag,
        input,
        skip_weight,
        bias,
        output,
        bool(apply_gelu),
        bool(has_bias),
        highk_variant_code(variant),
    )


def direct_rfft_gather_out(
    input: torch.Tensor,
    full_workspace: torch.Tensor,
    x_modes_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
    gather_impl: str = "auto",
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    resolved = resolve_highk_gather_impl(
        gather_impl,
        channels=int(input.shape[1]),
        modes2=int(modes2),
    )
    return ext.direct_rfft_gather_out(
        input,
        full_workspace,
        x_modes_workspace,
        int(modes1),
        int(modes2),
        highk_gather_impl_code(resolved),
    )


def direct_rfft_gather_cb_out(
    input: torch.Tensor,
    full_workspace: torch.Tensor,
    x_modes_cb_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_rfft_gather_cb_out(
        input,
        full_workspace,
        x_modes_cb_workspace,
        int(modes1),
        int(modes2),
    )


def direct_batched_complex_gemm_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemm_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
    )


def direct_batched_complex_gemm_cublas_strided_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemm_cublas_strided_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
    )


def direct_full_strided_cublas_batched_scatter_out(
    full_input_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    full_output_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
    zero_output: bool = True,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_full_strided_cublas_batched_scatter_out(
        full_input_workspace,
        packed_weight,
        full_output_workspace,
        int(modes1),
        int(modes2),
        bool(zero_output),
    )


def direct_batched_complex_gemv_cublas_strided_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_cublas_strided_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
    )


def direct_batched_complex_gemm_cublaslt_strided_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemm_cublaslt_strided_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
    )


def direct_batched_complex_gemm_cublaslt_strided_algo_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    algo_index: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemm_cublaslt_strided_algo_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        int(algo_index),
    )


def direct_batched_complex_gemm_bsmall_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemm_bsmall_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
    )


def direct_batched_complex_gemm_bsmall_oc4_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemm_bsmall_oc4_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
    )


def direct_batched_complex_gemm_bsmall_cb_out(
    x_modes_cb_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_cb_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemm_bsmall_cb_out(
        x_modes_cb_workspace,
        packed_weight,
        y_modes_cb_workspace,
    )


def direct_batched_complex_gemm_bsmall_warpgroup_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    modes_per_block: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemm_bsmall_warpgroup_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        int(modes_per_block),
    )


def lowrank_spectral_core_c64_r16_out(
    x_modes_workspace: torch.Tensor,
    factors_a: torch.Tensor,
    factors_b: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.lowrank_spectral_core_c64_r16_out(
        x_modes_workspace,
        factors_a,
        factors_b,
        y_modes_workspace,
    )


def fused_skip_conv_add_bias_gelu_nchw_out(
    input: torch.Tensor,
    skip_weight: torch.Tensor,
    skip_bias: torch.Tensor | None,
    output: torch.Tensor,
    apply_gelu: bool = True,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    skip_weight_2d = skip_weight.reshape(output.shape[1], input.shape[1]).contiguous()
    has_skip_bias = skip_bias is not None and skip_bias.numel() > 0
    if has_skip_bias:
        skip_bias_1d = skip_bias.reshape(-1).contiguous()
    else:
        skip_bias_1d = torch.empty((0,), device=input.device, dtype=torch.float32)
    return ext.fused_skip_conv_add_bias_gelu_nchw_out(
        input,
        skip_weight_2d,
        skip_bias_1d,
        output,
        bool(has_skip_bias),
        bool(apply_gelu),
    )


def direct_batched_complex_gemv_bs1_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
      )


def direct_batched_complex_gemv_bs1_oc1_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc1_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
    )


def direct_batched_complex_gemv_bs1_oc2_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc2_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
    )


def direct_batched_complex_gemv_bs1_oc2_cache_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    cache_policy: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc2_cache_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        int(cache_policy),
    )


def direct_batched_complex_gemv_bs1_oc2_cg_unroll_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    unroll_factor: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc2_cg_unroll_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        int(unroll_factor),
    )


def direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    unroll_factor: int,
    window_bytes: int,
    hit_ratio: float = 1.0,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        int(unroll_factor),
        int(window_bytes),
        float(hit_ratio),
    )


def direct_batched_complex_gemv_bs1_oc2_cg_u8_swizzle_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    mode_stride: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc2_cg_u8_swizzle_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        int(mode_stride),
    )


def configure_l2_persisting_window(
    tensor: torch.Tensor,
    requested_window_bytes: int,
    hit_ratio: float = 1.0,
) -> dict[str, object]:
    ext = load_native_spectral_extension()
    return dict(
        ext.configure_l2_persisting_window(
            tensor,
            int(requested_window_bytes),
            float(hit_ratio),
        )
    )


def configure_graph_l2_persisting_window(
    raw_graph_handle: int,
    tensor: torch.Tensor,
    requested_window_bytes: int,
    hit_ratio: float = 1.0,
) -> dict[str, object]:
    ext = load_native_spectral_extension()
    return dict(
        ext.configure_graph_l2_persisting_window(
            int(raw_graph_handle),
            tensor,
            int(requested_window_bytes),
            float(hit_ratio),
        )
    )


def clear_l2_persisting_window(
    tensor: torch.Tensor,
    reset_cache: bool = True,
) -> None:
    ext = load_native_spectral_extension()
    ext.clear_l2_persisting_window(tensor, bool(reset_cache))


def direct_batched_complex_gemv_bs1_oc2_cg_mode_group_out(
    x_modes_workspace: torch.Tensor,
    mode_group_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    mode_group: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc2_cg_mode_group_out(
        x_modes_workspace,
        mode_group_weight,
        y_modes_workspace,
        int(mode_group),
    )


def direct_batched_complex_gemv_bs1_oc2_cg_padded_out(
    x_modes_workspace: torch.Tensor,
    padded_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc2_cg_padded_out(
        x_modes_workspace,
        padded_weight,
        y_modes_workspace,
    )


def direct_batched_complex_gemv_bs1_oc2_cg_persistent_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    blocks_per_sm: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc2_cg_persistent_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        int(blocks_per_sm),
    )


def direct_batched_complex_gemv_bs1_oc2_cg_group_scatter_slab_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    full_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
    modes_per_block: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc2_cg_group_scatter_slab_out(
        x_modes_workspace,
        packed_weight,
        full_workspace,
        int(modes1),
        int(modes2),
        int(modes_per_block),
    )


def direct_batched_complex_gemv_bs1_oc4_t32_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    cache_policy: int = -1,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc4_t32_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        int(cache_policy),
    )


def direct_batched_complex_gemv_bs1_oc2_t32_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc2_t32_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
    )


def direct_batched_complex_gemv_bs1_oc4_modewarp_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    modes_per_block: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc4_modewarp_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        int(modes_per_block),
    )


def direct_batched_complex_gemv_bs1_warpk_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_warpk_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
    )


def direct_batched_complex_gemv_bs1_oc2_warpgroup_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    modes_per_block: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc2_warpgroup_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        int(modes_per_block),
    )


def direct_batched_complex_gemv_bs1_persistent_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    blocks_per_sm: int = 32,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_persistent_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        int(blocks_per_sm),
      )


def direct_batched_complex_gemv_bs1_splitk32_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_splitk32_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
      )


def direct_batched_complex_gemv_bs1_splitk8_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_splitk8_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
    )


def direct_batched_complex_gemv_bs1_splitk32_scatter_full_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    full_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_splitk32_scatter_full_out(
        x_modes_workspace,
        packed_weight,
        full_workspace,
        int(modes1),
        int(modes2),
    )


def direct_batched_complex_gemv_bs1_scatter_full_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    full_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_scatter_full_out(
        x_modes_workspace,
        packed_weight,
        full_workspace,
        int(modes1),
        int(modes2),
    )


def direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    full_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_out(
        x_modes_workspace,
        packed_weight,
        full_workspace,
        int(modes1),
        int(modes2),
    )


def gather_full_low_modes_mode_lane_bs1_out(
    full_workspace: torch.Tensor,
    mode_lane_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.gather_full_low_modes_mode_lane_bs1_out(
        full_workspace,
        mode_lane_workspace,
        int(modes1),
        int(modes2),
    )


def direct_mode_lane_complex_gemv_bs1_oc2_cg_scatter_slab_out(
    x_mode_lane: torch.Tensor,
    weight_mode_lane: torch.Tensor,
    full_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
    out_channel_tile: int = 32,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_mode_lane_complex_gemv_bs1_oc2_cg_scatter_slab_out(
        x_mode_lane,
        weight_mode_lane,
        full_workspace,
        int(modes1),
        int(modes2),
        int(out_channel_tile),
    )


def direct_full_gather_complex_gemv_bs1_out(
    full_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    y_modes_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_full_gather_complex_gemv_bs1_out(
        full_workspace,
        packed_weight,
        y_modes_workspace,
        int(modes1),
        int(modes2),
    )


def direct_full_gather_complex_gemv_bs1_scatter_full_out(
    full_in_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    full_out_workspace: torch.Tensor,
    modes1: int,
    modes2: int,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_full_gather_complex_gemv_bs1_scatter_full_out(
        full_in_workspace,
        packed_weight,
        full_out_workspace,
        int(modes1),
        int(modes2),
    )


def direct_batched_complex_gemv_bs1_transposed_out(
    x_modes_workspace: torch.Tensor,
    packed_weight_transposed: torch.Tensor,
    y_modes_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_batched_complex_gemv_bs1_transposed_out(
        x_modes_workspace,
        packed_weight_transposed,
        y_modes_workspace,
    )


def query_highk_gather_kernel_resources(
    *,
    gather_impl: str,
    channels: int,
    modes2: int,
) -> dict[str, object]:
    ext = load_native_spectral_extension()
    return dict(
        ext.query_highk_gather_kernel_resources(
            highk_gather_impl_code(gather_impl),
            int(channels),
            int(modes2),
        )
    )


def query_highk_scatter_kernel_resources(
    *,
    scatter_impl: str,
    batch_size: int,
    channels: int,
    height: int,
    width_half: int,
    modes1: int,
    modes2: int,
) -> dict[str, object]:
    ext = load_native_spectral_extension()
    return dict(
        ext.query_highk_scatter_kernel_resources(
            highk_scatter_impl_code(scatter_impl),
            int(batch_size),
            int(channels),
            int(height),
            int(width_half),
            int(modes1),
            int(modes2),
        )
    )


def query_highk_tail_kernel_resources(
    *,
    has_bias: bool,
    width: int,
    tail_epilogue_impl: str,
    rowvec_eligible: bool = True,
    vec4_eligible: bool = True,
) -> dict[str, object]:
    ext = load_native_spectral_extension()
    return dict(
        ext.query_highk_tail_kernel_resources(
            bool(has_bias),
            int(width),
            tail_epilogue_impl_code(tail_epilogue_impl),
            bool(rowvec_eligible),
            bool(vec4_eligible),
        )
    )


def query_direct_batched_complex_gemv_bs1_kernel_resources(
    *,
    in_channels: int,
    out_channels: int,
) -> dict[str, object]:
    ext = load_native_spectral_extension()
    return dict(
        ext.query_direct_batched_complex_gemv_bs1_kernel_resources(
            int(in_channels),
            int(out_channels),
        )
    )


def direct_idft_height_out(
    y_modes_workspace: torch.Tensor,
    inv_h: torch.Tensor,
    z_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_idft_height_out(
        y_modes_workspace,
        inv_h,
        z_workspace,
    )


def pruned_ifft_height_out(
    y_modes_workspace: torch.Tensor,
    inv_h: torch.Tensor,
    z_workspace: torch.Tensor,
    variant: str = "baseline",
    profile_cycles: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    resolved_profile = (
        profile_cycles
        if profile_cycles is not None
        else torch.empty(0, dtype=torch.int64, device=y_modes_workspace.device)
    )
    return ext.pruned_ifft_height_out(
        y_modes_workspace,
        inv_h,
        z_workspace,
        pruned_ifft_height_variant_code(variant),
        resolved_profile,
    )


def pruned_irfft_width_skip_out(
    z_workspace: torch.Tensor,
    skip_out: torch.Tensor,
    output: torch.Tensor,
    apply_gelu: bool = True,
    variant: str = "baseline",
    profile_cycles: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    resolved_profile = (
        profile_cycles
        if profile_cycles is not None
        else torch.empty(0, dtype=torch.int64, device=z_workspace.device)
    )
    return ext.pruned_irfft_width_skip_out(
        z_workspace,
        skip_out,
        output,
        bool(apply_gelu),
        pruned_ifft_width_variant_code(variant),
        resolved_profile,
    )


def direct_fused_cgemm_idft_height_out(
    x_modes_workspace: torch.Tensor,
    packed_weight: torch.Tensor,
    inv_h: torch.Tensor,
    z_workspace: torch.Tensor,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    return ext.direct_fused_cgemm_idft_height_out(
        x_modes_workspace,
        packed_weight,
        inv_h,
        z_workspace,
    )


def irfft_skip_cublaslt_epilogue_only_out(
    spectral_raw: torch.Tensor,
    x: torch.Tensor,
    skip_weight: torch.Tensor,
    skip_bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    apply_gelu: bool = True,
    allow_tf32: bool | None = None,
    workspace: torch.Tensor | None = None,
    sm_count_target: int | None = None,
) -> torch.Tensor:
    ext = load_native_spectral_extension()
    has_bias = skip_bias is not None
    bias = (
        skip_bias.reshape(-1).contiguous()
        if skip_bias is not None
        else torch.empty(1, device=x.device, dtype=torch.float32)
    )
    resolved_workspace = (
        workspace
        if workspace is not None
        else torch.empty(8 << 20, device=x.device, dtype=torch.uint8)
    )
    return ext.irfft_skip_cublaslt_epilogue_only_out(
        spectral_raw,
        x,
        skip_weight.reshape(skip_weight.shape[0], skip_weight.shape[1]).contiguous(),
        bias,
        output,
        resolved_workspace,
        bool(apply_gelu),
        has_bias,
        bool(resolve_matmul_allow_tf32(allow_tf32)),
        int(sm_count_target or 0),
    )


class NativeIrfftSkipEpilogueOnlyOp:
    def __init__(
        self,
        *,
        batch_size: int,
        in_channels: int,
        out_channels: int,
        height: int,
        width: int,
        device: torch.device | str = "cuda",
        highk_irfft_variant: str = "default",
    ) -> None:
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.height = int(height)
        self.width = int(width)
        self.highk_irfft_variant_requested = highk_irfft_variant
        self.highk_irfft_variant = resolve_highk_irfft_variant(
            highk_irfft_variant,
            in_channels=self.in_channels,
            batch_size=self.batch_size,
            height=self.height,
            width=self.width,
            modes2=min(self.width // 2 + 1, max(1, self.width // 8)),
            device=self.device,
        )
        self.ext = load_native_spectral_extension()
        self.output = torch.empty(
            (self.batch_size, self.out_channels, self.height, self.width),
            device=self.device,
            dtype=torch.float32,
        )

    def __call__(
        self,
        spectral_raw: torch.Tensor,
        x: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None = None,
        apply_gelu: bool = True,
    ) -> torch.Tensor:
        has_bias = skip_bias is not None
        bias = (
            skip_bias.reshape(-1).contiguous()
            if skip_bias is not None
            else torch.empty(1, device=x.device, dtype=torch.float32)
        )
        skip_weight_2d = prepare_skip_weight_for_variant(skip_weight, self.highk_irfft_variant)
        return self.ext.irfft_skip_epilogue_only_out(
            spectral_raw,
            x,
            skip_weight_2d,
            bias,
            self.output,
            bool(apply_gelu),
            has_bias,
            highk_variant_code(self.highk_irfft_variant),
        )


class NativeIrfftSkipCublasLtEpilogueOnlyOp:
    def __init__(
        self,
        *,
        batch_size: int,
        in_channels: int,
        out_channels: int,
        height: int,
        width: int,
        device: torch.device | str = "cuda",
        workspace_bytes: int = 8 << 20,
        allow_tf32: bool | None = None,
        sm_count_target: int | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.height = int(height)
        self.width = int(width)
        self.allow_tf32 = resolve_matmul_allow_tf32(allow_tf32)
        self.sm_count_target = None if sm_count_target is None else int(sm_count_target)
        if self.sm_count_target is not None and self.sm_count_target <= 0:
            raise ValueError("sm_count_target must be positive when provided.")
        self.output = torch.empty(
            (self.batch_size, self.out_channels, self.height, self.width),
            device=self.device,
            dtype=torch.float32,
        )
        self.zero = torch.zeros_like(self.output)
        self.workspace = torch.empty(
            int(workspace_bytes),
            device=self.device,
            dtype=torch.uint8,
        )
        self.last_epilogue_mode = "uninitialized"

    def __call__(
        self,
        spectral_raw: torch.Tensor,
        x: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None = None,
        apply_gelu: bool = True,
    ) -> torch.Tensor:
        def _run(
            *,
            run_bias: torch.Tensor | None,
            run_gelu: bool,
        ) -> torch.Tensor:
            return irfft_skip_cublaslt_epilogue_only_out(
                spectral_raw,
                x,
                skip_weight,
                run_bias,
                self.output,
                apply_gelu=run_gelu,
                allow_tf32=self.allow_tf32,
                workspace=self.workspace,
                sm_count_target=self.sm_count_target,
            )

        try:
            out = _run(run_bias=skip_bias, run_gelu=apply_gelu)
            self.last_epilogue_mode = "fused_gelu_bias" if (apply_gelu and skip_bias is not None) else (
                "fused_gelu" if apply_gelu else ("fused_bias" if skip_bias is not None else "fused_none")
            )
            return out
        except RuntimeError as exc:
            if "CUBLAS_STATUS_NOT_SUPPORTED" not in str(exc):
                raise

        if skip_bias is not None:
            try:
                out = _run(run_bias=skip_bias, run_gelu=False)
                self.last_epilogue_mode = "bias_only_then_tail_gelu" if apply_gelu else "fused_bias"
                if apply_gelu:
                    return highk_add_skip_gelu_out(out, self.zero, apply_gelu=True, tail_epilogue_impl="flat")
                return out
            except RuntimeError as exc:
                if "CUBLAS_STATUS_NOT_SUPPORTED" not in str(exc):
                    raise

        out = _run(run_bias=None, run_gelu=False)
        if skip_bias is not None:
            self.last_epilogue_mode = "plain_gemm_then_bias_gelu"
            return highk_add_skip_bias_gelu_out(
                out,
                self.zero,
                skip_bias,
                apply_gelu=apply_gelu,
                tail_epilogue_impl="flat",
            )
        self.last_epilogue_mode = "plain_gemm_then_gelu" if apply_gelu else "plain_gemm"
        if apply_gelu:
            return highk_add_skip_gelu_out(out, self.zero, apply_gelu=True, tail_epilogue_impl="flat")
        return out


class NativeHighKSpectralLibrarySkipOp:
    """
    Hybrid high-K path:
      native gather -> native complex BMM -> library 1x1 conv
      -> native inverse backend -> add + GELU

    This intentionally gives up the custom high-K skip-epilogue kernel and uses
    the vendor-optimized library path for the skip branch, which is currently
    much stronger for C>=128.
    """

    family_name = "native_highk_library_skip"

    def __init__(
        self,
        *,
        batch_size: int,
        in_channels: int,
        out_channels: int,
        basis: DFTBasis2D,
        device: torch.device | str = "cuda",
        highk_gather_impl: str = "auto",
        highk_scatter_impl: str = "auto",
        inverse_backend: str = "cufft_c2r",
        inverse_backend_policy: str = "fixed",
        inverse_selector_config: InverseSelectorConfig | None = None,
        pruned_ifft_height_variant: str = "auto",
        overlap_skip: bool = False,
        overlap_skip_stage: str = "early",
        skip_conv_impl: str = "auto",
        tail_epilogue_impl: str = "flat",
        spectral_mul_impl: str = "auto",
        cublaslt_algo_index: int | None = None,
        skip_mm_chunk_size: int | None = None,
        skip_cublaslt_sm_count_target: int | None = None,
        spectral_l2_persisting_window_bytes: int | None = None,
        rfft_store_callback: bool = False,
    ) -> None:
        if inverse_backend_policy == "direct":
            inverse_backend_policy = "fixed"
            inverse_backend = "direct_idft"
        elif inverse_backend_policy == "cuda_irfft2":
            inverse_backend_policy = "fixed"
            inverse_backend = "cufft_c2r"
        if inverse_backend == "auto":
            inverse_backend_policy = "auto"
            inverse_backend = "cufft_c2r"
        if inverse_backend not in {
            "cufft_c2r",
            "cufft_c2r_inplace",
            "cufft_c2r_store_callback",
            "cufft_c2r_defer_skip_tail",
            "direct_idft",
            "pruned_fft",
            "pruned_height_direct_width",
            "pruned_height_cufft_width",
            "split_quad_pruned_fft",
            "cufft_c2r_fused_skip_conv",
            "triton_width_fused_skip_conv",
            "triton_direct_fused_skip_conv",
            "triton_direct_fused_skip_conv_fixed",
        }:
            raise ValueError(f"Unsupported inverse backend: {inverse_backend}")
        if inverse_backend_policy not in {"fixed", "auto"}:
            raise ValueError(f"Unsupported inverse_backend_policy: {inverse_backend_policy}")
        if skip_conv_impl not in {"auto", "functional", "aten_out", "cudnn_out_fused_bias", "mm_out", "bmm_out", "cublaslt_out"}:
            raise ValueError(f"Unsupported skip_conv_impl: {skip_conv_impl}")
        if skip_conv_impl == "mm_out" and int(batch_size) != 1:
            raise ValueError("skip_conv_impl='mm_out' currently requires batch_size == 1.")
        if rfft_store_callback and int(batch_size) != 1:
            raise ValueError("rfft_store_callback currently requires batch_size == 1.")
        if overlap_skip_stage not in {
            "early",
            "after_rfft",
            "after_frontend",
            "after_frontend_spectral_priority",
            "spectral_first",
        }:
            raise ValueError(f"Unsupported overlap_skip_stage: {overlap_skip_stage}")
        if skip_mm_chunk_size is not None:
            if skip_conv_impl != "mm_out":
                raise ValueError("skip_mm_chunk_size requires skip_conv_impl='mm_out'.")
            if int(skip_mm_chunk_size) <= 0:
                raise ValueError("skip_mm_chunk_size must be positive.")
        if spectral_mul_impl not in {
            "auto",
            "gemm",
            "cublas_strided",
            "cublas_gemv_strided",
            "cublas_full_io",
            "cublas_full_io_load_mask",
            "cublas_full_io_parallel_zero",
            "cublaslt_strided",
            "bsmall",
            "bsmall_cb",
            "bsmall_oc4",
            "bsmall2",
            "bsmall4",
            "gemv_bs1",
            "gemv_bs1_oc1",
            "gemv_bs1_oc2",
            "gemv_bs1_oc2_cg",
            "gemv_bs1_oc2_cg_u1",
            "gemv_bs1_oc2_cg_u2",
            "gemv_bs1_oc2_cg_u8",
            "gemv_bs1_oc2_cg_u16",
            "gemv_bs1_oc2_cg_u32",
            "gemv_bs1_oc2_cg_u64",
            "gemv_bs1_oc2_cg_u128",
            "gemv_bs1_oc2_cg_u8_sw3",
            "gemv_bs1_oc2_cg_u8_sw5",
            "gemv_bs1_oc2_cg_u8_sw17",
            "gemv_bs1_oc2_cg_u8_sw65",
            "gemv_bs1_oc2_cg_u8_sw257",
            "gemv_bs1_oc2_cg_mgroup2",
            "gemv_bs1_oc2_cg_mgroup4",
            "gemv_bs1_oc2_cg_mgroup8",
            "gemv_bs1_oc2_cg_mgroup16",
            "gemv_bs1_oc2_cg_pad8",
            "gemv_bs1_oc2_cg_pad16",
            "gemv_bs1_oc2_cg_pad32",
            "gemv_bs1_oc2_cg_pad64",
            "gemv_bs1_oc2_cg_pad128",
            "gemv_bs1_oc2_cg_persist1",
            "gemv_bs1_oc2_cg_persist2",
            "gemv_bs1_oc2_cg_persist4",
            "gemv_bs1_oc2_cg_persist8",
            "gemv_bs1_oc2_cg_persist12",
            "gemv_bs1_oc2_cg_persist16",
            "gemv_bs1_oc2_cg_group2_direct",
            "gemv_bs1_oc2_cg_group4_direct",
            "gemv_bs1_oc2_cg_group8_direct",
            "gemv_bs1_oc2_cs",
            "gemv_bs1_oc2_cgp",
            "gemv_bs1_oc2_csp",
            "gemv_bs1_oc4t32",
            "gemv_bs1_oc4t32_cg",
            "gemv_bs1_oc4t32_cs",
            "gemv_bs1_oc2t32",
            "gemv_bs1_oc4mw2",
            "gemv_bs1_oc4mw4",
            "gemv_bs1_oc2wg2",
            "gemv_bs1_oc2wg4",
            "gemv_bs1_persistent",
            "gemv_bs1_splitk32",
            "gemv_bs1_splitk8",
            "gemv_bs1_scatter_full",
            "gemv_bs1_oc2_cg_scatter_slab",
            "gemv_bs1_mode_lane_direct",
            "gemv_bs1_mode_lane_direct_oc8",
            "gemv_bs1_mode_lane_direct_oc16",
            "gemv_bs1_mode_lane_direct_oc64",
            "gemv_bs1_splitk32_scatter_full",
            "gemv_bs1_fused_gather",
            "gemv_bs1_fused_gather_scatter_full",
            "gemv_bs1_transposed",
        }:
            raise ValueError(f"Unsupported spectral_mul_impl: {spectral_mul_impl}")
        if spectral_mul_impl in {"bsmall", "bsmall_cb", "bsmall_oc4", "bsmall2", "bsmall4"} and not (1 <= int(batch_size) <= 4):
            raise ValueError("spectral_mul_impl='bsmall' requires 1 <= batch_size <= 4.")
        if spectral_mul_impl in {
            "cublas_gemv_strided",
            "gemv_bs1",
            "gemv_bs1_oc1",
            "gemv_bs1_oc2",
            "gemv_bs1_oc2_cg",
            "gemv_bs1_oc2_cg_u1",
            "gemv_bs1_oc2_cg_u2",
            "gemv_bs1_oc2_cg_u8",
            "gemv_bs1_oc2_cg_u16",
            "gemv_bs1_oc2_cg_u32",
            "gemv_bs1_oc2_cg_u64",
            "gemv_bs1_oc2_cg_u128",
            "gemv_bs1_oc2_cg_u8_sw3",
            "gemv_bs1_oc2_cg_u8_sw5",
            "gemv_bs1_oc2_cg_u8_sw17",
            "gemv_bs1_oc2_cg_u8_sw65",
            "gemv_bs1_oc2_cg_u8_sw257",
            "gemv_bs1_oc2_cg_mgroup2",
            "gemv_bs1_oc2_cg_mgroup4",
            "gemv_bs1_oc2_cg_mgroup8",
            "gemv_bs1_oc2_cg_mgroup16",
            "gemv_bs1_oc2_cg_pad8",
            "gemv_bs1_oc2_cg_pad16",
            "gemv_bs1_oc2_cg_pad32",
            "gemv_bs1_oc2_cg_pad64",
            "gemv_bs1_oc2_cg_pad128",
            "gemv_bs1_oc2_cg_persist1",
            "gemv_bs1_oc2_cg_persist2",
            "gemv_bs1_oc2_cg_persist4",
            "gemv_bs1_oc2_cg_persist8",
            "gemv_bs1_oc2_cg_persist12",
            "gemv_bs1_oc2_cg_persist16",
            "gemv_bs1_oc2_cg_group2_direct",
            "gemv_bs1_oc2_cg_group4_direct",
            "gemv_bs1_oc2_cg_group8_direct",
            "gemv_bs1_oc2_cs",
            "gemv_bs1_oc2_cgp",
            "gemv_bs1_oc2_csp",
            "gemv_bs1_oc4t32",
            "gemv_bs1_oc4t32_cg",
            "gemv_bs1_oc4t32_cs",
            "gemv_bs1_oc2t32",
            "gemv_bs1_oc4mw2",
            "gemv_bs1_oc4mw4",
            "gemv_bs1_oc2wg2",
            "gemv_bs1_oc2wg4",
            "gemv_bs1_persistent",
            "gemv_bs1_splitk32",
            "gemv_bs1_splitk8",
            "gemv_bs1_scatter_full",
            "gemv_bs1_oc2_cg_scatter_slab",
            "gemv_bs1_oc2_cg_group2_direct",
            "gemv_bs1_oc2_cg_group4_direct",
            "gemv_bs1_oc2_cg_group8_direct",
            "gemv_bs1_mode_lane_direct",
            "gemv_bs1_mode_lane_direct_oc8",
            "gemv_bs1_mode_lane_direct_oc16",
            "gemv_bs1_mode_lane_direct_oc64",
            "gemv_bs1_splitk32_scatter_full",
            "gemv_bs1_fused_gather",
            "gemv_bs1_fused_gather_scatter_full",
            "gemv_bs1_transposed",
        } and int(batch_size) != 1:
            raise ValueError(f"spectral_mul_impl='{spectral_mul_impl}' requires batch_size == 1.")
        if cublaslt_algo_index is not None:
            if spectral_mul_impl != "cublaslt_strided":
                raise ValueError(
                    "cublaslt_algo_index requires spectral_mul_impl='cublaslt_strided'."
                )
            if int(cublaslt_algo_index) < 0:
                raise ValueError("cublaslt_algo_index must be non-negative.")
        tail_epilogue_impl_code(tail_epilogue_impl)
        self.basis = basis
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.height = int(basis.height)
        self.width = int(basis.width)
        self.modes1 = int(basis.modes1)
        self.modes2 = int(basis.modes2)
        self.packed_modes = 2 * self.modes1 * self.modes2
        self.highk_gather_impl_requested = highk_gather_impl
        self.highk_gather_impl = resolve_highk_gather_impl(
            highk_gather_impl,
            channels=self.in_channels,
            modes2=self.modes2,
        )
        self.highk_scatter_impl_requested = highk_scatter_impl
        self.highk_scatter_impl = resolve_highk_scatter_impl_library_skip(
            highk_scatter_impl,
            in_channels=self.in_channels,
            channels=self.out_channels,
            height=self.height,
            width=self.width,
            modes2=self.modes2,
            batch_size=self.batch_size,
        )
        self._use_async_reset_scatter = self.highk_scatter_impl == "write_low_only_async_reset"
        self.inverse_backend = inverse_backend
        self.inverse_backend_policy = inverse_backend_policy
        self.inverse_selector_config = inverse_selector_config or InverseSelectorConfig(default_backend="cufft_c2r")
        self.pruned_ifft_height_variant = pruned_ifft_height_variant
        self.overlap_skip = bool(overlap_skip)
        self.overlap_skip_stage = overlap_skip_stage
        self.skip_conv_impl = skip_conv_impl
        self.tail_epilogue_impl = tail_epilogue_impl
        self.spectral_mul_impl = spectral_mul_impl
        self.cublaslt_algo_index = (
            None if cublaslt_algo_index is None else int(cublaslt_algo_index)
        )
        self.skip_mm_chunk_size = (
            None if skip_mm_chunk_size is None else int(skip_mm_chunk_size)
        )
        self.skip_cublaslt_sm_count_target = (
            None
            if skip_cublaslt_sm_count_target is None
            else int(skip_cublaslt_sm_count_target)
        )
        if (
            self.skip_cublaslt_sm_count_target is not None
            and self.skip_cublaslt_sm_count_target <= 0
        ):
            raise ValueError("skip_cublaslt_sm_count_target must be positive.")
        self.spectral_l2_persisting_window_bytes = (
            None
            if spectral_l2_persisting_window_bytes is None
            else int(spectral_l2_persisting_window_bytes)
        )
        if (
            self.spectral_l2_persisting_window_bytes is not None
            and self.spectral_l2_persisting_window_bytes <= 0
        ):
            raise ValueError("spectral_l2_persisting_window_bytes must be positive.")
        self._l2_persisting_weight: torch.Tensor | None = None
        self._l2_persisting_weight_source_ptr: int | None = None
        self.last_l2_persisting_config: dict[str, object] | None = None
        self.last_l2_persisting_graph_config: dict[str, object] | None = None
        self.rfft_store_callback = bool(rfft_store_callback)
        self._skip_stream: torch.cuda.Stream | None = None
        self._spectral_stream: torch.cuda.Stream | None = None
        self._inverse_reset_stream: torch.cuda.Stream | None = None
        self._inverse_reset_events: list[torch.cuda.Event | None] = [None, None]
        self._inverse_workspace_cursor = 0
        self.last_inverse_selection: InverseSelectionResult | None = None
        self.last_resolved_pruned_ifft_height_variant: str | None = None
        self.last_frontend_specialization: str | None = None
        self.last_frontend_spectral_mul_path: str = "gemm"
        self.last_runtime_spectral_mul_impl: str = "gemm"
        self.last_runtime_gather_impl: str = self.highk_gather_impl
        self.last_runtime_scatter_impl: str = self.highk_scatter_impl
        self.last_runtime_inverse_backend: str = self.inverse_backend
        self.last_resolved_skip_conv_impl: str | None = None
        self.last_tail_has_bias_fused: bool = False
        self.last_use_cufft_tail: bool = False
        self.device_name: str | None = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                self.device_name = torch.cuda.get_device_name(self.device)
            except Exception:
                self.device_name = None

        width_half = self.width // 2 + 1
        self.full_workspace = torch.empty(
            (self.batch_size, self.in_channels, self.height, width_half),
            device=self.device,
            dtype=torch.complex64,
        )
        self.x_modes_workspace = torch.empty(
            (self.packed_modes, self.batch_size, self.in_channels),
            device=self.device,
            dtype=torch.complex64,
        )
        self.x_mode_lane_workspace: torch.Tensor | None = None
        self._mode_lane_weight_workspace: torch.Tensor | None = None
        self._mode_lane_weight_source_ptr: int | None = None
        self._mode_lane_weight_source_version: int | None = None
        self._padded_mode_weight_workspace: torch.Tensor | None = None
        self._padded_mode_weight_source_ptr: int | None = None
        self._padded_mode_weight_source_version: int | None = None
        self._padded_mode_weight_pad_complex: int | None = None
        self._mode_group_weight_workspace: torch.Tensor | None = None
        self._mode_group_weight_source_ptr: int | None = None
        self._mode_group_weight_source_version: int | None = None
        self._mode_group_weight_group: int | None = None
        if self.spectral_mul_impl.startswith("gemv_bs1_mode_lane_direct"):
            self.x_mode_lane_workspace = torch.empty(
                (2 * self.modes1, self.in_channels, self.modes2),
                device=self.device,
                dtype=torch.complex64,
            )
        self.y_modes_workspace = torch.empty(
            (self.packed_modes, self.batch_size, self.out_channels),
            device=self.device,
            dtype=torch.complex64,
        )
        self.x_modes_cb_workspace = None
        self.y_modes_cb_workspace = None
        if self.spectral_mul_impl == "bsmall_cb":
            self.x_modes_cb_workspace = torch.empty(
                (self.packed_modes, self.in_channels, self.batch_size),
                device=self.device,
                dtype=torch.complex64,
            )
            self.y_modes_cb_workspace = torch.empty(
                (self.packed_modes, self.out_channels, self.batch_size),
                device=self.device,
                dtype=torch.complex64,
            )
        self.z_workspace = torch.empty(
            (self.batch_size, self.out_channels, self.height, self.modes2),
            device=self.device,
            dtype=torch.complex64,
        )
        self.split_quad_z_workspace = None
        if self.inverse_backend == "split_quad_pruned_fft":
            self.split_quad_z_workspace = torch.empty(
                (self.batch_size, self.out_channels, 4, self.height // 2, self.modes2),
                device=self.device,
                dtype=torch.complex64,
            )
        self.inv_h = basis.inv_h.contiguous()
        self.inv_w_real = basis.inv_w_real.contiguous()
        self.inv_w_imag = basis.inv_w_imag.contiguous()
        inverse_workspace_shape = (self.batch_size, self.out_channels, self.height, width_half)
        self.inverse_workspace = torch.zeros(
            inverse_workspace_shape,
            device=self.device,
            dtype=torch.complex64,
        )
        self.inverse_workspaces = [
            self.inverse_workspace,
            torch.zeros(
                inverse_workspace_shape,
                device=self.device,
                dtype=torch.complex64,
            ),
        ]
        self.spectral_real_workspace = torch.empty(
            (self.batch_size, self.out_channels, self.height, self.width),
            device=self.device,
            dtype=torch.float32,
        )
        self.skip_workspace = torch.empty(
            (self.batch_size, self.out_channels, self.height, self.width),
            device=self.device,
            dtype=torch.float32,
        )
        self.skip_cublaslt_op = (
            NativeIrfftSkipCublasLtEpilogueOnlyOp(
                batch_size=self.batch_size,
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                height=self.height,
                width=self.width,
                device=self.device,
                allow_tf32=False,
                sm_count_target=self.skip_cublaslt_sm_count_target,
            )
            if self.skip_conv_impl == "cublaslt_out"
            else None
        )

    def _get_skip_stream(self) -> torch.cuda.Stream:
        if self._skip_stream is None:
            self._skip_stream = torch.cuda.Stream(device=self.device)
        return self._skip_stream

    def _get_spectral_stream(self) -> torch.cuda.Stream:
        if self._spectral_stream is None:
            # In the spectral-first overlap schedule, the dense low-mode
            # multiply is on the whole-layer critical path.  A high-priority
            # stream prevents the independently launched skip SGEMM from
            # claiming every SM before the spectral kernel becomes resident.
            self._spectral_stream = torch.cuda.Stream(device=self.device, priority=-1)
        return self._spectral_stream

    def _get_inverse_reset_stream(self) -> torch.cuda.Stream:
        if self._inverse_reset_stream is None:
            self._inverse_reset_stream = torch.cuda.Stream(device=self.device)
        return self._inverse_reset_stream

    def _runtime_scatter_impl(self) -> str:
        if self._use_async_reset_scatter:
            return "write_low_only"
        return self.highk_scatter_impl

    def _is_current_stream_capturing(self) -> bool:
        if self.device.type != "cuda":
            return False
        capture_query = getattr(torch.cuda, "is_current_stream_capturing", None)
        if capture_query is None:
            return False
        try:
            return bool(capture_query())
        except Exception:
            return False

    def _acquire_inverse_workspace(self, current_stream: torch.cuda.Stream) -> tuple[torch.Tensor, int | None]:
        if not self._use_async_reset_scatter:
            return self.inverse_workspace, None
        if self._is_current_stream_capturing():
            return self.inverse_workspace, -1
        index = self._inverse_workspace_cursor
        event = self._inverse_reset_events[index]
        if event is not None:
            current_stream.wait_event(event)
        self._inverse_workspace_cursor = (index + 1) % len(self.inverse_workspaces)
        return self.inverse_workspaces[index], index

    def _schedule_inverse_workspace_reset(
        self,
        *,
        current_stream: torch.cuda.Stream,
        workspace_index: int | None,
    ) -> None:
        if workspace_index is None:
            return
        if workspace_index < 0:
            self.inverse_workspace.zero_()
            return
        ready_event = torch.cuda.Event()
        ready_event.record(current_stream)
        reset_stream = self._get_inverse_reset_stream()
        with torch.cuda.stream(reset_stream):
            reset_stream.wait_event(ready_event)
            self.inverse_workspaces[workspace_index].zero_()
            done_event = torch.cuda.Event()
            done_event.record(reset_stream)
        self._inverse_reset_events[workspace_index] = done_event

    def prepare_mode_lane_weight(self, packed_weight: torch.Tensor) -> torch.Tensor:
        """Prepack a static inference weight for the mode-lane experiment."""
        if not self.spectral_mul_impl.startswith("gemv_bs1_mode_lane_direct"):
            raise RuntimeError("Mode-lane weight preparation requires its matching spectral implementation.")
        expected_shape = (self.packed_modes, self.in_channels, self.out_channels)
        if tuple(packed_weight.shape) != expected_shape:
            raise ValueError(
                f"packed_weight must have shape {expected_shape}, got {tuple(packed_weight.shape)}."
            )
        packed_weight = packed_weight.contiguous()
        self._mode_lane_weight_workspace = (
            packed_weight.view(
                2 * self.modes1,
                self.modes2,
                self.in_channels,
                self.out_channels,
            )
            .permute(0, 3, 2, 1)
            .contiguous()
        )
        self._mode_lane_weight_source_ptr = int(packed_weight.data_ptr())
        self._mode_lane_weight_source_version = int(packed_weight._version)
        return self._mode_lane_weight_workspace

    def _require_prepared_mode_lane_weight(self, packed_weight: torch.Tensor) -> torch.Tensor:
        if self._mode_lane_weight_workspace is None:
            raise RuntimeError(
                "Mode-lane spectral weight was not prepared. Call prepare_mode_lane_weight() before forward/capture."
            )
        if (
            self._mode_lane_weight_source_ptr != int(packed_weight.data_ptr())
            or self._mode_lane_weight_source_version != int(packed_weight._version)
        ):
            raise RuntimeError(
                "Mode-lane spectral weight source changed after preparation; repack outside the timed/captured forward."
            )
        return self._mode_lane_weight_workspace

    def prepare_padded_mode_weight(
        self,
        packed_weight: torch.Tensor,
        pad_complex: int,
    ) -> torch.Tensor:
        """Add an unused gap between static per-mode dense weight matrices."""
        if not self.spectral_mul_impl.startswith("gemv_bs1_oc2_cg_pad"):
            raise RuntimeError("Padded mode-weight preparation requires a padded OC2-CG implementation.")
        pad_complex = int(pad_complex)
        if pad_complex <= 0 or (pad_complex % 2) != 0:
            raise ValueError("pad_complex must be a positive even number.")
        expected_shape = (self.packed_modes, self.in_channels, self.out_channels)
        if tuple(packed_weight.shape) != expected_shape:
            raise ValueError(
                f"packed_weight must have shape {expected_shape}, got {tuple(packed_weight.shape)}."
            )
        packed_weight = packed_weight.contiguous()
        matrix_elements = self.in_channels * self.out_channels
        padded = torch.empty(
            (self.packed_modes, matrix_elements + pad_complex),
            device=packed_weight.device,
            dtype=packed_weight.dtype,
        )
        padded[:, :matrix_elements].copy_(packed_weight.view(self.packed_modes, matrix_elements))
        self._padded_mode_weight_workspace = padded
        self._padded_mode_weight_source_ptr = int(packed_weight.data_ptr())
        self._padded_mode_weight_source_version = int(packed_weight._version)
        self._padded_mode_weight_pad_complex = pad_complex
        return padded

    def prepare_mode_group_weight(
        self,
        packed_weight: torch.Tensor,
        mode_group: int,
    ) -> torch.Tensor:
        """Interleave static neighboring mode matrices by input-channel row."""
        mode_group = int(mode_group)
        expected_impl = f"gemv_bs1_oc2_cg_mgroup{mode_group}"
        if self.spectral_mul_impl != expected_impl:
            raise RuntimeError(
                f"Mode-group weight preparation requires {expected_impl!r}."
            )
        if mode_group not in {2, 4, 8, 16}:
            raise ValueError("mode_group must be one of 2, 4, 8, or 16.")
        expected_shape = (self.packed_modes, self.in_channels, self.out_channels)
        if tuple(packed_weight.shape) != expected_shape:
            raise ValueError(
                f"packed_weight must have shape {expected_shape}, got {tuple(packed_weight.shape)}."
            )
        if (self.packed_modes % mode_group) != 0:
            raise ValueError("packed mode count must be divisible by mode_group.")
        packed_weight = packed_weight.contiguous()
        grouped = (
            packed_weight.view(
                self.packed_modes // mode_group,
                mode_group,
                self.in_channels,
                self.out_channels,
            )
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        self._mode_group_weight_workspace = grouped
        self._mode_group_weight_source_ptr = int(packed_weight.data_ptr())
        self._mode_group_weight_source_version = int(packed_weight._version)
        self._mode_group_weight_group = mode_group
        return grouped

    def prepare_l2_persisting_weight(
        self,
        packed_weight: torch.Tensor,
        hit_ratio: float = 1.0,
    ) -> dict[str, object] | None:
        """Protect a static spectral-weight prefix across steady-state forwards."""
        if self.spectral_l2_persisting_window_bytes is None:
            return None
        packed_weight = packed_weight.contiguous()
        config = configure_l2_persisting_window(
            packed_weight,
            self.spectral_l2_persisting_window_bytes,
            hit_ratio,
        )
        self._l2_persisting_weight = packed_weight
        self._l2_persisting_weight_source_ptr = int(packed_weight.data_ptr())
        self.last_l2_persisting_config = config
        return config

    def _prepared_l2_window_bytes(self, packed_weight: torch.Tensor) -> int:
        if self.spectral_l2_persisting_window_bytes is None:
            raise RuntimeError("No persisting-L2 window was requested.")
        if (
            self._l2_persisting_weight is None
            or self._l2_persisting_weight_source_ptr != int(packed_weight.data_ptr())
            or self.last_l2_persisting_config is None
        ):
            raise RuntimeError(
                "prepare_l2_persisting_weight() must be called with the active packed weight "
                "before graph capture."
            )
        return int(self.last_l2_persisting_config["window_bytes"])

    def configure_l2_persisting_graph(
        self,
        raw_graph_handle: int,
        packed_weight: torch.Tensor,
        hit_ratio: float = 1.0,
    ) -> dict[str, object]:
        config = configure_graph_l2_persisting_window(
            raw_graph_handle,
            packed_weight,
            self._prepared_l2_window_bytes(packed_weight),
            hit_ratio,
        )
        self.last_l2_persisting_graph_config = config
        return config

    def cleanup(self) -> None:
        if self._l2_persisting_weight is None:
            return
        clear_l2_persisting_window(self._l2_persisting_weight, reset_cache=True)
        self._l2_persisting_weight = None
        self._l2_persisting_weight_source_ptr = None
        self.last_l2_persisting_config = None
        self.last_l2_persisting_graph_config = None

    def _require_prepared_mode_group_weight(
        self,
        packed_weight: torch.Tensor,
        mode_group: int,
    ) -> torch.Tensor:
        if self._mode_group_weight_workspace is None:
            raise RuntimeError(
                "Mode-group spectral weight was not prepared. Call prepare_mode_group_weight() before forward/capture."
            )
        if (
            self._mode_group_weight_source_ptr != int(packed_weight.data_ptr())
            or self._mode_group_weight_source_version != int(packed_weight._version)
            or self._mode_group_weight_group != int(mode_group)
        ):
            raise RuntimeError(
                "Mode-group weight source or group changed after preparation; repack outside the timed forward."
            )
        return self._mode_group_weight_workspace

    def _require_prepared_padded_mode_weight(
        self,
        packed_weight: torch.Tensor,
        pad_complex: int,
    ) -> torch.Tensor:
        if self._padded_mode_weight_workspace is None:
            raise RuntimeError(
                "Padded mode weight was not prepared. Call prepare_padded_mode_weight() before forward/capture."
            )
        if (
            self._padded_mode_weight_source_ptr != int(packed_weight.data_ptr())
            or self._padded_mode_weight_source_version != int(packed_weight._version)
            or self._padded_mode_weight_pad_complex != int(pad_complex)
        ):
            raise RuntimeError(
                "Padded mode-weight source or padding changed after preparation; repack outside the timed forward."
            )
        return self._padded_mode_weight_workspace

    def _prepare_skip_weight_4d(self, skip_weight: torch.Tensor) -> torch.Tensor:
        if skip_weight.dim() == 4:
            return skip_weight.contiguous()
        return skip_weight.reshape(self.out_channels, self.in_channels, 1, 1).contiguous()

    def _compute_skip_out(
        self,
        x: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None,
        resolved_skip_conv_impl: str,
        *,
        fuse_bias_in_epilogue: bool = False,
    ) -> torch.Tensor:
        skip_weight_4d = self._prepare_skip_weight_4d(skip_weight)
        if resolved_skip_conv_impl == "functional":
            return F.conv2d(x, skip_weight_4d, bias=skip_bias).contiguous()
        if resolved_skip_conv_impl == "aten_out":
            return torch.ops.aten.convolution.out(
                x,
                skip_weight_4d,
                skip_bias,
                [1, 1],
                [0, 0],
                [1, 1],
                False,
                [0, 0],
                1,
                out=self.skip_workspace,
            )
        if resolved_skip_conv_impl == "bmm_out":
            weight_batch = skip_weight_4d.reshape(1, self.out_channels, self.in_channels).expand(self.batch_size, -1, -1)
            torch.bmm(weight_batch, x.reshape(self.batch_size, self.in_channels, -1),
                      out=self.skip_workspace.reshape(self.batch_size, self.out_channels, -1))
            if skip_bias is not None and not fuse_bias_in_epilogue:
                self.skip_workspace.add_(skip_bias.reshape(1, -1, 1, 1))
            return self.skip_workspace
        if resolved_skip_conv_impl == "mm_out":
            skip_weight_2d = skip_weight.reshape(self.out_channels, self.in_channels).contiguous()
            x_2d = x.reshape(self.in_channels, self.height * self.width)
            skip_out_2d = self.skip_workspace.reshape(
                self.out_channels,
                self.height * self.width,
            )
            chunk_size = self.skip_mm_chunk_size
            if chunk_size is None or chunk_size >= self.height * self.width:
                torch.mm(skip_weight_2d, x_2d, out=skip_out_2d)
            else:
                for start in range(0, self.height * self.width, chunk_size):
                    end = min(self.height * self.width, start + chunk_size)
                    torch.mm(
                        skip_weight_2d,
                        x_2d[:, start:end],
                        out=skip_out_2d[:, start:end],
                    )
            return self.skip_workspace
        if resolved_skip_conv_impl == "cublaslt_out":
            if self.skip_cublaslt_op is None:
                raise RuntimeError("cublaslt_out skip operator was not prepared.")
            return self.skip_cublaslt_op(
                self.skip_cublaslt_op.zero,
                x,
                skip_weight,
                None,
                apply_gelu=False,
            )
        if resolved_skip_conv_impl != "cudnn_out_fused_bias":
            raise ValueError(f"Unsupported resolved skip conv impl: {resolved_skip_conv_impl}")
        return torch.ops.aten.cudnn_convolution.out(
            x,
            skip_weight_4d,
            [0, 0],
            [1, 1],
            [1, 1],
            1,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.allow_tf32,
            out=self.skip_workspace,
        )

    def _build_inverse_selection_spec(self, batch_size: int) -> InverseSelectionSpec:
        return InverseSelectionSpec(
            batch_size=int(batch_size),
            channels=self.out_channels,
            padded_height=self.height,
            padded_width=self.width,
            modes_h=self.modes1,
            modes_w=self.modes2,
        )

    def _should_use_bsmall_spectral_mul(self, batch_size: int) -> bool:
        batch = int(batch_size)
        if not (2 <= batch <= 4):
            return False
        # K16 is only profitable in a narrower bs4 output-channel region.
        if (
            batch == 4
            and self.height <= 256
            and self.width <= 256
            and self.modes1 == 16
            and self.modes2 == 16
            and self.in_channels in {32, 64, 128}
            and self.out_channels in {64, 128}
        ):
            return True
        # 2026-06-04 current-stream probes show bs4 low-FFT K32/K48/K64
        # benefits from bsmall across the measured C={32,64,128} grid.
        if (
            batch == 4
            and self.height <= 256
            and self.width <= 256
            and self.modes1 >= 32
            and self.modes2 >= 32
            and self.in_channels in {32, 64, 128}
            and self.out_channels in {32, 64, 128}
        ):
            return True
        if not (self.modes1 >= 48 and self.modes2 >= 48):
            return False
        if self.in_channels >= 64 and self.in_channels <= 256 and self.out_channels == 32:
            return True
        # Current-stream 2026-06-04 probes show bsmall is profitable for the
        # low-FFT square high-K rows below, but bs1 regresses and bs16 is not
        # supported by this kernel.
        return (
            batch == 4
            and self.height <= 256
            and self.width <= 256
            and self.in_channels == self.out_channels
            and self.in_channels in {64, 128}
        )

    def _resolve_inverse_selection(self, batch_size: int) -> InverseSelectionResult:
        spec = self._build_inverse_selection_spec(batch_size)
        if self.inverse_backend_policy == "auto":
            selection = select_native_highk_inverse_backend(spec, self.inverse_selector_config)
        else:
            selection = InverseSelectionResult(
                spec=spec,
                selected_backend=self.inverse_backend,
                selection_mode="configured_default",
                reason=f"native_inverse_fixed_{self.inverse_backend}",
        )
        self.last_inverse_selection = selection
        return selection

    def _run_resolved_inverse_backend(
        self,
        *,
        x: torch.Tensor,
        y_modes: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None,
        skip_out: torch.Tensor | None,
        exec_stream: torch.cuda.Stream,
        current_stream: torch.cuda.Stream | None,
        skip_stream: torch.cuda.Stream | None,
        inverse_workspace: torch.Tensor,
        inverse_workspace_index: int | None,
        runtime_scatter_impl: str,
        resolved_skip_conv_impl: str,
        resolved_inverse_backend: str,
        fuse_skip_bias_in_epilogue: bool,
        apply_gelu: bool,
    ) -> torch.Tensor:
        overlap_skip = current_stream is not None and skip_stream is not None
        if resolved_inverse_backend == "direct_idft":
            return highk_direct_idft2_skip_out(
                y_modes,
                self.inv_h,
                self.inv_w_real,
                self.inv_w_imag,
                self.z_workspace,
                skip_out,
                self.spectral_real_workspace,
                apply_gelu=apply_gelu,
            )
        if resolved_inverse_backend == "pruned_fft":
            self.last_resolved_pruned_ifft_height_variant = resolve_pruned_ifft_height_variant(
                self.pruned_ifft_height_variant,
                batch_size=int(x.shape[0]),
                channels=self.out_channels,
                height=self.height,
                modes1=self.modes1,
            )
            return highk_pruned_inverse_fft_skip_out(
                y_modes,
                self.inv_h,
                self.z_workspace,
                skip_out,
                self.spectral_real_workspace,
                apply_gelu=apply_gelu,
                pruned_ifft_height_variant=self.last_resolved_pruned_ifft_height_variant,
            )
        if resolved_inverse_backend == "split_quad_pruned_fft":
            if self.split_quad_z_workspace is None:
                raise RuntimeError("split_quad_pruned_fft workspace was not allocated.")
            self.last_resolved_pruned_ifft_height_variant = "split_quad"
            return highk_split_quad_pruned_inverse_fft_skip_out(
                y_modes,
                self.split_quad_z_workspace,
                skip_out,
                self.spectral_real_workspace,
                apply_gelu=apply_gelu,
            )
        self.last_resolved_pruned_ifft_height_variant = None
        if resolved_inverse_backend == "pruned_height_cufft_width":
            if overlap_skip:
                assert current_stream is not None
                assert skip_stream is not None
                current_stream.wait_stream(skip_stream)
            if skip_out is None:
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
            if skip_bias is None:
                raise RuntimeError("pruned_height_cufft_width currently requires skip bias.")
            self.last_resolved_pruned_ifft_height_variant = resolve_pruned_ifft_height_variant(
                self.pruned_ifft_height_variant,
                batch_size=int(x.shape[0]),
                channels=self.out_channels,
                height=self.height,
                modes1=self.modes1,
            )
            output = pruned_height_cufft_width_skip_bias_out(
                y_modes,
                self.z_workspace,
                inverse_workspace,
                skip_out,
                self.spectral_real_workspace,
                skip_bias,
                self.modes1,
                self.modes2,
                pruned_height_variant=self.last_resolved_pruned_ifft_height_variant,
                apply_gelu=apply_gelu,
                tail_epilogue_impl=self.tail_epilogue_impl,
            )
            self._schedule_inverse_workspace_reset(
                current_stream=exec_stream,
                workspace_index=inverse_workspace_index,
            )
            return output
        if resolved_inverse_backend == "pruned_height_direct_width":
            return highk_pruned_height_direct_width_skip_out(
                y_modes,
                self.inv_h,
                self.inv_w_real,
                self.inv_w_imag,
                self.z_workspace,
                skip_out,
                self.spectral_real_workspace,
                apply_gelu=apply_gelu,
            )
        if resolved_inverse_backend == "cufft_c2r_store_callback":
            if overlap_skip:
                assert current_stream is not None
                assert skip_stream is not None
                current_stream.wait_stream(skip_stream)
            if skip_out is None:
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
            if skip_bias is None:
                raise RuntimeError("cufft_c2r_store_callback currently requires skip bias.")
            output = highk_scatter_irfft2_skip_bias_callback_out(
                y_modes,
                inverse_workspace,
                skip_out,
                self.spectral_real_workspace,
                skip_bias,
                self.modes1,
                self.modes2,
                scatter_impl=runtime_scatter_impl,
                apply_gelu=apply_gelu,
            )
            self._schedule_inverse_workspace_reset(
                current_stream=exec_stream,
                workspace_index=inverse_workspace_index,
            )
            return output
        if resolved_inverse_backend == "cufft_c2r_inplace":
            if overlap_skip:
                assert current_stream is not None
                assert skip_stream is not None
                current_stream.wait_stream(skip_stream)
            if skip_out is None:
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
            if skip_bias is None:
                raise RuntimeError("cufft_c2r_inplace currently requires skip bias.")
            self.last_runtime_scatter_impl = "zero_full_inplace"
            return highk_scatter_irfft2_inplace_skip_bias_out(
                y_modes,
                inverse_workspace,
                skip_out,
                self.spectral_real_workspace,
                skip_bias,
                self.modes1,
                self.modes2,
                apply_gelu=apply_gelu,
            )
        if resolved_inverse_backend == "cufft_c2r_defer_skip_tail":
            if overlap_skip:
                spectral_real = highk_scatter_irfft2_out(
                    y_modes,
                    inverse_workspace,
                    self.spectral_real_workspace,
                    self.modes1,
                    self.modes2,
                    scatter_impl=runtime_scatter_impl,
                )
                assert current_stream is not None
                assert skip_stream is not None
                current_stream.wait_stream(skip_stream)
            else:
                spectral_real = highk_scatter_irfft2_out(
                    y_modes,
                    inverse_workspace,
                    self.spectral_real_workspace,
                    self.modes1,
                    self.modes2,
                    scatter_impl=runtime_scatter_impl,
                )
            if skip_out is None:
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
            if fuse_skip_bias_in_epilogue:
                assert skip_bias is not None
                self._schedule_inverse_workspace_reset(
                    current_stream=exec_stream,
                    workspace_index=inverse_workspace_index,
                )
                return highk_add_skip_bias_gelu_out(
                    spectral_real,
                    skip_out,
                    skip_bias,
                    apply_gelu=apply_gelu,
                    tail_epilogue_impl=self.tail_epilogue_impl,
                )
            self._schedule_inverse_workspace_reset(
                current_stream=exec_stream,
                workspace_index=inverse_workspace_index,
            )
            return highk_add_skip_gelu_out(
                spectral_real,
                skip_out,
                apply_gelu=apply_gelu,
                tail_epilogue_impl=self.tail_epilogue_impl,
            )
        if resolved_inverse_backend == "cufft_c2r_fused_skip_conv":
            spectral_real = highk_scatter_irfft2_out(
                y_modes,
                inverse_workspace,
                self.spectral_real_workspace,
                self.modes1,
                self.modes2,
                scatter_impl=runtime_scatter_impl,
            )
            self._schedule_inverse_workspace_reset(
                current_stream=exec_stream,
                workspace_index=inverse_workspace_index,
            )
            return fused_skip_conv_add_bias_gelu_nchw_out(
                x,
                skip_weight,
                skip_bias,
                spectral_real,
                apply_gelu=apply_gelu,
            )
        if overlap_skip:
            assert current_stream is not None
            assert skip_stream is not None
            assert skip_out is not None
            current_stream.wait_stream(skip_stream)
            if fuse_skip_bias_in_epilogue:
                assert skip_bias is not None
                output = highk_scatter_irfft2_skip_bias_out(
                    y_modes,
                    inverse_workspace,
                    skip_out,
                    self.spectral_real_workspace,
                    skip_bias,
                    self.modes1,
                    self.modes2,
                    scatter_impl=runtime_scatter_impl,
                    apply_gelu=apply_gelu,
                    tail_epilogue_impl=self.tail_epilogue_impl,
                )
                self._schedule_inverse_workspace_reset(
                    current_stream=exec_stream,
                    workspace_index=inverse_workspace_index,
                )
                return output
            output = highk_scatter_irfft2_skip_out(
                y_modes,
                inverse_workspace,
                skip_out,
                self.spectral_real_workspace,
                self.modes1,
                self.modes2,
                scatter_impl=runtime_scatter_impl,
                apply_gelu=apply_gelu,
                tail_epilogue_impl=self.tail_epilogue_impl,
            )
            self._schedule_inverse_workspace_reset(
                current_stream=exec_stream,
                workspace_index=inverse_workspace_index,
            )
            return output
        if fuse_skip_bias_in_epilogue:
            assert skip_bias is not None
            output = highk_scatter_irfft2_skip_bias_out(
                y_modes,
                inverse_workspace,
                skip_out,
                self.spectral_real_workspace,
                skip_bias,
                self.modes1,
                self.modes2,
                scatter_impl=runtime_scatter_impl,
                apply_gelu=apply_gelu,
                tail_epilogue_impl=self.tail_epilogue_impl,
            )
            self._schedule_inverse_workspace_reset(
                current_stream=exec_stream,
                workspace_index=inverse_workspace_index,
            )
            return output
        output = highk_scatter_irfft2_skip_out(
            y_modes,
            inverse_workspace,
            skip_out,
            self.spectral_real_workspace,
            self.modes1,
            self.modes2,
            scatter_impl=runtime_scatter_impl,
            apply_gelu=apply_gelu,
            tail_epilogue_impl=self.tail_epilogue_impl,
        )
        self._schedule_inverse_workspace_reset(
            current_stream=exec_stream,
            workspace_index=inverse_workspace_index,
        )
        return output

    def __call__(
        self,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None = None,
        apply_gelu: bool = True,
    ) -> torch.Tensor:
        exec_stream = torch.cuda.current_stream(device=x.device)
        inverse_selection = self._resolve_inverse_selection(int(x.shape[0]))
        resolved_inverse_backend = inverse_selection.selected_backend
        use_cufft_tail = resolved_inverse_backend in {
            "cufft_c2r",
            "cufft_c2r_inplace",
            "cufft_c2r_store_callback",
            "cufft_c2r_defer_skip_tail",
            "pruned_height_cufft_width",
        }
        inverse_workspace, inverse_workspace_index = self._acquire_inverse_workspace(exec_stream) if use_cufft_tail else (self.inverse_workspace, None)
        runtime_scatter_impl = self._runtime_scatter_impl()
        frontend_specialization = None
        self.last_frontend_specialization = None
        self.last_frontend_spectral_mul_path = "gemm"
        if use_cufft_tail:
            frontend_specialization = select_native_library_skip_frontend_specialization(
                requested_gather_impl=self.highk_gather_impl_requested,
                batch_size=int(x.shape[0]),
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                height=self.height,
                width=self.width,
                modes1=self.modes1,
                modes2=self.modes2,
                device_name=self.device_name,
            )
        runtime_gather_impl = self.highk_gather_impl
        runtime_spectral_mul_impl = "gemm"
        if frontend_specialization is not None:
            runtime_gather_impl = frontend_specialization["gather_impl"]
            self.last_frontend_specialization = frontend_specialization["name"]
            self.last_frontend_spectral_mul_path = frontend_specialization["spectral_mul_impl"]
            runtime_spectral_mul_impl = frontend_specialization["spectral_mul_impl"]
        if self.spectral_mul_impl == "auto" and self._should_use_bsmall_spectral_mul(int(x.shape[0])):
            runtime_spectral_mul_impl = "bsmall"
            self.last_frontend_specialization = "auto_bsmall_lowfft_highk"
            self.last_frontend_spectral_mul_path = "bsmall"
        if self.spectral_mul_impl != "auto":
            runtime_spectral_mul_impl = self.spectral_mul_impl
            self.last_frontend_specialization = f"forced_spectral_mul__{self.spectral_mul_impl}"
            self.last_frontend_spectral_mul_path = self.spectral_mul_impl
        if self.rfft_store_callback:
            runtime_gather_impl = "cufft_r2c_store_callback_pack"
            self.last_frontend_specialization = "cufft_r2c_store_callback_pack"
        overlap_skip = use_cufft_tail and self.overlap_skip and x.is_cuda
        resolved_skip_conv_impl = resolve_skip_conv_impl(
            self.skip_conv_impl,
            out_channels=self.out_channels,
            batch_size=int(x.shape[0]),
            overlap_skip=overlap_skip,
            has_skip_bias=skip_bias is not None,
            use_cufft_tail=use_cufft_tail,
        )
        fuse_skip_bias_in_epilogue = (
            resolved_skip_conv_impl in {"cudnn_out_fused_bias", "mm_out", "bmm_out", "cublaslt_out"}
            and use_cufft_tail
            and skip_bias is not None
        )
        self.last_runtime_gather_impl = runtime_gather_impl
        self.last_runtime_scatter_impl = runtime_scatter_impl
        self.last_runtime_spectral_mul_impl = runtime_spectral_mul_impl
        self.last_runtime_inverse_backend = resolved_inverse_backend
        self.last_resolved_skip_conv_impl = resolved_skip_conv_impl
        self.last_tail_has_bias_fused = bool(fuse_skip_bias_in_epilogue)
        self.last_use_cufft_tail = bool(use_cufft_tail)
        skip_out: torch.Tensor | None = None
        current_stream: torch.cuda.Stream | None = None
        skip_stream: torch.cuda.Stream | None = None
        defer_overlap_skip = overlap_skip and self.overlap_skip_stage != "early"
        if overlap_skip and not defer_overlap_skip:
            current_stream = torch.cuda.current_stream(device=x.device)
            skip_stream = self._get_skip_stream()
            skip_stream.wait_stream(current_stream)
            with torch.cuda.stream(skip_stream):
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )

        if runtime_spectral_mul_impl == "bsmall_cb":
            if not use_cufft_tail:
                raise RuntimeError("bsmall_cb requires a cuFFT C2R inverse tail.")
            if self.x_modes_cb_workspace is None or self.y_modes_cb_workspace is None:
                raise RuntimeError("bsmall_cb workspaces were not allocated.")
            x_modes_cb = direct_rfft_gather_cb_out(
                x.contiguous(),
                self.full_workspace,
                self.x_modes_cb_workspace,
                self.modes1,
                self.modes2,
            )
            y_modes_cb = direct_batched_complex_gemm_bsmall_cb_out(
                x_modes_cb,
                packed_weight,
                self.y_modes_cb_workspace,
            )
            spectral_real = highk_scatter_irfft2_cb_out(
                y_modes_cb,
                inverse_workspace,
                self.spectral_real_workspace,
                self.modes1,
                self.modes2,
            )
            if overlap_skip:
                assert current_stream is not None
                assert skip_stream is not None
                current_stream.wait_stream(skip_stream)
            if skip_out is None:
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
            self._schedule_inverse_workspace_reset(
                current_stream=exec_stream,
                workspace_index=inverse_workspace_index,
            )
            if fuse_skip_bias_in_epilogue:
                assert skip_bias is not None
                return highk_add_skip_bias_gelu_out(
                    spectral_real,
                    skip_out,
                    skip_bias,
                    apply_gelu=apply_gelu,
                    tail_epilogue_impl=self.tail_epilogue_impl,
                )
            return highk_add_skip_gelu_out(
                spectral_real,
                skip_out,
                apply_gelu=apply_gelu,
                tail_epilogue_impl=self.tail_epilogue_impl,
            )

        if runtime_spectral_mul_impl in {
            "cublas_full_io",
            "cublas_full_io_load_mask",
            "cublas_full_io_parallel_zero",
        }:
            highk_rfft2_full_out(
                x.contiguous(),
                self.full_workspace,
            )
            x_modes = None
        elif runtime_spectral_mul_impl.startswith("gemv_bs1_mode_lane_direct"):
            if self.x_mode_lane_workspace is None:
                raise RuntimeError("Mode-lane input workspace was not allocated.")
            highk_rfft2_full_out(
                x.contiguous(),
                self.full_workspace,
            )
            x_modes_mode_lane = gather_full_low_modes_mode_lane_bs1_out(
                self.full_workspace,
                self.x_mode_lane_workspace,
                self.modes1,
                self.modes2,
            )
            x_modes = None
            self.last_runtime_gather_impl = "mode_lane_contiguous"
        elif runtime_spectral_mul_impl == "gemv_bs1_fused_gather":
            highk_rfft2_full_out(
                x.contiguous(),
                self.full_workspace,
            )
            if overlap_skip and self.overlap_skip_stage in {"after_rfft", "after_frontend"}:
                current_stream = torch.cuda.current_stream(device=x.device)
                skip_stream = self._get_skip_stream()
                skip_stream.wait_stream(current_stream)
                with torch.cuda.stream(skip_stream):
                    skip_out = self._compute_skip_out(
                        x,
                        skip_weight,
                        skip_bias,
                        resolved_skip_conv_impl,
                        fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                    )
            y_modes = direct_full_gather_complex_gemv_bs1_out(
                self.full_workspace,
                packed_weight,
                self.y_modes_workspace,
                self.modes1,
                self.modes2,
            )
        elif runtime_spectral_mul_impl == "gemv_bs1_fused_gather_scatter_full":
            if not use_cufft_tail:
                raise RuntimeError("gemv_bs1_fused_gather_scatter_full requires a cuFFT C2R inverse tail.")
            highk_rfft2_full_out(
                x.contiguous(),
                self.full_workspace,
            )
            direct_full_gather_complex_gemv_bs1_scatter_full_out(
                self.full_workspace,
                packed_weight,
                inverse_workspace,
                self.modes1,
                self.modes2,
            )
            spectral_real = highk_irfft2_from_full_out(
                inverse_workspace,
                self.spectral_real_workspace,
            )
            if overlap_skip:
                assert current_stream is not None
                assert skip_stream is not None
                current_stream.wait_stream(skip_stream)
            if skip_out is None:
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
            self._schedule_inverse_workspace_reset(
                current_stream=exec_stream,
                workspace_index=inverse_workspace_index,
            )
            if fuse_skip_bias_in_epilogue:
                assert skip_bias is not None
                return highk_add_skip_bias_gelu_out(
                    spectral_real,
                    skip_out,
                    skip_bias,
                    apply_gelu=apply_gelu,
                    tail_epilogue_impl=self.tail_epilogue_impl,
                )
            return highk_add_skip_gelu_out(
                spectral_real,
                skip_out,
                apply_gelu=apply_gelu,
                tail_epilogue_impl=self.tail_epilogue_impl,
            )
        else:
            if self.rfft_store_callback:
                x_modes = highk_rfft2_low_mode_store_callback_out(
                    x.contiguous(),
                    self.full_workspace,
                    self.x_modes_workspace,
                    self.modes1,
                    self.modes2,
                )
            elif overlap_skip and self.overlap_skip_stage == "after_rfft":
                highk_rfft2_full_out(
                    x.contiguous(),
                    self.full_workspace,
                )
                current_stream = torch.cuda.current_stream(device=x.device)
                skip_stream = self._get_skip_stream()
                skip_stream.wait_stream(current_stream)
                with torch.cuda.stream(skip_stream):
                    skip_out = self._compute_skip_out(
                        x,
                        skip_weight,
                        skip_bias,
                        resolved_skip_conv_impl,
                        fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                    )
                x_modes = highk_gather_from_full_out(
                    self.full_workspace,
                    self.x_modes_workspace,
                    self.modes1,
                    self.modes2,
                    gather_impl=runtime_gather_impl,
                )
            else:
                x_modes = highk_rfft2_low_mode_gather_batched_out(
                    x.contiguous(),
                    self.full_workspace,
                    self.x_modes_workspace,
                    self.modes1,
                    self.modes2,
                    gather_impl=runtime_gather_impl,
                )
        if (
            overlap_skip
            and self.overlap_skip_stage in {"after_frontend", "after_frontend_spectral_priority"}
            and skip_out is None
        ):
            current_stream = torch.cuda.current_stream(device=x.device)
            skip_stream = self._get_skip_stream()
            skip_stream.wait_stream(current_stream)
            with torch.cuda.stream(skip_stream):
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
        spectral_first_overlap = overlap_skip and self.overlap_skip_stage == "spectral_first"
        priority_after_frontend_overlap = (
            overlap_skip and self.overlap_skip_stage == "after_frontend_spectral_priority"
        )
        if spectral_first_overlap or priority_after_frontend_overlap:
            # Enqueue the critical spectral multiply first on a high-priority
            # stream, then enqueue skip SGEMM on the caller stream.  The
            # previous after_frontend schedule launched skip first; on A100 a
            # large skip SGEMM could occupy all SMs for tens of microseconds
            # before the spectral kernel became resident, extending the
            # critical path despite the apparent overlap.
            spectral_stream = self._get_spectral_stream()
            spectral_stream.wait_stream(exec_stream)
            with torch.cuda.stream(spectral_stream):
                if runtime_spectral_mul_impl == "gemv_bs1_oc2":
                    y_modes = direct_batched_complex_gemv_bs1_oc2_out(
                        x_modes,
                        packed_weight,
                        self.y_modes_workspace,
                    )
                elif runtime_spectral_mul_impl == "gemv_bs1_oc2_cg":
                    y_modes = direct_batched_complex_gemv_bs1_oc2_cache_out(
                        x_modes,
                        packed_weight,
                        self.y_modes_workspace,
                        0,
                    )
                elif runtime_spectral_mul_impl in {"gemv_bs1_oc2_cg_u8", "gemv_bs1_oc2_cg_u64", "gemv_bs1_oc2_cg_u128"}:
                    unroll_code = int(runtime_spectral_mul_impl.rsplit("_u", 1)[1])
                    if self.spectral_l2_persisting_window_bytes is None:
                        y_modes = direct_batched_complex_gemv_bs1_oc2_cg_unroll_out(
                            x_modes,
                            packed_weight,
                            self.y_modes_workspace,
                            unroll_code,
                        )
                    else:
                        y_modes = direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out(
                            x_modes,
                            packed_weight,
                            self.y_modes_workspace,
                            8,
                            self._prepared_l2_window_bytes(packed_weight),
                        )
                elif runtime_spectral_mul_impl == "cublaslt_strided":
                    if self.cublaslt_algo_index is None:
                        y_modes = direct_batched_complex_gemm_cublaslt_strided_out(
                            x_modes,
                            packed_weight,
                            self.y_modes_workspace,
                        )
                    else:
                        y_modes = direct_batched_complex_gemm_cublaslt_strided_algo_out(
                            x_modes,
                            packed_weight,
                            self.y_modes_workspace,
                            self.cublaslt_algo_index,
                        )
                elif runtime_spectral_mul_impl == "gemm":
                    y_modes = direct_batched_complex_gemm_out(
                        x_modes,
                        packed_weight,
                        self.y_modes_workspace,
                    )
                else:
                    raise RuntimeError(
                        "spectral_first overlap currently supports only gemm, "
                        "cublaslt_strided, and gemv_bs1_oc2; got "
                        f"{runtime_spectral_mul_impl!r}."
                    )

            # In spectral_first mode, skip has not been launched yet.  In the
            # priority-after-frontend mode it already has a short head start
            # on the lower-priority skip stream; the high-priority spectral
            # stream prevents later skip CTAs from extending the critical
            # weight-streaming path.
            if spectral_first_overlap:
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
            exec_stream.wait_stream(spectral_stream)
            if spectral_first_overlap:
                current_stream = None
                skip_stream = None
        if runtime_spectral_mul_impl in {
            "cublas_full_io",
            "cublas_full_io_load_mask",
            "cublas_full_io_parallel_zero",
        }:
            inverse_zero_stream: torch.cuda.Stream | None = None
            if runtime_spectral_mul_impl == "cublas_full_io_parallel_zero":
                inverse_zero_stream = self._get_inverse_reset_stream()
                inverse_zero_stream.wait_stream(exec_stream)
                with torch.cuda.stream(inverse_zero_stream):
                    zero_non_low_modes_out(
                        inverse_workspace,
                        self.modes1,
                        self.modes2,
                    )
            direct_full_strided_cublas_batched_scatter_out(
                self.full_workspace,
                packed_weight,
                inverse_workspace,
                self.modes1,
                self.modes2,
                zero_output=runtime_spectral_mul_impl == "cublas_full_io",
            )
            if inverse_zero_stream is not None:
                exec_stream.wait_stream(inverse_zero_stream)
            if overlap_skip:
                assert current_stream is not None
                assert skip_stream is not None
                current_stream.wait_stream(skip_stream)
            if skip_out is None:
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
            if skip_bias is None:
                raise RuntimeError("cublas_full_io currently requires skip bias.")
            if runtime_spectral_mul_impl == "cublas_full_io_load_mask":
                output = highk_irfft2_skip_bias_from_full_load_mask_out(
                    inverse_workspace,
                    skip_out,
                    self.spectral_real_workspace,
                    skip_bias,
                    self.modes1,
                    self.modes2,
                    apply_gelu=apply_gelu,
                    tail_epilogue_impl=self.tail_epilogue_impl,
                )
            else:
                output = highk_irfft2_skip_bias_from_full_out(
                    inverse_workspace,
                    skip_out,
                    self.spectral_real_workspace,
                    skip_bias,
                    apply_gelu=apply_gelu,
                    tail_epilogue_impl=self.tail_epilogue_impl,
                )
                if runtime_spectral_mul_impl == "cublas_full_io":
                    self._schedule_inverse_workspace_reset(
                        current_stream=exec_stream,
                        workspace_index=inverse_workspace_index,
                    )
            return output
        if runtime_spectral_mul_impl in {
            "gemv_bs1_scatter_full",
            "gemv_bs1_oc2_cg_scatter_slab",
            "gemv_bs1_mode_lane_direct",
            "gemv_bs1_mode_lane_direct_oc8",
            "gemv_bs1_mode_lane_direct_oc16",
            "gemv_bs1_mode_lane_direct_oc64",
            "gemv_bs1_splitk32_scatter_full",
        }:
            if not use_cufft_tail:
                raise RuntimeError(f"{runtime_spectral_mul_impl} requires a cuFFT C2R inverse tail.")
            if runtime_spectral_mul_impl.startswith("gemv_bs1_oc2_cg_group"):
                modes_per_group = int(
                    runtime_spectral_mul_impl.split("_group", 1)[1].split("_", 1)[0]
                )
                direct_batched_complex_gemv_bs1_oc2_cg_group_scatter_slab_out(
                    x_modes,
                    packed_weight,
                    inverse_workspace,
                    self.modes1,
                    self.modes2,
                    modes_per_group,
                )
                self.last_runtime_scatter_impl = f"fused_oc2cg_group{modes_per_group}_direct_slab"
            elif runtime_spectral_mul_impl.startswith("gemv_bs1_mode_lane_direct"):
                mode_lane_weight = self._require_prepared_mode_lane_weight(packed_weight)
                mode_lane_oc_tile = {
                    "gemv_bs1_mode_lane_direct": 32,
                    "gemv_bs1_mode_lane_direct_oc8": 8,
                    "gemv_bs1_mode_lane_direct_oc16": 16,
                    "gemv_bs1_mode_lane_direct_oc64": 64,
                }[runtime_spectral_mul_impl]
                direct_mode_lane_complex_gemv_bs1_oc2_cg_scatter_slab_out(
                    x_modes_mode_lane,
                    mode_lane_weight,
                    inverse_workspace,
                    self.modes1,
                    self.modes2,
                    mode_lane_oc_tile,
                )
                self.last_runtime_scatter_impl = f"fused_mode_lane_direct_slab_oc{mode_lane_oc_tile}"
            elif runtime_spectral_mul_impl == "gemv_bs1_splitk32_scatter_full":
                direct_batched_complex_gemv_bs1_splitk32_scatter_full_out(
                    x_modes,
                    packed_weight,
                    inverse_workspace,
                    self.modes1,
                    self.modes2,
                )
            elif runtime_spectral_mul_impl == "gemv_bs1_oc2_cg_scatter_slab":
                direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_out(
                    x_modes,
                    packed_weight,
                    inverse_workspace,
                    self.modes1,
                    self.modes2,
                )
                self.last_runtime_scatter_impl = "fused_gemv_direct_slab"
            else:
                direct_batched_complex_gemv_bs1_scatter_full_out(
                    x_modes,
                    packed_weight,
                    inverse_workspace,
                    self.modes1,
                    self.modes2,
                )
            spectral_real = highk_irfft2_from_full_out(
                inverse_workspace,
                self.spectral_real_workspace,
            )
            if overlap_skip:
                assert current_stream is not None
                assert skip_stream is not None
                current_stream.wait_stream(skip_stream)
            if skip_out is None:
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
            self._schedule_inverse_workspace_reset(
                current_stream=exec_stream,
                workspace_index=inverse_workspace_index,
            )
            if fuse_skip_bias_in_epilogue:
                assert skip_bias is not None
                return highk_add_skip_bias_gelu_out(
                    spectral_real,
                    skip_out,
                    skip_bias,
                    apply_gelu=apply_gelu,
                    tail_epilogue_impl=self.tail_epilogue_impl,
                )
            return highk_add_skip_gelu_out(
                spectral_real,
                skip_out,
                apply_gelu=apply_gelu,
                tail_epilogue_impl=self.tail_epilogue_impl,
            )
        if spectral_first_overlap or priority_after_frontend_overlap:
            pass
        elif runtime_spectral_mul_impl == "gemv_bs1_fused_gather":
            pass
        elif runtime_spectral_mul_impl == "gemv_bs1":
            y_modes = direct_batched_complex_gemv_bs1_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        elif runtime_spectral_mul_impl == "gemv_bs1_oc1":
            y_modes = direct_batched_complex_gemv_bs1_oc1_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        elif runtime_spectral_mul_impl == "gemv_bs1_oc2":
            y_modes = direct_batched_complex_gemv_bs1_oc2_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        elif runtime_spectral_mul_impl.startswith("gemv_bs1_oc2_cg_pad"):
            pad_complex = int(runtime_spectral_mul_impl.rsplit("pad", 1)[1])
            padded_weight = self._require_prepared_padded_mode_weight(
                packed_weight,
                pad_complex,
            )
            y_modes = direct_batched_complex_gemv_bs1_oc2_cg_padded_out(
                x_modes,
                padded_weight,
                self.y_modes_workspace,
            )
        elif runtime_spectral_mul_impl.startswith("gemv_bs1_oc2_cg_mgroup"):
            mode_group = int(runtime_spectral_mul_impl.rsplit("mgroup", 1)[1])
            mode_group_weight = self._require_prepared_mode_group_weight(
                packed_weight,
                mode_group,
            )
            y_modes = direct_batched_complex_gemv_bs1_oc2_cg_mode_group_out(
                x_modes,
                mode_group_weight,
                self.y_modes_workspace,
                mode_group,
            )
        elif runtime_spectral_mul_impl.startswith("gemv_bs1_oc2_cg_u"):
            if "_sw" in runtime_spectral_mul_impl:
                mode_stride = int(runtime_spectral_mul_impl.rsplit("_sw", 1)[1])
                y_modes = direct_batched_complex_gemv_bs1_oc2_cg_u8_swizzle_out(
                    x_modes,
                    packed_weight,
                    self.y_modes_workspace,
                    mode_stride,
                )
            else:
                unroll_factor = int(runtime_spectral_mul_impl.rsplit("_u", 1)[1])
                if self.spectral_l2_persisting_window_bytes is None:
                    y_modes = direct_batched_complex_gemv_bs1_oc2_cg_unroll_out(
                        x_modes,
                        packed_weight,
                        self.y_modes_workspace,
                        unroll_factor,
                    )
                else:
                    y_modes = direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out(
                        x_modes,
                        packed_weight,
                        self.y_modes_workspace,
                        unroll_factor,
                        self._prepared_l2_window_bytes(packed_weight),
                    )
        elif runtime_spectral_mul_impl.startswith("gemv_bs1_oc2_cg_persist"):
            blocks_per_sm = int(runtime_spectral_mul_impl.rsplit("persist", 1)[1])
            y_modes = direct_batched_complex_gemv_bs1_oc2_cg_persistent_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
                blocks_per_sm,
            )
        elif runtime_spectral_mul_impl in {
            "gemv_bs1_oc2_cg",
            "gemv_bs1_oc2_cs",
            "gemv_bs1_oc2_cgp",
            "gemv_bs1_oc2_csp",
        }:
            cache_policy = {
                "gemv_bs1_oc2_cg": 0,
                "gemv_bs1_oc2_cs": 1,
                "gemv_bs1_oc2_cgp": 2,
                "gemv_bs1_oc2_csp": 3,
            }[runtime_spectral_mul_impl]
            y_modes = direct_batched_complex_gemv_bs1_oc2_cache_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
                cache_policy,
            )
        elif runtime_spectral_mul_impl in {
            "gemv_bs1_oc4t32",
            "gemv_bs1_oc4t32_cg",
            "gemv_bs1_oc4t32_cs",
        }:
            cache_policy = {
                "gemv_bs1_oc4t32": -1,
                "gemv_bs1_oc4t32_cg": 0,
                "gemv_bs1_oc4t32_cs": 1,
            }[runtime_spectral_mul_impl]
            y_modes = direct_batched_complex_gemv_bs1_oc4_t32_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
                cache_policy,
            )
        elif runtime_spectral_mul_impl == "gemv_bs1_oc2t32":
            y_modes = direct_batched_complex_gemv_bs1_oc2_t32_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        elif runtime_spectral_mul_impl in {"gemv_bs1_oc4mw2", "gemv_bs1_oc4mw4"}:
            y_modes = direct_batched_complex_gemv_bs1_oc4_modewarp_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
                2 if runtime_spectral_mul_impl.endswith("mw2") else 4,
            )
        elif runtime_spectral_mul_impl == "gemv_bs1_oc2wg2":
            y_modes = direct_batched_complex_gemv_bs1_oc2_warpgroup_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
                2,
            )
        elif runtime_spectral_mul_impl == "gemv_bs1_oc2wg4":
            y_modes = direct_batched_complex_gemv_bs1_oc2_warpgroup_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
                4,
            )
        elif runtime_spectral_mul_impl == "gemv_bs1_persistent":
            persistent_blocks_per_sm = 96 if self.out_channels <= 64 and self.packed_modes >= 4096 else 32
            y_modes = direct_batched_complex_gemv_bs1_persistent_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
                persistent_blocks_per_sm,
            )
        elif runtime_spectral_mul_impl == "gemv_bs1_splitk32":
            y_modes = direct_batched_complex_gemv_bs1_splitk32_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        elif runtime_spectral_mul_impl == "gemv_bs1_splitk8":
            y_modes = direct_batched_complex_gemv_bs1_splitk8_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        elif runtime_spectral_mul_impl == "bsmall":
            y_modes = direct_batched_complex_gemm_bsmall_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        elif runtime_spectral_mul_impl == "cublas_strided":
            y_modes = direct_batched_complex_gemm_cublas_strided_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        elif runtime_spectral_mul_impl == "cublas_gemv_strided":
            y_modes = direct_batched_complex_gemv_cublas_strided_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        elif runtime_spectral_mul_impl == "cublaslt_strided":
            if self.cublaslt_algo_index is None:
                y_modes = direct_batched_complex_gemm_cublaslt_strided_out(
                    x_modes,
                    packed_weight,
                    self.y_modes_workspace,
                )
            else:
                y_modes = direct_batched_complex_gemm_cublaslt_strided_algo_out(
                    x_modes,
                    packed_weight,
                    self.y_modes_workspace,
                    self.cublaslt_algo_index,
                )
        elif runtime_spectral_mul_impl == "bsmall_oc4":
            y_modes = direct_batched_complex_gemm_bsmall_oc4_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        elif runtime_spectral_mul_impl == "bsmall2":
            y_modes = direct_batched_complex_gemm_bsmall_warpgroup_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
                2,
            )
        elif runtime_spectral_mul_impl == "bsmall4":
            y_modes = direct_batched_complex_gemm_bsmall_warpgroup_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
                4,
            )
        elif runtime_spectral_mul_impl == "gemv_bs1_transposed":
            y_modes = direct_batched_complex_gemv_bs1_transposed_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        else:
            y_modes = direct_batched_complex_gemm_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        skip_weight_2d = skip_weight.reshape(self.out_channels, self.in_channels).contiguous()
        skip_bias_1d = None if skip_bias is None else skip_bias.reshape(-1).contiguous()
        if self.inverse_backend == "triton_direct_fused_skip_conv":
            return inverse_from_packed_modes_fused_skip_conv(
                y_modes,
                self.basis,
                x,
                skip_weight_2d,
                skip_bias_1d,
                apply_gelu,
            )
        if self.inverse_backend == "triton_direct_fused_skip_conv_fixed":
            return inverse_from_packed_modes_fused_skip_conv_fixed(
                y_modes,
                self.basis,
                x,
                skip_weight_2d,
                skip_bias_1d,
                apply_gelu,
            )
        if self.inverse_backend == "triton_width_fused_skip_conv":
            y_height = inverse_from_batched_modes_height(y_modes, self.basis)
            return inverse_from_packed_modes_width_fused_skip_conv(
                y_height,
                self.basis,
                x,
                skip_weight_2d,
                skip_bias_1d,
                apply_gelu,
            )
        if skip_out is None and resolved_inverse_backend != "cufft_c2r_defer_skip_tail":
            skip_out = self._compute_skip_out(
                x,
                skip_weight,
                skip_bias,
                resolved_skip_conv_impl,
                fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
            )
        return self._run_resolved_inverse_backend(
            x=x,
            y_modes=y_modes,
            skip_weight=skip_weight,
            skip_bias=skip_bias,
            skip_out=skip_out,
            exec_stream=exec_stream,
            current_stream=current_stream,
            skip_stream=skip_stream,
            inverse_workspace=inverse_workspace,
            inverse_workspace_index=inverse_workspace_index,
            runtime_scatter_impl=runtime_scatter_impl,
            resolved_skip_conv_impl=resolved_skip_conv_impl,
            resolved_inverse_backend=resolved_inverse_backend,
            fuse_skip_bias_in_epilogue=fuse_skip_bias_in_epilogue,
            apply_gelu=apply_gelu,
        )


class ExperimentalSeparableFFTLibrarySkipOp(NativeHighKSpectralLibrarySkipOp):
    """Experimental exact high-FFT path with separable/pruned FFT front and fused inverse-tail."""

    family_name = "experimental_separable_fft_library_skip"

    def __init__(
        self,
        *,
        batch_size: int,
        in_channels: int,
        out_channels: int,
        basis: DFTBasis2D,
        device: torch.device | str = "cuda",
        overlap_skip: bool = False,
        overlap_skip_stage: str = "early",
        skip_conv_impl: str = "auto",
        tail_epilogue_impl: str = "flat",
        spectral_mul_impl: str = "gemm",
        cublaslt_algo_index: int | None = None,
        full_fft_frontend: bool = False,
        spectral_l2_persisting_window_bytes: int | None = None,
    ) -> None:
        if spectral_mul_impl not in {"gemm", "cublaslt_strided", "bsmall", "bsmall2", "bsmall4", "gemv_bs1_oc2_cg_u8"}:
            raise ValueError(
                "ExperimentalSeparableFFTLibrarySkipOp supports spectral_mul_impl "
                f"'gemm', 'cublaslt_strided', or small-batch variants, got {spectral_mul_impl!r}."
            )
        if spectral_mul_impl in {"bsmall", "bsmall2", "bsmall4"} and not (1 <= int(batch_size) <= 4):
            raise ValueError(
                "ExperimentalSeparableFFTLibrarySkipOp small-batch spectral variants require 1 <= batch_size <= 4."
            )
        super().__init__(
            batch_size=batch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            basis=basis,
            device=device,
            highk_gather_impl="auto",
            highk_scatter_impl="auto",
            inverse_backend="cufft_c2r",
            inverse_backend_policy="fixed",
            overlap_skip=overlap_skip,
            overlap_skip_stage=overlap_skip_stage,
            skip_conv_impl=skip_conv_impl,
            tail_epilogue_impl=tail_epilogue_impl,
            spectral_mul_impl=spectral_mul_impl,
            cublaslt_algo_index=cublaslt_algo_index,
        )
        self.full_fft_frontend = full_fft_frontend
        self.spectral_l2_persisting_window_bytes = spectral_l2_persisting_window_bytes
        self.separable_fft_spectral_mul_impl = spectral_mul_impl
        self.separable_front_height_workspace = torch.empty(
            (self.batch_size, self.in_channels, self.modes2, self.height),
            device=self.device,
            dtype=torch.complex64,
        )
        self.separable_inverse_height_workspace = torch.empty(
            (self.batch_size, self.out_channels, self.modes2, self.height),
            device=self.device,
            dtype=torch.complex64,
        )
        self.separable_width_workspace = torch.empty(
            (self.batch_size, self.out_channels, self.height, self.width // 2 + 1),
            device=self.device,
            dtype=torch.complex64,
        )

    def __call__(
        self,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None = None,
        apply_gelu: bool = True,
    ) -> torch.Tensor:
        overlap_skip = self.overlap_skip and x.is_cuda
        resolved_skip_conv_impl = resolve_skip_conv_impl(
            self.skip_conv_impl,
            out_channels=self.out_channels,
            batch_size=int(x.shape[0]),
            overlap_skip=overlap_skip,
            has_skip_bias=skip_bias is not None,
            use_cufft_tail=True,
        )
        fuse_skip_bias_in_epilogue = (
            resolved_skip_conv_impl in {"cudnn_out_fused_bias", "mm_out"}
            and skip_bias is not None
        )
        self.last_frontend_specialization = "experimental_separable_fft"
        self.last_frontend_spectral_mul_path = self.separable_fft_spectral_mul_impl
        self.last_runtime_gather_impl = "separable_width_r2c_pruned_height_c2c"
        self.last_runtime_scatter_impl = "separable_pruned_height_width_c2r"
        self.last_runtime_spectral_mul_impl = self.separable_fft_spectral_mul_impl
        self.last_runtime_inverse_backend = "separable_fft_fused_tail"
        self.last_resolved_skip_conv_impl = resolved_skip_conv_impl
        self.last_tail_has_bias_fused = bool(fuse_skip_bias_in_epilogue)
        self.last_use_cufft_tail = True
        skip_out: torch.Tensor | None = None
        current_stream: torch.cuda.Stream | None = None
        skip_stream: torch.cuda.Stream | None = None
        defer_overlap_skip = overlap_skip and self.overlap_skip_stage == "after_frontend"
        if overlap_skip and not defer_overlap_skip:
            current_stream = torch.cuda.current_stream(device=x.device)
            skip_stream = self._get_skip_stream()
            skip_stream.wait_stream(current_stream)
            with torch.cuda.stream(skip_stream):
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )

        if self.full_fft_frontend:
            x_modes = highk_rfft2_low_mode_gather_batched_out(
                x.contiguous(), self.full_workspace, self.x_modes_workspace,
                self.modes1, self.modes2, gather_impl=self.highk_gather_impl,
            )
            self.last_runtime_gather_impl = "full_fft_then_selected_mode_gather"
        else:
            x_modes = highk_separable_rfft2_low_mode_gather_batched_out(
                x.contiguous(), self.full_workspace, self.separable_front_height_workspace,
                self.x_modes_workspace, self.modes1, self.modes2,
            )
        if defer_overlap_skip:
            current_stream = torch.cuda.current_stream(device=x.device)
            skip_stream = self._get_skip_stream()
            skip_stream.wait_stream(current_stream)
            with torch.cuda.stream(skip_stream):
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
        if self.separable_fft_spectral_mul_impl == "gemv_bs1_oc2_cg_u8":
            if self.spectral_l2_persisting_window_bytes is None:
                y_modes = direct_batched_complex_gemv_bs1_oc2_cg_unroll_out(
                    x_modes, packed_weight, self.y_modes_workspace, 8,
                )
            else:
                y_modes = direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out(
                    x_modes, packed_weight, self.y_modes_workspace, 8,
                    self._prepared_l2_window_bytes(packed_weight),
                )
        elif self.separable_fft_spectral_mul_impl == "cublaslt_strided":
            if self.cublaslt_algo_index is None:
                y_modes = direct_batched_complex_gemm_cublaslt_strided_out(
                    x_modes,
                    packed_weight,
                    self.y_modes_workspace,
                )
            else:
                y_modes = direct_batched_complex_gemm_cublaslt_strided_algo_out(
                    x_modes,
                    packed_weight,
                    self.y_modes_workspace,
                    self.cublaslt_algo_index,
                )
        elif self.separable_fft_spectral_mul_impl == "bsmall":
            y_modes = direct_batched_complex_gemm_bsmall_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        elif self.separable_fft_spectral_mul_impl == "bsmall2":
            y_modes = direct_batched_complex_gemm_bsmall_warpgroup_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
                2,
            )
        elif self.separable_fft_spectral_mul_impl == "bsmall4":
            y_modes = direct_batched_complex_gemm_bsmall_warpgroup_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
                4,
            )
        else:
            y_modes = direct_batched_complex_gemm_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        if overlap_skip:
            assert current_stream is not None
            assert skip_stream is not None
            current_stream.wait_stream(skip_stream)
        if skip_out is None:
            skip_out = self._compute_skip_out(
                x,
                skip_weight,
                skip_bias,
                resolved_skip_conv_impl,
                fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
            )
        if fuse_skip_bias_in_epilogue:
            assert skip_bias is not None
            return highk_separable_irfft2_skip_bias_out(
                y_modes,
                self.separable_inverse_height_workspace,
                self.separable_width_workspace,
                skip_out,
                self.spectral_real_workspace,
                skip_bias,
                self.modes1,
                self.modes2,
                has_skip_bias=True,
                apply_gelu=apply_gelu,
                tail_epilogue_impl=self.tail_epilogue_impl,
            )
        return highk_separable_irfft2_skip_out(
            y_modes,
            self.separable_inverse_height_workspace,
            self.separable_width_workspace,
            skip_out,
            self.spectral_real_workspace,
            self.modes1,
            self.modes2,
            apply_gelu=apply_gelu,
            tail_epilogue_impl=self.tail_epilogue_impl,
        )


class ExperimentalSeparableFrontNativeInverseOp(NativeHighKSpectralLibrarySkipOp):
    """Experimental path: separable/pruned R2C frontend plus current native inverse/tail."""

    family_name = "experimental_separable_front_native_inverse"

    def __init__(
        self,
        *,
        batch_size: int,
        in_channels: int,
        out_channels: int,
        basis: DFTBasis2D,
        device: torch.device | str = "cuda",
        highk_scatter_impl: str = "auto",
        inverse_backend: str = "cufft_c2r",
        inverse_backend_policy: str = "auto",
        overlap_skip: bool = False,
        overlap_skip_stage: str = "early",
        skip_conv_impl: str = "auto",
        tail_epilogue_impl: str = "flat",
        spectral_mul_impl: str = "gemm",
        cublaslt_algo_index: int | None = None,
        spectral_l2_persisting_window_bytes: int | None = None,
        frontend_layout: str = "contig_pack",
    ) -> None:
        if spectral_mul_impl not in {
            "gemm",
            "cublaslt_strided",
            "gemv_bs1_oc2_cg",
            "gemv_bs1_oc2_cg_u8",
        }:
            raise ValueError(
                "ExperimentalSeparableFrontNativeInverseOp supports spectral_mul_impl "
                "'gemm', 'cublaslt_strided', 'gemv_bs1_oc2_cg', or "
                f"'gemv_bs1_oc2_cg_u8', got {spectral_mul_impl!r}."
            )
        if spectral_mul_impl.startswith("gemv_bs1_oc2_cg") and int(batch_size) != 1:
            raise ValueError("OC2-CG separable frontend requires batch_size == 1.")
        if frontend_layout not in {"contig_pack", "contig_pack_tiled", "mode_major_copy", "full_fft"}:
            raise ValueError(f"Unsupported separable frontend_layout: {frontend_layout!r}.")
        super().__init__(
            batch_size=batch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            basis=basis,
            device=device,
            highk_gather_impl="auto",
            highk_scatter_impl=highk_scatter_impl,
            inverse_backend=inverse_backend,
            inverse_backend_policy=inverse_backend_policy,
            overlap_skip=overlap_skip,
            overlap_skip_stage=overlap_skip_stage,
            skip_conv_impl=skip_conv_impl,
            tail_epilogue_impl=tail_epilogue_impl,
            spectral_mul_impl=spectral_mul_impl,
            cublaslt_algo_index=cublaslt_algo_index,
            spectral_l2_persisting_window_bytes=spectral_l2_persisting_window_bytes,
        )
        self.separable_front_spectral_mul_impl = spectral_mul_impl
        self.separable_front_layout = frontend_layout
        self.separable_front_height_workspace = torch.empty(
            (self.batch_size, self.in_channels, self.modes2, self.height),
            device=self.device,
            dtype=torch.complex64,
        )

    def __call__(
        self,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None = None,
        apply_gelu: bool = True,
    ) -> torch.Tensor:
        exec_stream = torch.cuda.current_stream(device=x.device)
        inverse_selection = self._resolve_inverse_selection(int(x.shape[0]))
        resolved_inverse_backend = inverse_selection.selected_backend
        use_cufft_tail = resolved_inverse_backend in {
            "cufft_c2r",
            "cufft_c2r_inplace",
            "cufft_c2r_store_callback",
            "cufft_c2r_defer_skip_tail",
        }
        inverse_workspace, inverse_workspace_index = (
            self._acquire_inverse_workspace(exec_stream) if use_cufft_tail else (self.inverse_workspace, None)
        )
        runtime_scatter_impl = self._runtime_scatter_impl()
        overlap_skip = use_cufft_tail and self.overlap_skip and x.is_cuda
        resolved_skip_conv_impl = resolve_skip_conv_impl(
            self.skip_conv_impl,
            out_channels=self.out_channels,
            batch_size=int(x.shape[0]),
            overlap_skip=overlap_skip,
            has_skip_bias=skip_bias is not None,
            use_cufft_tail=use_cufft_tail,
        )
        fuse_skip_bias_in_epilogue = (
            resolved_skip_conv_impl in {"cudnn_out_fused_bias", "mm_out"}
            and use_cufft_tail
            and skip_bias is not None
        )
        self.last_frontend_specialization = (
            "experimental_separable_front_mode_major_copy"
            if self.separable_front_layout == "mode_major_copy"
            else (
                "experimental_separable_front_tiled_columns"
                if self.separable_front_layout == "contig_pack_tiled"
                else "experimental_separable_front_native_inverse"
            )
        )
        self.last_frontend_spectral_mul_path = self.separable_front_spectral_mul_impl
        self.last_runtime_gather_impl = (
            "separable_width_r2c_height_mode_major_copy"
            if self.separable_front_layout == "mode_major_copy"
            else (
                "separable_width_r2c_tiled_columns_pruned_height_c2c"
                if self.separable_front_layout == "contig_pack_tiled"
                else "separable_width_r2c_pruned_height_c2c"
            )
        )
        self.last_runtime_scatter_impl = runtime_scatter_impl
        self.last_runtime_spectral_mul_impl = self.separable_front_spectral_mul_impl
        self.last_runtime_inverse_backend = resolved_inverse_backend
        self.last_resolved_skip_conv_impl = resolved_skip_conv_impl
        self.last_tail_has_bias_fused = bool(fuse_skip_bias_in_epilogue)
        self.last_use_cufft_tail = bool(use_cufft_tail)
        skip_out: torch.Tensor | None = None
        current_stream: torch.cuda.Stream | None = None
        skip_stream: torch.cuda.Stream | None = None
        defer_overlap_skip = overlap_skip and self.overlap_skip_stage == "after_frontend"
        if overlap_skip and not defer_overlap_skip:
            current_stream = torch.cuda.current_stream(device=x.device)
            skip_stream = self._get_skip_stream()
            skip_stream.wait_stream(current_stream)
            with torch.cuda.stream(skip_stream):
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )

        if self.separable_front_layout == "full_fft":
            x_modes = highk_rfft2_low_mode_gather_batched_out(
                x.contiguous(), self.full_workspace, self.x_modes_workspace,
                self.modes1, self.modes2, gather_impl=self.highk_gather_impl,
            )
            self.last_runtime_gather_impl = "full_fft_then_selected_mode_gather"
            self.last_frontend_specialization = "full_fft_frontend_switch"
        elif self.separable_front_layout == "mode_major_copy":
            x_modes = highk_separable_rfft2_low_mode_mode_major_out(
                x.contiguous(),
                self.full_workspace,
                self.separable_front_height_workspace,
                self.x_modes_workspace,
                self.modes1,
                self.modes2,
            )
        elif self.separable_front_layout == "contig_pack_tiled":
            x_modes = highk_separable_rfft2_low_mode_gather_batched_tiled_out(
                x.contiguous(),
                self.full_workspace,
                self.separable_front_height_workspace,
                self.x_modes_workspace,
                self.modes1,
                self.modes2,
            )
        else:
            x_modes = highk_separable_rfft2_low_mode_gather_batched_out(
                x.contiguous(),
                self.full_workspace,
                self.separable_front_height_workspace,
                self.x_modes_workspace,
                self.modes1,
                self.modes2,
            )
        if defer_overlap_skip:
            current_stream = torch.cuda.current_stream(device=x.device)
            skip_stream = self._get_skip_stream()
            skip_stream.wait_stream(current_stream)
            with torch.cuda.stream(skip_stream):
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
        if self.separable_front_spectral_mul_impl == "cublaslt_strided":
            if self.cublaslt_algo_index is None:
                y_modes = direct_batched_complex_gemm_cublaslt_strided_out(
                    x_modes,
                    packed_weight,
                    self.y_modes_workspace,
                )
            else:
                y_modes = direct_batched_complex_gemm_cublaslt_strided_algo_out(
                    x_modes,
                    packed_weight,
                    self.y_modes_workspace,
                    self.cublaslt_algo_index,
                )
        elif self.separable_front_spectral_mul_impl == "gemv_bs1_oc2_cg":
            y_modes = direct_batched_complex_gemv_bs1_oc2_cache_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
                0,
            )
        elif self.separable_front_spectral_mul_impl == "gemv_bs1_oc2_cg_u8":
            if self.spectral_l2_persisting_window_bytes is None:
                y_modes = direct_batched_complex_gemv_bs1_oc2_cg_unroll_out(
                    x_modes,
                    packed_weight,
                    self.y_modes_workspace,
                    8,
                )
            else:
                y_modes = direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out(
                    x_modes,
                    packed_weight,
                    self.y_modes_workspace,
                    8,
                    self._prepared_l2_window_bytes(packed_weight),
                )
        else:
            y_modes = direct_batched_complex_gemm_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        if resolved_inverse_backend != "cufft_c2r_defer_skip_tail":
            if skip_out is None:
                skip_out = self._compute_skip_out(
                    x,
                    skip_weight,
                    skip_bias,
                    resolved_skip_conv_impl,
                    fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
                )
        return self._run_resolved_inverse_backend(
            x=x,
            y_modes=y_modes,
            skip_weight=skip_weight,
            skip_bias=skip_bias,
            skip_out=skip_out,
            exec_stream=exec_stream,
            current_stream=current_stream,
            skip_stream=skip_stream,
            inverse_workspace=inverse_workspace,
            inverse_workspace_index=inverse_workspace_index,
            runtime_scatter_impl=runtime_scatter_impl,
            resolved_skip_conv_impl=resolved_skip_conv_impl,
            resolved_inverse_backend=resolved_inverse_backend,
            fuse_skip_bias_in_epilogue=fuse_skip_bias_in_epilogue,
            apply_gelu=apply_gelu,
        )


class ExperimentalInverseDataflowV1Op(NativeHighKSpectralLibrarySkipOp):
    """
    Isolated branch holder for inverse-side dataflow reconstruction.

    The purpose of this family is structural: future work can replace the
    inverse-side lifecycle as one unit without mutating the current mainline
    library-skip family.
    """

    family_name = "experimental_inverse_dataflow_v1"

    def __init__(
        self,
        *,
        batch_size: int,
        in_channels: int,
        out_channels: int,
        basis: DFTBasis2D,
        device: torch.device | str = "cuda",
        highk_gather_impl: str = "auto",
        highk_scatter_impl: str = "auto",
        inverse_backend: str = "cufft_c2r",
        overlap_skip: bool = False,
        skip_conv_impl: str = "auto",
        tail_epilogue_impl: str = "flat",
    ) -> None:
        if inverse_backend == "auto":
            inverse_backend = "cufft_c2r"
        if inverse_backend not in {"cufft_c2r", "cufft_c2r_defer_skip_tail"}:
            raise ValueError(
                "ExperimentalInverseDataflowV1Op currently supports only "
                "'cufft_c2r' and 'cufft_c2r_defer_skip_tail'."
            )
        super().__init__(
            batch_size=batch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            basis=basis,
            device=device,
            highk_gather_impl=highk_gather_impl,
            highk_scatter_impl=highk_scatter_impl,
            inverse_backend=inverse_backend,
            inverse_backend_policy="fixed",
            inverse_selector_config=InverseSelectorConfig(default_backend=inverse_backend),
            pruned_ifft_height_variant="auto",
            overlap_skip=overlap_skip,
            skip_conv_impl=skip_conv_impl,
            tail_epilogue_impl=tail_epilogue_impl,
        )
        self._epilogue_op = NativeIrfftSkipCublasLtEpilogueOnlyOp(
            batch_size=batch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            height=int(basis.height),
            width=int(basis.width),
            device=device,
        )
        self.last_epilogue_mode = "uninitialized"
        self.last_inverse_dataflow_family = self.family_name
        self.last_inverse_dataflow_path = "cufft_c2r_then_cublaslt_skip_epilogue"

    def _resolve_inverse_selection(self, batch_size: int) -> InverseSelectionResult:
        spec = self._build_inverse_selection_spec(batch_size)
        selection = InverseSelectionResult(
            spec=spec,
            selected_backend="cufft_c2r_then_cublaslt_skip_epilogue",
            selection_mode="experimental_family_fixed",
            reason=f"{self.family_name}_cufft_c2r_then_cublaslt_skip_epilogue",
        )
        self.last_inverse_selection = selection
        self.last_inverse_dataflow_family = self.family_name
        self.last_inverse_dataflow_path = "cufft_c2r_then_cublaslt_skip_epilogue"
        return selection

    def _run_resolved_inverse_backend(
        self,
        *,
        x: torch.Tensor,
        y_modes: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None,
        skip_out: torch.Tensor | None,
        exec_stream: torch.cuda.Stream,
        current_stream: torch.cuda.Stream | None,
        skip_stream: torch.cuda.Stream | None,
        inverse_workspace: torch.Tensor,
        inverse_workspace_index: int | None,
        runtime_scatter_impl: str,
        resolved_skip_conv_impl: str,
        resolved_inverse_backend: str,
        fuse_skip_bias_in_epilogue: bool,
        apply_gelu: bool,
        ) -> torch.Tensor:
        self.last_inverse_dataflow_family = self.family_name
        self.last_inverse_dataflow_path = resolved_inverse_backend
        return super()._run_resolved_inverse_backend(
            x=x,
            y_modes=y_modes,
            skip_weight=skip_weight,
            skip_bias=skip_bias,
            skip_out=skip_out,
            exec_stream=exec_stream,
            current_stream=current_stream,
            skip_stream=skip_stream,
            inverse_workspace=inverse_workspace,
            inverse_workspace_index=inverse_workspace_index,
            runtime_scatter_impl=runtime_scatter_impl,
            resolved_skip_conv_impl=resolved_skip_conv_impl,
            resolved_inverse_backend=resolved_inverse_backend,
            fuse_skip_bias_in_epilogue=fuse_skip_bias_in_epilogue,
            apply_gelu=apply_gelu,
        )

    def __call__(
        self,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None = None,
        apply_gelu: bool = True,
    ) -> torch.Tensor:
        _ = self._resolve_inverse_selection(int(x.shape[0]))
        self.last_inverse_dataflow_family = self.family_name
        self.last_inverse_dataflow_path = "cufft_c2r_then_cublaslt_skip_epilogue"
        runtime_scatter_impl = self._runtime_scatter_impl()
        x_modes = highk_rfft2_low_mode_gather_batched_out(
            x.contiguous(),
            self.full_workspace,
            self.x_modes_workspace,
            self.modes1,
            self.modes2,
            gather_impl=self.highk_gather_impl,
        )
        y_modes = direct_batched_complex_gemm_out(
            x_modes,
            packed_weight,
            self.y_modes_workspace,
        )
        spectral_raw = highk_scatter_irfft2_out(
            y_modes,
            self.inverse_workspace,
            self.spectral_real_workspace,
            self.modes1,
            self.modes2,
            scatter_impl=runtime_scatter_impl,
        )
        output = self._epilogue_op(
            spectral_raw,
            x,
            skip_weight.reshape(skip_weight.shape[0], skip_weight.shape[1]).contiguous(),
            skip_bias=skip_bias,
            apply_gelu=apply_gelu,
        )
        self.last_epilogue_mode = self._epilogue_op.last_epilogue_mode
        return output


class ExperimentalVendorDataflowV2Op(NativeHighKSpectralLibrarySkipOp):
    """
    Isolated branch for vendor-adjacent FNO dataflow experiments.

    This family does not try to replace vendor FFT/GEMM kernels outright.
    Instead, it exposes the producer/consumer boundaries around them so we can
    measure which lifecycle compressions are worth keeping:
      - R2C -> low-mode gather/pack
      - scatter/C2R/tail fusion depth
      - alternative vendor-backed tail epilogues
    """

    family_name = "experimental_vendor_dataflow_v2"

    def __init__(
        self,
        *,
        batch_size: int,
        in_channels: int,
        out_channels: int,
        basis: DFTBasis2D,
        device: torch.device | str = "cuda",
        highk_gather_impl: str = "auto",
        highk_scatter_impl: str = "auto",
        frontend_dataflow: str = "fused_r2c_gather",
        spectral_mul_impl: str = "gemm",
        inverse_dataflow: str = "fused_scatter_irfft_skip",
        skip_conv_impl: str = "auto",
        tail_epilogue_impl: str = "flat",
    ) -> None:
        valid_frontend_dataflows = {
            "fused_r2c_gather",
            "split_r2c_then_gather",
        }
        valid_spectral_mul_impls = {
            "gemm",
            "gemv_bs1",
        }
        valid_inverse_dataflows = {
            "fused_scatter_irfft_skip",
            "scatter_irfft_then_tail",
            "split_scatter_irfft_then_tail",
            "scatter_irfft_then_cublaslt_skip",
        }
        if frontend_dataflow not in valid_frontend_dataflows:
            raise ValueError(
                f"Unsupported frontend_dataflow: {frontend_dataflow}. "
                f"Expected one of {sorted(valid_frontend_dataflows)}."
            )
        if spectral_mul_impl not in valid_spectral_mul_impls:
            raise ValueError(
                f"Unsupported spectral_mul_impl: {spectral_mul_impl}. "
                f"Expected one of {sorted(valid_spectral_mul_impls)}."
            )
        if spectral_mul_impl == "gemv_bs1" and int(batch_size) != 1:
            raise ValueError("spectral_mul_impl='gemv_bs1' requires batch_size == 1.")
        if inverse_dataflow not in valid_inverse_dataflows:
            raise ValueError(
                f"Unsupported inverse_dataflow: {inverse_dataflow}. "
                f"Expected one of {sorted(valid_inverse_dataflows)}."
            )
        super().__init__(
            batch_size=batch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            basis=basis,
            device=device,
            highk_gather_impl=highk_gather_impl,
            highk_scatter_impl=highk_scatter_impl,
            inverse_backend="cufft_c2r",
            inverse_backend_policy="fixed",
            inverse_selector_config=InverseSelectorConfig(default_backend="cufft_c2r"),
            pruned_ifft_height_variant="auto",
            overlap_skip=False,
            skip_conv_impl=skip_conv_impl,
            tail_epilogue_impl=tail_epilogue_impl,
        )
        self.frontend_dataflow = frontend_dataflow
        self.spectral_mul_impl = spectral_mul_impl
        self.inverse_dataflow = inverse_dataflow
        self._cublaslt_epilogue_op = NativeIrfftSkipCublasLtEpilogueOnlyOp(
            batch_size=batch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            height=int(basis.height),
            width=int(basis.width),
            device=device,
        )
        self.last_frontend_dataflow_path = frontend_dataflow
        self.last_inverse_dataflow_path = inverse_dataflow
        self.last_epilogue_mode = "uninitialized"
        self.last_spectral_mul_path = spectral_mul_impl

    def _resolve_inverse_selection(self, batch_size: int) -> InverseSelectionResult:
        spec = self._build_inverse_selection_spec(batch_size)
        selection = InverseSelectionResult(
            spec=spec,
            selected_backend=self.inverse_dataflow,
            selection_mode="experimental_family_fixed",
            reason=(
                f"{self.family_name}__{self.frontend_dataflow}"
                f"__{self.spectral_mul_impl}__{self.inverse_dataflow}"
            ),
        )
        self.last_inverse_selection = selection
        self.last_frontend_dataflow_path = self.frontend_dataflow
        self.last_inverse_dataflow_path = self.inverse_dataflow
        return selection

    def _extract_x_modes(self, x: torch.Tensor) -> torch.Tensor:
        self.last_frontend_dataflow_path = self.frontend_dataflow
        if self.frontend_dataflow == "fused_r2c_gather":
            return highk_rfft2_low_mode_gather_batched_out(
                x.contiguous(),
                self.full_workspace,
                self.x_modes_workspace,
                self.modes1,
                self.modes2,
                gather_impl=self.highk_gather_impl,
            )
        full = highk_rfft2_full_out(
            x.contiguous(),
            self.full_workspace,
        )
        return highk_gather_from_full_out(
            full,
            self.x_modes_workspace,
            self.modes1,
            self.modes2,
            gather_impl=self.highk_gather_impl,
        )

    def _compute_skip_out_for_vendor_tail(
        self,
        x: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None,
    ) -> tuple[torch.Tensor, str, bool]:
        resolved_skip_conv_impl = resolve_skip_conv_impl(
            self.skip_conv_impl,
            out_channels=self.out_channels,
            batch_size=int(x.shape[0]),
            overlap_skip=False,
            has_skip_bias=skip_bias is not None,
            use_cufft_tail=True,
        )
        fuse_skip_bias_in_epilogue = (
            resolved_skip_conv_impl == "cudnn_out_fused_bias"
            and skip_bias is not None
        )
        skip_out = self._compute_skip_out(
            x,
            skip_weight,
            skip_bias,
            resolved_skip_conv_impl,
            fuse_bias_in_epilogue=fuse_skip_bias_in_epilogue,
        )
        return skip_out, resolved_skip_conv_impl, fuse_skip_bias_in_epilogue

    def _run_inverse_dataflow(
        self,
        *,
        x: torch.Tensor,
        y_modes: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None,
        apply_gelu: bool,
        exec_stream: torch.cuda.Stream,
    ) -> torch.Tensor:
        self.last_inverse_dataflow_path = self.inverse_dataflow
        inverse_workspace, inverse_workspace_index = self._acquire_inverse_workspace(exec_stream)
        runtime_scatter_impl = self._runtime_scatter_impl()

        if self.inverse_dataflow == "scatter_irfft_then_cublaslt_skip":
            spectral_real = highk_scatter_irfft2_out(
                y_modes,
                inverse_workspace,
                self.spectral_real_workspace,
                self.modes1,
                self.modes2,
                scatter_impl=runtime_scatter_impl,
            )
            self._schedule_inverse_workspace_reset(
                current_stream=exec_stream,
                workspace_index=inverse_workspace_index,
            )
            out = self._cublaslt_epilogue_op(
                spectral_real,
                x,
                skip_weight.reshape(skip_weight.shape[0], skip_weight.shape[1]).contiguous(),
                skip_bias=skip_bias,
                apply_gelu=apply_gelu,
            )
            self.last_epilogue_mode = self._cublaslt_epilogue_op.last_epilogue_mode
            return out

        skip_out, _, fuse_skip_bias_in_epilogue = self._compute_skip_out_for_vendor_tail(
            x,
            skip_weight,
            skip_bias,
        )

        if self.inverse_dataflow == "fused_scatter_irfft_skip":
            if fuse_skip_bias_in_epilogue:
                assert skip_bias is not None
                out = highk_scatter_irfft2_skip_bias_out(
                    y_modes,
                    inverse_workspace,
                    skip_out,
                    self.spectral_real_workspace,
                    skip_bias,
                    self.modes1,
                    self.modes2,
                    scatter_impl=runtime_scatter_impl,
                    apply_gelu=apply_gelu,
                    tail_epilogue_impl=self.tail_epilogue_impl,
                )
            else:
                out = highk_scatter_irfft2_skip_out(
                    y_modes,
                    inverse_workspace,
                    skip_out,
                    self.spectral_real_workspace,
                    self.modes1,
                    self.modes2,
                    scatter_impl=runtime_scatter_impl,
                    apply_gelu=apply_gelu,
                    tail_epilogue_impl=self.tail_epilogue_impl,
                )
            self._schedule_inverse_workspace_reset(
                current_stream=exec_stream,
                workspace_index=inverse_workspace_index,
            )
            self.last_epilogue_mode = "fused_skip_bias_tail" if fuse_skip_bias_in_epilogue else "fused_skip_tail"
            return out

        if self.inverse_dataflow == "scatter_irfft_then_tail":
            spectral_real = highk_scatter_irfft2_out(
                y_modes,
                inverse_workspace,
                self.spectral_real_workspace,
                self.modes1,
                self.modes2,
                scatter_impl=runtime_scatter_impl,
            )
        else:
            spectral_full = highk_scatter_low_modes_batched_to_full_out(
                y_modes,
                inverse_workspace,
                self.modes1,
                self.modes2,
                scatter_impl=runtime_scatter_impl,
            )
            spectral_real = highk_irfft2_from_full_out(
                spectral_full,
                self.spectral_real_workspace,
            )

        self._schedule_inverse_workspace_reset(
            current_stream=exec_stream,
            workspace_index=inverse_workspace_index,
        )
        self.last_epilogue_mode = "bias_tail" if fuse_skip_bias_in_epilogue else "tail_only"
        if fuse_skip_bias_in_epilogue:
            assert skip_bias is not None
            return highk_add_skip_bias_gelu_out(
                spectral_real,
                skip_out,
                skip_bias,
                apply_gelu=apply_gelu,
                tail_epilogue_impl=self.tail_epilogue_impl,
            )
        return highk_add_skip_gelu_out(
            spectral_real,
            skip_out,
            apply_gelu=apply_gelu,
            tail_epilogue_impl=self.tail_epilogue_impl,
        )

    def __call__(
        self,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None = None,
        apply_gelu: bool = True,
    ) -> torch.Tensor:
        exec_stream = torch.cuda.current_stream(device=x.device)
        _ = self._resolve_inverse_selection(int(x.shape[0]))
        x_modes = self._extract_x_modes(x)
        self.last_spectral_mul_path = self.spectral_mul_impl
        if self.spectral_mul_impl == "gemv_bs1":
            y_modes = direct_batched_complex_gemv_bs1_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        else:
            y_modes = direct_batched_complex_gemm_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        return self._run_inverse_dataflow(
            x=x,
            y_modes=y_modes,
            skip_weight=skip_weight,
            skip_bias=skip_bias,
            apply_gelu=apply_gelu,
            exec_stream=exec_stream,
        )


class ExperimentalCustomDataflowV3Op(NativeHighKSpectralLibrarySkipOp):
    """
    More aggressive custom-dataflow family for experiments that need to move
    beyond vendor-backed inverse-tail tuning.

    This family exposes a deeper custom chain:
      - frontend extraction: direct/native gather path
      - spectral core: gemm / gemv_bs1 / fused_cgemm_idft_height
      - inverse tail: triton/direct/pruned custom backends

    It intentionally avoids the `cufft_c2r` library-tail path so that focused
    experiments can measure whether reducing vendor share is worth pursuing.
    """

    family_name = "experimental_custom_dataflow_v3"

    def __init__(
        self,
        *,
        batch_size: int,
        in_channels: int,
        out_channels: int,
        basis: DFTBasis2D,
        device: torch.device | str = "cuda",
        highk_gather_impl: str = "auto",
        frontend_dataflow: str = "direct_rfft_gather",
        spectral_core_impl: str = "gemm",
        inverse_backend: str = "triton_direct_fused_skip_conv",
        skip_conv_impl: str = "auto",
    ) -> None:
        valid_frontend_dataflows = {
            "direct_rfft_gather",
            "split_rfft_then_gather",
            "library_fused_gather",
        }
        valid_spectral_core_impls = {
            "gemm",
            "gemv_bs1",
            "fused_cgemm_idft_height",
        }
        valid_inverse_backends = {
            "direct_idft",
            "pruned_fft",
            "pruned_height_direct_width",
            "triton_direct_fused_skip_conv",
            "triton_direct_fused_skip_conv_fixed",
            "triton_width_fused_skip_conv",
        }
        if frontend_dataflow not in valid_frontend_dataflows:
            raise ValueError(
                f"Unsupported frontend_dataflow: {frontend_dataflow}. "
                f"Expected one of {sorted(valid_frontend_dataflows)}."
            )
        if spectral_core_impl not in valid_spectral_core_impls:
            raise ValueError(
                f"Unsupported spectral_core_impl: {spectral_core_impl}. "
                f"Expected one of {sorted(valid_spectral_core_impls)}."
            )
        if inverse_backend not in valid_inverse_backends:
            raise ValueError(
                f"Unsupported inverse_backend: {inverse_backend}. "
                f"Expected one of {sorted(valid_inverse_backends)}."
            )
        if spectral_core_impl == "gemv_bs1" and int(batch_size) != 1:
            raise ValueError("spectral_core_impl='gemv_bs1' requires batch_size == 1.")
        if spectral_core_impl == "fused_cgemm_idft_height" and inverse_backend != "triton_width_fused_skip_conv":
            raise ValueError(
                "spectral_core_impl='fused_cgemm_idft_height' currently requires "
                "inverse_backend='triton_width_fused_skip_conv'."
            )

        super().__init__(
            batch_size=batch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            basis=basis,
            device=device,
            highk_gather_impl=highk_gather_impl,
            highk_scatter_impl="auto",
            inverse_backend=inverse_backend,
            inverse_backend_policy="fixed",
            inverse_selector_config=InverseSelectorConfig(default_backend=inverse_backend),
            pruned_ifft_height_variant="auto",
            overlap_skip=False,
            skip_conv_impl=skip_conv_impl,
            tail_epilogue_impl="flat",
        )
        self.frontend_dataflow = frontend_dataflow
        self.spectral_core_impl = spectral_core_impl
        self.last_frontend_dataflow_path = frontend_dataflow
        self.last_spectral_mul_path = spectral_core_impl
        self.last_inverse_dataflow_path = inverse_backend
        self.last_epilogue_mode = "uninitialized"

    def _resolve_inverse_selection(self, batch_size: int) -> InverseSelectionResult:
        spec = self._build_inverse_selection_spec(batch_size)
        selection = InverseSelectionResult(
            spec=spec,
            selected_backend=self.inverse_backend,
            selection_mode="experimental_family_fixed",
            reason=(
                f"{self.family_name}__{self.frontend_dataflow}"
                f"__{self.spectral_core_impl}__{self.inverse_backend}"
            ),
        )
        self.last_inverse_selection = selection
        self.last_frontend_dataflow_path = self.frontend_dataflow
        self.last_spectral_mul_path = self.spectral_core_impl
        self.last_inverse_dataflow_path = self.inverse_backend
        return selection

    def _extract_x_modes_custom(self, x: torch.Tensor) -> torch.Tensor:
        self.last_frontend_dataflow_path = self.frontend_dataflow
        if self.frontend_dataflow == "direct_rfft_gather":
            return direct_rfft_gather_out(
                x.contiguous(),
                self.full_workspace,
                self.x_modes_workspace,
                self.modes1,
                self.modes2,
                gather_impl=self.highk_gather_impl,
            )
        if self.frontend_dataflow == "split_rfft_then_gather":
            full = highk_rfft2_full_out(
                x.contiguous(),
                self.full_workspace,
            )
            return highk_gather_from_full_out(
                full,
                self.x_modes_workspace,
                self.modes1,
                self.modes2,
                gather_impl=self.highk_gather_impl,
            )
        return highk_rfft2_low_mode_gather_batched_out(
            x.contiguous(),
            self.full_workspace,
            self.x_modes_workspace,
            self.modes1,
            self.modes2,
            gather_impl=self.highk_gather_impl,
        )

    def __call__(
        self,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None = None,
        apply_gelu: bool = True,
    ) -> torch.Tensor:
        _ = self._resolve_inverse_selection(int(x.shape[0]))
        x_modes = self._extract_x_modes_custom(x)
        self.last_spectral_mul_path = self.spectral_core_impl

        skip_weight_2d = skip_weight.reshape(self.out_channels, self.in_channels).contiguous()
        skip_bias_1d = None if skip_bias is None else skip_bias.reshape(-1).contiguous()

        if self.spectral_core_impl == "fused_cgemm_idft_height":
            z = direct_fused_cgemm_idft_height_out(
                x_modes,
                packed_weight,
                self.inv_h,
                self.z_workspace,
            )
            self.last_epilogue_mode = "triton_width_skip_conv"
            return inverse_from_packed_modes_width_fused_skip_conv(
                z,
                self.basis,
                x,
                skip_weight_2d,
                skip_bias_1d,
                apply_gelu,
            )

        if self.spectral_core_impl == "gemv_bs1":
            y_modes = direct_batched_complex_gemv_bs1_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        else:
            y_modes = direct_batched_complex_gemm_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )

        if self.inverse_backend == "triton_direct_fused_skip_conv":
            self.last_epilogue_mode = "triton_direct_skip_conv"
            return inverse_from_packed_modes_fused_skip_conv(
                y_modes,
                self.basis,
                x,
                skip_weight_2d,
                skip_bias_1d,
                apply_gelu,
            )
        if self.inverse_backend == "triton_direct_fused_skip_conv_fixed":
            self.last_epilogue_mode = "triton_direct_skip_conv_fixed"
            return inverse_from_packed_modes_fused_skip_conv_fixed(
                y_modes,
                self.basis,
                x,
                skip_weight_2d,
                skip_bias_1d,
                apply_gelu,
            )
        if self.inverse_backend == "triton_width_fused_skip_conv":
            z = direct_idft_height_out(
                y_modes,
                self.inv_h,
                self.z_workspace,
            )
            self.last_epilogue_mode = "triton_width_skip_conv"
            return inverse_from_packed_modes_width_fused_skip_conv(
                z,
                self.basis,
                x,
                skip_weight_2d,
                skip_bias_1d,
                apply_gelu,
            )

        resolved_skip_conv_impl = resolve_skip_conv_impl(
            self.skip_conv_impl,
            out_channels=self.out_channels,
            batch_size=int(x.shape[0]),
            overlap_skip=False,
            has_skip_bias=skip_bias is not None,
            use_cufft_tail=False,
        )
        skip_out = self._compute_skip_out(
            x,
            skip_weight,
            skip_bias,
            resolved_skip_conv_impl,
            fuse_bias_in_epilogue=False,
        )
        output = self.spectral_real_workspace
        self.last_epilogue_mode = "custom_skip_out"
        self.last_resolved_pruned_ifft_height_variant = None
        if self.inverse_backend == "direct_idft":
            return highk_direct_idft2_skip_out(
                y_modes,
                self.inv_h,
                self.inv_w_real,
                self.inv_w_imag,
                self.z_workspace,
                skip_out,
                output,
                apply_gelu=apply_gelu,
            )
        if self.inverse_backend == "pruned_fft":
            self.last_resolved_pruned_ifft_height_variant = resolve_pruned_ifft_height_variant(
                self.pruned_ifft_height_variant,
                batch_size=int(x.shape[0]),
                channels=self.out_channels,
                height=self.height,
                modes1=self.modes1,
            )
            return highk_pruned_inverse_fft_skip_out(
                y_modes,
                self.inv_h,
                self.z_workspace,
                skip_out,
                output,
                apply_gelu=apply_gelu,
                pruned_ifft_height_variant=self.last_resolved_pruned_ifft_height_variant,
            )
        if self.inverse_backend == "pruned_height_direct_width":
            return highk_pruned_height_direct_width_skip_out(
                y_modes,
                self.inv_h,
                self.inv_w_real,
                self.inv_w_imag,
                self.z_workspace,
                skip_out,
                output,
                apply_gelu=apply_gelu,
            )
        raise RuntimeError(f"Unhandled inverse_backend: {self.inverse_backend}")


class ExperimentalPow2InverseReconstructedOp(NativeHighKSpectralLibrarySkipOp):
    """
    Focused branch for a power-of-two inverse-side reconstructed family.

    This family keeps the current stable frontend:
      cuFFT R2C -> fused low-mode gather -> batched complex GEMM/GEMV
    and replaces only the inverse side with a custom reconstructed path:
      batched low modes -> native iDFT-height -> width-side fused skip/add/GELU

    The goal is to test whether removing the vendor `scatter -> cuFFT C2R`
    decomposition can win while keeping the proven frontend intact.
    """

    family_name = "experimental_pow2_inverse_reconstructed"

    def __init__(
        self,
        *,
        batch_size: int,
        in_channels: int,
        out_channels: int,
        basis: DFTBasis2D,
        device: torch.device | str = "cuda",
        highk_gather_impl: str = "auto",
        spectral_mul_impl: str = "gemm",
        height_impl: str = "native",
        width_impl: str = "fused_skip_conv",
    ) -> None:
        valid_spectral_mul_impls = {"gemm", "gemv_bs1"}
        valid_height_impls = {"native", "torch"}
        valid_width_impls = {"fused_skip_conv", "native_skip_conv", "plain"}
        if spectral_mul_impl not in valid_spectral_mul_impls:
            raise ValueError(
                f"Unsupported spectral_mul_impl: {spectral_mul_impl}. "
                f"Expected one of {sorted(valid_spectral_mul_impls)}."
            )
        if height_impl not in valid_height_impls:
            raise ValueError(
                f"Unsupported height_impl: {height_impl}. "
                f"Expected one of {sorted(valid_height_impls)}."
            )
        if width_impl not in valid_width_impls:
            raise ValueError(
                f"Unsupported width_impl: {width_impl}. "
                f"Expected one of {sorted(valid_width_impls)}."
            )
        if spectral_mul_impl == "gemv_bs1" and int(batch_size) != 1:
            raise ValueError("spectral_mul_impl='gemv_bs1' requires batch_size == 1.")
        if int(basis.height) & (int(basis.height) - 1) or int(basis.width) & (int(basis.width) - 1):
            raise ValueError(
                "ExperimentalPow2InverseReconstructedOp currently supports only power-of-two shapes."
            )

        super().__init__(
            batch_size=batch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            basis=basis,
            device=device,
            highk_gather_impl=highk_gather_impl,
            highk_scatter_impl="auto",
            inverse_backend="cufft_c2r",
            inverse_backend_policy="fixed",
            inverse_selector_config=InverseSelectorConfig(default_backend="cufft_c2r"),
            pruned_ifft_height_variant="auto",
            overlap_skip=False,
            skip_conv_impl="auto",
            tail_epilogue_impl="flat",
        )
        self.spectral_mul_impl = spectral_mul_impl
        self.height_impl = height_impl
        self.width_impl = width_impl
        self.highk_irfft_variant = resolve_highk_irfft_variant(
            "auto",
            in_channels=self.in_channels,
            batch_size=self.batch_size,
            height=self.height,
            width=self.width,
            modes2=self.modes2,
            device=self.device,
        )
        self._skip_weight_prepack_cache: dict[tuple[int, int, int, str], torch.Tensor] = {}
        self.last_frontend_dataflow_path = "fused_r2c_gather"
        self.last_spectral_mul_path = spectral_mul_impl
        self.last_inverse_dataflow_path = (
            f"reconstructed_{height_impl}_height__{width_impl}"
        )
        self.last_epilogue_mode = "uninitialized"

    def _prepare_reconstructed_skip_weight(self, skip_weight: torch.Tensor) -> torch.Tensor:
        skip_weight_2d = skip_weight.reshape(skip_weight.shape[0], skip_weight.shape[1]).contiguous()
        if self.width_impl != "native_skip_conv":
            return skip_weight_2d
        if self.highk_irfft_variant != "bigc_chunked_oc8_wpack":
            return skip_weight_2d
        cache_key = (
            int(skip_weight_2d.data_ptr()),
            int(skip_weight_2d.shape[0]),
            int(skip_weight_2d.shape[1]),
            self.highk_irfft_variant,
        )
        cached = self._skip_weight_prepack_cache.get(cache_key)
        if cached is None:
            cached = prepare_skip_weight_for_variant(skip_weight_2d, self.highk_irfft_variant)
            self._skip_weight_prepack_cache[cache_key] = cached
        return cached

    def _resolve_inverse_selection(self, batch_size: int) -> InverseSelectionResult:
        spec = self._build_inverse_selection_spec(batch_size)
        selection = InverseSelectionResult(
            spec=spec,
            selected_backend=self.last_inverse_dataflow_path,
            selection_mode="experimental_family_fixed",
            reason=(
                f"{self.family_name}__fused_r2c_gather"
                f"__{self.spectral_mul_impl}__{self.height_impl}__{self.width_impl}"
            ),
        )
        self.last_inverse_selection = selection
        return selection

    def __call__(
        self,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        skip_weight: torch.Tensor,
        skip_bias: torch.Tensor | None = None,
        apply_gelu: bool = True,
    ) -> torch.Tensor:
        _ = self._resolve_inverse_selection(int(x.shape[0]))
        self.last_frontend_dataflow_path = "fused_r2c_gather"
        self.last_spectral_mul_path = self.spectral_mul_impl
        self.last_inverse_dataflow_path = (
            f"reconstructed_{self.height_impl}_height__{self.width_impl}"
        )

        x_modes = highk_rfft2_low_mode_gather_batched_out(
            x.contiguous(),
            self.full_workspace,
            self.x_modes_workspace,
            self.modes1,
            self.modes2,
            gather_impl=self.highk_gather_impl,
        )
        if self.spectral_mul_impl == "gemv_bs1":
            y_modes = direct_batched_complex_gemv_bs1_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )
        else:
            y_modes = direct_batched_complex_gemm_out(
                x_modes,
                packed_weight,
                self.y_modes_workspace,
            )

        if self.height_impl == "native":
            z = direct_idft_height_out(
                y_modes,
                self.inv_h,
                self.z_workspace,
            )
        else:
            z = inverse_from_batched_modes_height(y_modes, self.basis)

        skip_weight_2d = self._prepare_reconstructed_skip_weight(skip_weight)
        skip_bias_1d = None if skip_bias is None else skip_bias.reshape(-1).contiguous()
        if self.width_impl == "fused_skip_conv":
            self.last_epilogue_mode = "width_fused_skip_conv"
            return inverse_from_packed_modes_width_fused_skip_conv(
                z,
                self.basis,
                x,
                skip_weight_2d,
                skip_bias_1d,
                apply_gelu,
            )

        if self.width_impl == "native_skip_conv":
            self.last_epilogue_mode = f"width_native_skip_conv__{self.highk_irfft_variant}"
            return width_idft_skip_conv_gelu_out(
                z,
                self.inv_w_real,
                self.inv_w_imag,
                x.contiguous(),
                skip_weight_2d,
                skip_bias_1d,
                self.spectral_real_workspace,
                apply_gelu=apply_gelu,
                has_bias=skip_bias_1d is not None,
                variant=self.highk_irfft_variant,
            )

        self.last_epilogue_mode = "width_plain_skip_conv"
        out = inverse_from_packed_modes_width(z, self.basis)
        skip_out = torch.nn.functional.conv2d(
            x,
            skip_weight_2d.unsqueeze(-1).unsqueeze(-1),
            skip_bias_1d,
        )
        out = out + skip_out
        if apply_gelu:
            out = torch.nn.functional.gelu(out)
        return out


class NativeSpectralConv2dOp:
    """
    Native CUDA op wrapper for:
      cuFFT R2C -> low-mode gather(pack) -> batched complex GEMM -> native iDFT

    This keeps spectral execution under one native extension boundary while
    reusing preallocated CUDA workspaces across forwards.
    """

    def __init__(
        self,
        batch_size: int,
        in_channels: int,
        out_channels: int,
        basis: DFTBasis2D,
        device: torch.device | str = "cuda",
        impl: str = "baseline",
        highk_irfft_variant: str = "default",
        highk_gather_impl: str = "auto",
        highk_scatter_impl: str = "auto",
    ) -> None:
        if impl not in {
            "baseline",
            "tiled_idft",
            "fused_cgemm_idft_height",
            "tiled_skip_epilogue",
            "tiled_skip_epilogue_oc_tiled",
            "tiled_skip_epilogue_oc_tiled_wpack",
            "tiled_skip_epilogue_oc_tiled_fused_height",
            "tiled_skip_epilogue_oc_tiled_wpack_fused_height",
            "tiled_skip_epilogue_wvec",
            "tiled_skip_epilogue_fixed32x12",
            "highk_irfft_skip_epilogue",
        }:
            raise ValueError(f"Unsupported native spectral impl: {impl}")
        self.device = torch.device(device)
        self.impl = impl
        self.batch_size = int(batch_size)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.height = int(basis.height)
        self.width = int(basis.width)
        self.modes1 = int(basis.modes1)
        self.modes2 = int(basis.modes2)
        self.packed_modes = 2 * self.modes1 * self.modes2
        self.highk_irfft_variant_requested = highk_irfft_variant
        self.highk_irfft_variant = self._resolve_highk_irfft_variant(highk_irfft_variant)
        self.highk_gather_impl_requested = highk_gather_impl
        self.highk_gather_impl = resolve_highk_gather_impl(
            highk_gather_impl,
            channels=self.in_channels,
            modes2=self.modes2,
        )
        self.highk_scatter_impl_requested = highk_scatter_impl
        self.highk_scatter_impl = resolve_highk_scatter_impl(
            highk_scatter_impl,
            channels=self.out_channels,
            modes2=self.modes2,
            batch_size=self.batch_size,
        )
        self._skip_weight_prepack_cache: dict[tuple[int, int, int, str], torch.Tensor] = {}
        if self.impl in {"tiled_skip_epilogue_wvec", "tiled_skip_epilogue_fixed32x12"}:
            if self.in_channels != 32 or self.modes2 != 12:
                raise ValueError(f"{self.impl} currently requires in_channels == 32 and modes2 == 12.")
        self.ext = load_native_spectral_extension()
        self.inv_h = basis.inv_h.contiguous()
        self.inv_w_real = basis.inv_w_real.contiguous()
        self.inv_w_imag = basis.inv_w_imag.contiguous()

        width_half = self.width // 2 + 1
        self.full_workspace = torch.empty(
            (self.batch_size, self.in_channels, self.height, width_half),
            device=self.device,
            dtype=torch.complex64,
        )
        self.x_modes_workspace = torch.empty(
            (self.packed_modes, self.batch_size, self.in_channels),
            device=self.device,
            dtype=torch.complex64,
        )
        self.y_modes_workspace = torch.empty(
            (self.packed_modes, self.batch_size, self.out_channels),
            device=self.device,
            dtype=torch.complex64,
        )
        self.z_workspace = torch.empty(
            (self.batch_size, self.out_channels, self.height, self.modes2),
            device=self.device,
            dtype=torch.complex64,
        )
        self.inverse_workspace = torch.zeros(
            (self.batch_size, self.out_channels, self.height, width_half),
            device=self.device,
            dtype=torch.complex64,
        )
        self.output_a = torch.empty(
            (self.batch_size, self.out_channels, self.height, self.width),
            device=self.device,
            dtype=torch.float32,
        )
        self.output_b = torch.empty_like(self.output_a)

    @staticmethod
    def _highk_variant_code(name: str) -> int:
        return highk_variant_code(name)

    @classmethod
    def _select_highk_irfft_variant(
        cls,
        *,
        in_channels: int,
        batch_size: int,
        height: int,
        width: int,
        modes2: int,
        device_name: str | None,
    ) -> str:
        return select_highk_irfft_variant(
            in_channels=in_channels,
            batch_size=batch_size,
            height=height,
            width=width,
            modes2=modes2,
            device_name=device_name,
        )

    def _resolve_highk_irfft_variant(self, requested: str) -> str:
        if self.impl != "highk_irfft_skip_epilogue":
            return requested
        return resolve_highk_irfft_variant(
            requested,
            in_channels=self.in_channels,
            batch_size=self.batch_size,
            height=self.height,
            width=self.width,
            modes2=self.modes2,
            device=self.device,
        )

    def _pick_output(self, x: torch.Tensor) -> torch.Tensor:
        if int(x.data_ptr()) == int(self.output_a.data_ptr()):
            return self.output_b
        return self.output_a

    def _prepare_skip_weight(self, skip_weight: torch.Tensor) -> torch.Tensor:
        skip_weight_2d = skip_weight.reshape(skip_weight.shape[0], skip_weight.shape[1]).contiguous()
        if self.impl in {"tiled_skip_epilogue_oc_tiled_wpack", "tiled_skip_epilogue_oc_tiled_wpack_fused_height"}:
            cache_key = (
                int(skip_weight_2d.data_ptr()),
                int(skip_weight_2d.shape[0]),
                int(skip_weight_2d.shape[1]),
                self.impl,
            )
            cached = self._skip_weight_prepack_cache.get(cache_key)
            if cached is None:
                cached = skip_weight_2d.transpose(0, 1).contiguous()
                self._skip_weight_prepack_cache[cache_key] = cached
            return cached
        if self.highk_irfft_variant != "bigc_chunked_oc8_wpack":
            return skip_weight_2d
        cache_key = (
            int(skip_weight_2d.data_ptr()),
            int(skip_weight_2d.shape[0]),
            int(skip_weight_2d.shape[1]),
            self.highk_irfft_variant,
        )
        cached = self._skip_weight_prepack_cache.get(cache_key)
        if cached is None:
            cached = prepare_skip_weight_for_variant(skip_weight_2d, self.highk_irfft_variant)
            self._skip_weight_prepack_cache[cache_key] = cached
        return cached

    def __call__(
        self,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        skip_weight: torch.Tensor | None = None,
        skip_bias: torch.Tensor | None = None,
        apply_gelu: bool | None = None,
    ) -> torch.Tensor:
        output = self._pick_output(x)
        fn_name = {
            "baseline": "spectral_conv2d_rfft_bmm_idft_out",
            "tiled_idft": "spectral_conv2d_rfft_bmm_idft_tiled_out",
            "fused_cgemm_idft_height": "spectral_conv2d_rfft_cgemm_idft_height_fused_out",
            "tiled_skip_epilogue": "spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_out",
            "tiled_skip_epilogue_oc_tiled": "spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_oc_tiled_out",
            "tiled_skip_epilogue_oc_tiled_wpack": "spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_oc_tiled_wpack_out",
            "tiled_skip_epilogue_oc_tiled_fused_height": "spectral_conv2d_rfft_cgemm_idft_height_fused_tiled_skip_epilogue_oc_tiled_out",
            "tiled_skip_epilogue_oc_tiled_wpack_fused_height": "spectral_conv2d_rfft_cgemm_idft_height_fused_tiled_skip_epilogue_oc_tiled_wpack_out",
            "tiled_skip_epilogue_wvec": "spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_wvec_out",
            "tiled_skip_epilogue_fixed32x12": "spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_fixed32x12_out",
            "highk_irfft_skip_epilogue": "spectral_conv2d_rfft_bmm_scatter_irfft_skip_epilogue_out",
        }[self.impl]
        fn = getattr(self.ext, fn_name)
        if self.impl in {
            "tiled_skip_epilogue",
            "tiled_skip_epilogue_oc_tiled",
            "tiled_skip_epilogue_oc_tiled_wpack",
            "tiled_skip_epilogue_oc_tiled_fused_height",
            "tiled_skip_epilogue_oc_tiled_wpack_fused_height",
            "tiled_skip_epilogue_wvec",
            "tiled_skip_epilogue_fixed32x12",
            "highk_irfft_skip_epilogue",
        }:
            if skip_weight is None:
                raise ValueError(f"skip_weight is required for {self.impl}.")
            skip_weight_2d = self._prepare_skip_weight(skip_weight)
            has_bias = skip_bias is not None
            bias = (
                skip_bias.reshape(-1).contiguous()
                if skip_bias is not None
                else torch.empty(1, device=x.device, dtype=torch.float32)
            )
            if self.impl == "highk_irfft_skip_epilogue":
                return fn(
                    x,
                    packed_weight,
                    self.inv_h,
                    self.inv_w_real,
                    self.inv_w_imag,
                    self.full_workspace,
                    self.x_modes_workspace,
                    self.y_modes_workspace,
                    self.inverse_workspace,
                    skip_weight_2d,
                    bias,
                    output,
                    bool(apply_gelu),
                    has_bias,
                    self._highk_variant_code(self.highk_irfft_variant),
                    highk_gather_impl_code(self.highk_gather_impl),
                    highk_scatter_impl_code(self.highk_scatter_impl),
                )
            return fn(
                x,
                packed_weight,
                self.inv_h,
                self.inv_w_real,
                self.inv_w_imag,
                self.full_workspace,
                self.x_modes_workspace,
                self.y_modes_workspace,
                self.z_workspace,
                skip_weight_2d,
                bias,
                output,
                bool(apply_gelu),
                has_bias,
            )
        return fn(
            x,
            packed_weight,
            self.inv_h,
            self.inv_w_real,
            self.inv_w_imag,
            self.full_workspace,
            self.x_modes_workspace,
            self.y_modes_workspace,
            self.z_workspace,
            output,
        )
