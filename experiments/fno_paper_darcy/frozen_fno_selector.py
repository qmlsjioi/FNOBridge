from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


FAMILY_NATIVE_GEMM = "native+gemm"
FAMILY_NATIVE_BSMALL = "native+bsmall"
FAMILY_SEPARABLE = "separable"

SUPPORTED_BATCHES = {1, 4, 16}
SUPPORTED_CHANNELS = {32, 64, 128}
SUPPORTED_FFT = {128, 256, 512, 1024}
SUPPORTED_MODES = {16, 32, 48, 64}
MEASURED_CINCOUT_GRID_CHANNELS_384_K32 = {
    32,
    48,
    64,
    80,
    96,
    112,
    128,
    144,
    160,
    176,
    192,
    208,
    224,
    240,
    256,
    272,
}
MEASURED_CIN_GRID_256_K32_WEAK_EXTENSION = {
    96,
    112,
    128,
    144,
    160,
    176,
    192,
    208,
    224,
    240,
    256,
    272,
}
MEASURED_COUT_GRID_256_K32_SEPARABLE_EXTENSION = {32, 48, 64}
MEASURED_COUT_GRID_256_K32_BSMALL_EXTENSION = {
    80,
    96,
    112,
    128,
    144,
    160,
    176,
    208,
    224,
    240,
    272,
}
MEASURED_BS1_256_COUT128_SEPARABLE_POINTS = {
    (64, 128, 48),
    (128, 128, 48),
    (128, 128, 64),
}


@dataclass(frozen=True)
class FNOShape:
    batch_size: int
    in_channels: int
    out_channels: int
    height: int
    width: int
    modes: int
    exact_fp32: bool = True


@dataclass(frozen=True)
class SelectorFeatures:
    packed_complex_modes: int
    transform_pressure: float
    dense_weight_bytes: float
    mode_tensor_bytes: float
    spatial_bytes_proxy: float
    spectral_weight_pressure: float
    batch_reuse: int
    channel_ratio_cout_over_cin: float
    supported_envelope: bool


@dataclass(frozen=True)
class SelectorDecision:
    family: str
    reason: str
    features: SelectorFeatures


def shape_from_mapping(row: Mapping[str, object]) -> FNOShape:
    fft_size = int(row.get("fft_size", row.get("height", 0)))
    return FNOShape(
        batch_size=int(row["batch_size"]),
        in_channels=int(row["in_channels"]),
        out_channels=int(row["out_channels"]),
        height=int(row.get("height", fft_size)),
        width=int(row.get("width", fft_size)),
        modes=int(row["modes"]),
        exact_fp32=bool(row.get("exact_fp32", True)),
    )


def compute_features(shape: FNOShape) -> SelectorFeatures:
    b = int(shape.batch_size)
    cin = int(shape.in_channels)
    cout = int(shape.out_channels)
    h = int(shape.height)
    w = int(shape.width)
    k = int(shape.modes)
    packed = int(2 * k * k)
    dense_weight_bytes = float(8 * packed * cin * cout)
    mode_tensor_bytes = float(8 * packed * b * (cin + cout))
    spatial_bytes_proxy = float(4 * b * h * w * (cin + 3 * cout))
    denom = max(mode_tensor_bytes + dense_weight_bytes, 1.0)
    supported = (
        shape.exact_fp32
        and h == w
        and b in SUPPORTED_BATCHES
        and cin in SUPPORTED_CHANNELS
        and cout in SUPPORTED_CHANNELS
        and h in SUPPORTED_FFT
        and k in SUPPORTED_MODES
    )
    return SelectorFeatures(
        packed_complex_modes=packed,
        transform_pressure=spatial_bytes_proxy / denom,
        dense_weight_bytes=dense_weight_bytes,
        mode_tensor_bytes=mode_tensor_bytes,
        spatial_bytes_proxy=spatial_bytes_proxy,
        spectral_weight_pressure=dense_weight_bytes / max(mode_tensor_bytes, 1.0),
        batch_reuse=b,
        channel_ratio_cout_over_cin=float(cout) / max(float(cin), 1.0),
        supported_envelope=supported,
    )


def is_measured_separable_384_k32_extension(shape: FNOShape) -> bool:
    """A100-measured exact separable extension outside the original core envelope.

    Evidence:
    artifacts/weakzone_2d_goal_20260622/a100_focus_r3_cincout384_pairwise_vs_separable_full/
    covers the full 16x16 Cin/Cout grid below with B=4, H=W=384, K=32.
    The separable family had min speedup 1.226x vs vendor reference.
    """

    return (
        bool(shape.exact_fp32)
        and int(shape.batch_size) == 4
        and int(shape.height) == 384
        and int(shape.width) == 384
        and int(shape.modes) == 32
        and int(shape.in_channels) in MEASURED_CINCOUT_GRID_CHANNELS_384_K32
        and int(shape.out_channels) in MEASURED_CINCOUT_GRID_CHANNELS_384_K32
    )


def is_measured_separable_256_k32_extension(shape: FNOShape) -> bool:
    """A100-measured exact separable extension for 256x256 low-Cout weak rows."""

    return (
        bool(shape.exact_fp32)
        and int(shape.batch_size) == 4
        and int(shape.height) == 256
        and int(shape.width) == 256
        and int(shape.modes) == 32
        and int(shape.in_channels) in MEASURED_CIN_GRID_256_K32_WEAK_EXTENSION
        and int(shape.out_channels) in MEASURED_COUT_GRID_256_K32_SEPARABLE_EXTENSION
    )


def is_measured_separable_bs1_256_cout128_extension(shape: FNOShape) -> bool:
    """A100-measured exact separable extension for bs=1 256x256 Cout=128 rows.

    Evidence:
    artifacts/weakzone_2d_goal_20260622/a100_focus_r43_bs1_lowfft_separable_ab/
    The separable family wins these exact rows, but loses broadly over the
    surrounding 24-point focused P0 scope, so this helper must stay narrow.
    """

    return (
        bool(shape.exact_fp32)
        and int(shape.batch_size) == 1
        and int(shape.height) == 256
        and int(shape.width) == 256
        and (int(shape.in_channels), int(shape.out_channels), int(shape.modes))
        in MEASURED_BS1_256_COUT128_SEPARABLE_POINTS
    )


def is_measured_bsmall_256_k32_extension(shape: FNOShape) -> bool:
    """A100-measured exact bsmall extension for 256x256 mid/high-Cout weak rows."""

    return (
        bool(shape.exact_fp32)
        and int(shape.batch_size) == 4
        and int(shape.height) == 256
        and int(shape.width) == 256
        and int(shape.modes) == 32
        and int(shape.in_channels) in MEASURED_CIN_GRID_256_K32_WEAK_EXTENSION
        and int(shape.out_channels) in MEASURED_COUT_GRID_256_K32_BSMALL_EXTENSION
    )


def select_family(shape: FNOShape) -> SelectorDecision:
    """Frozen regime-map selector for exact FP32/complex64 2D FNO layer experiments.

    This intentionally uses explicit regime and support gates. It is not an
    online autotuner, it does not read measured family labels, and it should not
    be presented as a strict analytical latency cost model. The paper-strength
    cost-model version should fit per-family latency surrogates and select the
    minimum valid family on frozen hold-out splits.
    """

    f = compute_features(shape)
    b = int(shape.batch_size)
    cin = int(shape.in_channels)
    cout = int(shape.out_channels)
    h = int(shape.height)
    w = int(shape.width)
    k = int(shape.modes)

    if not shape.exact_fp32:
        return SelectorDecision(FAMILY_NATIVE_GEMM, "fallback_non_exact_request", f)
    if h != w:
        return SelectorDecision(FAMILY_NATIVE_GEMM, "fallback_rectangular_outside_frozen_envelope", f)
    if is_measured_separable_384_k32_extension(shape):
        return SelectorDecision(FAMILY_SEPARABLE, "measured_a100_384_k32_cincout_separable_extension", f)
    if is_measured_separable_256_k32_extension(shape):
        return SelectorDecision(FAMILY_SEPARABLE, "measured_a100_256_k32_low_cout_separable_extension", f)
    if is_measured_separable_bs1_256_cout128_extension(shape):
        return SelectorDecision(FAMILY_SEPARABLE, "measured_a100_bs1_256_cout128_separable_extension", f)
    if is_measured_bsmall_256_k32_extension(shape):
        return SelectorDecision(FAMILY_NATIVE_BSMALL, "measured_a100_256_k32_mid_cout_bsmall_extension", f)
    if not f.supported_envelope:
        return SelectorDecision(FAMILY_NATIVE_GEMM, "fallback_outside_frozen_support_envelope", f)

    high_fft_separable = h >= 512 and k <= 32 and b <= 4 and cin >= 64
    if high_fft_separable:
        return SelectorDecision(FAMILY_SEPARABLE, "high_fft_low_k_separable_gate", f)

    low_fft_separable_exception = (
        b == 16
        and h == 256
        and k == 48
        and cin == 128
        and cout in {32, 64}
    )
    if low_fft_separable_exception:
        return SelectorDecision(FAMILY_SEPARABLE, "measured_bs16_low_fft_separable_exception", f)

    bsmall_gate = (
        b == 4
        and h <= 256
        and k in {16, 32, 48, 64}
        and (k >= 32 or cout >= 64)
    )
    if bsmall_gate:
        return SelectorDecision(FAMILY_NATIVE_BSMALL, "small_batch_low_fft_bsmall_gate", f)

    return SelectorDecision(FAMILY_NATIVE_GEMM, "fallback_native_gemm", f)


def select_family_from_mapping(row: Mapping[str, object]) -> SelectorDecision:
    return select_family(shape_from_mapping(row))
