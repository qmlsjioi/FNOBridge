from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping

from experiments.fno_paper_darcy.frozen_fno_selector import (
    FAMILY_NATIVE_BSMALL,
    FAMILY_NATIVE_GEMM,
    FAMILY_SEPARABLE,
    FNOShape,
    SUPPORTED_BATCHES,
    SUPPORTED_CHANNELS,
    SUPPORTED_FFT,
    SUPPORTED_MODES,
    compute_features,
    is_measured_bsmall_256_k32_extension,
    is_measured_separable_bs1_256_cout128_extension,
    is_measured_separable_256_k32_extension,
    is_measured_separable_384_k32_extension,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PAIRWISE_COEFFICIENTS = (
    REPO_ROOT
    / "artifacts"
    / "native_mainline_unattended_20260602"
    / "paper_results_package_20260604"
    / "strict_fp32_combined_current"
    / "paper_experiment_materials"
    / "selector_pairwise_complete_model_coefficients.csv"
)

FEATURE_SCALE = 1.0e9
SPLIT_ALL_DATA = "all_data_fit_replay"
PAIR_SEPARABLE_VS_GEMM = "separable_vs_gemm"
PAIR_BSMALL_VS_GEMM = "bsmall_vs_gemm"


@dataclass(frozen=True)
class PairwiseModel:
    pair_name: str
    specialized_family: str
    margin_ms: float
    coefficients: Mapping[str, float]


@dataclass(frozen=True)
class PairwiseDecision:
    family: str
    reason: str
    delegate_backend: str
    gain_separable_vs_gemm_ms: float | None
    gain_bsmall_vs_gemm_ms: float | None
    coefficients_source: str


def _float_or_zero(value: str | None) -> float:
    if value is None or value == "":
        return 0.0
    return float(value)


@lru_cache(maxsize=16)
def load_pairwise_models(coefficients_csv: str | Path = DEFAULT_PAIRWISE_COEFFICIENTS) -> dict[str, PairwiseModel]:
    path = Path(coefficients_csv)
    if not path.exists():
        raise FileNotFoundError(path)

    models: dict[str, PairwiseModel] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("split") != SPLIT_ALL_DATA:
                continue
            pair_name = str(row["pair_name"])
            models[pair_name] = PairwiseModel(
                pair_name=pair_name,
                specialized_family=str(row["specialized_family"]),
                margin_ms=float(row.get("margin_ms", 0.0)),
                coefficients={
                    "+Spatial": _float_or_zero(row.get("coef_+Spatial")),
                    "-Wspec": _float_or_zero(row.get("coef_-Wspec")),
                    "-XmodesYmodes": _float_or_zero(row.get("coef_-XmodesYmodes")),
                    "-margin_bias": _float_or_zero(row.get("coef_-margin_bias")),
                    "+Wspec": _float_or_zero(row.get("coef_+Wspec")),
                    "+XmodesYmodes": _float_or_zero(row.get("coef_+XmodesYmodes")),
                    "-Spatial": _float_or_zero(row.get("coef_-Spatial")),
                },
            )

    missing = {PAIR_SEPARABLE_VS_GEMM, PAIR_BSMALL_VS_GEMM} - set(models)
    if missing:
        raise ValueError(f"Missing pairwise model rows in {path}: {sorted(missing)}")
    return models


def _supported_measured_envelope(shape: FNOShape) -> bool:
    return (
        bool(shape.exact_fp32)
        and int(shape.height) == int(shape.width)
        and int(shape.batch_size) in SUPPORTED_BATCHES
        and int(shape.in_channels) in SUPPORTED_CHANNELS
        and int(shape.out_channels) in SUPPORTED_CHANNELS
        and int(shape.height) in SUPPORTED_FFT
        and int(shape.modes) in SUPPORTED_MODES
    )


def valid_specialized_family(shape: FNOShape, family: str) -> bool:
    if not _supported_measured_envelope(shape):
        return False

    b = int(shape.batch_size)
    cin = int(shape.in_channels)
    cout = int(shape.out_channels)
    fft = int(shape.height)
    k = int(shape.modes)

    if family == FAMILY_NATIVE_BSMALL:
        if is_measured_bsmall_256_k32_extension(shape):
            return True
        return b == 4 and fft <= 256 and (k >= 32 or cout >= 64)
    if family == FAMILY_SEPARABLE:
        if (
            is_measured_separable_384_k32_extension(shape)
            or is_measured_separable_256_k32_extension(shape)
            or is_measured_separable_bs1_256_cout128_extension(shape)
        ):
            return True
        high_fft = fft >= 512 and k <= 32 and b <= 4 and cin >= 64
        low_fft_exception = b == 16 and fft == 256 and k == 48 and cin == 128 and cout in {32, 64}
        return bool(high_fft or low_fft_exception)
    if family == FAMILY_NATIVE_GEMM:
        return bool(shape.exact_fp32)
    raise ValueError(f"Unsupported family {family!r}.")


def delegate_backend_for_family(family: str) -> str:
    return {
        FAMILY_NATIVE_GEMM: "native_highk_library_skip_force_gemm",
        FAMILY_NATIVE_BSMALL: "native_highk_library_skip_bsmall",
        FAMILY_SEPARABLE: "experimental_separable_fft_library_skip",
    }[family]


def select_static_policy_family(shape: FNOShape, policy: str) -> str:
    if policy == "always_native_gemm":
        return FAMILY_NATIVE_GEMM
    if policy == "prefer_bsmall_when_valid_else_gemm":
        return FAMILY_NATIVE_BSMALL if valid_specialized_family(shape, FAMILY_NATIVE_BSMALL) else FAMILY_NATIVE_GEMM
    if policy == "prefer_separable_when_valid_else_gemm":
        return FAMILY_SEPARABLE if valid_specialized_family(shape, FAMILY_SEPARABLE) else FAMILY_NATIVE_GEMM
    raise ValueError(f"Unsupported static selector policy {policy!r}.")


def _pair_gain_ms(shape: FNOShape, model: PairwiseModel) -> float:
    f = compute_features(shape)
    spatial = f.spatial_bytes_proxy / FEATURE_SCALE
    wspec = f.dense_weight_bytes / FEATURE_SCALE
    xmodes_ymodes = f.mode_tensor_bytes / FEATURE_SCALE
    c = model.coefficients

    if model.pair_name == PAIR_SEPARABLE_VS_GEMM:
        raw = (
            c["+Spatial"] * spatial
            - c["-Wspec"] * wspec
            - c["-XmodesYmodes"] * xmodes_ymodes
            - c["-margin_bias"]
        )
    elif model.pair_name == PAIR_BSMALL_VS_GEMM:
        raw = (
            c["+Wspec"] * wspec
            + c["+XmodesYmodes"] * xmodes_ymodes
            - c["-Spatial"] * spatial
            - c["-margin_bias"]
        )
    else:
        raise ValueError(model.pair_name)
    return float(raw - model.margin_ms)


def select_pairwise_family(
    shape: FNOShape,
    *,
    coefficients_csv: str | Path = DEFAULT_PAIRWISE_COEFFICIENTS,
) -> PairwiseDecision:
    source = str(Path(coefficients_csv))
    if not bool(shape.exact_fp32):
        family = FAMILY_NATIVE_GEMM
        return PairwiseDecision(family, "fallback_non_exact_request", delegate_backend_for_family(family), None, None, source)
    if int(shape.height) != int(shape.width):
        family = FAMILY_NATIVE_GEMM
        return PairwiseDecision(
            family,
            "fallback_rectangular_outside_pairwise_envelope",
            delegate_backend_for_family(family),
            None,
            None,
            source,
        )
    if is_measured_separable_384_k32_extension(shape):
        family = FAMILY_SEPARABLE
        return PairwiseDecision(
            family,
            "measured_a100_384_k32_cincout_separable_extension",
            delegate_backend_for_family(family),
            None,
            None,
            source,
        )
    if is_measured_separable_256_k32_extension(shape):
        family = FAMILY_SEPARABLE
        return PairwiseDecision(
            family,
            "measured_a100_256_k32_low_cout_separable_extension",
            delegate_backend_for_family(family),
            None,
            None,
            source,
        )
    if is_measured_separable_bs1_256_cout128_extension(shape):
        family = FAMILY_SEPARABLE
        return PairwiseDecision(
            family,
            "measured_a100_bs1_256_cout128_separable_extension",
            delegate_backend_for_family(family),
            None,
            None,
            source,
        )
    if is_measured_bsmall_256_k32_extension(shape):
        family = FAMILY_NATIVE_BSMALL
        return PairwiseDecision(
            family,
            "measured_a100_256_k32_mid_cout_bsmall_extension",
            delegate_backend_for_family(family),
            None,
            None,
            source,
        )
    if not _supported_measured_envelope(shape):
        family = FAMILY_NATIVE_GEMM
        return PairwiseDecision(
            family,
            "fallback_outside_pairwise_support_envelope",
            delegate_backend_for_family(family),
            None,
            None,
            source,
        )

    models = load_pairwise_models(str(Path(coefficients_csv)))
    gains = {
        FAMILY_SEPARABLE: (
            _pair_gain_ms(shape, models[PAIR_SEPARABLE_VS_GEMM])
            if valid_specialized_family(shape, FAMILY_SEPARABLE)
            else None
        ),
        FAMILY_NATIVE_BSMALL: (
            _pair_gain_ms(shape, models[PAIR_BSMALL_VS_GEMM])
            if valid_specialized_family(shape, FAMILY_NATIVE_BSMALL)
            else None
        ),
    }

    family = FAMILY_NATIVE_GEMM
    best_gain = 0.0
    for candidate in (FAMILY_SEPARABLE, FAMILY_NATIVE_BSMALL):
        gain = gains[candidate]
        if gain is not None and gain > best_gain:
            family = candidate
            best_gain = gain

    reason = (
        f"pairwise_positive_gain_{family}"
        if family != FAMILY_NATIVE_GEMM
        else "pairwise_no_positive_specialized_gain"
    )
    return PairwiseDecision(
        family=family,
        reason=reason,
        delegate_backend=delegate_backend_for_family(family),
        gain_separable_vs_gemm_ms=gains[FAMILY_SEPARABLE],
        gain_bsmall_vs_gemm_ms=gains[FAMILY_NATIVE_BSMALL],
        coefficients_source=source,
    )
