from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .profile_db import ProfileDB, ProfileRecord, SpectralOpSpec


@dataclass(frozen=True)
class SelectorConfig:
    selection_epsilon: float = 0.03
    direct_lowmode_margin: float = 1.10
    nearest_profile_margin: float = 1.15
    allow_nearest: bool = False
    exact_only: bool = True
    use_rule_based_fallback: bool = False
    allowed_backends: tuple[str, ...] | None = None
    excluded_backends: tuple[str, ...] = ("direct_lowmode",)


@dataclass(frozen=True)
class SelectionResult:
    spec: SpectralOpSpec
    selected: ProfileRecord
    measured_best: ProfileRecord
    latency_gap: float
    selection_mode: str
    candidates: tuple[ProfileRecord, ...]

    @property
    def is_measured_best(self) -> bool:
        return self.selected.key == self.measured_best.key


@dataclass(frozen=True)
class InverseSelectorConfig:
    use_rule_based_fallback: bool = True
    default_backend: str = "direct_idft"
    allowed_backends: tuple[str, ...] | None = None
    excluded_backends: tuple[str, ...] = ()


@dataclass(frozen=True)
class DirectBmmLayoutGatherSelectorConfig:
    use_rule_based_fallback: bool = True
    default_enabled: bool = False


@dataclass(frozen=True)
class InverseSelectionSpec:
    batch_size: int
    channels: int
    padded_height: int
    padded_width: int
    modes_h: int
    modes_w: int


@dataclass(frozen=True)
class InverseSelectionResult:
    spec: InverseSelectionSpec
    selected_backend: str
    selection_mode: str
    reason: str


_NATIVE_HIGHK_INVERSE_BACKENDS = (
    "cufft_c2r",
    "cufft_c2r_defer_skip_tail",
    "direct_idft",
    "pruned_fft",
    "pruned_height_direct_width",
)


@dataclass(frozen=True)
class DirectBmmLayoutGatherSelectionSpec:
    batch_size: int
    channels: int
    padded_height: int
    padded_width: int
    modes_h: int
    modes_w: int
    device_name: str | None = None


@dataclass(frozen=True)
class DirectBmmLayoutGatherSelectionResult:
    spec: DirectBmmLayoutGatherSelectionSpec
    enabled: bool
    selection_mode: str
    reason: str


def _same_exact_shape(a: SpectralOpSpec, b: SpectralOpSpec) -> bool:
    return _same_exact_shape_except_legacy_memory_class(a, b)


def _normalized_memory_budget_class(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in {"", "unknown", "missing"}:
        return None
    return normalized


def _same_exact_shape_except_legacy_memory_class(a: SpectralOpSpec, b: SpectralOpSpec) -> bool:
    a_mem = _normalized_memory_budget_class(a.memory_budget_class)
    b_mem = _normalized_memory_budget_class(b.memory_budget_class)
    return (
        a.workload == b.workload
        and a.dim == b.dim
        and a.scope == b.scope
        and a.batch_size == b.batch_size
        and a.channels == b.channels
        and a.height == b.height
        and a.width == b.width
        and a.padded_height == b.padded_height
        and a.padded_width == b.padded_width
        and a.modes_h == b.modes_h
        and a.modes_w == b.modes_w
        and a.dtype == b.dtype
        and a.device_name == b.device_name
        and a.allow_tf32 == b.allow_tf32
        and a.layers == b.layers
        and (a_mem is None or b_mem is None or a_mem == b_mem)
    )


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _shape_compatible(a: SpectralOpSpec, b: SpectralOpSpec) -> bool:
    return (
        a.workload == b.workload
        and a.dim == b.dim
        and a.scope == b.scope
        and a.dtype == b.dtype
        and a.device_name == b.device_name
        and a.allow_tf32 == b.allow_tf32
        and a.layers == b.layers
    )


def _safe_log_ratio(x: int, y: int) -> float:
    return abs(math.log2(max(float(x), 1.0) / max(float(y), 1.0)))


def shape_distance(a: SpectralOpSpec, b: SpectralOpSpec) -> float:
    k_a = max(a.modes_h, a.modes_w)
    k_b = max(b.modes_h, b.modes_w)
    c_a = a.channels
    c_b = b.channels
    fft_a = max(a.padded_height, a.padded_width)
    fft_b = max(b.padded_height, b.padded_width)
    return (
        2.0 * _safe_log_ratio(k_a, k_b)
        + 1.0 * _safe_log_ratio(a.batch_size, b.batch_size)
        + 1.0 * _safe_log_ratio(c_a, c_b)
        + 1.5 * _safe_log_ratio(fft_a, fft_b)
    )


def _valid(records: Iterable[ProfileRecord], cfg: SelectorConfig) -> list[ProfileRecord]:
    rows = [record for record in records if record.status == "valid"]
    if cfg.exact_only:
        rows = [record for record in rows if record.exact]
    if cfg.allowed_backends is not None:
        allowed = set(cfg.allowed_backends)
        rows = [record for record in rows if record.backend_name in allowed]
    if cfg.excluded_backends:
        excluded = set(cfg.excluded_backends)
        rows = [record for record in rows if record.backend_name not in excluded]
    return rows


def _choose_from_candidates(candidates: list[ProfileRecord], cfg: SelectorConfig) -> ProfileRecord:
    if not candidates:
        raise ValueError("No valid candidates available.")

    by_latency = sorted(candidates, key=lambda record: record.median_ms)
    fastest = by_latency[0]
    close = [
        record
        for record in by_latency
        if record.median_ms <= fastest.median_ms * (1.0 + cfg.selection_epsilon)
    ]
    if len(close) == 1:
        return fastest

    def memory_key(record: ProfileRecord) -> tuple[float, str]:
        peak = record.peak_allocated_mb
        return (float("inf") if peak is None else peak, record.backend_name)

    return sorted(close, key=memory_key)[0]


def _apply_direct_lowmode_guard(
    selected: ProfileRecord,
    candidates: list[ProfileRecord],
    cfg: SelectorConfig,
) -> ProfileRecord:
    if selected.backend_name != "direct_lowmode":
        return selected

    non_direct = [record for record in candidates if record.backend_name != "direct_lowmode"]
    if not non_direct:
        return selected

    best_non_direct = min(non_direct, key=lambda record: record.median_ms)
    speedup = best_non_direct.median_ms / max(selected.median_ms, 1e-12)
    if speedup >= cfg.direct_lowmode_margin:
        return selected
    return best_non_direct


def _rule_based_backend_name(spec: SpectralOpSpec, cfg: SelectorConfig) -> str | None:
    if not cfg.use_rule_based_fallback:
        return None
    if spec.workload != "operator" or spec.dim != "2d" or spec.scope != "pair":
        return None
    if cfg.allowed_backends is not None:
        allowed = set(cfg.allowed_backends)
        if "full_fft" not in allowed or "hybrid_fft_gather" not in allowed:
            return None

    m = int(spec.batch_size) * int(spec.channels)
    n = int(max(spec.padded_height, spec.padded_width))
    k = int(max(spec.modes_h, spec.modes_w))

    # Conservative power-of-two mainline rule derived from current larger-shape A100 sweeps:
    # hybrid wins stably only in the very-low-mode regime, roughly K <= 16 for N >= 256.
    if n < 256:
        return "full_fft"
    if k > 16:
        return "full_fft"
    if m < 32:
        return "full_fft"
    return "hybrid_fft_gather"


def select_inverse_backend(
    spec: InverseSelectionSpec,
    cfg: InverseSelectorConfig | None = None,
) -> InverseSelectionResult:
    cfg = cfg or InverseSelectorConfig()
    if not cfg.use_rule_based_fallback:
        return InverseSelectionResult(
            spec=spec,
            selected_backend=cfg.default_backend,
            selection_mode="configured_default",
            reason="rule_based_fallback_disabled",
        )

    m = int(spec.batch_size) * int(spec.channels)
    n = int(max(spec.padded_height, spec.padded_width))
    k = int(max(spec.modes_h, spec.modes_w))

    # Preserve the legacy mainline behavior on unmeasured irregular FFT points.
    if not _is_power_of_two(n) or n < 256:
        return InverseSelectionResult(
            spec=spec,
            selected_backend="direct_idft",
            selection_mode="legacy_default",
            reason="inverse_rule_unmeasured_or_irregular_fft",
        )

    if n == 256:
        if m == 128 and k <= 32:
            return InverseSelectionResult(
                spec=spec,
                selected_backend="direct_idft",
                selection_mode="rule_based",
                reason="inverse_rule_fft256_m128_k32",
            )
        if m >= 128 and k <= 16:
            return InverseSelectionResult(
                spec=spec,
                selected_backend="direct_idft",
                selection_mode="rule_based",
                reason="inverse_rule_fft256_mge128_k16",
            )
        return InverseSelectionResult(
            spec=spec,
            selected_backend="cuda_irfft2",
            selection_mode="rule_based",
            reason="inverse_rule_fft256_fallback_irfft2",
        )

    if n == 512:
        if m <= 128 and k <= 32:
            return InverseSelectionResult(
                spec=spec,
                selected_backend="direct_idft",
                selection_mode="rule_based",
                reason="inverse_rule_fft512_mle128_k32",
            )
        if m > 128 and k <= 16:
            return InverseSelectionResult(
                spec=spec,
                selected_backend="direct_idft",
                selection_mode="rule_based",
                reason="inverse_rule_fft512_mgt128_k16",
            )
        return InverseSelectionResult(
            spec=spec,
            selected_backend="cuda_irfft2",
            selection_mode="rule_based",
            reason="inverse_rule_fft512_fallback_irfft2",
        )

    if m <= 1024 and k <= 32:
        return InverseSelectionResult(
            spec=spec,
            selected_backend="direct_idft",
            selection_mode="rule_based",
            reason="inverse_rule_fft1024plus_mle1024_k32",
        )
    if k <= 16:
        return InverseSelectionResult(
            spec=spec,
            selected_backend="direct_idft",
            selection_mode="rule_based",
            reason="inverse_rule_fft1024plus_k16",
        )
    return InverseSelectionResult(
        spec=spec,
        selected_backend="cuda_irfft2",
        selection_mode="rule_based",
        reason="inverse_rule_fft1024plus_fallback_irfft2",
    )


def select_native_highk_inverse_backend(
    spec: InverseSelectionSpec,
    cfg: InverseSelectorConfig | None = None,
) -> InverseSelectionResult:
    cfg = cfg or InverseSelectorConfig(default_backend="cufft_c2r")

    def _normalize_backend_name(name: str) -> str:
        if name in {"cuda_irfft2", "auto"}:
            return "cufft_c2r"
        if name == "direct":
            return "direct_idft"
        if name not in _NATIVE_HIGHK_INVERSE_BACKENDS:
            return "cufft_c2r"
        return name

    def _is_allowed(name: str) -> bool:
        if cfg.allowed_backends is not None and name not in cfg.allowed_backends:
            return False
        if name in cfg.excluded_backends:
            return False
        return True

    def _select_with_filter(candidate: str, selection_mode: str, reason: str) -> InverseSelectionResult:
        normalized = _normalize_backend_name(candidate)
        if _is_allowed(normalized):
            return InverseSelectionResult(
                spec=spec,
                selected_backend=normalized,
                selection_mode=selection_mode,
                reason=reason,
            )

        normalized_default = _normalize_backend_name(cfg.default_backend)
        if _is_allowed(normalized_default):
            return InverseSelectionResult(
                spec=spec,
                selected_backend=normalized_default,
                selection_mode="configured_default",
                reason=f"{reason}__filtered_to_default_{normalized_default}",
            )

        for backend_name in _NATIVE_HIGHK_INVERSE_BACKENDS:
            if _is_allowed(backend_name):
                return InverseSelectionResult(
                    spec=spec,
                    selected_backend=backend_name,
                    selection_mode="configured_default",
                    reason=f"{reason}__filtered_to_first_allowed_{backend_name}",
                )

        return InverseSelectionResult(
            spec=spec,
            selected_backend="cufft_c2r",
            selection_mode="configured_default",
            reason=f"{reason}__filtered_no_allowed_backend_fallback_cufft",
        )

    if not cfg.use_rule_based_fallback:
        return _select_with_filter(
            cfg.default_backend,
            "configured_default",
            "native_inverse_rule_based_fallback_disabled",
        )

    max_fft = int(max(spec.padded_height, spec.padded_width))

    if not _is_power_of_two(spec.padded_height) or not _is_power_of_two(spec.padded_width):
        return _select_with_filter(
            "cufft_c2r",
            "rule_based",
            "native_inverse_irregular_fft_fallback_cufft",
        )

    if max_fft < 256:
        return _select_with_filter(
            "cufft_c2r",
            "rule_based",
            "native_inverse_small_fft_fallback_cufft",
        )
    # Current measured A100 evidence does not show a stable win-zone for the
    # custom pruned inverse backends under the native high-K whole-layer path.
    # Both inverse-only A/B and full-layer freeze regressions favor the library
    # C2R path across tested square, rectangular, and non-square points. Keep
    # the pruned backends available as explicit fixed options, but do not route
    # to them from the auto mainline until a real measured win-zone exists.
    return _select_with_filter(
        "cufft_c2r",
        "rule_based",
        "native_inverse_rule_mainline_cufft",
    )


def select_direct_bmm_layout_gather(
    spec: DirectBmmLayoutGatherSelectionSpec,
    cfg: DirectBmmLayoutGatherSelectorConfig | None = None,
) -> DirectBmmLayoutGatherSelectionResult:
    cfg = cfg or DirectBmmLayoutGatherSelectorConfig()
    if not cfg.use_rule_based_fallback:
        return DirectBmmLayoutGatherSelectionResult(
            spec=spec,
            enabled=bool(cfg.default_enabled),
            selection_mode="configured_default",
            reason="direct_bmm_rule_based_fallback_disabled",
        )

    if spec.device_name is None:
        return DirectBmmLayoutGatherSelectionResult(
            spec=spec,
            enabled=False,
            selection_mode="rule_based",
            reason="direct_bmm_rule_unmeasured_device",
        )

    device_name = str(spec.device_name)
    if "A100" in device_name:
        return DirectBmmLayoutGatherSelectionResult(
            spec=spec,
            enabled=False,
            selection_mode="rule_based",
            reason="direct_bmm_rule_a100_off",
        )
    if "4090" not in device_name:
        return DirectBmmLayoutGatherSelectionResult(
            spec=spec,
            enabled=False,
            selection_mode="rule_based",
            reason="direct_bmm_rule_unmeasured_device",
        )

    if not _is_power_of_two(spec.padded_height) or not _is_power_of_two(spec.padded_width):
        return DirectBmmLayoutGatherSelectionResult(
            spec=spec,
            enabled=False,
            selection_mode="rule_based",
            reason="direct_bmm_rule_irregular_fft_off",
        )

    if spec.padded_height != spec.padded_width:
        return DirectBmmLayoutGatherSelectionResult(
            spec=spec,
            enabled=False,
            selection_mode="rule_based",
            reason="direct_bmm_rule_nonsquare_off",
        )

    max_fft = int(max(spec.padded_height, spec.padded_width))
    if max_fft != 256:
        return DirectBmmLayoutGatherSelectionResult(
            spec=spec,
            enabled=False,
            selection_mode="rule_based",
            reason="direct_bmm_rule_unmeasured_fft_off",
        )

    if spec.channels < 64:
        return DirectBmmLayoutGatherSelectionResult(
            spec=spec,
            enabled=False,
            selection_mode="rule_based",
            reason="direct_bmm_rule_small_c_off",
        )

    k = int(max(spec.modes_h, spec.modes_w))
    c = int(spec.channels)
    bs = int(spec.batch_size)

    # Current whole-layer vendor-backed RTX4090 A/B only supports a narrow
    # exact win-zone above ~1.03x:
    # - bs=1,  C=64,  fft=256, K=32
    # - bs=16, C=64,  fft=256, K=64
    # - bs=16, C=128, fft=256, K=64
    #
    # Keep `on` available for explicit experiments, but restrict `auto` to the
    # exact measured win-zone instead of generalizing from near-parity points.
    if (
        (bs == 1 and c == 64 and k == 32)
        or (bs == 16 and c == 64 and k == 64)
        or (bs == 16 and c == 128 and k == 64)
    ):
        return DirectBmmLayoutGatherSelectionResult(
            spec=spec,
            enabled=True,
            selection_mode="rule_based",
            reason="direct_bmm_rule_rtx4090_exact_win_zone",
        )

    return DirectBmmLayoutGatherSelectionResult(
        spec=spec,
        enabled=False,
        selection_mode="rule_based",
        reason="direct_bmm_rule_no_gt103_win_zone",
    )


def select_backend(db: ProfileDB, spec: SpectralOpSpec, cfg: SelectorConfig | None = None) -> SelectionResult:
    cfg = cfg or SelectorConfig()
    records = _valid(db.records, cfg)
    exact_candidates = [record for record in records if _same_exact_shape(record.spec, spec)]

    if exact_candidates:
        measured_best = min(exact_candidates, key=lambda record: record.median_ms)
        selected = _choose_from_candidates(exact_candidates, cfg)
        selected = _apply_direct_lowmode_guard(selected, exact_candidates, cfg)
        return SelectionResult(
            spec=spec,
            selected=selected,
            measured_best=measured_best,
            latency_gap=selected.median_ms / max(measured_best.median_ms, 1e-12),
            selection_mode="exact_profile",
            candidates=tuple(sorted(exact_candidates, key=lambda record: record.median_ms)),
        )

    if not cfg.allow_nearest:
        rule_backend = _rule_based_backend_name(spec, cfg)
        if rule_backend is None:
            raise LookupError("No exact profile for requested spec and nearest fallback is disabled.")
        compatible = [record for record in records if _shape_compatible(record.spec, spec)]
        if not compatible:
            raise LookupError("No compatible profile for requested spec.")
        by_backend: dict[str, ProfileRecord] = {}
        for record in compatible:
            current = by_backend.get(record.backend_name)
            if current is None or shape_distance(record.spec, spec) < shape_distance(current.spec, spec):
                by_backend[record.backend_name] = record
        if rule_backend not in by_backend:
            raise LookupError(f"Rule-based fallback selected {rule_backend}, but no compatible profile exists for it.")
        candidates = list(by_backend.values())
        selected = by_backend[rule_backend]
        measured_best = min(candidates, key=lambda record: record.median_ms)
        return SelectionResult(
            spec=spec,
            selected=selected,
            measured_best=measured_best,
            latency_gap=selected.median_ms / max(measured_best.median_ms, 1e-12),
            selection_mode="rule_based",
            candidates=tuple(sorted(candidates, key=lambda record: record.median_ms)),
        )

    compatible = [record for record in records if _shape_compatible(record.spec, spec)]
    if not compatible:
        raise LookupError("No compatible profile for requested spec.")

    by_backend: dict[str, ProfileRecord] = {}
    for record in compatible:
        current = by_backend.get(record.backend_name)
        if current is None or shape_distance(record.spec, spec) < shape_distance(current.spec, spec):
            by_backend[record.backend_name] = record

    nearest_candidates = list(by_backend.values())
    measured_best = min(nearest_candidates, key=lambda record: record.median_ms)
    selected = _choose_from_candidates(nearest_candidates, cfg)
    selected = _apply_direct_lowmode_guard(selected, nearest_candidates, cfg)

    full_fft = [record for record in nearest_candidates if record.backend_name == "full_fft"]
    if selected.backend_name != "full_fft" and full_fft:
        best_full_fft = min(full_fft, key=lambda record: record.median_ms)
        speedup = best_full_fft.median_ms / max(selected.median_ms, 1e-12)
        if speedup < cfg.nearest_profile_margin:
            selected = best_full_fft

    return SelectionResult(
        spec=spec,
        selected=selected,
        measured_best=measured_best,
        latency_gap=selected.median_ms / max(measured_best.median_ms, 1e-12),
        selection_mode="nearest_profile",
        candidates=tuple(sorted(nearest_candidates, key=lambda record: record.median_ms)),
    )
