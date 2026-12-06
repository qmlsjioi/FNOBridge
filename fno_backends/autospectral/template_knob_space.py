from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

from .device_caps import DeviceCaps
from .plan_types import PlanCandidate, WorkloadSpec


@dataclass(frozen=True)
class TemplateVariant:
    candidate: PlanCandidate
    family_name: str
    active_signature: tuple[Any, ...]
    knob_values: dict[str, Any] = field(default_factory=dict)
    source: str = "family_local"
    reason: str = ""


@dataclass(frozen=True)
class TemplateVariantExpansion:
    planner_candidate: PlanCandidate
    family_name: str
    variants: tuple[TemplateVariant, ...]
    notes: tuple[str, ...] = ()


def supports_family_local_tuning(candidate: PlanCandidate) -> bool:
    return str(candidate.backend_family) in {
        "native_highk_library_skip",
        "native_highk_library_skip_chunked",
        "padded_exec_native_highk_library_skip",
        "padded_exec_native_highk_library_skip_chunked",
    }


def expand_family_local_variants(
    candidate: PlanCandidate,
    *,
    workload: WorkloadSpec,
    device_caps: DeviceCaps,
) -> TemplateVariantExpansion:
    family_name = str(candidate.backend_family)
    if not supports_family_local_tuning(candidate):
        return TemplateVariantExpansion(
            planner_candidate=candidate,
            family_name=family_name,
            variants=(
                TemplateVariant(
                    candidate=candidate,
                    family_name=family_name,
                    active_signature=_active_signature(candidate, workload=workload),
                    knob_values={},
                    source="planner_passthrough",
                    reason="family_not_tunable",
                ),
            ),
            notes=("family_not_tunable",),
        )

    raw_variants = _expand_native_highk_library_skip(candidate, workload=workload, device_caps=device_caps)
    deduped: list[TemplateVariant] = []
    seen: set[tuple[Any, ...]] = set()
    for row in raw_variants:
        if row.active_signature in seen:
            continue
        seen.add(row.active_signature)
        deduped.append(row)
    notes: list[str] = []
    if len(deduped) < len(raw_variants):
        notes.append("deduped_effectively_equivalent_variants")
    return TemplateVariantExpansion(
        planner_candidate=candidate,
        family_name=family_name,
        variants=tuple(deduped),
        notes=tuple(notes),
    )


def _expand_native_highk_library_skip(
    candidate: PlanCandidate,
    *,
    workload: WorkloadSpec,
    device_caps: DeviceCaps,
) -> list[TemplateVariant]:
    variants: list[TemplateVariant] = []

    gather_options = _dedupe_keep_order([candidate.gather_impl, "auto", "generic", "tiled32x8"])
    scatter_options = _dedupe_keep_order([candidate.scatter_impl, "auto", "memset_scatter", "zero_full"])
    inverse_options = _dedupe_keep_order(
        [
            candidate.inverse_backend,
            "cufft_c2r",
            "cufft_c2r_defer_skip_tail",
            "direct_idft",
            "pruned_fft",
            "pruned_height_direct_width",
        ]
    )
    skip_options = _dedupe_keep_order([candidate.skip_conv_impl, "functional", "cudnn_out_fused_bias"])
    tail_options = _dedupe_keep_order([candidate.tail_epilogue_impl, "flat", "rowvec"])
    chunk_options = _native_chunk_options(candidate, workload=workload, device_caps=device_caps)
    padded_prefix = "padded_exec_" if str(candidate.backend_family).startswith("padded_exec_") else ""

    for chunk_size in chunk_options:
        backend_family = str(candidate.backend_family)
        if int(chunk_size) > 0:
            backend_family = f"{padded_prefix}native_highk_library_skip_chunked"
        else:
            backend_family = f"{padded_prefix}native_highk_library_skip"
        for gather_impl in gather_options:
            for scatter_impl in scatter_options:
                for inverse_backend in inverse_options:
                    for skip_conv_impl in skip_options:
                        for tail_epilogue_impl in tail_options:
                            tuned = replace(
                                candidate,
                                backend_family=backend_family,
                                gather_impl=str(gather_impl),
                                scatter_impl=str(scatter_impl),
                                inverse_backend=str(inverse_backend),
                                skip_conv_impl=str(skip_conv_impl),
                                tail_epilogue_impl=str(tail_epilogue_impl),
                                batch_chunk_size=int(chunk_size),
                                notes=f"{candidate.notes}|family_local",
                            )
                            active = _active_signature(tuned, workload=workload)
                            variants.append(
                                TemplateVariant(
                                    candidate=tuned,
                                    family_name=f"{padded_prefix}native_highk_library_skip",
                                    active_signature=active,
                                    knob_values={
                                        "gather_impl": str(gather_impl),
                                        "scatter_impl": str(scatter_impl),
                                        "inverse_backend": str(inverse_backend),
                                        "skip_conv_impl": str(skip_conv_impl),
                                        "tail_epilogue_impl": str(tail_epilogue_impl),
                                        "batch_chunk_size": int(chunk_size),
                                    },
                                    source="family_local_expand",
                                    reason="native_highk_library_skip_knob_expand",
                                )
                            )
    return variants


def _active_signature(candidate: PlanCandidate, *, workload: WorkloadSpec) -> tuple[Any, ...]:
    inverse_backend = str(candidate.inverse_backend)
    use_cufft_tail = inverse_backend in {"cufft_c2r", "cufft_c2r_defer_skip_tail"}
    has_skip_bias = True
    effective_skip_conv = str(candidate.skip_conv_impl)
    if effective_skip_conv == "cudnn_out_fused_bias" and (not use_cufft_tail or not has_skip_bias):
        effective_skip_conv = "functional"
    effective_tail = str(candidate.tail_epilogue_impl)
    if not use_cufft_tail:
        effective_tail = "flat"
    if int(workload.max_channels) < 64 and str(candidate.gather_impl) == "tiled32x8":
        # Keep the signature stable but reflect that this is likely not an active
        # win-zone distinction for small channels.
        pass
    return (
        str(candidate.backend_family),
        str(candidate.gather_impl),
        str(candidate.scatter_impl),
        inverse_backend,
        effective_skip_conv,
        effective_tail,
        int(candidate.batch_chunk_size),
    )


def _dedupe_keep_order(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        value = str(item)
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _native_chunk_options(
    candidate: PlanCandidate,
    *,
    workload: WorkloadSpec,
    device_caps: DeviceCaps,
) -> list[int]:
    batch_size = int(workload.batch_size)
    base_chunk = int(getattr(candidate, "batch_chunk_size", 0) or 0)
    options: list[int] = [base_chunk]
    if batch_size <= 1:
        return _dedupe_keep_order_ints(options)

    # Family-local tuning may change gather/scatter/tail/skip details inside a
    # chosen native family, but it should not silently cross the execution
    # regime boundary between unchunked and chunked plans. That boundary is
    # owned by planner-level feasibility and runtime memory policy. Allowing a
    # planner-selected unchunked candidate to expand into new chunked variants
    # introduced correctness regressions in the vendor-library validation path.
    if base_chunk <= 0:
        return [0]

    default_chunk = _default_family_local_chunk_size(workload=workload, device_caps=device_caps)
    if default_chunk > 0:
        options.append(default_chunk)

    current = default_chunk if default_chunk > 0 else base_chunk
    if current <= 0:
        current = max(1, int(math.ceil(float(batch_size) / 2.0)))
    for _ in range(2):
        next_chunk = max(1, int(math.ceil(float(current) * 0.75)))
        if next_chunk >= batch_size:
            next_chunk = batch_size - 1
        if next_chunk >= current:
            next_chunk = current - 1
        if next_chunk <= 0 or next_chunk == current:
            break
        options.append(next_chunk)
        current = next_chunk

    return _dedupe_keep_order_ints(
        [
            int(value)
            for value in options
            if 0 < int(value) < batch_size
        ]
    )


def _default_family_local_chunk_size(
    *,
    workload: WorkloadSpec,
    device_caps: DeviceCaps,
) -> int:
    if int(workload.batch_size) <= 1:
        return 0
    if str(device_caps.device_family) == "turing_2080ti":
        if _is_rtx2080ti_family_local_extreme_chunk_zone(workload=workload):
            return 1
        if _is_rtx2080ti_family_local_heavy_chunk_zone(workload=workload):
            target_chunks = 4 if int(workload.batch_size) >= 16 else 2
            chunk = int(math.ceil(float(workload.batch_size) / float(target_chunks)))
            return 0 if chunk >= int(workload.batch_size) else max(1, chunk)
        if _is_rtx2080ti_family_local_chunk_avoid_zone(workload=workload):
            return 0
    pressure = 0
    if int(workload.max_channels) >= 128:
        pressure += 1
    if max(int(workload.padded_height), int(workload.padded_width)) >= 512:
        pressure += 1
    if int(workload.batch_size) >= 8:
        pressure += 1
    device_scope = _device_scope_class(device_caps)
    if device_scope == "rtx4090":
        pressure += 1
    elif (
        device_scope == "a100"
        and int(workload.batch_size) >= 16
        and max(int(workload.padded_height), int(workload.padded_width)) >= 768
    ):
        pressure += 1
    if workload.mode_ratio <= (1.0 / 8.0):
        pressure += 1
    if pressure <= 1:
        return 0
    target_chunks = 2 if pressure <= 3 else 4
    chunk = int(math.ceil(float(workload.batch_size) / float(target_chunks)))
    if chunk >= int(workload.batch_size):
        return 0
    return max(1, chunk)


def _is_rtx2080ti_family_local_chunk_avoid_zone(
    *,
    workload: WorkloadSpec,
) -> bool:
    batch_size = int(workload.batch_size)
    max_channels = int(workload.max_channels)
    max_fft = max(int(workload.padded_height), int(workload.padded_width))
    min_fft = min(int(workload.padded_height), int(workload.padded_width))

    # Mirror the 2080Ti runtime mainline findings: on successfully runnable
    # small/prime regions and moderate bs16 C64 320x* shapes, synthetic
    # family-local chunk variants mainly add false positives.
    if batch_size <= 4 and max_channels <= 128:
        return True
    if max_fft <= 256:
        return True
    if batch_size >= 8 and max_channels <= 64 and min_fft <= 320 and max_fft <= 640:
        return True
    if batch_size >= 8 and max_channels <= 128 and max_fft <= 320:
        return True
    return False


def _is_rtx2080ti_family_local_heavy_chunk_zone(
    *,
    workload: WorkloadSpec,
) -> bool:
    batch_size = int(workload.batch_size)
    max_channels = int(workload.max_channels)
    max_fft = max(int(workload.padded_height), int(workload.padded_width))
    min_fft = min(int(workload.padded_height), int(workload.padded_width))
    return (
        (batch_size >= 16 and min_fft >= 640 and max_channels >= 64)
        or (batch_size >= 8 and max_fft >= 640 and max_channels >= 128)
    )


def _is_rtx2080ti_family_local_extreme_chunk_zone(
    *,
    workload: WorkloadSpec,
) -> bool:
    batch_size = int(workload.batch_size)
    cin = int(workload.cin)
    cout = int(workload.cout)
    max_channels = int(workload.max_channels)
    max_fft = max(int(workload.padded_height), int(workload.padded_width))
    min_fft = min(int(workload.padded_height), int(workload.padded_width))
    return (
        batch_size >= 16
        and max_channels >= 128
        and max_fft >= 640
        and (min_fft >= 640 or (cin == cout and float(workload.mode_ratio) > (1.0 / 8.0)))
    )


def _dedupe_keep_order_ints(items: list[int]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for item in items:
        value = int(item)
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _device_scope_class(device_caps: DeviceCaps) -> str:
    scope_fn = getattr(device_caps, "scope_class", None)
    if callable(scope_fn):
        return str(scope_fn())
    family = str(getattr(device_caps, "device_family", ""))
    if family == "ampere_a100":
        return "a100"
    if family == "ada_4090":
        return "rtx4090"
    if family == "turing_2080ti":
        return "rtx2080ti"
    return "other"
