from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .device_caps import DeviceCaps
from .profile_db import SpectralOpSpec


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _mode_ratio_class(spec: SpectralOpSpec, rules: dict[str, Any]) -> str:
    buckets = rules.get("derived_feature_buckets", {}).get("mode_ratio_class", {})
    low_leq = float(buckets.get("low_leq", 1.0 / 16.0))
    mid_leq = float(buckets.get("mid_leq", 1.0 / 8.0))
    ratio_h = float(spec.modes_h) / max(float(spec.padded_height), 1.0)
    ratio_w = float(spec.modes_w) / max(float(spec.padded_width), 1.0)
    ratio = max(ratio_h, ratio_w)
    if ratio <= low_leq:
        return "low"
    if ratio <= mid_leq:
        return "mid"
    return "high"


def _fft_class(spec: SpectralOpSpec) -> str:
    if _is_power_of_two(spec.padded_height) and _is_power_of_two(spec.padded_width):
        return "power2"
    return "fft_friendly_composite"


def _shape_class(spec: SpectralOpSpec) -> str:
    return "square" if spec.padded_height == spec.padded_width else "nonsquare"


def _channel_class(spec: SpectralOpSpec, metadata: dict[str, Any] | None) -> str:
    if metadata is not None:
        cin = metadata.get("cin")
        cout = metadata.get("cout")
        if cin is not None and cout is not None:
            return "square_channels" if int(cin) == int(cout) else "rect_channels"
    return "square_channels"


def _channel_direction(spec: SpectralOpSpec, metadata: dict[str, Any] | None) -> str:
    if metadata is not None:
        cin = metadata.get("cin")
        cout = metadata.get("cout")
        if cin is not None and cout is not None:
            cin_i = int(cin)
            cout_i = int(cout)
            if cin_i == cout_i:
                return "square"
            return "downproj" if cin_i > cout_i else "upproj"
    return "square"


def _work(spec: SpectralOpSpec, metadata: dict[str, Any] | None) -> int:
    if metadata is not None:
        cin = metadata.get("cin")
        cout = metadata.get("cout")
        if cin is not None and cout is not None:
            return int(spec.batch_size) * max(int(cin), int(cout))
    return int(spec.batch_size) * int(spec.channels)


def _cin_cout(spec: SpectralOpSpec, metadata: dict[str, Any] | None) -> tuple[int, int]:
    if metadata is not None:
        cin = metadata.get("cin")
        cout = metadata.get("cout")
        if cin is not None and cout is not None:
            return int(cin), int(cout)
    channels = int(spec.channels)
    return channels, channels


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


def _device_memory_budget_class(device_caps: DeviceCaps) -> str:
    memory_fn = getattr(device_caps, "memory_budget_class", None)
    if callable(memory_fn):
        return str(memory_fn())
    total_mem = getattr(device_caps, "total_global_mem_bytes", None)
    if total_mem is None:
        return "unknown"
    mem = int(total_mem)
    if mem >= 60 * 1024**3:
        return "xlarge"
    if mem >= 36 * 1024**3:
        return "large"
    if mem >= 20 * 1024**3:
        return "medium"
    return "small"


def _device_coarse_class(device_caps: DeviceCaps) -> str:
    coarse_fn = getattr(device_caps, "coarse_device_class", None)
    if callable(coarse_fn):
        return str(coarse_fn())
    scope = _device_scope_class(device_caps)
    if scope == "a100":
        return "datacenter_large"
    if scope == "rtx4090":
        return "consumer_24g"
    if scope == "rtx2080ti":
        return "consumer_11g"
    mem_class = _device_memory_budget_class(device_caps)
    if mem_class in {"xlarge", "large"}:
        return "datacenter_like"
    if mem_class == "medium":
        return "prosumer_like"
    return "other"


def _planner_features(
    spec: SpectralOpSpec,
    metadata: dict[str, Any] | None,
    rules: dict[str, Any],
    *,
    device_caps: DeviceCaps | None = None,
) -> dict[str, Any]:
    cin, cout = _cin_cout(spec, metadata)
    if device_caps is not None:
        device_name = str(device_caps.device_name)
        device_family = str(device_caps.device_family)
        device_scope_class = _device_scope_class(device_caps)
        device_memory_budget_class = _device_memory_budget_class(device_caps)
        device_coarse_class = _device_coarse_class(device_caps)
        supports_tf32 = bool(getattr(device_caps, "supports_tf32", True))
        sm_count = 0 if device_caps.sm_count is None else int(device_caps.sm_count)
        shared_mem_per_block_kb = (
            0.0
            if device_caps.max_shared_mem_per_block_bytes is None
            else float(device_caps.max_shared_mem_per_block_bytes) / 1024.0
        )
        l2_mb = 0.0 if device_caps.l2_bytes is None else float(device_caps.l2_bytes) / float(1024**2)
    else:
        device_name = str(spec.device_name)
        device_name_lower = device_name.lower()
        device_family = device_name_lower.replace(" ", "_")
        if "a100" in device_name_lower:
            device_family = "ampere_a100"
        elif "h100" in device_name_lower:
            device_family = "hopper_h100"
        elif "4090" in device_name_lower:
            device_family = "ada_4090"
        elif "2080 ti" in device_name_lower or "2080ti" in device_name_lower:
            device_family = "turing_2080ti"
        device_scope_class = "other"
        if "a100" in device_name_lower:
            device_scope_class = "a100"
        elif "4090" in device_name_lower:
            device_scope_class = "rtx4090"
        elif "2080 ti" in device_name_lower or "2080ti" in device_name_lower:
            device_scope_class = "rtx2080ti"
        device_memory_budget_class = "unknown"
        if "h100" in device_name_lower:
            device_memory_budget_class = "xlarge"
        elif "a100" in device_name_lower:
            device_memory_budget_class = "large"
        elif "4090" in device_name_lower or "3090" in device_name_lower:
            device_memory_budget_class = "medium"
        elif "2080 ti" in device_name_lower or "2080ti" in device_name_lower:
            device_memory_budget_class = "small"
        if device_scope_class == "a100":
            device_coarse_class = "datacenter_large"
        elif device_scope_class == "rtx4090":
            device_coarse_class = "consumer_24g"
        elif device_scope_class == "rtx2080ti":
            device_coarse_class = "consumer_11g"
        else:
            device_coarse_class = "other"
        supports_tf32 = True
        sm_count = 0
        shared_mem_per_block_kb = 0.0
        l2_mb = 0.0
    irregular_padded_fft = not (_is_power_of_two(spec.padded_height) and _is_power_of_two(spec.padded_width))
    return {
        "batch_size": int(spec.batch_size),
        "cin": cin,
        "cout": cout,
        "max_channels": max(cin, cout),
        "padded_height": int(spec.padded_height),
        "padded_width": int(spec.padded_width),
        "fft_min": min(int(spec.padded_height), int(spec.padded_width)),
        "mode_ratio_class": _mode_ratio_class(spec, rules),
        "fft_class": _fft_class(spec),
        "shape_class": _shape_class(spec),
        "channel_class": _channel_class(spec, metadata),
        "channel_direction": _channel_direction(spec, metadata),
        "work": _work(spec, metadata),
        "memory_budget_class": str(spec.memory_budget_class),
        "device_name": device_name,
        "device_family": device_family,
        "device_scope_class": device_scope_class,
        "device_coarse_class": device_coarse_class,
        "device_memory_budget_class": device_memory_budget_class,
        "supports_tf32": supports_tf32,
        "sm_count": sm_count,
        "shared_mem_per_block_kb": shared_mem_per_block_kb,
        "l2_mb": l2_mb,
        "irregular_padded_fft": irregular_padded_fft,
    }


def _condition_matches(features: dict[str, Any], cond: dict[str, Any]) -> bool:
    for key, expected in cond.items():
        if key.endswith("_ge"):
            base = key[:-3]
            if int(features.get(base, 0)) < int(expected):
                return False
            continue
        if key.endswith("_le"):
            base = key[:-3]
            if int(features.get(base, 0)) > int(expected):
                return False
            continue
        if key.endswith("_eq"):
            base = key[:-3]
            if features.get(base) != expected:
                return False
            continue
        if key.endswith("_in"):
            base = key[:-3]
            if features.get(base) not in set(expected):
                return False
            continue
        if features.get(key) != expected:
            return False
    return True


@dataclass(frozen=True)
class NativeTemplateSelection:
    name: str
    backend: str
    gather_impl: str
    scatter_impl: str
    inverse_backend: str
    skip_conv_impl: str
    tail_epilogue_impl: str
    selection_mode: str
    reason: str
    support_summary: str = ""
    notes: str = ""


@dataclass(frozen=True)
class PlannerRuleSet:
    name: str
    date: str
    device_scope: str
    execution_mode: str
    coarse_candidates: tuple[str, ...]
    payload: dict[str, Any]

    @staticmethod
    def load(path: str | Path) -> "PlannerRuleSet":
        payload = json.loads(Path(path).read_text())
        return PlannerRuleSet(
            name=str(payload.get("name", "unknown")),
            date=str(payload.get("date", "unknown")),
            device_scope=str(payload.get("device_scope", "")),
            execution_mode=str(payload.get("execution_mode", "exact")),
            coarse_candidates=tuple(payload.get("coarse_candidates", [])),
            payload=payload,
        )

    def candidate_backends(
        self,
        spec: SpectralOpSpec,
        *,
        metadata: dict[str, Any] | None = None,
        device_caps: DeviceCaps | None = None,
    ) -> tuple[str, ...]:
        if self.execution_mode != "exact":
            return self.coarse_candidates

        features = _planner_features(spec, metadata, self.payload, device_caps=device_caps)
        candidates = list(self.coarse_candidates)
        for rule in self.payload.get("coarse_family_rules", []):
            cond = dict(rule.get("if", {}))
            if not _condition_matches(features, cond):
                continue

            if "keep" in rule:
                keep = set(rule["keep"])
                if bool(rule.get("replace", False)):
                    candidates = [name for name in self.coarse_candidates if name in keep]
                else:
                    candidates = [name for name in candidates if name in keep]
            if "drop_first" in rule:
                drop = set(rule["drop_first"])
                candidates = [name for name in candidates if name not in drop]

        if not candidates:
            return self.coarse_candidates
        return tuple(candidates)

    def resolve_native_template(
        self,
        spec: SpectralOpSpec,
        *,
        metadata: dict[str, Any] | None = None,
        device_caps: DeviceCaps | None = None,
    ) -> NativeTemplateSelection | None:
        if self.execution_mode != "exact":
            return None

        features = _planner_features(spec, metadata, self.payload, device_caps=device_caps)
        for rule in self.payload.get("narrow_native_templates", []):
            cond = dict(rule.get("if", {}))
            if not _condition_matches(features, cond):
                continue
            config = dict(rule.get("set", {}))
            return NativeTemplateSelection(
                name=str(rule.get("name", "unknown_narrow_template")),
                backend=str(config.get("backend", "native_highk_library_skip")),
                gather_impl=str(config.get("gather_impl", "auto")),
                scatter_impl=str(config.get("scatter_impl", "auto")),
                inverse_backend=str(config.get("inverse_backend", "cufft_c2r")),
                skip_conv_impl=str(config.get("skip_conv_impl", "auto")),
                tail_epilogue_impl=str(config.get("tail_epilogue_impl", "flat")),
                selection_mode="rule_based",
                reason=str(rule.get("reason", rule.get("name", "narrow_native_template_match"))),
                support_summary=str(rule.get("support_summary", "")),
                notes=str(rule.get("notes", "")),
            )
        return None

    def autotune_relative_margin(
        self,
        spec: SpectralOpSpec,
        *,
        metadata: dict[str, Any] | None = None,
        device_caps: DeviceCaps | None = None,
        default: float = 0.08,
    ) -> float:
        features = _planner_features(spec, metadata, self.payload, device_caps=device_caps)
        policy = dict(self.payload.get("autotune_policy", {}))
        margin = float(policy.get("default_relative_margin", default))
        for rule in policy.get("relative_margin_rules", []):
            cond = dict(rule.get("if", {}))
            if _condition_matches(features, cond):
                margin = float(rule.get("set", margin))
        return margin

    def force_autotune(
        self,
        spec: SpectralOpSpec,
        *,
        metadata: dict[str, Any] | None = None,
        device_caps: DeviceCaps | None = None,
    ) -> bool:
        features = _planner_features(spec, metadata, self.payload, device_caps=device_caps)
        policy = dict(self.payload.get("autotune_policy", {}))
        for rule in policy.get("force_rules", []):
            cond = dict(rule.get("if", {}))
            if _condition_matches(features, cond):
                return True
        return False


def classify_memory_budget(spec: SpectralOpSpec, *, metadata: dict[str, Any] | None = None) -> str:
    cin = int(metadata.get("cin", spec.channels)) if metadata is not None else int(spec.channels)
    cout = int(metadata.get("cout", spec.channels)) if metadata is not None else int(spec.channels)
    batch_size = int(spec.batch_size)
    fft_h = int(spec.padded_height)
    fft_w = int(spec.padded_width)
    modes_h = int(spec.modes_h)
    modes_w = int(spec.modes_w)

    spatial_work = batch_size * max(cin, cout) * fft_h * fft_w
    mode_work = batch_size * cin * cout * max(modes_h, 1) * max(modes_w, 1)
    score = spatial_work + mode_work

    if score >= 2_500_000_000:
        return "oom_risk"
    if score >= 800_000_000:
        return "high"
    if score >= 250_000_000:
        return "medium"
    return "low"
