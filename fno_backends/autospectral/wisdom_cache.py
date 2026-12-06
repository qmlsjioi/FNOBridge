from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .device_caps import DeviceCaps
from .plan_types import PlanCandidate, WorkloadSpec
from .planner import PlannerResult


def _candidate_to_dict(candidate: PlanCandidate) -> dict[str, Any]:
    return {
        "backend_family": candidate.backend_family,
        "frontend_impl": candidate.frontend_impl,
        "gather_impl": candidate.gather_impl,
        "spectral_mul_impl": candidate.spectral_mul_impl,
        "spectral_layout": candidate.spectral_layout,
        "scatter_impl": candidate.scatter_impl,
        "inverse_backend": candidate.inverse_backend,
        "highk_irfft_variant": candidate.highk_irfft_variant,
        "skip_conv_impl": candidate.skip_conv_impl,
        "tail_epilogue_impl": candidate.tail_epilogue_impl,
        "batch_chunk_size": int(candidate.batch_chunk_size),
        "workspace_policy": candidate.workspace_policy,
        "retention_policy": candidate.retention_policy,
        "exact_mode": bool(candidate.exact_mode),
        "notes": candidate.notes,
    }


def _candidate_from_dict(payload: dict[str, Any]) -> PlanCandidate:
    return PlanCandidate(
        backend_family=str(payload.get("backend_family", "full_fft")),
        frontend_impl=str(payload.get("frontend_impl", "auto")),
        gather_impl=str(payload.get("gather_impl", "auto")),
        spectral_mul_impl=str(payload.get("spectral_mul_impl", "auto")),
        spectral_layout=str(payload.get("spectral_layout", "auto")),
        scatter_impl=str(payload.get("scatter_impl", "auto")),
        inverse_backend=str(payload.get("inverse_backend", "auto")),
        highk_irfft_variant=str(payload.get("highk_irfft_variant", "auto")),
        skip_conv_impl=str(payload.get("skip_conv_impl", "auto")),
        tail_epilogue_impl=str(payload.get("tail_epilogue_impl", "auto")),
        batch_chunk_size=int(payload.get("batch_chunk_size", 0)),
        workspace_policy=str(payload.get("workspace_policy", "default")),
        retention_policy=str(payload.get("retention_policy", "materialize_all_safe")),
        exact_mode=bool(payload.get("exact_mode", True)),
        notes=str(payload.get("notes", "")),
    )


def make_wisdom_key(
    *,
    workload: WorkloadSpec,
    device_caps: DeviceCaps,
    operator_version: str,
    planner_rule_set_name: str | None,
) -> str:
    cc = "unknown" if device_caps.compute_capability is None else f"{device_caps.compute_capability[0]}.{device_caps.compute_capability[1]}"
    rule_name = planner_rule_set_name or "none"
    return (
        f"{operator_version}|{rule_name}|"
        f"{device_caps.device_family}|{device_caps.device_name}|cc{cc}|mem{device_caps.memory_budget_class()}|"
        f"{workload.workload}|B{workload.batch_size}|Cin{workload.cin}|Cout{workload.cout}|"
        f"H{workload.height}W{workload.width}|P{workload.padded_height}x{workload.padded_width}|"
        f"K{workload.modes_h}x{workload.modes_w}|{workload.dtype}|exact{int(workload.exact_mode)}"
    )


@dataclass(frozen=True)
class WisdomMeasurement:
    candidate: PlanCandidate
    measured_latency_ms: float
    source: str
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class WisdomEntry:
    key: str
    operator_version: str
    planner_rule_set_name: str | None
    device_summary: dict[str, Any]
    workload_summary: dict[str, Any]
    selected_candidate: PlanCandidate
    planner_default_candidate: PlanCandidate
    measurements: list[WisdomMeasurement] = field(default_factory=list)
    created_at_unix: float = field(default_factory=time.time)
    updated_at_unix: float = field(default_factory=time.time)
    hit_count: int = 0
    failure_count: int = 0
    stale: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def best_latency_ms(self) -> float | None:
        if not self.measurements:
            return None
        return min(float(row.measured_latency_ms) for row in self.measurements)


@dataclass
class WisdomCache:
    schema_version: int
    created_by: str
    entries: dict[str, WisdomEntry]
    metadata: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str) -> WisdomEntry | None:
        return self.entries.get(key)

    def put(self, entry: WisdomEntry) -> None:
        self.entries[entry.key] = entry

    def mark_hit(self, key: str) -> None:
        entry = self.entries.get(key)
        if entry is None:
            return
        entry.hit_count += 1
        entry.updated_at_unix = time.time()

    def mark_failure(self, key: str, *, notes: str = "") -> None:
        entry = self.entries.get(key)
        if entry is None:
            return
        entry.failure_count += 1
        entry.updated_at_unix = time.time()
        if notes:
            entry.metadata["last_failure_notes"] = notes

    def invalidate(
        self,
        key: str,
        *,
        reason: str = "",
        hard: bool = False,
    ) -> None:
        entry = self.entries.get(key)
        if entry is None:
            return
        entry.stale = True
        entry.updated_at_unix = time.time()
        if reason:
            entry.metadata["stale_reason"] = reason
        if hard:
            entry.metadata["hard_invalidated"] = True


def make_empty_wisdom_cache(created_by: str = "autospectral") -> WisdomCache:
    return WisdomCache(schema_version=1, created_by=created_by, entries={}, metadata={})


def load_wisdom_cache(path: Path) -> WisdomCache:
    if not path.exists():
        return make_empty_wisdom_cache(created_by="autospectral")
    payload = json.loads(path.read_text())
    entries: dict[str, WisdomEntry] = {}
    for key, row in dict(payload.get("entries", {})).items():
        measurements = [
            WisdomMeasurement(
                candidate=_candidate_from_dict(item["candidate"]),
                measured_latency_ms=float(item["measured_latency_ms"]),
                source=str(item.get("source", "unknown")),
                notes=str(item.get("notes", "")),
                metadata=dict(item.get("metadata", {})),
            )
            for item in row.get("measurements", [])
        ]
        entries[key] = WisdomEntry(
            key=key,
            operator_version=str(row.get("operator_version", "unknown")),
            planner_rule_set_name=row.get("planner_rule_set_name"),
            device_summary=dict(row.get("device_summary", {})),
            workload_summary=dict(row.get("workload_summary", {})),
            selected_candidate=_candidate_from_dict(dict(row["selected_candidate"])),
            planner_default_candidate=_candidate_from_dict(dict(row["planner_default_candidate"])),
            measurements=measurements,
            created_at_unix=float(row.get("created_at_unix", time.time())),
            updated_at_unix=float(row.get("updated_at_unix", time.time())),
            hit_count=int(row.get("hit_count", 0)),
            failure_count=int(row.get("failure_count", 0)),
            stale=bool(row.get("stale", False)),
            metadata=dict(row.get("metadata", {})),
        )
    return WisdomCache(
        schema_version=int(payload.get("schema_version", 1)),
        created_by=str(payload.get("created_by", "autospectral")),
        entries=entries,
        metadata=dict(payload.get("metadata", {})),
    )


def save_wisdom_cache(cache: WisdomCache, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": int(cache.schema_version),
        "created_by": cache.created_by,
        "metadata": cache.metadata,
        "entries": {
            key: {
                "key": entry.key,
                "operator_version": entry.operator_version,
                "planner_rule_set_name": entry.planner_rule_set_name,
                "device_summary": entry.device_summary,
                "workload_summary": entry.workload_summary,
                "selected_candidate": _candidate_to_dict(entry.selected_candidate),
                "planner_default_candidate": _candidate_to_dict(entry.planner_default_candidate),
                "measurements": [
                    {
                        "candidate": _candidate_to_dict(row.candidate),
                        "measured_latency_ms": float(row.measured_latency_ms),
                        "source": row.source,
                        "notes": row.notes,
                        "metadata": row.metadata,
                    }
                    for row in entry.measurements
                ],
                "created_at_unix": float(entry.created_at_unix),
                "updated_at_unix": float(entry.updated_at_unix),
                "hit_count": int(entry.hit_count),
                "failure_count": int(entry.failure_count),
                "stale": bool(entry.stale),
                "metadata": entry.metadata,
            }
            for key, entry in cache.entries.items()
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def make_wisdom_entry_from_planner_result(
    *,
    planner_result: PlannerResult,
    operator_version: str,
    selected_candidate: PlanCandidate,
    measurements: list[WisdomMeasurement],
    metadata: dict[str, Any] | None = None,
) -> WisdomEntry:
    key = make_wisdom_key(
        workload=planner_result.workload,
        device_caps=planner_result.device_caps,
        operator_version=operator_version,
        planner_rule_set_name=planner_result.rule_set_name,
    )
    return WisdomEntry(
        key=key,
        operator_version=operator_version,
        planner_rule_set_name=planner_result.rule_set_name,
        device_summary=planner_result.device_caps.summary_dict(),
        workload_summary={
            "batch_size": int(planner_result.workload.batch_size),
            "cin": int(planner_result.workload.cin),
            "cout": int(planner_result.workload.cout),
            "height": int(planner_result.workload.height),
            "width": int(planner_result.workload.width),
            "padded_height": int(planner_result.workload.padded_height),
            "padded_width": int(planner_result.workload.padded_width),
            "modes_h": int(planner_result.workload.modes_h),
            "modes_w": int(planner_result.workload.modes_w),
            "dtype": planner_result.workload.dtype,
            "exact_mode": bool(planner_result.workload.exact_mode),
            "workload": planner_result.workload.workload,
        },
        selected_candidate=selected_candidate,
        planner_default_candidate=planner_result.selected.candidate,
        measurements=measurements,
        metadata=dict(metadata or {}),
    )
