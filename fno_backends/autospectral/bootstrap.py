from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .device_caps import DeviceCaps
from .plan_types import WorkloadSpec
from .planner import PlannerResult


@dataclass(frozen=True)
class BootstrapRecord:
    workload: WorkloadSpec
    planner_summary: dict[str, Any]
    allowed_backends: tuple[str, ...]
    selected_backend_family: str
    fallback_chain: tuple[str, ...]
    autotune_required: bool
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class BootstrapRegionSummary:
    region_key: str
    count: int
    selected_backend_histogram: dict[str, int]
    autotune_required_count: int
    mean_estimated_latency_ms: float | None
    median_estimated_latency_ms: float | None


@dataclass
class BootstrapArtifact:
    schema_version: int
    created_by: str
    created_at_unix: float
    rule_set_name: str | None
    operator_version: str
    device_summary: dict[str, Any]
    records: list[BootstrapRecord]
    region_summaries: list[BootstrapRegionSummary]
    metadata: dict[str, Any] = field(default_factory=dict)


def _region_key(workload: WorkloadSpec, device_caps: DeviceCaps) -> str:
    return "|".join(
        [
            f"device={device_caps.device_family}",
            f"device_mem={device_caps.memory_budget_class()}",
            f"shape={workload.shape_class}",
            f"fft={workload.fft_class}",
            f"ratio={workload.mode_ratio_class}",
            f"chan={workload.channel_class}",
            f"dir={workload.channel_direction}",
            f"dtype={workload.dtype}",
            f"exact={int(workload.exact_mode)}",
        ]
    )


def bootstrap_record_from_planner_result(planner_result: PlannerResult) -> BootstrapRecord:
    return BootstrapRecord(
        workload=planner_result.workload,
        planner_summary=planner_result.summary_dict(),
        allowed_backends=tuple(planner_result.generation.coarse_backends),
        selected_backend_family=str(planner_result.selected.candidate.backend_family),
        fallback_chain=tuple(row.candidate.backend_family for row in planner_result.fallback_chain),
        autotune_required=bool(planner_result.autotune_required),
        notes=tuple(planner_result.planner_notes),
    )


def summarize_bootstrap_regions(
    records: list[BootstrapRecord],
    device_caps: DeviceCaps,
) -> list[BootstrapRegionSummary]:
    grouped: dict[str, list[BootstrapRecord]] = {}
    for row in records:
        key = _region_key(row.workload, device_caps)
        grouped.setdefault(key, []).append(row)

    out: list[BootstrapRegionSummary] = []
    for key, items in grouped.items():
        selected_hist: dict[str, int] = {}
        latencies: list[float] = []
        for row in items:
            selected_hist[row.selected_backend_family] = selected_hist.get(row.selected_backend_family, 0) + 1
            value = row.planner_summary.get("selected_estimated_latency_ms")
            if value is not None:
                latencies.append(float(value))
        out.append(
            BootstrapRegionSummary(
                region_key=key,
                count=len(items),
                selected_backend_histogram=selected_hist,
                autotune_required_count=sum(1 for row in items if row.autotune_required),
                mean_estimated_latency_ms=None if not latencies else float(statistics.fmean(latencies)),
                median_estimated_latency_ms=None if not latencies else float(statistics.median(latencies)),
            )
        )
    out.sort(key=lambda row: row.region_key)
    return out


def build_bootstrap_artifact(
    *,
    planner_results: list[PlannerResult],
    device_caps: DeviceCaps,
    operator_version: str,
    created_by: str = "autospectral_bootstrap",
    metadata: dict[str, Any] | None = None,
) -> BootstrapArtifact:
    records = [bootstrap_record_from_planner_result(row) for row in planner_results]
    region_summaries = summarize_bootstrap_regions(records, device_caps)
    return BootstrapArtifact(
        schema_version=1,
        created_by=created_by,
        created_at_unix=time.time(),
        rule_set_name=None if not planner_results else planner_results[0].rule_set_name,
        operator_version=operator_version,
        device_summary=device_caps.summary_dict(),
        records=records,
        region_summaries=region_summaries,
        metadata=dict(metadata or {}),
    )


def save_bootstrap_artifact(artifact: BootstrapArtifact, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": int(artifact.schema_version),
        "created_by": artifact.created_by,
        "created_at_unix": float(artifact.created_at_unix),
        "rule_set_name": artifact.rule_set_name,
        "operator_version": artifact.operator_version,
        "device_summary": artifact.device_summary,
        "records": [
            {
                "workload": asdict(row.workload),
                "planner_summary": row.planner_summary,
                "allowed_backends": list(row.allowed_backends),
                "selected_backend_family": row.selected_backend_family,
                "fallback_chain": list(row.fallback_chain),
                "autotune_required": bool(row.autotune_required),
                "notes": list(row.notes),
            }
            for row in artifact.records
        ],
        "region_summaries": [
            {
                "region_key": row.region_key,
                "count": int(row.count),
                "selected_backend_histogram": row.selected_backend_histogram,
                "autotune_required_count": int(row.autotune_required_count),
                "mean_estimated_latency_ms": row.mean_estimated_latency_ms,
                "median_estimated_latency_ms": row.median_estimated_latency_ms,
            }
            for row in artifact.region_summaries
        ],
        "metadata": artifact.metadata,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
