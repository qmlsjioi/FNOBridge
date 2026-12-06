from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SpectralOpSpec:
    """Shape key for an AutoSpectral candidate measurement."""

    dim: str
    scope: str
    batch_size: int
    channels: int
    height: int
    width: int
    padded_height: int
    padded_width: int
    modes_h: int
    modes_w: int
    dtype: str
    device_name: str
    memory_budget_class: str = "unknown"
    allow_tf32: bool = False
    workload: str = "operator"
    layers: int | None = None

    def key_parts(self) -> tuple[Any, ...]:
        return (
            self.workload,
            self.dim,
            self.scope,
            self.batch_size,
            self.channels,
            self.height,
            self.width,
            self.padded_height,
            self.padded_width,
            self.modes_h,
            self.modes_w,
            self.dtype,
            self.device_name,
            self.memory_budget_class,
            self.allow_tf32,
            self.layers,
        )


@dataclass(frozen=True)
class BackendProfile:
    name: str
    implementation: str
    version: str = "seed"


@dataclass
class ProfileRecord:
    key: str
    spec: SpectralOpSpec
    backend: BackendProfile
    median_ms: float
    mean_ms: float | None = None
    min_ms: float | None = None
    max_ms: float | None = None
    rel_l2: float | None = None
    max_abs: float | None = None
    peak_allocated_mb: float | None = None
    peak_reserved_mb: float | None = None
    exact: bool = True
    status: str = "valid"
    source_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def backend_name(self) -> str:
        return self.backend.name


@dataclass
class ProfileDB:
    schema_version: int
    created_by: str
    records: list[ProfileRecord]
    metadata: dict[str, Any] = field(default_factory=dict)

    def valid_records(self) -> list[ProfileRecord]:
        return [record for record in self.records if record.status == "valid" and record.exact]


def make_profile_key(spec: SpectralOpSpec, backend: BackendProfile) -> str:
    shape = (
        f"{spec.workload}|{spec.dim}|{spec.scope}|"
        f"B{spec.batch_size}|C{spec.channels}|"
        f"H{spec.height}W{spec.width}|P{spec.padded_height}x{spec.padded_width}|"
        f"K{spec.modes_h}x{spec.modes_w}|{spec.dtype}|mb{spec.memory_budget_class}|tf32{int(spec.allow_tf32)}|"
        f"{spec.device_name}|L{spec.layers}"
    )
    return f"{shape}|{backend.name}|{backend.implementation}|{backend.version}"


def _spec_from_dict(payload: dict[str, Any]) -> SpectralOpSpec:
    return SpectralOpSpec(**payload)


def _backend_from_dict(payload: dict[str, Any]) -> BackendProfile:
    return BackendProfile(**payload)


def _record_from_dict(payload: dict[str, Any]) -> ProfileRecord:
    data = dict(payload)
    data["spec"] = _spec_from_dict(data["spec"])
    data["backend"] = _backend_from_dict(data["backend"])
    return ProfileRecord(**data)


def load_profile_db(path: Path) -> ProfileDB:
    payload = json.loads(path.read_text())
    return ProfileDB(
        schema_version=int(payload.get("schema_version", 1)),
        created_by=str(payload.get("created_by", "unknown")),
        metadata=dict(payload.get("metadata", {})),
        records=[_record_from_dict(row) for row in payload.get("records", [])],
    )


def save_profile_db(db: ProfileDB, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": db.schema_version,
        "created_by": db.created_by,
        "metadata": db.metadata,
        "records": [asdict(record) for record in db.records],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
