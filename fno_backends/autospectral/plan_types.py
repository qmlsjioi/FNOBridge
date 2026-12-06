from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .device_caps import DeviceCaps


@dataclass(frozen=True)
class WorkloadSpec:
    """Canonical workload descriptor for cross-device spectral planning."""

    batch_size: int
    cin: int
    cout: int
    height: int
    width: int
    padded_height: int
    padded_width: int
    modes_h: int
    modes_w: int
    dtype: str
    exact_mode: bool = True
    workload: str = "fno_spectral_block"

    @property
    def packed_modes(self) -> int:
        return int(self.modes_h) * int(self.modes_w)

    @property
    def width_half(self) -> int:
        return int(self.padded_width) // 2 + 1

    @property
    def max_channels(self) -> int:
        return max(int(self.cin), int(self.cout))

    @property
    def mode_ratio_h(self) -> float:
        return float(self.modes_h) / max(float(self.padded_height), 1.0)

    @property
    def mode_ratio_w(self) -> float:
        return float(self.modes_w) / max(float(self.width_half), 1.0)

    @property
    def mode_ratio(self) -> float:
        return max(self.mode_ratio_h, self.mode_ratio_w)

    @property
    def mode_ratio_class(self) -> str:
        ratio = self.mode_ratio
        if ratio <= 1.0 / 16.0:
            return "low"
        if ratio <= 1.0 / 8.0:
            return "mid"
        return "high"

    @property
    def shape_class(self) -> str:
        return "square" if int(self.padded_height) == int(self.padded_width) else "nonsquare"

    @property
    def fft_class(self) -> str:
        h = int(self.padded_height)
        w = int(self.padded_width)
        power2 = (h > 0 and (h & (h - 1)) == 0) and (w > 0 and (w & (w - 1)) == 0)
        return "power2" if power2 else "fft_friendly_composite"

    @property
    def channel_class(self) -> str:
        return "square_channels" if int(self.cin) == int(self.cout) else "rect_channels"

    @property
    def channel_direction(self) -> str:
        if int(self.cin) == int(self.cout):
            return "square"
        return "downproj" if int(self.cin) > int(self.cout) else "upproj"

    def key_parts(self) -> tuple[Any, ...]:
        return (
            self.workload,
            self.batch_size,
            self.cin,
            self.cout,
            self.height,
            self.width,
            self.padded_height,
            self.padded_width,
            self.modes_h,
            self.modes_w,
            self.dtype,
            self.exact_mode,
        )


@dataclass(frozen=True)
class PlanCandidate:
    """Structured execution-plan candidate emitted by a cross-device planner."""

    backend_family: str
    frontend_impl: str = "auto"
    gather_impl: str = "auto"
    spectral_mul_impl: str = "auto"
    spectral_layout: str = "auto"
    scatter_impl: str = "auto"
    inverse_backend: str = "auto"
    highk_irfft_variant: str = "auto"
    skip_conv_impl: str = "auto"
    tail_epilogue_impl: str = "auto"
    batch_chunk_size: int = 0
    workspace_policy: str = "default"
    retention_policy: str = "materialize_all_safe"
    exact_mode: bool = True
    notes: str = ""

    @property
    def chunk_size(self) -> int | None:
        return None if int(self.batch_chunk_size) <= 0 else int(self.batch_chunk_size)

    def key_parts(self) -> tuple[Any, ...]:
        return (
            self.backend_family,
            self.frontend_impl,
            self.gather_impl,
            self.spectral_mul_impl,
            self.spectral_layout,
            self.scatter_impl,
            self.inverse_backend,
            self.highk_irfft_variant,
            self.skip_conv_impl,
            self.tail_epilogue_impl,
            self.batch_chunk_size,
            self.workspace_policy,
            self.retention_policy,
            self.exact_mode,
        )


@dataclass
class PlanState:
    """Partial or complete structured plan state during planner search."""

    stage_index: int
    chosen_fields: dict[str, str | int | bool] = field(default_factory=dict)
    resident_buffers: set[str] = field(default_factory=set)
    materialized_buffers: set[str] = field(default_factory=set)
    estimated_peak_hbm_bytes: int = 0
    estimated_peak_fastmem_bytes: int = 0
    estimated_latency_ms: float = 0.0
    feasible: bool = True
    failure_reason: str | None = None


@dataclass(frozen=True)
class PlanChoice:
    """Final planner or planner+tuner decision."""

    candidate: PlanCandidate
    selection_mode: str
    planner_reason: str
    tuner_reason: str | None = None
    estimated_peak_hbm_bytes: int = 0
    estimated_peak_fastmem_bytes: int = 0
    estimated_latency_ms: float | None = None
    measured_latency_ms: float | None = None
    exact_mode: bool = True


@dataclass(frozen=True)
class FeasibilityEstimate:
    """Planner-facing legality and resource estimate for one candidate."""

    candidate: PlanCandidate
    workload: WorkloadSpec
    device_caps: DeviceCaps
    feasible: bool
    exactness_preserved: bool
    failure_reason: str | None
    requires_chunking: bool
    chunk_size_used: int | None
    peak_hbm_bytes: int
    peak_fastmem_bytes: int
    workspace_bytes: int
    materialized_buffer_bytes: int
    estimated_launch_count: int
    estimated_latency_score: float
    resident_buffers: tuple[str, ...] = ()
    materialized_buffers: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "candidate": {
                "backend_family": self.candidate.backend_family,
                "frontend_impl": self.candidate.frontend_impl,
                "gather_impl": self.candidate.gather_impl,
                "spectral_mul_impl": self.candidate.spectral_mul_impl,
                "spectral_layout": self.candidate.spectral_layout,
                "scatter_impl": self.candidate.scatter_impl,
                "inverse_backend": self.candidate.inverse_backend,
                "highk_irfft_variant": self.candidate.highk_irfft_variant,
                "skip_conv_impl": self.candidate.skip_conv_impl,
                "tail_epilogue_impl": self.candidate.tail_epilogue_impl,
                "batch_chunk_size": self.candidate.batch_chunk_size,
                "workspace_policy": self.candidate.workspace_policy,
                "retention_policy": self.candidate.retention_policy,
                "exact_mode": self.candidate.exact_mode,
            },
            "feasible": self.feasible,
            "exactness_preserved": self.exactness_preserved,
            "failure_reason": self.failure_reason,
            "requires_chunking": self.requires_chunking,
            "chunk_size_used": self.chunk_size_used,
            "peak_hbm_bytes": self.peak_hbm_bytes,
            "peak_fastmem_bytes": self.peak_fastmem_bytes,
            "workspace_bytes": self.workspace_bytes,
            "materialized_buffer_bytes": self.materialized_buffer_bytes,
            "estimated_launch_count": self.estimated_launch_count,
            "estimated_latency_score": self.estimated_latency_score,
            "resident_buffers": list(self.resident_buffers),
            "materialized_buffers": list(self.materialized_buffers),
            "metadata": self.metadata,
        }
