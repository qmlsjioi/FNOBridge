from __future__ import annotations

import math
from dataclasses import dataclass

from .device_caps import DeviceCaps
from .plan_types import FeasibilityEstimate, PlanCandidate, WorkloadSpec


_DTYPE_BYTES = {
    "fp32": 4,
    "float32": 4,
    "tf32": 4,
    "fp16": 2,
    "float16": 2,
    "bf16": 2,
    "bfloat16": 2,
}


def _real_dtype_bytes(dtype: str) -> int:
    return int(_DTYPE_BYTES.get(dtype.lower(), 4))


def _complex_dtype_bytes(dtype: str) -> int:
    return 2 * _real_dtype_bytes(dtype)


def _is_full_fft_family(family: str) -> bool:
    return family in {"full_fft", "safe_full_fft_chunked", "padded_exec_full_fft"}


def _is_hybrid_family(family: str) -> bool:
    return family == "hybrid_fft_gather"


def _is_cufft_fused_gather_family(family: str) -> bool:
    return family in {"fft_fused_gather", "fft_fused_gather_cuda_irfft2"}


def _is_cufft_fused_gather_mul_family(family: str) -> bool:
    return family == "fft_fused_gather_mul_cuda_irfft2"


def _is_experimental_separable_family(family: str) -> bool:
    return family == "experimental_separable_fft_library_skip"


def _is_native_highk_chunked_family(family: str) -> bool:
    return family in {"native_highk_library_skip_chunked", "padded_exec_native_highk_library_skip_chunked"}


def _is_native_highk_family(family: str) -> bool:
    return family in {
        "native_highk_library_skip",
        "native_highk_library_skip_chunked",
        "padded_exec_native_highk_library_skip",
        "padded_exec_native_highk_library_skip_chunked",
    }


@dataclass(frozen=True)
class MemoryBudgetPolicy:
    """Planner-side memory safety margins for a target device."""

    hard_fraction_of_total: float = 0.90
    safe_fraction_of_total: float = 0.82
    emergency_fraction_of_total: float = 0.95


@dataclass(frozen=True)
class WorkspaceFootprint:
    input_bytes: int
    output_bytes: int
    full_workspace_bytes: int
    x_modes_workspace_bytes: int
    y_modes_workspace_bytes: int
    z_workspace_bytes: int
    inverse_workspace_bytes: int
    spectral_real_workspace_bytes: int
    skip_workspace_bytes: int
    extra_materialized_bytes: int
    prepare_resident_bytes: int

    @property
    def workspace_bytes(self) -> int:
        return (
            self.full_workspace_bytes
            + self.x_modes_workspace_bytes
            + self.y_modes_workspace_bytes
            + self.z_workspace_bytes
            + self.inverse_workspace_bytes
            + self.spectral_real_workspace_bytes
            + self.skip_workspace_bytes
            + self.extra_materialized_bytes
            + self.prepare_resident_bytes
        )

    @property
    def base_live_bytes(self) -> int:
        return self.input_bytes + self.output_bytes


class FeasibilitySimulator:
    """Coarse legality and memory estimator for cross-device AutoSpectral plans."""

    def __init__(self, memory_policy: MemoryBudgetPolicy | None = None) -> None:
        self.memory_policy = memory_policy or MemoryBudgetPolicy()

    def estimate(
        self,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        candidate: PlanCandidate,
    ) -> FeasibilityEstimate:
        resolved_chunk = self._resolve_chunk_size(workload, candidate)
        effective_batch = resolved_chunk
        footprint = self._estimate_footprint(workload, candidate, effective_batch)
        peak_hbm = footprint.base_live_bytes + footprint.workspace_bytes
        peak_fastmem = self._estimate_peak_fastmem_bytes(workload, device_caps, candidate, effective_batch)
        launch_count = self._apply_chunk_launch_multiplier(
            workload,
            self._estimate_launch_count(candidate),
            resolved_chunk,
        )
        score = self._estimate_latency_score(
            workload=workload,
            device_caps=device_caps,
            candidate=candidate,
            peak_hbm_bytes=peak_hbm,
            launch_count=launch_count,
            chunk_size=resolved_chunk,
        )

        feasible, failure_reason, requires_chunking = self._classify_feasibility(
            workload=workload,
            device_caps=device_caps,
            candidate=candidate,
            peak_hbm_bytes=peak_hbm,
            peak_fastmem_bytes=peak_fastmem,
            chunk_size=resolved_chunk,
        )
        exactness_preserved = bool(workload.exact_mode and candidate.exact_mode)

        resident_buffers = self._resident_buffers(candidate)
        materialized_buffers = self._materialized_buffers(candidate)
        return FeasibilityEstimate(
            candidate=candidate,
            workload=workload,
            device_caps=device_caps,
            feasible=feasible,
            exactness_preserved=exactness_preserved,
            failure_reason=failure_reason,
            requires_chunking=requires_chunking,
            chunk_size_used=None if resolved_chunk >= workload.batch_size else resolved_chunk,
            peak_hbm_bytes=peak_hbm,
            peak_fastmem_bytes=peak_fastmem,
            workspace_bytes=footprint.workspace_bytes,
            materialized_buffer_bytes=footprint.extra_materialized_bytes,
            estimated_launch_count=launch_count,
            estimated_latency_score=score,
            resident_buffers=resident_buffers,
            materialized_buffers=materialized_buffers,
            metadata={
                "input_bytes": footprint.input_bytes,
                "output_bytes": footprint.output_bytes,
                "full_workspace_bytes": footprint.full_workspace_bytes,
                "x_modes_workspace_bytes": footprint.x_modes_workspace_bytes,
                "y_modes_workspace_bytes": footprint.y_modes_workspace_bytes,
                "z_workspace_bytes": footprint.z_workspace_bytes,
                "inverse_workspace_bytes": footprint.inverse_workspace_bytes,
                "spectral_real_workspace_bytes": footprint.spectral_real_workspace_bytes,
                "skip_workspace_bytes": footprint.skip_workspace_bytes,
                "extra_materialized_bytes": footprint.extra_materialized_bytes,
                "prepare_resident_bytes": footprint.prepare_resident_bytes,
            },
        )

    def _resolve_chunk_size(self, workload: WorkloadSpec, candidate: PlanCandidate) -> int:
        chunk = candidate.chunk_size
        if chunk is None or chunk <= 0:
            return int(workload.batch_size)
        return max(1, min(int(workload.batch_size), int(chunk)))

    def _estimate_footprint(
        self,
        workload: WorkloadSpec,
        candidate: PlanCandidate,
        effective_batch: int,
    ) -> WorkspaceFootprint:
        real_bytes = _real_dtype_bytes(workload.dtype)
        complex_bytes = _complex_dtype_bytes(workload.dtype)
        width_half = int(workload.width_half)
        packed_modes = int(workload.packed_modes)
        cin = int(workload.cin)
        cout = int(workload.cout)
        h = int(workload.padded_height)
        w = int(workload.padded_width)
        b = int(effective_batch)

        input_bytes = b * cin * h * w * real_bytes
        output_bytes = b * cout * h * w * real_bytes
        full_workspace_bytes = b * cin * h * width_half * complex_bytes
        x_modes_workspace_bytes = packed_modes * b * cin * complex_bytes
        y_modes_workspace_bytes = packed_modes * b * cout * complex_bytes
        z_workspace_bytes = b * cout * h * int(workload.modes_w) * complex_bytes
        inverse_workspace_bytes = b * cout * h * width_half * complex_bytes
        spectral_real_workspace_bytes = b * cout * h * w * real_bytes
        skip_workspace_bytes = b * cout * h * w * real_bytes
        prepare_resident_bytes = 0

        family = candidate.backend_family
        extra_materialized_bytes = 0
        if _is_full_fft_family(family):
            # Full FFT paths usually materialize more of the library output path.
            extra_materialized_bytes += b * cout * h * width_half * complex_bytes
        if _is_hybrid_family(family) or _is_cufft_fused_gather_family(family):
            # Hybrid keeps the full FFT plus packed low modes around.
            extra_materialized_bytes += y_modes_workspace_bytes
        if _is_cufft_fused_gather_mul_family(family):
            # Fused gather+mul directly produces y_modes and avoids the
            # materialized x_modes tensor.
            extra_materialized_bytes += y_modes_workspace_bytes
        if _is_experimental_separable_family(str(family)):
            # Separable/pruned FFT path keeps height-pruned front/inverse
            # workspaces and a compact width-domain inverse workspace resident.
            prepare_resident_bytes += b * cin * int(workload.modes_w) * h * complex_bytes
            prepare_resident_bytes += b * cout * int(workload.modes_w) * h * complex_bytes
            prepare_resident_bytes += inverse_workspace_bytes
            prepare_resident_bytes += skip_workspace_bytes
        if _is_native_highk_chunked_family(family):
            # Chunked execution lowers peak HBM at the cost of more launches,
            # not extra temporary buffers.
            pass
        if _is_native_highk_family(family):
            # Native prepare allocates additional resident workspaces that are
            # not fully captured by steady-state forward tensors.
            prepare_resident_bytes += inverse_workspace_bytes
            prepare_resident_bytes += z_workspace_bytes
            prepare_resident_bytes += max(y_modes_workspace_bytes, x_modes_workspace_bytes)
            if _is_native_highk_chunked_family(family):
                # Chunked native still carries a backend object and per-chunk
                # staging overhead during prepare; keep this conservative.
                prepare_resident_bytes += skip_workspace_bytes // 2
            else:
                prepare_resident_bytes += skip_workspace_bytes

        if candidate.workspace_policy == "compact_inverse":
            inverse_workspace_bytes //= 2
        if candidate.workspace_policy == "skip_reuse":
            spectral_real_workspace_bytes = max(spectral_real_workspace_bytes // 2, 0)
        if candidate.retention_policy == "retain_packed_modes":
            # Packed modes stay resident but do not change peak HBM beyond their
            # own workspace allocation.
            pass
        if candidate.retention_policy == "min_materialization_tail_fused":
            extra_materialized_bytes = max(extra_materialized_bytes - output_bytes, 0)
        if candidate.tail_epilogue_impl in {"auto", "flat"}:
            pass
        elif candidate.tail_epilogue_impl == "rowvec":
            extra_materialized_bytes += output_bytes // 4

        return WorkspaceFootprint(
            input_bytes=input_bytes,
            output_bytes=output_bytes,
            full_workspace_bytes=full_workspace_bytes,
            x_modes_workspace_bytes=x_modes_workspace_bytes,
            y_modes_workspace_bytes=y_modes_workspace_bytes,
            z_workspace_bytes=z_workspace_bytes,
            inverse_workspace_bytes=inverse_workspace_bytes,
            spectral_real_workspace_bytes=spectral_real_workspace_bytes,
            skip_workspace_bytes=skip_workspace_bytes,
            extra_materialized_bytes=extra_materialized_bytes,
            prepare_resident_bytes=prepare_resident_bytes,
        )

    def _estimate_peak_fastmem_bytes(
        self,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        candidate: PlanCandidate,
        effective_batch: int,
    ) -> int:
        del effective_batch
        # This is a coarse CTA-local staging estimate, not the full logical
        # tile footprint. Using the full spatial tile and all channels would
        # overestimate shared-memory pressure badly and reject nearly every
        # high-channel plan. Keep the model intentionally conservative but tied
        # to plausible staged subtiles.
        tile_h = min(int(workload.padded_height), 16)
        tile_w = min(int(workload.padded_width), 16)
        channels = max(int(workload.cin), int(workload.cout))
        real_bytes = _real_dtype_bytes(workload.dtype)
        complex_bytes = _complex_dtype_bytes(workload.dtype)
        staged_channels = min(channels, 16)
        base = tile_h * tile_w * staged_channels * real_bytes
        if _is_native_highk_family(str(candidate.backend_family)):
            staged_modes = min(max(int(workload.modes_w), 1), 8)
            base += tile_h * staged_modes * staged_channels * complex_bytes
        if _is_experimental_separable_family(str(candidate.backend_family)):
            staged_modes = min(max(int(workload.modes_w), 1), 8)
            base += tile_h * staged_modes * staged_channels * complex_bytes
        if candidate.skip_conv_impl == "cudnn_out_fused_bias":
            skip_stage_channels = min(int(workload.cout), 16)
            base += tile_h * tile_w * skip_stage_channels * real_bytes
        return int(base)

    def _estimate_launch_count(self, candidate: PlanCandidate) -> int:
        family = candidate.backend_family
        launches = 1
        if _is_full_fft_family(str(family)):
            launches = 6
        elif _is_hybrid_family(str(family)):
            launches = 7
        elif _is_cufft_fused_gather_mul_family(str(family)):
            launches = 3
        elif _is_cufft_fused_gather_family(str(family)):
            launches = 4
        elif _is_experimental_separable_family(str(family)):
            launches = 5
        elif _is_native_highk_family(str(family)):
            launches = 5

        if candidate.skip_conv_impl == "functional":
            launches += 1
        if candidate.tail_epilogue_impl not in {"auto", "flat"}:
            launches += 1
        return launches

    def _apply_chunk_launch_multiplier(
        self,
        workload: WorkloadSpec,
        launches: int,
        chunk_size: int,
    ) -> int:
        if chunk_size >= int(workload.batch_size):
            return int(launches)
        num_chunks = max(1, math.ceil(float(workload.batch_size) / float(chunk_size)))
        return int(launches) * num_chunks

    def _estimate_latency_score(
        self,
        *,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        candidate: PlanCandidate,
        peak_hbm_bytes: int,
        launch_count: int,
        chunk_size: int,
    ) -> float:
        base_work = (
            float(workload.batch_size)
            * float(max(workload.cin, workload.cout))
            * float(workload.padded_height)
            * float(workload.padded_width)
        )
        mode_work = (
            float(workload.batch_size)
            * float(workload.cin)
            * float(workload.cout)
            * float(max(workload.modes_h, 1))
            * float(max(workload.modes_w, 1))
        )
        family_name = str(candidate.backend_family)
        if _is_hybrid_family(family_name):
            family_factor = 0.92
        elif _is_cufft_fused_gather_mul_family(family_name):
            family_factor = 0.20
        elif _is_cufft_fused_gather_family(family_name):
            family_factor = 0.45
        elif _is_experimental_separable_family(family_name):
            family_factor = 0.50
        elif _is_native_highk_chunked_family(family_name):
            family_factor = 0.86
        elif _is_native_highk_family(family_name):
            family_factor = 0.78
        elif _is_full_fft_family(family_name):
            family_factor = 1.10 if candidate.chunk_size is not None else 1.00
        else:
            family_factor = 1.0
        launch_penalty = 0.02 * float(launch_count)
        chunk_penalty = 1.0 if chunk_size >= workload.batch_size else 1.0 + 0.15 * math.ceil(workload.batch_size / chunk_size)
        mem_scale = float(peak_hbm_bytes) / max(float(device_caps.total_global_mem_bytes or 1), 1.0)
        score = family_factor * (base_work * 1.0e-9 + mode_work * 2.0e-11) * chunk_penalty + launch_penalty + mem_scale

        max_fft = max(int(workload.padded_height), int(workload.padded_width))
        mode_ratio = float(workload.mode_ratio)
        max_channels = int(workload.max_channels)
        batch_size = int(workload.batch_size)
        device_family = str(device_caps.device_family)

        if device_family == "ada_4090":
            if _is_hybrid_family(str(candidate.backend_family)):
                if batch_size == 1 and max_channels >= 128 and mode_ratio >= (1.0 / 8.0):
                    score += 0.10
                if batch_size == 4 and max_channels >= 128 and mode_ratio >= (1.0 / 8.0):
                    score += 0.12
                if batch_size >= 16:
                    score += 0.20
            if _is_native_highk_chunked_family(str(candidate.backend_family)):
                if batch_size == 4 and max_fft >= 256 and max_channels >= 64 and mode_ratio <= (3.0 / 16.0):
                    score -= 0.55
                if batch_size >= 16 and max_fft >= 256 and max_channels >= 64 and mode_ratio <= (1.0 / 8.0):
                    score -= 0.32
                if batch_size == 4 and max_channels == 64 and max_fft >= 256 and mode_ratio >= (1.0 / 8.0):
                    score -= 0.24
                if batch_size >= 16 and max_channels == 64 and max_fft <= 256 and mode_ratio >= (1.0 / 8.0):
                    score -= 0.14
                if batch_size <= 16 and max_fft >= 512 and min(int(workload.padded_height), int(workload.padded_width)) >= 512 and mode_ratio <= (1.0 / 8.0):
                    score += 0.18
            if (
                _is_native_highk_family(str(candidate.backend_family))
                and not _is_native_highk_chunked_family(str(candidate.backend_family))
            ):
                if batch_size == 4 and max_fft >= 256 and max_channels >= 64 and mode_ratio <= (3.0 / 16.0):
                    score += 0.45
                if batch_size >= 16 and max_fft >= 256 and max_channels >= 64 and mode_ratio <= (1.0 / 8.0):
                    score += 0.22
                if batch_size == 4 and max_channels == 64 and max_fft >= 256 and mode_ratio >= (1.0 / 8.0):
                    score += 0.18
                if batch_size >= 16 and max_channels == 64 and max_fft <= 256 and mode_ratio >= (1.0 / 8.0):
                    score += 0.10
                if batch_size == 1 and max_channels >= 64 and mode_ratio >= (3.0 / 16.0):
                    score += 0.04
                if batch_size == 4 and max_channels >= 128 and mode_ratio >= (3.0 / 16.0):
                    score += 0.03

        return score

    def _classify_feasibility(
        self,
        *,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        candidate: PlanCandidate,
        peak_hbm_bytes: int,
        peak_fastmem_bytes: int,
        chunk_size: int,
    ) -> tuple[bool, str | None, bool]:
        total_mem = device_caps.total_global_mem_bytes
        if total_mem is None:
            return True, None, False

        hard_limit = int(float(total_mem) * self.memory_policy.hard_fraction_of_total)
        safe_limit = int(float(total_mem) * self.memory_policy.safe_fraction_of_total)
        emergency_limit = int(float(total_mem) * self.memory_policy.emergency_fraction_of_total)
        shared_limit = device_caps.max_shared_mem_per_block_bytes

        if shared_limit is not None and peak_fastmem_bytes > shared_limit:
            return False, "shared_memory_exceeded", False

        if peak_hbm_bytes <= safe_limit:
            return True, None, False

        if peak_hbm_bytes <= hard_limit:
            return True, "near_memory_limit", False

        if candidate.chunk_size is not None and chunk_size < workload.batch_size and peak_hbm_bytes <= emergency_limit:
            return True, "chunking_required", True

        if peak_hbm_bytes > emergency_limit:
            return False, "global_memory_exceeded", candidate.chunk_size is None and workload.batch_size > 1

        return False, "candidate_requires_chunking", True

    def _resident_buffers(self, candidate: PlanCandidate) -> tuple[str, ...]:
        resident = []
        if candidate.retention_policy in {"retain_packed_modes", "chunk_safe_min_resident"}:
            resident.append("packed_modes")
        if candidate.retention_policy in {"retain_skip_workspace", "chunk_safe_min_resident"}:
            resident.append("skip_workspace")
        return tuple(resident)

    def _materialized_buffers(self, candidate: PlanCandidate) -> tuple[str, ...]:
        materialized = ["full_workspace"]
        family = str(candidate.backend_family)
        if _is_hybrid_family(family) or _is_cufft_fused_gather_family(family) or _is_full_fft_family(family):
            materialized.append("x_modes_workspace")
        if _is_cufft_fused_gather_mul_family(family):
            materialized.append("y_modes_workspace")
        if _is_experimental_separable_family(family):
            materialized.extend(
                [
                    "separable_front_height_workspace",
                    "separable_inverse_height_workspace",
                    "separable_width_workspace",
                    "skip_workspace",
                ]
            )
        if _is_native_highk_family(family):
            materialized.extend(["y_modes_workspace", "z_workspace", "inverse_workspace"])
        if candidate.tail_epilogue_impl not in {"auto", "flat"}:
            materialized.append("tail_workspace")
        return tuple(materialized)
