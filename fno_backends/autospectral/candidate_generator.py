from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

from .device_caps import DeviceCaps
from .plan_types import PlanCandidate, WorkloadSpec
from .planner_rules import PlannerRuleSet, classify_memory_budget
from .profile_db import SpectralOpSpec


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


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
class CandidateGeneratorConfig:
    max_coarse_backends: int = 3
    max_candidates_per_family: int = 6
    max_total_candidates: int = 16
    prefer_cudnn_skip_if_available: bool = True
    emit_chunked_candidates: bool = True
    emit_safe_full_fft_chunked: bool = True
    # Disabled by default after the 2026-06-04 current-stream recheck. The
    # previous CUDA-graph speedups were inflated by launching the extension on
    # the default stream outside the capture stream; with correct stream usage
    # both fused-gather families underperform native on the focused low-FFT grid.
    emit_cufft_fused_gather_cuda_irfft2: bool = False
    emit_cufft_fused_gather_mul_cuda_irfft2: bool = False
    emit_experimental_separable_fft_library_skip: bool = True
    emergency_chunk_size_floor: int = 1
    native_chunk_ladder_enabled: bool = True
    native_chunk_ladder_max_extra: int = 2


@dataclass(frozen=True)
class GeneratedCandidate:
    candidate: PlanCandidate
    source: str
    reason: str


@dataclass(frozen=True)
class CandidateGenerationResult:
    workload: WorkloadSpec
    device_caps: DeviceCaps
    rule_set_name: str | None
    workload_memory_budget_class: str
    coarse_backends: tuple[str, ...]
    candidates: tuple[GeneratedCandidate, ...]
    narrow_template_name: str | None = None
    planner_notes: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "rule_set_name": self.rule_set_name,
            "workload_memory_budget_class": self.workload_memory_budget_class,
            "coarse_backends": list(self.coarse_backends),
            "narrow_template_name": self.narrow_template_name,
            "planner_notes": list(self.planner_notes),
            "candidate_count": len(self.candidates),
            "candidates": [
                {
                    "backend_family": row.candidate.backend_family,
                    "gather_impl": row.candidate.gather_impl,
                    "scatter_impl": row.candidate.scatter_impl,
                    "inverse_backend": row.candidate.inverse_backend,
                    "skip_conv_impl": row.candidate.skip_conv_impl,
                    "tail_epilogue_impl": row.candidate.tail_epilogue_impl,
                    "batch_chunk_size": row.candidate.batch_chunk_size,
                    "workspace_policy": row.candidate.workspace_policy,
                    "retention_policy": row.candidate.retention_policy,
                    "source": row.source,
                    "reason": row.reason,
                }
                for row in self.candidates
            ],
            "metadata": self.metadata,
        }


def make_planner_rule_spec(
    workload: WorkloadSpec,
    device_caps: DeviceCaps,
) -> tuple[SpectralOpSpec, str]:
    provisional = SpectralOpSpec(
        workload=workload.workload,
        dim="2d",
        scope="layer",
        batch_size=int(workload.batch_size),
        channels=int(workload.max_channels),
        height=int(workload.height),
        width=int(workload.width),
        padded_height=int(workload.padded_height),
        padded_width=int(workload.padded_width),
        modes_h=int(workload.modes_h),
        modes_w=int(workload.modes_w),
        dtype=str(workload.dtype),
        device_name=str(device_caps.device_name),
        memory_budget_class="unknown",
        allow_tf32=bool(device_caps.supports_tf32),
        layers=1,
    )
    metadata = {"cin": int(workload.cin), "cout": int(workload.cout)}
    memory_budget_class = classify_memory_budget(provisional, metadata=metadata)
    return replace(provisional, memory_budget_class=memory_budget_class), memory_budget_class


class CandidateGenerator:
    """Generate a bounded set of planner-visible AutoSpectral candidates."""

    def __init__(self, config: CandidateGeneratorConfig | None = None) -> None:
        self.config = config or CandidateGeneratorConfig()

    def generate(
        self,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        rule_set: PlannerRuleSet | None = None,
    ) -> CandidateGenerationResult:
        spec, workload_mem_class = make_planner_rule_spec(workload, device_caps)
        features = self._planner_features(workload, device_caps, workload_mem_class)
        coarse_backends = self._resolve_coarse_backends(workload, spec, device_caps, rule_set, features)
        narrow_template = None
        if rule_set is not None and bool(workload.exact_mode):
            narrow_template = rule_set.resolve_native_template(
                spec,
                metadata={"cin": int(workload.cin), "cout": int(workload.cout)},
                device_caps=device_caps,
            )

        generated: list[GeneratedCandidate] = []
        notes: list[str] = []

        if narrow_template is not None:
            generated.append(
                GeneratedCandidate(
                    candidate=self._candidate_from_narrow_template(workload, narrow_template),
                    source="narrow_native_template",
                    reason=narrow_template.reason,
                )
            )
            notes.append(f"narrow_template={narrow_template.name}")

        for backend_family in coarse_backends:
            generated.extend(
                self._generate_family_candidates(
                    workload=workload,
                    device_caps=device_caps,
                    rule_set=rule_set,
                    backend_family=backend_family,
                    features=features,
                    workload_mem_class=workload_mem_class,
                )
            )

        deduped = self._dedupe(generated)
        if len(deduped) > self.config.max_total_candidates:
            deduped = deduped[: self.config.max_total_candidates]
            notes.append("candidate_cap_applied")

        return CandidateGenerationResult(
            workload=workload,
            device_caps=device_caps,
            rule_set_name=None if rule_set is None else rule_set.name,
            workload_memory_budget_class=workload_mem_class,
            coarse_backends=coarse_backends,
            candidates=tuple(deduped),
            narrow_template_name=None if narrow_template is None else narrow_template.name,
            planner_notes=tuple(notes),
            metadata={
                "device_memory_budget_class": device_caps.memory_budget_class(),
                "fft_class": features["fft_class"],
                "mode_ratio_class": features["mode_ratio_class"],
                "shape_class": features["shape_class"],
                "channel_class": features["channel_class"],
                "channel_direction": features["channel_direction"],
            },
        )

    def generate_emergency_chunked_candidates(
        self,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        rule_set: PlannerRuleSet | None = None,
    ) -> tuple[GeneratedCandidate, ...]:
        if int(workload.batch_size) <= 1:
            return ()

        spec, workload_mem_class = make_planner_rule_spec(workload, device_caps)
        features = self._planner_features(workload, device_caps, workload_mem_class)
        forced_chunk = max(1, int(self.config.emergency_chunk_size_floor))
        forced_chunk = min(forced_chunk, int(workload.batch_size))
        rows: list[GeneratedCandidate] = []
        native_backend_family = (
            "padded_exec_native_highk_library_skip_chunked"
            if not bool(workload.exact_mode)
            else "native_highk_library_skip_chunked"
        )
        full_fft_backend_family = (
            "padded_exec_full_fft"
            if not bool(workload.exact_mode)
            else "safe_full_fft_chunked"
        )

        native = self._make_native_candidate(
            workload=workload,
            device_caps=device_caps,
            rule_set=rule_set,
            features=features,
            backend_family=native_backend_family,
            workload_mem_class=workload_mem_class,
            forced_chunk_size=forced_chunk,
        )
        if native is not None and native.batch_chunk_size < workload.batch_size:
            rows.append(
                GeneratedCandidate(
                    candidate=native,
                    source="emergency_chunking",
                    reason="forced_chunk_size_floor_native",
                )
            )

        if self.config.emit_safe_full_fft_chunked:
            chunked_full = self._make_full_fft_candidate(
                workload=workload,
                backend_family=full_fft_backend_family,
                chunk_size=forced_chunk,
            )
            if chunked_full.batch_chunk_size < workload.batch_size:
                rows.append(
                    GeneratedCandidate(
                        candidate=chunked_full,
                        source="emergency_chunking",
                        reason="forced_chunk_size_floor_full_fft",
                    )
                )

        return tuple(self._dedupe(rows))

    def _resolve_coarse_backends(
        self,
        workload: WorkloadSpec,
        spec: SpectralOpSpec,
        device_caps: DeviceCaps,
        rule_set: PlannerRuleSet | None,
        features: dict[str, Any],
    ) -> tuple[str, ...]:
        if not workload.exact_mode:
            return ("padded_exec_native_highk_library_skip", "padded_exec_full_fft")
        if rule_set is None:
            backends = ("full_fft", "native_highk_library_skip")
        else:
            backends = rule_set.candidate_backends(
                spec,
                metadata={"cin": int(workload.cin), "cout": int(workload.cout)},
                device_caps=device_caps,
            )
            if len(backends) > self.config.max_coarse_backends:
                backends = tuple(backends[: self.config.max_coarse_backends])
        if self._should_emit_cufft_fused_gather_mul_cuda_irfft2(workload, features):
            ordered = ["fft_fused_gather_mul_cuda_irfft2"]
            if self._should_emit_cufft_fused_gather_cuda_irfft2(workload, features):
                ordered.append("fft_fused_gather_cuda_irfft2")
            return tuple(
                ordered
                + [
                    name
                    for name in backends
                    if name not in {"fft_fused_gather_mul_cuda_irfft2", "fft_fused_gather_cuda_irfft2"}
                ]
            )[: self.config.max_coarse_backends]
        if self._should_emit_cufft_fused_gather_cuda_irfft2(workload, features):
            return tuple(
                ["fft_fused_gather_cuda_irfft2"]
                + [name for name in backends if name != "fft_fused_gather_cuda_irfft2"]
            )[: self.config.max_coarse_backends]
        if self._should_emit_experimental_separable_fft_library_skip(workload, features):
            return tuple(
                ["experimental_separable_fft_library_skip"]
                + [name for name in backends if name != "experimental_separable_fft_library_skip"]
            )[: self.config.max_coarse_backends]
        return tuple(backends)

    def _should_emit_experimental_separable_fft_library_skip(
        self,
        workload: WorkloadSpec,
        features: dict[str, Any],
    ) -> bool:
        if not bool(self.config.emit_experimental_separable_fft_library_skip):
            return False
        if not bool(workload.exact_mode):
            return False
        if str(workload.dtype).lower() not in {"fp32", "float32"}:
            return False
        if str(features.get("fft_class")) != "power2":
            return False
        # Evidence-backed gate from the 2026-06-03 high-FFT separable sweeps.
        # Keep the gate to measured channel sizes. A 2026-06-04 strict-fp32
        # clean-process recheck showed the bs4/fft1024/C128 square K16/K32
        # points are runnable and faster than native; the previous broad-sweep
        # OOM was a benchmark-process memory accumulation boundary, not an
        # invalid separable candidate boundary.
        if int(workload.padded_height) != int(workload.padded_width):
            return False
        fft = int(workload.padded_height)
        batch_size = int(workload.batch_size)
        cin = int(workload.cin)
        cout = int(workload.cout)
        if int(workload.modes_h) != int(workload.modes_w):
            return False
        modes = int(workload.modes_h)

        # 2026-06-04 focused low-FFT bs16 rectangular probe found that the
        # existing exact separable/pruned transform is only profitable for this
        # narrow fft256/K48 downprojection band. Do not generalize to fft128 or
        # K64: both were slower than native in the same A/B grid.
        if (
            fft == 256
            and batch_size == 16
            and cin == 128
            and cout in {32, 64}
            and modes == 48
        ):
            return True

        if fft < 512 or fft > 1024:
            return False
        if batch_size > 4:
            return False
        if cin not in {64, 128} or cout not in {32, 64, 128}:
            return False
        if modes < 8 or modes > 32:
            return False
        return True

    def _should_emit_cufft_fused_gather_mul_cuda_irfft2(
        self,
        workload: WorkloadSpec,
        features: dict[str, Any],
    ) -> bool:
        if not bool(self.config.emit_cufft_fused_gather_mul_cuda_irfft2):
            return False
        if not bool(workload.exact_mode):
            return False
        if str(workload.dtype).lower() not in {"fp32", "float32"}:
            return False
        if str(features.get("fft_class")) != "power2":
            return False
        max_fft = max(int(workload.padded_height), int(workload.padded_width))
        if max_fft < 128 or max_fft > 256:
            return False
        batch_size = int(workload.batch_size)
        if batch_size > 16:
            return False
        cin = int(workload.cin)
        cout = int(workload.cout)
        # The fused gather+mul kernel stages the input channel tile in shared
        # memory and is currently compiled for at most 128 input channels.
        if cin < 32 or cin > 128:
            return False
        modes_h = int(workload.modes_h)
        modes_w = int(workload.modes_w)
        measured_lowk_downproj = modes_h == modes_w and modes_h in {16, 32}
        measured_highk = modes_h >= 48 and modes_w >= 48
        if not measured_lowk_downproj and not measured_highk:
            return False

        # Original focused gate: low-FFT high-K contraction/downprojection.
        if cin > cout and cin >= 64 and cout <= 64:
            return True

        # The K16/K32 extension is broadly measured-safe for downprojection.
        # For fft128,K32, direct probes also support a narrow square/upproj
        # low-batch region; do not generalize this to bs16 or fft256.
        if max_fft == 128 and modes_h == 32 and modes_w == 32:
            if cin == cout and batch_size <= 4 and cin in {32, 64, 128}:
                return True
            if cin < cout and batch_size == 1:
                return True
            if cin < cout and batch_size == 4 and (cin, cout) in {(32, 64), (64, 128)}:
                return True

        # fft128,K16 has a different safe set: square low-batch rows win, but
        # most up-projection rows lose except bs1 widening to 128 channels.
        if max_fft == 128 and modes_h == 16 and modes_w == 16:
            if cin == cout and batch_size <= 4 and cin in {32, 64, 128}:
                return True
            if batch_size == 1 and (cin, cout) == (64, 128):
                return True

        # Narrow fft128 bs16 high-K cleanup for remaining small-channel
        # fallback rows. Keep C128-square K64 excluded because planner/CUDA
        # graph correctness outliers were observed there.
        if max_fft == 128 and batch_size == 16 and modes_h == modes_w and modes_h in {48, 64}:
            if cin == cout and cin in {32, 64}:
                return True
            if (cin, cout, modes_h) == (64, 128, 64):
                return True

        # Narrow fft256 square/upproj whitelist from the 2026-06-03 direct
        # probe. This deliberately excludes bs16 and C128-square K64, where
        # correctness/performance outliers were observed.
        if max_fft == 256 and modes_h == modes_w:
            modes = modes_h
            if cin == cout:
                if batch_size == 1:
                    if modes in {32, 48} and cin in {32, 64, 128}:
                        return True
                    if modes == 64 and cin in {32, 64}:
                        return True
                if batch_size == 4:
                    if (cin, modes) in {(32, 64), (64, 48), (64, 64), (128, 32), (128, 48)}:
                        return True
            if cin < cout:
                if batch_size == 1:
                    if (cin, cout, modes) in {
                        (32, 64, 48),
                        (32, 64, 64),
                        (32, 128, 64),
                        (64, 128, 48),
                        (64, 128, 64),
                    }:
                        return True
                if batch_size == 4 and (cin, cout, modes) == (64, 128, 64):
                    return True

        # Keep the remaining square/upproj cases on the K>=48 evidence-backed
        # gates below.
        if not measured_highk:
            return False

        # 2026-06-03 direct probes showed the same fused dataflow is also
        # useful for selected fft128 square/upproj cases. Keep fft256 excluded
        # here: square/upproj gains are narrower there and several points are
        # slower than native.
        if max_fft != 128:
            return False

        if cin == cout:
            if cin == 128:
                return modes_h < 64 and modes_w < 64
            if cin == 64 and (batch_size <= 4 or (modes_h >= 64 and modes_w >= 64)):
                return True
            if cin == 32 and batch_size <= 4:
                return True
            return False

        if cin < cout and batch_size <= 4:
            if cin == 64 and cout == 128:
                return True
            if cin == 32 and cout == 64:
                return True
            if cin == 32 and cout == 128:
                return (
                    batch_size == 1
                    or (modes_h >= 64 and modes_w >= 64)
                    or (batch_size == 4 and modes_h == 48 and modes_w == 48)
                )

        return False

    def _should_emit_cufft_fused_gather_cuda_irfft2(
        self,
        workload: WorkloadSpec,
        features: dict[str, Any],
    ) -> bool:
        if not bool(self.config.emit_cufft_fused_gather_cuda_irfft2):
            return False
        if not bool(workload.exact_mode):
            return False
        if str(workload.dtype).lower() not in {"fp32", "float32"}:
            return False
        if str(features.get("fft_class")) != "power2":
            return False
        max_fft = max(int(workload.padded_height), int(workload.padded_width))
        if max_fft < 128 or max_fft > 256:
            return False
        # A100 2026-06-03 focused measurements: this exact cuFFT-inverse
        # fused-gather path wins for bs1, bs4 at fft256, and bs>=16, while
        # bs4/fft128 should stay on native+bsmall.
        batch_size = int(workload.batch_size)
        if not (batch_size == 1 or (batch_size == 4 and max_fft >= 256) or batch_size >= 16):
            return False
        if int(workload.cin) <= int(workload.cout):
            return False
        if int(workload.cin) < 64 or int(workload.cout) > 64:
            return False
        if int(workload.modes_h) < 48 or int(workload.modes_w) < 48:
            return False
        return True

    def _generate_family_candidates(
        self,
        *,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        rule_set: PlannerRuleSet | None,
        backend_family: str,
        features: dict[str, Any],
        workload_mem_class: str,
    ) -> list[GeneratedCandidate]:
        rows: list[GeneratedCandidate] = []
        if backend_family == "padded_exec_full_fft":
            rows.append(
                GeneratedCandidate(
                    candidate=self._make_full_fft_candidate(workload, "padded_exec_full_fft"),
                    source="coarse_family",
                    reason="coarse_backend_padded_exec_full_fft",
                )
            )
            return rows

        if backend_family == "full_fft":
            rows.append(
                GeneratedCandidate(
                    candidate=self._make_full_fft_candidate(workload, "full_fft"),
                    source="coarse_family",
                    reason="coarse_backend_full_fft",
                )
            )
            chunk_size = self._default_chunk_size(workload, device_caps, workload_mem_class)
            if (
                self.config.emit_chunked_candidates
                and self.config.emit_safe_full_fft_chunked
                and chunk_size is not None
            ):
                for idx, candidate_chunk in enumerate(
                    self._chunk_ladder(workload, device_caps, workload_mem_class, chunk_size)
                ):
                    suffix = "" if idx == 0 else f"_ladder{idx}"
                    rows.append(
                        GeneratedCandidate(
                            candidate=self._make_full_fft_candidate(
                                workload,
                                "safe_full_fft_chunked",
                                chunk_size=candidate_chunk,
                            ),
                            source="coarse_family_chunked",
                            reason=f"coarse_backend_full_fft_chunked{suffix}",
                        )
                    )
            return rows

        if backend_family == "hybrid_fft_gather":
            rows.append(
                GeneratedCandidate(
                    candidate=self._make_hybrid_candidate(workload),
                    source="coarse_family",
                    reason="coarse_backend_hybrid_fft_gather",
                )
            )
            return rows

        if backend_family == "fft_fused_gather_cuda_irfft2":
            rows.append(
                GeneratedCandidate(
                    candidate=self._make_cufft_fused_gather_cuda_irfft2_candidate(workload),
                    source="coarse_family",
                    reason="coarse_backend_fft_fused_gather_cuda_irfft2",
                )
            )
            return rows

        if backend_family == "fft_fused_gather_mul_cuda_irfft2":
            rows.append(
                GeneratedCandidate(
                    candidate=self._make_cufft_fused_gather_mul_cuda_irfft2_candidate(workload),
                    source="coarse_family",
                    reason="coarse_backend_fft_fused_gather_mul_cuda_irfft2",
                )
            )
            return rows

        if backend_family == "experimental_separable_fft_library_skip":
            rows.append(
                GeneratedCandidate(
                    candidate=self._make_experimental_separable_fft_library_skip_candidate(workload),
                    source="coarse_family",
                    reason="coarse_backend_experimental_separable_fft_library_skip",
                )
            )
            return rows

        if backend_family == "padded_exec_native_highk_library_skip":
            native = self._make_native_candidate(
                workload=workload,
                device_caps=device_caps,
                rule_set=rule_set,
                features=features,
                backend_family="padded_exec_native_highk_library_skip",
                workload_mem_class=workload_mem_class,
            )
            if native is not None:
                rows.append(
                    GeneratedCandidate(
                        candidate=native,
                        source="coarse_family",
                        reason="coarse_backend_padded_exec_native_highk_library_skip",
                    )
                )

            chunk_size = self._default_chunk_size(workload, device_caps, workload_mem_class)
            if self.config.emit_chunked_candidates and chunk_size is not None:
                for idx, candidate_chunk in enumerate(
                    self._chunk_ladder(workload, device_caps, workload_mem_class, chunk_size)
                ):
                    native_chunked = self._make_native_candidate(
                        workload=workload,
                        device_caps=device_caps,
                        rule_set=rule_set,
                        features=features,
                        backend_family="padded_exec_native_highk_library_skip_chunked",
                        workload_mem_class=workload_mem_class,
                        forced_chunk_size=candidate_chunk,
                    )
                    if native_chunked is not None:
                        suffix = "" if idx == 0 else f"_ladder{idx}"
                        rows.append(
                            GeneratedCandidate(
                                candidate=native_chunked,
                                source="coarse_family_chunked",
                                reason=f"coarse_backend_padded_exec_native_highk_library_skip_chunked{suffix}",
                            )
                        )
            return rows[: self.config.max_candidates_per_family]

        if backend_family == "native_highk_library_skip":
            native = self._make_native_candidate(
                workload=workload,
                device_caps=device_caps,
                rule_set=rule_set,
                features=features,
                backend_family="native_highk_library_skip",
                workload_mem_class=workload_mem_class,
            )
            if native is not None:
                rows.append(
                    GeneratedCandidate(
                        candidate=native,
                        source="coarse_family",
                        reason="coarse_backend_native_highk_library_skip",
                    )
                )

            chunk_size = self._default_chunk_size(workload, device_caps, workload_mem_class)
            if self.config.emit_chunked_candidates and chunk_size is not None:
                for idx, candidate_chunk in enumerate(
                    self._chunk_ladder(workload, device_caps, workload_mem_class, chunk_size)
                ):
                    native_chunked = self._make_native_candidate(
                        workload=workload,
                        device_caps=device_caps,
                        rule_set=rule_set,
                        features=features,
                        backend_family="native_highk_library_skip_chunked",
                        workload_mem_class=workload_mem_class,
                        forced_chunk_size=candidate_chunk,
                    )
                    if native_chunked is not None:
                        suffix = "" if idx == 0 else f"_ladder{idx}"
                        rows.append(
                            GeneratedCandidate(
                                candidate=native_chunked,
                                source="coarse_family_chunked",
                                reason=f"coarse_backend_native_highk_library_skip_chunked{suffix}",
                            )
                        )
            return rows[: self.config.max_candidates_per_family]

        return rows

    def _make_full_fft_candidate(
        self,
        workload: WorkloadSpec,
        backend_family: str,
        chunk_size: int | None = None,
    ) -> PlanCandidate:
        effective_chunk = 0
        if chunk_size is not None and int(chunk_size) < int(workload.batch_size):
            effective_chunk = int(chunk_size)
        return PlanCandidate(
            backend_family=backend_family,
            frontend_impl="torch_fft",
            gather_impl="library_full",
            spectral_mul_impl="complex_weight_mul",
            spectral_layout="full_spectrum",
            scatter_impl="library_full",
            inverse_backend="cufft_c2r",
            highk_irfft_variant="auto",
            skip_conv_impl="functional",
            tail_epilogue_impl="flat",
            batch_chunk_size=effective_chunk,
            workspace_policy="default",
            retention_policy="materialize_all_safe" if effective_chunk == 0 else "chunk_safe_min_resident",
            exact_mode=bool(workload.exact_mode),
            notes="full_fft_default",
        )

    def _make_hybrid_candidate(self, workload: WorkloadSpec) -> PlanCandidate:
        return PlanCandidate(
            backend_family="hybrid_fft_gather",
            frontend_impl="torch_fft",
            gather_impl="generic",
            spectral_mul_impl="bmm_complex",
            spectral_layout="bmm_batched",
            scatter_impl="memset_scatter",
            inverse_backend="cufft_c2r",
            highk_irfft_variant="auto",
            skip_conv_impl="functional",
            tail_epilogue_impl="flat",
            batch_chunk_size=0,
            workspace_policy="default",
            retention_policy="materialize_all_safe",
            exact_mode=bool(workload.exact_mode),
            notes="hybrid_fft_gather_default",
        )

    def _make_cufft_fused_gather_cuda_irfft2_candidate(self, workload: WorkloadSpec) -> PlanCandidate:
        return PlanCandidate(
            backend_family="fft_fused_gather_cuda_irfft2",
            frontend_impl="cufft_fused_gather",
            gather_impl="direct_bmm_layout",
            spectral_mul_impl="bmm_complex",
            spectral_layout="bmm_batched",
            scatter_impl="cufft_irfft2",
            inverse_backend="cuda_irfft2",
            highk_irfft_variant="auto",
            skip_conv_impl="functional",
            tail_epilogue_impl="flat",
            batch_chunk_size=0,
            workspace_policy="default",
            retention_policy="materialize_all_safe",
            exact_mode=bool(workload.exact_mode),
            notes="fft_fused_gather_cuda_irfft2_lowfft_highk_downproj",
        )

    def _make_cufft_fused_gather_mul_cuda_irfft2_candidate(self, workload: WorkloadSpec) -> PlanCandidate:
        return PlanCandidate(
            backend_family="fft_fused_gather_mul_cuda_irfft2",
            frontend_impl="cufft_fused_gather_mul",
            gather_impl="direct_bmm_layout_fused_mul",
            spectral_mul_impl="fused_gather_mul",
            spectral_layout="bmm_batched",
            scatter_impl="cufft_irfft2",
            inverse_backend="cuda_irfft2",
            highk_irfft_variant="auto",
            skip_conv_impl="functional",
            tail_epilogue_impl="flat",
            batch_chunk_size=0,
            workspace_policy="default",
            retention_policy="materialize_all_safe",
            exact_mode=bool(workload.exact_mode),
            notes="fft_fused_gather_mul_cuda_irfft2_lowfft_highk_downproj",
        )

    def _make_experimental_separable_fft_library_skip_candidate(self, workload: WorkloadSpec) -> PlanCandidate:
        return PlanCandidate(
            backend_family="experimental_separable_fft_library_skip",
            frontend_impl="separable_pruned_fft",
            gather_impl="separable_width_r2c_pruned_height_c2c",
            spectral_mul_impl="gemm",
            spectral_layout="bmm_batched",
            scatter_impl="separable_pruned_height_width_c2r",
            inverse_backend="separable_fft_fused_tail",
            highk_irfft_variant="auto",
            skip_conv_impl="auto",
            tail_epilogue_impl="flat",
            batch_chunk_size=0,
            workspace_policy="default",
            retention_policy="materialize_all_safe",
            exact_mode=bool(workload.exact_mode),
            notes="experimental_separable_fft_library_skip_gate",
        )

    def _make_native_candidate(
        self,
        *,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        rule_set: PlannerRuleSet | None,
        features: dict[str, Any],
        backend_family: str,
        workload_mem_class: str,
        forced_chunk_size: int | None = None,
    ) -> PlanCandidate | None:
        native_rules = {} if rule_set is None else dict(rule_set.payload.get("native_internal_rules", {}))
        gather_impl = self._resolve_rule_value(
            native_rules.get("gather_impl", []),
            features,
            default="tiled32x8" if int(workload.max_channels) >= 32 else "generic",
        )
        scatter_impl = self._resolve_rule_value(
            native_rules.get("scatter_impl", []),
            features,
            default="memset_scatter",
        )
        inverse_backend = self._resolve_rule_value(
            native_rules.get("inverse_backend", []),
            features,
            default="cufft_c2r",
        )

        skip_allowed = tuple(native_rules.get("skip_conv_impl_allowed", ["functional"]))
        tail_allowed = tuple(native_rules.get("tail_impl_allowed", ["flat"]))
        skip_conv_impl = self._default_skip_conv_impl(workload, device_caps, skip_allowed)
        tail_epilogue_impl = self._default_tail_impl(tail_allowed)

        batch_chunk_size = 0
        if backend_family.endswith("_chunked"):
            resolved = forced_chunk_size
            if resolved is None:
                resolved = self._default_chunk_size(workload, device_caps, workload_mem_class)
            if resolved is None or int(resolved) >= int(workload.batch_size):
                return None
            batch_chunk_size = int(resolved)

        workspace_policy = "skip_reuse" if skip_conv_impl == "cudnn_out_fused_bias" else "default"
        retention_policy = "retain_skip_workspace" if skip_conv_impl == "cudnn_out_fused_bias" else "materialize_all_safe"
        if backend_family.endswith("_chunked"):
            retention_policy = "chunk_safe_min_resident"

        return PlanCandidate(
            backend_family=backend_family,
            frontend_impl="library_fft",
            gather_impl=gather_impl,
            spectral_mul_impl="bmm_complex",
            spectral_layout="bmm_batched",
            scatter_impl=scatter_impl,
            inverse_backend=inverse_backend,
            highk_irfft_variant="auto",
            skip_conv_impl=skip_conv_impl,
            tail_epilogue_impl=tail_epilogue_impl,
            batch_chunk_size=batch_chunk_size,
            workspace_policy=workspace_policy,
            retention_policy=retention_policy,
            exact_mode=bool(workload.exact_mode),
            notes="native_default",
        )

    def _candidate_from_narrow_template(
        self,
        workload: WorkloadSpec,
        template: Any,
    ) -> PlanCandidate:
        workspace_policy = "skip_reuse" if template.skip_conv_impl == "cudnn_out_fused_bias" else "default"
        retention_policy = "retain_skip_workspace" if template.skip_conv_impl == "cudnn_out_fused_bias" else "materialize_all_safe"
        return PlanCandidate(
            backend_family=str(template.backend),
            frontend_impl="library_fft",
            gather_impl=str(template.gather_impl),
            spectral_mul_impl="bmm_complex",
            spectral_layout="bmm_batched",
            scatter_impl=str(template.scatter_impl),
            inverse_backend=str(template.inverse_backend),
            highk_irfft_variant="auto",
            skip_conv_impl=str(template.skip_conv_impl),
            tail_epilogue_impl=str(template.tail_epilogue_impl),
            batch_chunk_size=0,
            workspace_policy=workspace_policy,
            retention_policy=retention_policy,
            exact_mode=bool(workload.exact_mode),
            notes=str(getattr(template, "name", "narrow_template")),
        )

    def _default_chunk_size(
        self,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        workload_mem_class: str,
    ) -> int | None:
        if int(workload.batch_size) <= 1:
            return None

        max_fft = max(int(workload.padded_height), int(workload.padded_width))
        mode_ratio = float(workload.mode_ratio)
        max_channels = int(workload.max_channels)
        batch_size = int(workload.batch_size)

        device_scope = device_caps.scope_class()
        if self._is_ada4090_heavy_chunk_zone(workload, device_caps):
            return max(1, min(batch_size - 1, int(math.ceil(float(batch_size) / 4.0))))

        if device_scope == "rtx2080ti":
            if self._is_rtx2080ti_extreme_chunk_zone(workload):
                return 1
            if self._is_rtx2080ti_heavy_chunk_zone(
                workload,
                device_caps=device_caps,
                workload_mem_class=workload_mem_class,
            ):
                target_chunks = 4 if batch_size >= 16 else 2
                chunk_size = int(math.ceil(float(batch_size) / float(target_chunks)))
                chunk_size = max(1, min(int(workload.batch_size), int(chunk_size)))
                return None if chunk_size >= int(workload.batch_size) else chunk_size
            if self._is_rtx2080ti_chunk_avoid_zone(
                workload,
                device_caps=device_caps,
                workload_mem_class=workload_mem_class,
            ):
                return None

        if device_scope == "a100":
            if batch_size <= 4 and workload_mem_class not in {"high", "oom_risk"}:
                return None

        if device_scope == "rtx4090":
            if batch_size == 4 and max_fft >= 256 and max_channels >= 64 and mode_ratio <= (3.0 / 16.0):
                return 1
            if batch_size >= 16 and max_fft >= 256 and max_channels >= 64 and mode_ratio <= (1.0 / 8.0):
                return max(1, int(math.ceil(float(batch_size) / 3.0)))

        pressure = 0
        if workload_mem_class == "oom_risk":
            pressure += 3
        elif workload_mem_class == "high":
            pressure += 2
        elif workload_mem_class == "medium":
            pressure += 1

        device_mem_class = device_caps.memory_budget_class()
        if device_mem_class == "small":
            pressure += 3
        elif device_mem_class == "medium":
            pressure += 2
        elif device_mem_class == "large":
            pressure += 1

        if int(workload.max_channels) >= 128:
            pressure += 1
        if max(int(workload.padded_height), int(workload.padded_width)) >= 768:
            pressure += 1

        if pressure <= 2:
            return None

        target_chunks = 2 if pressure <= 4 else 4
        chunk_size = int(math.ceil(float(workload.batch_size) / float(target_chunks)))
        chunk_size = max(1, min(int(workload.batch_size), int(chunk_size)))
        if chunk_size >= int(workload.batch_size):
            return None
        return chunk_size

    def _chunk_ladder(
        self,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        workload_mem_class: str,
        base_chunk_size: int,
    ) -> list[int]:
        ladder = [int(base_chunk_size)]
        if not self.config.native_chunk_ladder_enabled:
            return ladder
        if self._is_ada4090_heavy_chunk_zone(workload, device_caps):
            current = int(base_chunk_size)
            while current > 2:
                next_chunk = current - 1
                if next_chunk <= 0 or next_chunk >= int(workload.batch_size):
                    break
                if next_chunk in ladder:
                    break
                ladder.append(next_chunk)
                current = next_chunk
            return ladder
        if str(device_caps.device_family) == "turing_2080ti":
            if self._is_rtx2080ti_extreme_chunk_zone(workload):
                current = int(base_chunk_size)
                while current > 1:
                    next_chunk = current - 1
                    if next_chunk <= 0 or next_chunk >= int(workload.batch_size):
                        break
                    if next_chunk in ladder:
                        break
                    ladder.append(next_chunk)
                    current = next_chunk
                return ladder
            if not self._is_rtx2080ti_heavy_chunk_zone(
                workload,
                device_caps=device_caps,
                workload_mem_class=workload_mem_class,
            ):
                return ladder
        if workload_mem_class not in {"high", "oom_risk"} and int(workload.max_channels) < 128:
            return ladder
        current = int(base_chunk_size)
        while len(ladder) <= int(self.config.native_chunk_ladder_max_extra):
            next_chunk = max(1, int(math.ceil(float(current) * 0.75)))
            if next_chunk >= current:
                next_chunk = current - 1
            if next_chunk <= 0 or next_chunk >= int(workload.batch_size):
                break
            if next_chunk in ladder:
                break
            ladder.append(next_chunk)
            current = next_chunk
        return ladder

    def _is_ada4090_heavy_chunk_zone(
        self,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
    ) -> bool:
        return (
            str(device_caps.device_family) == "ada_4090"
            and int(workload.batch_size) >= 16
            and max(int(workload.padded_height), int(workload.padded_width)) >= 640
            and int(workload.max_channels) >= 128
        )

    def _is_rtx2080ti_chunk_avoid_zone(
        self,
        workload: WorkloadSpec,
        *,
        device_caps: DeviceCaps,
        workload_mem_class: str,
    ) -> bool:
        if str(device_caps.device_family) != "turing_2080ti":
            return False
        if str(workload_mem_class) == "oom_risk":
            return False

        batch_size = int(workload.batch_size)
        max_channels = int(workload.max_channels)
        max_fft = max(int(workload.padded_height), int(workload.padded_width))
        min_fft = min(int(workload.padded_height), int(workload.padded_width))

        # 2080Ti zero-shot data shows chunking is usually harmful on the
        # successfully runnable small/prime regions and on moderate bs16 C64
        # 320x* exact points. Keep those zones unchunked unless the memory
        # budget explicitly flags them as oom-risk.
        if batch_size <= 4 and max_channels <= 128:
            return True
        if max_fft <= 256:
            return True
        if batch_size >= 8 and max_channels <= 64 and min_fft <= 320 and max_fft <= 640:
            return True
        if batch_size >= 8 and max_channels <= 128 and max_fft <= 320:
            return True
        return False

    def _is_rtx2080ti_extreme_chunk_zone(
        self,
        workload: WorkloadSpec,
    ) -> bool:
        if int(workload.batch_size) < 16:
            return False
        cin = int(workload.cin)
        cout = int(workload.cout)
        max_channels = int(workload.max_channels)
        max_fft = max(int(workload.padded_height), int(workload.padded_width))
        min_fft = min(int(workload.padded_height), int(workload.padded_width))
        if max_channels < 128 or max_fft < 640:
            return False
        return min_fft >= 640 or (cin == cout and float(workload.mode_ratio) > (1.0 / 8.0))

    def _is_rtx2080ti_heavy_chunk_zone(
        self,
        workload: WorkloadSpec,
        *,
        device_caps: DeviceCaps,
        workload_mem_class: str,
    ) -> bool:
        if str(device_caps.device_family) != "turing_2080ti":
            return False

        batch_size = int(workload.batch_size)
        max_channels = int(workload.max_channels)
        max_fft = max(int(workload.padded_height), int(workload.padded_width))
        min_fft = min(int(workload.padded_height), int(workload.padded_width))
        mem_class = str(workload_mem_class)

        if mem_class == "oom_risk":
            return (
                (batch_size >= 4 and max_fft >= 640 and max_channels >= 64)
                or (batch_size >= 8 and max_fft >= 320 and max_channels >= 128)
            )

        if mem_class != "high":
            return False

        return (
            (batch_size >= 16 and min_fft >= 640 and max_channels >= 64)
            or (batch_size >= 8 and max_fft >= 640 and max_channels >= 128)
        )

    def _default_skip_conv_impl(
        self,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        allowed: tuple[str, ...],
    ) -> str:
        allowed_set = set(allowed)
        if "functional" not in allowed_set and allowed:
            return allowed[0]
        if (
            self.config.prefer_cudnn_skip_if_available
            and device_caps.supports_cudnn_fused_bias_tail
            and "cudnn_out_fused_bias" in allowed_set
            and (
                int(workload.cout) <= 32
                or int(workload.cout) == 64
                or int(workload.cout) >= 128
                or workload.channel_class == "rect_channels"
            )
        ):
            return "cudnn_out_fused_bias"
        return "functional"

    def _default_tail_impl(self, allowed: tuple[str, ...]) -> str:
        if "flat" in set(allowed):
            return "flat"
        return allowed[0] if allowed else "flat"

    def _resolve_rule_value(
        self,
        entries: list[dict[str, Any]],
        features: dict[str, Any],
        *,
        default: str,
    ) -> str:
        fallback = default
        for entry in entries:
            if "default" in entry:
                fallback = str(entry["default"])
                continue
            if bool(entry.get("else", False)):
                fallback = str(entry.get("set", fallback))
                continue
            cond = dict(entry.get("if", {}))
            if _condition_matches(features, cond):
                return str(entry.get("set", fallback))
        return fallback

    def _planner_features(
        self,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        workload_mem_class: str,
    ) -> dict[str, Any]:
        fft_power2 = _is_power_of_two(int(workload.padded_height)) and _is_power_of_two(int(workload.padded_width))
        irregular_padded_fft = not fft_power2
        work = int(workload.batch_size) * int(workload.max_channels)
        device_scope_class = "other"
        device_scope_class = str(device_caps.scope_class())
        return {
            "batch_size": int(workload.batch_size),
            "cin": int(workload.cin),
            "cout": int(workload.cout),
            "max_channels": int(workload.max_channels),
            "padded_height": int(workload.padded_height),
            "padded_width": int(workload.padded_width),
            "height": int(workload.height),
            "width": int(workload.width),
            "modes_h": int(workload.modes_h),
            "modes_w": int(workload.modes_w),
            "fft_min": min(int(workload.padded_height), int(workload.padded_width)),
            "mode_ratio_class": workload.mode_ratio_class,
            "fft_class": "power2" if fft_power2 else "fft_friendly_composite",
            "shape_class": workload.shape_class,
            "channel_class": workload.channel_class,
            "channel_direction": workload.channel_direction,
            "work": work,
            "memory_budget_class": str(workload_mem_class),
            "device_name": str(device_caps.device_name),
            "device_family": str(device_caps.device_family),
            "device_scope_class": device_scope_class,
            "device_coarse_class": str(device_caps.coarse_device_class()),
            "device_memory_budget_class": device_caps.memory_budget_class(),
            "supports_tf32": bool(device_caps.supports_tf32),
            "irregular_padded_fft": bool(irregular_padded_fft),
        }

    def _dedupe(self, rows: list[GeneratedCandidate]) -> list[GeneratedCandidate]:
        seen: set[tuple[Any, ...]] = set()
        deduped: list[GeneratedCandidate] = []
        for row in rows:
            key = row.candidate.key_parts()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(row)
        return deduped
