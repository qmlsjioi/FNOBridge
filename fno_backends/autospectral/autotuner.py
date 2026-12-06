from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Callable, Protocol

from .plan_types import PlanCandidate
from .planner import PlannerResult
from .template_autotuner import FamilyLocalTemplateAutoTuner, TemplateAutoTuneConfig, TemplateAutoTuneDecision
from .wisdom_cache import (
    WisdomCache,
    WisdomMeasurement,
    WisdomEntry,
    make_wisdom_entry_from_planner_result,
    make_wisdom_key,
)


class ProbeRunner(Protocol):
    def __call__(self, planner_result: PlannerResult, candidate: PlanCandidate) -> float:
        ...


def planner_estimate_probe(planner_result: PlannerResult, candidate: PlanCandidate) -> float:
    for row in planner_result.evaluated_candidates:
        if row.candidate == candidate:
            return float(row.estimate.estimated_latency_score)
    raise KeyError("Candidate not found in planner_result.evaluated_candidates")


@dataclass(frozen=True)
class AutoTuneConfig:
    max_probe_candidates: int = 4
    force_probe_without_wisdom: bool = False
    reuse_fresh_wisdom: bool = True
    seed_planner_default_on_skip: bool = True
    wisdom_max_age_seconds: float | None = None
    invalidate_on_operator_mismatch: bool = True
    invalidate_on_rule_set_mismatch: bool = True
    enable_family_local_tuning: bool = False
    max_family_local_probe_candidates: int = 4


@dataclass(frozen=True)
class AutoTuneDecision:
    mode: str
    selected_candidate: PlanCandidate
    planner_default_candidate: PlanCandidate
    measurements: tuple[WisdomMeasurement, ...]
    cache_key: str
    autotune_attempted: bool
    wisdom_hit: bool
    notes: tuple[str, ...] = ()


@dataclass
class AutoSpectralAutoTuner:
    config: AutoTuneConfig = field(default_factory=AutoTuneConfig)

    def __post_init__(self) -> None:
        self.family_local_tuner = FamilyLocalTemplateAutoTuner(
            config=TemplateAutoTuneConfig(
                max_template_probe_candidates=int(self.config.max_family_local_probe_candidates),
                enable_family_local_tuning=bool(self.config.enable_family_local_tuning),
            )
        )

    def _is_entry_fresh(
        self,
        entry: WisdomEntry,
        *,
        operator_version: str,
        planner_rule_set_name: str | None,
    ) -> tuple[bool, str | None]:
        if entry.stale:
            return False, "stale_marked"
        if self.config.invalidate_on_operator_mismatch and str(entry.operator_version) != str(operator_version):
            return False, "operator_version_mismatch"
        cached_rule = None if entry.planner_rule_set_name is None else str(entry.planner_rule_set_name)
        current_rule = None if planner_rule_set_name is None else str(planner_rule_set_name)
        if self.config.invalidate_on_rule_set_mismatch and cached_rule != current_rule:
            return False, "planner_rule_set_mismatch"
        max_age = self.config.wisdom_max_age_seconds
        if max_age is not None:
            updated_at = max(0.0, float(entry.updated_at_unix))
            if updated_at > 0.0 and time.time() - updated_at > float(max_age):
                return False, "wisdom_ttl_expired"
        return True, None

    def choose(
        self,
        *,
        planner_result: PlannerResult,
        operator_version: str,
        wisdom_cache: WisdomCache | None,
        probe_runner: ProbeRunner | None = None,
    ) -> AutoTuneDecision:
        cache_key = make_wisdom_key(
            workload=planner_result.workload,
            device_caps=planner_result.device_caps,
            operator_version=operator_version,
            planner_rule_set_name=planner_result.rule_set_name,
        )
        planner_default = planner_result.selected.candidate
        notes: list[str] = []

        if wisdom_cache is not None and self.config.reuse_fresh_wisdom:
            entry = wisdom_cache.get(cache_key)
            if entry is not None:
                fresh, stale_reason = self._is_entry_fresh(
                    entry,
                    operator_version=operator_version,
                    planner_rule_set_name=planner_result.rule_set_name,
                )
                if fresh:
                    wisdom_cache.mark_hit(cache_key)
                    return AutoTuneDecision(
                        mode="wisdom_hit",
                        selected_candidate=entry.selected_candidate,
                        planner_default_candidate=planner_default,
                        measurements=tuple(entry.measurements),
                        cache_key=cache_key,
                        autotune_attempted=False,
                        wisdom_hit=True,
                        notes=("reused_cached_winner",),
                    )
                wisdom_cache.invalidate(cache_key, reason=stale_reason or "stale")
                notes.append(f"invalidated_cached_wisdom:{stale_reason or 'stale'}")

        shortlist = tuple(planner_result.tuner_candidates[: self.config.max_probe_candidates])
        should_probe = bool(
            shortlist
            and (
                self.config.force_probe_without_wisdom
                or bool(planner_result.autotune_required)
            )
        )

        if not should_probe:
            if wisdom_cache is not None and self.config.seed_planner_default_on_skip:
                seeded = make_wisdom_entry_from_planner_result(
                    planner_result=planner_result,
                    operator_version=operator_version,
                    selected_candidate=planner_default,
                    measurements=[
                        WisdomMeasurement(
                            candidate=planner_default,
                            measured_latency_ms=float(planner_result.selected.estimated_latency_ms or 0.0),
                            source="planner_estimate_seed",
                            notes="seeded_without_probe",
                        )
                    ],
                    metadata={"seeded_without_probe": True},
                )
                wisdom_cache.put(seeded)
                notes.append("seeded_planner_default")
            return AutoTuneDecision(
                mode="planner_default",
                selected_candidate=planner_default,
                planner_default_candidate=planner_default,
                measurements=(),
                cache_key=cache_key,
                autotune_attempted=False,
                wisdom_hit=False,
                notes=tuple(notes),
            )

        runner = probe_runner or planner_estimate_probe
        measured: list[WisdomMeasurement] = []
        for candidate in shortlist:
            if self._crosses_chunk_regime_boundary(
                planner_candidate=planner_default,
                tuned_candidate=candidate,
            ):
                measured.append(
                    WisdomMeasurement(
                        candidate=candidate,
                        measured_latency_ms=float("inf"),
                        source="planner_regime_filter",
                        notes="cross_chunk_regime_disallowed",
                        metadata={"regime_filtered": True},
                    )
                )
                continue
            try:
                latency = float(runner(planner_result, candidate))
                measured.append(
                    WisdomMeasurement(
                        candidate=candidate,
                        measured_latency_ms=latency,
                        source="planner_estimate_probe" if probe_runner is None else "runtime_probe",
                    )
                )
            except Exception as exc:
                measured.append(
                    WisdomMeasurement(
                        candidate=candidate,
                        measured_latency_ms=float("inf"),
                        source="runtime_probe_failed" if probe_runner is not None else "planner_estimate_failed",
                        notes=str(exc),
                        metadata={"probe_failed": True},
                    )
                )

        successful = [row for row in measured if math.isfinite(float(row.measured_latency_ms))]
        if not successful:
            if wisdom_cache is not None and self.config.seed_planner_default_on_skip:
                seeded = make_wisdom_entry_from_planner_result(
                    planner_result=planner_result,
                    operator_version=operator_version,
                    selected_candidate=planner_default,
                    measurements=measured,
                    metadata={"all_probes_failed": True},
                )
                wisdom_cache.put(seeded)
            return AutoTuneDecision(
                mode="planner_default_probe_failed",
                selected_candidate=planner_default,
                planner_default_candidate=planner_default,
                measurements=tuple(measured),
                cache_key=cache_key,
                autotune_attempted=True,
                wisdom_hit=False,
                notes=("all_probe_candidates_failed",),
            )

        best = min(successful, key=lambda row: float(row.measured_latency_ms))
        if wisdom_cache is not None:
            entry = make_wisdom_entry_from_planner_result(
                planner_result=planner_result,
                operator_version=operator_version,
                selected_candidate=best.candidate,
                measurements=measured,
                metadata={"autotuned": True},
            )
            wisdom_cache.put(entry)

        return AutoTuneDecision(
            mode="autotuned",
            selected_candidate=best.candidate,
            planner_default_candidate=planner_default,
            measurements=tuple(measured),
            cache_key=cache_key,
            autotune_attempted=True,
            wisdom_hit=False,
            notes=("shortlist_probed",),
        )

    @staticmethod
    def _crosses_chunk_regime_boundary(
        *,
        planner_candidate: PlanCandidate,
        tuned_candidate: PlanCandidate,
    ) -> bool:
        planner_chunked = int(getattr(planner_candidate, "batch_chunk_size", 0) or 0) > 0
        tuned_chunked = int(getattr(tuned_candidate, "batch_chunk_size", 0) or 0) > 0
        return planner_chunked != tuned_chunked

    def choose_family_local(
        self,
        *,
        planner_result: PlannerResult,
        planner_decision: AutoTuneDecision,
        operator_version: str,
        wisdom_cache: WisdomCache | None,
        probe_runner,
    ) -> TemplateAutoTuneDecision:
        return self.family_local_tuner.choose(
            planner_result=planner_result,
            planner_decision=planner_decision,
            operator_version=operator_version,
            wisdom_cache=wisdom_cache,
            probe_runner=probe_runner,
        )

    @staticmethod
    def demote_cached_candidate(
        *,
        cache: WisdomCache,
        key: str,
        notes: str = "",
    ) -> WisdomEntry | None:
        entry = cache.get(key)
        if entry is None:
            return None
        cache.mark_failure(key, notes=notes)
        entry.stale = True
        return entry
