from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

from .plan_types import PlanCandidate
from .planner import PlannerResult
from .template_cost_model import FamilyLocalTemplateCostModel, TemplateCostEstimate, TemplateCostModelConfig
from .template_knob_space import TemplateVariant, TemplateVariantExpansion, expand_family_local_variants, supports_family_local_tuning
from .wisdom_cache import WisdomCache, WisdomMeasurement, make_wisdom_entry_from_planner_result, make_wisdom_key


class FamilyLocalProbeRunner(Protocol):
    def __call__(self, planner_result: PlannerResult, candidate: PlanCandidate) -> float:
        ...


class PlannerLevelDecision(Protocol):
    @property
    def selected_candidate(self) -> PlanCandidate:
        ...


@dataclass(frozen=True)
class TemplateAutoTuneConfig:
    max_template_probe_candidates: int = 4
    enable_family_local_tuning: bool = True
    near_best_relative_tolerance: float = 0.02


@dataclass(frozen=True)
class TemplateAutoTuneDecision:
    enabled: bool
    family_name: str | None
    expansion: TemplateVariantExpansion | None
    ranked_estimates: tuple[TemplateCostEstimate, ...]
    selected_candidate: PlanCandidate | None
    measurements: tuple[WisdomMeasurement, ...]
    cache_key: str | None
    mode: str
    notes: tuple[str, ...] = ()


@dataclass
class FamilyLocalTemplateAutoTuner:
    config: TemplateAutoTuneConfig = field(default_factory=TemplateAutoTuneConfig)
    cost_model: FamilyLocalTemplateCostModel = field(default_factory=FamilyLocalTemplateCostModel)

    def choose(
        self,
        *,
        planner_result: PlannerResult,
        planner_decision: PlannerLevelDecision,
        operator_version: str,
        wisdom_cache: WisdomCache | None,
        probe_runner: FamilyLocalProbeRunner | None = None,
    ) -> TemplateAutoTuneDecision:
        selected_candidate = planner_decision.selected_candidate
        planner_default_candidate = planner_result.selected.candidate
        selected_tunable = supports_family_local_tuning(selected_candidate)
        planner_default_tunable = supports_family_local_tuning(planner_default_candidate)
        if not self.config.enable_family_local_tuning or (not selected_tunable and not planner_default_tunable):
            return TemplateAutoTuneDecision(
                enabled=False,
                family_name=str(selected_candidate.backend_family),
                expansion=None,
                ranked_estimates=(),
                selected_candidate=None,
                measurements=(),
                cache_key=None,
                mode="disabled",
                notes=("family_local_not_applicable",),
            )

        primary = self._choose_for_candidate(
            planner_result=planner_result,
            planner_candidate=selected_candidate,
            operator_version=f"{operator_version}__selected_family",
            wisdom_cache=wisdom_cache,
            probe_runner=probe_runner,
        )
        decisions: list[tuple[str, TemplateAutoTuneDecision]] = [("selected_family", primary)]

        if (
            planner_default_tunable
            and planner_default_candidate.key_parts() != selected_candidate.key_parts()
        ):
            rescue = self._choose_for_candidate(
                planner_result=planner_result,
                planner_candidate=planner_default_candidate,
                operator_version=f"{operator_version}__planner_default_family",
                wisdom_cache=wisdom_cache,
                probe_runner=probe_runner,
            )
            decisions.append(("planner_default_family", rescue))

        baseline_latency = self._planner_selected_latency(planner_decision)
        best_label: str | None = None
        best_decision: TemplateAutoTuneDecision | None = None
        best_latency = float("inf")
        for label, decision in decisions:
            latency = self._selected_latency(decision)
            if latency < best_latency:
                best_latency = latency
                best_label = label
                best_decision = decision

        merged_measurements: list[WisdomMeasurement] = []
        for _, decision in decisions:
            merged_measurements.extend(decision.measurements)

        if best_decision is None or not math.isfinite(best_latency):
            return TemplateAutoTuneDecision(
                enabled=True,
                family_name=str(selected_candidate.backend_family),
                expansion=primary.expansion,
                ranked_estimates=primary.ranked_estimates,
                selected_candidate=None,
                measurements=tuple(merged_measurements),
                cache_key=primary.cache_key,
                mode="all_family_local_probes_failed",
                notes=primary.notes + (("planner_default_family_rescue_considered",) if len(decisions) > 1 else ()),
            )

        if baseline_latency is not None and math.isfinite(baseline_latency) and best_latency >= baseline_latency:
            notes = list(best_decision.notes)
            notes.append("family_local_not_faster_than_planner_level")
            if best_label == "planner_default_family":
                notes.append("planner_default_family_rescue_no_gain")
            return TemplateAutoTuneDecision(
                enabled=True,
                family_name=best_decision.family_name,
                expansion=best_decision.expansion,
                ranked_estimates=best_decision.ranked_estimates,
                selected_candidate=None,
                measurements=tuple(merged_measurements),
                cache_key=best_decision.cache_key,
                mode="family_local_no_gain",
                notes=tuple(notes),
            )

        if best_label == "planner_default_family":
            return TemplateAutoTuneDecision(
                enabled=True,
                family_name=best_decision.family_name,
                expansion=best_decision.expansion,
                ranked_estimates=best_decision.ranked_estimates,
                selected_candidate=best_decision.selected_candidate,
                measurements=tuple(merged_measurements),
                cache_key=best_decision.cache_key,
                mode="planner_default_family_rescue",
                notes=best_decision.notes + ("planner_default_family_rescue_won",),
            )

        return TemplateAutoTuneDecision(
            enabled=best_decision.enabled,
            family_name=best_decision.family_name,
            expansion=best_decision.expansion,
            ranked_estimates=best_decision.ranked_estimates,
            selected_candidate=best_decision.selected_candidate,
            measurements=tuple(merged_measurements),
            cache_key=best_decision.cache_key,
            mode=best_decision.mode,
            notes=best_decision.notes,
        )

    def _choose_for_candidate(
        self,
        *,
        planner_result: PlannerResult,
        planner_candidate: PlanCandidate,
        operator_version: str,
        wisdom_cache: WisdomCache | None,
        probe_runner: FamilyLocalProbeRunner | None,
    ) -> TemplateAutoTuneDecision:
        family_name = str(planner_candidate.backend_family)
        if not supports_family_local_tuning(planner_candidate):
            return TemplateAutoTuneDecision(
                enabled=False,
                family_name=family_name,
                expansion=None,
                ranked_estimates=(),
                selected_candidate=None,
                measurements=(),
                cache_key=None,
                mode="disabled",
                notes=("family_local_not_applicable",),
            )

        expansion = expand_family_local_variants(
            planner_candidate,
            workload=planner_result.workload,
            device_caps=planner_result.device_caps,
        )
        ranked = self.cost_model.evaluate(
            workload=planner_result.workload,
            device_caps=planner_result.device_caps,
            variants=expansion.variants,
        )
        shortlist = self._build_probe_shortlist(
            ranked=ranked,
            workload=planner_result.workload,
        )
        if not shortlist:
            return TemplateAutoTuneDecision(
                enabled=True,
                family_name=family_name,
                expansion=expansion,
                ranked_estimates=ranked,
                selected_candidate=None,
                measurements=(),
                cache_key=None,
                mode="no_family_local_candidates",
                notes=("no_ranked_family_local_candidates",),
            )

        cache_key = None
        if wisdom_cache is not None:
            cache_key = make_wisdom_key(
                workload=planner_result.workload,
                device_caps=planner_result.device_caps,
                operator_version=operator_version,
                planner_rule_set_name=planner_result.rule_set_name,
            )

        measurements: list[WisdomMeasurement] = []
        if probe_runner is None:
            for row in shortlist:
                measurements.append(
                    WisdomMeasurement(
                        candidate=row.variant.candidate,
                        measured_latency_ms=float(row.estimated_score),
                        source="family_local_cost_model",
                        notes="estimate_only",
                        metadata={"family_local_estimate_only": True},
                    )
                )
        else:
            for row in shortlist:
                try:
                    latency = float(probe_runner(planner_result, row.variant.candidate))
                    measurements.append(
                        WisdomMeasurement(
                            candidate=row.variant.candidate,
                            measured_latency_ms=latency,
                            source="family_local_runtime_probe",
                            metadata={"family_name": family_name},
                        )
                    )
                except Exception as exc:
                    measurements.append(
                        WisdomMeasurement(
                            candidate=row.variant.candidate,
                            measured_latency_ms=float("inf"),
                            source="family_local_runtime_probe_failed",
                            notes=str(exc),
                            metadata={"probe_failed": True, "family_name": family_name},
                        )
                    )

        successful = [row for row in measurements if math.isfinite(float(row.measured_latency_ms))]
        if not successful:
            return TemplateAutoTuneDecision(
                enabled=True,
                family_name=family_name,
                expansion=expansion,
                ranked_estimates=ranked,
                selected_candidate=None,
                measurements=tuple(measurements),
                cache_key=cache_key,
                mode="all_family_local_probes_failed",
                notes=("all_family_local_probes_failed",),
            )

        best_latency = min(float(row.measured_latency_ms) for row in successful)
        near_best = [
            row for row in successful
            if float(row.measured_latency_ms)
            <= best_latency * (1.0 + float(self.config.near_best_relative_tolerance))
        ]
        estimate_by_key = {
            row.variant.candidate.key_parts(): float(row.estimated_score)
            for row in ranked
        }
        best = min(
            near_best,
            key=lambda row: (
                float(estimate_by_key.get(row.candidate.key_parts(), float("inf"))),
                self._candidate_stability_rank(
                    workload=planner_result.workload,
                    candidate=row.candidate,
                ),
                float(row.measured_latency_ms),
            ),
        )
        if self._crosses_chunk_regime_boundary(
            planner_candidate=planner_candidate,
            tuned_candidate=best.candidate,
        ):
            return TemplateAutoTuneDecision(
                enabled=True,
                family_name=family_name,
                expansion=expansion,
                ranked_estimates=ranked,
                selected_candidate=None,
                measurements=tuple(measurements),
                cache_key=cache_key,
                mode="family_local_chunk_regime_blocked",
                notes=("family_local_cross_chunk_regime_disallowed",),
            )
        if wisdom_cache is not None:
            wisdom_cache.put(
                make_wisdom_entry_from_planner_result(
                    planner_result=planner_result,
                    operator_version=operator_version,
                    selected_candidate=best.candidate,
                    measurements=measurements,
                    metadata={
                        "family_local_tuned": True,
                        "family_name": family_name,
                        "planner_level_selected_backend_family": planner_candidate.backend_family,
                    },
                )
            )
        return TemplateAutoTuneDecision(
            enabled=True,
            family_name=family_name,
            expansion=expansion,
            ranked_estimates=ranked,
            selected_candidate=best.candidate,
            measurements=tuple(measurements),
            cache_key=cache_key,
            mode="family_local_autotuned",
            notes=("family_local_shortlist_probed", "family_local_near_best_tiebreak"),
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

    @staticmethod
    def _selected_latency(decision: TemplateAutoTuneDecision) -> float:
        candidate = decision.selected_candidate
        if candidate is None:
            return float("inf")
        candidate_key = candidate.key_parts()
        for row in decision.measurements:
            if row.candidate.key_parts() == candidate_key and math.isfinite(float(row.measured_latency_ms)):
                return float(row.measured_latency_ms)
        return float("inf")

    @staticmethod
    def _planner_selected_latency(planner_decision: PlannerLevelDecision) -> float | None:
        measurements = getattr(planner_decision, "measurements", None)
        candidate = getattr(planner_decision, "selected_candidate", None)
        if measurements is None or candidate is None:
            return None
        candidate_key = candidate.key_parts()
        for row in measurements:
            if row.candidate.key_parts() == candidate_key and math.isfinite(float(row.measured_latency_ms)):
                return float(row.measured_latency_ms)
        return None

    def _build_probe_shortlist(
        self,
        *,
        ranked: tuple[TemplateCostEstimate, ...],
        workload,
    ) -> tuple[TemplateCostEstimate, ...]:
        limit = max(int(self.config.max_template_probe_candidates), 0)
        if limit <= 0 or not ranked:
            return ()
        if len(ranked) <= limit:
            return ranked

        by_chunk: dict[int, list[TemplateCostEstimate]] = {}
        for row in ranked:
            chunk = int(getattr(row.variant.candidate, "batch_chunk_size", 0) or 0)
            by_chunk.setdefault(chunk, []).append(row)
        if len(by_chunk) <= 1:
            return ranked[:limit]

        selected: list[TemplateCostEstimate] = []
        seen: set[tuple[object, ...]] = set()

        def add(row: TemplateCostEstimate | None) -> None:
            if row is None:
                return
            key = row.variant.candidate.key_parts()
            if key in seen:
                return
            seen.add(key)
            selected.append(row)

        positive_chunks = sorted(chunk for chunk in by_chunk if int(chunk) > 0)
        add(by_chunk.get(0, [None])[0])
        if positive_chunks:
            add(by_chunk[positive_chunks[0]][0])
        if (
            positive_chunks
            and (
                int(getattr(workload, "batch_size", 0)) >= 8
                or int(getattr(workload, "max_channels", 0)) >= 128
                or max(int(getattr(workload, "padded_height", 0)), int(getattr(workload, "padded_width", 0))) >= 512
            )
            and len(positive_chunks) >= 2
        ):
            add(by_chunk[positive_chunks[1]][0])

        for row in ranked:
            add(row)
            if len(selected) >= limit:
                break
        return tuple(selected[:limit])

    @staticmethod
    def _candidate_stability_rank(*, workload, candidate: PlanCandidate) -> tuple[float, ...]:
        tail = str(candidate.tail_epilogue_impl)
        scatter = str(candidate.scatter_impl)
        inverse = str(candidate.inverse_backend)
        chunk = int(getattr(candidate, "batch_chunk_size", 0) or 0)

        tail_rank = 0.0 if tail == "flat" else 1.0
        inverse_rank = 0.0 if inverse == "cufft_c2r" else 1.0

        if scatter == "memset_scatter":
            scatter_rank = 0.0
        elif scatter == "zero_full":
            scatter_rank = 0.25 if getattr(workload, "shape_class", "") == "square" else 1.5
        elif scatter == "auto":
            scatter_rank = 1.0
        else:
            scatter_rank = 2.0

        if chunk <= 0:
            chunk_rank = 0.0
        else:
            chunk_rank = float(chunk)
            if int(getattr(workload, "max_channels", 0)) >= 128:
                chunk_rank *= 0.5

        return (tail_rank, inverse_rank, scatter_rank, chunk_rank)
