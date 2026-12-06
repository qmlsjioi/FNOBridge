from __future__ import annotations

from dataclasses import dataclass, field

from .candidate_generator import (
    CandidateGenerationResult,
    CandidateGenerator,
    CandidateGeneratorConfig,
    GeneratedCandidate,
    make_planner_rule_spec,
)
from .device_caps import DeviceCaps
from .feasibility_simulator import FeasibilitySimulator, MemoryBudgetPolicy
from .plan_types import FeasibilityEstimate, PlanCandidate, PlanChoice, WorkloadSpec
from .planner_rules import PlannerRuleSet


@dataclass(frozen=True)
class SearchConfig:
    beam_width: int = 6
    max_candidates_after_generation: int = 16
    max_candidates_after_simulation: int = 8
    max_candidates_for_tuning: int = 4
    autotune_relative_margin: float = 0.08
    autotune_if_near_memory_limit: bool = True


@dataclass(frozen=True)
class EvaluatedCandidate:
    generated: GeneratedCandidate
    estimate: FeasibilityEstimate
    rank_index: int = -1

    @property
    def candidate(self) -> PlanCandidate:
        return self.generated.candidate


@dataclass(frozen=True)
class PlannerResult:
    workload: WorkloadSpec
    device_caps: DeviceCaps
    rule_set_name: str | None
    generation: CandidateGenerationResult
    selected: PlanChoice
    fallback_chain: tuple[PlanChoice, ...]
    evaluated_candidates: tuple[EvaluatedCandidate, ...]
    tuner_candidates: tuple[PlanCandidate, ...]
    autotune_required: bool
    planner_notes: tuple[str, ...] = ()
    used_emergency_expansion: bool = False

    def summary_dict(self) -> dict[str, object]:
        return {
            "rule_set_name": self.rule_set_name,
            "selected_backend_family": self.selected.candidate.backend_family,
            "selected_selection_mode": self.selected.selection_mode,
            "selected_reason": self.selected.planner_reason,
            "selected_batch_chunk_size": int(self.selected.candidate.batch_chunk_size),
            "selected_estimated_peak_hbm_bytes": self.selected.estimated_peak_hbm_bytes,
            "selected_estimated_latency_ms": self.selected.estimated_latency_ms,
            "autotune_required": self.autotune_required,
            "used_emergency_expansion": self.used_emergency_expansion,
            "fallback_chain": [
                {
                    "backend_family": row.candidate.backend_family,
                    "selection_mode": row.selection_mode,
                    "planner_reason": row.planner_reason,
                    "batch_chunk_size": int(row.candidate.batch_chunk_size),
                    "estimated_peak_hbm_bytes": row.estimated_peak_hbm_bytes,
                    "estimated_latency_ms": row.estimated_latency_ms,
                }
                for row in self.fallback_chain
            ],
            "planner_notes": list(self.planner_notes),
            "evaluated_candidates": [
                {
                    "rank_index": row.rank_index,
                    "backend_family": row.candidate.backend_family,
                    "source": row.generated.source,
                    "reason": row.generated.reason,
                    "feasible": row.estimate.feasible,
                    "failure_reason": row.estimate.failure_reason,
                    "requires_chunking": row.estimate.requires_chunking,
                    "chunk_size_used": row.estimate.chunk_size_used,
                    "peak_hbm_bytes": row.estimate.peak_hbm_bytes,
                    "peak_fastmem_bytes": row.estimate.peak_fastmem_bytes,
                    "estimated_latency_score": row.estimate.estimated_latency_score,
                }
                for row in self.evaluated_candidates
            ],
        }


class AutoSpectralPlanner:
    """Zero-shot-safe planner over a bounded AutoSpectral candidate set."""

    def __init__(
        self,
        *,
        rule_set: PlannerRuleSet | None = None,
        candidate_generator: CandidateGenerator | None = None,
        simulator: FeasibilitySimulator | None = None,
        search_config: SearchConfig | None = None,
    ) -> None:
        self.rule_set = rule_set
        self.search_config = search_config or SearchConfig()
        self.candidate_generator = candidate_generator or CandidateGenerator(
            CandidateGeneratorConfig(
                max_total_candidates=self.search_config.max_candidates_after_generation,
            )
        )
        self.simulator = simulator or FeasibilitySimulator(MemoryBudgetPolicy())

    def plan(
        self,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
    ) -> PlannerResult:
        generation = self.candidate_generator.generate(workload, device_caps, self.rule_set)
        evaluated = self._evaluate_candidates(generation.candidates, workload, device_caps)
        used_emergency_expansion = False

        if not any(row.estimate.feasible for row in evaluated):
            emergency = self.candidate_generator.generate_emergency_chunked_candidates(
                workload,
                device_caps,
                self.rule_set,
            )
            if emergency:
                evaluated = self._evaluate_candidates(
                    tuple(list(generation.candidates) + list(emergency)),
                    workload,
                    device_caps,
                )
                used_emergency_expansion = True

        ranked = self._rank_candidates(evaluated)
        selected_eval = ranked[0]
        fallback_chain = tuple(self._to_plan_choice(row, index == 0) for index, row in enumerate(ranked))
        selected = fallback_chain[0]
        tuner_candidates = tuple(
            row.candidate
            for row in ranked[: self.search_config.max_candidates_for_tuning]
            if row.estimate.feasible
        )
        autotune_required = self._should_autotune(ranked, workload=workload, device_caps=device_caps)

        notes = list(generation.planner_notes)
        if used_emergency_expansion:
            notes.append("emergency_chunk_expansion")
        if selected_eval.estimate.failure_reason is not None:
            notes.append(f"selected_failure_reason={selected_eval.estimate.failure_reason}")

        return PlannerResult(
            workload=workload,
            device_caps=device_caps,
            rule_set_name=generation.rule_set_name,
            generation=generation,
            selected=selected,
            fallback_chain=fallback_chain,
            evaluated_candidates=ranked,
            tuner_candidates=tuner_candidates,
            autotune_required=autotune_required,
            planner_notes=tuple(notes),
            used_emergency_expansion=used_emergency_expansion,
        )

    def _evaluate_candidates(
        self,
        generated: tuple[GeneratedCandidate, ...] | list[GeneratedCandidate],
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
    ) -> tuple[EvaluatedCandidate, ...]:
        rows: list[EvaluatedCandidate] = []
        for row in generated:
            estimate = self.simulator.estimate(workload, device_caps, row.candidate)
            rows.append(EvaluatedCandidate(generated=row, estimate=estimate))
        return tuple(rows)

    def _rank_candidates(
        self,
        rows: tuple[EvaluatedCandidate, ...],
    ) -> tuple[EvaluatedCandidate, ...]:
        ordered = sorted(rows, key=self._rank_key)
        truncated = ordered[: self.search_config.max_candidates_after_simulation]
        return tuple(
            EvaluatedCandidate(generated=row.generated, estimate=row.estimate, rank_index=index)
            for index, row in enumerate(truncated)
        )

    def _rank_key(self, row: EvaluatedCandidate) -> tuple[float, ...]:
        estimate = row.estimate
        feasible_rank = 0 if estimate.feasible else 1
        chunk_rank = 1 if estimate.requires_chunking else 0
        exact_rank = 0 if estimate.exactness_preserved else 1
        failure_rank = self._failure_priority(estimate.failure_reason)
        return (
            float(feasible_rank),
            float(exact_rank),
            float(chunk_rank),
            float(failure_rank),
            float(estimate.estimated_latency_score),
            float(estimate.peak_hbm_bytes),
            float(estimate.estimated_launch_count),
        )

    def _failure_priority(self, reason: str | None) -> int:
        priority = {
            None: 0,
            "near_memory_limit": 1,
            "chunking_required": 2,
            "candidate_requires_chunking": 3,
            "shared_memory_exceeded": 4,
            "global_memory_exceeded": 5,
        }
        return int(priority.get(reason, 9))

    def _to_plan_choice(self, row: EvaluatedCandidate, is_primary: bool) -> PlanChoice:
        estimate = row.estimate
        uses_chunked_execution = (
            row.candidate.chunk_size is not None
            and int(row.candidate.batch_chunk_size) < int(estimate.workload.batch_size)
        )
        if is_primary:
            if estimate.feasible:
                selection_mode = "planner_zero_shot_chunked" if (estimate.requires_chunking or uses_chunked_execution) else "planner_zero_shot"
            else:
                selection_mode = "planner_emergency_fallback"
        else:
            selection_mode = "planner_fallback"

        planner_reason = row.generated.reason
        if estimate.failure_reason is not None:
            planner_reason = f"{planner_reason};{estimate.failure_reason}"

        return PlanChoice(
            candidate=row.candidate,
            selection_mode=selection_mode,
            planner_reason=planner_reason,
            tuner_reason=None,
            estimated_peak_hbm_bytes=int(estimate.peak_hbm_bytes),
            estimated_peak_fastmem_bytes=int(estimate.peak_fastmem_bytes),
            estimated_latency_ms=float(estimate.estimated_latency_score),
            measured_latency_ms=None,
            exact_mode=bool(estimate.exactness_preserved),
        )

    def _should_autotune(
        self,
        ranked: tuple[EvaluatedCandidate, ...],
        *,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
    ) -> bool:
        feasible = [row for row in ranked if row.estimate.feasible]
        if len(feasible) <= 1:
            return False

        if not bool(workload.exact_mode):
            return True

        if self.rule_set is not None:
            spec, _ = make_planner_rule_spec(workload, device_caps)
            metadata = {"cin": int(workload.cin), "cout": int(workload.cout)}
            if self.rule_set.force_autotune(spec, metadata=metadata, device_caps=device_caps):
                return True

        native_chunk_sizes = {
            int(row.candidate.batch_chunk_size)
            for row in feasible
            if str(row.candidate.backend_family) == "native_highk_library_skip_chunked"
            and int(row.candidate.batch_chunk_size) > 0
        }
        if len(native_chunk_sizes) >= 2:
            return True

        best = feasible[0].estimate.estimated_latency_score
        second = feasible[1].estimate.estimated_latency_score
        margin_target = float(self.search_config.autotune_relative_margin)
        if self.rule_set is not None:
            spec, _ = make_planner_rule_spec(workload, device_caps)
            metadata = {"cin": int(workload.cin), "cout": int(workload.cout)}
            margin_target = float(
                self.rule_set.autotune_relative_margin(
                    spec,
                    metadata=metadata,
                    device_caps=device_caps,
                    default=margin_target,
                )
            )
        margin = (second - best) / max(abs(best), 1.0e-9)
        if margin <= margin_target:
            return True

        if not self.search_config.autotune_if_near_memory_limit:
            return False

        head = feasible[0].estimate
        return bool(head.requires_chunking or head.failure_reason in {"near_memory_limit", "chunking_required"})
