from __future__ import annotations

from dataclasses import dataclass, field

from .device_caps import DeviceCaps
from .plan_types import WorkloadSpec
from .template_knob_space import TemplateVariant


@dataclass(frozen=True)
class TemplateCostEstimate:
    variant: TemplateVariant
    feasible: bool
    estimated_score: float
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TemplateCostModelConfig:
    max_ranked_variants: int = 8


class FamilyLocalTemplateCostModel:
    def __init__(self, config: TemplateCostModelConfig | None = None) -> None:
        self.config = config or TemplateCostModelConfig()

    def evaluate(
        self,
        *,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        variants: tuple[TemplateVariant, ...],
    ) -> tuple[TemplateCostEstimate, ...]:
        rows = [
            self._estimate(workload=workload, device_caps=device_caps, variant=variant)
            for variant in variants
        ]
        feasible = [row for row in rows if row.feasible]
        feasible.sort(key=lambda row: (float(row.estimated_score), str(row.variant.candidate.backend_family)))
        return tuple(feasible[: self.config.max_ranked_variants])

    def _estimate(
        self,
        *,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
        variant: TemplateVariant,
    ) -> TemplateCostEstimate:
        candidate = variant.candidate
        notes: list[str] = []
        score = 1000.0

        inverse_backend = str(candidate.inverse_backend)
        gather_impl = str(candidate.gather_impl)
        scatter_impl = str(candidate.scatter_impl)
        skip_conv_impl = str(candidate.skip_conv_impl)
        tail_epilogue_impl = str(candidate.tail_epilogue_impl)
        chunk_size = int(candidate.batch_chunk_size)

        use_cufft_tail = inverse_backend in {"cufft_c2r", "cufft_c2r_defer_skip_tail"}
        is_chunked = chunk_size > 0 and chunk_size < int(workload.batch_size)
        max_fft = max(int(workload.padded_height), int(workload.padded_width))
        min_fft = min(int(workload.padded_height), int(workload.padded_width))
        is_high_pressure = (
            int(workload.max_channels) >= 128
            or max_fft >= 512
            or int(workload.batch_size) >= 16
        )
        is_low_ratio = workload.mode_ratio <= (1.0 / 8.0)
        chunk_pref = self._chunk_preference_bucket(workload=workload, device_caps=device_caps)
        chunk_pressure = self._chunk_pressure_score(workload=workload, device_caps=device_caps)
        device_scope = self._device_scope(device_caps)

        if gather_impl == "tiled32x8":
            score -= 8.0 if int(workload.max_channels) >= 64 else 1.0
            notes.append("prefer_tiled32x8")
        elif gather_impl == "generic":
            score -= 2.0
        elif gather_impl == "auto":
            score -= 4.0

        if scatter_impl == "zero_full":
            if int(workload.batch_size) == 1 and int(workload.padded_height) == int(workload.padded_width) == 128:
                score -= 5.0
                notes.append("zero_full_safe_zone")
            elif workload.shape_class == "nonsquare" and int(workload.max_channels) >= 64:
                score += 4.0
                notes.append("zero_full_penalized_nonsquare_highc")
            elif int(workload.max_channels) >= 128:
                score += 2.0
                notes.append("zero_full_penalized_bigc")
            elif int(workload.batch_size) <= 4 and int(workload.max_channels) < 64 and int(workload.modes_w) >= 64:
                score -= 0.5
            else:
                score += 1.0
        elif scatter_impl == "memset_scatter":
            score -= 2.0
            notes.append("prefer_memset_scatter")
        elif scatter_impl == "auto":
            score += 0.5
            notes.append("auto_scatter_deprioritized")

        if inverse_backend == "cufft_c2r":
            if device_scope == "a100":
                score -= 9.0 if not is_chunked else 6.0
            else:
                score -= 8.0 if not is_chunked else 5.5
            notes.append("prefer_plain_cufft_c2r")
        elif inverse_backend == "cufft_c2r_defer_skip_tail":
            if device_scope == "a100":
                score -= 5.0 if not is_chunked else 3.25
            else:
                score -= 4.25 if not is_chunked else 2.75
            notes.append("defer_skip_tail_neutralized")
        elif inverse_backend == "direct_idft":
            if device_scope == "rtx4090" and workload.fft_class == "fft_friendly_composite":
                score -= 4.5 if int(workload.padded_height) < 512 and is_low_ratio else 1.5
                notes.append("direct_idft_irregular_4090_candidate")
            else:
                score -= 3.0 if int(workload.padded_height) < 512 and is_low_ratio else 0.5
        elif inverse_backend in {"pruned_fft", "pruned_height_direct_width"}:
            score -= 5.0 if is_low_ratio and max(int(workload.padded_height), int(workload.padded_width)) >= 512 else 2.0
            if device_scope == "a100":
                score += 1.0
                notes.append("pruned_inverse_deprioritized_a100")
            notes.append("pruned_inverse_candidate")

        if is_chunked:
            score -= 1.5 + 1.5 * float(chunk_pressure)
            notes.append(f"chunked_pref={chunk_pref}")
            if chunk_pref == "avoid":
                score += 7.5 + 0.75 * float(chunk_size)
                notes.append("chunked_penalized_avoid_zone")
            elif chunk_pref == "borderline":
                if chunk_size == 1:
                    score -= 0.25
                    notes.append("chunk1_borderline_try")
                else:
                    score += 1.5 + 0.5 * float(chunk_size)
                    notes.append("chunk2plus_penalized_borderline")
            elif chunk_pref == "prefer_small":
                if chunk_size == 1:
                    score -= 4.0
                    notes.append("chunk1_preferred")
                elif chunk_size == 2 and int(workload.batch_size) >= 8:
                    score -= 1.0
                    notes.append("chunk2_tolerated")
                else:
                    score += 1.0 + 0.75 * max(float(chunk_size - 2), 0.0)
                    notes.append("overchunk_penalized")
            else:
                if chunk_size == 1:
                    score -= 5.5
                    notes.append("chunk1_strong_preferred")
                elif chunk_size == 2:
                    score -= 3.0
                    notes.append("chunk2_preferred_high_pressure")
                else:
                    score -= 1.0
                    notes.append("chunk3plus_last_resort")
                if max_fft >= 768 and int(workload.batch_size) >= 8 and int(workload.max_channels) >= 128 and chunk_size == 2:
                    score -= 1.5
                    notes.append("chunk2_bonus_large_pressure")
        else:
            if chunk_pref == "avoid":
                score -= 1.0
                notes.append("unchunked_preferred")
            elif chunk_pref == "borderline":
                score -= 0.25
                notes.append("unchunked_borderline_ok")
            elif chunk_pref == "prefer_small":
                score += 3.5
                notes.append("unchunked_penalized_prefer_small")
            else:
                score += 7.5
                notes.append("unchunked_penalized_strong_pressure")

        if skip_conv_impl == "cudnn_out_fused_bias":
            if use_cufft_tail:
                if device_scope == "a100":
                    score -= 6.0 if int(workload.max_channels) >= 64 else 2.5
                else:
                    score -= 5.0 if int(workload.max_channels) >= 64 else 2.0
                notes.append("prefer_cudnn_fused_bias_tail")
            else:
                score += 4.0
                notes.append("cudnn_fused_bias_inactive_without_cufft_tail")
        elif skip_conv_impl == "functional":
            score -= 1.0

        if tail_epilogue_impl == "flat":
            if use_cufft_tail:
                score -= 3.5 if device_scope == "a100" else 3.0
                notes.append("prefer_flat_tail")
            else:
                score -= 0.5
        elif tail_epilogue_impl == "rowvec":
            if use_cufft_tail:
                score += 0.75
                notes.append("rowvec_deprioritized_vs_flat")
            else:
                score += 2.0
                notes.append("rowvec_inactive_without_cufft_tail")

        return TemplateCostEstimate(
            variant=variant,
            feasible=True,
            estimated_score=float(score),
            notes=tuple(notes),
        )

    @staticmethod
    def _chunk_pressure_score(
        *,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
    ) -> int:
        score = 0
        batch_size = int(workload.batch_size)
        max_channels = int(workload.max_channels)
        max_fft = max(int(workload.padded_height), int(workload.padded_width))
        min_fft = min(int(workload.padded_height), int(workload.padded_width))

        if batch_size >= 4:
            score += 1
        if batch_size >= 8:
            score += 1
        if batch_size >= 16:
            score += 1

        if max_channels >= 64:
            score += 1
        if max_channels >= 128:
            score += 1
        if max_channels >= 256:
            score += 1

        if max_fft >= 256:
            score += 1
        if max_fft >= 512:
            score += 1
        if max_fft >= 768:
            score += 1
        if min_fft >= 512:
            score += 1

        if workload.shape_class == "nonsquare":
            score += 1
        if workload.mode_ratio <= (1.0 / 8.0):
            score += 1
        if str(device_caps.device_family) == "ada_4090":
            score += 1
        return score

    def _chunk_preference_bucket(
        self,
        *,
        workload: WorkloadSpec,
        device_caps: DeviceCaps,
    ) -> str:
        pressure = self._chunk_pressure_score(workload=workload, device_caps=device_caps)
        batch_size = int(workload.batch_size)
        max_channels = int(workload.max_channels)
        max_fft = max(int(workload.padded_height), int(workload.padded_width))
        min_fft = min(int(workload.padded_height), int(workload.padded_width))
        is_square = workload.shape_class == "square"
        is_low_ratio = workload.mode_ratio <= (1.0 / 8.0)
        device_scope = self._device_scope(device_caps)
        is_4090 = device_scope == "rtx4090"
        is_a100 = device_scope == "a100"
        is_2080ti = device_scope == "rtx2080ti"

        if batch_size <= 1:
            return "avoid"

        if (
            batch_size <= 4
            and max_channels <= 64
            and max_fft <= 256
            and is_square
        ):
            return "avoid"

        if (
            batch_size <= 4
            and max_channels <= 64
            and is_low_ratio
            and max_fft <= 512
        ):
            return "borderline"

        if (
            batch_size == 4
            and max_channels == 64
            and not is_square
            and max_fft <= 512
        ):
            return "prefer_small"

        if (
            batch_size <= 4
            and max_fft >= 512
            and min_fft >= 512
            and max_channels >= 128
        ):
            return "avoid"

        if (
            batch_size <= 4
            and max_fft >= 512
            and min_fft >= 512
            and max_channels >= 64
            and not is_low_ratio
        ):
            return "avoid"

        if (
            batch_size <= 4
            and max_channels >= 128
            and not is_square
            and max_fft >= 512
            and not is_low_ratio
        ):
            return "avoid"

        if (
            batch_size <= 4
            and max_channels >= 128
            and max_fft >= 256
        ):
            return "prefer_small" if is_4090 else "borderline"

        if is_2080ti:
            if batch_size <= 4 and max_channels <= 128:
                return "avoid"
            if max_fft <= 256:
                return "avoid"
            if batch_size >= 8 and max_channels <= 64 and min_fft <= 320 and max_fft <= 640:
                return "avoid"
            if batch_size >= 8 and max_channels <= 128 and max_fft <= 320:
                return "avoid"
            if (
                batch_size >= 16
                and int(workload.cin) == int(workload.cout)
                and max_channels >= 128
                and max_fft >= 640
                and (min_fft >= 640 or not is_low_ratio)
            ):
                return "prefer_strong"
            if batch_size >= 16 and min_fft >= 640 and max_channels >= 64:
                return "prefer_small"
            if batch_size >= 8 and max_fft >= 640 and max_channels >= 128:
                return "prefer_strong"

        if (
            batch_size >= 8
            and max_channels >= 64
            and max_fft >= 256
        ):
            return "prefer_small" if is_4090 else "borderline"

        if (
            batch_size >= 8
            and max_channels >= 128
            and max_fft >= 512
        ):
            return "prefer_strong" if is_4090 else "prefer_small"

        if (
            is_4090
            and pressure >= 7
        ):
            return "prefer_strong"

        if (
            is_a100
            and pressure >= 7
            and batch_size >= 16
            and max_fft >= 768
        ):
            return "prefer_small"

        if pressure >= 5:
            return "prefer_small"
        if pressure >= 3:
            return "borderline"
        return "avoid"

    @staticmethod
    def _device_scope(device_caps: DeviceCaps) -> str:
        return str(device_caps.scope_class())
