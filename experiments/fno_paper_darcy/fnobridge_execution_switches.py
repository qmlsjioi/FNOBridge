"""Composable experimental execution switches layered over the frozen v3 guard.

No benchmark measurements, shape tables, or timing oracle are consulted here.
The original composition decision is retained and recorded, not replaced by
the low42 whole-layer selector. Defaults are experimental, not paper results.
"""
from dataclasses import dataclass, field
from experiments.fno_paper_darcy.fnobridge_static_guard import (
    COMPOSITION_REGULAR, COMPOSITION_CORNER_REUSE, COMPOSITION_B1_SEPARABLE_TILED,
    select_fnobridge_composition_v3,
)

@dataclass(frozen=True)
class ExecutionSwitches:
    spatial_mm: bool = True
    overlap: bool = True
    spectral_reuse: bool = True
    persisting_l2: bool = True
    large_batch_cublaslt: bool = True
    specialized_projection: bool = False
    small_full_frontend: bool = False
    spectral_priority: bool = False
    # cuBLASLt resource hint, not a guaranteed hard SM partition.
    priority_sm_target: int = 16
    full_inverse_clear: bool = False
    corner_overlap: bool = False
    # v2 candidate: retain the B16 dense-mode clear benefit while avoiding
    # the large-batch/sparse-mode regressions seen in the fixed full sweep.
    # This is a static launch policy, not a table of per-shape timing winners.
    guard_full_inverse_clear: bool = False

    def __post_init__(self):
        if type(self.priority_sm_target) is not int or self.priority_sm_target <= 0:
            raise ValueError('priority_sm_target must be a positive integer')

@dataclass
class ExecutionPlan:
    base: object
    overrides: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

def select_execution_plan(shape, switches=ExecutionSwitches()):
    base = select_fnobridge_composition_v3(shape)
    plan = ExecutionPlan(base)
    if (switches.small_full_frontend and base.composition == COMPOSITION_B1_SEPARABLE_TILED
            and shape.height * shape.width <= 256 * 256):
        plan.overrides['frontend_layout'] = 'full_fft'
        plan.reasons.append('small_workspace_full_fft_preserves_product_and_inverse')
        return plan
    if (switches.specialized_projection or switches.corner_overlap) and base.composition == COMPOSITION_CORNER_REUSE:
        if switches.specialized_projection and switches.spatial_mm:
            plan.overrides['skip_conv_impl'] = 'bmm_out'
            plan.reasons.append('batched_spatial_projection_preserving_spectral_reuse')
        if switches.overlap:
            plan.overrides.update(overlap_skip=True, overlap_skip_stage='after_frontend')
            plan.reasons.append('overlap_preserving_existing_corner_spectral_path')
        return plan
    # Low-K / truncation / existing reuse compositions retain their own
    # established algorithms and workspace contracts in this first version.
    if base.composition != COMPOSITION_REGULAR:
        plan.reasons.append('preserve_existing_specialized_composition')
        return plan
    b, ci, co, k = shape.batch_size, shape.in_channels, shape.out_channels, shape.modes
    if not shape.exact_fp32 or k < 48 or not (32 <= ci <= 256 and 32 <= co <= 256):
        plan.reasons.append('outside_high_mode_switch_envelope')
        return plan
    clear_allowed = (not switches.guard_full_inverse_clear or b < 16 or
                     (b == 16 and shape.height * shape.width <= 16 * k * k))
    if switches.full_inverse_clear and clear_allowed:
        plan.overrides['highk_scatter_impl'] = 'zero_full'
        plan.reasons.append('full_inverse_buffer_clear_then_selected_mode_scatter')
    elif switches.full_inverse_clear:
        plan.reasons.append('preserve_base_clear_for_large_batch_or_sparse_support')
    if b == 1:
        if switches.spatial_mm:
            plan.overrides['skip_conv_impl'] = 'mm_out'
            plan.reasons.append('spatial_projection_mm_out')
        if switches.overlap:
            plan.overrides.update(overlap_skip=True, overlap_skip_stage='after_frontend')
            plan.reasons.append('overlap_after_shared_frontend')
        if switches.spectral_reuse and ci >= 64 and co >= 64 and co % 2 == 0:
            plan.overrides['spectral_mul_impl'] = 'gemv_bs1_oc2_cg_u8'
            plan.reasons.append('reuse_input_across_output_channel_pairs')
            if switches.persisting_l2 and ci <= 128:
                mib = 18 if shape.height * shape.width <= 128 * 128 else 8
                plan.overrides['spectral_l2_persisting_window_bytes'] = mib << 20
                plan.reasons.append(f'spectral_l2_budget_{mib}MiB')
            if switches.spectral_priority and ci >= 256 and switches.overlap and switches.spatial_mm:
                plan.overrides.update(skip_conv_impl='cublaslt_out', overlap_skip_stage='spectral_first',
                                      skip_cublaslt_sm_count_target=switches.priority_sm_target)
                plan.reasons.append('spectral_priority_with_bounded_projection_resources')
    elif b <= 4 and switches.spectral_reuse:
        plan.overrides['spectral_mul_impl'] = 'bsmall'
        plan.reasons.append('extend_small_batch_input_reuse')
    elif b >= 16 and switches.large_batch_cublaslt:
        plan.overrides['spectral_mul_impl'] = 'cublaslt_strided'
        plan.reasons.append('large_batch_library_strided_product')
    return plan
