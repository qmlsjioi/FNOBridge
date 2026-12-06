from __future__ import annotations

from experiments.fno_paper_darcy.fnobridge_static_guard import (
    COMPOSITION_B1_NATIVE_MM_OUT,
    COMPOSITION_B1_NATIVE_OC2,
    COMPOSITION_B1_NATIVE_OC2_L2,
    COMPOSITION_B1_SEPARABLE_FULL,
    COMPOSITION_B1_SEPARABLE_TILED,
    COMPOSITION_CORNER_COMBINED,
    COMPOSITION_CORNER_REUSE,
    COMPOSITION_CORNER_TRUNCATION,
    COMPOSITION_REGULAR,
    bs1_lowk_v2_predicate,
    select_fnobridge_composition,
    select_fnobridge_composition_v2,
)
from experiments.fno_paper_darcy.frozen_fno_selector import FNOShape


def _shape(*, b: int, h: int, k: int, cin: int = 64, cout: int = 64, w: int | None = None) -> FNOShape:
    return FNOShape(
        batch_size=b,
        in_channels=cin,
        out_channels=cout,
        height=h,
        width=h if w is None else w,
        modes=k,
        exact_fp32=True,
    )


def test_regular_default() -> None:
    assert select_fnobridge_composition(_shape(b=1, h=256, k=64)).composition == COMPOSITION_REGULAR


def test_reuse_only() -> None:
    assert select_fnobridge_composition(_shape(b=4, h=256, k=64)).composition == COMPOSITION_CORNER_REUSE


def test_truncation_only() -> None:
    assert select_fnobridge_composition(_shape(b=1, h=512, k=32)).composition == COMPOSITION_CORNER_TRUNCATION


def test_combined() -> None:
    assert select_fnobridge_composition(_shape(b=4, h=512, k=64)).composition == COMPOSITION_CORNER_COMBINED


def test_rectangular_and_unsupported_channels_fall_back() -> None:
    assert select_fnobridge_composition(_shape(b=1, h=512, w=256, k=32)).composition == COMPOSITION_REGULAR
    assert select_fnobridge_composition(_shape(b=4, h=256, k=64, cin=31)).composition == COMPOSITION_REGULAR


def test_v2_bs1_lowk_structural_envelope() -> None:
    assert bs1_lowk_v2_predicate(_shape(b=1, h=192, w=320, k=24, cin=96, cout=192))
    assert not bs1_lowk_v2_predicate(_shape(b=4, h=192, w=320, k=24, cin=96, cout=192))
    assert not bs1_lowk_v2_predicate(_shape(b=1, h=192, w=320, k=48, cin=96, cout=192))


def test_v2_selects_all_five_frozen_bs1_families() -> None:
    cases = (
        (_shape(b=1, h=128, k=32, cin=128, cout=32), COMPOSITION_B1_NATIVE_MM_OUT),
        (_shape(b=1, h=128, k=32, cin=128, cout=64), COMPOSITION_B1_NATIVE_OC2_L2),
        (_shape(b=1, h=128, w=256, k=16, cin=128, cout=64), COMPOSITION_B1_SEPARABLE_FULL),
        (_shape(b=1, h=256, w=128, k=32, cin=256, cout=256), COMPOSITION_B1_NATIVE_OC2),
        (_shape(b=1, h=256, k=32, cin=128, cout=64), COMPOSITION_B1_SEPARABLE_TILED),
    )
    for shape, expected in cases:
        assert select_fnobridge_composition_v2(shape).composition == expected


def test_v2_preserves_v1_fallback_outside_new_envelope() -> None:
    assert select_fnobridge_composition_v2(_shape(b=1, h=256, k=64)).composition == COMPOSITION_REGULAR
    assert select_fnobridge_composition_v2(_shape(b=4, h=256, k=32)).composition == COMPOSITION_CORNER_REUSE
