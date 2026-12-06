from __future__ import annotations

from dataclasses import dataclass

from experiments.fno_paper_darcy.frozen_fno_selector import FNOShape


COMPOSITION_REGULAR = "regular"
COMPOSITION_CORNER_REUSE = "corner_reuse"
COMPOSITION_CORNER_TRUNCATION = "corner_truncation"
COMPOSITION_CORNER_COMBINED = "corner_combined"

PAPER_BACKEND_REGULAR = "paper_regular"
PAPER_BACKEND_CORNER_REUSE = "paper_corner_reuse"
PAPER_BACKEND_CORNER_TRUNCATION = "paper_corner_truncation"
PAPER_BACKEND_CORNER_COMBINED = "paper_corner_combined"

COMPOSITION_B1_NATIVE_MM_OUT = "b1_native_mm_out"
COMPOSITION_B1_NATIVE_OC2_L2 = "b1_native_oc2_l2"
COMPOSITION_B1_SEPARABLE_FULL = "b1_separable_full"
COMPOSITION_B1_SEPARABLE_TILED = "b1_separable_tiled"
COMPOSITION_B1_NATIVE_OC2 = "b1_native_oc2"

PAPER_BACKEND_B1_NATIVE_MM_OUT = "native_highk_library_skip_mm_out_overlap_after_frontend"
PAPER_BACKEND_B1_NATIVE_OC2_L2 = (
    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_u8_l2p18_overlap_after_frontend"
)
PAPER_BACKEND_B1_SEPARABLE_FULL = (
    "experimental_separable_fft_library_skip_mm_out_overlap_after_frontend"
)
PAPER_BACKEND_B1_SEPARABLE_TILED = (
    "experimental_separable_front_native_inverse_mm_out_"
    "cublaslt_algo1_tiled_columns_overlap_after_frontend"
)
PAPER_BACKEND_B1_NATIVE_OC2 = (
    "native_highk_library_skip_mm_out_gemv_bs1_oc2_cg_u8_overlap_after_frontend"
)


@dataclass(frozen=True)
class FNOBridgeGuardDecision:
    composition: str
    delegate_backend: str
    reason: str
    reuse_enabled: bool
    truncation_enabled: bool


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _channels_supported(shape: FNOShape) -> bool:
    return (
        32 <= int(shape.in_channels) <= 128
        and 32 <= int(shape.out_channels) <= 128
        and int(shape.in_channels) % 16 == 0
        and int(shape.out_channels) % 16 == 0
    )


def reuse_predicate(shape: FNOShape) -> bool:
    """Frozen small-batch reuse guard used by the FNOBridge paper path."""

    return (
        bool(shape.exact_fp32)
        and _channels_supported(shape)
        and int(shape.batch_size) == 4
        and int(shape.modes) >= 32
    )


def truncation_predicate(shape: FNOShape) -> bool:
    """Frozen transform-boundary guard used by the FNOBridge paper path."""

    h = int(shape.height)
    w = int(shape.width)
    k = int(shape.modes)
    return (
        bool(shape.exact_fp32)
        and _channels_supported(shape)
        and h == w
        and h >= 512
        and _is_power_of_two(h)
        and int(shape.batch_size) <= 4
        and 8 * k <= h
    )


def select_fnobridge_composition(shape: FNOShape) -> FNOBridgeGuardDecision:
    """Select one of the four predeclared FNOBridge paper compositions.

    This guard is intentionally structural.  It contains no measured-point
    exceptions, online timing, device lookup, or candidate ranking.
    """

    reuse = reuse_predicate(shape)
    truncation = truncation_predicate(shape)
    if reuse and truncation:
        return FNOBridgeGuardDecision(
            composition=COMPOSITION_CORNER_COMBINED,
            delegate_backend=PAPER_BACKEND_CORNER_COMBINED,
            reason="reuse_and_truncation_predicates",
            reuse_enabled=True,
            truncation_enabled=True,
        )
    if reuse:
        return FNOBridgeGuardDecision(
            composition=COMPOSITION_CORNER_REUSE,
            delegate_backend=PAPER_BACKEND_CORNER_REUSE,
            reason="reuse_predicate",
            reuse_enabled=True,
            truncation_enabled=False,
        )
    if truncation:
        return FNOBridgeGuardDecision(
            composition=COMPOSITION_CORNER_TRUNCATION,
            delegate_backend=PAPER_BACKEND_CORNER_TRUNCATION,
            reason="truncation_predicate",
            reuse_enabled=False,
            truncation_enabled=True,
        )
    return FNOBridgeGuardDecision(
        composition=COMPOSITION_REGULAR,
        delegate_backend=PAPER_BACKEND_REGULAR,
        reason="regular_default",
        reuse_enabled=False,
        truncation_enabled=False,
    )


def bs1_lowk_v2_predicate(shape: FNOShape) -> bool:
    """Structural support envelope for the frozen B=1 low-K v2 rules.

    The envelope is intentionally broader than the 34 focused measurements,
    but it contains no measured-point IDs or latency thresholds.  The
    representative 4.2 sweeps exercise power-of-two and composite resolutions,
    symmetric/asymmetric channels, and two explicit fallback boundaries.
    """

    batch = int(shape.batch_size)
    cin = int(shape.in_channels)
    cout = int(shape.out_channels)
    height = int(shape.height)
    width = int(shape.width)
    modes = int(shape.modes)
    return (
        bool(shape.exact_fp32)
        and batch == 1
        and 16 <= modes <= 32
        and modes % 8 == 0
        and 32 <= cin <= 256
        and 32 <= cout <= 256
        and cin % 32 == 0
        and cout % 32 == 0
        and 128 <= height <= 512
        and 128 <= width <= 512
        and height % 64 == 0
        and width % 64 == 0
        and 2 * modes <= height
        and modes <= width // 2 + 1
    )


def _select_bs1_lowk_family(shape: FNOShape) -> FNOBridgeGuardDecision:
    """Choose a B=1 low-K family after a versioned support guard passes."""

    cin = int(shape.in_channels)
    cout = int(shape.out_channels)
    height = int(shape.height)
    width = int(shape.width)
    modes = int(shape.modes)

    # Small square contractions are dominated by the direct native mm-out
    # path; transform decomposition adds more setup than it removes here.
    if max(height, width) <= 128 and cout <= 32 and cin >= 64:
        return FNOBridgeGuardDecision(
            composition=COMPOSITION_B1_NATIVE_MM_OUT,
            delegate_backend=PAPER_BACKEND_B1_NATIVE_MM_OUT,
            reason="b1_lowk_small_square_low_cout",
            reuse_enabled=False,
            truncation_enabled=False,
        )

    # At K=32 on a 128^2 grid, output-channel reuse plus a graph-captured
    # persisting-L2 window wins when the spectral weight is not in the wide-C
    # regime.  Cout=32 was handled by the direct path above.
    if (
        height == 128
        and width == 128
        and modes == 32
        and cin <= 128
        and cout >= 64
    ):
        return FNOBridgeGuardDecision(
            composition=COMPOSITION_B1_NATIVE_OC2_L2,
            delegate_backend=PAPER_BACKEND_B1_NATIVE_OC2_L2,
            reason="b1_k32_small_square_oc2_l2",
            reuse_enabled=True,
            truncation_enabled=False,
        )

    # For K=16 and a width-major transform with at least 32K spatial points,
    # the full separable family amortizes its transform setup.  The symmetric
    # and tall-orientation cases remain on the tiled frontend below.
    if modes <= 16 and height * width >= 32768 and width >= height:
        return FNOBridgeGuardDecision(
            composition=COMPOSITION_B1_SEPARABLE_FULL,
            delegate_backend=PAPER_BACKEND_B1_SEPARABLE_FULL,
            reason="b1_k16_width_major_separable_full",
            reuse_enabled=False,
            truncation_enabled=True,
        )

    # A wide balanced C=256 case is the one region where OC2 without the L2
    # window beats the transpose-based path; the condition is deliberately
    # structural and is exercised by an explicit representative control.
    if cin == cout and cin >= 256 and height > width and modes == 32:
        return FNOBridgeGuardDecision(
            composition=COMPOSITION_B1_NATIVE_OC2,
            delegate_backend=PAPER_BACKEND_B1_NATIVE_OC2,
            reason="b1_k32_wide_balanced_tall_oc2",
            reuse_enabled=True,
            truncation_enabled=False,
        )

    return FNOBridgeGuardDecision(
        composition=COMPOSITION_B1_SEPARABLE_TILED,
        delegate_backend=PAPER_BACKEND_B1_SEPARABLE_TILED,
        reason="b1_lowk_tiled_separable_default",
        reuse_enabled=False,
        truncation_enabled=True,
    )


def select_fnobridge_composition_v2(shape: FNOShape) -> FNOBridgeGuardDecision:
    """Select a fixed B=1 low-K family, otherwise preserve the v1 decision.

    The five branches are a compact shape-only summary of the focused candidate
    matrix.  On the frozen 34-point evidence they reproduce 30 exact winners;
    the remaining four choices have <=0.96% regret, and all 34 remain >=1.2x.
    No online timing, lookup table, GPU property, or per-point exception is
    consulted here.
    """

    if not bs1_lowk_v2_predicate(shape):
        return select_fnobridge_composition(shape)
    return _select_bs1_lowk_family(shape)


def bs1_lowk_v3_predicate(shape: FNOShape) -> bool:
    """Widen B=1 low-K support from 64-aligned to nearby composite shapes.

    The widened spatial envelope was validated on a complete 16x16 H/W grid
    plus unseen channel/spatial cross-products.  Four-element alignment is
    retained as the implementation-level tiled-column legality boundary.
    """

    batch = int(shape.batch_size)
    cin = int(shape.in_channels)
    cout = int(shape.out_channels)
    height = int(shape.height)
    width = int(shape.width)
    modes = int(shape.modes)
    return (
        bool(shape.exact_fp32)
        and batch == 1
        and 16 <= modes <= 32
        and modes % 8 == 0
        and 32 <= cin <= 256
        and 32 <= cout <= 256
        and cin % 32 == 0
        and cout % 32 == 0
        and 128 <= height <= 512
        and 128 <= width <= 512
        and height % 4 == 0
        and width % 4 == 0
        and (modes in {16, 32} or (height % 64 == 0 and width % 64 == 0))
        and 2 * modes <= height
        and modes <= width // 2 + 1
    )


def reuse_neighbor_v3_predicate(shape: FNOShape) -> bool:
    """Structural reuse extension supported by dense A100 neighbor sweeps."""

    batch = int(shape.batch_size)
    cin = int(shape.in_channels)
    cout = int(shape.out_channels)
    height = int(shape.height)
    width = int(shape.width)
    modes = int(shape.modes)
    if not bool(shape.exact_fp32) or modes < 32:
        return False

    # At B=4 the dynamic-tail bsmall kernel wins over Regular on the complete
    # 16x16 Cin/Cout grid at the common 256^2, K=32 anchor.  K=64 neighbor
    # probes confirm the same behavior through C=144.
    if (
        batch == 4
        and height == 256
        and width == 256
        and 32 <= cin <= 256
        and 32 <= cout <= 256
        and (
            modes == 32
            or (modes <= 64 and max(cin, cout) <= 144)
        )
        and 2 * modes <= height
        and modes <= width // 2 + 1
    ):
        return True

    # B=2/3 transfer was held out across channel asymmetry, square/rectangular
    # geometries, and K=32/64/128.  At B=3, K=32 on a 384-side grid reaches
    # parity, so that transform-dominated edge remains on Regular.
    if not (
        2 <= batch <= 3
        and 32 <= cin <= 128
        and 32 <= cout <= 128
        and cin % 16 == 0
        and cout % 16 == 0
        and 128 <= height <= 384
        and 128 <= width <= 384
        and 2 * modes <= height
        and modes <= width // 2 + 1
    ):
        return False
    if batch == 3 and modes == 32 and max(height, width) >= 384:
        return False
    return True


def select_fnobridge_composition_v3(shape: FNOShape) -> FNOBridgeGuardDecision:
    """Select widened structural families without measured-point exceptions."""

    if bs1_lowk_v3_predicate(shape):
        return _select_bs1_lowk_family(shape)

    base = select_fnobridge_composition(shape)
    if base.composition != COMPOSITION_REGULAR:
        return base
    if reuse_neighbor_v3_predicate(shape):
        return FNOBridgeGuardDecision(
            composition=COMPOSITION_CORNER_REUSE,
            delegate_backend=PAPER_BACKEND_CORNER_REUSE,
            reason="reuse_neighbor_v3_predicate",
            reuse_enabled=True,
            truncation_enabled=False,
        )
    return base
