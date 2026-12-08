"""Reproduce the batch-dependent analytical roofline from recorded event samples."""

import json
import math
import statistics
from pathlib import Path


BASELINE = "vendor_library_reference"
BRIDGE = "experimental_fnobridge_switches_frozen_complement_v1"
BANDWIDTH_TB_S = 1.555
FP32_TFLOP_S = 19.5


def work_and_traffic(batch, channels, h, w, kh, kw):
    spatial = batch * channels * h * w
    modes = 2 * kh * kw
    packed = 8 * batch * channels * modes
    full = 8 * batch * channels * h * (w // 2 + 1)
    field = 4 * spatial
    spectral_weights = 8 * modes * channels**2
    spatial_weights = 4 * channels**2
    bias = 4 * channels
    traffic = {
        "width-height R2C": field + full,
        "gather retained modes": 2 * packed,
        "complex BMM": 2 * packed + spectral_weights,
        "spatial projection": 2 * field + spatial_weights,
        "zero inverse workspace": full,
        "scatter retained modes": 2 * packed,
        "width-height C2R": full + field,
        "normalize, add skip and bias, apply GELU": 3 * field + bias,
    }
    flops = {
        "width real transforms": 5 * spatial * math.log2(w),
        "height complex transforms": 10 * batch * channels * h * (w // 2 + 1) * math.log2(h),
        "complex BMM": 8 * batch * modes * channels**2,
        "spatial projection": 2 * batch * h * w * channels**2,
        "normalize, add skip and bias": 3 * spatial,
    }
    return flops, traffic


def main():
    records = json.loads(Path(__file__).with_name("events.json").read_text())
    expected_dispatch = {
        "delegate_backend_family": "paper_regular",
        "runtime_gather_impl": "tiled32x8",
        "runtime_spectral_mul_impl": "gemm",
        "runtime_scatter_impl": "memset_scatter",
        "runtime_inverse_backend": "cufft_c2r",
        "resolved_skip_conv_impl": "cudnn_out_fused_bias",
        "tail_has_bias_fused": True,
        "tail_epilogue_impl": "flat",
        "overlap_skip": False,
    }
    cases = []
    for batch in (4, 16):
        pair = [r for r in records if r["shape"][0] == batch]
        assert [r["replicate"] for r in pair] == [0, 1]
        assert pair[0]["backend_order"] == pair[1]["backend_order"][::-1]
        for r in pair:
            assert r["shape"] == [batch, 256, 256, 128, 256, 32, 32]
            assert r["device"] == "NVIDIA A100-PCIE-40GB"
            assert r["execution_mode"] == "cudagraph" and r["apply_gelu"]
            assert not r["matmul_allow_tf32"] and not r["cudnn_allow_tf32"]
            assert r["dispatch"] == expected_dispatch and r["max_rel_l2"] < 5e-8
            for t in r["timings"].values():
                assert len(t["samples_ms"]) == 7 and t["repeats"] > 0
                assert statistics.median(t["samples_ms"]) == t["median_ms"]
        medians = {
            backend: statistics.mean(r["timings"][backend]["median_ms"] for r in pair)
            for backend in (BASELINE, BRIDGE)
        }
        flops, traffic = work_and_traffic(batch, 256, 128, 256, 32, 32)
        work, size = sum(flops.values()), sum(traffic.values())
        intensity = work / size
        cases.append({
            "batch_size": batch,
            "latency_ms": medians,
            "modeled_flops_excluding_gelu": flops,
            "logical_bytes_by_operation": traffic,
            "estimated_FLOP_per_byte": intensity,
            "modeled_roof_TFLOP_s": min(FP32_TFLOP_S, BANDWIDTH_TB_S * intensity),
            "effective_TFLOP_s": work / (medians[BRIDGE] * 1e9),
        })

    # Compute coefficients of work = a * batch and bytes = b * batch + c.
    flops, one_traffic = work_and_traffic(1, 256, 128, 256, 32, 32)
    _, fixed_traffic = work_and_traffic(0, 256, 128, 256, 32, 32)
    fixed_bytes = sum(fixed_traffic.values())
    bytes_per_example = sum(one_traffic.values()) - fixed_bytes
    ridge = FP32_TFLOP_S / BANDWIDTH_TB_S
    crossover = ridge * fixed_bytes / (sum(flops.values()) - ridge * bytes_per_example)
    print(json.dumps({
        "nominal_bandwidth_TB_s": BANDWIDTH_TB_S,
        "nominal_FP32_TFLOP_s": FP32_TFLOP_S,
        "ridge_FLOP_per_byte": ridge,
        "modeled_FLOP_per_example": sum(flops.values()),
        "modeled_bytes_per_example": bytes_per_example,
        "modeled_fixed_weight_and_bias_bytes": fixed_bytes,
        "analytical_crossover_batch_if_schedule_is_fixed": crossover,
        "cases": cases,
    }, indent=2))


if __name__ == "__main__":
    main()
