"""Rebuild the complete-forward, logical-traffic roofline from recorded CUDA event times."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


BACKEND = "experimental_fnobridge_switches_frozen_complement_v1"
BASELINE = "vendor_library_reference"
NOMINAL_BANDWIDTH = 1.555e12
NOMINAL_FP32 = 19.5e12
DISPATCH = {
    "delegate_backend_family": "paper_corner_combined",
    "runtime_gather_impl": "separable_width_r2c_pruned_height_c2c",
    "runtime_spectral_mul_impl": "bsmall",
    "runtime_scatter_impl": "separable_pruned_height_width_c2r",
    "runtime_inverse_backend": "separable_fft_fused_tail",
    "resolved_skip_conv_impl": "cudnn_out_fused_bias",
    "tail_has_bias_fused": True,
    "tail_epilogue_impl": "flat",
    "overlap_skip": False,
}


def extract(folder):
    rows = []
    for grid in (512, 1024):
        for rep in (0, 1):
            pattern = f"r{rep}_*_b4_cin64_cout64_h{grid}_w{grid}_k16-32/vendor*.json"
            path, = folder.glob(pattern)
            original = path.read_bytes()
            doc = json.loads(original)
            config = doc["config"]
            result, = (r for r in doc["results"] if r["modes_h"] == r["modes_w"] == 32)
            row = {
                "raw_relative_path": str(path.relative_to(folder)),
                "raw_sha256": hashlib.sha256(original).hexdigest(),
                "rep": rep,
                "shape": [result[k] for k in ("batch_size", "in_channels", "out_channels", "height", "width", "modes_h", "modes_w")],
                "device": config["cuda_device"],
                "execution_mode": result["execution_mode"],
                "apply_gelu": result["apply_gelu"],
                "allow_tf32": {k: config[k] for k in ("cuda_matmul_allow_tf32", "cudnn_allow_tf32")},
                "torch": config["torch_version"],
                "cuda": config["torch_cuda_version"],
                "backend_order": config["backends"],
                "dispatch": {k: result["backends"][BACKEND]["backend_metadata"][k] for k in DISPATCH},
                "max_rel_l2": result["backends"][BACKEND]["output_delta_vs_vendor_library_reference"]["max_rel_l2"],
            }
            for label, name in (("bridge", BACKEND), ("baseline", BASELINE)):
                timing = result["backends"][name]["timing"]
                row[label] = {k: timing[k] for k in ("samples_ms", "median_ms", "repeats")}
            rows.append(row)
    return rows


def evaluate(rows, grid):
    group = sorted((r for r in rows if r["shape"][3] == grid), key=lambda r: r["rep"])
    assert [r["rep"] for r in group] == [0, 1]
    for row in group:
        assert row["shape"] == [4, 64, 64, grid, grid, 32, 32]
        assert row["device"] == "NVIDIA A100-PCIE-40GB" and not any(row["allow_tf32"].values())
        assert row["execution_mode"] == "cudagraph" and row["apply_gelu"]
        assert row["dispatch"] == DISPATCH and row["max_rel_l2"] < 1e-5
        for name in ("bridge", "baseline"):
            times = row[name]
            assert len(times["samples_ms"]) == 7
            assert times["median_ms"] == statistics.median(times["samples_ms"])
    b, c, _, h, w, kh, kw = group[0]["shape"]
    spatial = b * c * h * w * 4
    spectrum = b * c * h * (w // 2 + 1) * 8
    columns = b * c * kw * h * 8
    mode_count = 2 * kh * kw
    packed = b * c * mode_count * 8
    spectral_weights = mode_count * c * c * 8
    projection_weights = c * c * 4
    bias = c * 4
    ledger = [
        ("width R2C", spatial, spectrum),
        ("gather retained columns", columns, columns),
        ("height forward C2C", columns, columns),
        ("gather retained height bands", packed, packed),
        ("selected-mode channel product", packed + spectral_weights, packed),
        ("spatial 1x1 projection", spatial + projection_weights, spatial),
        ("zero inverse height workspace", 0, columns),
        ("scatter retained height bands", packed, packed),
        ("height inverse C2C", columns, columns),
        ("zero inverse width workspace", 0, spectrum),
        ("scatter retained columns", columns, columns),
        ("width C2R", spectrum, spatial),
        ("normalize, add skip and bias, apply GELU", 2 * spatial + bias, spatial),
    ]
    logical_bytes = sum(read + write for _, read, write in ledger)
    estimated_flops = {
        "pair_of_width_R2C_C2R": 2 * 2.5 * b * c * h * w * math.log2(w),
        "pair_of_height_C2C": 2 * 5 * b * c * kw * h * math.log2(h),
        "complex_product": 8 * b * mode_count * c * c,
        "projection": 2 * b * h * w * c * c,
        "normalization_skip_bias": 3 * b * c * h * w,
    }
    work = sum(estimated_flops.values())
    intensity = work / logical_bytes
    median_ms = {
        name: statistics.median(r[name]["median_ms"] for r in group)
        for name in ("baseline", "bridge")
    }
    seconds = median_ms["bridge"] * 1e-3
    return {
        "shape_B_Cin_Cout_H_W_Kh_Kw": group[0]["shape"],
        "median_of_replicate_medians_ms": median_ms,
        "ratio_of_median_latencies": median_ms["baseline"] / median_ms["bridge"],
        "max_rel_l2_over_replicates": max(r["max_rel_l2"] for r in group),
        "operator_boundary_ledger": [
            {"stage": name, "read_bytes": read, "write_bytes": write} for name, read, write in ledger
        ],
        "logical_bytes": logical_bytes,
        "effective_TB_s": logical_bytes / seconds / 1e12,
        "percent_nominal_bandwidth": 100 * logical_bytes / seconds / NOMINAL_BANDWIDTH,
        "estimated_FLOPs_excluding_GELU": estimated_flops,
        "estimated_work_GFLOP": work / 1e9,
        "estimated_FLOP_per_byte": intensity,
        "nominal_ridge_FLOP_per_byte": NOMINAL_FP32 / NOMINAL_BANDWIDTH,
        "bandwidth_side_TFLOP_s": NOMINAL_BANDWIDTH * intensity / 1e12,
        "analytical_roof_TFLOP_s": min(NOMINAL_FP32, NOMINAL_BANDWIDTH * intensity) / 1e12,
        "effective_TFLOP_s": work / seconds / 1e12,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-from", type=Path, help="Extract recorded event samples from a full664/raw/core_broad_union directory")
    args = parser.parse_args()
    if args.extract_from:
        output = extract(args.extract_from)
    else:
        rows = json.loads(Path(__file__).with_name("events.json").read_text())
        output = {"nominal_TB_s": NOMINAL_BANDWIDTH / 1e12, "nominal_FP32_TFLOP_s": NOMINAL_FP32 / 1e12,
                  "cases": [evaluate(rows, grid) for grid in (512, 1024)]}
    print(json.dumps(output, indent=2))
