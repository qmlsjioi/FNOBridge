"""Compute complete-layer analytical rooflines for the Fig. 4(a) A100 sweep."""

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
SHAPE = ("batch_size", "in_channels", "out_channels", "height", "width", "modes")
PEAK_TFLOP_S = 19.5
PEAK_TB_S = 1.555
RIDGE = PEAK_TFLOP_S / PEAK_TB_S


def shape_key(row):
    return tuple(int(row[k]) for k in SHAPE)


def manifest():
    with (HERE.parents[1] / "per_configuration.csv").open() as f:
        rows = list(csv.DictReader(f))
    indexed = {shape_key(row): row for row in rows}
    assert len(rows) == len(indexed) == 664
    return indexed


def layer_model(shape, dispatch):
    b, ci, co, h, w, k = shape
    half = w // 2 + 1
    modes = 2 * k * k
    real_in, real_out = (4 * b * c * h * w for c in (ci, co))
    full_in, full_out = (8 * b * c * h * half for c in (ci, co))
    cols_in, cols_out = (8 * b * c * h * k for c in (ci, co))
    packed_in, packed_out = (8 * b * c * modes for c in (ci, co))
    gather = dispatch["runtime_gather_impl"]
    scatter = dispatch["runtime_scatter_impl"]
    assert dispatch["runtime_spectral_mul_impl"] in {"gemm", "bsmall", "cublaslt_strided", "gemv_bs1_oc2_cg_u8"}
    assert dispatch["resolved_skip_conv_impl"] in {"mm_out", "cudnn_out_fused_bias"}
    # Input and output buffers of each call count once per access. The forward
    # and inverse 2D transforms use distinct channel counts for unequal widths.
    forward_bytes = real_in + full_in + 2 * packed_in
    forward_columns = half
    if gather != "tiled32x8":
        assert gather in {"separable_width_r2c_pruned_height_c2c", "separable_width_r2c_tiled_columns_pruned_height_c2c"}
        forward_columns = k
        forward_bytes += 4 * cols_in  # gather columns and transform them in place

    inverse_columns = half
    inverse_bytes = full_out + real_out  # final C2R read and write
    if scatter == "separable_pruned_height_width_c2r":
        assert dispatch["runtime_inverse_backend"] == "separable_fft_fused_tail"
        inverse_columns = k
        # Clear height buffer, scatter modes, inverse height FFT, clear width
        # buffer, and scatter columns before the final width C2R.
        inverse_bytes += 5 * cols_out + 2 * packed_out + full_out
    else:
        assert dispatch["runtime_inverse_backend"] == "cufft_c2r"
        if scatter == "memset_scatter":
            inverse_bytes += full_out + 2 * packed_out
        elif scatter == "zero_full":
            inverse_bytes += packed_out + full_out
        elif scatter == "zero_mode_slab":
            inverse_bytes += packed_out + cols_out
        else:
            raise ValueError(f"Unsupported inverse scatter: {scatter}")

    product_bytes = packed_in + 8 * modes * ci * co + packed_out
    projection_bytes = real_in + 4 * ci * co + real_out
    endpoint_bytes = 3 * real_out + 4 * co  # read spectral output, skip, bias; write GELU
    traffic = forward_bytes + product_bytes + projection_bytes + inverse_bytes + endpoint_bytes

    width_flops = 2.5 * b * (ci + co) * h * w * math.log2(w)
    height_flops = 5 * b * h * (ci * forward_columns + co * inverse_columns) * math.log2(h)
    product_flops = 8 * b * modes * ci * co
    projection_flops = 2 * b * h * w * ci * co
    endpoint_flops = 3 * b * co * h * w  # scale and two adds; omit GELU arithmetic
    work = width_flops + height_flops + product_flops + projection_flops + endpoint_flops
    return work, traffic


def calculate():
    published = manifest()
    groups = defaultdict(list)
    with (HERE / "samples.csv").open() as f:
        for sample in csv.DictReader(f):
            groups[shape_key(sample)].append(sample)
    assert groups.keys() == published.keys()
    results = []
    for shape, replicates in sorted(groups.items()):
        assert [int(r["replicate"]) for r in replicates] == [0, 1]
        expected = published[shape]
        ratios = json.loads(expected["per_replicate_speedups"])
        medians = []
        for rep, row in enumerate(replicates):
            assert row["measurement_source"] == expected["measurement_source"]
            for field in row:
                if field.startswith(("runtime_", "resolved_")) or field in {"delegate_backend_family", "overlap_skip"}:
                    assert row[field] == replicates[0][field]
            times = json.loads(row["fnobridge_samples_ms"])
            assert len(times) == 7 and min(times) > 0 and int(row["replays_per_sample"]) > 0
            assert float(row["max_relative_l2_error"]) <= 5e-8
            median = statistics.median(times)
            assert math.isclose(float(row["baseline_median_ms"]) / median, ratios[rep], rel_tol=1e-9)
            medians.append(median)
        ms = statistics.mean(medians)
        work, traffic = layer_model(shape, replicates[0])
        intensity = work / traffic
        roof = min(PEAK_TFLOP_S, PEAK_TB_S * intensity)
        achieved = work / (ms * 1e9)
        results.append({
            **dict(zip(SHAPE, shape)), "forward_ms": ms, "estimated_flops": work,
            "logical_bytes": traffic, "flop_per_byte": intensity, "effective_tflop_s": achieved,
            "modeled_roof_tflop_s": roof, "fraction_of_modeled_roof": achieved / roof,
            "roofline_side": "bandwidth" if intensity < RIDGE else "compute",
        })
    return results


if __name__ == "__main__":
    results = calculate()
    with (HERE / "per_configuration.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for side in ("bandwidth", "compute"):
        group = [r for r in results if r["roofline_side"] == side]
        print(f"{side}: {len(group)} configurations")
        for field in ("flop_per_byte", "effective_tflop_s", "modeled_roof_tflop_s", "fraction_of_modeled_roof"):
            print(f"  {field}, median: {statistics.median(r[field] for r in group):.6f}")
