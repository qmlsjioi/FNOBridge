"""Estimate a Darcy block's roofline from library and layout-kernel boundaries."""
import argparse
import json
import math
from pathlib import Path


def analyze(measurement):
    batch, channels, height, width = measurement["shape"]
    kh, kw = measurement["modes"]
    if measurement["policy"] != "sep_both":
        raise ValueError("This ledger describes only the frozen Darcy schedule with both transforms pruned.")
    assert (batch, channels, height, width, kh, kw) == (4, 32, 94, 94, 12, 12)
    half = width // 2 + 1
    planes = batch * channels
    spatial = 4 * planes * height * width
    full = 8 * planes * height * half
    columns = 8 * planes * height * kw
    modes = 2 * kh * kw
    packed = 8 * planes * modes
    weights = 8 * modes * channels ** 2
    skip_weights, bias = 4 * channels ** 2, 4 * channels
    ledger = []

    def stage(name, read, write):
        ledger.append(dict(stage=name, read_bytes=read, write_bytes=write))

    stage("width R2C", spatial, full)
    stage("gather retained columns", columns, columns)
    stage("height forward C2C on retained columns", columns, columns)
    stage("gather two retained height bands", packed, packed)
    stage("complex batched GEMM", packed + weights, packed)
    stage("spatial 1x1 projection", spatial + skip_weights, spatial)
    stage("zero height-transform workspace", 0, columns)
    stage("scatter height bands", packed, packed)
    stage("height inverse C2C on retained columns", columns, columns)
    stage("zero width-transform workspace", 0, full)
    stage("scatter retained columns", columns, columns)
    stage("width C2R", full, spatial)
    stage("normalize and add skip and bias", 2 * spatial + bias, spatial)
    stage("save transposed skip weights for backward", skip_weights, skip_weights)
    stage("save channels-last input for backward", spatial, spatial)
    stage("exact GELU", spatial, spatial)
    # Radix-based FFT approximation. Count complex MACs as 8 real FLOPs,
    # real MACs as 2. Exclude GELU transcendental work from the estimate.
    width_fft = 2.5 * planes * height * width * math.log2(width)
    height_fft = 5 * planes * height * math.log2(height)
    flops = {
        "forward_fft_estimate": width_fft + height_fft * kw,
        "inverse_fft_estimate": width_fft + height_fft * kw,
        "spectral_product": 8 * batch * modes * channels ** 2,
        "pointwise_projection": 2 * batch * height * width * channels ** 2,
        "scale_skip_bias": 3 * planes * height * width,
    }
    traffic = sum(row["read_bytes"] + row["write_bytes"] for row in ledger)
    total_flops = sum(flops.values())
    bandwidth = 1.555e12  # A100 PCIe 40GB, nominal HBM bandwidth in bytes/s
    compute_peak = 19.5e12  # nominal strict FP32, FLOPs/s
    seconds = measurement["median_ms"]["fnobridge"] / 1e3
    transfer_s, compute_s = traffic / bandwidth, total_flops / compute_peak
    return dict(shape=measurement["shape"], policy=measurement["policy"], ledger=ledger,
                logical_traffic_bytes=traffic, estimated_flops_by_operation=flops,
                flops_per_byte=total_flops/traffic, ridge_flops_per_byte=compute_peak/bandwidth,
                bandwidth_peak_GB_s=bandwidth/1e9, fp32_peak_TFLOP_s=compute_peak/1e12,
                modeled_transfer_us=transfer_s*1e6, modeled_compute_us=compute_s*1e6,
                measured_us=seconds*1e6, effective_logical_GB_s=traffic/seconds/1e9,
                fraction_of_modeled_roof=max(compute_s, transfer_s)/seconds,
                scope="Logical traffic at kernel/library interfaces. Each distinct tensor region touched is counted once per read or write per operator. Includes explicit zeroing, rearrangement and saved training state. Cache reuse, library-internal passes and workspaces are unmeasured. FFT FLOPs are estimates; GELU transcendental operations are excluded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.measurement.read_text())), indent=2))
