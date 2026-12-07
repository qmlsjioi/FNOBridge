"""Verify the three-arm full-model Darcy latency experiment using the standard library."""
import argparse
import csv
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ARMS = ("direct_cuda", "pytorch_cuda", "fnobridge")
PHASES = ("forward_ms", "backward_ms")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def equal_ms(actual, reported, detail):
    require(math.isclose(actual, reported, rel_tol=1e-12, abs_tol=0), detail)


def verify_protocol(protocol, audit):
    orders = protocol["orders"]
    require(tuple(protocol["arms"]) == ARMS and
            sorted(map(tuple, orders)) == sorted(itertools.permutations(ARMS)),
            "Expected each of the six backend orders once")
    require((protocol["batch"], protocol["shape"], protocol["modes"]) == (4, [32, 94, 94], [12, 12]),
            "Incorrect Darcy model configuration")
    require((protocol["samples_per_order"], protocol["pairs_per_sample"]) == (11, 10),
            "Incorrect number of samples or repeats")
    require(audit["checks"] >= 2 + 2 * len(orders) * len(ARMS) and
            audit["checks_with_foreign_processes"] == 0 and audit["error"] is None,
            "GPU process audit did not pass")
    block = protocol["native_block"]
    require(block["backend"] == "direct_cuda_vendor_apis" and
            block["fft_interface"] == "cufftExecR2C / cufftExecC2R" and
            block["spectral_gemm"].startswith("cublasCgemmStridedBatched") and
            block["fnobridge_optimizations"] == [], "Incorrect direct spectral baseline")
    skip = block["skip_projection"]
    require(skip["library"] == "cuDNN C API" and skip["math_type"] == "CUDNN_FMA_MATH"
            and protocol["tf32"] is False and skip["version"] == protocol["cudnn"],
            "Incorrect direct cuDNN protocol")
    require(set(skip["stages"]) == {"Forward", "BackwardData", "BackwardFilter"} and
            all(p["id"] >= 0 and p["workspace_bytes"] >= 0 for p in skip["stages"].values()),
            "Incomplete cuDNN plan information")
    return orders


def verify_timings(directory, orders, summary):
    raw_keys = set(itertools.product(range(6), ARMS, range(11), range(10)))
    groups = defaultdict(list)
    with (directory / "raw_pairs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            t, p, a, s, r = (int(row["trial"]), int(row["position"]), row["backend"],
                              int(row["sample"]), int(row["repeat"]))
            key = t, a, s, r
            require(key in raw_keys and 0 <= p < len(ARMS) and orders[t][p] == a,
                    f"Unexpected or duplicate timing record {key}")
            raw_keys.remove(key)
            for phase in PHASES:
                value = float(row[phase])
                require(math.isfinite(value) and value > 0, f"Invalid {phase} at {key}")
                groups[t, a, s, phase].append(value)
    require(not raw_keys, f"Missing {len(raw_keys)} raw event pairs")
    means = {key: statistics.mean(group) for key, group in groups.items()}
    remaining = set(means)
    with (directory / "sample_means.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            t, p, a, s = int(row["trial"]), int(row["position"]), row["backend"], int(row["sample"])
            for phase in PHASES:
                key = t, a, s, phase
                require(key in remaining and 0 <= p < len(ARMS) and orders[t][p] == a,
                        f"Unexpected or duplicate mean {key}")
                equal_ms(means[key], float(row[phase]), f"Wrong sample mean {key}")
                remaining.remove(key)
    require(not remaining, f"Missing {len(remaining)} sample mean values")
    for phase in PHASES:
        medians = {}
        for arm in ARMS:
            per_order = [[means[t, arm, s, phase] for s in range(11)] for t in range(6)]
            observed = summary[phase]["trial_medians_ms"][arm]
            require(len(observed) == 6, f"Missing trial medians for {arm}")
            for t, sample_means in enumerate(per_order):
                equal_ms(statistics.median(sample_means), observed[t], f"Wrong {phase} trial median for {arm}")
            medians[arm] = statistics.median(itertools.chain.from_iterable(per_order))
            equal_ms(medians[arm], summary[phase]["median_ms"][arm], f"Wrong {phase} median for {arm}")
        ratio = medians["direct_cuda"] / medians["fnobridge"]
        equal_ms(ratio, summary[phase]["fnobridge_speedup_vs_direct"], f"Wrong direct CUDA {phase} ratio")
        equal_ms(medians["pytorch_cuda"] / medians["fnobridge"], summary[phase]["fnobridge_speedup_vs_pytorch"],
                 f"Wrong PyTorch CUDA {phase} ratio")
        print(f"{phase}: {medians['direct_cuda']:.6f} / {medians['fnobridge']:.6f} = {ratio:.6f}x vs direct CUDA")


def verify_correctness(checks, protocol):
    shapes = {"fc0.weight": [32, 3], "fc0.bias": [32], "fc1.weight": [128, 32],
              "fc1.bias": [128], "fc2.weight": [1, 128], "fc2.bias": [1]}
    for layer in range(4):
        prefix = f"blocks.{layer}."
        shapes.update({prefix + "weights1": [32, 32, 12, 12], prefix + "weights2": [32, 32, 12, 12],
                       prefix + "skip.weight": [32, 32, 1, 1], prefix + "skip.bias": [32]})
    require(set(protocol["state_sha256"]) == set(shapes), "Missing or unexpected parameter hashes")
    shapes.update(output=[4, 85, 85, 1], input_gradient=[4, 85, 85, 1])
    require(set(checks) == {arm + suffix for arm in ARMS for suffix in ("", "_after_timing")},
            "Missing or unexpected validation runs")
    require(protocol["threshold"] == 1e-4, "Unexpected relative-L2 criterion")
    worst = 0.0
    for run, tensors in checks.items():
        require(tensors.keys() == shapes.keys(), f"Incomplete validation in {run}")
        for name, values in tensors.items():
            err = values["rel_l2"]
            require(values["shape"] == shapes[name] and values["passed"] is True and
                    0 <= err <= protocol["threshold"] and 0 <= values["max_abs"] < math.inf,
                    f"Incorrect numerical validation for {run} {name}")
            worst = max(worst, err)
    return worst


def verify(directory):
    def load(name):
        return json.loads((directory / name).read_text())
    protocol, audit = load("protocol.json"), load("audit_summary.json")
    orders = verify_protocol(protocol, audit)
    verify_timings(directory, orders, load("summary.json"))
    worst = verify_correctness(load("correctness.json"), protocol)
    print(f"Verified 1,980 event pairs, 198 sample means, 144 tensor checks "
          f"(worst relative L2 {worst:.6g}) and {audit['checks']} GPU audits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
