"""Check the three-arm Darcy training and activated-layer measurements without a GPU."""
import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median


def verify(directory):
    def load(name):
        return json.loads((directory / name).read_text())

    protocol = load("protocol.json")
    summary = load("summary.json")
    checks = load("correctness.json")
    arms = ("cuda_libraries_training", "fnobridge_training", "sep_both")
    phases = ("forward_ms", "backward_ms")
    orders = protocol["backend_orders"]
    assert list(map(tuple, orders)) == list(itertools.permutations(arms))
    assert protocol["candidate_policies"] == ["sep_both"]
    assert (protocol["trials"], protocol["batches_of_samples"], protocol["pairs_per_sample"]) == (6, 11, 10)
    assert protocol["audit"]["checks_with_foreign_processes"] == 0
    assert protocol["audit"]["checks"] == protocol["audit"]["background_checks"] + 38
    expected = set(itertools.product(range(6), arms, range(11), range(10)))
    values = defaultdict(list)
    with (directory / "raw_pairs.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            arm = row["backend"]
            trial, sample, repeat = [int(row[k]) for k in ("trial", "sample", "repeat")]
            expected.remove((trial, arm, sample, repeat))
            assert orders[trial][int(row["position"])] == arm
            for phase in phases:
                ms = float(row[phase])
                assert math.isfinite(ms) and ms > 0
                values[trial, arm, sample, phase].append(ms)
    assert not expected
    with (directory / "sample_means.csv").open(newline="") as handle:
        remaining = set(values)
        for row in csv.DictReader(handle):
            for phase in phases:
                key = (int(row["trial"]), row["backend"], int(row["sample"]), phase)
                remaining.remove(key)
                assert math.isclose(float(row[phase]), fmean(values[key]), rel_tol=1e-12)
        assert not remaining
    for phase in phases:
        medians = {arm: median(fmean(values[trial, arm, sample, phase])
                               for trial in range(6) for sample in range(11)) for arm in arms}
        for arm in arms:
            for metric, result in (("median_ms", medians[arm]),
                                   ("speedup_over_vendor", medians[arms[0]] / medians[arm]),
                                   ("speedup_over_previous", medians[arms[1]] / medians[arm])):
                assert math.isclose(summary[phase][metric][arm], result, rel_tol=1e-12)
        print(phase, medians)
    names = {"output", "input_gradient", *protocol["state_sha256"]}
    assert len(names) == 24
    assert set(checks) == {arm + suffix for arm in arms for suffix in ("", "_after_timing")}
    errors = []
    for check in checks.values():
        assert set(check) == names
        for row in check.values():
            assert row["passed"] and 0 <= row["rel_l2"] <= protocol["threshold"]
            assert 0 <= row["max_abs"] < math.inf
            errors.append(row["rel_l2"])
    block = load("block.json")
    assert block["policy"] == "sep_both" and block["source_sha256"] == protocol["x_sha256"]
    assert (block["shape"], block["modes"], block["block_index"]) == ([4, 32, 94, 94], [12, 12], 0)
    for arm, samples in block["raw_sample_means_ms"].items():
        assert len(samples) == 66 and all(0 < x < math.inf for x in samples)
        assert block["relative_l2"][arm] <= protocol["threshold"]
        assert math.isclose(median(samples), block["median_ms"][arm], rel_tol=1e-12)
    assert math.isclose(block["median_ms"]["cuda_libraries"] / block["median_ms"]["fnobridge"],
                        block["speedup"], rel_tol=1e-12)
    print(f"Verified 1,980 paired replays, {len(errors)} tensor checks, maximum relative L2 {max(errors):.6g}, "
          f"and the activated first layer ({block['speedup']:.4f}x).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
