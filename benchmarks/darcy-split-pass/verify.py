"""Independently check every published CUDA event interval and per-tensor error."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import fmean, median


def rows(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def main(directory):
    arms = ("cuda_libraries_training", "fnobridge_training")
    phases = ("forward", "backward")
    protocol = json.loads((directory / "protocol.json").read_text())
    audit = protocol["audit"]
    check(audit["checks_with_foreign_processes"] == 0 and audit["background_checks"] > 0
          and audit["checks"] == audit["background_checks"] + 10, "GPU audits")
    check((protocol["trials"], protocol["batches_of_samples"], protocol["pairs_per_sample"]) == (2, 11, 10),
          "sampling protocol")
    expected = set(itertools.product(range(2), arms, range(11), range(10)))
    samples = {}
    for r in rows(directory / "raw_pairs.csv"):
        trial, arm, sample, repeat = int(r["trial"]), r["backend"], int(r["sample"]), int(r["repeat"])
        expected.remove((trial, arm, sample, repeat))
        check(int(r["position"]) == (arms if trial == 0 else arms[::-1]).index(arm), "arm order")
        for phase in phases:
            ms = float(r[phase + "_ms"])
            check(math.isfinite(ms) and ms > 0, "CUDA event time")
            samples.setdefault((arm, phase, trial, sample), []).append(ms)
    check(not expected, "missing performance samples")
    summaries = rows(directory / "summary.csv")
    check(len(summaries) == 2 and {r["phase"] for r in summaries} == set(phases), "missing phase")
    for r in summaries:
        medians = [median(fmean(samples[arm, r["phase"], t, s])
                          for t in range(2) for s in range(11)) for arm in arms]
        for name, value in zip(("cuda_libraries_ms", "fnobridge_ms", "speedup"),
                               [*medians, medians[0]/medians[1]]):
            check(math.isclose(float(r[name]), value, rel_tol=1e-12), (name, value))
        print(r["phase"], *medians, medians[0]/medians[1])
    names = {"output", "input_gradient", *protocol["state_sha256"]}
    check(len(names) == 24, "expected 22 logical parameter gradients")
    expected = set(itertools.product(arms, ("before", "after"), names))
    errors = []
    for r in rows(directory / "correctness.csv"):
        expected.remove((r["backend"], r["when"], r["tensor"]))
        rel, max_abs = float(r["rel_l2"]), float(r["max_abs"])
        check(0 <= rel <= 1e-4 and 0 <= max_abs < math.inf and r["passed"] == "True", r["tensor"])
        errors.append(rel)
    check(not expected, "missing numerical checks")
    print(f"Verified 440 timed pairs, 96 numerical checks, max relative L2 {max(errors):.6g}, "
          f"{audit['checks']} GPU process checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
