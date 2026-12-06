"""Validate the complete model experiment and export latency and equivalence tables."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def verify(root, output):
    rows, validation = [], []
    for exp in sorted(root.glob("formal_*")):
        summaries = json.loads((exp / "complete.json").read_text())
        args = json.loads((exp / "protocol.json").read_text())["args"]
        assert args["data"] == "DaRUS 164693" and args["grid"] == 64 and args["modes"] == 12
        assert sorted(s["batch"] for s in summaries) == sorted(args["batches"])
        for summary in summaries:
            batch = summary["batch"]
            case = exp / f"B{batch}_N64"
            raw = list(csv.DictReader((case / "raw.csv").open()))
            arms = args["arms"]
            phases = ["forward", "backward", "training"]
            assert len(raw) == len(phases) * len(arms) * args["repeats"]
            for phase in phases:
                medians = {}
                for arm in arms:
                    samples = [r for r in raw if r["phase"] == phase and r["arm"] == arm]
                    assert sorted(int(r["repeat"]) for r in samples) == list(range(args["repeats"]))
                    times = [float(r["ms"]) for r in samples]
                    assert all(math.isfinite(t) and t > 0 for t in times)
                    medians[arm] = statistics.median(times)
                    assert medians[arm] == summary["median_ms"][phase][arm]
                rows.append({"batch": batch, "forecast_steps": args["steps"], "phase": phase,
                             **{f"{k}_ms": v for k, v in medians.items()},
                             "speedup_vs_upstream": medians["upstream"] / medians["bridge"],
                             "speedup_vs_packed_cuda": medians["packed_cuda"] / medians["bridge"]})
            grads = json.loads((case / "correctness.json").read_text())
            adam = json.loads((case / "adam_check.json").read_text())
            for arm, values in grads.items():
                active = [v["relative_l2"] for k, v in values.items() if k.startswith(("fc","conv","w"))]
                assert len(active) == 30
                assert len([k for k,v in values.items() if v.get("unused")]) == 8
                assert all(v <= 1e-4 for v in active)
                update = adam[arm]["prediction_after_update"]["relative_l2"]
                assert update <= 1e-4
                validation.append({"batch": batch, "forecast_steps": args["steps"], "arm": arm,
                                   "output_rel_l2": values["output"]["relative_l2"],
                                   "field_gradient_rel_l2": values["input"]["relative_l2"],
                                   "coordinate_gradient_rel_l2": values["grid"]["relative_l2"],
                                   "max_parameter_gradient_rel_l2": max(active),
                                   "post_adam_prediction_rel_l2": update,
                                   "post_adam_loss": adam[arm]["after_loss"]})
    if not rows:
        raise ValueError("no completed formal runs")
    output.mkdir(parents=True, exist_ok=True)
    for filename, records in (("whole_model_latency.csv", rows),
                              ("whole_model_correctness.csv", validation)):
        with (output / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    print(f"Verified {len(rows)} timing rows and {len(validation)} correctness rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    opts = parser.parse_args()
    verify(opts.results, opts.output)
