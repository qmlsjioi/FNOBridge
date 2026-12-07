"""Verify the Darcy NVML windows and optionally create the public CSV tables."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory


ARMS = ("direct_cuda", "pytorch_cuda", "fnobridge")
METRICS = ("board_j_per_batch", "board_mean_w", "wall_ms_per_batch", "gpu_ms_per_batch")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(a, b):
    require(math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12), f"Value mismatch: {a} vs {b}")


def load(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def extract(raw):
    require(load(raw / "complete.json") == {"windows": 18, "replicates": 6}, "Incomplete run")
    protocol = load(raw / "protocol.json")
    protocol["calibration"] = load(raw / "iterations.json")
    protocol["graph_state"] = load(raw / "graph_state.json")
    windows, traces, errors = [], [], []
    files = sorted(raw.glob("window_*.json"))
    require(len(files) == 18, "Expected 18 window files")
    for file in files:
        measured = load(file)
        row = measured["result"]
        arm, rep, pos = row["backend"], row["replicate"], row["position"]
        require(file.name == f"window_{rep}_{pos}.json", "Window filename disagrees with record")
        windows.append(row)
        for j, (seconds, watts, temp, pids) in enumerate(measured["telemetry"]):
            require(not pids, "Foreign GPU process recorded")
            traces.append(dict(backend=arm, replicate=rep, position=pos, sample=j, seconds_from_start=seconds,
                               instantaneous_board_w=watts, temperature_c=temp, foreign_compute_count=len(pids)))
    for when in ("before", "after"):
        for arm, vals in load(raw / f"correctness_{when}.json").items():
            for tensor, error in vals.items():
                errors.append(dict(backend=arm, when=when, tensor=tensor, shape="x".join(map(str, error["shape"])),
                                   rel_l2=error["rel_l2"], max_abs=error["max_abs"], passed=error["passed"]))
    return protocol, windows, traces, errors


def calculate(protocol, windows, traces, errors):
    require(protocol["phase"] == "training_forward" and protocol["batch"] == 4 and protocol["layers"] == 4,
            "Workload mismatch")
    for name, expect in (("cuda_graph", True), ("tf32", False), ("cudnn_deterministic", True),
                         ("cudnn_benchmark", False), ("oracle_selection", False)):
        require(protocol[name] is expect, f"Unexpected {name}")
    require(tuple(protocol["ordered_arms"]) == ARMS, "Unexpected backend")
    require(protocol["data"]["sha256"] == "a09fbad6fb56237f7fabd2b4ec956dc72c241bc3be8e51e62951b8cfed8bdac0",
            "Darcy input archive mismatch")
    orders = list(map(tuple, protocol["orders"]))
    require(len(orders) == 6 and set(orders) == set(itertools.permutations(ARMS)), "Unbalanced trial orders")
    state = protocol["graph_state"]
    require(state["input_sha256"] == "9d8ffc26f0b1b294bfc2b724c055ca7c9348b2eb6ddc378e50e969c32fbc9272" and
            state["cotangent_sha256"] == "01faa7f8a51f99d09350adedbd32071543660df3cb214d8211ebc0c7e0165dfb",
            "Input or cotangent fingerprint mismatch")
    types = ("DirectCudaTrainingBackend", "CudaLibrariesTrainingBackend", "DarcyTrainingBlock")
    require(all(state["runtime_types"][a] == [t]*4 for a, t in zip(ARMS, types)), "Backend type mismatch")
    require(len(protocol["sources_sha256"]["native_cudnn.py"]) == 64, "Missing native cuDNN source fingerprint")
    arms = {arm: {} for arm in ARMS}
    for r in windows:
        arm, rep, pos = r["backend"], int(r["replicate"]), int(r["position"])
        require(rep in range(6) and pos in range(3) and orders[rep][pos] == arm, "Unexpected order")
        require(rep not in arms[arm], "Duplicate window")
        arms[arm][rep] = r
        count = int(r["iterations"])
        seconds = float(r["window_s"])
        joules = (int(r["energy_end_mj"]) - int(r["energy_start_mj"])) / 1000
        require(count == protocol["calibration"]["iterations"] and count > 0, "Unequal counts")
        require(math.isfinite(seconds) and seconds >= 1 and joules > 0, "Invalid energy counter or duration")
        equal(joules / count, r["board_j_per_batch"])
        equal(joules / seconds, r["board_mean_w"])
        equal(1000 * seconds / count, r["wall_ms_per_batch"])
        require(0 < float(r["gpu_ms_per_batch"]) <= 1.01 * float(r["wall_ms_per_batch"]), "Invalid CUDA interval")
    require(all(set(data) == set(range(6)) for data in arms.values()), "Missing windows")
    samples = {}
    for v in traces:
        key = (v["backend"], int(v["replicate"]))
        require(int(v["position"]) == int(arms[key[0]][key[1]]["position"]), "Misaligned sample")
        require(int(v["foreign_compute_count"]) == 0, "Foreign GPU process")
        require(math.isfinite(float(v["instantaneous_board_w"])) and float(v["instantaneous_board_w"]) > 0,
                "Invalid instantaneous power")
        samples.setdefault(key, []).append((int(v["sample"]), float(v["seconds_from_start"])))
    require(set(samples) == set(itertools.product(ARMS, range(6))), "Missing telemetry")
    for seq in samples.values():
        seq.sort()
        require(len(seq) >= 3 and [n for n, _ in seq] == list(range(len(seq))) and
                [s for _, s in seq] == sorted(s for _, s in seq), "Incomplete or reordered telemetry")
    expected_tensors = {"output", "input_gradient", *state["state_sha256"]}
    require(len(expected_tensors) == 24, "Expected 22 parameter gradients")
    required_checks = set(itertools.product(ARMS, ("before", "after"), expected_tensors))
    for v in errors:
        required_checks.remove((v["backend"], v["when"], v["tensor"]))
        require(str(v["passed"]) == "True" and 0 <= float(v["rel_l2"]) <= 1e-4
                and 0 <= float(v["max_abs"]) < math.inf, "Numerical validation failure")
    require(not required_checks, "Missing numerical checks")
    summaries = []
    for arm in ARMS:
        row = dict(backend=arm, paired_windows=6)
        for name in METRICS:
            values = [float(arms[arm][i][name]) for i in range(6)]
            row[name] = statistics.median(values)
            row[name + "_min"], row[name + "_max"] = min(values), max(values)
        for base in ARMS[:2]:
            for name, key in (("energy_reduction_pct", "board_j_per_batch"), ("power_change_pct", "board_mean_w"),
                              ("speedup", "wall_ms_per_batch")):
                ratios = [float(arms[arm][i][key]) / float(arms[base][i][key]) for i in range(6)]
                if name == "energy_reduction_pct":
                    values = [100 * (1 - ratio) for ratio in ratios]
                elif name == "power_change_pct":
                    values = [100 * (ratio - 1) for ratio in ratios]
                else:
                    values = [1 / ratio for ratio in ratios]
                field = f"{name}_vs_{base}"
                row[field] = statistics.median(values)
                row[field + "_min"], row[field + "_max"] = min(values), max(values)
        summaries.append(row)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Published data, or raw run when --export is given")
    parser.add_argument("--export", type=Path, help="Destination for independently checked, sanitized tables")
    args = parser.parse_args()
    src = args.directory
    if args.export:
        protocol, windows, traces, errors = extract(src)
        summary = calculate(protocol, windows, traces, errors)
        dest = args.export
        dest.mkdir(parents=True, exist_ok=True)
        tables = {"summary.csv": summary, "windows.csv": windows, "telemetry.csv": traces, "correctness.csv": errors}
        with TemporaryDirectory(dir=dest) as tmp:
            stage = Path(tmp)
            for name, rows in tables.items():
                write_csv(stage / name, rows)
            protocol["csv_sha256"] = {name: hashlib.sha256((stage / name).read_bytes()).hexdigest() for name in tables}
            protocol["coverage"] = dict(windows=len(windows), telemetry=len(traces), tensor_checks=len(errors), foreign_pids=0)
            (stage / "protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
            for name in (*tables, "protocol.json"):
                (stage / name).replace(dest / name)
    else:
        protocol = load(src / "protocol.json")
        for name, fingerprint in protocol["csv_sha256"].items():
            require(hashlib.sha256((src / name).read_bytes()).hexdigest() == fingerprint, f"SHA-256 mismatch: {name}")
        windows, traces, errors = [csv_rows(src / name) for name in ("windows.csv", "telemetry.csv", "correctness.csv")]
        summary = calculate(protocol, windows, traces, errors)
        published = csv_rows(src / "summary.csv")
        require(len(published) == 3, "Summary length")
        for actual, original in zip(summary, published):
            require(actual.keys() == original.keys() and actual["backend"] == original["backend"], "Summary schema")
            for key in actual.keys() - {"backend"}:
                equal(actual[key], original[key])
    print(f"Verified {len(windows)} NVML windows, {len(traces)} telemetry samples and {len(errors)} tensor checks.")
    for row in summary:
        print(row["backend"], f'{row["board_j_per_batch"]:.6f} J/batch, {row["board_mean_w"]:.3f} W, '
              f'{row["wall_ms_per_batch"]:.6f} ms/batch, {row["energy_reduction_pct_vs_direct_cuda"]:.3f}% paired energy reduction vs direct CUDA')


if __name__ == "__main__":
    main()
