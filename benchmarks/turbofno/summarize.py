"""Verify and summarize the fixed A100 full-layer TurboFNO comparison."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory


BACKENDS = ("turbofno", "fnobridge")
HEIGHTS = (128, 256, 512)
SHAPES = set(itertools.product((1, 2, 4, 8, 16), HEIGHTS, (16, 32, 64, 128), (64, 128)))
METRICS = tuple(f"{stage}_{metric}" for stage in ("spectral", "native_complex", "output")
                for metric in ("rel_l2", "max_abs"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def check_protocol(protocol, manifest):
    for key, expected in {
        "indices": None, "seed_base": 20261207, "trials": 2, "samples": 7, "target_ms": 50.0,
        "threshold": 1e-4, "backend_ids": {"turbofno": 0, "fnobridge": 2},
        "tf32": False, "cuda_graph": True, "oracle_selection": False, "kernel_512_repaired": False,
    }.items():
        value = protocol[key]
        type_matches = finite_number(value) if key == "target_ms" else type(value) is type(expected)
        require(type_matches and value == expected, f"unexpected protocol {key}={value!r}")
    require(all(type(value) is int for value in protocol["backend_ids"].values()), "invalid backend IDs")
    for key in ("host", "device", "gpu_uuid", "torch", "cuda", "cudnn", "triton", "contract",
                "adapter", "baseline", "ours", "reference", "timing", "results_policy"):
        require(protocol[key], f"missing protocol value for {key}")
    require("A100" in protocol["device"] and protocol["gpu_uuid"].startswith("GPU-")
            and "," not in protocol["gpu_uuid"],
            "expected a single A100 GPU UUID")
    for key in ("manifest_sha256", "source_sha256", "lib_sha256", "py_shim_sha256"):
        require(re.fullmatch("[a-f0-9]{64}", protocol[key]), f"invalid protocol {key}")
    shapes = protocol["cases"]
    require(all(isinstance(shape, list) and len(shape) == 4 and
                all(type(dim) is int for dim in shape) for shape in shapes), "malformed manifest")
    require(len(shapes) == 120 and set(map(tuple, shapes)) == SHAPES,
            "protocol does not contain the fixed 120 unique configurations")
    if manifest is not None:
        data = manifest.read_bytes()
        require(sha256(data) == protocol["manifest_sha256"], "source manifest SHA-256 mismatch")
        require(json.loads(data) == shapes, "source manifest shape order mismatch")


def timing_medians(rows):
    expected = set(itertools.product(BACKENDS, range(2), range(7)))
    stamps = {arm: [] for arm in BACKENDS}
    repeats = set()
    for item in rows:
        arm, trial, sample = item["backend"], item["trial"], item["sample"]
        key = (arm, trial, sample)
        require(type(trial) is int and type(sample) is int and key in expected,
                f"duplicate or unexpected sample {key}")
        expected.remove(key)
        order = BACKENDS if trial == 0 else BACKENDS[::-1]
        require(type(item["position"]) is int and item["position"] == order.index(arm),
                f"wrong backend position for {key}")
        require(type(item["repeats"]) is int and 5 <= item["repeats"] <= 400,
                f"invalid repeats for {key}")
        repeats.add(item["repeats"])
        ms = item["ms"]
        require(finite_number(ms) and ms > 0, f"invalid replay latency for {key}")
        stamps[arm].append(ms)
    require(not expected, f"missing {len(expected)} timing samples")
    require(len(repeats) == 1, "arms and trials must share one repetition count")
    return {arm: statistics.median(values) for arm, values in stamps.items()}


def check_accuracy(checks, threshold):
    require(set(checks) == set(BACKENDS), "missing or unexpected accuracy backend")
    for arm, check in checks.items():
        values = [check[key] for key in METRICS]
        require(all(v is None or (finite_number(v) and v >= 0) for v in values),
                f"{arm} errors must be nonnegative numbers or null")
        finite = all(v is not None for v in values)
        passed = finite and all(check[key] <= threshold for key in METRICS if key.endswith("_rel_l2"))
        require(check["finite"] is finite, f"{arm} finite flag disagrees with error metrics")
        require(check["passed"] is passed, f"{arm} passed flag disagrees with error metrics")


def check_audits(audits, gpu_uuid):
    require([item["stage"] for item in audits] == ["begin", "trial_0", "trial_1", "end"],
            "GPU audit stages are incomplete or out of order")
    pid = audits[0]["benchmark_pid"]
    require(type(pid) is int and pid > 0, "invalid benchmark PID")
    previous_time = 0
    for item in audits:
        require(item["gpu_uuid"] == gpu_uuid, "GPU UUID changed")
        require(type(item["benchmark_pid"]) is int and item["benchmark_pid"] == pid,
                "benchmark PID changed within a case")
        require(isinstance(item["seen"], list) and item["foreign"] == [] and
                all(type(p) is int and p == pid for p in item["seen"]),
                f"foreign PID or malformed process list at {item['stage']}")
        timestamp = item["time_unix"]
        require(finite_number(timestamp) and timestamp > 0 and timestamp >= previous_time,
                "GPU audit time is invalid or moved backwards")
        previous_time = timestamp


def aggregate(rows):
    groups = []
    for height in ("all", *HEIGHTS):
        by_height = [row for row in rows if height == "all" or row["H"] == height]
        for name, status in (("all", None), ("both_validation_pass", True), ("either_failed", False)):
            subset = [r for r in by_height if status is None or r["both_passed"] == status]
            ratios = [r["runtime_ratio"] for r in subset]
            groups.append(dict(H=height, group=name, count=len(ratios),
                               geometric_mean=statistics.geometric_mean(ratios) if ratios else None,
                               minimum=min(ratios, default=None), maximum=max(ratios, default=None),
                               fnobridge_wins=sum(v > 1 for v in ratios)))
    return groups


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(run_dir, out_dir, manifest):
    protocol_data = (run_dir / "protocol.json").read_bytes()
    protocol = json.loads(protocol_data)
    check_protocol(protocol, manifest)
    case_dir = run_dir / "cases"
    paths = sorted(case_dir.glob("*.json"))
    require([path.name for path in paths] == [f"{i:03d}.json" for i in range(120)],
            f"expected cases/000.json through cases/119.json; found {len(paths)} case files")
    marker_path = run_dir / "complete.json"
    if marker_path.exists():
        marker = json.loads(marker_path.read_bytes())
        require(marker["cases"] == 120 and finite_number(marker["time_unix"]) and marker["time_unix"] > 0,
                "invalid complete.json")

    cases, samples, correctness = [], [], []
    audit_count = empty_audits = 0
    case_hashes = {}
    for index, (path, shape) in enumerate(zip(paths, protocol["cases"])):
        try:
            data = path.read_bytes()
            record = json.loads(data)
            seed = protocol["seed_base"] + index
            require(type(record["index"]) is int and record["index"] == index and record["shape"] == shape and
                    all(type(dim) is int for dim in record["shape"]) and
                    type(record["seed"]) is int and record["seed"] == seed,
                    "index, shape or seed disagrees with the ordered manifest")
            require(finite_number(record["elapsed_seconds"]) and record["elapsed_seconds"] > 0,
                    "invalid elapsed_seconds")
            base = dict(index=index, B=shape[0], H=shape[1], W=shape[1], Cin=shape[2], Cout=shape[3], seed=seed)
            medians = timing_medians(record["timings"])
            check_accuracy(record["checks"], protocol["threshold"])
            audits = record["audits"]
            check_audits(audits, protocol["gpu_uuid"])
            audit_count += len(audits)
            empty_audits += sum(not a["seen"] for a in audits)
            case_hashes[path.name] = sha256(data)
            ratio = medians["turbofno"] / medians["fnobridge"]
            require(finite_number(ratio) and ratio > 0, "invalid ratio of median latencies")
            row = dict(**base, turbofno_median_ms=medians["turbofno"], fnobridge_median_ms=medians["fnobridge"],
                       runtime_ratio=ratio)
            for arm in BACKENDS:
                check = record["checks"][arm]
                correctness.append(dict(**base, backend=arm, **{k: check[k] for k in (*METRICS, "finite", "passed")}))
                row[f"{arm}_passed"] = check["passed"]
            row["both_passed"] = all(record["checks"][arm]["passed"] for arm in BACKENDS)
            cases.append(row)
            for item in record["timings"]:
                samples.append(dict(**base, **{k: item[k] for k in
                                              ("backend", "trial", "sample", "position", "repeats", "ms")}))
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

    groups = aggregate(cases)
    verification = {
        "coverage": {"expected": 120, "timed": len(cases), "samples": len(samples),
                     "both_passed": sum(row["both_passed"] for row in cases),
                     "either_failed": sum(not row["both_passed"] for row in cases),
                     "complete_marker_present": marker_path.exists()},
        "gpu_audit": {"recorded_checks": audit_count, "checks_with_foreign_pids": 0,
                      "empty_process_lists": empty_audits,
                      "background_monitor": "The producer aborts on foreign PIDs or errors during 1 s polling. "
                                            "Only the four named checks per case are persisted and verified here."},
        "accuracy": {}, "groups": groups,
        "protocol": {k: v for k, v in protocol.items() if k != "cases"},
        "protocol_sha256": sha256(protocol_data),
        "manifest_bytes_verified": manifest is not None,
        "case_file_sha256": case_hashes,
        "statistics": {"per_backend": "Median of all 14 CUDA event samples (7 per trial, 2 reversed trials), "
                                      "each in ms per complete graph replay.",
                       "runtime_ratio": "TurboFNO median ms / FNOBridge median ms, paired by configuration.",
                       "group_aggregation": "Unweighted geometric mean over configuration ratios; win means ratio > 1.",
                       "validation": "Both backends must have finite metrics and each of three rel-L2 errors <= 1e-4.",
                       "failed_cases": "Recorded latencies are runtime-only when either backend fails validation."},
    }
    for arm in BACKENDS:
        checks = [r for r in correctness if r["backend"] == arm]
        verification["accuracy"][arm] = {
            "passed": sum(r["passed"] for r in checks), "failed": sum(not r["passed"] for r in checks),
            "nonfinite_cases": sum(not r["finite"] for r in checks),
            "maximum_finite_metrics": {key: max((r[key] for r in checks if r[key] is not None), default=None)
                                       for key in METRICS},
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {"per_configuration.csv": cases, "raw_samples.csv": samples,
              "correctness.csv": correctness, "group_summary.csv": groups}
    with TemporaryDirectory(dir=out_dir) as temp:
        stage = Path(temp)
        for name, rows in tables.items():
            write_csv(stage / name, rows)
        verification["csv_sha256"] = {name: sha256((stage / name).read_bytes()) for name in tables}
        (stage / "verification.json").write_text(json.dumps(verification, indent=2, allow_nan=False) + "\n")
        for name in (*tables, "verification.json"):
            (stage / name).replace(out_dir / name)
    return verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out-dir", type=Path, help="default: RUN_DIR")
    parser.add_argument("--manifest", type=Path, help="compare source bytes and shape order (default: RUN_DIR/manifest.json if present)")
    args = parser.parse_args()
    manifest = args.manifest
    if manifest is None and (args.run_dir / "manifest.json").is_file():
        manifest = args.run_dir / "manifest.json"
    try:
        result = summarize(args.run_dir, args.out_dir or args.run_dir, manifest)
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    print(json.dumps({"coverage": result["coverage"], "all_heights": result["groups"][:3]}, indent=2))


if __name__ == "__main__":
    main()
