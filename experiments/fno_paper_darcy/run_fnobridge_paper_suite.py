#!/usr/bin/env python3
"""Run a frozen FNOBridge layer manifest with a reproducible protocol.

Each fixed (B, Cin, Cout, H, W) group is launched in an isolated process and
all K values in that group are measured together.  Replicate zero uses the
manifest backend order; replicate one reverses it.  This makes backend-order
effects visible while retaining the exact same inputs and timing protocol.

The runner is deliberately orchestration-only: it performs no candidate
ranking, online tuning, or per-row best selection.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = REPO_ROOT / "experiments/fno_paper_darcy/benchmark_vendor_library_layer_compare.py"
VENDOR = "vendor_library_reference"


@dataclass(frozen=True)
class ManifestRow:
    schema_version: str
    suite: str
    benchmark_kind: str
    point_id: str
    batch_size: int
    in_channels: int
    out_channels: int
    height: int
    width: int
    modes: int
    backends: tuple[str, ...]
    expected_composition: str
    reuse_predicate: bool
    truncation_predicate: bool
    control_region: str
    source: str
    notes: str

    @property
    def shape_key(self) -> tuple[int, int, int, int, int]:
        return (self.batch_size, self.in_channels, self.out_channels, self.height, self.width)


@dataclass(frozen=True)
class CommandGroup:
    index: int
    suite: str
    batch_size: int
    in_channels: int
    out_channels: int
    height: int
    width: int
    modes: tuple[int, ...]
    backends: tuple[str, ...]
    points: tuple[ManifestRow, ...]

    @property
    def stable_name(self) -> str:
        mode_text = "-".join(str(value) for value in self.modes)
        return (
            f"g{self.index:04d}_b{self.batch_size}_cin{self.in_channels}_cout{self.out_channels}_"
            f"h{self.height}_w{self.width}_k{mode_text}"
        )


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def read_manifest(path: Path) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            backends = tuple(value.strip() for value in raw["backends"].split(";") if value.strip())
            if VENDOR not in backends:
                raise ValueError(f"{raw['point_id']}: vendor reference is missing")
            if len(backends) != len(set(backends)):
                raise ValueError(f"{raw['point_id']}: duplicate backends")
            row = ManifestRow(
                schema_version=raw["schema_version"],
                suite=raw["suite"],
                benchmark_kind=raw["benchmark_kind"],
                point_id=raw["point_id"],
                batch_size=int(raw["batch_size"]),
                in_channels=int(raw["in_channels"]),
                out_channels=int(raw["out_channels"]),
                height=int(raw["height"]),
                width=int(raw["width"]),
                modes=int(raw["modes"]),
                backends=backends,
                expected_composition=raw["expected_composition"],
                reuse_predicate=bool(int(raw["reuse_predicate"])),
                truncation_predicate=bool(int(raw["truncation_predicate"])),
                control_region=raw.get("control_region", ""),
                source=raw.get("source", ""),
                notes=raw.get("notes", ""),
            )
            if row.schema_version != "fnobridge-paper-manifest-v1":
                raise ValueError(f"Unsupported manifest schema: {row.schema_version}")
            if row.benchmark_kind != "layer":
                raise ValueError(
                    f"{row.point_id}: benchmark_kind={row.benchmark_kind!r} is not supported by the layer runner"
                )
            rows.append(row)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    ids = [row.point_id for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Manifest has duplicate point IDs: {path}")
    suites = {row.suite for row in rows}
    if len(suites) != 1:
        raise ValueError(f"One runner invocation expects one suite, found {sorted(suites)}")
    return rows


def group_manifest_rows(
    rows: Iterable[ManifestRow],
    *,
    split_modes_per_command: bool = False,
) -> list[CommandGroup]:
    grouped: dict[tuple[Any, ...], list[ManifestRow]] = {}
    for row in rows:
        key = (*row.shape_key, row.backends)
        if split_modes_per_command:
            key = (*key, row.modes)
        grouped.setdefault(key, []).append(row)
    groups: list[CommandGroup] = []
    for index, (key, point_rows) in enumerate(sorted(grouped.items(), key=lambda item: item[0])):
        if split_modes_per_command:
            batch_size, in_channels, out_channels, height, width, backends, _ = key
        else:
            batch_size, in_channels, out_channels, height, width, backends = key
        ordered_points = tuple(sorted(point_rows, key=lambda row: row.modes))
        modes = tuple(row.modes for row in ordered_points)
        if len(modes) != len(set(modes)):
            raise ValueError(f"Duplicate K values in command group {key}")
        groups.append(
            CommandGroup(
                index=index,
                suite=ordered_points[0].suite,
                batch_size=batch_size,
                in_channels=in_channels,
                out_channels=out_channels,
                height=height,
                width=width,
                modes=modes,
                backends=backends,
                points=ordered_points,
            )
        )
    return groups


def backend_order_for_replicate(backends: Sequence[str], replicate: int) -> tuple[str, ...]:
    values = tuple(backends)
    # Extra replicates may be scheduled only for stability remediation.  Keep
    # the same balanced A/B order instead of introducing a third policy.
    return values if replicate % 2 == 0 else tuple(reversed(values))


def _point_dict(row: ManifestRow) -> dict[str, Any]:
    return {
        "point_id": row.point_id,
        "batch_size": row.batch_size,
        "in_channels": row.in_channels,
        "out_channels": row.out_channels,
        "height": row.height,
        "width": row.width,
        "modes": row.modes,
        "expected_composition": row.expected_composition,
        "reuse_predicate": row.reuse_predicate,
        "truncation_predicate": row.truncation_predicate,
        "control_region": row.control_region,
        "source": row.source,
        "notes": row.notes,
    }


def build_benchmark_command(
    group: CommandGroup,
    *,
    replicate: int,
    python: Path,
    benchmark: Path,
    command_out_dir: Path,
    execution_mode: str,
    warmup: int,
    runs: int,
    target_ms: float,
    min_repeats: int,
    max_repeats: int,
    conditioning_ms: float,
    gpu_clock_conditioning_ms: float,
    steady_warmup_runs: int,
    require_min_free_gb: float,
    native_scatter_impl: str,
    skip_output_compare: bool,
) -> tuple[list[str], tuple[str, ...]]:
    backend_order = backend_order_for_replicate(group.backends, replicate)
    command = [
        str(python),
        str(benchmark),
        "--out-dir",
        str(command_out_dir),
        "--batch-sizes",
        str(group.batch_size),
        "--in-channels",
        str(group.in_channels),
        "--out-channels",
        str(group.out_channels),
        "--fft-shapes",
        f"{group.height}x{group.width}",
        "--modes",
        ",".join(str(value) for value in group.modes),
        "--backends",
        ",".join(backend_order),
        "--execution-mode",
        execution_mode,
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
        "--target-ms",
        str(target_ms),
        "--min-repeats",
        str(min_repeats),
        "--max-repeats",
        str(max_repeats),
        "--conditioning-ms",
        str(conditioning_ms),
        "--gpu-clock-conditioning-ms",
        str(gpu_clock_conditioning_ms),
        "--steady-warmup-runs",
        str(steady_warmup_runs),
        "--require-min-free-gb",
        str(require_min_free_gb),
        "--native-scatter-impl",
        native_scatter_impl,
    ]
    if skip_output_compare:
        command.append("--skip-output-compare")
    return command, backend_order


def _load_status(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _inspect_result(result_json: Path, expected_modes: Sequence[int], expected_backends: Sequence[str]) -> dict[str, Any]:
    payload = json.loads(result_json.read_text(encoding="utf-8"))
    result_keys = {
        (
            int(row["batch_size"]),
            int(row["in_channels"]),
            int(row["out_channels"]),
            int(row["height"]),
            int(row["width"]),
            int(row["modes"]),
        )
        for row in payload.get("results", [])
    }
    backend_errors: list[dict[str, Any]] = []
    for row in payload.get("results", []):
        for backend in expected_backends:
            backend_row = row.get("backends", {}).get(backend, {})
            if "timing" not in backend_row:
                backend_errors.append(
                    {
                        "modes": int(row["modes"]),
                        "backend": backend,
                        "error": backend_row.get("error", "missing_backend_result"),
                    }
                )
    return {
        "result_rows": len(result_keys),
        "expected_mode_count": len(expected_modes),
        "skipped": payload.get("skipped", []),
        "backend_errors": backend_errors,
        "summary_by_backend": payload.get("summary_by_backend", {}),
    }


def _run_one(
    group: CommandGroup,
    *,
    replicate: int,
    args: argparse.Namespace,
    env: dict[str, str],
) -> dict[str, Any]:
    command_id = f"r{replicate}_{group.stable_name}"
    command_dir = args.out_dir / "raw" / group.suite / command_id
    status_path = command_dir / "status.json"
    existing = _load_status(status_path)
    if existing and existing.get("status") in {"success", "completed_with_point_failures"}:
        result_path = Path(existing.get("result_json", ""))
        if result_path.exists() and not args.force:
            existing = dict(existing)
            existing["resume_action"] = "skipped_existing"
            return existing

    command_dir.mkdir(parents=True, exist_ok=True)
    command, backend_order = build_benchmark_command(
        group,
        replicate=replicate,
        python=args.python,
        benchmark=args.benchmark,
        command_out_dir=command_dir,
        execution_mode=args.execution_mode,
        warmup=args.warmup,
        runs=args.runs,
        target_ms=args.target_ms,
        min_repeats=args.min_repeats,
        max_repeats=args.max_repeats,
        conditioning_ms=args.conditioning_ms,
        gpu_clock_conditioning_ms=args.gpu_clock_conditioning_ms,
        steady_warmup_runs=args.steady_warmup_runs,
        require_min_free_gb=args.require_min_free_gb,
        native_scatter_impl=args.native_scatter_impl,
        skip_output_compare=args.skip_output_compare,
    )
    base_status: dict[str, Any] = {
        "schema_version": "fnobridge-suite-command-status-v1",
        "command_id": command_id,
        "suite": group.suite,
        "group_index": group.index,
        "replicate": replicate,
        "backend_order": list(backend_order),
        "points": [_point_dict(row) for row in group.points],
        "command": command,
        "command_shell": shlex.join(command),
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
        "hostname": os.uname().nodename,
        "started_at": _utc_now(),
        "status": "dry_run" if args.dry_run else "running",
    }
    _atomic_write_json(status_path, base_status)
    if args.dry_run:
        return base_status

    stdout_path = command_dir / "stdout.log"
    stderr_path = command_dir / "stderr.log"
    start = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=str(args.launch_cwd),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=None if args.timeout_seconds <= 0 else args.timeout_seconds,
            check=False,
        )
        stdout_path.write_text(completed.stdout, encoding="utf-8")
        stderr_path.write_text(completed.stderr, encoding="utf-8")
        status = dict(base_status)
        status.update(
            {
                "finished_at": _utc_now(),
                "elapsed_seconds": time.monotonic() - start,
                "returncode": completed.returncode,
                "stdout_log": str(stdout_path.resolve()),
                "stderr_log": str(stderr_path.resolve()),
            }
        )
        if completed.returncode != 0:
            status["status"] = "process_failed"
            status["error"] = f"benchmark exited with status {completed.returncode}"
        else:
            result_paths = sorted(command_dir.glob("vendor_library_layer_compare_*.json"))
            csv_paths = sorted(command_dir.glob("vendor_library_layer_compare_*.csv"))
            if len(result_paths) != 1 or len(csv_paths) != 1:
                status["status"] = "result_missing"
                status["error"] = (
                    f"expected one result JSON/CSV, found {len(result_paths)} JSON and {len(csv_paths)} CSV"
                )
            else:
                result_json = result_paths[0].resolve()
                status["result_json"] = str(result_json)
                status["result_csv"] = str(csv_paths[0].resolve())
                inspection = _inspect_result(result_json, group.modes, backend_order)
                status["result_inspection"] = inspection
                has_point_failures = bool(inspection["skipped"] or inspection["backend_errors"])
                status["status"] = "completed_with_point_failures" if has_point_failures else "success"
        _atomic_write_json(status_path, status)
        return status
    except subprocess.TimeoutExpired as exc:
        stdout_path.write_text(exc.stdout or "", encoding="utf-8")
        stderr_path.write_text(exc.stderr or "", encoding="utf-8")
        status = dict(base_status)
        status.update(
            {
                "finished_at": _utc_now(),
                "elapsed_seconds": time.monotonic() - start,
                "status": "timeout",
                "error": f"timeout after {args.timeout_seconds} seconds",
                "stdout_log": str(stdout_path.resolve()),
                "stderr_log": str(stderr_path.resolve()),
            }
        )
        _atomic_write_json(status_path, status)
        return status


def _write_shard_summary(
    *,
    args: argparse.Namespace,
    manifest_rows: Sequence[ManifestRow],
    selected_groups: Sequence[CommandGroup],
    statuses: Sequence[dict[str, Any]],
) -> None:
    suffix = f"shard{args.shard_index:02d}-of-{args.num_shards:02d}"
    counts: dict[str, int] = {}
    for status in statuses:
        key = str(status.get("status", "unknown"))
        counts[key] = counts.get(key, 0) + 1
    payload = {
        "schema_version": "fnobridge-suite-run-summary-v1",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "manifest_rows": len(manifest_rows),
        "total_groups": len(
            group_manifest_rows(
                manifest_rows,
                split_modes_per_command=args.split_modes_per_command,
            )
        ),
        "selected_groups": len(selected_groups),
        "replicates": args.replicates,
        "replicate_offset": args.replicate_offset,
        "split_modes_per_command": args.split_modes_per_command,
        "group_indices_filter": args.group_indices,
        "override_backends": args.override_backends,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "status_counts": counts,
        "protocol": {
            "execution_mode": args.execution_mode,
            "warmup": args.warmup,
            "runs": args.runs,
            "target_ms": args.target_ms,
            "min_repeats": args.min_repeats,
            "max_repeats": args.max_repeats,
            "conditioning_ms": args.conditioning_ms,
            "gpu_clock_conditioning_ms": args.gpu_clock_conditioning_ms,
            "steady_warmup_runs": args.steady_warmup_runs,
            "native_scatter_impl": args.native_scatter_impl,
            "skip_output_compare": args.skip_output_compare,
            "tf32": False,
            "backend_order": "forward_then_reverse",
        },
        "updated_at": _utc_now(),
    }
    _atomic_write_json(args.out_dir / f"run_summary_{suffix}.json", payload)
    status_csv = args.out_dir / f"command_status_{suffix}.csv"
    with status_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = (
            "command_id",
            "suite",
            "group_index",
            "replicate",
            "status",
            "returncode",
            "elapsed_seconds",
            "cuda_visible_devices",
            "result_json",
            "result_csv",
            "error",
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for status in statuses:
            writer.writerow({key: status.get(key, "") for key in fieldnames})


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--launch-cwd", type=Path, default=Path("/tmp"))
    parser.add_argument("--cuda-device", type=str, default="0")
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument(
        "--replicate-offset",
        type=int,
        default=0,
        help="Global replicate index for stability-remediation runs (for example 2 for r2/r3).",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--group-indices",
        type=str,
        default="",
        help="Optional comma-separated original group indices for targeted remediation.",
    )
    parser.add_argument("--max-commands", type=int, default=0)
    parser.add_argument(
        "--split-modes-per-command",
        action="store_true",
        help="Launch each K value in its own process for memory-bound remediation.",
    )
    parser.add_argument(
        "--override-backends",
        type=str,
        default="",
        help="Optional comma-separated backend list applied to every manifest row for focused candidate A/B.",
    )
    parser.add_argument("--execution-mode", choices=("cudagraph", "eager"), default="cudagraph")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--target-ms", type=float, default=100.0)
    parser.add_argument("--min-repeats", type=int, default=20)
    parser.add_argument("--max-repeats", type=int, default=400)
    parser.add_argument("--conditioning-ms", type=float, default=50.0)
    parser.add_argument("--gpu-clock-conditioning-ms", type=float, default=100.0)
    parser.add_argument("--steady-warmup-runs", type=int, default=1)
    parser.add_argument("--require-min-free-gb", type=float, default=0.0)
    parser.add_argument(
        "--native-scatter-impl",
        choices=(
            "auto",
            "memset_scatter",
            "zero_full",
            "write_low_only",
            "write_low_only_async_reset",
            "zero_mode_slab",
            "zero_mode_slab_ct4",
            "zero_mode_slab_ct16",
            "zero_mode_slab_ct32",
            "zero_mode_slab_split",
        ),
        default="auto",
    )
    parser.add_argument("--timeout-seconds", type=float, default=0.0)
    parser.add_argument("--skip-output-compare", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    args.manifest = args.manifest.resolve()
    args.out_dir = args.out_dir.resolve()
    args.benchmark = args.benchmark.resolve()
    # Do not resolve the virtualenv's ``bin/python`` symlink.  Python uses the
    # invoked venv path to discover pyvenv.cfg; expanding it to the base
    # interpreter silently drops the environment and its CUDA dependencies.
    args.python = args.python.absolute()
    args.launch_cwd = args.launch_cwd.resolve()
    if args.replicates <= 0 or args.replicate_offset < 0:
        raise ValueError("--replicates must be positive")
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Expected 0 <= shard-index < num-shards")
    if not args.benchmark.exists() or not args.python.exists() or not args.launch_cwd.exists():
        raise FileNotFoundError("benchmark, Python interpreter, and launch cwd must exist")

    rows = read_manifest(args.manifest)
    if args.override_backends:
        override_backends = tuple(
            value.strip() for value in args.override_backends.split(",") if value.strip()
        )
        if VENDOR not in override_backends:
            raise ValueError("--override-backends must include vendor_library_reference")
        if len(override_backends) != len(set(override_backends)):
            raise ValueError("--override-backends contains duplicate entries")
        rows = [replace(row, backends=override_backends) for row in rows]
    all_groups = group_manifest_rows(
        rows,
        split_modes_per_command=args.split_modes_per_command,
    )
    groups = [group for group in all_groups if group.index % args.num_shards == args.shard_index]
    if args.group_indices:
        selected_indices = {
            int(value.strip()) for value in args.group_indices.split(",") if value.strip()
        }
        unknown = selected_indices - {group.index for group in all_groups}
        if unknown:
            raise ValueError(f"--group-indices contains unknown groups: {sorted(unknown)}")
        groups = [group for group in groups if group.index in selected_indices]
    if args.max_commands > 0:
        # max-commands counts shape groups, not replicate subprocesses.
        groups = groups[: args.max_commands]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if args.cuda_device:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_device
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + existing_pythonpath if existing_pythonpath else "")

    statuses: list[dict[str, Any]] = []
    for group in groups:
        for replicate in range(args.replicate_offset, args.replicate_offset + args.replicates):
            status = _run_one(group, replicate=replicate, args=args, env=env)
            statuses.append(status)
            _write_shard_summary(
                args=args,
                manifest_rows=rows,
                selected_groups=groups,
                statuses=statuses,
            )
            if args.fail_fast and status.get("status") not in {"success", "dry_run"}:
                raise RuntimeError(f"{status['command_id']} failed: {status.get('error', status['status'])}")

    _write_shard_summary(
        args=args,
        manifest_rows=rows,
        selected_groups=groups,
        statuses=statuses,
    )
    print(
        json.dumps(
            {
                "manifest": str(args.manifest),
                "manifest_rows": len(rows),
                "all_groups": len(all_groups),
                "selected_groups": len(groups),
                "commands_seen": len(statuses),
                "status_counts": {
                    key: sum(status.get("status") == key for status in statuses)
                    for key in sorted({str(status.get("status")) for status in statuses})
                },
                "out_dir": str(args.out_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
