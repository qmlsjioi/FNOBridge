"""Measure paired GPU-board energy for the paper's complete Darcy workloads."""

import argparse
import csv
import ctypes as ct
import gc
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import threading
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.fno_paper_darcy import benchmark_real_apps as infer
from experiments.fno_paper_darcy import benchmark_fnobridge_whole_model_training as train

NAMES = ("cuda_libs", "fnobridge")
POLICY = "cublas_skip_separable_fft"
SEED = 20260720
LR = 1e-4



class ForeignCompute(Exception):
    pass


class ProcessInfo(ct.Structure):
    _fields_ = [("pid", ct.c_uint), ("used_memory", ct.c_ulonglong),
                ("gpu_instance", ct.c_uint), ("compute_instance", ct.c_uint)]


class Board:
    def __init__(self, uuid):
        self.nvml = ct.CDLL("libnvidia-ml.so.1")
        self.handle = ct.c_void_p()
        self.check(self.nvml.nvmlInit_v2())
        self.check(self.nvml.nvmlDeviceGetHandleByUUID(uuid.encode(), ct.byref(self.handle)))

    def check(self, status):
        if status:
            self.nvml.nvmlErrorString.restype = ct.c_char_p
            raise RuntimeError(self.nvml.nvmlErrorString(status).decode())

    def energy(self):
        value = ct.c_ulonglong()
        self.check(self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle, ct.byref(value)))
        return value.value

    def foreign_pids(self):
        info = (ProcessInfo * 128)()
        count = ct.c_uint(len(info))
        self.check(self.nvml.nvmlDeviceGetComputeRunningProcesses_v3(
            self.handle, ct.byref(count), info))
        return [p.pid for p in info[:count.value] if p.pid != os.getpid()]

    def assert_idle(self):
        pids = self.foreign_pids()
        if pids:
            raise ForeignCompute(f"Concurrent compute processes on the selected GPU: {pids}")

    def sample(self):
        watts, temp = ct.c_uint(), ct.c_uint()
        self.check(self.nvml.nvmlDeviceGetPowerUsage(self.handle, ct.byref(watts)))
        self.check(self.nvml.nvmlDeviceGetTemperature(self.handle, 0, ct.byref(temp)))
        return [time.monotonic(), watts.value / 1000, temp.value, self.foreign_pids()]


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_work(fn, count):
    last = None
    for _ in range(count):
        last = fn()
    torch.cuda.synchronize()
    return last


def measure_window(board, fn, count):
    samples = [board.sample()]
    board.assert_idle()
    stop = threading.Event()
    poll_errors = []

    def poll():
        try:
            while not stop.wait(0.5):
                samples.append(board.sample())
        except Exception as exc:
            poll_errors.append(exc)

    sampler = threading.Thread(target=poll, daemon=True)
    sampler.start()
    try:
        torch.cuda.synchronize()
        t0 = time.monotonic()
        e0 = board.energy()
        last = run_work(fn, count)
        e1 = board.energy()
        t1 = time.monotonic()
    finally:
        stop.set()
        sampler.join()
    samples.append(board.sample())
    if poll_errors:
        raise poll_errors[0]
    if any(row[3] for row in samples):
        raise ForeignCompute(f"Overlapping compute PIDs in measurement: {[r for r in samples if r[3]]}")
    if not torch.isfinite(last).all().item() or e1 <= e0:
        raise RuntimeError("Non-finite final output or non-increasing energy counter")
    elapsed = t1 - t0
    joules = (e1 - e0) / 1000
    return {
        "iterations": count, "window_s": elapsed, "energy_start_mj": e0, "energy_end_mj": e1,
        "board_j_per_batch": joules / count, "board_mean_w": joules / elapsed,
        "wall_ms_per_batch": 1000 * elapsed / count, "temperature_start_c": samples[0][2],
        "temperature_end_c": samples[-1][2],
    }, [[round(t - t0, 6), power, temp, pids] for t, power, temp, pids in samples]


def calibration(board, make):
    ms = {}
    for name in NAMES:
        board.assert_idle()
        fn = make(name)
        run_work(fn, 3)
        count = 4
        while True:
            start = time.monotonic()
            run_work(fn, count)
            duration = time.monotonic() - start
            if duration >= 0.8:
                break
            count *= max(2, min(16, math.ceil(0.9 / duration)))
        ms[name] = 1000 * duration / count
        del fn
        gc.collect()
    return ms


def inference_case(batch, x, state):
    config = infer.CONFIGS[0]
    base = infer.CanonicalFNO2d(config).cuda().eval().requires_grad_(False)
    base.load_state_dict(state)
    ref = base(x).detach().clone()
    models = {"cuda_libs": infer.CudaLibrariesModel(base, batch),
              "fnobridge": infer.FNOBridgeModel(base, batch)}
    verification = {}
    for name, model in models.items():
        candidate = model(x)
        result = infer.compare(ref, candidate)
        if not torch.isfinite(candidate).all().item() or result["max_rel_l2"] > 1e-4:
            raise RuntimeError(f"Inference correctness failure: {name}, {result}")
        verification[name] = {"error": result, "dispatch": model.metadata()}
    return lambda name: lambda: models[name](x), verification


def training_case(batch, x, y, state):
    config = train.CONFIGS["darcy_flow"]
    device = torch.device("cuda")
    implementations = dict(zip(NAMES, (train.VENDOR, train.OURS)))
    ref = train.correctness_run(train.TORCH, config, batch, state, x, y, LR, device, POLICY)
    verification = {}
    for name, backend in implementations.items():
        candidate = train.correctness_run(backend, config, batch, state, x, y, LR, device, POLICY)
        metrics = {
            "output_rel_l2": train.tensor_error(ref["output"], candidate["output"])["rel_l2"],
            "gradient_max_rel_l2": train.compare_payloads(ref["gradients"], candidate["gradients"])["max_rel_l2"],
            "post_step_parameter_max_rel_l2": train.compare_payloads(
                ref["parameters_after_step"], candidate["parameters_after_step"])["max_rel_l2"],
            "loss_abs": abs(ref["loss"] - candidate["loss"]),
        }
        if any(not math.isfinite(v) or v > 1e-4 for v in metrics.values()):
            raise RuntimeError(f"Training correctness failure: {name}, {metrics}")
        verification[name] = {"error": metrics, "dispatch": candidate["metadata"]}

    def make(name):
        model = train.build_model(implementations[name], config, batch, state, device, POLICY)
        optimizer = train.make_optimizer(model, LR)
        return lambda: train.complete_step(model, optimizer, x, y)

    return make, verification


def summarize(out):
    rows, summary = [], []
    for path in sorted(out.glob("pair_*.json")):
        rows.extend(json.loads(path.read_text())["windows"])
    for phase, batch in sorted({(r["phase"], r["batch"]) for r in rows}):
        group = [r for r in rows if (r["phase"], r["batch"]) == (phase, batch)]
        sides = {name: sorted((r for r in group if r["backend"] == name),
                              key=lambda r: r["replicate"]) for name in NAMES}
        ratios = [ours["board_j_per_batch"] / vendor["board_j_per_batch"]
                  for vendor, ours in zip(sides["cuda_libs"], sides["fnobridge"])]
        entry = {"phase": phase, "batch": batch, "paired_repeats": len(ratios)}
        for name, side in sides.items():
            for metric in ("board_j_per_batch", "board_mean_w", "wall_ms_per_batch"):
                entry[f"{name}_{metric}"] = statistics.median(r[metric] for r in side)
        entry.update(paired_energy_reduction_pct=100 * (1 - statistics.median(ratios)),
                     paired_reduction_min_pct=100 * (1 - max(ratios)),
                     paired_reduction_max_pct=100 * (1 - min(ratios)))
        summary.append(entry)
    if rows:
        write_csv(out / "windows.csv", rows)
        write_csv(out / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--darcy-data", type=Path, required=True, help="Normalized Darcy test samples (.npz, with checkpoint provenance).")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 20])
    parser.add_argument("--phases", nargs="+", choices=("inference", "training"),
                        default=["inference", "training"])
    args = parser.parse_args()
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid:
        parser.error("Set CUDA_VISIBLE_DEVICES to exactly one physical GPU UUID")
    board = Board(uuid)
    board.assert_idle()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    fwd_state, weights = infer.cpu_state_for_app(infer.CONFIGS[0], SEED)
    bwd_state = train.canonical_state(train.CONFIGS["darcy_flow"], SEED)
    xs, ys, data = train.load_inputs(train.CONFIGS["darcy_flow"], max(args.batches), args.darcy_data, SEED)
    if data["provenance"]["checkpoint_sha256"] != weights["checkpoint_sha256"]:
        raise ValueError("Darcy input normalization does not match inference checkpoint")
    sources = [Path(__file__), Path(train.__file__), Path(infer.__file__),
               ROOT / "experiments/fno_paper_darcy/benchmark_vendor_library_layer_compare.py",
               ROOT / "experiments/fno_paper_darcy/fnobridge_backward_reference.py",
               ROOT / "experiments/fno_paper_darcy/fnobridge_backward_native.py",
               ROOT / "fno_backends/autospectral/native_spectral.py",
               ROOT / "fno_backends/autospectral/ops.py"]
    sources.extend(sorted((ROOT / "experiments/fno_paper_darcy/csrc").glob("native_spectral_lowmode*")))
    sources.extend(sorted((ROOT / "experiments/fno_paper_darcy/csrc").glob("fnobridge_backward*")))
    gpu_info = subprocess.check_output([
        "nvidia-smi", "-i", uuid, "--query-gpu=name,uuid,driver_version,power.limit",
        "--format=csv,noheader,nounits"], text=True).strip()
    protocol = {
        "host": platform.node(), "gpu": gpu_info, "python": platform.python_version(),
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "inference_weights": weights, "training_initialization_seed": SEED, "data": data,
        "configuration": "4 Darcy layers, 85x85 inputs padded to 94x94, C=32, K=12",
        "fp32_complex64": True, "tf32": False, "cuda_graph": False,
        "training_step": "zero_grad, model forward, mean MSE, backward, eager Adam.step",
        "training_policy": POLICY, "training_lr": LR, "gpu_resident_inputs": True,
        "measurement": "NVML total board energy delta, synchronized, no idle subtraction; host wall time",
        "pairing": "identical iterations and warmup counts, alternating order; fresh model and Adam for each training window",
        "sample_columns": ["seconds_from_start", "instantaneous_board_w", "temperature_c", "foreign_compute_pids"],
        "batches": args.batches, "phases": args.phases, "replicates": args.replicates,
        "target_seconds": args.seconds, "source_sha256": {
            str(p.relative_to(ROOT)): infer.sha256(p) for p in sources},
    }
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Output directory contains an incompatible protocol")
    write_json(protocol_path, protocol)
    for batch in args.batches:
        x, y = xs[:batch].cuda().contiguous(), ys[:batch].cuda().contiguous()
        for phase in args.phases:
            board.assert_idle()
            tag = f"{phase}_b{batch}"
            if all((out / f"pair_{tag}_r{r}.json").exists() for r in range(args.replicates)):
                continue
            print("checking", tag, flush=True)
            with torch.set_grad_enabled(phase == "training"):
                make, correct = (inference_case(batch, x, fwd_state) if phase == "inference"
                                 else training_case(batch, x, y, bwd_state))
                write_json(out / f"correctness_{tag}.json", correct)
                cfg_path = out / f"iterations_{tag}.json"
                if cfg_path.exists():
                    counts = json.loads(cfg_path.read_text())
                else:
                    timings = calibration(board, make)
                    fastest_s = min(timings.values()) / 1000
                    counts = {"calibration_ms": timings,
                              "warmup": max(3, math.ceil(min(5, args.seconds / 4) / fastest_s)),
                              "measured": max(3, math.ceil(1.12 * args.seconds / fastest_s))}
                    write_json(cfg_path, counts)
                for rep in range(args.replicates):
                    path = out / f"pair_{tag}_r{rep}.json"
                    if path.exists():
                        continue
                    while True:
                        windows, traces = [], {}
                        for pos, name in enumerate(NAMES if rep % 2 == 0 else reversed(NAMES)):
                            board.assert_idle()
                            fn = make(name)
                            run_work(fn, counts["warmup"])
                            row, trace = measure_window(board, fn, counts["measured"])
                            windows.append(dict(phase=phase, batch=batch, backend=name, replicate=rep,
                                                position=pos, gpu_uuid=uuid, **row))
                            traces[name] = trace
                            del fn
                            gc.collect()
                        shortest = min(r["window_s"] for r in windows)
                        if shortest >= args.seconds:
                            break
                        write_json(out / f"short_{tag}_r{rep}_n{counts['measured']}.json",
                                   {"windows": windows, "telemetry": traces})
                        counts["measured"] = math.ceil(counts["measured"] * 1.08 * args.seconds / shortest)
                        write_json(cfg_path, counts)
                    write_json(path, {"windows": windows, "telemetry": traces})
                    summarize(out)
                    print(f"{tag} pair {rep + 1}/{args.replicates}: " +
                          ", ".join(f"{r['backend']} {r['board_j_per_batch']:.4f} J"
                                    for r in windows), flush=True)
                del make
                gc.collect()
    summarize(out)
    write_json(out / "complete.json", {"pairs": len(args.batches) * len(args.phases) * args.replicates})


if __name__ == "__main__":
    try:
        main()
    except ForeignCompute as exc:
        print(exc, file=sys.stderr, flush=True)
        sys.exit(75)
