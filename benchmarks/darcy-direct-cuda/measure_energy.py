"""Measure board energy for the training forward of the four-block Darcy model at batch 4."""

import argparse
import hashlib
import importlib.util
import itertools
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch

from experiments.fno_paper_darcy import benchmark_darcy_board_energy as energy
from experiments.fno_paper_darcy import benchmark_fnobridge_whole_model_training as train


ARMS = ("direct_cuda", "pytorch_cuda", "fnobridge")
ORDERS = tuple(tuple(ARMS[i] for i in order) for order in (
    (0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (1, 0, 2), (0, 2, 1)))
DATA_SHA = "a09fbad6fb56237f7fabd2b4ec956dc72c241bc3be8e51e62951b8cfed8bdac0"
INPUT_SHA = "9d8ffc26f0b1b294bfc2b724c055ca7c9348b2eb6ddc378e50e969c32fbc9272"
COTANGENT_SHA = "01faa7f8a51f99d09350adedbd32071543660df3cb214d8211ebc0c7e0165dfb"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    # Allow normal sibling imports from the selected benchmark/extension source directory.
    sys.path.insert(0, str(path.resolve().parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def training_graphs(inputs, split, direct, optimized):
    device = torch.device("cuda:0")
    config = train.CONFIGS["darcy_flow"]
    state = train.canonical_state(config, split.SEED)
    source = inputs.to(device)
    dy = torch.randn((4, 85, 85, 1), generator=torch.Generator().manual_seed(split.SEED + 1)).to(device)
    dy /= math.sqrt(dy.numel())
    if split.tensor_hash(source) != INPUT_SHA or split.tensor_hash(dy) != COTANGENT_SHA:
        raise ValueError("Different model input or cotangent from the original fixed Darcy experiment")
    ref_x = source.detach().clone().requires_grad_()
    ref = train.build_model(train.TORCH, config, 4, state, device, split.POLICY)
    ref_y = ref(ref_x)
    ref_gradients = torch.autograd.grad(ref_y, (ref_x, *ref.parameters()), dy)
    reference = split.get_payload(ref, ref_x, ref_y, ref_gradients)
    del ref, ref_y, ref_gradients, ref_x

    state_hash = {key: split.tensor_hash(value) for key, value in state.items()}
    captured = {}
    for arm in ARMS:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            if arm == "direct_cuda":
                model = direct.make_direct_model(config, 4, state, device)
            elif arm == "pytorch_cuda":
                model = train.build_model(train.VENDOR, config, 4, state, device, split.POLICY)
            else:
                model = optimized.make_new_model(config, 4, state, device, policy="sep_both")
            expected = {"direct_cuda": direct.DirectCudaTrainingBackend, "pytorch_cuda": train.CudaLibrariesTrainingBackend,
                        "fnobridge": optimized.DarcyTrainingBlock}[arm]
            if any(type(block.runtime) is not expected for block in model.blocks):
                raise ValueError(f"Wrong training backend for {arm}")
            logical = train.logical_tensors(model)
            if set(logical) != set(state) or not all(torch.equal(value.cpu(), state[k]) for k, value in logical.items()):
                raise ValueError(f"Different canonical model parameters: {arm}")
        torch.cuda.current_stream().wait_stream(stream)
        x = source.detach().clone().requires_grad_()
        pair, (x, out, grads) = split.capture(model, x, dy, stream)
        # Native graph nodes retain external pointers. Hold every owner throughout all windows.
        captured[arm] = (model, stream, pair, x, out, grads)

    def validate():
        if split.tensor_hash(dy) != COTANGENT_SHA:
            raise ValueError("External cotangent changed after capture")
        checks = {}
        for arm, (model, stream, pair, x, out, grads) in captured.items():
            if split.tensor_hash(x) != INPUT_SHA:
                raise ValueError(f"External graph input changed: {arm}")
            weights = {k: split.tensor_hash(v) for k, v in train.logical_tensors(model).items()}
            if weights != state_hash:
                raise ValueError(f"External graph parameters changed: {arm}")
            split.replay(pair)
            torch.cuda.synchronize()
            checks[arm] = split.validate(reference, split.get_payload(model, x, out, grads))
        return checks

    def forward(arm):
        _, _, pair, _, output, _ = captured[arm]
        pair[0].replay()
        return output

    metadata = {"state_sha256": state_hash, "input_sha256": INPUT_SHA, "cotangent_sha256": COTANGENT_SHA,
                "runtime_types": {arm: [type(block.runtime).__name__ for block in item[0].blocks]
                                  for arm, item in captured.items()}}
    return forward, validate, metadata


def check_all(directory, when, validate):
    checks = validate()
    energy.write_json(directory / f"correctness_{when}.json", checks)
    for arm, errors in checks.items():
        failed = [k for k, v in errors.items() if not v["passed"]]
        if len(errors) != 24 or failed:
            raise ValueError(f"{arm} {when}: {len(errors)} validations, failed {failed}")


def calibrate(forward, board, target):
    times = {}
    for arm in ARMS:
        board.assert_idle()
        def run():
            return forward(arm)
        energy.run_work(run, 16)
        repeats = 16
        while True:
            start = time.monotonic()
            energy.run_work(run, repeats)
            elapsed = time.monotonic() - start
            if elapsed >= 0.35:
                break
            repeats *= max(2, min(8, math.ceil(0.4 / max(elapsed, 1e-6))))
        times[arm] = elapsed / repeats
    fastest = min(times.values())
    return {"calibration_seconds_per_batch": times, "iterations": math.ceil(1.05 * target / fastest),
            "warmup_iterations": math.ceil(1.0 / fastest)}


def window(arm, board, forward, counts):
    def run():
        return forward(arm)
    energy.run_work(run, counts["warmup_iterations"])
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    end.synchronize()
    counter = itertools.count()
    n = counts["iterations"]

    def run_timed():
        index = next(counter)
        if index == 0:
            start.record()
        out = run()
        if index == n - 1:
            end.record()
        return out

    row, samples = energy.measure_window(board, run_timed, n)
    row["gpu_ms_per_batch"] = start.elapsed_time(end) / n
    return row, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("direct", "optimized", "split", "data", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--seconds", type=float, default=5)
    args = parser.parse_args()
    if args.seconds < 1 or sha256(args.data) != DATA_SHA:
        raise ValueError("Use at least a 1 s target and the original normalized Darcy archive")
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one physical GPU UUID")
    board = energy.Board(uuid)
    board.assert_idle()
    gpu_record = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=name,driver_version,power.limit",
                                          "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    if "A100" not in torch.cuda.get_device_name() or torch.cuda.device_count() != 1:
        raise RuntimeError("This experiment requires one A100")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    direct = load_module("darcy_direct_energy_backend", args.direct.resolve())
    optimized = load_module("darcy_sep_energy_backend", args.optimized.resolve())
    split = load_module("darcy_split_energy_helper", args.split.resolve())
    x, _, provenance = train.load_inputs(train.CONFIGS["darcy_flow"], 4, args.data, split.SEED)
    provenance.pop("path", None)
    sources = {name: sha256(path) for name, path in (
        ("measurement", Path(__file__)), ("direct_backend", args.direct), ("optimized_backend", args.optimized),
        ("split_helper", args.split), ("energy_driver", Path(energy.__file__)), ("training_driver", Path(train.__file__)),
    )}
    native_root = args.direct.resolve().parent
    sources["native_cudnn.py"] = sha256(native_root / "native_cudnn.py")
    sources.update({str(file.relative_to(native_root)): sha256(file)
                    for ext in ("*.cu", "*.cpp", "*.cuh", "*.h")
                    for file in sorted(native_root.rglob(ext)) if file.is_file() and "build" not in file.relative_to(native_root).parts})
    header = {"phase": "training_forward", "batch": 4, "layers": 4, "cuda_graph": True,
              "tf32": False, "cudnn_deterministic": True, "cudnn_benchmark": False,
              "seed": split.SEED, "sample_ids": [0, 1, 2, 3], "data": provenance, "ordered_arms": ARMS, "orders": ORDERS,
              "seconds_target": args.seconds, "hardware": gpu_record[0], "driver": gpu_record[1],
              "power_limit_w": float(gpu_record[2]), "cuda": torch.version.cuda, "torch": str(torch.__version__),
              "cudnn": torch.backends.cudnn.version(), "sources_sha256": sources, "oracle_selection": False,
              "mean_watts": "NVML energy delta in joules divided by synchronized window duration, no idle subtraction",
              "joules_per_batch": "NVML mJ counter delta divided by 1000 and completed batch count",
              "boundary": "Only the complete four-layer model training forward. Includes static activation saves, grid concatenation, lifting, padding, blocks, crop and projection head. Captured backward graph is used for validation only.",
              "reference": "Independent canonical PyTorch eager; outputs, inputs and 22 logical parameter gradients, relative L2 <= 1e-4 before and after all timing windows."}
    # Keep host/UUID separate from publication-ready protocol.
    energy.write_json(args.out / "host_audit.json", {"uuid": uuid, "host": platform.node(), "pid": os.getpid(),
                                                      "initial_energy_mj": board.energy()})
    energy.write_json(args.out / "protocol.json", header)
    forward, validate, metadata = training_graphs(x, split, direct, optimized)
    energy.write_json(args.out / "graph_state.json", metadata)
    check_all(args.out, "before", validate)
    counts = calibrate(forward, board, args.seconds)
    energy.write_json(args.out / "iterations.json", counts)
    print("validated, calibrated", counts, flush=True)
    for replicate, order in enumerate(ORDERS):
        for position, arm in enumerate(order):
            board.assert_idle()
            row, samples = window(arm, board, forward, counts)
            row.update(replicate=replicate, position=position, backend=arm)
            energy.write_json(args.out / f"window_{replicate}_{position}.json", {"result": row, "telemetry": samples})
        print("finished replicate", replicate + 1, flush=True)
    check_all(args.out, "after", validate)
    board.assert_idle()
    energy.write_json(args.out / "complete.json", {"windows": 18, "replicates": 6})


if __name__ == "__main__":
    main()
