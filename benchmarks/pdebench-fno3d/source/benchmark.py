"""Complete single physical-step forward/VJP of PDEBench's FNO3d."""
import argparse
import csv
import gc
import json
import os
import platform
import statistics
import subprocess
from pathlib import Path

import numpy as np
import torch

from model import FNO3d, model_from, gradients_by_upstream_name


def smi():
    command = ["nvidia-smi", "--query-gpu=name,driver_version,memory.free,utilization.gpu,power.limit",
               "--format=csv,noheader"]
    apps = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    active = subprocess.check_output(apps, text=True).strip().splitlines()
    foreign = [pid for pid in active if pid != str(os.getpid())]
    if foreign:
        raise RuntimeError("another compute process is using this GPU")
    return {"gpu_name_driver_free_util_limit": subprocess.check_output(command, text=True).strip(),
            "foreign_gpu_processes": len(foreign)}


def make_data(b, n, seed, steps, dataset):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    if dataset is None:
        x = torch.randn((b, n, n, n, 50), device="cuda", generator=rng)
        axis = (2 * torch.arange(n, device="cuda") + 0.5) / (2 * n)
        coords = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
        target = torch.randn((b, n, n, n, steps, 5), device="cuda", generator=rng)
    else:
        fields = ("density", "pressure", "Vx", "Vy", "Vz")
        samples = []
        for i in range(b):
            entry = [np.load(dataset / f"sample{i}_{f}.npy", mmap_mode="r")[..., :10+steps] for f in fields]
            samples.append(np.stack(entry, axis=-1))
        values = torch.from_numpy(np.stack(samples)).cuda()
        assert values.shape == (b, n, n, n, 10 + steps, 5)
        x = values[..., :10, :].contiguous().flatten(-2)
        target = values[..., 10:, :].contiguous()
        coords = torch.from_numpy(np.load(dataset / "grid.npy")).cuda()
    grid = coords.expand(b, -1, -1, -1, -1).contiguous()
    v = torch.randn((b, n, n, n, steps, 5), device="cuda", generator=rng)
    return x.requires_grad_(True), grid, v, target


def forecast(model, x, grid, steps):
    if steps == 1:
        return model(x, grid)
    predictions = []
    state = x.unflatten(-1, (10, 5))
    for t in range(steps):
        y = model(state.flatten(-2), grid)
        predictions.append(y)
        if t + 1 < steps:
            state = torch.cat((state[..., 1:, :], y), dim=-2)
    return torch.cat(predictions, dim=-2)


def objective(prediction, target):
    if prediction.size(-2) == 1:
        return torch.nn.functional.mse_loss(prediction, target)
    # PDEBench training sums one mean-squared error for every predicted step.
    return sum(torch.nn.functional.mse_loss(a, b)
               for a, b in zip(prediction.unbind(-2), target.unbind(-2)))


def compare(a, b):
    if a is None or b is None:
        if a is not None or b is not None:
            raise ValueError("mismatched disconnected parameter")
        return {"unused": True}
    # Compute norms in double precision in bounded chunks on large feature fields.
    a, b = a.reshape(-1), b.reshape(-1)
    error2 = torch.zeros((), dtype=torch.float64, device=a.device)
    ref2 = torch.zeros_like(error2)
    maxerr = torch.zeros_like(error2)
    for av, bv in zip(a.split(2**20), b.split(2**20)):
        diff = (av - bv).abs().double()
        error2 += diff.square().sum()
        ref2 += bv.abs().double().square().sum()
        maxerr = torch.maximum(maxerr, diff.amax())
    return {"relative_l2": (error2 / ref2.clamp_min(1e-70)).sqrt().item(),
            "max_abs": maxerr.item()}


def correctness_pass(model, x, grid, cotangent, steps):
    grid = grid.detach().requires_grad_(True)
    output = forecast(model, x, grid, steps)
    gradients = torch.autograd.grad(output, (x, grid, *model.parameters()), cotangent,
                                    allow_unused=True)
    result = {"output": output.detach(), "input": gradients[0], "grid": gradients[1]}
    result.update(gradients_by_upstream_name(model, gradients[2:]))
    return result


def cuda_time(fn, inner):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(inner):
        fn()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / inner


def run_case(args, b, n, modes, seed, directory):
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    reference = FNO3d(num_channels=5, modes1=modes, modes2=modes, modes3=modes,
                      width=20, initial_step=10)
    arms = tuple(args.arms)
    models = {arm: model_from(reference, arm).cuda().train() for arm in arms}
    if "upstream" not in models:
        raise ValueError("exact upstream comparison required")
    del reference
    x, grid, cotangent, target = make_data(b, n, seed, args.steps, args.data)
    validate = {}
    ref = correctness_pass(models["upstream"], x, grid, cotangent, args.steps)
    for arm in arms:
        if arm == "upstream":
            continue
        trial = correctness_pass(models[arm], x, grid, cotangent, args.steps)
        if set(ref) != set(trial):
            raise AssertionError("mismatched parameter namespace")
        records = {k: compare(trial[k], ref[k]) for k in ref}
        validate[arm] = records
        worst = max(v["relative_l2"] for v in records.values() if not v.get("unused"))
        print("validation", b, n, arm, "max_rel_l2", worst, flush=True)
        del trial
    (directory / "correctness.json").write_text(json.dumps(validate, indent=2))
    for arm, records in validate.items():
        good = {k: v for k, v in records.items() if not v.get("unused")}
        assert len(good) == 33, (arm, len(good))  # output, feature input, grid, 30 active parameter tensors
        assert all(v["relative_l2"] <= 1e-4 for v in good.values()), arm
        assert {k for k, v in records.items() if v.get("unused")} == {
            f"bn{i}.{p}" for i in range(4) for p in ("weight", "bias")}
    del ref
    gc.collect()
    torch.cuda.empty_cache()

    raw = []
    optimizers = {arm: torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
                  for arm, model in models.items()}
    training_x = x.detach()
    update_check = {}
    updated_outputs = {}
    for arm in arms:
        model = models[arm]
        prediction = forecast(model, training_x, grid, args.steps)
        loss = objective(prediction, target)
        update_check[arm] = {"before_loss": loss.item()}
        loss.backward()
        optimizers[arm].step()
        optimizers[arm].zero_grad(set_to_none=True)
        with torch.no_grad():
            updated_outputs[arm] = forecast(model, training_x, grid, args.steps)
            update_check[arm]["after_loss"] = objective(updated_outputs[arm], target).item()
        del prediction, loss
    for arm in arms:
        diff = compare(updated_outputs[arm], updated_outputs["upstream"])
        update_check[arm]["prediction_after_update"] = diff
        assert diff["relative_l2"] <= 1e-4
    del updated_outputs
    (directory / "adam_check.json").write_text(json.dumps(update_check, indent=2))
    with (directory / "raw.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, ["phase", "repeat", "order", "arm", "ms"])
        writer.writeheader()
        for phase in ("forward", "backward", "training"):
            for rep in range(-args.warmups, args.repeats):
                order = arms[rep % len(arms):] + arms[:rep % len(arms)]
                if (rep // len(arms)) % 2 == 1:
                    order = tuple(reversed(order))
                for position, arm in enumerate(order):
                    model = models[arm]
                    if phase == "forward":
                        with torch.inference_mode():
                            ms = cuda_time(lambda: forecast(model, x, grid, args.steps), args.inner)
                    elif phase == "backward":
                        output = forecast(model, x, grid, args.steps)
                        targets = (x, *model.parameters())
                        def vjp():
                            return torch.autograd.grad(output, targets, cotangent, retain_graph=True,
                                                       allow_unused=True)
                        ms = cuda_time(vjp, args.inner)
                        del output
                    else:
                        optimizer = optimizers[arm]
                        def train_step():
                            optimizer.zero_grad(set_to_none=True)
                            predicted = forecast(model, training_x, grid, args.steps)
                            loss = objective(predicted, target)
                            loss.backward()
                            optimizer.step()
                        ms = cuda_time(train_step, args.inner)
                    if rep >= 0:
                        row = dict(phase=phase, repeat=rep, order=position, arm=arm, ms=ms)
                        writer.writerow(row)
                        file.flush()
                        raw.append(row)
                if rep in (0, args.repeats-1):
                    print("timing", b, n, phase, rep, [(r["arm"], round(r["ms"], 4))
                          for r in raw if r["repeat"] == rep and r["phase"] == phase], flush=True)
    result = {"batch": b, "spatial": [n]*3, "padded_spatial": [n, n, n+6],
              "width": 20, "modes": [modes]*3,
              "gpu": smi(), "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
              "median_ms": {}, "speedup_upstream_over_bridge": {},
              "speedup_packed_cuda_over_bridge": {}}
    for phase in ("forward", "backward", "training"):
        med = {arm: statistics.median(r["ms"] for r in raw if r["arm"] == arm and r["phase"] == phase)
               for arm in arms}
        result["median_ms"][phase] = med
        if "bridge" in med:
            result["speedup_upstream_over_bridge"][phase] = med["upstream"] / med["bridge"]
            if "packed_cuda" in med:
                result["speedup_packed_cuda_over_bridge"][phase] = med["packed_cuda"] / med["bridge"]
    print("result", json.dumps(result), flush=True)
    (directory / "summary.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 5])
    parser.add_argument("--grid", type=int, default=64)
    parser.add_argument("--modes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=6171)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--inner", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--arms", nargs="+", choices=("upstream", "packed_cuda", "bridge"),
                        default=["upstream", "packed_cuda", "bridge"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    protocol = {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                "python": platform.python_version(), "tf32": False, "cudnn_benchmark": False,
                "initial_gpu": smi(), "args": {**vars(args), "output": str(args.output),
                                                "data": "DaRUS 164693" if args.data else "synthetic"}}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    summaries = []
    for b in args.batches:
        torch.cuda.reset_peak_memory_stats()
        print("start", b, args.grid, flush=True)
        summaries.append(run_case(args, b, args.grid, args.modes, args.seed,
                                  args.output / f"B{b}_N{args.grid}"))
        torch.cuda.empty_cache()
    (args.output / "complete.json").write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
