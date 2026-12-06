"""Measure block 0, using the actual activation produced by the Darcy model."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
from pathlib import Path

import torch
import candidate
from experiments.fno_paper_darcy import benchmark_fnobridge_whole_model_training as driver


def tensor_digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def check_device():
    rows = subprocess.check_output([
        "nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
        "--query-compute-apps=pid", "--format=csv,noheader,nounits",
    ], text=True).splitlines()
    if any(int(row) != os.getpid() for row in rows if row.strip()):
        raise RuntimeError("Another process is using the benchmark GPU.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name()
    check_device()
    config = driver.CONFIGS["darcy_flow"]
    state = driver.canonical_state(config, 20261207)
    source, _, _ = driver.load_inputs(config, 4, args.data, 20261207)
    original = "cublas_skip_separable_fft"
    ref = driver.build_model(driver.TORCH, config, 4, state, device, original)
    inputs = []
    hook = ref.blocks[0].register_forward_pre_hook(lambda mod, args: inputs.append(args[0].detach()))
    with torch.no_grad():
        ref(source.to(device))
        x, = inputs
        hook.remove()
        y_ref = ref.blocks[0](x)
    assert x.shape == (4, 32, 94, 94)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        lib = driver.build_model(driver.VENDOR, config, 4, state, device, original)
        opt = candidate.make_new_model(config, 4, state, device, args.policy)
    torch.cuda.current_stream().wait_stream(stream)
    x.requires_grad_()
    models = {"cuda_libraries": lib, "fnobridge": opt}
    graphs, outputs = {}, {}
    for name, model in models.items():
        block = model.blocks[0]
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(8):
                block(x)
        torch.cuda.synchronize()
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name], stream=stream):
            outputs[name] = block(x)
        assert outputs[name].requires_grad
    torch.cuda.synchronize()
    retained = {}
    for name in models:
        graphs[name].replay()
        error = (outputs[name].double() - y_ref.double()).norm() / y_ref.double().norm()
        retained[name] = error.item()
        assert retained[name] < 1e-4
    timing = {name: [] for name in models}
    repeats = 40
    for order in (tuple(models), tuple(reversed(models))) * 3:
        for name in order:
            check_device()
            graph = graphs[name]
            for _ in range(40):
                graph.replay()
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            end.record()
            end.synchronize()
            for _ in range(11):
                start.record()
                for _ in range(repeats):
                    graph.replay()
                end.record()
                end.synchronize()
                timing[name].append(start.elapsed_time(end) / repeats)
            check_device()
    summary = {name: statistics.median(samples) for name, samples in timing.items()}
    result = dict(policy=args.policy, convention="Training forward of complete activated Darcy block 0. Replayed alone with autograd enabled; saved state for backward included. Steady-state CUDA Graph on fixed input. No gradient evaluation in timing.",
                  shape=list(x.shape), state_seed=20261207, block_index=0, modes=[12,12],
                  input_sha256=tensor_digest(x), source_sha256=tensor_digest(source),
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  n_replays_per_sample=repeats, relative_l2=retained, raw_sample_means_ms=timing,
                  median_ms=summary, speedup=summary["cuda_libraries"]/summary["fnobridge"])
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
