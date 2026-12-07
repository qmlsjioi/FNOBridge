"""Compare full Darcy training passes with direct vendor calls and PyTorch dispatch."""
import argparse
import hashlib
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch

# The sibling published benchmark supplies the unchanged model, candidate, graph
# capture and independent tensor-validation procedures for this comparison.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "darcy-training-optimized"))
import benchmark as previous
import candidate
import native_backend
from experiments.fno_paper_darcy import benchmark_fnobridge_whole_model_training as driver

ARMS = ("direct_cuda", "pytorch_cuda", "fnobridge")
ARCHIVE_SHA = "a09fbad6fb56237f7fabd2b4ec956dc72c241bc3be8e51e62951b8cfed8bdac0"


def model_for(arm, config, state, device):
    if arm == "direct_cuda":
        return native_backend.make_direct_model(config, 4, state, device)
    if arm == "pytorch_cuda":
        return driver.build_model(driver.VENDOR, config, 4, state, device, previous.POLICY)
    return candidate.make_new_model(config, 4, state, device, "sep_both")


def numerical_check(model, graph, static, reference):
    previous.replay(graph)
    torch.cuda.synchronize()
    vals = previous.get_payload(model, *static)
    checks = previous.validate(reference, vals)
    failed = {key: row["rel_l2"] for key, row in checks.items() if not row["passed"]}
    if failed or len(checks) != 24:
        raise ValueError(f"Output/gradient verification failed: {failed}")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert hashlib.sha256(args.data.read_bytes()).hexdigest() == ARCHIVE_SHA
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    assert uuid.startswith("GPU-") and "," not in uuid
    assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0")
    config = driver.CONFIGS["darcy_flow"]
    state = driver.canonical_state(config, previous.SEED)
    input_cpu, _, _ = driver.load_inputs(config, 4, args.data, previous.SEED)
    dy = torch.randn((4, 85, 85, 1), generator=torch.Generator().manual_seed(previous.SEED + 1)).to(device)
    dy /= math.sqrt(dy.numel())
    dy_hash = previous.tensor_hash(dy)
    orders = list(itertools.permutations(ARMS))
    audit = previous.Audit(uuid)
    try:
        audit.check("start")
        reference_model = driver.build_model(driver.TORCH, config, 4, state, device, previous.POLICY)
        x_ref = input_cpu.to(device).requires_grad_()
        out_ref = reference_model(x_ref)
        ref = previous.get_payload(reference_model, x_ref, out_ref,
            torch.autograd.grad(out_ref, (x_ref, *reference_model.parameters()), dy))
        del reference_model, x_ref, out_ref
        models, streams, graphs, statics, checks = {}, {}, {}, {}, {}
        expected_types = (native_backend.DirectCudaTrainingBackend, driver.CudaLibrariesTrainingBackend, candidate.DarcyTrainingBlock)
        native_info = None
        for arm, expected_type in zip(ARMS, expected_types, strict=True):
            stream = streams[arm] = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.no_grad():
                model = models[arm] = model_for(arm, config, state, device)
                actual = driver.logical_tensors(model)
                assert actual.keys() == state.keys() and all(torch.equal(v.cpu(), state[k]) for k, v in actual.items())
                assert all(type(block.runtime) is expected_type for block in model.blocks)
            torch.cuda.current_stream().wait_stream(stream)
            graphs[arm], statics[arm] = previous.capture(model, input_cpu.to(device).requires_grad_(), dy, stream)
            checks[arm] = numerical_check(model, graphs[arm], statics[arm], ref)
            if arm == "direct_cuda":
                native_info = model.blocks[0].runtime.metadata()
            print("Validated", arm, max(v["rel_l2"] for v in checks[arm].values()), flush=True)

        events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(previous.PAIRS)]
        for group in events:
            for e in group:
                e.record()
        # Warm all implementations before the first measured trial.
        for _ in range(160):
            for arm in ARMS:
                previous.replay(graphs[arm])
        torch.cuda.synchronize()
        raw, samples = [], []
        for trial, order in enumerate(orders):
            for position, arm in enumerate(order):
                audit.check(f"begin_{trial}_{arm}")
                fw, bw = graphs[arm]
                for _ in range(previous.WARMUP):
                    previous.replay(graphs[arm])
                torch.cuda.synchronize()
                for sample in range(previous.SAMPLES):
                    for begin, middle, end in events:
                        begin.record()
                        fw.replay()
                        middle.record()
                        bw.replay()
                        end.record()
                    events[-1][-1].synchronize()
                    phase_times = []
                    for repeat, (begin, middle, end) in enumerate(events):
                        f, b = begin.elapsed_time(middle), middle.elapsed_time(end)
                        assert min(f, b) > 0 and math.isfinite(f + b)
                        phase_times.append((f, b))
                        raw.append(dict(trial=trial, position=position, backend=arm, sample=sample,
                                        repeat=repeat, forward_ms=f, backward_ms=b))
                    samples.append(dict(trial=trial, position=position, backend=arm, sample=sample,
                                        forward_ms=statistics.mean(x[0] for x in phase_times),
                                        backward_ms=statistics.mean(x[1] for x in phase_times)))
                audit.check(f"end_{trial}_{arm}")
            print("Completed order", trial, flush=True)
        assert dy_hash == previous.tensor_hash(dy)
        for arm in ARMS:
            checks[arm+"_after_timing"] = numerical_check(models[arm], graphs[arm], statics[arm], ref)
        audit.check("finish")
    finally:
        audit.stop.set()
        audit.thread.join()
        previous.save_json(args.out/"audit_summary.json", dict(checks=len(audit.rows),
            checks_with_foreign_processes=sum(bool(r["foreign_pids"]) for r in audit.rows), error=audit.error))
    if audit.error:
        raise RuntimeError(audit.error)
    previous.write_csv(args.out/"raw_pairs.csv", raw)
    previous.write_csv(args.out/"sample_means.csv", samples)
    previous.save_json(args.out/"correctness.json", checks)
    summary = {}
    for phase in ("forward_ms", "backward_ms"):
        medians = {arm: statistics.median(r[phase] for r in samples if r["backend"] == arm) for arm in ARMS}
        by_trial = {arm: [statistics.median(r[phase] for r in samples if r["trial"] == trial and r["backend"] == arm)
                          for trial in range(len(orders))] for arm in ARMS}
        summary[phase] = dict(median_ms=medians, trial_medians_ms=by_trial,
                              fnobridge_speedup_vs_direct=medians["direct_cuda"]/medians["fnobridge"],
                              fnobridge_speedup_vs_pytorch=medians["pytorch_cuda"]/medians["fnobridge"])
    source_paths = [Path(__file__), Path(previous.__file__), Path(candidate.__file__),
                    Path(driver.__file__), *sorted(Path(native_backend.__file__).parent.glob("native*.py"))]
    protocol = dict(arms=ARMS, orders=orders, batch=4, shape=[32, 94, 94], modes=[12, 12],
                    state_seed=previous.SEED, archive_sha256=ARCHIVE_SHA,
                    input_sha256=previous.tensor_hash(input_cpu), cotangent_sha256=dy_hash,
                    state_sha256={k:previous.tensor_hash(v) for k,v in state.items()},
                    samples_per_order=previous.SAMPLES, pairs_per_sample=previous.PAIRS,
                    warm_pairs_per_arm_start=160, warm_pairs_per_order=previous.WARMUP,
                    threshold=previous.THRESHOLD, torch=str(torch.__version__), cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(), tf32=False,
                    driver_and_power_limit=subprocess.check_output(["nvidia-smi","-i",uuid,
                        "--query-gpu=driver_version,power.limit","--format=csv,noheader"],text=True).strip(),
                    native_block=native_info, sources_sha256={p.name:driver.sha256(p) for p in source_paths},
                    timing="Events split forward and backward CUDA Graphs of the complete four-layer Darcy model. Each phase reports the median of 66 sample means. Shared PyTorch lifting, padding and output head. No optimizer or loss. All branches validate full model output, input gradient, and 22 parameter gradients.")
    previous.save_json(args.out/"protocol.json",protocol)
    previous.save_json(args.out/"summary.json",summary)
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
