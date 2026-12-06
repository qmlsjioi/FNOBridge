"""Direct full-model training-forward and backward-only CUDA event times for Darcy B=4."""
import argparse
import csv
import hashlib
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import threading
import time

import numpy as np
import torch
from experiments.fno_paper_darcy import benchmark_fnobridge_whole_model_training as driver
import candidate


BATCH = 4
SEED = 20261207
SAMPLES = 11
PAIRS = 10
WARMUP = 16
POLICY = "cublas_skip_separable_fft"
THRESHOLD = 1e-4


def save_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Audit:
    def __init__(self, uuid):
        self.uuid = uuid
        self.rows = []
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def check(self, stage):
        if self.error:
            raise RuntimeError(self.error)
        lines = subprocess.check_output(["nvidia-smi", "-i", self.uuid, "--query-compute-apps=pid",
                                         "--format=csv,noheader,nounits"], text=True).splitlines()
        pids = [int(line.strip()) for line in lines if line.strip()]
        foreign = [pid for pid in pids if pid != os.getpid()]
        self.rows.append(dict(time_unix=time.time(), stage=stage, seen_pids=pids, foreign_pids=foreign))
        if foreign:
            raise RuntimeError(f"Foreign GPU process at {stage}: {foreign}")

    def watch(self):
        while not self.stop.wait(1.0):
            try:
                self.check("background")
            except Exception as exc:
                self.error = str(exc)
                return


def get_payload(model, x, y, gradients):
    # Map packed top/bottom gradients into the canonical parameter names and layouts.
    for p, grad in zip(model.parameters(), gradients[1:], strict=True):
        p.grad = grad.detach()
    payload = {"output": y, "input_gradient": gradients[0], **driver.logical_gradients(model)}
    assert len(payload) == 24, list(payload)
    copy = {key: value.detach().cpu().clone() for key, value in payload.items()}
    for p in model.parameters():
        p.grad = None
    return copy


def replay(pair):
    pair[0].replay()
    pair[1].replay()


def capture(model, x, dy, stream):
    params = (x, *model.parameters())
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            warm = model(x)
            torch.autograd.grad(warm, params, dy)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    forward, backward = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(forward, stream=stream):
        y = model(x)
    with torch.cuda.graph(backward, stream=stream):
        gradients = torch.autograd.grad(y, params, dy)
    replay((forward, backward))
    torch.cuda.synchronize()
    return (forward, backward), (x, y, gradients)


def validate(reference, actual):
    assert reference.keys() == actual.keys()
    metrics = {}
    for key, ref in reference.items():
        other = actual[key]
        if ref.shape != other.shape or ref.dtype != other.dtype:
            raise RuntimeError(f"Shape or dtype mismatch: {key}")
        dtype = torch.complex128 if ref.is_complex() else torch.float64
        truth, result = ref.to(dtype), other.to(dtype)
        delta = result - truth
        rel = (delta.norm()/truth.norm().clamp_min(1e-30)).item()
        mx = delta.abs().max().item()
        metrics[key] = dict(shape=list(ref.shape), rel_l2=rel, max_abs=mx,
                            passed=math.isfinite(rel) and math.isfinite(mx) and rel <= THRESHOLD)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--policies", nargs="+", choices=tuple(candidate.POLICIES), required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    arms = (driver.VENDOR, driver.OURS, *args.policies)
    if len(set(arms)) != len(arms):
        parser.error("Repeated arm")
    if not args.pilot and len(args.policies) != 1:
        parser.error("Freeze one candidate before the three-arm formal run")
    orders = [arms, arms[::-1]] if args.pilot else list(itertools.permutations(arms))
    samples_per_arm = 4 if args.pilot else SAMPLES
    pairs_per_sample = 5 if args.pilot else PAIRS
    warmup_pairs = 8 if args.pilot else WARMUP
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid or not args.gpu_uuid.startswith("GPU-"):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the same single UUID as --gpu-uuid")
    args.out.mkdir(parents=True, exist_ok=False)
    watch = Audit(args.gpu_uuid)
    try:
        watch.check("preflight")
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name()
        config = driver.CONFIGS["darcy_flow"]
        state = driver.canonical_state(config, SEED)
        source, _, parse_info = driver.load_inputs(config, BATCH, args.data, SEED)
        with np.load(args.data, allow_pickle=False) as archive:
            indices = archive["sample_indices"][:BATCH].tolist()
        device = torch.device("cuda:0")
        dy = torch.randn((BATCH, 85, 85, 1), generator=torch.Generator().manual_seed(SEED+1)).to(device)
        dy /= math.sqrt(dy.numel())
        src_dir = Path(inspect.getfile(driver)).parent
        source_hash = {str(p.name):driver.sha256(p) for p in (
            Path(__file__), Path(inspect.getfile(candidate)), Path(inspect.getfile(driver)), src_dir/"fnobridge_backward_reference.py",
            src_dir/"fnobridge_backward_native.py", src_dir/"csrc/native_spectral_lowmode.cpp",
            src_dir/"csrc/native_spectral_lowmode_kernel.cu", src_dir/"csrc/fnobridge_backward.cpp",
            src_dir/"csrc/fnobridge_backward_kernel.cu",
            src_dir.parents[1]/"fno_backends/autospectral/native_spectral.py",
        )}
        protocol = dict(config=vars(config), batch=BATCH, internal_hw=[config.internal_h,config.internal_w],
                        state_seed=SEED, parameter_initialization="Independent, identical fixed random canonical state; no optimizer step.",
                        state_sha256={k:tensor_hash(v) for k,v in state.items()},
                        data=parse_info, sample_indices=indices, x_sha256=tensor_hash(source),
                        dy_seed=SEED+1, dy_sha256=tensor_hash(dy),
                        upstream="Fixed Gaussian output cotangent divided by sqrt(numel), shared by all arms; equivalent to loss dot(out,dy).",
                        graph_scope="Training forward of complete four-block model: concatenate coordinates, lifting, padding, spectral+projection blocks, crop, projection head. Backward is direct autograd.grad(output,(input,*parameters),dy) on that forward. Includes all input and parameter gradient production. No loss evaluation, .grad accumulation, optimizer, H2D or setup.",
                        timing="Forward and its own backward captured as two CUDA graphs. Events split individual replays. Median of per-sample means across the recorded balanced backend orders.",
                        batches_of_samples=samples_per_arm, pairs_per_sample=pairs_per_sample, warmup_pairs=warmup_pairs,
                        trials=len(orders), backend_orders=orders, phase="development" if args.pilot else "confirmation",
                        original_backend_policy=POLICY, candidate_policies=args.policies, oracle_selection=False, threshold=THRESHOLD,
                        reference="Separate canonical PyTorch eager FP32 model, same state and upstream; errors computed in FP64/complex128 for output, input grad, all 22 logical parameter grads.",
                        sources_sha256=source_hash, torch=str(torch.__version__), driver_version=subprocess.check_output(
                            ["nvidia-smi","-i",args.gpu_uuid,"--query-gpu=driver_version","--format=csv,noheader"], text=True).strip(),
                        cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                        device=torch.cuda.get_device_name(),uuid=args.gpu_uuid,host=platform.node(),pid=os.getpid(),
                        tf32=False,cudnn_deterministic=True, cuda_graph=True, audit_period_seconds=1)
        save_json(args.out/"protocol.json",protocol)
        ref_model=driver.build_model(driver.TORCH, config,BATCH,state,device,POLICY)
        ref_x=source.to(device).requires_grad_()
        ref_y=ref_model(ref_x)
        reference=get_payload(ref_model,ref_x,ref_y,torch.autograd.grad(ref_y,(ref_x,*ref_model.parameters()),dy))
        del ref_model,ref_x,ref_y
        models,graphs,outputs,checks={},{},{},{}
        for arm in arms:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            # Inference-only setup of static transposed-weight buffers must not keep
            # an AccumulateGrad node attached to a different stream before capture.
            with torch.cuda.stream(stream), torch.no_grad():
                if arm in (driver.VENDOR, driver.OURS):
                    model=driver.build_model(arm,config,BATCH,state,device,POLICY)
                else:
                    model=candidate.make_new_model(config,BATCH,state,device,arm)
                assert set(driver.logical_tensors(model)) == set(state)
                for name,val in driver.logical_tensors(model).items():
                    assert torch.equal(val.cpu(), state[name]), ("state mismatch",arm,name)
            torch.cuda.current_stream().wait_stream(stream)
            klass = {driver.VENDOR: driver.CudaLibrariesTrainingBackend,
                     driver.OURS: driver.RegularCublasSkipWeightSeparableFFTBackwardBackend}.get(arm, candidate.DarcyTrainingBlock)
            assert all(type(block.runtime) is klass for block in model.blocks)
            models[arm]=model
            graphs[arm],outputs[arm]=capture(model,source.to(device).requires_grad_(),dy,stream)
            x,y,gradients=outputs[arm]
            checks[arm]=validate(reference,get_payload(model,x,y,gradients))
            save_json(args.out/"correctness.json",checks)
            if not all(row["passed"] for row in checks[arm].values()):
                raise RuntimeError(f"Numerical check failed: {arm}: {[(k,v) for k,v in checks[arm].items() if not v['passed']]}")
            print(arm, "validated", len(checks[arm]), flush=True)

        raw,samples=[],[]
        stage_times=[tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in range(pairs_per_sample)]
        # Force lazy event creation before timing and reuse them only after the previous sample completes.
        for trio in stage_times:
            for event in trio:
                event.record()
        torch.cuda.synchronize()
        for trial,order in enumerate(orders):
            for position,arm in enumerate(order):
                watch.check(f"trial{trial}_{arm}_begin")
                for _ in range(warmup_pairs):
                    replay(graphs[arm])
                torch.cuda.synchronize()
                for sample in range(samples_per_arm):
                    for start,mid,end in stage_times:
                        start.record()
                        graphs[arm][0].replay()
                        mid.record()
                        graphs[arm][1].replay()
                        end.record()
                    stage_times[-1][-1].synchronize()
                    values=[]
                    for repeat,(start,mid,end) in enumerate(stage_times):
                        fwd,bwd = start.elapsed_time(mid), mid.elapsed_time(end)
                        assert math.isfinite(fwd) and math.isfinite(bwd) and min(fwd,bwd)>0
                        row=dict(trial=trial,position=position,backend=arm,sample=sample,repeat=repeat,forward_ms=fwd,backward_ms=bwd)
                        raw.append(row)
                        values.append((fwd,bwd))
                    samples.append(dict(trial=trial,position=position,backend=arm,sample=sample,
                                        forward_ms=statistics.mean(v[0] for v in values),
                                        backward_ms=statistics.mean(v[1] for v in values)))
                watch.check(f"trial{trial}_{arm}_end")
                print("completed",trial,arm,flush=True)
        # Ensure long replay did not corrupt output, saved activations or gradient buffers.
        for arm in arms:
            x,y,gradients=outputs[arm]
            checks[arm+"_after_timing"]=validate(reference,get_payload(models[arm],x,y,gradients))
            if not all(row["passed"] for row in checks[arm+"_after_timing"].values()):
                raise RuntimeError("Post-timing validation failed")
        save_json(args.out/"correctness.json",checks)
        write_csv(args.out/"raw_pairs.csv",raw)
        write_csv(args.out/"sample_means.csv",samples)
        summary={}
        for phase in ("forward_ms","backward_ms"):
            all_ms={arm:[r[phase] for r in samples if r["backend"]==arm] for arm in arms}
            assert all(len(ms)==len(orders)*samples_per_arm for ms in all_ms.values())
            median={arm:statistics.median(values) for arm,values in all_ms.items()}
            summary[phase]={"median_ms":median,
                            "speedup_over_vendor":{arm:median[driver.VENDOR]/median[arm] for arm in arms},
                            "speedup_over_previous":{arm:median[driver.OURS]/median[arm] for arm in arms},
                            "trial_median_ms":{arm:[statistics.median(r[phase] for r in samples if r["backend"]==arm and r["trial"]==trial)
                                                      for trial in range(len(orders))] for arm in arms}}
        watch.check("finish")
    finally:
        watch.stop.set()
        watch.thread.join()
        save_json(args.out/"gpu_audits.json",sorted(watch.rows,key=lambda r:r["time_unix"]))
    if watch.error:
        raise RuntimeError(watch.error)
    save_json(args.out/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    main()
