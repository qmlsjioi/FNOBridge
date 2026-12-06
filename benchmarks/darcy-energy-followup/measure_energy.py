"""Paired NVML whole-board energy for four-layer Darcy at batch 4."""
import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

import torch
from experiments.fno_paper_darcy import benchmark_darcy_board_energy as energy
from experiments.fno_paper_darcy import benchmark_fnobridge_whole_model_training as train
from experiments.fno_paper_darcy import benchmark_real_apps as infer


ARMS = ("cuda_libs", "previous", "sep_both")
ORDERS = [("cuda_libs","previous","sep_both"), ("previous","sep_both","cuda_libs"),
          ("sep_both","cuda_libs","previous"), ("sep_both","previous","cuda_libs"),
          ("previous","cuda_libs","sep_both"), ("cuda_libs","sep_both","previous")]
PHASES = ("training_forward","backward_only","forward_backward","checkpoint_inference")
DATA_SHA = "a09fbad6fb56237f7fabd2b4ec956dc72c241bc3be8e51e62951b8cfed8bdac0"
CHECKPOINT_SHA = "d0782e58ad05a692799f5b5b3f90b2497e92d838f563a47dd370e18c1f0e332e"


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def per_case_model(name, config, state, device, new):
    if name == "sep_both":
        return new.make_new_model(config, 4, state, device, policy="sep_both")
    return train.build_model(train.VENDOR if name == "cuda_libs" else train.OURS,
                             config, 4, state, device, "cublas_skip_separable_fft")


def one_pass(graph, output):
    def run():
        graph.replay()
        return output
    return run


def both_passes(graphs, output):
    def run():
        graphs[0].replay()
        graphs[1].replay()
        return output
    return run


def training_arms(source, device, split, new):
    leads = {phase:{} for phase in PHASES[:-1]}
    config=train.CONFIGS["darcy_flow"]
    state=train.canonical_state(config,split.SEED)
    x=source.to(device).requires_grad_()
    dy=torch.randn((4,85,85,1),generator=torch.Generator().manual_seed(split.SEED+1)).to(device)
    dy/=math.sqrt(dy.numel())
    ref_m=train.build_model(train.TORCH,config,4,state,device,split.POLICY)
    ref_y=ref_m(x)
    ref_grads=torch.autograd.grad(ref_y,(x,*ref_m.parameters()),dy)
    reference=split.get_payload(ref_m,x,ref_y,ref_grads)
    del ref_grads,ref_y,ref_m
    models,statics={},{}
    dy_sha=split.tensor_hash(dy)
    def validate():
        # CUDA graph replay reads this external device address even after capture.
        # This closure owns the original cotangent throughout all measurement windows.
        if split.tensor_hash(dy) != dy_sha:
            raise RuntimeError("External fixed output cotangent changed during the run")
        checks={}
        for arm,(graph_pair,(inp,out,grads)) in statics.items():
            split.replay(graph_pair)
            torch.cuda.synchronize()
            checks[arm]=split.validate(reference,split.get_payload(models[arm],inp,out,grads))
        return checks
    for name in ARMS:
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream),torch.no_grad():
            m=per_case_model(name,config,state,device,new)
            weights=train.logical_tensors(m)
            assert weights.keys()==state.keys() and all(torch.equal(v.cpu(),state[k]) for k,v in weights.items())
        torch.cuda.current_stream().wait_stream(stream)
        models[name]=m
        static=split.capture(m,source.to(device).requires_grad_(),dy,stream)
        statics[name]=static
        (fw,bw),(_,y,grads)=static
        leads["training_forward"][name]=one_pass(fw,y)
        leads["backward_only"][name]=one_pass(bw,grads[0])
        leads["forward_backward"][name]=both_passes((fw,bw),grads[0])
    return leads,validate,dict(state_sha256={k:split.tensor_hash(v) for k,v in state.items()},
                               cotangent_sha256=dy_sha)


def train_state_dict(checkpoint_state):
    result={}
    for name,value in checkpoint_state.items():
        parts=name.split(".")
        if parts[0]=="convs":
            key=f"blocks.{parts[1]}.{parts[2]}"
        elif parts[0]=="ws":
            key=f"blocks.{parts[1]}.skip.{parts[2]}"
        else:
            key=name
        result[key]=value
    return result


def inference_arms(source, device, checkpoint, new):
    config=infer.CONFIGS[0]
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    assert state["epoch"]==472
    x=source.to(device)
    base=infer.CanonicalFNO2d(config).to(device).eval().requires_grad_(False)
    base.load_state_dict(state["model_state_dict"],strict=True)
    baseline=infer.CudaLibrariesModel(base,4)
    previous=infer.FNOBridgeModel(base,4)
    packed_state=train_state_dict(state["model_state_dict"])
    next_m=new.make_new_model(train.CONFIGS["darcy_flow"],4,packed_state,device,policy="sep_both").eval()
    logical=train.logical_tensors(next_m)
    assert set(logical)==set(packed_state) and all(torch.equal(v.cpu(),packed_state[k]) for k,v in logical.items())
    def candidate_forward():
        # Both old arms invoke these same projection methods, including grid construction.
        # The experimental training block requires contiguous NCHW input; the conversion is timed.
        value=base.project_input(x).contiguous()
        for block in next_m.blocks:
            value=block(value)
        return base.project_output(value)
    fns={"cuda_libs":lambda:baseline(x),"previous":lambda:previous(x),"sep_both":candidate_forward}
    ref=base(x).detach().clone()
    def validate():
        checks={}
        for arm,fn in fns.items():
            result=fn()
            if ref.shape!=result.shape or ref.dtype!=result.dtype:
                raise ValueError(f"checkpoint output shape/dtype mismatch: {arm}")
            delta=result.double()-ref.double()
            rel=(delta.norm()/ref.double().norm()).item()
            mx=delta.abs().max().item()
            checks[arm]={"output":dict(rel_l2=rel,max_abs=mx,passed=math.isfinite(mx) and rel<=1e-4)}
        return checks
    return {"checkpoint_inference":fns},validate,dict(epoch=state["epoch"],source_sha256=digest(checkpoint),
                                                        old_inference=type(previous).__name__,candidate_policy="sep_both")


def calibrate(board,fns,seconds):
    medians={}
    for arm in ARMS:
        board.assert_idle()
        fn=fns[arm]
        energy.run_work(fn,12)
        count=8
        while True:
            t=time.monotonic()
            energy.run_work(fn,count)
            duration=time.monotonic()-t
            if duration>=0.3:
                break
            count*=max(2,min(8,math.ceil(0.35/max(duration,1e-6))))
        medians[arm]=duration/count
    fastest=min(medians.values())
    return dict(calibration_seconds_per_batch=medians,
                iterations=math.ceil(1.05*seconds/fastest),warmup_iterations=math.ceil(1.0/fastest))


def assert_valid(checks):
    bad=[(arm,key,vals) for arm,metrics in checks.items() for key,vals in metrics.items() if not vals["passed"]]
    if bad:
        raise RuntimeError(f"Numerical checks failed: {bad}")


def summarize(directory):
    all_rows=[]
    for file in sorted(directory.glob("window_*.json")):
        all_rows.append(json.loads(file.read_text())["result"])
    energy.write_csv(directory/"windows.csv",all_rows)
    summaries=[]
    for phase in sorted({r["phase"] for r in all_rows}):
        group=[r for r in all_rows if r["phase"]==phase]
        assert len(group)==18
        selected={arm:sorted((r for r in group if r["backend"]==arm),key=lambda r:r["replicate"]) for arm in ARMS}
        for arm,results in selected.items():
            assert all(r["position"]==ORDERS[i].index(arm) and r["replicate"]==i for i,r in enumerate(results))
            row=dict(phase=phase,backend=arm,batch=4,paired_repeats=len(results))
            for field in ("board_mean_w","board_j_per_batch","wall_ms_per_batch","gpu_ms_per_batch"):
                a=[r[field] for r in results]
                row[field]=statistics.median(a)
                row[field+"_min"],row[field+"_max"]=min(a),max(a)
            for base in ARMS[:2]:
                for metric,key in (("energy_reduction_pct","board_j_per_batch"),("mean_power_change_pct","board_mean_w"),
                                   ("latency_speedup","wall_ms_per_batch")):
                    ratios=[a[key]/v[key] for a,v in zip(results,selected[base])]
                    if metric=="energy_reduction_pct":
                        values=[100*(1-r) for r in ratios]
                    elif metric=="mean_power_change_pct":
                        values=[100*(r-1) for r in ratios]
                    else:
                        values=[1/r for r in ratios]
                    label=metric+"_vs_"+base
                    row[label]=statistics.median(values)
                    row[label+"_min"],row[label+"_max"]=min(values),max(values)
            summaries.append(row)
    energy.write_csv(directory/"summary.csv",summaries)
    return summaries


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("candidate","split","data","checkpoint","out"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--seconds",type=float,default=5.0)
    cli.add_argument("--phases",choices=PHASES,nargs="+",default=PHASES)
    args=cli.parse_args()
    if args.seconds<1 or len(set(args.phases))!=len(args.phases):
        raise ValueError("Use positive unique phases and at least one second per window")
    uuid=os.environ.get("CUDA_VISIBLE_DEVICES","")
    if not uuid.startswith("GPU-") or "," in uuid:
        raise ValueError("Set a single physical CUDA_VISIBLE_DEVICES UUID")
    assert digest(args.data)==DATA_SHA and digest(args.checkpoint)==CHECKPOINT_SHA
    board=energy.Board(uuid)
    board.assert_idle()
    energy_before=board.energy()
    print("NVML board counter mJ",energy_before,flush=True)
    assert "A100" in torch.cuda.get_device_name() and torch.cuda.device_count()==1
    args.out.mkdir(parents=True,exist_ok=False)
    split=load_source("measured_split_benchmark",args.split)
    new=load_source("frozen_new_darcy",args.candidate)
    train_config=train.CONFIGS["darcy_flow"]
    source,_,provenance=train.load_inputs(train_config,4,args.data,split.SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    gpu=subprocess.check_output(["nvidia-smi","-i",uuid,"--query-gpu=uuid,name,driver_version,power.limit","--format=csv,noheader,nounits"],text=True).strip()
    device=torch.device("cuda:0")
    protocol=dict(batch=4,phases=list(args.phases),seconds_per_window_target=args.seconds,
                  paired_orders=ORDERS,seed=split.SEED,input_sha256=split.tensor_hash(source),provenance=provenance,
                  gpu=gpu,host=platform.node(),torch=str(torch.__version__),cuda=torch.version.cuda,
                  cudnn=torch.backends.cudnn.version(),tf32=False,energy_source="NVML total board energy difference, mJ. No idle subtraction.",
                  summary="Median, minimum and maximum of six matched windows. Ratios are paired by replicate. Board W is (end_mJ-start_mJ)/1000 / wall_seconds; J/batch divides by completed iterations. Both CUDA-event and wall latency are measured across each window.",
                  boundaries={"training_forward":"Only training forward graph. Both saved activations and training-specific weight/layout handling included.",
                              "backward_only":"Repeat VJP graph for the same saved forward with fixed cotangent, calculating input + all parameters. No forward, optimizer or gradient accumulation.",
                              "forward_backward":"Immediately paired training forward then direct VJP; fixed state, input and cotangent. No loss/update.",
                              "checkpoint_inference":"Whole checkpoint model in no_grad without CUDA graphs. All arms call the same dynamic grid/lifting/crop/head. Third arm is the training-compatible sep_both block retaining extra saved state."},
                  window_pairing="Same replay count and one-second calibrated warmup across all three arms in each phase; six predetermined balanced permutations.",
                  source_sha256={label:digest(path) for label,path in (
                      ("measurement_entry",Path(__file__)),("candidate",args.candidate),("split_helper",args.split),
                      ("energy_driver",Path(energy.__file__)),("inference_driver",Path(infer.__file__)),
                      ("training_driver",Path(train.__file__)))})
    energy.write_json(args.out/"protocol.json",protocol)
    for mode in ("training","inference"):
        phases=[p for p in args.phases if (p=="checkpoint_inference")== (mode=="inference")]
        if not phases: continue
        # Match the historical non-graph inference policy. The split training driver remains strict deterministic FP32.
        torch.backends.cudnn.benchmark=mode=="inference"
        torch.backends.cudnn.deterministic=mode!="inference"
        with torch.set_grad_enabled(mode=="training"):
            maker=training_arms(source,device,split,new) if mode=="training" else inference_arms(source,device,args.checkpoint,new)
            phases_fns,validate,meta=maker
            energy.write_json(args.out/f"state_{mode}.json",meta)
            for when in ("before",):
                checks=validate()
                energy.write_json(args.out/f"checks_{mode}_{when}.json",checks)
                assert_valid(checks)
            print(mode,"validated",flush=True)
            for phase in phases:
                fns=phases_fns[phase]
                c=calibrate(board,fns,args.seconds)
                energy.write_json(args.out/f"iterations_{phase}.json",c)
                # A fixed, separate phase is measured for long enough that cumulative energy has resolved.
                for rep,order in enumerate(ORDERS):
                    for pos,arm in enumerate(order):
                        board.assert_idle()
                        fn=fns[arm]
                        energy.run_work(fn,c["warmup_iterations"])
                        start=torch.cuda.Event(enable_timing=True)
                        end=torch.cuda.Event(enable_timing=True)
                        start.record();end.record();end.synchronize()
                        counter=itertools.count()
                        def with_events():
                            i=next(counter)
                            if i==0: start.record()
                            out=fn()
                            if i+1==c["iterations"]: end.record()
                            return out
                        row,telemetry=energy.measure_window(board,with_events,c["iterations"])
                        row.update(phase=phase,backend=arm,replicate=rep,position=pos,
                                   gpu_ms_per_batch=start.elapsed_time(end)/c["iterations"])
                        energy.write_json(args.out/f"window_{phase}_{rep}_{pos}.json",dict(result=row,telemetry=telemetry))
                    print(phase,"replicate",rep+1,"/ 6",flush=True)
            checks=validate()
            energy.write_json(args.out/f"checks_{mode}_after.json",checks)
            assert_valid(checks)
            del maker,phases_fns,validate
    summarize(args.out)
    board.assert_idle()
    energy.write_json(args.out/"complete.json",dict(phases=args.phases,windows=18*len(args.phases)))


if __name__=="__main__":
    main()
