"""Measured complete forward, with an unchanged baseline and independent FP64 reference."""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

import torch
import triton

import benchmark_fnobridge_3d_forward as base
from direct_forward import Direct


TUNE_INDICES = (0, 9, 2, 15, 20, 23, 25, 30)
TUNE_ARMS = (base.BASELINE, 'direct', 'direct_sgemm', 'direct_pruned', 'direct_pruned_sgemm')


def evaluate(c, arms, args, raw, validate, audit):
    s = c.shape
    audit(c.label + ':begin')
    x, w, skip, bias = base.make_data(s, 'cuda', c.seed)
    packed = w.permute(0,3,4,5,1,2).contiguous().view(s.p,s.cin,s.cout)
    truth = base.reference(s,x,w,skip,bias)
    graphs = {}
    implementations = {}
    stream = torch.cuda.Stream()
    for name in arms:
        fn = (base.Forward(s,x,packed,skip,bias,name) if name == base.BASELINE
              else Direct(s,x,packed,skip,bias,name))
        implementations[name] = fn
        graphs[name] = base.graph_for(fn, stream)
        stats = base.errors(fn, truth)
        validate.write(json.dumps(dict(case=c.label, arm=name, **stats)) + '\n')
        validate.flush()
        if not stats['passed']:
            raise RuntimeError(f'{c.label} {name} failed: {stats}')
    del truth
    repeats = max(4, min(1024, math.ceil(args.target_ms / min(base.measure(g, 10) for g in graphs.values()))))
    medians = {name: [] for name in arms}
    for trial in range(args.trials):
        audit(f'{c.label}:trial_{trial}')
        rotate = (trial//2) % len(arms)
        order = arms[rotate:]+arms[:rotate]
        if trial%2:
            order = order[::-1]
        for position, name in enumerate(order):
            base.measure(graphs[name], 4)
            samples = []
            for sample in range(args.samples):
                ms = base.measure(graphs[name], repeats)
                raw.writerow([c.label,name,trial,position,sample,repeats,ms])
                samples.append(ms)
            medians[name].append(statistics.median(samples))
    audit(c.label + ':end')
    med = {name: statistics.median(vals) for name, vals in medians.items()}
    graphs.clear()
    return [dict(case=c.label, group=c.group, arm=name, ms=val, speedup=med[base.BASELINE]/val,
                 **vars(s), seed=c.seed) for name, val in med.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--phase', choices=['tune','formal'], required=True)
    ap.add_argument('--trials', type=int, default=6)
    ap.add_argument('--samples', type=int, default=5)
    ap.add_argument('--target-ms', type=float, default=75)
    args = ap.parse_args()
    cases = base.load_cases(args.manifest)
    if args.phase == 'tune':
        cases = [cases[i] for i in TUNE_INDICES]
        arms_for = lambda s: TUNE_ARMS
    else:
        from frozen_policy import choose
        arms_for = lambda s: (base.BASELINE, choose(s))
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    if not uuid.startswith('GPU-') or ',' in uuid:
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to the single physical GPU UUID.')
    root = Path(__file__).parent
    files = [*sorted(root.glob('*.py')),args.manifest]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    args.output.mkdir(exist_ok=False,parents=True)
    proto = dict(phase=args.phase,gpu=uuid,torch=str(torch.__version__),triton=triton.__version__,
                 cudnn=torch.backends.cudnn.version(),cuda=torch.version.cuda,
                 nvidia_smi=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,power.limit','--format=csv,noheader'],text=True).strip(),
                 source_sha256=hashes,case_arms={c.label:arms_for(c.shape) for c in cases},
                 tf32=False,dtype='FP32/complex64',layout='NCDHW',reference='FP64 four quadrants, rel-L2 spectral and full output <=1e-4',
                 timing='CUDA graph and CUDA events, complete forward through exact GELU, ratio of medians of trial medians',
                 trials=args.trials,samples=args.samples,target_ms=args.target_ms)
    (args.output/'protocol.json').write_text(json.dumps(proto,indent=2)+'\n')
    all_rows = []
    with (args.output/'raw_samples.csv').open('w',newline='') as r,(args.output/'correctness.jsonl').open('w') as v,(args.output/'gpu_audit.jsonl').open('w') as a,(args.output/'per_arm.csv').open('w',newline='') as f:
        raw = csv.writer(r)
        raw.writerow(['case','arm','trial','position','sample','repeats','ms'])
        writer = None
        for c in cases:
            print('Running',c.label,flush=True)
            rows=evaluate(c,arms_for(c.shape),args,raw,v,lambda phase:base.check_gpu_processes(uuid,a,phase))
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            all_rows.extend(rows)
            print(c.label,{v['arm']:round(v['speedup'],4) for v in rows},flush=True)
            f.flush()
            r.flush()
            gc.collect()
            torch.cuda.empty_cache()
    groups={}
    for g in dict.fromkeys(c.group for c in cases):
        values=[r['speedup'] for r in all_rows if r['group']==g and r['arm']!=base.BASELINE]
        if args.phase=='formal':
            groups[g]=dict(cases=len(values),geomean=statistics.geometric_mean(values),minimum=min(values),maximum=max(values),wins=sum(x>1 for x in values))
    (args.output/'complete.json').write_text(json.dumps(dict(groups=groups,cases=len(cases)),indent=2)+'\n')
    print(groups,flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        main()
