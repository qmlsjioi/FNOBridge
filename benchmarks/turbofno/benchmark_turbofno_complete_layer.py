"""A complete real-input FNO layer on the fixed 120-shape TurboFNO support."""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import threading
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from spectral_backend import SpectralLibrary


ARMS = {'turbofno': 0, 'fnobridge': 2}
THRESHOLD = 1e-4


@triton.jit
def _embed(x, means, cos, sin, packed, size: tl.constexpr, bsz: tl.constexpr,
           channels: tl.constexpr, side: tl.constexpr, block: tl.constexpr):
    # Write contiguous [Cin,B,H,W,2] for the C2C kernels.
    i = tl.program_id(0) * block + tl.arange(0, block)
    mask = i < size
    pixel = i % (side * side)
    h = pixel // side
    b = (i // (side * side)) % bsz
    c = i // (side * side * bsz)
    bc = b * channels + c
    v = 2 * tl.load(x + bc * (side * side) + pixel, mask, 0) - tl.load(means + bc * side + h, mask, 0)
    tl.store(packed + 2*i, v * tl.load(cos + h), mask)
    tl.store(packed + 2*i + 1, v * tl.load(sin + h), mask)


@triton.jit
def _endpoint(spec, spatial, bias, cos, sin, size: tl.constexpr, bsz: tl.constexpr,
              channels: tl.constexpr, side: tl.constexpr, block: tl.constexpr):
    # spatial starts as the cuDNN 1x1 projection and ends as contiguous NCHW output.
    i = tl.program_id(0) * block + tl.arange(0, block)
    mask = i < size
    pixel = i % (side * side)
    h = pixel // side
    b = i // (side * side * channels)
    c = i // (side * side) % channels
    j = 2 * ((c * bsz + b) * side * side + pixel)
    real = tl.load(spec + j, mask, 0)
    imag = tl.load(spec + j + 1, mask, 0)
    s = real * tl.load(cos + h) + imag * tl.load(sin + h)
    v = s + tl.load(spatial + i, mask, 0) + tl.load(bias + c, mask, 0)
    tl.store(spatial + i, 0.5 * v * (1 + tl.erf(v * 0.7071067811865476)), mask)


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


class GpuAudit:
    def __init__(self, uuid):
        self.uuid = uuid
        self.stop = threading.Event()
        self.problem = None
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()

    def sample(self, stage):
        output = subprocess.check_output(['nvidia-smi', '-i', self.uuid, '--query-compute-apps=pid',
                                          '--format=csv,noheader,nounits'], text=True)
        seen = [int(r[0].strip()) for r in csv.reader(output.splitlines()) if r]
        return dict(stage=stage, time_unix=time.time(), gpu_uuid=self.uuid, seen=seen,
                    benchmark_pid=os.getpid(), foreign=[p for p in seen if p != os.getpid()])

    def monitor(self):
        while not self.stop.wait(1):
            try:
                row = self.sample('background')
                if row['foreign']:
                    self.problem = str(row)
                    return
            except Exception as e:
                self.problem = repr(e)
                return

    def check(self, stage):
        row = self.sample(stage)
        if row['foreign'] or self.problem:
            raise RuntimeError(f'GPU process audit failed: {self.problem or row}')
        return row

    def close(self):
        self.stop.set()
        self.thread.join()


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph


def timed(graph, repeats):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats


def evaluate(x, weight, skip_weight, bias, snapshots):
    # Each batch slice is checked in FP64 after the native workspaces have been freed.
    # The real reference uses the ordinary two-band rfft2/irfft2 definition directly.
    bsz, cin, side, _ = x.shape
    cout = weight.shape[0]
    matrix = weight.to(torch.complex128)
    projection = skip_weight.double().view(cout, cin)
    bias = bias.double().view(cout, 1, 1)
    angle = torch.arange(side, device=x.device, dtype=torch.float64) * (2*math.pi*32/side)
    phase = torch.polar(torch.ones_like(angle), angle).view(1, side, 1)
    labels = ('spectral', 'native_complex', 'output')
    norms = {k: 0.0 for k in labels}
    errors = {arm: {k: [0.0, 0.0] for k in labels} for arm in ARMS}
    for b in range(bsz):
        field = x[b].double()
        xf = torch.fft.rfft2(field)
        half = torch.zeros(cout, side, side//2+1, dtype=torch.complex128, device=x.device)
        for band in (slice(-32, None), slice(0, 32)):
            modes = xf[:, band, :64].reshape(cin, -1)
            half[:, band, :64] = (matrix @ modes).view(cout, 32, 64)
        spectral = torch.fft.irfft2(half, s=(side, side))
        skip = (projection @ field.view(cin, -1)).view(cout, side, side)
        output = F.gelu(spectral + skip + bias, approximate='none')
        # The C2C output prior to demodulation retains the analytic signal:
        # DC has unit weight; the nonzero positive width frequencies have twice the weight.
        shifted = torch.zeros(cout, side, side, device=x.device, dtype=torch.complex128)
        shifted[:, :32, :64] = half[:, -32:, :64]
        shifted[:, 32:64, :64] = half[:, :32, :64]
        shifted[:, :64, 1:64].mul_(2)
        native = torch.fft.ifft2(shifted)
        refs = (spectral, native, output)
        for key, ref in zip(labels, refs):
            norms[key] += torch.linalg.vector_norm(ref).square().item()
        for arm, (host_spec, host_out) in snapshots.items():
            actual_native = host_spec[:, b].to(device=x.device, dtype=torch.complex128)
            actual_spectral = (actual_native * phase.conj()).real
            actual_out = host_out[b].to(device=x.device, dtype=torch.float64)
            for key, val, ref in zip(labels, (actual_spectral, actual_native, actual_out), refs):
                diff = val - ref
                errors[arm][key][0] += torch.linalg.vector_norm(diff).square().item()
                err = diff.abs().amax().item()
                errors[arm][key][1] = max(errors[arm][key][1], err) if math.isfinite(err) else math.inf
    results = {}
    for arm, values in errors.items():
        data = {}
        for key, (square_sum, mx) in values.items():
            data[key+'_rel_l2'] = math.sqrt(square_sum/max(norms[key],1e-300))
            data[key+'_max_abs'] = mx
        finite = all(math.isfinite(v) for v in data.values())
        passed = finite and all(data[k+'_rel_l2'] <= THRESHOLD for k in labels)
        results[arm] = dict(**{k:v if math.isfinite(v) else None for k,v in data.items()},
                            finite=finite, passed=passed)
    return results


def run_case(index, shape, lib, args, watch):
    b, h, cin, cout = shape
    audits = [watch.check('begin')]
    start = time.monotonic()
    seed = 20261207 + index
    rng = torch.Generator(device='cuda').manual_seed(seed)
    def rand(*dims, dtype=torch.float32):
        return torch.randn(dims, dtype=dtype, device='cuda', generator=rng)
    x = rand(b, cin, h, h)
    weight = rand(cout, cin, dtype=torch.complex64) / math.sqrt(cin)
    # Both native products use alpha=(1-i). Pack the same effective W for both.
    packed_weight = (weight / (1-1j)).contiguous()
    skip_weight = rand(cout, cin, 1, 1) / math.sqrt(cin)
    bias = 0.05 * rand(cout)
    phi = torch.arange(h, device='cuda', dtype=torch.float64) * (2*math.pi*32/h)
    cos, sin = phi.cos().float(), phi.sin().float()
    means = torch.empty((b,cin,h,1), device='cuda')
    packed = torch.empty((cin,b,h,h), device='cuda', dtype=torch.complex64)
    native = torch.empty((cout,b,h,h), device='cuda', dtype=torch.complex64)
    output = torch.empty((b,cout,h,h), device='cuda')
    torch.cuda.empty_cache()
    snapshots, raw, graphs = {}, [], {}
    with lib.context(b,h,cin,cout) as ctx:
        def layer(arm):
            torch.mean(x, dim=-1, keepdim=True, out=means)
            _embed[(triton.cdiv(x.numel(),256),)](x,means,cos,sin,torch.view_as_real(packed),
                                                   x.numel(),b,cin,h,256)
            ctx.run(ARMS[arm], packed, packed_weight, native)
            torch.ops.aten.cudnn_convolution.out(x,skip_weight,[0,0],[1,1],[1,1],1,False,True,False,out=output)
            _endpoint[(triton.cdiv(output.numel(),256),)](torch.view_as_real(native),output,bias,cos,sin,
                                                         output.numel(),b,cout,h,256)
        for name in ARMS:
            graphs[name] = capture(lambda: layer(name))
        probes = {arm:timed(g,5) for arm,g in graphs.items()}
        repeats = max(5, min(400, math.ceil(args.target_ms / min(probes.values()))))
        for trial in range(args.trials):
            audits.append(watch.check(f'trial_{trial}'))
            order = list(ARMS) if trial % 2 == 0 else list(reversed(ARMS))
            for position, arm in enumerate(order):
                for _ in range(max(10,math.ceil(100/probes[arm]))):
                    graphs[arm].replay()
                torch.cuda.synchronize()
                for sample in range(args.samples):
                    ms = timed(graphs[arm], repeats)
                    raw.append(dict(backend=arm,trial=trial,sample=sample,position=position,
                                    repeats=repeats,ms=ms))
        for name in ARMS:
            graphs[name].replay()
            torch.cuda.synchronize()
            snapshots[name] = (native.cpu(), output.cpu())
        graphs.clear()
        torch.cuda.synchronize()
    del layer, means, packed, native, output, packed_weight
    torch.cuda.empty_cache()
    checks = evaluate(x, weight, skip_weight, bias, snapshots)
    audits.append(watch.check('end'))
    return dict(index=index, shape=shape, seed=seed, timings=raw, checks=checks, audits=audits,
                elapsed_seconds=time.monotonic()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--lib', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--indices', nargs='+', type=int, help='smoke run only')
    parser.add_argument('--trials', default=2, type=int)
    parser.add_argument('--samples', default=7, type=int)
    parser.add_argument('--target-ms', default=50., type=float)
    args = parser.parse_args()
    shapes = json.loads(args.manifest.read_text())
    expected={(b,h,c,n) for b in (1,2,4,8,16) for h in (128,256,512)
              for c in (16,32,64,128) for n in (64,128)}
    assert len(shapes)==len(expected)==120 and set(map(tuple,shapes))==expected
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu.startswith('GPU-') and ',' not in gpu and torch.cuda.device_count()==1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    assert torch.cuda.get_device_capability()==(8,0)
    source=Path(__file__).resolve()
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    proto=dict(cases=shapes, indices=args.indices, seed_base=20261207, trials=args.trials,
               samples=args.samples,target_ms=args.target_ms,threshold=THRESHOLD,
               manifest_sha256=digest(args.manifest), source_sha256=digest(source),lib_sha256=digest(args.lib),
               py_shim_sha256=digest(source.with_name('spectral_backend.py')),
               host=platform.node(),device=torch.cuda.get_device_name(),gpu_uuid=gpu,
               torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
               triton=triton.__version__, backend_ids=ARMS, tf32=False, cuda_graph=True, oracle_selection=False,
               kernel_512_repaired=False,contract='Real contiguous NCHW dense input and output; real 1x1 spatial projection with independent weights, channel bias, exact-erf GELU; two signed height bands Kh=32 and Kw=64 positive-width modes, same complex matrix W at every selected frequency.',
               adapter='Both paths time mean over width, real-to-complex embedding and +32 modulation, spectral C2C pipeline with its native normalization adapter, cuDNN 1x1, demodulation and real projection fused with bias/add/GELU. W/(1-i) and phase tables prepacked identically.',
               baseline='Original TurboFNO 2D_D spectral kernels within the matched full-layer wrapper. Public output reflection and normalization adapter timed. No 512 tile repair.',
               ours='Fixed Fig4(b) FNOBridge C2C pruned spectral schedule with the identical full-layer wrapper.',
               reference='Independent float64/complex128 rfft2, double bandwise dense contraction with W, irfft2, dense real matrix multiply for skip, exact GELU. Validate real spectral, entire complex intermediate and post-GELU output of graph replay.',
               timing='CUDA events over complete steady-state graph replay; two reversed arm orders, same repetitions per case; median of all 14 samples per arm. Includes casting, layout, both branches and endpoint. No plan creation, D2H or verification inside timing.',
               results_policy='Time all 120 including numerical failures; pass requires both arms finite and each of the three relative L2 errors <= 1e-4.')
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'cases').mkdir(exist_ok=True)
    pp=args.out/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=proto:
        raise RuntimeError('Incompatible protocol in existing output directory')
    atomic_json(pp,proto)
    lib=SpectralLibrary(args.lib.resolve())
    watch=GpuAudit(gpu)
    try:
        for index in range(len(shapes)) if args.indices is None else args.indices:
            dst=args.out/'cases'/f'{index:03d}.json'
            if dst.exists():
                continue
            print('Starting',index,shapes[index],flush=True)
            with torch.inference_mode():
                record=run_case(index,shapes[index],lib,args,watch)
            atomic_json(dst,record)
            print('Completed',index,shapes[index],{k:v['passed'] for k,v in record['checks'].items()},
                  f"{record['elapsed_seconds']:.2f}s",flush=True)
            gc.collect();torch.cuda.empty_cache()
    finally:
        watch.close()
    atomic_json(args.out/'complete.json',dict(cases=120 if args.indices is None else len(args.indices),
                                            time_unix=time.time()))


if __name__=='__main__':
    main()
