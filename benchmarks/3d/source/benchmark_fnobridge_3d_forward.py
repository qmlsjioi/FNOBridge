"""Fixed-manifest dense 3-D FNO forward comparison for the ICASSP response.

GPU: python benchmark_fnobridge_3d_forward.py --output /path/to/new/result [--manifest shapes.csv]
CPU semantic check: TRITON_INTERPRET=1 python benchmark_fnobridge_3d_forward.py --cpu-check
Requires PyTorch and Triton; the GPU run uses cuFFT, cuBLAS, cuDNN and CUDA Graphs.
"""

import argparse
import csv
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _copy_modes(spectrum, packed, B: tl.constexpr, C: tl.constexpr,
                D: tl.constexpr, H: tl.constexpr, WF: tl.constexpr,
                KD: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
                GATHER: tl.constexpr, TM: tl.constexpr, TC: tl.constexpr):
    # Packed grid: [quadrant, kd, kh, kw, batch, channel, real/imag].
    p = tl.program_id(0) * TM + tl.arange(0, TM)
    c2 = tl.program_id(1) * TC + tl.arange(0, TC)
    b = tl.program_id(2)
    band = p // (KD * KH * KW)
    di = (p // (KH * KW)) % KD + (band // 2) * (D - KD)
    hi = (p // KW) % KH + (band % 2) * (H - KH)
    wi = p % KW
    vox = (di * H + hi) * WF + wi
    i = (b * C + c2 // 2) * (D * H * WF * 2) + c2 % 2
    source = vox[:, None] * 2 + i[None, :]
    target = (p[:, None] * B + b) * (C * 2) + c2[None, :]
    mask = (p[:, None] < 4 * KD * KH * KW) & (c2[None, :] < 2 * C)
    if GATHER:
        tl.store(packed + target, tl.load(spectrum + source, mask, other=0), mask)
    else:
        tl.store(spectrum + source, tl.load(packed + target, mask, other=0), mask)


@triton.jit
def _join(spectral, skip, bias, result, N: tl.constexpr, V: tl.constexpr,
          C: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    val = tl.load(spectral + idx, mask, other=0) * SCALE
    val += tl.load(skip + idx, mask, other=0)
    val += tl.load(bias + (idx // V) % C, mask, other=0)
    tl.store(result + idx, (0.5 * val) * (1 + tl.erf(val * 0.7071067811865476)), mask)


@dataclass(frozen=True)
class Shape:
    batch: int
    depth: int
    height: int
    width: int
    cin: int = 32
    cout: int = 32
    kd: int = 8
    kh: int = 8
    kw: int = 8

    @property
    def spatial(self):
        return self.depth, self.height, self.width

    @property
    def p(self):
        return 4 * self.kd * self.kh * self.kw

    def bands(self):
        for d in (slice(0, self.kd), slice(-self.kd, None)):
            for h in (slice(0, self.kh), slice(-self.kh, None)):
                yield (slice(None), slice(None), d, h, slice(0, self.kw))


MANIFEST = tuple(Shape(b, n, n, n) for n in (32, 64) for b in (1, 4))
BASELINE = "cuda_libraries"
COMMON = "fnobridge_common"
PRUNED = "fnobridge_width_pruned"
ARMS = (BASELINE, COMMON, PRUNED)
TOLERANCE = 1e-4


@dataclass(frozen=True)
class Case:
    label: str
    group: str
    seed: int
    shape: Shape


def load_cases(path):
    if path is None:
        return [Case(f'b{s.batch}_n{s.depth}_c{s.cin}_k{s.kd}', 'original', 3150+i, s)
                for i, s in enumerate(MANIFEST)]
    cases = []
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            values = {f.name: int(row[f.name]) for f in fields(Shape)}
            s = Shape(**values)
            if (min(values.values()) < 1 or 2*s.kd > s.depth or
                    2*s.kh > s.height or s.kw > s.width//2 + 1):
                raise ValueError(f'Invalid 3-D grid or overlapping retained bands: {row}')
            if not row['case'].strip() or not row['group'].strip():
                raise ValueError(f'Missing case or group: {row}')
            cases.append(Case(row['case'], row['group'], int(row['seed']), s))
    if (not cases or len({c.label for c in cases}) != len(cases) or
            len({c.shape for c in cases}) != len(cases)):
        raise ValueError(f'Expected a nonempty manifest with unique case labels and shapes: {path}')
    return cases


def make_data(s, device, seed):
    rng = torch.Generator(device=device).manual_seed(seed)

    def rand(*size):
        return torch.randn(size, dtype=torch.float32, device=device, generator=rng)

    x = rand(s.batch, s.cin, *s.spatial)
    # Four independent mode-specific weight blocks in conventional [Cin,Cout,Kd,Kh,Kw] order.
    size = (4, s.cin, s.cout, s.kd, s.kh, s.kw)
    w = torch.complex(rand(*size), rand(*size)) / math.sqrt(2 * s.cin)
    skip = rand(s.cout, s.cin, 1, 1, 1) / math.sqrt(s.cin)
    bias = rand(s.cout) * 0.05
    return x, w, skip, bias


def reference(s, x, weight, skip, bias):
    # Independent FP64/complex128 implementation: full spectrum and four direct contractions.
    x = x.double()
    xhat = torch.fft.rfftn(x, dim=(-3, -2, -1))
    yhat = torch.zeros((s.batch, s.cout, *xhat.shape[-3:]), device=x.device,
                       dtype=torch.complex128)
    for idx, band in enumerate(s.bands()):
        yhat[band] = torch.einsum('bidhw,iodhw->bodhw', xhat[band], weight[idx].to(torch.complex128))
    y = torch.fft.irfftn(yhat, s=s.spatial, dim=(-3, -2, -1))
    z = F.gelu(y + F.conv3d(x, skip.double()) + bias.double().view(1, -1, 1, 1, 1))
    return y, z


class Forward:
    def __init__(self, s, x, packed_weight, skip_weight, bias, name):
        self.s, self.x, self.weight = s, x, packed_weight
        self.skip_weight, self.bias, self.name = skip_weight, bias, name
        self.pruned = name == PRUNED
        wf = s.width // 2 + 1
        nw = s.kw if self.pruned else wf

        def empty(c, spatial, complex_=False):
            return torch.empty((s.batch, c, *spatial), device=x.device,
                               dtype=torch.complex64 if complex_ else torch.float32)

        def modes(c):
            return torch.empty((s.p, s.batch, c), dtype=torch.complex64, device=x.device)

        self.xfull = empty(s.cin, (s.depth, s.height, nw), True)
        self.yfull = empty(s.cout, (s.depth, s.height, nw), True)
        self.xp, self.yp = modes(s.cin), modes(s.cout)
        self.spectral = empty(s.cout, s.spatial)
        self.skip = empty(s.cout, s.spatial)
        self.output = empty(s.cout, s.spatial)
        if self.pruned:
            self.width_in = empty(s.cin, (s.depth, s.height, wf), True)
            self.narrow_in = torch.empty_like(self.xfull)
            self.narrow_out = torch.empty_like(self.yfull)
            self.width_out = empty(s.cout, (s.depth, s.height, wf), True)
        # The fused endpoint normalizes unnormalized inverse transforms.
        self.inv_scale = 1.0 if name == BASELINE else 1.0 / math.prod(s.spatial)

    def copy_modes(self, spectrum, packed, gather):
        s = self.s
        c = packed.size(-1)
        if self.name == BASELINE:
            bands = packed.view(4, s.kd, s.kh, s.kw, s.batch, c)
            for i, band in enumerate(s.bands()):
                view = spectrum[band].permute(2, 3, 4, 0, 1)
                if gather:
                    bands[i].copy_(view)
                else:
                    view.copy_(bands[i])
        else:
            grid = (triton.cdiv(s.p, 16), triton.cdiv(2 * c, 32), s.batch)
            _copy_modes[grid](torch.view_as_real(spectrum), torch.view_as_real(packed),
                              s.batch, c, s.depth, s.height, spectrum.size(-1),
                              s.kd, s.kh, s.kw, gather, 16, 32, num_warps=4)

    def run(self):
        s = self.s
        if self.pruned:
            torch.fft.rfft(self.x, dim=-1, out=self.width_in)
            self.narrow_in.copy_(self.width_in[..., :s.kw])
            torch.fft.fft2(self.narrow_in, dim=(-3, -2), out=self.xfull)
        else:
            torch.fft.rfftn(self.x, dim=(-3, -2, -1), out=self.xfull)
        self.copy_modes(self.xfull, self.xp, True)
        torch.bmm(self.xp, self.weight, out=self.yp)
        self.yfull.zero_()
        self.copy_modes(self.yfull, self.yp, False)
        if self.pruned:
            torch.fft.ifft2(self.yfull, dim=(-3, -2), norm='forward', out=self.narrow_out)
            self.width_out.zero_()
            self.width_out[..., :s.kw].copy_(self.narrow_out)
            torch.fft.irfft(self.width_out, n=s.width, dim=-1, norm='forward', out=self.spectral)
        else:
            norm = 'backward' if self.name == BASELINE else 'forward'
            torch.fft.irfftn(self.yfull, s=s.spatial, dim=(-3, -2, -1), norm=norm, out=self.spectral)
        if self.x.is_cuda:
            torch.ops.aten.cudnn_convolution.out(self.x, self.skip_weight, [0]*3, [1]*3, [1]*3,
                                                  1, False, True, False, out=self.skip)
        else:
            self.skip.copy_(F.conv3d(self.x, self.skip_weight))
        if self.name == BASELINE:
            torch.add(self.spectral, self.skip, out=self.output)
            self.output.add_(self.bias.view(1, -1, 1, 1, 1))
            torch.ops.aten.gelu.out(self.output, approximate='none', out=self.output)
        else:
            n, volume = self.output.numel(), math.prod(s.spatial)
            _join[(triton.cdiv(n, 256),)](self.spectral, self.skip, self.bias, self.output,
                                          n, volume, s.cout, self.inv_scale, 256, num_warps=4)
        return self.output


def build(s, device, seed):
    x, w, skip, bias = make_data(s, device, seed)
    packed = w.permute(0, 3, 4, 5, 1, 2).contiguous().view(s.p, s.cin, s.cout)
    arms = {name: Forward(s, x, packed, skip, bias, name) for name in ARMS}
    return x, w, skip, bias, arms


def errors(arm, truth):
    stats = {}
    for label, candidate, reference_value in [('spectral', arm.spectral, truth[0]),
                                               ('output', arm.output, truth[1])]:
        scale = arm.inv_scale if label == 'spectral' else 1.0
        delta = candidate.double().mul_(scale).sub_(reference_value)
        stats[label + '_rel_l2'] = (torch.linalg.vector_norm(delta) /
                                     torch.linalg.vector_norm(reference_value)).item()
        stats[label + '_max_abs'] = delta.abs().amax().item()
    stats['passed'] = all(math.isfinite(v) for v in stats.values()) and max(
        stats['spectral_rel_l2'], stats['output_rel_l2']) <= TOLERANCE
    return stats


def cpu_check(output):
    if os.environ.get('TRITON_INTERPRET') != '1':
        raise SystemExit('Use TRITON_INTERPRET=1 to exercise the actual Triton kernels on CPU.')
    torch.set_num_threads(2)
    # Different channels and odd dimensions exercise boundary masks and inverse sizes.
    cases = [Shape(2, 12, 10, 8, 3, 5, 3, 2, 3), Shape(1, 9, 11, 7, 3, 5, 2, 3, 2),
             Shape(1, 8, 10, 8, 5, 3, 4, 5, 5)]
    evidence = []
    for i, s in enumerate(cases):
        x, w, skip, bias, arms = build(s, 'cpu', 1500 + i)
        truth = reference(s, x, w, skip, bias)
        for name, arm in arms.items():
            arm.run()
            result = errors(arm, truth)
            evidence.append(dict(shape=asdict(s), arm=name, **result))
            print(s.spatial, name, result)
            if not result['passed']:
                raise RuntimeError('CPU semantic check failed')
    if output:
        directory = Path(output)
        directory.mkdir(parents=True, exist_ok=False)
        payload = dict(device='CPU', triton_interpreter=True, timing_measured=False,
                       torch=str(torch.__version__), triton=triton.__version__,
                       threshold_relative_l2=TOLERANCE, checks=evidence)
        (directory / 'cpu_validation.json').write_text(json.dumps(payload, indent=2) + '\n')


def graph_for(arm, stream):
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            arm.run()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        arm.run()
    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()
    return graph


def measure(graph, repeats):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats


def check_gpu_processes(gpu_uuid, audit, phase):
    inventory = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                '--format=csv,noheader,nounits'], capture_output=True,
                               text=True, check=True).stdout
    pids = [row[1].strip() for row in csv.reader(inventory.splitlines())
            if row and row[0].strip() == gpu_uuid]
    foreign = [pid for pid in pids if pid != str(os.getpid())]
    audit.write(json.dumps(dict(time_unix=time.time(), phase=phase, gpu_uuid=gpu_uuid,
                                bench_pid=os.getpid(), seen_pids=pids, foreign=foreign)) + '\n')
    audit.flush()
    if foreign:
        raise RuntimeError(f'{phase}: foreign GPU processes on {gpu_uuid}: {foreign}')


def timed_case(s, device, seed, args, raw_writer, validation_file, label, audit_gpu):
    audit_gpu(label + ':begin')
    x, w, skip, bias, arms = build(s, device, seed)
    truth = reference(s, x, w, skip, bias)
    stream = torch.cuda.Stream()
    graphs = {}
    valid = True
    for name, arm in arms.items():
        graphs[name] = graph_for(arm, stream)
        stats = errors(arm, truth)
        print(label, name, 'correctness', stats, flush=True)
        validation_file.write(json.dumps({'case': label, 'arm': name, **stats}) + '\n')
        valid = valid and stats['passed']
    validation_file.flush()
    if not valid:
        return [], False
    del truth
    probe = min(measure(graphs[name], 10) for name in ARMS)
    repeats = max(4, min(1024, math.ceil(args.target_ms / probe)))
    trial_medians = {name: [] for name in ARMS}
    for trial in range(args.trials):
        audit_gpu(f'{label}:trial_{trial}')
        rotate = (trial // 2) % len(ARMS)
        order = ARMS[rotate:] + ARMS[:rotate]
        if trial % 2:
            order = tuple(reversed(order))
        for position, name in enumerate(order):
            graph = graphs[name]
            measure(graph, 4)
            samples = []
            for sample in range(args.samples):
                ms = measure(graph, repeats)
                samples.append(ms)
                raw_writer.writerow([label, name, trial, position, sample, repeats, ms])
            trial_medians[name].append(statistics.median(samples))
    audit_gpu(label + ':end')
    median = {name: statistics.median(v) for name, v in trial_medians.items()}
    result = []
    for name, med in median.items():
        vals = trial_medians[name]
        result.append(dict(case=label, **asdict(s), arm=name, median_ms=med,
                           speedup_vs_cuda_libraries=median[BASELINE] / med,
                           min_trial_median_ms=min(vals), max_trial_median_ms=max(vals),
                           trial_median_cv_pct=statistics.stdev(vals)*100/statistics.mean(vals)))
    return result, True


def benchmark(args):
    if args.trials < 2 or args.samples < 1 or args.target_ms <= 0:
        raise ValueError('Expected at least two trials, one sample and a positive target duration.')
    cases = load_cases(args.manifest)
    if not torch.cuda.is_available() or not torch.backends.cudnn.is_available():
        raise RuntimeError('The formal test requires a CUDA GPU with cuDNN.')
    torch.cuda.set_device(args.device)
    device = torch.device('cuda', args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    smi = subprocess.run(['nvidia-smi', '--query-gpu=index,name,uuid,driver_version,memory.total',
                          '--format=csv,noheader'], capture_output=True, text=True, check=False)
    props = torch.cuda.get_device_properties(device)
    inventory = {row[2].strip() for row in csv.reader(smi.stdout.splitlines()) if len(row) == 5}
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    uuid = str(getattr(props, 'uuid', '')).removeprefix('GPU-')
    selected_uuid = (visible[args.device] if args.device < len(visible) and
                     visible[args.device] in inventory else 'GPU-' + uuid)
    if selected_uuid not in inventory:
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to the full selected GPU UUID for process auditing.')
    protocol = dict(manifest=[asdict(c.shape) for c in cases], backend_order=ARMS, oracle_selection=False,
                    shape_order='as listed above', dtype='float32/complex64; TF32 disabled',
                    input_layout='NCDHW', mode_support='4 disjoint Kd x Kh x Kw blocks; weights per frequency',
                    timing='CUDA-event steady-state complete layer, input through post-GELU; CUDA Graphs; alternating rotated backend order',
                    baseline='cuFFT rank-3, four direct ATen copies into final mode-major layout, single cuBLAS batched GEMM, four direct scatter copies, cuFFT rank-3 inverse, cuDNN conv3d 1x1x1, separate add+bias+exact GELU',
                    common='full rank-3 cuFFT; one indexed four-block gather/scatter per direction, same cuBLAS and cuDNN, fused inverse normalization+add+bias+exact GELU',
                    pruned='common data bridge with width RFFT, contiguous first Kw columns, 2D FFT along D/H; inverse 2D FFT on Kw then full width IRFFT. Depth/height modes selected by gather/scatter',
                    initialization='torch seed 3150+i; same input, per-mode random weights, skip projection, bias for each backend; invariant weights prepacked for all',
                    validation='per shape and arm after graph replay: complete output and normalized spectral branch vs independent FP64 four-block einsum reference',
                    relative_l2_threshold=TOLERANCE, trials=args.trials, samples=args.samples, target_ms=args.target_ms,
                    gpu_ordinal=args.device, gpu_name=props.name, gpu_uuid=selected_uuid,
                    capability=list(torch.cuda.get_device_capability(device)), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                    torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), triton=triton.__version__,
                    python=platform.python_version(), gpu_inventory=smi.stdout.strip(),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if args.manifest:
        protocol.update(manifest_file=args.manifest.name,
                        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                        case_metadata=[dict(case=c.label, group=c.group, seed=c.seed) for c in cases],
                        initialization='fixed per-case seed in manifest; same inputs and weights for all arms')
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    ok_all = True
    measured = []
    with (out / 'raw_samples.csv').open('w', newline='') as raw, (out / 'correctness.jsonl').open('w') as checks, (out / 'summary.csv').open('w', newline='') as summary, (out / 'gpu_audit.jsonl').open('w') as audit:
        raw_writer = csv.writer(raw)
        raw_writer.writerow(['case', 'arm', 'trial', 'backend_position', 'sample', 'repeats', 'ms'])
        writer = None
        for case in cases:
            label = case.label
            print('Running', label, flush=True)
            rows, ok = timed_case(case.shape, device, case.seed, args, raw_writer, checks, label,
                                  lambda phase: check_gpu_processes(selected_uuid, audit, phase))
            ok_all = ok_all and ok
            if args.manifest:
                for row in rows:
                    row.update(group=case.group, seed=case.seed)
                measured.extend(rows)
            if rows and writer is None:
                writer = csv.DictWriter(summary, fieldnames=list(rows[0]))
                writer.writeheader()
            if rows:
                writer.writerows(rows)
            summary.flush()
            raw.flush()
            print(label, rows, flush=True)
            torch.cuda.empty_cache()
    if not ok_all:
        raise SystemExit('Numerical validation failed; see correctness.jsonl.')
    if args.manifest:
        with (out / 'group_summary.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['group', 'arm', 'configs', 'faster_than_baseline',
                             'geomean_speedup', 'min_speedup', 'max_speedup'])
            for group in dict.fromkeys(c.group for c in cases):
                for arm in ARMS:
                    ratios = [r['speedup_vs_cuda_libraries'] for r in measured
                              if r['group'] == group and r['arm'] == arm]
                    writer.writerow([group, arm, len(ratios), sum(v > 1 for v in ratios),
                                     statistics.geometric_mean(ratios), min(ratios), max(ratios)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-check', action='store_true')
    parser.add_argument('--device', default=0, type=int, help='logical CUDA ordinal')
    parser.add_argument('--output', help='new results directory')
    parser.add_argument('--manifest', type=Path, help='CSV of fixed 3-D shapes, groups and seeds')
    parser.add_argument('--trials', type=int, default=6)
    parser.add_argument('--samples', type=int, default=5)
    parser.add_argument('--target-ms', type=float, default=75.0)
    args = parser.parse_args()
    with torch.inference_mode():
        if args.cpu_check:
            cpu_check(args.output)
        else:
            if not args.output:
                parser.error('GPU mode requires --output')
            benchmark(args)
