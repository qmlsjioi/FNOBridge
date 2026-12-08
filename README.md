# FNOBridge

FNOBridge coordinates the FFT, selected Fourier modes, channel mixing, and spatial projection of a Fourier Neural Operator layer on NVIDIA GPUs. This repository contains the PyTorch and CUDA implementations, benchmark drivers, six paper figures, and the measurements behind them.

![Direct library composition and the FNOBridge layer](figures/fig1-library-composition.svg)

## Setup

Start with Linux, a CUDA-enabled PyTorch installation, a compatible CUDA toolkit with `nvcc`, and a C++ compiler. The original 2D measurements used PyTorch 2.8.0 and CUDA 12.8. Each results table identifies its own benchmark population and timing boundary. Run these commands from the repository root. PyTorch builds the native extensions on first use.

```sh
python -m pip install -e .
python results/verify_turbofno.py
```

## Use an existing PyTorch model

```python
from fnobridge import FNOBridge, bridge_report

model = FNOBridge(model)
prediction = model(x)
loss = loss_fn(prediction, target)
loss.backward()
optimizer.step()
print(bridge_report(model))
```

The adapter recognizes the dense two-band 2D Darcy FNO and supported blocks in user-defined models. A supported block applies the original two-band spectral convolution and a dense stride-one 1×1 projection to the same input, adds the results, and optionally applies exact GELU. The adapter keeps the model’s registered parameters, optimizer references, and state-dict keys. Load and save checkpoints with the model’s usual `state_dict` workflow. It uses native forward and backward for supported CUDA FP32 inputs on the default stream. Other spectral layouts, precision policies, and unsupported blocks continue through PyTorch. The report identifies recognized blocks and their dispatch status. Research benchmark timings below come from their dedicated, preallocated drivers.

Run a complete training step using the included four-layer model with `python examples/darcy.py` after installation. The example also runs on CPU and reports PyTorch dispatch there. [Example](examples/darcy.py)

## Run the benchmarks

To time one dense 2D forward layer against direct CUDA-library composition, run the following on an available GPU. The input and weights are generated locally. The benchmark compares numerical outputs and writes timing records under `runs/`.

```sh
python -m experiments.fno_paper_darcy.benchmark_vendor_library_layer_compare \
  --batch-sizes 1 --in-channels 32 --out-channels 32 --fft-shapes 128x128 --modes 16 \
  --backends vendor_library_reference,experimental_fnobridge_switches_complement_guard_v2 \
  --execution-mode cudagraph --apply-gelu --out-dir runs/forward-smoke
```

The fixed 48-configuration backward sweep and the 33-configuration 3D forward evaluation have separate entry points.

```sh
python -m experiments.fno_paper_darcy.benchmark_fnobridge_backward_fixed_sweep \
  --out-dir runs/backward48
python -m experiments.fno_paper_darcy.benchmark_fnobridge_3d_forward \
  --manifest manifests/forward3d_33.csv --output runs/forward3d
```

The 3D benchmark accepts the GPU UUID in `CUDA_VISIBLE_DEVICES` for process auditing. It requires Triton. The 664-configuration forward run and the subsequent 101-configuration guard evaluation can be replayed by passing `manifests/forward664.csv` or `manifests/forward_guard101.csv` to `python -m experiments.fno_paper_darcy.run_fnobridge_paper_suite --manifest <manifest> --out-dir <output>`. The published forward table identifies which run contributed each configuration. The TurboFNO comparison has a separate build against pinned upstream headers. [Complete-layer TurboFNO benchmark](benchmarks/turbofno/README.md)

## Figures and measurements

**Figure 4.** A100 forward sweep (664 configurations) and matched C2C spectral comparison with TurboFNO.

<img src="figures/fig4-overall.svg" alt="Figure 4: A100 forward sweep and spectral comparison with TurboFNO" width="720">

**Figure 5.** Forward speedup dependence on batch size, channels, resolution, and retained Fourier modes.

<img src="figures/fig5-shape-dependence.svg" alt="Figure 5: Dependence on batch, channels, resolution and modes" width="720">

**Figure 6.** Backward pass, whole-model, component ablation, and cross-GPU results.

<img src="figures/fig6-effectiveness.svg" alt="Figure 6: Backward, whole-model, ablation and cross-GPU results" width="720">

| Experiment | Released measurements |
| --- | --- |
| 2D forward on A100, 664 configurations | [Per-configuration speedups](results/forward-664/per_configuration.csv) |
| TurboFNO C2C spectral path, 120 configurations | [Per-configuration latencies and validation](results/turbofno-spectral/per_configuration.csv) |
| TurboFNO complete layer, 120 configurations | [Per-configuration latencies](results/turbofno-full-layer/per_configuration.csv) · [Raw samples](results/turbofno-full-layer/raw_samples.csv) |
| 3D forward, 32 sweep configurations and one PDEBench shape | [Library-based schedule](results/3d-v2/library_preserving.csv) · [Optional custom spectral product](results/3d-v2/optional_custom_contraction.csv) |
| PDEBench 3D compressible-flow FNO, full inference and training | [One-step and 11-step timings, gradients and optimizer checks](results/pdebench-fno3d/README.md) |
| Four-layer Darcy model, separately timed forward and backward on A100 | [Median latencies](results/whole-model/darcy-split-pass/summary.csv) |
| Four-layer Darcy on A100 with explicit cuFFT, cuBLAS and cuDNN calls | [Direct-API latency and board energy](benchmarks/darcy-direct-cuda/README.md) |
| Four-layer Darcy model with pruned forward transforms on A100 | [Three-way timing comparison and single-layer analytical roofline](benchmarks/darcy-training-optimized/README.md) |
| Backward, four-layer models, ablations, cross-GPU and board energy | [Measurement index](results/README.md) |

In the complete-layer comparison, both implementations pass FP64 validation for 80 configurations. FNOBridge is faster on all 80, with a geometric-mean speedup of 1.29×. The full 120-configuration runtime ratio is 1.36×. The remaining 40 configurations use the 512-point TurboFNO kernel and are separately labeled in the data.

[Six paper figures and plotting instructions](figures/README.md) · [Apache License 2.0](LICENSE)
