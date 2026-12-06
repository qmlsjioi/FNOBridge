# Fixed-manifest 3D FNO forward benchmark

This benchmark measures a complete dense 3D Fourier Neural Operator layer from an NCDHW input through a four-block spectral projection, inverse transform, 1×1×1 spatial projection, bias, and exact GELU. It compares four implementations on the same seeded inputs and weights. All use FP32/complex64 with TF32 disabled. Each implementation is checked against an independent FP64 reference for both the spectral branch and the complete output.

| Implementation | CSV label | Spectral channel product | Other relevant differences |
|---|---|---|---|
| CUDA library composition | `cuda_libraries` | Batched cuBLAS | Rank-3 FFT and four explicit gather/scatter copies |
| First coordinated implementation | `v1` | Batched cuBLAS | Direct preplanned cuFFT, selected-mode mapping, shape-dependent FFT schedule and fused endpoint |
| Library-preserving extension | `library_scatter` | Batched cuBLAS | Combines scatter of retained modes and zero initialization of discarded modes |
| Extension with optional custom spectral product | `v2` | Triton FP32 complex contraction or batched cuBLAS, selected by a frozen shape rule | The custom kernel shares the frequency-specific weight matrix across batch items and writes directly to the inverse-transform spectrum |

The original, frozen FFT and spatial-projection selection rules apply to all three coordinated implementations. The two extensions differ in how they run the spectral channel product. The optional kernel applies to channel matrices up to 32 wide and batches up to eight, when either the batch exceeds one or the channel width is below 32. Other cases use the library-preserving path.

## Workloads and protocol

The fixed sweep contains 32 shapes: batches 1 and 4, input and output channels 20 and 32, 8 or 12 modes per axis, and grids of 32×32×32, 64×64×64, 32×64×64 and 64×64×32. A separate PDEBench-shaped synthetic case uses batch 5, 20 channels, 12 modes per axis and a padded grid of 64×64×70. It measures one layer with that geometry. All inputs are generated locally from the seeds in `manifest.csv`.

Each sample uses CUDA events around repeated complete-layer CUDA Graph replays. Planning, constant-weight preprocessing and graph capture precede measurement. There are eight trials with five samples each. The four implementations occupy each timing position twice, and share a repeat count within each configuration. Each latency is the median of eight trial medians. A speedup divides paired baseline latency by optimized latency for the same configuration. Sweep summaries are unweighted geometric means. The relative L2 accuracy threshold for each FP64 reference check is 1e-4.

## Verify the included results

Run from the repository root using Python 3. The offline verifier uses the standard library. It checks manifest and frozen source hashes, coverage, reference checks and sample ordering, then reconstructs all speedups from the raw timings.

```sh
python benchmarks/3d-v2/verify.py results/3d-v2
```

## Rerun all 33 configurations

The measured environment used an NVIDIA A100 PCIe 40 GB, CUDA 13.0, PyTorch 2.12.1+cu130 and Triton 3.7.1. The runner requires PyTorch with CUDA and cuDNN enabled, Triton, the cuFFT shared library used by PyTorch, and nvidia-smi. A dedicated GPU is required by the measurement protocol. Select a device by its index in the first command. The output directory must be new.

```sh
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
python benchmarks/3d-v2/benchmark.py --output reproducibility-3d-v2
python benchmarks/3d-v2/verify.py reproducibility-3d-v2
```

The release preserves the measured numerical kernels, CUDA Graph timing routine, and dispatch rules. The public entry point fixes the formal protocol and stores aggregate process-audit counts. The installed GPU UUID is used only for live device ownership checks.

## Source files

- `benchmark_fnobridge_3d_forward.py` supplies seeded inputs, the original baseline, FP64 reference, CUDA Graph capture and CUDA-event measurement.
- `direct_forward.py` and `frozen_policy.py` implement the original coordinated schedule.
- `candidate.py` implements the fused scatter and optional custom product.
- `frozen_v2.py` and `freeze.json` record the frozen selection rule, core hashes and pilot membership.
- `benchmark.py` runs the four-way comparison; `verify.py` independently reconstructs and checks results.

[Per-configuration results and raw timings](../../results/3d-v2/README.md)
