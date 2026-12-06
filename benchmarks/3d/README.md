# Three-dimensional FNO forward on NVIDIA A100

The benchmark measures a complete dense 3D Fourier Neural Operator forward layer on synthetic, seeded NCDHW fields. Both implementations apply four independent complex frequency-dependent channel projections, an inverse real transform, a 1×1×1 FP32 skip projection, bias and exact GELU. Each implementation uses FP32 real and complex64 spectral arithmetic with TF32 disabled. An independent FP64/complex128 implementation checks the normalized spectral branch and the final layer output separately.

The first 32 shapes form a factorial sweep. It uses batch sizes 1 and 4, channel widths 20 and 32, 8 or 12 modes per axis, and grids of 32×32×32, 64×64×64, 32×64×64 and 64×64×32. The additional PDEBench 3D CFD layer shape uses batch 5, width 20, 12 retained modes per axis, and a padded grid of 64×64×70. It is reported separately and uses synthetic inputs with the recorded seed. Timings cover one forward layer. Dataset I/O, model setup, cuFFT planning and graph capture occur before timing.

## Measured results

On the 32-shape sweep, the geometric-mean speedup was 1.61× and the median was 1.60×. All 32 configurations improved, with ratios from 1.19× to 2.36×. The 24 sweep configurations outside the eight-shape pilot had a geometric-mean speedup of 1.60×. On the separate PDEBench-shaped configuration, complete-layer latency fell from 2.953 ms to 1.671 ms, a 1.77× speedup. Across 33 configurations, the optimized implementation's maximum relative L2 errors against FP64 were 4.32e-7 for the spectral branch and 2.63e-7 for the complete output.

## Implementations

The CUDA library baseline uses a rank-3 cuFFT transform through PyTorch, four direct gathers and scatters, one batched complex GEMM, a rank-3 inverse transform, cuDNN pointwise convolution, and separate sum, bias and GELU operations. The source is the same as the earlier 3D forward experiment.

The coordinated implementation passes preallocated buffers to cuFFT, packs the four mode blocks for a single cuBLAS batched product, and combines inverse normalization, skip addition, bias and GELU. When at most half the width RFFT bins are needed, a width transform and a crop/transpose feed contiguous depth-height transforms for the retained width modes. The inverse restores the missing bins with zeros. Other shapes use a rank-3 plan. Batch-one pointwise projections run through cuBLAS and larger batches use the original cuDNN convolution. The policy was frozen after an eight-shape pilot. The same frozen policy is used across the entire manifest.

## Reproduce

From this directory, set `CUDA_VISIBLE_DEVICES` to the UUID of the selected A100. The recorded versions were PyTorch 2.12.1+cu130, CUDA 13.0 and Triton 3.7.1. Each replay times a complete forward layer.

```sh
python source/benchmark.py --help
python source/benchmark.py --manifest manifest.csv --phase formal --output formal
python source/verify_formal.py .
```

[Per-configuration measurements](../../results/3d-optimized/per_configuration.csv) · [Raw samples](../../results/3d-optimized/raw_samples.csv) · [FP64 checks](../../results/3d-optimized/correctness.jsonl) · [Verification summary](../../results/3d-optimized/verification.json)
