# Benchmark measurements

## Paper figures

| Figure | Measurements | Population and statistic |
|---|---|---|
| 4(a) | [A100 whole-layer forward](forward-664/per_configuration.csv) · [histogram](forward-664/histogram.csv) | 664 unique layer shapes. The unweighted geometric mean of `new_vs_baseline` is 1.44×. `measurement_source` identifies the fixed-policy measurement used for each shape. |
| 4(b) | [A100 C2C spectral comparison](turbofno-spectral/per_configuration.csv) | 120 matched configurations with a shared spectral weight matrix. Each row includes median latencies in ms, the runtime ratio, TurboFNO relative L2 error and its validation flag. The geometric mean ratio is 1.56× over all 120, or 1.43× over the 80 numerically validated comparisons. |
| 5(a–d) | [A100 shape dependence](shape-dependence/per_configuration.csv) | One batch sweep of five configurations and three 16 × 16 grids covering channel counts, spatial resolution and Fourier modes. Rows record all layer dimensions and the ratio to the CUDA libraries baseline. |
| 6(a) | [RTX 4090 backward](cross-gpu/backward.csv) | The RTX 4090 rows cover 48 shapes, with 16 each at batches 1, 4 and 16. The reported time covers the backward pass. |
| 6(b) | [Whole-model inference](whole-model/inference.csv) · [training](whole-model/training.csv) | RTX 4090, Darcy flow, Navier–Stokes and acoustic models, four backends and batches 1, 4 and 20. Bars give geometric means across batches relative to eager PyTorch. Each training step includes forward, loss, backward and an optimizer update. |
| 6(c) | [A100 ablation, combined](ablation/combined.csv) · [reuse](ablation/reuse.csv) | 72 distinct shapes across two 36-shape groups. The original plotting code assembles a common set of shapes for all four policies. |
| 6(d) | [Cross-GPU forward](cross-gpu/forward.csv) · [backward](cross-gpu/backward.csv) | Forward covers the same 252 shapes on each GPU. The fixed backward manifest contains 48 shapes per GPU. A100 and RTX 4090 each pass all 48. RTX 2080 Ti passes 44, with three out-of-memory cases and one failed numerical check. The backward table retains all four excluded rows and their status. |

A value above one means FNOBridge is faster than the comparison backend. Figure 6 uses medians for the backward, ablation and cross-GPU bars. The source tables preserve individual ratios, including values below the displayed axis lower bound.

## Additional experiments

- [PDEBench 3D compressible-flow FNO](pdebench-fno3d/README.md) measures the full model on real CFD trajectories at 64³. Across an 11-step forecast at the configured batch of five, inference and a complete training iteration are 1.23× and 1.42× faster than the original PDEBench implementation and 1.21× and 1.23× faster than a packed CUDA-library baseline. [Reproduce](../benchmarks/pdebench-fno3d/README.md)

- [Optimized four-layer Darcy training and single-block roofline](../benchmarks/darcy-training-optimized/README.md) reports A100 training-forward and backward speedups of 1.24× and 2.18× over direct CUDA libraries. The first activated block takes 133.8 µs at an estimated 1.69 FLOP/byte. [Raw event pairs](whole-model/darcy-training-optimized/raw_pairs.csv) · [Layer timing](whole-model/darcy-training-optimized/block.json) · [Traffic ledger](whole-model/darcy-training-optimized/roofline.json)

- [A100 complete-layer TurboFNO comparison](turbofno-full-layer/per_configuration.csv) uses the same 120 layer shapes as Fig. 4(b). Both arms time a real input through the post-GELU output with identical input adaptation, a C2C spectral branch, 1 × 1 spatial projection, bias and activation. The comparison uses one shared channel-mixing matrix across the retained frequencies and wraps TurboFNO’s public spectral implementation with the same spatial operations. Both implementations pass the FP64 checks on all 80 configurations at 128² and 256². Their geometric-mean speedup is **1.29×**. The other 40 configurations at 512² pass for FNOBridge and fail for TurboFNO. Including their timings gives a **1.36× runtime ratio** across all 120. The fixed manifests and sample order are recorded alongside the tables. [Timing protocol](turbofno-full-layer/protocol.json) · [3,360 timing samples](turbofno-full-layer/raw_samples.csv) · [numerical checks](turbofno-full-layer/correctness.csv) · [group statistics](turbofno-full-layer/group_summary.csv)
- [A100 3D forward with cuBLAS spectral products](3d-v2/library_preserving.csv) reaches a 1.64× geometric mean over 32 configurations and 1.78× on the separate PDEBench-shaped layer. The [optional custom contraction](3d-v2/optional_custom_contraction.csv) has separate results. [Raw measurements and checks](3d-v2/README.md) · [Reproduce](../benchmarks/3d-v2/README.md)
- [First optimized A100 3D forward](3d-optimized/per_configuration.csv) uses a frozen schedule. All 32 sweep configurations are faster, with a 1.61× geometric mean. The separate PDEBench-shaped layer achieves 1.77×. [Reproduction instructions](../benchmarks/3d/README.md) · [Raw samples](3d-optimized/raw_samples.csv) · [Numerical checks](3d-optimized/correctness.jsonl)
- [Initial A100 3D FNO forward](3d-forward/per_configuration.csv) covers a 32-configuration sweep and one PDEBench 3D CFD configuration. The two FNOBridge schedules have individual results for every configuration. The shared bridge achieves 1.14× geometric-mean speedup in the 32-shape sweep. The width-pruned schedule spans 0.92–1.38× on that sweep. [Protocol](3d-forward/protocol.json) · [samples](3d-forward/raw_samples.csv) · [group statistics](3d-forward/group_summary.csv) · [FP64 checks](3d-forward/correctness.jsonl)
- [Darcy whole-model forward and backward](whole-model/darcy-split-pass/summary.csv) gives separately timed medians for a four-layer model with fixed weights and four normalized test inputs on A100. [Raw paired events](whole-model/darcy-split-pass/raw_pairs.csv) · [Reproduction and verification](../benchmarks/darcy-split-pass/README.md)
- [Darcy board energy](darcy-energy/summary.csv) reports A100 inference and complete training steps at batches 1, 4 and 20, with five pairs of measurement windows per condition. Joules per batch use differences of the NVML total-board-energy counter divided by completed batches. The instantaneous power and temperature samples provide additional telemetry. [Protocol](darcy-energy/protocol.json) · [60 measurement windows](darcy-energy/windows.csv) · [power samples](darcy-energy/telemetry.csv)

To recompute the TurboFNO ratios and validate the complete-layer tables against the raw samples, run the following from the repository root. The script uses the Python standard library.

```sh
python results/verify_turbofno.py
```
