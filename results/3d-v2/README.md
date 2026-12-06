# A100 3D FNO forward results

| Implementation | Geometric mean, 32 cases | Median | Range | Separate PDEBench-shaped synthetic case |
|---|---:|---:|---:|---:|
| V1 with cuBLAS spectral products | 1.61× | 1.59× | 1.19–2.36× | 1.77× |
| Library-preserving extension | 1.64× | 1.62× | 1.23–2.37× | 1.78× |
| Extension with an optional custom spectral product | 1.71× | 1.73× | 1.34–2.38× | 1.83× |

All ratios use the paired CUDA library composition on the same GPU. The separate synthetic PDEBench-shaped case took 2.958 ms for the baseline, 1.671 ms for V1, 1.661 ms for the library-preserving extension, and 1.621 ms for the extension with an optional custom product.

Compared with V1, the library-preserving extension was faster on 30 of 32 sweep configurations. Its latency increased by 0.15% and 0.39% on the remaining two. The optional custom version was faster than V1 on all 32. Across the 19 sweep shapes excluded from both rounds' optimization pilots, the respective geometric means versus the original CUDA libraries were 1.69× and 1.75×.

- `library_preserving.csv` gives absolute latencies, relative L2 errors and speedups for the cuBLAS-based extension. `optional_custom_contraction.csv` gives the corresponding measurements and selected spectral path for the optional custom version.
- `per_configuration.csv` provides all four same-run latencies, dispatch labels, sweep membership and accuracy measurements. `group_summary.csv` summarizes the fixed sweep, the original 24 nonpilot shapes, the 19 shapes outside both rounds' pilots, and the separate PDEBench-shaped case.
- `raw_samples.csv` contains all 5,280 per-replay CUDA-event timings, including trial, arm position, sample index and replay count. `per_arm.csv` records the aggregate latency for each implementation and shape.
- `correctness.jsonl` contains 132 implementation/shape checks against FP64. The maximum complete-output relative L2 errors for the library-preserving and optional custom implementations are 2.63e-7 and 2.54e-7, respectively.
- `protocol.json`, `complete.json`, `gpu_audit_summary.json` and `verification.json` record the protocol, completion, aggregate GPU ownership checks and independently reconstructed results.

[Benchmark, source manifest and reproduction commands](../../benchmarks/3d-v2/README.md)
