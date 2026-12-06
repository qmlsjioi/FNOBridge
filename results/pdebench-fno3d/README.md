# PDEBench whole-model 3-D results on A100

These are complete PDEBench FNO3d runs on the first five published 3-D compressible CFD trajectories. Table entries are median latencies in milliseconds. The 11-step case forecasts every remaining timestep from the ten observed frames. Its training iteration differentiates through every prediction and applies one Adam update. The single-step case predicts and trains on one next frame. The matched initialization is seeded and untrained.

| Batch | Forecast steps | Phase | PDEBench | Packed CUDA libraries | FNOBridge | Speedup vs PDEBench | Speedup vs packed CUDA |
|---:|---:|---|---:|---:|---:|---:|---:|
| 5 | 11 | Inference | 211.52 | 208.22 | 172.14 | 1.23× | 1.21× |
| 5 | 11 | Backward | 492.24 | 398.66 | 322.92 | 1.52× | 1.23× |
| 5 | 11 | Training | 705.51 | 609.01 | 496.40 | 1.42× | 1.23× |
| 5 | 1 | Inference | 18.51 | 18.24 | 14.90 | 1.24× | 1.22× |
| 5 | 1 | Backward | 42.85 | 34.31 | 27.47 | 1.56× | 1.25× |
| 5 | 1 | Training | 62.88 | 53.61 | 43.74 | 1.44× | 1.23× |
| 1 | 1 | Inference | 3.91 | 3.55 | 3.43 | 1.14× | 1.04× |
| 1 | 1 | Backward | 18.97 | 16.76 | 4.61 | 4.11× | 3.63× |
| 1 | 1 | Training | 24.98 | 21.77 | 9.91 | 2.52× | 2.20× |

At the configured batch of five, the worst relative L2 error across the output, field and coordinate gradients, and all 30 active parameter gradients is 6.90×10⁻⁷ for a single forecast and 6.19×10⁻⁷ across eleven forecasts. The eleven-step objective after one matched Adam update is 5720.29296875 in all three implementations. FNOBridge’s updated predictions differ from upstream by 1.88×10⁻⁷ in relative L2.

- [Full-precision latency table](whole_model_latency.csv)
- [Numerical checks](whole_model_correctness.csv)
- [Single-step timing protocol](formal_one_step/protocol.json)
- [Eleven-step timing protocol](formal_rollout/protocol.json)

Each run directory includes every timed replicate, tensor-wise gradient errors and Adam-update comparisons. The data checksums identify the downsampled NumPy files for eleven or 21 time frames.
