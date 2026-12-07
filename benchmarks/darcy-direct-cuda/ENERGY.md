# B=4 Darcy training-forward board energy

This experiment times and measures the energy of a complete training-mode forward through the same four-block Darcy FNO as the direct-CUDA latency comparison. The inputs are normalized official Darcy test samples 0–3. All models use identical fixed weights, a fixed coordinate grid, 85 × 85 inputs padded to 94 × 94, width 32 and two 12 × 12 mode bands. Training-state saves are included. A separate backward graph produces the input gradient and all parameter gradients for numerical verification before and after timing.

| CSV arm | FNO block implementation |
|---|---|
| `direct_cuda` | Full two-dimensional cuFFT, cuBLAS spectral products and cuDNN spatial projection through their CUDA library APIs, generic mode copies and an unfused endpoint |
| `pytorch_cuda` | The previous CUDA-libraries reference using PyTorch/ATen operators for the transforms, products and projection |
| `fnobridge` | FNOBridge's frozen separable training-forward schedule with the fused spectral/spatial endpoint |

The lifting and output heads and their PyTorch implementation are shared by all three arms. Every arm uses CUDA Graph replay and strict FP32/complex64 arithmetic. Each replicate uses all three backends with equal batch counts, with all six possible orders represented across the six replicates. One second of calibrated warmup precedes each window. NVML cumulative board-energy differences, divided by completed batches, give J/batch. Dividing the same difference by elapsed wall time gives average board power. Raw wall-clock and CUDA-event latencies are recorded. The 0.5-second instantaneous power samples and compute-process checks supplement the NVML counter. Energy includes idle board power during the measurement interval. Each reported percentage compares the two backends within a replicate and takes the median over six paired ratios. The range spans those six ratios. [Published data](../../results/whole-model/darcy-direct-cuda/energy)

Install the repository and its Darcy dependencies, choose an idle A100 and provide the normalized Darcy archive used in the split-pass benchmark. Its SHA-256 is `a09fbad6fb56237f7fabd2b4ec956dc72c241bc3be8e51e62951b8cfed8bdac0`.

```bash
export CUDA_VISIBLE_DEVICES='GPU-<your-id>'
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_CUDA_ARCH_LIST=8.0
python benchmarks/darcy-direct-cuda/measure_energy.py \
  --direct benchmarks/darcy-direct-cuda/native_backend.py \
  --optimized benchmarks/darcy-training-optimized/candidate.py \
  --split benchmarks/darcy-split-pass/benchmark.py \
  --data /path/to/darcy_test20_normalized.npz \
  --out runs/darcy-direct-energy --seconds 5
```

Verify the published medians, paired ratios, coverage and pre/post numerical checks using the Python standard library.

```bash
python benchmarks/darcy-direct-cuda/verify_energy.py results/whole-model/darcy-direct-cuda/energy
```
