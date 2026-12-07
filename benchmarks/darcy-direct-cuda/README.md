# Four-layer Darcy FNO with a direct CUDA-library baseline

The three implementations share the same four normalized inputs, fixed weights, PyTorch lifting and output head, and external 85 × 85 grid. Each Fourier block operates on 4 × 32 × 94 × 94 activations with two retained 12 × 12 frequency bands. Both baselines use full two-dimensional transforms, prepacked spectral weights, ordinary mode copies, and separate pointwise operations. The direct baseline explicitly calls the cuFFT, cuBLAS, and cuDNN C APIs for the transforms, spectral products and spatial projections of the four blocks, including their adjoints. The PyTorch baseline dispatches those stages through torch.fft, torch.bmm and ATen. Both use standard PyTorch tensor operations for remaining layout and pointwise work. FNOBridge uses the previously frozen separable transform schedule. [Direct block](native_backend.py) · [cuDNN calls](native_cudnn.py) · [FNOBridge schedule](../darcy-training-optimized/candidate.py)

| Median full-model latency on A100 PCIe 40 GB | Direct CUDA libraries | PyTorch-dispatched CUDA libraries | FNOBridge | Speedup vs direct CUDA |
|---|---:|---:|---:|---:|
| Training forward | 0.8063 ms | 0.8559 ms | 0.6835 ms | 1.18× |
| Backward | 2.0483 ms | 2.1084 ms | 0.9651 ms | 2.12× |

Timing uses six balanced implementation orders on the same GPU with TF32 disabled. CUDA events separate graph replays for the training forward and its backward. Forward includes saved state for backward. Backward computes the input and all parameter gradients for a shared cotangent. Loss and optimizer work are outside the measurements. Each reported latency is the median of 66 means of ten replays. All three implementations match independent PyTorch eager outputs, input gradients and 22 logical parameter gradients within relative L2 error of 2.14 × 10⁻⁶ before and after timing. The direct cuDNN baseline uses deterministic FP32 heuristics with preallocated workspace. [Raw times, checks and execution protocol](../../results/whole-model/darcy-direct-cuda/latency)

## Reproduction

Install the repository and the CUDA build dependencies including Ninja. Set `DARCY_NPZ` to the normalized Darcy archive and `CUDA_VISIBLE_DEVICES` to the UUID of an idle A100. The archive and selected sample hashes are recorded in the protocol. [Darcy input preparation](../darcy-split-pass/README.md)

```bash
export PYTHONPATH="$PWD"
export TORCH_CUDA_ARCH_LIST=8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python benchmarks/darcy-direct-cuda/latency.py --data "$DARCY_NPZ" --out runs/darcy-direct-latency
python benchmarks/darcy-direct-cuda/verify_latency.py results/whole-model/darcy-direct-cuda/latency
```

The forward-only energy experiment measures the same three arms using the NVML total-board-energy counter. Across six paired windows, the direct baseline used a median 0.1924 J/batch and FNOBridge used 0.1556 J/batch. The median paired reduction was 18.3%, with a range of 15.3–21.5%. Median window-average board power was 240.9 W for direct CUDA and 228.1 W for FNOBridge. [Measurement and verification instructions](ENERGY.md) · [Raw windows](../../results/whole-model/darcy-direct-cuda/energy/windows.csv)
