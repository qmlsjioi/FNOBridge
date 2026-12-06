# Whole-model forward and backward latency on Darcy

The A100 experiment uses the dense four-block Darcy model at batch 4. Its 85 × 85 spatial grid is padded to 94 × 94. Each block uses 32 channels, two 12 × 12 Fourier bands and a pointwise projection. The first three blocks apply GELU. Both methods share the lifting and output heads, identical parameters from a fixed initialization, FP32 arithmetic, and the same contiguous input.

Each recorded pair replays the entire model's training forward graph and its corresponding backward graph in sequence. A CUDA event between the graphs separates their latencies. Backward computes the gradient of the input and all parameters for a fixed output cotangent. Loss evaluation, optimizer updates, gradient accumulation, transfers and graph capture are outside the intervals. The training backend saves the state required by backward during the timed forward. The model and both fixed backends come from the original dense training benchmark. This measurement uses one Darcy configuration.

Both methods generate outputs and gradients that agree with a separate PyTorch eager implementation within a per-tensor relative L2 threshold of 1e-4, before and after timing. The raw file contains 440 consecutive forward/backward pairs across two reversed backend orders. For each phase and backend, group the 10 pairs in each sample by their mean, then take the median of all 22 sample means. Each speedup divides the CUDA library median by the FNOBridge median. [Results and protocol](../../results/whole-model/darcy-split-pass)

## Reproduction

Install the repository and its CUDA extension build dependencies. Select an idle A100 by UUID and set `DARCY_NPZ` to your local normalized input archive. The run used samples 0–3 of `darcy_test20_normalized.npz`, from the official Darcy test data normalized with the checkpoint's x/y normalizers. The full archive SHA-256 is `a09fbad6fb56237f7fabd2b4ec956dc72c241bc3be8e51e62951b8cfed8bdac0`. The archive provides `x`, `y`, and `sample_indices`; the protocol records the MAT source hash, normalizer checkpoint hash and SHA-256 of the selected input tensor. Supply this archive separately. The benchmark writes its measurements and device audit into a new directory.

```bash
export CUDA_VISIBLE_DEVICES='GPU-<your-id>'
export DARCY_NPZ=/path/to/darcy_test20_normalized.npz
export TORCH_CUDA_ARCH_LIST=8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python benchmarks/darcy-split-pass/benchmark.py \
  --data "$DARCY_NPZ" --out runs/darcy-split-pass --gpu-uuid "$CUDA_VISIBLE_DEVICES"
```

To verify the published medians, ratios, timing coverage and numerical checks using the Python standard library, run

```bash
python benchmarks/darcy-split-pass/verify.py results/whole-model/darcy-split-pass
```
