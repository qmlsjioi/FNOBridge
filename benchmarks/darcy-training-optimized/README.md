# Four-layer Darcy training on A100

The experiment times the forward pass and its own backward pass for the four-layer Darcy FNO on its first four normalized test inputs. The model uses identical fixed random parameters across all three implementations. Each internal block operates on a 94 × 94 grid with 32 channels and two retained 12 × 12 mode bands. The first three blocks use exact GELU. The exterior 85 × 85 grid, lifting, padding, crop, projection head and all trainable parameters follow the released whole-model training benchmark.

| Implementation | Training forward (ms) | Backward (ms) |
| --- | ---: | ---: |
| PyTorch-dispatched CUDA libraries | 0.855552 | 2.116557 |
| Original FNOBridge training implementation | 0.835379 | 0.969062 |
| FNOBridge with separable forward transforms and fused endpoint | 0.688640 | 0.969267 |

The fixed forward policy uses cuFFT width transforms, height transforms on the 12 retained columns, a cuBLAS spectral product, a cuDNN spatial projection and an epilogue that combines inverse scaling, projection and bias. Forward saves the preactivation, packed spectrum and input required by the original backward implementation. The original and optimized implementations use the same backward code. Loss evaluation, gradient accumulation, optimizer updates and capture are outside both timing intervals.

A preliminary comparison varied the height-pruning schedule. The new policy was frozen before the confirmation run. The three backends ran in all six orders. Each of 11 samples per order and backend averages 10 sequential training-forward/backward pairs, measured with separate CUDA events. Summary latencies are medians across the 66 sample means for each backend. The benchmark compares output, input gradient and all 22 logical parameter gradients against an independent PyTorch eager implementation before and after timing. An additional benchmark replays the first activated layer using its true post-lifting, post-padding input and measures 0.173133 ms for CUDA libraries and 0.133824 ms for the new implementation. [Run data and protocol](../../results/whole-model/darcy-training-optimized)

## Single-layer analytical roofline

The first activated block sees the actual B×C×H×W = 4×32×94×94 tensor produced by the model's lifting and padding. Its training forward takes 133.8 µs in isolation. The ledger counts selected regions touched by layout kernels, library inputs and outputs, explicit zero fills, and copies saved for backward. The two height transforms each run on 12 of the 48 one-sided frequency columns. The width transforms span the full width. The estimate counts 78,162,048 bytes and approximately 131.74 million FLOPs, or 1.69 FLOP/byte. The FLOP count uses standard FFT approximations and excludes GELU transcendental operations.

At 1.555 TB/s and 19.5 FP32 TFLOP/s on the A100 PCIe 40 GB, the modeled bandwidth and compute times are 50.3 µs and 6.8 µs. The measured latency corresponds to 584 GB/s of logical tensor traffic, or 37.6% of the modeled bandwidth ceiling. The ledger cannot resolve cache hits or cuFFT/cuBLAS/cuDNN internal traffic. [Per-stage ledger](../../results/whole-model/darcy-training-optimized/roofline.json) · [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/)

## Reproduction

From the repository root, use the normalized Darcy input archive described in the original training benchmark. Its SHA-256, selected sample indices, normalization provenance and input tensor hash are recorded in the protocol. The measured native extension loader had one additional unused build-directory constant. The CUDA kernel sources match the published hashes. Set `DARCY_NPZ` to the local archive. [Input preparation and archive information](../darcy-split-pass/README.md)

```bash
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES='GPU-<your-id>'
export TORCH_CUDA_ARCH_LIST=8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python benchmarks/darcy-training-optimized/benchmark.py \
  --policies sep_both --data "$DARCY_NPZ" --out runs/darcy-training-optimized \
  --gpu-uuid "$CUDA_VISIBLE_DEVICES"
python benchmarks/darcy-training-optimized/measure_block.py \
  --policy sep_both --data "$DARCY_NPZ" --out runs/darcy-training-optimized/block.json
python benchmarks/darcy-training-optimized/verify.py results/whole-model/darcy-training-optimized
python benchmarks/darcy-training-optimized/roofline.py results/whole-model/darcy-training-optimized/block.json
```
