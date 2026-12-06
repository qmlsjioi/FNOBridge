# Darcy energy and latency at batch 4

Each measurement runs the complete four-layer Darcy model on the same A100 PCIe 40 GB. Four normalized 85 × 85 coefficient fields are padded to 94 × 94. Each spectral block has 32 channels and uses two 12 × 12 Fourier bands.

| Phase | CUDA libs | Previous FNOBridge | Updated FNOBridge |
|---|---|---|---|
| Training forward | Frozen CUDA-library training composition | Original FNOBridge training composition | Separable forward transforms and fused spectral/spatial endpoint (`sep_both`) |
| Checkpoint inference | Original CUDA-library inference path | Original specialized FNOBridge inference path | The same training-compatible `sep_both` block called under `no_grad` |

Training-forward windows repeatedly replay the forward graph, including activation and layout saves needed for backward. The model has the same initialization, real inputs and strict precision policy as the split-pass latency experiment. cuDNN algorithm benchmarking is disabled for training and enabled for the historical eager inference protocol. Numerical checks also replay a separate backward graph to validate input and parameter gradients. Checkpoint inference uses the trained epoch-472 weights and ordinary PyTorch dispatch without CUDA Graphs, matching the earlier inference energy protocol. All inference arms call the same original dynamic grid construction, lifting and projection head. The updated block still performs its training-state saves. [Training schedule](../darcy-training-optimized/README.md) · [Split-pass latency](../darcy-split-pass/README.md)

NVML's cumulative total-board-energy counter is read immediately before and after each synchronized window. Dividing its difference by the batch count gives J/batch. Dividing by elapsed wall time gives average board power in watts. CUDA events independently time the queue of complete forwards. The input and weights already reside on the GPU, and no idle-power subtraction is applied. Each phase uses six paired replicates with all six possible backend orders, one warmup and the same number of timed batches for every arm. Instantaneous power, temperature and the presence of other compute processes are sampled every 0.5 s. A foreign compute PID aborts a measurement. Summaries report medians and the full range of the six paired measurements. The first checkpoint-inference CUDA-library window lasted 17.41 s, versus 8.29–8.64 s in its five other windows at the same batch count. All six are included. [Raw windows, telemetry and per-tensor checks](../../results/whole-model/darcy-energy-followup)

To reproduce, install the repository including its Darcy dependencies, select an idle A100 and provide the two local source files. The normalized archive SHA-256 is `a09fbad6fb56237f7fabd2b4ec956dc72c241bc3be8e51e62951b8cfed8bdac0`. The Darcy checkpoint SHA-256 is `d0782e58ad05a692799f5b5b3f90b2497e92d838f563a47dd370e18c1f0e332e`. The selected sample indices are 0 through 3. Inputs and checkpoints are supplied separately.

```bash
export CUDA_VISIBLE_DEVICES='GPU-<your-id>'
export TORCH_CUDA_ARCH_LIST=8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python benchmarks/darcy-energy-followup/measure_energy.py \
  --data /path/to/darcy_test20_normalized.npz \
  --checkpoint /path/to/best.pt \
  --candidate benchmarks/darcy-training-optimized/candidate.py \
  --split benchmarks/darcy-split-pass/benchmark.py \
  --out runs/darcy-b4-energy --phases training_forward checkpoint_inference --seconds 5
```

Verify the published tables from the counter readings and raw window durations with the standard library.

```bash
python benchmarks/darcy-energy-followup/verify.py results/whole-model/darcy-energy-followup
```
