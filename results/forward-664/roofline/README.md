# Analytical roofline for a large 2D FNO block

The [full Fig. 4(a) analysis](sweep/README.md) covers all 664 A100 configurations. The two grids below illustrate one fixed path in more detail.

The complete forward takes a real FP32 field through the spectral branch, the spatial 1 × 1 projection, bias and GELU. The two rows below use measurements from the frozen 664-configuration paper sweep. Both use batch 4, 64 input and output channels, 32 × 32 retained modes per height band and the same implementation. Input and output each occupy 1 GiB at 1024 × 1024. [Fig. 4(a) sweep](../per_configuration.csv)

| Spatial grid | FNOBridge latency (ms) | Estimated interface traffic (GB) | Effective bandwidth (TB/s) | Share of nominal bandwidth | Estimated FLOP/byte | Bandwidth-side roof (TFLOP/s) | Effective compute rate (TFLOP/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024 × 1024 | 9.197 | 11.440 | 1.244 | 80.0% | 4.34 | 6.75 | 5.40 |
| 512 × 512 | 2.518 | 3.082 | 1.224 | 78.7% | 4.04 | 6.29 | 4.95 |

## Timing

Both configurations were timed on an NVIDIA A100 PCIe 40 GB using PyTorch 2.8.0+cu128 and CUDA 12.8 with TF32 disabled. Each configuration was measured twice, reversing backend order. Each run produced seven CUDA-event samples. Each sample gives elapsed time per CUDA Graph replay, averaged over the number of replays in its `repeats` field. For each backend we take the median of its seven samples in each run and then average the two medians. At 1024 × 1024 the corresponding CUDA-library baseline latency is 18.425 ms. [Event samples, dispatch and numerical checks](events.json)

## Traffic and work estimates

The ledger sums the logical inputs and outputs of the executed operations, counting the accessed regions for gathers and scatters, workspace zero fills, and each distinct weight element once per operation. The fused output stage reads the spectral result, spatial result and bias, and writes the activated field. Dividing these bytes by measured latency gives effective bandwidth in decimal TB/s. Actual HBM traffic also depends on cache behavior, library workspaces and internal passes. The reported percentages use the nominal device bandwidth of 1.555 TB/s as a reference and do not measure DRAM utilization. [Per-stage ledger](roofline.json) · [Native operations](../../../experiments/fno_paper_darcy/csrc/native_spectral_lowmode_kernel.cu)

Work estimates use the usual radix-2 approximations of 2.5 and 5 operations per point per FFT stage for real and complex transforms, respectively, eight real operations per complex multiply-accumulate, and two per real multiply-accumulate. Scaling and the skip and bias additions each count once per element. The estimate omits the implementation-dependent cost of GELU, whose full runtime is included. The model takes the smaller of peak FP32 throughput (19.5 TFLOP/s) and nominal bandwidth multiplied by estimated FLOP/byte. Both configurations fall on the bandwidth side of this model. [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/)

Recompute the ledger, percent of nominal bandwidth, and roofline estimates from the repository root with Python's standard library.

```sh
python results/forward-664/roofline/analyze.py
```

For a fixed 128 × 256 layer with 256 channels, changing the batch moves the modeled intensity across the A100 ridge. [Batch-dependent roofline and event samples](batch/README.md)
