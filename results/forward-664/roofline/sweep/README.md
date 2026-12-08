# A100 analytical roofline across all 664 forward configurations

![Effective throughput of all 664 FNO layers relative to the A100 FP32 roofline](roofline.png)

Each row represents one distinct FP32 forward configuration from Fig. 4(a). Effective throughput divides estimated whole-layer work by the measured time from the real input to the post-GELU output. We model the implementation executed for that configuration, including separate input and output channel counts. [Per-configuration results](per_configuration.csv) · [Timing samples and recorded dispatch](samples.csv) · [Original sweep](../../per_configuration.csv)

| Position on modeled roof | Configurations | Estimated intensity range (FLOP/byte) | Median effective throughput (TFLOP/s) | Median fraction of each shape's roof |
|---|---:|---:|---:|---:|
| Bandwidth side | 656 | 1.41–11.94 | 4.58 | 55.8% |
| Compute side | 8 | 12.72–14.52 | 8.46 | 43.4% |

The A100 PCIe 40 GB's nominal 1.555 TB/s and 19.5 FP32 TFLOP/s place the ridge at 12.54 FLOP/byte. For each shape, the modeled roof is the smaller of 19.5 TFLOP/s and 1.555 TB/s times the estimated FLOP/byte. Each shape contributes once to its group's medians. For the percentage column, we divide each shape's effective throughput by its own roof **before** taking the median. The eight shapes above the ridge all have 256 input and 256 output channels. On both 128 × 256 and 256 × 128 grids, these were batch 4 with 16 × 16 retained modes per band and batch 16 with 16 × 16, 32 × 32 or 64 × 64 modes per band. A separate matched-batch analysis illustrates how increasing batch size moves one layer across this ridge. [Batch example](../batch/README.md) · [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/)

## Timing and coverage

The published sweep identifies the source of each timing. The analysis uses the frozen run for its 563 unchanged configurations and the guard run for its 101 configurations. For each shape, the two runs timed the backends in opposite orders with TF32 disabled. Each of seven CUDA-event samples per run is elapsed time divided by the number of graph replays in the interval. The reported latency averages the two per-run medians. Both runs must agree on dispatch and reproduce the two speedups in the original table. The timing extract includes the event samples, source file names and SHA-256 digests.

## Work and traffic model

The recorded paths comprise 540 full forward/inverse transform pairs, 57 pruned forward transforms with a full inverse, and 67 pruned forward/inverse pairs. For full transforms, the traffic ledger counts inputs and outputs at the cuFFT call boundary. For separable transforms, it accounts for the width and height calls, transfer of retained width columns, and packing or scattering of the two retained height bands. The full inverse branch distinguishes separate zero-fill and scatter, a fused full write, and a fused write limited to the active column slab. Each timed layer also includes the spectral product, spatial projection and fused output kernel. Prepared weights are counted once per consuming operation. The model uses the distinct tensor regions read and written at each interface. Actual HBM traffic depends on caching and accesses within kernels and libraries.

FFT work uses the radix-based approximations of 2.5 × N × log₂(N) for a length-N real transform and 5 × N × log₂(N) for a complex transform. The column count for the height transforms follows the recorded full or pruned implementation. The model counts eight real operations per complex multiply-accumulate, two per real multiply-accumulate, and three per spatial output for normalization and the two additions. Timing includes GELU. The FLOP estimate omits its implementation-dependent arithmetic. Thus the ridge classifies the **modeled** ceilings. Determining physical bottlenecks for individual kernels would require additional measurements. [Executed Python paths](../../../../fno_backends/autospectral/native_spectral.py) · [Native FFT, gather/scatter, product and activation kernels](../../../../experiments/fno_paper_darcy/csrc/native_spectral_lowmode_kernel.cu)

## Reproduction

Run the following from the repository root to regenerate the results table and print the group medians using Python's standard library.

```sh
python results/forward-664/roofline/sweep/analyze.py
```

Run `python results/forward-664/roofline/sweep/plot.py` with Matplotlib installed to redraw the figure.

The optional extraction script rebuilds the published timing extract from the original benchmark outputs. Its two arguments point to the respective raw run directories.

```sh
python results/forward-664/roofline/sweep/extract.py \
  --full664 /path/to/full664/raw/core_broad_union \
  --guard101 /path/to/guard_envelope101/raw/guard_envelope101
```
