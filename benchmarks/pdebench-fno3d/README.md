# Complete PDEBench 3-D compressible Navier–Stokes FNO

This benchmark executes the published four-block `FNO3d` from PDEBench, including coordinate concatenation, input lifting, padding, all spectral and pointwise branches, residual addition, three nonlinearities, cropping, both projection layers and the output nonlinearity. The fourth Fourier block has no activation. The FNO section of the 3-D CFD YAML specifies five fields, ten previous time steps, width 20, twelve modes along each axis and batch five. The original grid is 128³, and the task configuration uses every second point. The input to the model is 64³. Its Fourier blocks see 64×64×70 after padding. We also report batch one.

The test uses the first five trajectories in the published random-initial-condition CFD training file, with byte-range extraction validated against its HDF5 layout. Field order is density, pressure, Vx, Vy and Vz. Inputs and targets retain their published values, and coordinates come from the file. All arms start with identical seeded PDEBench-initialized weights. This is a runtime and numerical-equivalence experiment. It does not evaluate forecast accuracy for a trained checkpoint.

- [Upstream FNO3d](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/models/fno/fno.py)
- [3-D CFD task settings](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/models/config/args/config_3DCFD.yaml)
- [Upstream training loop](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/models/fno/train.py)
- [PDEBench dataset](https://doi.org/10.18419/darus-2986)

## Timed implementations

1. `upstream` imports the pinned, unmodified PDEBench class. Its spectral transform uses rank-three real FFTs, four quadrant-specific einsums and rank-three inverse real FFTs. It uses Conv3d for each 1×1×1 spatial projection.
2. `packed_cuda` gives the vendor-library comparator prepacked spectral weights and one complex cuBLAS batched matrix multiplication across all four quadrants. Its frequency maps use PyTorch index operations and rank-three cuFFT transforms. The head, spatial projections, residuals and tail follow the upstream implementation.
3. `bridge` shares the same packed weight format and vendor batched matrix multiplication. It applies the full real FFT along the last axis and computes depth/height FFTs for the retained width bins. The inverse and both autograd adjoints use the same retained-mode representation, with Hermitian boundary factors. The batch-one spatial projection uses a single GEMM as in the existing 3-D layer dispatch. The published batch-five case uses Conv3d.

Both trainable packed layouts use native parameter storage for their tested optimizer. Converting upstream weights is outside timing. The parameter-gradient test maps each quadrant back to the original named tensor. It checks the output, input history, coordinate grid and all 30 active parameter tensors using a fixed nonzero random output cotangent. The eight BatchNorm parameters declared but unused by the original model must have no gradient in every implementation. We also compare predictions and losses after one matched Adam update.

## Time boundaries

- **Inference** measures the full model in inference mode. On a multistep rollout it also includes feeding model predictions back into the history.
- **Backward** measures a whole-model vector–Jacobian product for the features and all trainable parameters. The forward tape is constructed outside the timed interval. Coordinates are treated as fixed during timing.
- **Training** measures clearing gradients, a fresh complete forward, mean squared error, backward through every model block, and the Adam update. The optimizer uses the PDEBench learning rate of 0.001 and weight decay of 0.0001. Data and targets are already on the GPU. The primary experiment predicts the next physical step. The separate autoregressive experiment uses all eleven forecasts from the task's ten history frames and 21-frame training horizon, and sums the eleven per-step losses.

All timed arms use eager execution with FP32 and complex64, disabled TF32 and the same initialized weights, data, optimizer settings, number of complete updates and timing scheme. CUDA events time repeated iterations in alternating implementation order. The median of the per-sweep mean latency is reported. Compiling kernels, initial setup, data loading and numerical checks precede timing.

## Reproduce

Use an NVIDIA GPU with PyTorch, CUDA cuFFT and Triton. The optional data extractor also needs NumPy, requests and h5py. From this directory, fetch the pinned files and extract the actual sampled trajectories. A batch-five extraction of all 21 times writes approximately 529 MiB. A one-step run only needs eleven times, so `--steps 11` reduces the download.

```bash
python source/fetch_upstream.py
python source/fetch_cfd.py --output data/cfd --samples 5 --steps 21
python source/benchmark.py --data data/cfd --output results/formal_one_step --batches 1 5 --steps 1 --repeats 12 --inner 4 --warmups 3
python source/benchmark.py --data data/cfd --output results/formal_rollout --batches 5 --steps 11 --repeats 5 --inner 1 --warmups 2
```

Each run writes its software and GPU settings, individual timing samples, summaries, tensor-wise numerical checks and a separate Adam-update check. Per-case timings and the input-data checksums accompany the public result tables.
