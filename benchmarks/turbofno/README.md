# Complete-layer C2C comparison

Both paths execute from real contiguous NCHW input through exact GELU, including the input adapter, spectral path, spatial 1×1 projection, branch addition and bias. The spectral weights are shared across retained modes. The two signed height bands each have 32 modes and the width has 64 modes. Spectral-only Figure 4(b) uses a different timing boundary. [Per-configuration measurements and protocols](../../results/README.md)

The reference experiment used a single A100 PCIe 40 GB with PyTorch 2.12.1, CUDA 13.0 and Triton 3.7.1. The build verifies the SHA-256 checksums of 23 upstream headers. Instructions below start in the FNOBridge repository root. Use a free A100 and set its actual UUID in the environment before running the measurements.

```sh
git clone https://github.com/shixun404/TurboFNO.git external/TurboFNO
git -C external/TurboFNO checkout c83a74b860248d4a9fb9626179263f3761f5add4
git -C external/TurboFNO submodule update --init --recursive
python benchmarks/turbofno/build.py --upstream external/TurboFNO
nvidia-smi --query-gpu=index,uuid,name --format=csv
export CUDA_VISIBLE_DEVICES=GPU-your-selected-uuid
python benchmarks/turbofno/benchmark_turbofno_complete_layer.py \
  --manifest manifests/turbofno120.json --lib benchmarks/turbofno/full_layer_spectral.so \
  --out runs/turbofno120
python benchmarks/turbofno/summarize.py runs/turbofno120 --manifest manifests/turbofno120.json
```

The script times all 120 configurations. Each backend must pass FP64 checks on its complex intermediate, real spectral output, and post-GELU output for a configuration to contribute to the validated speedup. The original 512-point TurboFNO kernel is included in the timing sweep with its validation status. Upstream TurboFNO and TurboFFT remain external dependencies.
