"""Build the A100 C2C comparison using the headers from an external TurboFNO checkout."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True,
                        help="TurboFNO checkout with its TurboFFT submodule initialized")
    parser.add_argument("--nvcc", default="nvcc")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    upstream = args.upstream.resolve()
    headers = json.loads((root / "upstream_headers.json").read_text())
    for relative, expected in headers.items():
        path = upstream / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            parser.error(f"Missing or unexpected upstream header: {relative}")
    includes = ("utils", "TurboFFT/Common", "fusion_variants_benchmark/2D_D_exp_fused_fft_cgemm_ifft",
                "TurboFFT/TurboFFT/include/code_gen/generated/float2")
    subprocess.run([args.nvcc, "-O3", "-std=c++17", "-arch=sm_80", "--shared", "-Xcompiler", "-fPIC",
                    str(root / "full_layer_spectral.cu"), "-o", str(root / "full_layer_spectral.so"),
                    "-lcufft", "-lcublas", *[f"-I{upstream / subdir}" for subdir in includes]], check=True)


if __name__ == "__main__":
    main()
