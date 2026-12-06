"""Fetch and verify the exact PDEBench code and configuration underlying this benchmark."""
import hashlib
from pathlib import Path
import urllib.request

COMMIT = "4ff3e3a4aa1561721b5571fa3a048a0a463e0568"
FILES = {
    "pdebench/models/fno/fno.py": "78d5aad9b0dcf44adfd6ee55ad10d338d59db167620a99526adc3ebd4f29957b",
    "pdebench/models/fno/train.py": "22da584c435548340f19084c8d03df5384cd21675c382ce437015c2c0fabca05",
    "pdebench/models/fno/utils.py": "e042a6399de9c9a46fe422f21abb6bafbfa30e4c599cb5a30e32aca7158dd0da",
    "pdebench/models/config/args/config_3DCFD.yaml": "1991f314db0b80788a285fdf7021ee1657f8a6b12e215634050cc8cf45a39fb0",
    "pdebench/data_gen/data_gen_NLE/CompressibleFluid/config/args/3D_Multi_Rand.yaml": "560f2f16f2261586d85620b9df9ca07b5a09d1e77ab972a436f5037f30def7b0",
    "LICENSE.txt": "53015b22f7d9eccb67ab5aeb991b1b705d367ee70efa2311d34e72d2a36b9cc9",
}


def main():
    output = Path(__file__).resolve().parents[1] / "upstream"
    output.mkdir(exist_ok=True)
    for filename, expected in FILES.items():
        destination = output / Path(filename).name
        data = destination.read_bytes() if destination.exists() else None
        if data is None or hashlib.sha256(data).hexdigest() != expected:
            url = f"https://raw.githubusercontent.com/pdebench/PDEBench/{COMMIT}/{filename}"
            with urllib.request.urlopen(url, timeout=40) as result:
                data = result.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"checksum mismatch for {filename}")
            destination.write_bytes(data)
        print(expected, filename)


if __name__ == "__main__":
    main()
