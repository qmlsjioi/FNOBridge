"""Extract training samples 0..4 from the public 88 GB PDEBench file by byte range.

Requires requests, h5py and numpy. The raw file and presigned URLs are never stored.
"""
import argparse
import concurrent.futures
import io
import json
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import requests

URL = "https://darus.uni-stuttgart.de/api/access/datafile/164693"
SIZE = 88080391768
FIELDS = ["density", "pressure", "Vx", "Vy", "Vz"]


def get_range(start, length):
    # A distinct query key also works with shared proxies which cache by URL.
    for attempt in range(4):
        try:
            response = requests.get(URL, params={"range": f"{start}-{length}-{attempt}"},
                                    headers={"Range": f"bytes={start}-{start+length-1}",
                                             "Accept-Encoding": "identity"}, timeout=(15, 90))
            response.raise_for_status()
            expected = f"bytes {start}-{start+length-1}/{SIZE}"
            if response.headers.get("Content-Range") != expected or len(response.content) != length:
                raise IOError(f"server did not return exact requested byte range {start} + {length}")
            return response.content
        except (requests.RequestException, IOError):
            if attempt == 3:
                raise


class RemoteHeader(io.RawIOBase):
    def __init__(self):
        self.pos = 0

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, SIZE)[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    @lru_cache(maxsize=48)
    def block(self, position):
        return get_range(position, min(65536, SIZE - position))

    def readinto(self, target):
        remaining = len(target)
        start = self.pos
        while remaining:
            blockstart = self.pos // 65536 * 65536
            src = self.block(blockstart)
            begin = self.pos - blockstart
            n = min(len(src) - begin, remaining)
            if n == 0:
                break
            target[self.pos-start:self.pos-start+n] = src[begin:begin+n]
            self.pos += n
            remaining -= n
        return self.pos - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--steps", type=int, default=11)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    layout = args.output / "layout.json"
    if layout.exists():
        info = json.loads(layout.read_text())
    else:
        with h5py.File(RemoteHeader(), "r") as f:
            info = {}
            for name in FIELDS + ["x-coordinate", "y-coordinate", "z-coordinate"]:
                data = f[name]
                assert data.chunks is None and data.dtype == np.dtype("<f4")
                info[name] = {"offset": data.id.get_offset(), "shape": list(data.shape)}
        layout.write_text(json.dumps(info, indent=2))
    print("layout", info, flush=True)
    axis = []
    for name in ("x-coordinate", "y-coordinate", "z-coordinate"):
        entry = info[name]
        axis.append(np.frombuffer(get_range(entry["offset"], 4 * entry["shape"][0]), dtype="<f4")[::2])
    np.save(args.output / "grid.npy", np.stack(np.meshgrid(*axis, indexing="ij"), -1))
    def field_sample(work):
        field, sample = work
        filename = args.output / f"sample{sample}_{field}.npy"
        previous = np.load(filename, mmap_mode="r") if filename.exists() else None
        done = previous.shape[-1] if previous is not None else 0
        if done >= args.steps:
            return
        entry = info[field]
        _, timesteps, *spatial = entry["shape"]
        frame = int(np.prod(spatial))*4
        start = entry["offset"] + sample * timesteps * frame
        frames = [previous.transpose(3, 0, 1, 2)] if previous is not None else []
        # Keeping requests to two adjacent times bounds transient RAM and retries.
        for t in range(done, args.steps, 2):
            n = min(2, args.steps-t)
            raw = get_range(start+t*frame, frame*n)
            frames.append(np.frombuffer(raw, dtype="<f4").reshape(n, *spatial)[:, ::2, ::2, ::2].copy())
        temporary = filename.with_suffix(".partial.npy")
        np.save(temporary, np.concatenate(frames).transpose(1, 2, 3, 0))
        temporary.replace(filename)
        print("saved", sample, field, flush=True)
    tasks = [(field, sample) for sample in range(args.samples) for field in FIELDS]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(field_sample, tasks))


if __name__ == "__main__":
    main()
