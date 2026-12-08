"""Extract final-dispatch CUDA-event samples from the two archived A100 runs."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from analyze import HERE, SHAPE, manifest, shape_key


BACKENDS = {
    "v1_full664_unchanged_plan": "experimental_fnobridge_switches_frozen_complement_v1",
    "v2_envelope101": "experimental_fnobridge_switches_complement_guard_v2",
}
RUNTIME_FIELDS = (
    "delegate_backend_family", "runtime_gather_impl", "runtime_spectral_mul_impl",
    "runtime_scatter_impl", "runtime_inverse_backend", "resolved_skip_conv_impl",
)


def extract(folder, source, published):
    backend = BACKENDS[source]
    for path in sorted(folder.glob("r[01]_*/vendor*.json")):
        raw = path.read_bytes()
        run = json.loads(raw)
        config = run["config"]
        rep = int(path.parent.name[1])
        assert config["cuda_device"] == "NVIDIA A100-PCIE-40GB"
        assert not config["cuda_matmul_allow_tf32"] and not config["cudnn_allow_tf32"]
        order = config["backends"]
        assert (order.index(backend) > order.index("vendor_library_reference")) == (rep == 0)
        for result in run["results"]:
            assert result["modes_h"] == result["modes_w"] == result["modes"]
            key = shape_key(result)
            if published[key]["measurement_source"] != source:
                continue
            arm = result["backends"][backend]
            timing = arm["timing"]
            metadata = arm["backend_metadata"]
            assert result["apply_gelu"] and result["execution_mode"] == "cudagraph"
            assert metadata["tail_has_bias_fused"] and metadata["tail_epilogue_impl"] == "flat"
            assert not metadata.get("skip_mm_chunk_size")
            times = timing["samples_ms"]
            assert len(times) == 7 and statistics.median(times) == timing["median_ms"]
            baseline_ms = result["backends"]["vendor_library_reference"]["timing"]["median_ms"]
            ratio = json.loads(published[key]["per_replicate_speedups"])[rep]
            assert math.isclose(baseline_ms / timing["median_ms"], ratio, rel_tol=1e-9)
            yield {
                **dict(zip(SHAPE, key)), "measurement_source": source, "replicate": rep,
                **{k: metadata[k] for k in RUNTIME_FIELDS},
                "overlap_skip": int(metadata["overlap_skip"]),
                "replays_per_sample": int(timing["repeats"]),
                "fnobridge_samples_ms": json.dumps(times, separators=(",", ":")),
                "baseline_median_ms": baseline_ms,
                "max_relative_l2_error": arm["output_delta_vs_vendor_library_reference"]["max_rel_l2"],
                "source_file": str(path.relative_to(folder)),
                "source_sha256": hashlib.sha256(raw).hexdigest(),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full664", type=Path, required=True, help="Full run raw/core_broad_union directory")
    parser.add_argument("--guard101", type=Path, required=True, help="Guard run raw/guard_envelope101 directory")
    args = parser.parse_args()
    published = manifest()
    rows = list(extract(args.full664, "v1_full664_unchanged_plan", published))
    rows.extend(extract(args.guard101, "v2_envelope101", published))
    rows.sort(key=lambda r: (shape_key(r), r["replicate"]))
    assert [(shape_key(r), r["replicate"]) for r in rows] == [
        (key, rep) for key in sorted(published) for rep in (0, 1)
    ]
    with (HERE / "samples.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
