"""Frozen dispatch for 3D dense four-quadrant FNO forward on A100."""


def choose(shape):
    # Split the width transform when at most half of its real FFT bins are retained.
    name = 'direct_pruned' if 2 * shape.kw <= shape.width // 2 + 1 else 'direct'
    # A single contiguous GEMM covers a batch-one pointwise projection.
    return name + '_sgemm' if shape.batch == 1 else name
