"""Frozen after two pilot sweeps, before the full four-way comparison."""


def choose(shape):
    # One frequency tile holds the whole small channel matrix in registers.
    # Sharing it across multiple examples offsets the reduction cost. Smaller
    # channel matrices also fit efficiently for batch-one execution.
    small_matrix = max(shape.cin, shape.cout) <= 32
    reuse_or_narrow = shape.batch > 1 or max(shape.cin, shape.cout) < 32
    if small_matrix and reuse_or_narrow and shape.batch <= 8:
        return 'reduce'
    return 'scatter'
