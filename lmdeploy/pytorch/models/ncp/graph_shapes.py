# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP prefill capture sizes and warmup samples."""
_MAX_PACKED_PREFILL_ROWS = 4096


def prefill_capture_sizes(max_tokens):
    """Text capacities used by both engine warmup and stage selection."""
    powers = (1 << i for i in range(5, max_tokens.bit_length()))
    return sorted({max_tokens, *(n for n in (1, 4, 16, *powers, 768) if n <= max_tokens)})


def packed_prefill_limit(max_batch, max_tokens):
    """Include the stage bucket containing the largest short packed batch."""
    target = min(_MAX_PACKED_PREFILL_ROWS, 128 * max_batch, max_tokens)
    return next(rows for rows in prefill_capture_sizes(max_tokens) if rows >= target)


def packed_prefill_samples(max_batch, max_tokens, is_hopper: bool = False):
    """Bound startup by request capacity and two representative row
    densities."""
    for batch in (2, 4):
        if batch <= max_batch and batch * 128 <= max_tokens:
            yield (128,) * batch
            yield (127, 129) * (batch // 2)

    # The layer graph budget is bounded independently of the engine's chunk limit.
    # Warm a sparse and a dense batch at each existing row bucket. Intermediate
    # batch sizes reuse their metadata capacity at replay.
    if max_batch <= 4 or not is_hopper:
        return
    limit = packed_prefill_limit(max_batch, max_tokens)
    for rows in prefill_capture_sizes(max_tokens):
        if rows > limit:
            break
        if rows >= 32 * min(8, max_batch):
            sparse = max(8, 1 << ((rows - 1) // 128).bit_length())
            dense = 1 << ((rows // 32).bit_length() - 1)
            for batch in sorted({min(max_batch, sparse), min(max_batch, dense)}):
                width, remainder = divmod(rows, batch)
                lengths = (width + 1,) * remainder + (width,) * (batch - remainder)
                yield lengths
                if width >= 64 and width % 64 == 0 and not remainder:
                    # Cross a chunk boundary in half the requests, keeping total rows fixed.
                    yield (width - 1, width + 1) * (batch // 2) + (width,) * (batch % 2)
