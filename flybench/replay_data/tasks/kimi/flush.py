"""The cache flush before every timed call, as FlyBench's worker does it (flybench/worker.py, RULES D6).

A 768 MiB float32 buffer, written once (zeroed) when the process starts, is read whole into a preallocated 0-d float32
sink: `torch.sum(buffer, dim=0, out=sink)`. The read evicts what the caches held and leaves them holding clean lines;
nothing in the flush writes the buffer, and the sink is never reallocated.

"""

FLUSH_BYTES = 768 << 20
SPEC = {"bytes": FLUSH_BYTES, "dtype": "float32", "op": "torch.sum(buffer, dim=0, out=sink)",
        "buffer": "zeroed once at start", "sink": "preallocated 0-d float32"}


def make_flush(torch, device):
    """Returns (flush, buffer, sink); flush() enqueues the read on the current stream and returns nothing."""
    buffer = torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device=device)
    buffer.zero_()
    sink = torch.empty((), dtype=torch.float32, device=device)

    def flush():
        torch.sum(buffer, dim=0, out=sink)

    return flush, buffer, sink
