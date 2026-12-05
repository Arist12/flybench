"""FlyDSL bench task: paged-attention decode over a token-granular (page size 1) ragged KV cache, bf16 query, cache and
output.

Stock: `kernels/attention/pa_decode_ragged.py::pa_decode_ragged`, which the stock patch adds (no FlyDSL kernel read
this layout before it). The served case is
Qwen3.8-2.4T-A95B under SGLang on MI355X (the cookbook's TP8 MXFP4 cell): the aiter backend with SGLang's default page
size of 1 on HIP decodes through aiter's `paged_attention_ragged` (`kv_cache_layout="NHD"`, `block_size=1`) over a
cache of one `[num_kv_heads, head_dim]` row per token slot, 8 query heads and one KV head of 256 per rank, bf16
(`--kv-cache-dtype` auto; the checkpoint states no KV quantization).

Trusted task layer: inputs, the fp64 reference, the PyTorch eager baseline, the adapter and production's kernel as the
external baseline. Shape keys: `M` requests in flight, each over its context, `P` the requests SGLang's CUDA graph
pads the step with (a launch of M + P sequences: the padded ones, last, hold the backend's fill value of Q keys at
the pool's padding slot 0), `N` context length (keys per request, its `Q` new tokens included), `Q` query rows per
sequence (the verify width; production decodes 1), `H` query heads, `G` KV heads, `D` head size (128 or 256; V the
same), `V` fixed (1) or varlen (2) lengths; `dtype` the cache's (bf16).

The timed shapes are production's decode (Q = 1; Q of 2-4 are correctness shapes only) at the p10,
p50 and p90 of the context distribution borrowed from GLM-5.3's served requests (29,800 / 106,960 / 206,600 tokens; no
Qwen3.8-2.4T-A95B capture exists: the basis is code plus borrowed request lengths), for M of 1, 2, 4, 8 and 12 requests, and
batches of varied lengths (`V` 2): each request's context is drawn from that distribution (`traffic_lengths`: a
log-normal through the three quantiles, its two halves fitted to p10 and p90) and capped at `N`, the batch's longest,
on which production's partition count depends.
"""

import math

import torch

PLANTED = 16
#: Free slots between the sequences' own, as a radix cache leaves them: one per this many used slots.
FREE_EVERY = 8


def problem(shape):
    """The shape's parameters, on the values the kernel accepts: `real` requests over their contexts and `batch` the
    launch's sequences, the `pad` padded ones included."""
    q = min(max(int(shape["Q"]), 1), 4)
    kv_heads = int(shape.get("G", 1))
    group = max(1, -(-int(shape["H"]) // kv_heads))
    real, pad = max(int(shape["M"]), 1), max(int(shape.get("P", 0)), 0)
    return {
        "real": real, "pad": pad, "batch": real + pad, "ctx": max(int(shape["N"]), q), "q": q,
        "heads": group * kv_heads, "kv_heads": kv_heads, "group": group,
        "head": 128 if int(shape["D"]) <= 192 else 256, "varlen": int(shape.get("V", 1)) == 2,
    }


def output_specs(shape):
    p = problem(shape)
    return {"out": ((p["batch"] * p["q"], p["heads"], p["head"]), torch.bfloat16)}


def _plant(query, keys, slots, starts, lengths, p, generator):
    """Give each (sequence, KV head) PLANTED keys aligned with its queries: the first token, the last one (only the
    last query row may see it), the first row's causal limit, and random positions. Their logits are about 11 +- 4
    against the bulk's N(0, 1), so they hold most of the attention and the output is O(1) at any context length."""
    D, Q, group = p["head"], p["q"], p["group"]
    for b in range(p["real"]):
        n = int(lengths[b])
        extra = torch.randint(0, n, (PLANTED - 3,), generator=generator, device=keys.device)
        positions = torch.unique(torch.cat([torch.tensor([0, n - 1, n - Q], device=keys.device), extra]))
        rows = slots[int(starts[b]) + positions].long()
        for g in range(p["kv_heads"]):
            mean = query[b * Q:(b + 1) * Q, g * group:(g + 1) * group].float().mean(dim=(0, 1))
            keys[rows, g] = (4.0 * math.sqrt(D) * mean / mean.norm()).to(keys.dtype)


#: The context quantiles of GLM-5.3's served prompts the task borrows (calibrated 2026-12-02): p10, p50, p90.
CONTEXT_P10, CONTEXT_P50, CONTEXT_P90 = 29800, 106960, 206600
#: z of the 10th / 90th percentile of a standard normal.
Z90 = 1.2815515655446004


def traffic_lengths(count, q, longest, generator, device):
    """`count` contexts drawn from the borrowed request lengths: log-normal about the p50, its lower half's sigma fitted to the
    p10 and its upper half's to the p90; each in [q, longest], the first one at `longest` (the batch's longest, as the
    shape states it)."""
    import math

    z = torch.randn(count, generator=generator, device=device, dtype=torch.float64)
    low = math.log(CONTEXT_P50 / CONTEXT_P10) / Z90
    high = math.log(CONTEXT_P90 / CONTEXT_P50) / Z90
    ctx = torch.exp(math.log(CONTEXT_P50) + z * torch.where(z < 0, low, high))
    lengths = ctx.round().clamp(min=q, max=longest).to(torch.int32)
    lengths[0] = longest
    return lengths


def make_inputs(shape, distribution, seed, device):
    """A pool of token slots, each request's keys on a random set of them (page size 1 promises no order: which slots
    a request holds depends on what its allocator's free list held at each prefill chunk and decode step), one free
    slot in FREE_EVERY used ones; slot 0 is the pool's padding slot, which the P padded sequences read Q times each (the
    aiter backend's CUDA-graph fill value: 1 without speculative decoding, the draft tokens with it). `structured`: q,
    K, V standard normal in bf16 with planted keys (`_plant`). `uniform`: q, K, V uniform in [-1, 1], whose outputs
    average to about 0 at long contexts."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    R, B, S, Q, H, G, D = (p[k] for k in ("real", "batch", "ctx", "q", "heads", "kv_heads", "head"))
    if p["varlen"]:
        lengths = traffic_lengths(R, Q, S, gen, device)
    else:
        lengths = torch.full((R,), S, dtype=torch.int32, device=device)
    lengths = torch.cat([lengths, torch.full((B - R,), Q, dtype=torch.int32, device=device)])
    indptr = torch.zeros(B + 1, dtype=torch.int32, device=device)
    indptr[1:] = torch.cumsum(lengths, 0)
    used = int(indptr[R])
    pool = 1 + used + used // FREE_EVERY + 1
    slots = torch.cat([1 + torch.randperm(pool - 1, generator=gen, device=device)[:used],
                       torch.zeros((B - R) * Q, dtype=torch.int64, device=device)]).to(torch.int32)
    if distribution == "structured":
        draw = lambda *size: torch.randn(size, generator=gen, device=device).to(torch.bfloat16)  # noqa: E731
    elif distribution == "uniform":
        draw = lambda *size: (torch.rand(size, generator=gen, device=device) * 2 - 1).to(torch.bfloat16)  # noqa: E731
    else:
        raise ValueError(f"unknown distribution {distribution!r}")
    query = draw(B * Q, H, D)
    keys = draw(pool, G, D)
    values = draw(pool, G, D)
    if distribution == "structured":
        _plant(query, keys, slots, indptr, lengths, p, gen)
    return {"query": query, "keys": keys, "values": values, "kv_indptr": indptr, "kv_indices": slots,
            "lengths": lengths}


def _attention(inputs, shape, dtype):
    """Query row i of a sequence of length n sees its keys 0 .. n - Q + i, in the order kv_indices lists them; one KV
    head serves `group` query heads; scale D^-1/2."""
    p = problem(shape)
    Q, G, group = p["q"], p["kv_heads"], p["group"]
    out = torch.empty(output_specs(shape)["out"][0], dtype=dtype, device=inputs["query"].device)
    indptr = inputs["kv_indptr"].tolist()
    for b in range(p["batch"]):
        n = indptr[b + 1] - indptr[b]
        rows = inputs["kv_indices"][indptr[b]:indptr[b + 1]].long()
        k, v = inputs["keys"][rows].to(dtype), inputs["values"][rows].to(dtype)          # [n, G, D]
        query = inputs["query"][b * Q:(b + 1) * Q].to(dtype)                           # [Q, H, D]
        masked = torch.arange(n, device=out.device)[None, :] > (n - Q + torch.arange(Q, device=out.device))[:, None]
        for g in range(G):
            q = query[:, g * group:(g + 1) * group]
            logits = torch.einsum("qjd,kd->qjk", q, k[:, g]) * p["head"] ** -0.5
            logits = logits.masked_fill(masked[:, None, :], float("-inf"))
            weights = torch.softmax(logits, -1)
            out[b * Q:(b + 1) * Q, g * group:(g + 1) * group] = torch.einsum("qjk,kd->qjd", weights, v[:, g])
    return out


def reference(inputs, shape):
    return {"out": _attention(inputs, shape, torch.float64)}


def bound(name, ref, tolerance, inputs, shape):
    """Per element `t (|ref| + rms / 2)`, `t` the task.json tolerance and `rms` the RMS of the V cache of the element's
    KV head over the pool: relative where the output is large, and the scale of what attention averages where it is
    not, so outputs that cancel are held to the error of their inputs."""
    p = problem(shape)
    values = inputs["values"]
    total = torch.zeros(p["kv_heads"], dtype=torch.float64, device=values.device)
    step = max(1, (1 << 26) // (p["kv_heads"] * p["head"]))
    for first in range(0, values.shape[0], step):
        total += values[first:first + step].double().square().sum(dim=(0, 2))
    rms = (total / (values.shape[0] * p["head"])).sqrt().repeat_interleave(p["group"])[None, :, None]
    return float(tolerance) * (ref.abs() + rms / 2)


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_attention(inputs, shape, torch.float32))


def prepare(shape, inputs, outputs, launch=None):
    """The entry; a bar entry's `launch` (if any) fixes the split count the entry otherwise picks."""
    import functools

    from kernels.attention.pa_decode_ragged import pa_decode_ragged

    if launch:
        return functools.partial(pa_decode_ragged, num_partitions=int(launch["num_partitions"]))
    return pa_decode_ragged


def run(prepared, inputs, outputs, shape):
    # The split count and the partition buffers are the entry's own choice (`num_partitions` unset) unless the
    # production baseline's launch fixed it (`prepare`).
    prepared(outputs["out"], inputs["query"], inputs["keys"], inputs["values"], inputs["kv_indptr"],
             inputs["kv_indices"], problem(shape)["head"] ** -0.5)


#: SGLang 22df117's aiter backend (python/sglang/srt/layers/attention/aiter_backend.py): 256-token partitions,
#: max_num_partitions = ceil(max_context_len / 256) (262,144 tokens, Qwen3.8-2.4T's max_position_embeddings, with no
#: --context-length), and with SGLANG_AITER_DECODE_PARTITION_BUCKETS on (its default) the p16 / p128 buckets for
#: batches whose longest sequence holds at most 4,096 / 32,768 tokens.
PARTITION_SIZE, MAX_CONTEXT_LEN = 256, 262144
PARTITION_BUCKETS = ((4096, 16), (32768, 128))


def production_partitions(longest):
    """The max_num_partitions SGLang hands paged_attention_ragged for a batch whose longest sequence is `longest`."""
    for limit, partitions in PARTITION_BUCKETS:
        if longest <= limit:
            return partitions
    return -(-MAX_CONTEXT_LEN // PARTITION_SIZE)


def external_aiter_paged_attention_ragged(shape, inputs, outputs):
    """Production's decode: aiter's `paged_attention_ragged` (aiter 285579b6, the pin of SGLang's images through
    2026-11-16) with the arguments SGLang's aiter backend passes in forward_decode: the [slots, 1, G, D] views of the
    caches, `NHD`, block size 1, kv_cache_dtype `auto`, no softcap, unit k/v scales, a [B] kv_last_page_len of ones,
    SGLang's workspace and its bucketed partition count (`production_partitions`, from the batch's longest sequence,
    which SGLang reads on the host), over the M + P sequences of the CUDA-graph batch. One query row a sequence:
    production decodes without speculation."""
    p = problem(shape)
    if p["q"] != 1:
        raise ValueError("production's paged_attention_ragged decode runs one query row a sequence")
    from aiter import paged_attention_ragged

    G, D, H, B = p["kv_heads"], p["head"], p["heads"], p["batch"]

    def stage(inputs):
        partitions = production_partitions(int(inputs["lengths"].max()))
        device = inputs["query"].device
        workspace = torch.empty(B * H * partitions * D * 4 + 2 * B * H * partitions * 4, dtype=torch.uint8,
                                device=device)
        one = torch.tensor([1.0], dtype=torch.float32, device=device)
        return {**inputs, "k4": inputs["keys"].view(-1, 1, G, D), "v4": inputs["values"].view(-1, 1, G, D),
                "workspace": workspace, "partitions": partitions, "scale_one": one,
                "last": torch.ones(B, dtype=torch.int32, device=device)}

    def call(staged, outputs):
        paged_attention_ragged(outputs["out"], staged["workspace"], staged["query"], staged["k4"], staged["v4"],
                               D ** -0.5, staged["kv_indptr"], staged["kv_indices"], staged["last"], 1,
                               staged["partitions"], None, "auto", "NHD", 0.0, staged["scale_one"],
                               staged["scale_one"], None, PARTITION_SIZE)

    return stage, call
