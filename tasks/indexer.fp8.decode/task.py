"""FlyDSL bench task: the sparse-attention indexer's fp8 MQA logits over the paged index-key cache (decode), aiter's
FlyDSL kernel.

Stock: aiter `aiter/ops/flydsl/kernels/mqa_logits/fp8_paged_mqa_logits_gfx950.py::flydsl_fp8_paged_mqa_logits` (aiter
7a8a0a37), in FlyDSL's tree under `kernels/aiter/` (stock patches aiter-flydsl-7a8a0a37 and
aiter-flydsl-paged-mqa-logits-7a8a0a37: aiter's files, imports rewritten), launched as aiter's own dispatcher
(`aiter/paged_mqa_logits.py::run_paged_mqa_logits`) launches a FlyDSL row: `SplitKV = flydsl_split_kv(...)` at 3
workgroups a CU, bounded by the logits' width rather than the live lengths, so the call never reads device memory on
the host and is graph-capturable.

The served case: the lightning indexer of GLM-5.3 and GLM-5.3-Flash during decode (EAGLE target verify and draft
extend) under SGLang on MI355X. Every query row is one call row (next_n 1, the form SGLang calls the op in) with its own
context length and its request's page table. The index-key cache holds 64-key pages, each 64 keys x 128 fp8 e4m3fn
bytes, 16x16-preshuffled, followed by the page's 64 fp32 scales. Output: `logits[r, j] = sum_h w[r, h] relu(scale_j
q[r, h] . k_j)` for j < ctx[r]; the columns at and past ctx[r] are not read by the caller (its top-k reads only
[0, ctx[r]) of a row), so the kernel need not write them.

Shape keys:
- `R` the call's rows, `n` rows a request (the speculative width: draft tokens verified, or draft-extend rows); the
  requests are R / n rounded up, the last one holding the rows left over.
- `P` the key pool: 1, one key per token; 4, GLM-5.3-Flash's k-pool, one pooled key per 4 tokens.
- `W` the logits' row width (the engine's max_model_len: 1048704, or 262272 for the k-pool), which also sets the page
  table's width W / 64; a W that is not a whole number of 64-key pages is rounded up to one.
- `pool` the pages of the device's index-key cache (default 64454), over which each request's pages are scattered.
- `L` (optional) the requests' token counts. Without it they follow the served batches: request b of B takes the
  (b + 1/2) / B quantile of the AgentX corpus's prompt lengths (`AGENTX_PROMPT_QUANTILES`, linear between them,
  clipped to the 10th and 99th percentiles), at most W P tokens, all scaled down together when their pages exceed
  95 % of the pool (each request then keeps at least n tokens).
- Row j of a request of L tokens and m rows scores the keys of its first L - m + 1 + j tokens, (L - m + 1 + j) // P
  keys (0 when that is negative).

Trusted task layer: inputs, the fp64 reference, the bound, the adapter (stock) and production's Gluon entry (bar).
"""

import math

import torch

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
HEADS, DIM, KB, INDEX_DIM = 32, 128, 64, 132
#: keys per fp64 chunk of the reference
CHUNK_KEYS = 1 << 16
#: workgroups a CU aiter's dispatcher launches the FlyDSL kernel with (paged_mqa_logits.FLYDSL_DEFAULT_WG_PER_CU)
WG_PER_CU = 3
#: index-key cache pages when a shape does not state them
POOL = 64454
#: the AgentX corpus's prompt lengths (InferenceX's agentic replay, uncapped) at these quantiles
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90, 0.99)
AGENTX_PROMPT_QUANTILES = (32704, 64768, 142016, 310464, 549504, 863488)


def _quantile(q):
    q = min(max(q, QUANTILES[0]), QUANTILES[-1])
    pts = AGENTX_PROMPT_QUANTILES
    for (q0, v0), (q1, v1) in zip(zip(QUANTILES, pts), zip(QUANTILES[1:], pts[1:])):
        if q <= q1:
            return v0 + (v1 - v0) * (q - q0) / (q1 - q0)
    return pts[-1]


def contexts(requests, rows_per_request, pool_keys, width, pool):
    """The requests' token counts: the (b + 1/2) / B quantiles of the AgentX prompt lengths, at most `width` x
    `pool_keys` tokens, scaled down together to fit 95 % of the pool's pages (each then at least n tokens)."""
    lens = [int(round(_quantile((b + 0.5) / requests))) for b in range(requests)]
    lens = [min(x, width * pool_keys) for x in lens]
    pages = sum(math.ceil(x / pool_keys / KB) for x in lens)
    if pages > 0.95 * pool:
        scaled = 0.95 * pool / pages
        lens = [max(rows_per_request, int(x * scaled)) for x in lens]
    return lens


def problem(shape):
    rows = max(1, int(shape["R"]))
    n = min(max(1, int(shape.get("n", 1))), rows)
    P = max(1, int(shape.get("P", 1)))
    width = -(-max(KB, int(shape["W"])) // KB) * KB
    pool = max(1, int(shape.get("pool", POOL)))
    requests = -(-rows // n)
    if shape.get("L") is not None:
        lens = [int(x) for x in shape["L"]]
        if len(lens) != requests:
            raise ValueError(f"{len(lens)} request lengths for {rows} rows of {n}")
    else:
        lens = contexts(requests, n, P, width, pool)
    counts = [n] * (requests - 1) + [rows - n * (requests - 1)]
    ctx = []
    for length, m in zip(lens, counts):
        ctx += [min(width, max(0, (length - m + 1 + j) // P)) for j in range(m)]
    firsts = [sum(counts[:b]) for b in range(requests)]
    pages = [-(-max(ctx[f:f + m]) // KB) for f, m in zip(firsts, counts)]
    return {"R": rows, "n": n, "P": P, "L": lens, "counts": counts, "firsts": firsts, "ctx": ctx, "W": width,
            "BT": width // KB, "pool": pool, "pages": pages}


def output_specs(shape):
    p = problem(shape)
    return {"logits": ((p["R"], p["W"]), torch.float32)}


def preshuffle(raw):
    """aiter's `shuffle_weight(data, layout=(16, 16))` on a page's [64, 128] fp8 bytes, as the index-key writer stores
    them: [pages, 64, 128] -> 16-key x 32-byte tiles, each tile's two 16-byte halves key-major."""
    pages = raw.shape[0]
    x = raw.view(torch.uint8).view(pages, KB // 16, 16, DIM // 32, 2, 16)
    return x.permute(0, 1, 3, 4, 2, 5).contiguous().view(pages, KB * DIM)


def make_inputs(shape, distribution, seed, device):
    """`normal`: aiter's op test data (queries normal in fp8, keys normal quantized per key to fp8 with an fp32 scale
    of amax / 448, head weights normal). `heavy_tail`: as `normal`, with each key's and each query row's magnitude
    log-normal (sigma 1.5, a query row's factor capped at 60) and the head weights scaled by (32 x 128)^-1/2, as the
    indexer's weight projection scales them. Every request's pages are distinct and scattered over the whole pool
    (seeded); the rows of a request share its page table, whose unused entries are 0. `kv_raw` and `kv_scales` are
    the cache's fp8 codes (unshuffled) and scales, for the reference."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    R, pool = p["R"], p["pool"]
    q = torch.randn(R, HEADS, DIM, generator=gen, device=device)
    w = torch.randn(R, HEADS, generator=gen, device=device)
    k = torch.randn(pool * KB, DIM, generator=gen, device=device)
    if distribution == "heavy_tail":
        q = q * torch.exp(1.5 * torch.randn(R, 1, 1, generator=gen, device=device)).clamp(max=60.0)
        k = k * torch.exp(1.5 * torch.randn(pool * KB, 1, generator=gen, device=device))
        w = w * (HEADS * DIM) ** -0.5
    elif distribution != "normal":
        raise ValueError(f"unknown distribution {distribution!r}")
    q = q.clamp(-FP8_MAX, FP8_MAX).to(FP8).view(R, 1, HEADS, DIM)
    scale = (k.abs().amax(dim=1).clamp(min=1e-4) / FP8_MAX).float()
    raw = (k / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8).view(pool, KB, DIM)
    del k
    scale = scale.view(pool, KB)
    cache = torch.empty(pool, KB * INDEX_DIM, dtype=torch.uint8, device=device)
    cache[:, : KB * DIM] = preshuffle(raw)
    cache[:, KB * DIM:] = scale.view(torch.uint8).view(pool, KB * 4)
    need = sum(p["pages"])
    if need > pool:
        raise ValueError(f"shape needs {need} pages, pool has {pool}")
    perm = torch.randperm(pool, generator=gen, device=device)[:need].to(torch.int32)
    tables = torch.zeros(R, p["BT"], dtype=torch.int32, device=device)
    used = 0
    for first, m, pages in zip(p["firsts"], p["counts"], p["pages"]):
        tables[first:first + m, :pages] = perm[used:used + pages]
        used += pages
    ctx = torch.tensor(p["ctx"], dtype=torch.int32, device=device)
    return {"q": q, "kv_cache": cache.view(pool, KB, 1, INDEX_DIM), "kv_raw": raw, "kv_scales": scale,
            "weights": w.float().contiguous(), "context_lens": ctx, "block_tables": tables}


def _request_rows(inputs, p, b):
    """Request b's keys (fp64, scaled) over its longest row's context, its rows' queries, weights and ctx."""
    first, m = p["firsts"][b], p["counts"][b]
    rows = slice(first, first + m)
    ctx = p["ctx"][rows]
    end = max(ctx)
    pages = inputs["block_tables"][first, : -(-end // KB)].long()
    keys = inputs["kv_raw"][pages].reshape(-1, DIM)[:end].double()
    keys = keys * inputs["kv_scales"][pages].reshape(-1)[:end].double()[:, None]
    q = inputs["q"][rows, 0].double()
    w = inputs["weights"][rows].double()
    return rows, ctx, keys, q, w


def reference(inputs, shape):
    """fp64 logits on the exact fp8 codes and scales, -inf at and past each row's ctx (the caller's view of the
    columns it does not read)."""
    p = problem(shape)
    ref = torch.full((p["R"], p["W"]), float("-inf"), dtype=torch.float64, device=inputs["q"].device)
    for b in range(len(p["counts"])):
        rows, ctx, keys, q, w = _request_rows(inputs, p, b)
        for first in range(0, keys.shape[0], CHUNK_KEYS):
            last = min(keys.shape[0], first + CHUNK_KEYS)
            scores = torch.einsum("nhd,kd->nhk", q, keys[first:last]).relu_()
            block = torch.einsum("nhk,nh->nk", scores, w)
            for j, c in enumerate(ctx):
                if c > first:
                    ref[rows.start + j, first:min(c, last)] = block[j, : min(c, last) - first]
    return {"logits": ref}


def bound(name, ref, tolerance, inputs, shape):
    """Per element `t F_r G_j`: F_r = sum_h |w[r, h]| |q[r, h]|, G_j = scale_j |k_j| (Euclidean norms), which bound
    every head's term of the logit (Cauchy-Schwarz); `t` in task.json, calibrated over the stock and production
    kernels. Key j of row r is slot j % 64 of page block_tables[r, j // 64]; 0 past the row's ctx (the reference is
    -inf there, and so is the decoded output)."""
    p = problem(shape)
    F = (inputs["weights"].double().abs() * inputs["q"][:, 0].double().norm(dim=-1)).sum(dim=1)
    G = inputs["kv_scales"].double().reshape(-1) * inputs["kv_raw"].double().norm(dim=-1).reshape(-1)
    out = torch.zeros(p["R"], p["W"], dtype=torch.float64, device=F.device)
    slots = torch.arange(KB, device=F.device)
    for r, c in enumerate(p["ctx"]):
        if c:
            pages = inputs["block_tables"][r, : -(-c // KB)].long()
            keys = (pages[:, None] * KB + slots[None, :]).reshape(-1)[:c]
            out[r, :c] = float(tolerance) * F[r] * G[keys]
    return out


#: The caller reads only [0, ctx[r]) of a row: what the kernel leaves past it is not the kernel's to write.
DECODED_OUTPUTS = ("logits",)


def decode(name, stored, index, outputs, inputs, shape):
    """The logits as the caller reads them: -inf at and past each row's ctx, whole or at the sampled flat positions."""
    p = problem(shape)
    device = inputs["q"].device
    values = stored.to(device)
    ctx = inputs["context_lens"].long()
    if index is None:
        cols = torch.arange(p["W"], device=device)
        return values.view(p["R"], p["W"]).masked_fill(cols[None, :] >= ctx[:, None], float("-inf")), None
    flat = index.to(device).long()
    row, col = flat // p["W"], flat % p["W"]
    return values.masked_fill(col >= ctx[row], float("-inf")), index


def flydsl_split_kv(rows, width, wg_per_cu, cu_count):
    """aiter.paged_mqa_logits.flydsl_split_kv: bounded by the logits' width, not the live lengths."""
    pages = -(-width // KB)
    return max(1, min(pages, -(-(cu_count * wg_per_cu) // rows)))


def prepare(shape, inputs, outputs, launch=None):
    """The stock entry and its launch: SplitKV from `flydsl_split_kv` at `wg_per_cu` workgroups a CU (aiter's default
    3), or an explicit `split_kv` (a point of the launch space)."""
    from kernels.aiter.kernels.mqa_logits import fp8_paged_mqa_logits_gfx950 as mod

    p = problem(shape)
    launch = launch or {}
    split = launch.get("split_kv") or flydsl_split_kv(p["R"], p["W"], int(launch.get("wg_per_cu") or WG_PER_CU),
                                                      mod.device_cu_count(torch.cuda.current_device()))
    return mod.flydsl_fp8_paged_mqa_logits, p["W"], int(split)


def run(prepared, inputs, outputs, shape):
    entry, width, split = prepared
    entry(inputs["q"], inputs["kv_cache"], inputs["weights"], outputs["logits"], inputs["context_lens"],
          inputs["block_tables"], width, Preshuffle=True, KVBlockSize=KB, SplitKV=split)


def external_aiter_gluon_paged_mqa_logits(shape, inputs, outputs):
    """Production's kernel: aiter's Gluon `deepgemm_fp8_paged_mqa_logits` (`aiter/ops/triton/attention/
    pa_mqa_logits.py`, kernel `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle`) from the external environment's aiter
    and Triton, called as SGLang's indexer calls it: queries `[R, 1, 32, 128]`, per-row lengths, the page table,
    Preshuffle=True, KVBlockSize=64, ChunkK, WavePerEU and SplitKV at the entry's defaults."""
    from aiter.ops.triton.attention.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits

    width = problem(shape)["W"]

    def call(inputs, outputs):
        deepgemm_fp8_paged_mqa_logits(inputs["q"], inputs["kv_cache"], inputs["weights"], outputs["logits"],
                                      inputs["context_lens"], inputs["block_tables"], width, Preshuffle=True,
                                      KVBlockSize=KB)

    return call
