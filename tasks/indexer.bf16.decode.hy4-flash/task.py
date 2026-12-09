"""Flybench task: Hy4-flash's compressed-indexer logits over the paged fp8 index-key cache (paged fp8 MQA logits),
decode. The planned id's `bf16` names the module's bf16 hidden-state input; the scorer's operands (queries and keys)
are fp8 e4m3fn and the task's `dtypes` say so.

Starting code: aiter `aiter/ops/flydsl/kernels/mqa_logits/fp8_paged_mqa_logits_gfx950.py` (aiter 7a8a0a37), in
FlyDSL's tree under `kernels/aiter/` (stock patches aiter-flydsl-7a8a0a37 and
aiter-flydsl-paged-mqa-logits-7a8a0a37: aiter's files, imports rewritten). The starter is that kernel at its default
launch. It is written for 32 query heads; the task's inputs carry Hy4's 16 heads zero-padded to 32 (the zeros
contribute nothing) and the index cache in the kernel's preshuffled layout. Production's stage (outside the timed
call) views the same data as vLLM's 16-head query and NORMAL block-flat cache, so both sides compute the same op.

Production: vLLM 0.34.1rc1.dev100+gc2cc003c5 (image
vllm/vllm-openai-rocm:nightly-c2cc003c5b644095cabcd5212d2967546ce344f8@sha256:1dd7481d...): the engine's
`FlashCompressedIndexer` calls `vllm.v1.attention.ops.rocm_aiter_mla_sparse.rocm_fp8_paged_mqa_logits(..., width,
cache_layout="NORMAL")`; on gfx950 with a 64-key block that routes to
`rocm_fp8_paged_mqa_logits_triton` and its `_fp8_paged_mqa_logits_decode_kernel`, *not* to aiter (the NORMAL cache
path bypasses the aiter dispatcher). The Triton kernel below is that function's body at the pin, with the workspace
manager replaced by the task's output buffer and `current_platform.fp8_dtype()` by torch.float8_e4m3fn. The call is
the deployment's: q [rows, 1, 16, 128] fp8, weights [rows, 16] fp32, context lengths in 64-key pages, one page-table
row per query row, width 2048 groups.

Shape keys:
- `M` the call's rows (tokens; Hy4's indexer scores every token against the pooled groups, one query row per token),
  `n` tokens a request (6 for the recipe's DFly verify width), `L` the requests' token counts after the step.
  Request b takes the n rows after its previous context; row j of a request of L tokens sits at position L - n + j and
  sees `min((pos + 1) // 4, L // 4)` pooled keys (compress ratio 4), at most `W`.
- `W` the logits' row width in pooled keys: 2048 groups (the recipe's `--max-model-len 8192` at ratio 4, rounded up
  to `POOL_PAGE_SIZE` 64). `pool` the index cache's 64-key pages (default 59016, the capture's cache), `KB` the pages
  a request's pages come in (64 here).
- The deployment caps contexts at 8,192 tokens (`--max-model-len 8192`), so the corpus p50/p90 lengths
  (142,016 / 549,504) are not runnable here; the shapes use the full 8,192-token context. This is recorded in
  `shapes.provenance` as a correction to the corpus lengths.

Trusted task layer: inputs, the fp32 reference (D11), the bound, the starter adapter and production's Triton kernel.
"""

import math

import torch

try:  # the CPU checks import the catalog without a GPU/Triton; the external side needs Triton
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised in the GPU image
    triton = None
    tl = None

#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
HEADS, DIM, KB, INDEX_DIM = 16, 128, 64, 132
#: The kernel's query-head tile (aiter's gfx950 paged kernel is written for 32).
TILE_HEADS = 32
#: Compressed keys per token (Hy4's compressed_indexer_compress_ratio).
RATIO = 4
#: The logits' width in pooled keys: 8,192 tokens / 4, rounded up to 64-key pages.
WIDTH = 2048
#: The index cache's pages in the capture (59,016 x 64 x 132 bytes).
POOL = 59016
#: fp32 elements of the reference's score tensor: rows and keys per block.
CHUNK_ROWS, CHUNK_KEYS = 256, 2048
#: aiter's dispatcher launches three workgroups a CU.
WG_PER_CU = 3


def problem(shape):
    rows = max(1, int(shape["M"]))
    width = -(-max(KB, int(shape.get("W", WIDTH))) // KB) * KB
    n = min(max(1, int(shape.get("n", 1))), rows)
    requests = -(-rows // n)
    counts = [n] * (requests - 1) + [rows - n * (requests - 1)]
    if shape.get("L") is not None:
        lens = [int(x) for x in shape["L"]]
        if len(lens) != requests:
            raise ValueError(f"{len(lens)} request lengths for {rows} rows of {n}")
    else:
        lens = [RATIO * width] * requests
    pool = max(1, int(shape.get("pool", POOL)))
    ctx = []
    for length, m in zip(lens, counts):
        length = max(length, m)
        ctx += [min(width, max(0, (length - m + 1 + j) // RATIO)) for j in range(m)]
    firsts, pages = [], []
    for b, m in enumerate(counts):
        firsts.append(sum(counts[:b]))
        pages.append(-(-max(ctx[firsts[-1]:firsts[-1] + m]) // KB))
    return {"rows": rows, "width": width, "n": n, "requests": requests, "counts": counts, "L": lens, "ctx": ctx,
            "firsts": firsts, "pages": pages, "table": width // KB, "pool": pool}


def output_specs(shape):
    p = problem(shape)
    return {"logits": ((p["rows"], p["width"]), torch.float32)}


def _preshuffle(raw):
    """aiter's `shuffle_weight(data, layout=(16, 16))` on [pages, 64, 128] fp8 bytes: 16-key x 32-byte tiles, each
    tile's two 16-byte halves key-major (the layout the starter kernel reads)."""
    pages = raw.shape[0]
    x = raw.view(torch.uint8).view(pages, KB // 16, 16, DIM // 32, 2, 16)
    return x.permute(0, 1, 3, 4, 2, 5).contiguous().view(pages, KB * DIM)


def _normal_cache(pool, values, scales, device):
    """vLLM's NORMAL index cache: each page's block-flat values [64 x 128] followed by its 64 fp32 scales."""
    cache = torch.empty(pool, KB, 1, INDEX_DIM, dtype=torch.uint8, device=device)
    flat = cache.view(torch.uint8).reshape(pool, KB * INDEX_DIM)
    flat[:, : KB * DIM] = values.view(torch.uint8).reshape(pool, KB * DIM)
    flat[:, KB * DIM:] = scales.view(torch.uint8).reshape(pool, KB * 4)
    return cache


def _preshuffled_cache(pool, values, scales, device):
    """The starter kernel's pages: preshuffled values, then the page's 64 fp32 scales."""
    cache = torch.empty(pool, KB, 1, INDEX_DIM, dtype=torch.uint8, device=device)
    flat = cache.view(torch.uint8).reshape(pool, KB * INDEX_DIM)
    flat[:, : KB * DIM] = _preshuffle(values.contiguous())
    flat[:, KB * DIM:] = scales.view(torch.uint8).reshape(pool, KB * 4)
    return cache


def make_inputs(shape, seed, device):
    """One GPU MODE-style draw (D11, F2): standard-normal queries, keys and head weights, the queries clamped to fp8
    e4m3fn, each key quantized to fp8 under its own fp32 scale (aiter's op test data). Every request's pages are
    distinct and scattered over the pool (seeded); table entries past a request's pages are 0. Hy4's 16 query heads
    are zero-padded to the starter kernel's 32, and the cache is provided both NORMAL (production) and preshuffled
    (starter). Both layouts and the padding are built here, outside every timed call."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    rows, width, pool, KB_ = p["rows"], p["width"], p["pool"], KB
    q16 = torch.randn(rows, HEADS, DIM, generator=gen, device=device)
    q16 = q16.clamp(-FP8_MAX, FP8_MAX).to(FP8).contiguous()
    w16 = (torch.randn(rows, HEADS, generator=gen, device=device) * (HEADS * DIM) ** -0.5).float().contiguous()
    q = torch.zeros(rows, 1, TILE_HEADS, DIM, dtype=FP8, device=device)
    q[:, 0, :HEADS] = q16
    weights = torch.zeros(rows, TILE_HEADS, dtype=torch.float32, device=device)
    weights[:, :HEADS] = w16
    total = sum(p["pages"])
    if total > pool:
        raise ValueError(f"shape needs {total} pages, pool has {pool}")
    perm = torch.randperm(pool, generator=gen, device=device)[:total].to(torch.int32)
    values = torch.zeros(pool, KB_, DIM, dtype=FP8, device=device)
    scales = torch.zeros(pool, KB_, dtype=torch.float32, device=device)
    if total:
        k = torch.randn(total * KB_, DIM, generator=gen, device=device)
        scale = (k.abs().amax(dim=1).clamp_min(1e-4) / FP8_MAX).float()
        quant = (k / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
        values[perm] = quant.view(total, KB_, DIM)
        scales[perm] = scale.view(total, KB_)
    table = torch.zeros(p["requests"], p["table"], dtype=torch.int32, device=device)
    used = 0
    for b, need in enumerate(p["pages"]):
        table[b, :need] = perm[used:used + need]
        used += need
    row_table = table.repeat_interleave(torch.tensor(p["counts"], dtype=torch.int64, device=device), dim=0)
    visible = torch.tensor(p["ctx"], dtype=torch.int32, device=device)
    return {"q": q, "q16": q16, "weights": weights, "weights16": w16,
            "kv_cache": _normal_cache(pool, values, scales, device),
            "kv_cache_pre": _preshuffled_cache(pool, values, scales, device),
            "kv_values": values, "kv_scales": scales, "context_lens": visible.clamp_min(1).contiguous(),
            "visible": visible, "page_table": row_table}


def _fp32_reference(fn):
    """Run the reference math in fp32 (RULES D11): `REF` is the dtype every task-layer float computation names.
    The bound and check math reads `REF` after the reference returns, when it is the module default (fp64)."""
    def wrapped(inputs, shape):
        global REF
        saved, REF = REF, torch.float32
        try:
            return fn(inputs, shape)
        finally:
            REF = saved
    return wrapped


@_fp32_reference
def reference(inputs, shape):
    """fp32 logits on the exact fp8 codes and scales, -inf at and past each row's visible count (the caller's view of
    the columns it does not read)."""
    p = problem(shape)
    rows, width = p["rows"], p["width"]
    ref = torch.full((rows, width), float("-inf"), dtype=REF, device=inputs["q"].device)
    values, scales = inputs["kv_values"], inputs["kv_scales"]
    visible = inputs["visible"].long()
    table = inputs["page_table"].long()
    for b, m in enumerate(p["counts"]):
        first = p["firsts"][b]
        end = int(visible[first:first + m].max()) if m else 0
        if end:
            pages = table[first, : -(-end // KB)]
            keys = values[pages.long()].reshape(-1, DIM)[:end].to(REF)
            keys = keys * scales[pages.long()].reshape(-1)[:end].to(REF)[:, None]
        for r0 in range(first, first + m, CHUNK_ROWS):
            r1 = min(first + m, r0 + CHUNK_ROWS)
            q = inputs["q16"][r0:r1].to(REF)
            w = inputs["weights16"][r0:r1].to(REF)
            for k0 in range(0, end, CHUNK_KEYS):
                k1 = min(end, k0 + CHUNK_KEYS)
                score = torch.einsum("mhd,kd->mhk", q, keys[k0:k1]).relu_()
                block = torch.einsum("mhk,mh->mk", score, w)
                cols = torch.arange(k0, k1, device=ref.device)
                block = block.masked_fill(cols[None, :] >= visible[r0:r1, None], float("-inf"))
                ref[r0:r1, k0:k1] = block
    return {"logits": ref}


def check(name, got, ref, tolerance, inputs, shape):
    """Per element `|out - ref| <= t F_r G_j`: F_r = sum_h |w[r, h]| |q[r, h]| and G_j = scale_j |k_j| (Euclidean
    norms), which bound every head's term of the logit (Cauchy-Schwarz); `t` in task.json. The bound is separable, so
    it is applied in row blocks and the comparison never materializes a [rows, width] fp64 bound."""
    p = problem(shape)
    rows, width = p["rows"], p["width"]
    F = (inputs["weights16"].to(torch.float64).abs()
         * inputs["q16"].to(torch.float64).norm(dim=-1)).sum(dim=1)
    G_all = (inputs["kv_values"].to(torch.float32).norm(dim=-1) * inputs["kv_scales"].to(torch.float32))
    G_all = G_all.to(torch.float64)
    table = inputs["page_table"].long()
    cols = torch.arange(width, device=got.device)
    bad, first, worst = 0, None, 0.0
    for r0 in range(0, rows, CHUNK_ROWS):
        r1 = min(rows, r0 + CHUNK_ROWS)
        # each row block's difference is cast here: no whole-output fp64 copy
        diff = (got[r0:r1].to(torch.float64) - ref[r0:r1].to(torch.float64)).abs()
        diff = diff.masked_fill(~torch.isfinite(ref[r0:r1]), 0.0)
        G = G_all[table[r0:r1]].reshape(r1 - r0, -1)[:, :width]
        limit = float(tolerance) * F[r0:r1, None] * G
        over = diff > limit
        over &= cols[None, :] < inputs["visible"][r0:r1, None].long()
        count = int(over.sum())
        if count:
            ri = int(over.any(dim=1).nonzero()[0])
            if first is None:
                first = (r0 + ri, int(over[ri].nonzero()[0]))
            bad += count
        ratio = diff[r0:r1] / limit.clamp_min(torch.finfo(torch.float64).tiny)
        worst = max(worst, float(ratio.max()))
    if bad:
        return {"ok": False, "reason": f"{bad} of {rows * width} elements outside the bound; first at row "
                                        f"{first[0]}, column {first[1]}", "worst": worst}
    return {"ok": True, "reason": "", "worst": worst}


#: The caller reads only [0, visible[r]) of a row: what the kernel leaves past it is not the kernel's to write.
DECODED_OUTPUTS = ("logits",)


def decode(name, stored, index, outputs, inputs, shape):
    """The logits as the caller reads them: -inf at and past each row's visible count, whole or at sampled flat
    positions."""
    p = problem(shape)
    device = inputs["q"].device
    values = stored.to(device)
    visible = inputs["visible"].long()
    if index is None:
        cols = torch.arange(p["width"], device=device)
        return values.view(p["rows"], p["width"]).masked_fill(cols[None, :] >= visible[:, None], float("-inf")), None
    flat = index.to(device).long()
    row, col = flat // p["width"], flat % p["width"]
    return values.masked_fill(col >= visible[row], float("-inf")), index


def flydsl_split_kv(rows, width, wg_per_cu, cu_count):
    """aiter.paged_mqa_logits.flydsl_split_kv: bounded by the logits' width, not the live lengths."""
    pages = -(-width // KB)
    return max(1, min(pages, -(-(cu_count * wg_per_cu) // rows)))


def prepare(shape, inputs, outputs, launch=None):
    """The stock entry and its launch: SplitKV from `flydsl_split_kv` at aiter's default three workgroups a CU. The
    query padding and cache preshuffle are in `make_inputs`, so a call runs only the starter kernel."""
    from kernels.aiter.kernels.mqa_logits import fp8_paged_mqa_logits_gfx950 as mod

    p = problem(shape)
    split = flydsl_split_kv(p["rows"], p["width"], WG_PER_CU, mod.device_cu_count(torch.cuda.current_device()))
    return {"entry": mod.flydsl_fp8_paged_mqa_logits, "split": int(split)}


def run(prepared, inputs, outputs, shape):
    p = problem(shape)
    prepared["entry"](inputs["q"], inputs["kv_cache_pre"], inputs["weights"], outputs["logits"],
                      inputs["context_lens"][:, None].contiguous(), inputs["page_table"], p["width"],
                      Preshuffle=True, KVBlockSize=KB, SplitKV=prepared["split"])


if triton is not None:
    @triton.jit
    def _vllm_fp8_paged_mqa_logits_decode_kernel(
        q_ptr, kv_val_ptr, kv_scale_ptr, weights_ptr, ctx_lens_ptr, block_tables_ptr, logits_ptr,
        stride_q_b, stride_q_n, stride_q_h, stride_w_row, stride_kvblk_fp8, stride_kvblk_f32,
        scale_region_off, stride_bt_b, stride_logits_row, max_blocks, max_model_len,
        NUM_HEADS: tl.constexpr, HEAD_SIZE: tl.constexpr, BLOCK_SIZE: tl.constexpr, BLOCK_KV: tl.constexpr,
        N_SPLITS: tl.constexpr, NEXT_N: tl.constexpr, CTX_PER_ROW: tl.constexpr,
    ):
        """vLLM commit c2cc003c5's `_fp8_paged_mqa_logits_decode_kernel`, byte-for-byte except its indent."""
        tl.static_assert(HEAD_SIZE % 4 == 0)
        row = tl.program_id(0)
        split = tl.program_id(1)
        b = row // NEXT_N
        n = row % NEXT_N
        if CTX_PER_ROW:
            seq_len = tl.load(ctx_lens_ptr + row)
        else:
            seq_len = tl.load(ctx_lens_ptr + b) - NEXT_N + n + 1
        seq_len = tl.minimum(tl.maximum(seq_len, 0), max_model_len)
        h = tl.arange(0, NUM_HEADS)
        d = tl.arange(0, HEAD_SIZE)
        q = tl.load(q_ptr + b * stride_q_b + n * stride_q_n + h[:, None] * stride_q_h + d[None, :])
        w = tl.load(weights_ptr + row * stride_w_row + h).to(tl.float32)
        kv_col = tl.arange(0, BLOCK_KV)
        for kv_start in tl.range(split * BLOCK_KV, seq_len, N_SPLITS * BLOCK_KV):
            pos = kv_start + kv_col
            logical_blk = kv_start // BLOCK_SIZE
            blk_ok = logical_blk < max_blocks
            mask_pos = (pos < seq_len) & blk_ok
            page = tl.load(block_tables_ptr + b * stride_bt_b + logical_blk, mask=blk_ok, other=0).to(tl.int64)
            pos_in_blk = pos - logical_blk * BLOCK_SIZE
            val_off = page * stride_kvblk_fp8 + pos_in_blk[:, None] * HEAD_SIZE + d[None, :]
            kv = tl.load(kv_val_ptr + val_off, mask=mask_pos[:, None], other=0.0)
            sc = tl.load(kv_scale_ptr + page * stride_kvblk_f32 + scale_region_off + pos_in_blk,
                         mask=mask_pos, other=0.0)
            s = tl.dot(kv, tl.trans(q))
            s = tl.maximum(s, 0.0)
            s = s * w[None, :]
            s = tl.sum(s, axis=1)
            s = s * sc
            tl.store(logits_ptr + row * stride_logits_row + pos, s, mask=mask_pos)


def _vllm_paged_mqa_logits_into(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len, out_logits):
    """vLLM c2cc003c5's `rocm_fp8_paged_mqa_logits_triton`, writing the task's output buffer instead of a workspace."""
    if triton is None:
        raise RuntimeError("production's Triton kernel needs Triton: run this side in the GPU image")
    batch_size, next_n, num_heads, head_size = q_fp8.shape
    block_size = kv_cache_fp8.shape[1]
    block_kv = 64
    assert block_size % block_kv == 0
    num_blocks = kv_cache_fp8.shape[0]
    kv_flat = kv_cache_fp8.reshape(num_blocks, -1)
    kv_val = kv_flat.view(FP8)
    kv_scale = kv_flat.view(torch.float32)
    cl = context_lens.reshape(-1)
    ctx_per_row = not (next_n > 1 and cl.numel() == batch_size)
    max_blocks = block_tables.shape[1]
    rows = batch_size * next_n
    tiles_cap = (max_model_len + block_kv - 1) // block_kv
    cu = torch.cuda.get_device_properties(0).multi_processor_count
    n_splits = max(1, min(max(1, int(cu)), tiles_cap, 1024 // rows))
    _vllm_fp8_paged_mqa_logits_decode_kernel[(rows, n_splits)](
        q_fp8, kv_val, kv_scale, weights, cl, block_tables, out_logits,
        q_fp8.stride(0), q_fp8.stride(1), q_fp8.stride(2), weights.stride(0), kv_val.stride(0),
        kv_scale.stride(0), (block_size * head_size) // 4, block_tables.stride(0), out_logits.stride(0),
        max_blocks, max_model_len,
        NUM_HEADS=num_heads, HEAD_SIZE=head_size, BLOCK_SIZE=block_size, BLOCK_KV=block_kv, N_SPLITS=n_splits,
        NEXT_N=next_n, CTX_PER_ROW=ctx_per_row, num_warps=4, num_stages=2,
    )


def external_vllm_triton_paged_mqa_logits(shape, inputs, outputs):
    """Production: vLLM c2cc003c5's Triton paged MQA-logits kernel, as `FlashCompressedIndexer.forward` dispatches it
    on gfx950 with a NORMAL 64-key cache. The per-call stage views the task's padded query/weights as Hy4's 16 heads
    and keeps the NORMAL cache; it runs outside the timed window, as the engine's cache writer does."""
    p = problem(shape)

    def stage(staged):
        return {"q": staged["q16"][:, None].contiguous(), "kv_cache": staged["kv_cache"],
                "weights": staged["weights16"].contiguous(), "context_lens": staged["context_lens"],
                "page_table": staged["page_table"]}

    def call(ready, outs):
        _vllm_paged_mqa_logits_into(ready["q"], ready["kv_cache"], ready["weights"], ready["context_lens"],
                                    ready["page_table"], p["width"], outs["logits"])
        return outs["logits"]

    return stage, call
