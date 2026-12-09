"""FlyDSL bench task: the QSA indexer's weight-free bf16 MQA logits over the paged compressed-key cache (Qwen sparse
attention), aiter's FlyDSL scorer. One task layer for indexer.bf16.decode, .long-ctx and .prefill (their shapes differ).

Stock: aiter `aiter/ops/flydsl/kernels/mqa_logits/qsa_flydsl_layout.py::qsa_paged_mqa_logits_flydsl` (aiter main
7a8a0a37; byte-identical at aiter v0.1.29.post1 = cfd29639, vLLM's pin, and 09497204, SGLang's), under `kernels/aiter/`
(stock patches aiter-flydsl-7a8a0a37 and aiter-flydsl-qsa-logits-7a8a0a37: aiter's file, imports rewritten), called as
aiter's dispatcher `aiter/ops/qsa.py::qsa_paged_mqa_logits` calls it (divisor sqrt(128), row_starts None).

The served case: Qwen4-35B-A3B's QSA indexer on MI355X, TP1: per query row 4 index heads of 128 (bf16), and per
request one compressed key of 128 (bf16) for every 4 tokens, stored in pages of 16 keys (one 64-token KV block)
scattered over the pool. Output: `logits[r, j] = sum_h relu(q[r, h] . k_j) / sqrt(128)` for the row's visible keys
`j < vis[r] = min((pos[r] + 1) // 4, L // 4)`; the caller (top-512) reads only `[0, vis[r])`. vLLM (recipe image
f0b1907a) runs aiter's Triton scorer (MFMA stacked-heads kernel for calls of <= 256 rows, otherwise the MFMA row kernel)
and, for calls of more than 256 rows in a step with prefill rows, this FlyDSL kernel; SGLang (cookbook pin 95fd438)
runs its TileLang scorers (paged decode; packed request-relative prefill).

Shape keys:
- `R` the call's rows, `n` rows a request (4: a verify step; 1: a draft decode step; a prefill chunk's rows); the
  requests are R / n rounded up, the last one holding the rows left over.
- `L` (optional) the requests' token counts after the step; else `Q` = [lo, hi]: request b of B takes the
  lo + (hi - lo) (b + 1/2) / B quantile of the served contexts (`context_quantile`); else (a drawn correctness shape)
  request b takes 4 W (b + 1) / B tokens, and W widens to the widest row. Row j of a request of L tokens and m rows
  sits at position L - m + j; n defaults to 1, or to R (one request) when F is 1.
- `W` the logits' width (the call's columns): vLLM's ceil(longest L / 4), SGLang's graph width 65536 (context length
  262144 / 4) for decode and its longest request's L // 4 for prefill. The page table has ceil(W / 16) columns.
- `F` 1 when the call belongs to a step with prefill rows (vLLM then scores calls of > 256 rows with FlyDSL), `C` the
  deployment (1 SGLang, 2 vLLM), `pool` the cache's pages (default `POOL`), `KB` the pages a KV block holds: a
  request's pages come in runs of KB consecutive pages (vLLM's 1,088-token blocks: 17; SGLang's 64-token pages:
  1). Drawn contexts are scaled down together
  when their pages exceed 95 % of the pool (each request keeping at least its rows).

Trusted task layer: inputs, the fp32 reference, the bound, the adapter (stock) and production's scorers (bars).
"""

import math

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

HEADS, DIM, PAGE, RATIO = 4, 128, 16, 4
DIVISOR = math.sqrt(DIM)
#: keys and rows per fp32 block of the reference
CHUNK_KEYS, CHUNK_ROWS = 1 << 13, 1 << 10
#: Served contexts (p10 / p50 / p90 tokens) borrowed from GLM-5.3's served requests (Qwen4 has no context trace).
CONTEXT_P10, CONTEXT_P50, CONTEXT_P90 = 29800, 106960, 206600
Z90 = 1.2815515655446004
#: The compressed cache's pages of 16 keys (64 tokens) when a shape does not state them: vLLM's KV capacity for
#: Qwen4-35B-A3B on one MI355X, 10,673,422 tokens, in 64-token pages; 652 MiB of keys.
POOL = 166772
#: SGLang's decode MQA skips rows of at most this many visible keys when its fast top-512 takes them whole.
SGLANG_MIN_SCORED = 512
#: vLLM / aiter: calls of more rows than this, in a step with prefill rows, go to the FlyDSL scorer.
FLYDSL_MIN_ROWS = 256


#: The deployment's agentic workload: the AgentX corpus's prompt lengths at these quantiles, used for the
#: Qwen3.8 deployment's contexts (shape key `D` 2), capped at its 262,144-token context.
AGENTX_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90, 0.99)
AGENTX_PROMPT_TOKENS = (32704, 64768, 142016, 310464, 549504, 863488)
CONTEXT_CAP = 262144


def agentx_context(u):
    """The AgentX corpus's prompt length at quantile u (linear between the stated quantiles, clipped to p10..p99),
    capped at the deployment's 262,144-token context."""
    u = min(max(u, AGENTX_QUANTILES[0]), AGENTX_QUANTILES[-1])
    for (u0, v0), (u1, v1) in zip(zip(AGENTX_QUANTILES, AGENTX_PROMPT_TOKENS),
                                  zip(AGENTX_QUANTILES[1:], AGENTX_PROMPT_TOKENS[1:])):
        if u <= u1:
            return min(CONTEXT_CAP, int(round(v0 + (v1 - v0) * (u - u0) / (u1 - u0))))
    return min(CONTEXT_CAP, AGENTX_PROMPT_TOKENS[-1])


def context_quantile(u):
    """The served context (tokens) at quantile u: log-normal through p10 / p50 / p90, each half its own spread."""
    from statistics import NormalDist

    z = NormalDist().inv_cdf(min(max(u, 1e-4), 1 - 1e-4))
    spread = math.log(CONTEXT_P50 / CONTEXT_P10) if z < 0 else math.log(CONTEXT_P90 / CONTEXT_P50)
    return int(round(math.exp(math.log(CONTEXT_P50) + z * spread / Z90)))


def problem(shape):
    rows = max(1, int(shape["R"]))
    n = min(max(1, int(shape.get("n", rows if int(shape.get("F", 0)) else 1))), rows)
    requests = -(-rows // n)
    counts = [n] * (requests - 1) + [rows - n * (requests - 1)]
    if shape.get("L") is not None:
        lens = [int(x) for x in shape["L"]]
        if len(lens) != requests:
            raise ValueError(f"{len(lens)} request lengths for {rows} rows of {n}")
    elif shape.get("Q") is not None:
        lo, hi = (float(x) for x in shape["Q"])
        quantile = agentx_context if int(shape.get("D", 1)) == 2 else context_quantile
        lens = [quantile(lo + (hi - lo) * (b + 0.5) / requests) for b in range(requests)]
    else:
        lens = [int(round(RATIO * int(shape["W"]) * (b + 1) / requests)) for b in range(requests)]
    pool = int(shape.get("pool") or POOL)
    KB = max(1, int(shape.get("KB", 1)))
    lens = [max(x, m) for x, m in zip(lens, counts)]
    pages = sum(-(-(x // RATIO) // PAGE) for x in lens)
    room = 0.95 * pool - requests * KB          # each request's last block may be partial
    if shape.get("L") is None and pages > room:
        lens = [max(m, int(x * max(room, 0) / pages)) for x, m in zip(lens, counts)]
    vis, pos = [], []
    for length, m in zip(lens, counts):
        pos += [length - m + j for j in range(m)]
        vis += [min((length - m + 1 + j) // RATIO, length // RATIO) for j in range(m)]
    width = int(shape.get("W") or -(-max(lens) // RATIO))
    if shape.get("L") is None and shape.get("Q") is None:
        width = max(width, max(vis))
    if width < max(vis):
        raise ValueError(f"W {width} below the widest row's {max(vis)} visible keys")
    table = -(-width // PAGE)
    pages = [-(-(-(-(length // RATIO) // PAGE)) // KB) * KB for length in lens]
    if sum(pages) > pool:
        raise ValueError(f"shape needs {sum(pages)} pages, pool has {pool}")
    return {"R": rows, "n": n, "B": requests, "counts": counts, "L": lens, "pos": pos, "vis": vis, "W": width,
            "table": -(-table // KB) * KB, "pages": pages, "pool": pool // KB * KB, "KB": KB, "F": int(shape.get("F", 0)),
            "C": int(shape.get("C", 2))}


def output_specs(shape):
    """`logits`, and `visible`: each row's visible key count, the boundary the caller's top-k reads up to (exact)."""
    p = problem(shape)
    return {"logits": ((p["R"], p["W"]), torch.float32), "visible": ((p["R"],), torch.int32)}


def make_inputs(shape, seed, device):
    """One GPU MODE-style draw (D11, F2): standard-normal queries and keys in bf16 (the indexer normalizes both before
    the cache). Each request's pages are distinct and scattered over the whole pool (seeded); a request's page-table
    entries past its pages are 0."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    R, pool = p["R"], p["pool"]
    q = torch.randn(R, HEADS, DIM, generator=gen, device=device)
    cache = torch.empty(pool * PAGE, DIM, dtype=torch.bfloat16, device=device)
    for k0 in range(0, pool * PAGE, 1 << 22):
        k1 = min(pool * PAGE, k0 + (1 << 22))
        k = torch.randn(k1 - k0, DIM, generator=gen, device=device)
        cache[k0:k1] = k.to(torch.bfloat16)
    cache = cache.view(pool, PAGE, 1, DIM)
    KB = p["KB"]
    blocks = torch.randperm(pool // KB, generator=gen, device=device)
    perm = (blocks[:, None] * KB + torch.arange(KB, device=device)).reshape(-1).to(torch.int32)
    table = torch.zeros(p["B"], p["table"], dtype=torch.int32, device=device)
    used = 0
    for b, need in enumerate(p["pages"]):
        table[b, :need] = perm[used:used + need]
        used += need
    req = torch.repeat_interleave(torch.arange(p["B"], device=device), torch.tensor(p["counts"], device=device))
    return {"q": q.to(torch.bfloat16).contiguous(), "k_cache": cache, "page_table": table,
            "token_to_request": req.to(torch.int32), "query_positions": torch.tensor(p["pos"], dtype=torch.int32,
                                                                                     device=device),
            "context_lens": torch.tensor(p["L"], dtype=torch.int32, device=device),
            "visible": torch.tensor(p["vis"], dtype=torch.int32, device=device)}


def _request_keys(inputs, p, b):
    """Request b's compressed keys [0, L // 4) as fp32 rows."""
    count = p["L"][b] // RATIO
    pages = inputs["page_table"][b, : -(-count // PAGE)].long()
    return inputs["k_cache"][pages].reshape(-1, DIM)[:count].to(REF)


def _scores(inputs, p, dtype, emit):
    """Every request's rows against its keys [0, L // 4), in blocks: `emit(rows, keys, block)`."""
    first = 0
    for b, m in enumerate(p["counts"]):
        keys = _request_keys(inputs, p, b).to(dtype)
        for r0 in range(first, first + m, CHUNK_ROWS):
            r1 = min(first + m, r0 + CHUNK_ROWS)
            q = inputs["q"][r0:r1].to(dtype)
            for k0 in range(0, keys.shape[0], CHUNK_KEYS):
                k1 = min(keys.shape[0], k0 + CHUNK_KEYS)
                emit(slice(r0, r1), slice(k0, k1), torch.einsum("nhd,kd->nhk", q, keys[k0:k1]).relu_().sum(dim=1)
                     / DIVISOR)
        first += m


def _past_visible(inputs, p):
    cols = torch.arange(p["W"], device=inputs["q"].device)
    return cols[None, :] >= inputs["visible"].long()[:, None]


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
    """fp32 logits on the exact bf16 queries and keys, -inf at and past each row's visible count (the caller's view of
    the columns it does not read)."""
    p = problem(shape)
    ref = torch.full((p["R"], p["W"]), float("-inf"), dtype=REF, device=inputs["q"].device)

    def emit(rows, keys, block):
        ref[rows, keys] = block

    _scores(inputs, p, REF, emit)
    return {"logits": ref.masked_fill_(_past_visible(inputs, p), float("-inf")),
            "visible": inputs["visible"].to(REF)}


def bound(name, ref, tolerance, inputs, shape):
    """Per element `t F_r G_j`: F_r = sum_h |q[r, h]| / sqrt(128), G_j = |k_j| (Euclidean norms), which bound the
    logit's every head term (Cauchy-Schwarz); `t` in task.json. 0 at and past the row's visible count (the reference
    is -inf there, and so is the decoded output)."""
    p = problem(shape)
    if name == "visible":
        return torch.zeros(p["R"], dtype=REF, device=inputs["q"].device)
    F = inputs["q"].to(REF).norm(dim=-1).sum(dim=1) / DIVISOR
    out = torch.zeros(p["R"], p["W"], dtype=REF, device=F.device)
    first = 0
    for b, m in enumerate(p["counts"]):
        G = _request_keys(inputs, p, b).norm(dim=-1)
        out[first:first + m, : G.numel()] = float(tolerance) * F[first:first + m, None] * G[None, :]
        first += m
    return out.masked_fill_(_past_visible(inputs, p), 0.0)


#: The caller reads only [0, vis[r]) of a row: what the kernel leaves past it is not the kernel's to write. The
#: boundary itself is checked exactly through `visible` (aiter's top-k reads it; SGLang's comes from its metadata,
#: which the bar's side copies from the inputs).
DECODED_OUTPUTS = ("logits",)


def decode(name, stored, index, outputs, inputs, shape):
    """The logits as the caller reads them: -inf at and past each row's visible count, whole or at the sampled flat
    positions."""
    p = problem(shape)
    device = inputs["q"].device
    values = stored.to(device)
    vis = inputs["visible"].long()
    if index is None:
        cols = torch.arange(p["W"], device=device)
        return values.view(p["R"], p["W"]).masked_fill(cols[None, :] >= vis[:, None], float("-inf")), None
    flat = index.to(device).long()
    row, col = flat // p["W"], flat % p["W"]
    return values.masked_fill(col >= vis[row], float("-inf")), index


def torch_eager(inputs, outputs, shape):
    logits = outputs["logits"]

    def emit(rows, keys, block):
        logits[rows, keys] = block

    _scores(inputs, problem(shape), torch.float32, emit)


def prepare(shape, inputs, outputs, launch=None):
    """The stock entry's launcher, as aiter's dispatcher launches the scorer: divisor sqrt(128), row_starts None."""
    from kernels.aiter.kernels.mqa_logits import qsa_flydsl_layout as mod

    return mod.compile_qsa_paged_mqa_logits(RATIO, DIVISOR)


def run(prepared, inputs, outputs, shape):
    prepared(inputs["q"], inputs["k_cache"], inputs["page_table"], inputs["token_to_request"],
             inputs["query_positions"], inputs["context_lens"], outputs["logits"], outputs["visible"], None)


def post_call(prepared, inputs, outputs, shape):
    """An external side whose production call returns a new logits tensor leaves it on the callable; it is copied into
    the output here, outside the timed window (SGLang's prefill scorer returns its longest request's L // 4 columns,
    which may be one fewer than W). The candidate writes the output in place."""
    take = getattr(prepared, "take", None)
    if take is not None:
        got, visible = take(outputs)
        outputs["logits"][:, : got.shape[1]].copy_(got[:, : outputs["logits"].shape[1]])
        outputs["visible"].copy_(visible)


class _Held:
    def __init__(self, call):
        self.call, self.results = call, []

    def __call__(self, inputs, outputs):
        result = self.call(inputs, outputs)
        for i, (held, _) in enumerate(self.results):  # a repeated call on the same outputs replaces its result
            if held is outputs:
                self.results[i] = (outputs, result)
                return
        self.results.append((outputs, result))

    def take(self, outputs):
        return self._pop(outputs)

    def _pop(self, outputs):
        """The result of the call that was given `outputs` (matched by identity: a freed dict's id can be reused)."""
        i = next(i for i, (held, _) in enumerate(self.results) if held is outputs)
        return self.results.pop(i)[1]


def external_vllm_aiter_qsa_logits(shape, inputs, outputs):
    """vLLM's Qwen4 scorer (vllm/vllm-openai-rocm:qwen4, f0b1907a: amd-aiter 0.1.29.post1, Triton 3.8.0+git669b31ac,
    FlyDSL 0.5.0): `qsa_select_paged_tokens` -> `aiter.ops.qsa.qsa_paged_mqa_logits(q [R, 4, 128] bf16, k_cache
    [blocks, 4 KB x 4, 1, 128] bf16 (vLLM's 1,088-token blocks: 272 keys), block_table, token_to_req, positions,
    seq_lens, 4, max_columns=W, stacked_decode=True, allow_flydsl=F and R > 256)`, which returns new [R, W] fp32 logits
    and visible counts: the Triton MFMA stacked-heads kernel for <= 256 rows, the Triton MFMA row kernel above, the
    FlyDSL scorer (this task's starting code at FlyDSL 0.5.0 and aiter 0.1.29.post1's launcher) for > 256 rows in a
    step with prefill rows, over `_flydsl_layout`'s view of the cache as 16-key pages (a contiguous cache assumed:
    a strided one is gathered first). The block view and block table are made in staging."""
    from aiter.ops.qsa import qsa_paged_mqa_logits

    p = problem(shape)
    KB = p["KB"]
    flydsl = bool(p["F"]) and p["R"] > FLYDSL_MIN_ROWS

    def stage(inputs):
        cache = inputs["k_cache"][: p["pool"]].reshape(p["pool"] // KB, KB * PAGE, 1, DIM)
        table = (inputs["page_table"][:, ::KB] // KB).contiguous()
        if flydsl:
            pages = -(-p["W"] // PAGE)
            cache = inputs["k_cache"]
            table = (table[:, :, None] * KB + torch.arange(KB, dtype=torch.int32, device=table.device)).flatten(1)
            table = table[:, :pages]
        return {**inputs, "block_cache": cache, "block_table": table}

    def call(staged, outputs):
        return qsa_paged_mqa_logits(staged["q"], staged["block_cache"], staged["block_table"],
                                    staged["token_to_request"], staged["query_positions"], staged["context_lens"],
                                    RATIO, max_columns=p["W"], stacked_decode=True, allow_flydsl=flydsl)

    return stage, _Held(call)


def external_vllm38_triton_qsa_logits(shape, inputs, outputs):
    """vLLM's Qwen3.8-Flash-Next scorer (the Qwen3.8 vLLM TP4 image, vllm/vllm-openai-rocm:nightly
    sha256:47f19fe9: vLLM 0.35.0rc1.dev111+g3d7020db2, Triton 3.8.0+git669b31ac): `QSAIndexer._select` ->
    `amd/ops/qsa.qsa_select_paged_tokens` -> `qsa_mqa_paged(q [R, 4, 128] bf16 (the indexer is replicated: 4 heads at
    every TP), k_cache [blocks, block / 4, 1, 128] bf16 (`QSACompressedKeyCache`, one row per 4-token group of the
    hybrid planner's block: 208 keys at TP4's 832-token block, 400 at TP2's 1,600), page_table (the block table),
    token_to_req, positions, seq_lens, 4, num_columns=W, single_row_decode=(no prefill and one row per request))`,
    which returns new [R, W] fp32 logits and visible counts: Triton `_qsa_mqa_paged_rows_kernel` for a single-row decode
    of <= 128 rows on gfx950, `_qsa_mqa_paged_kernel` otherwise. The block view and block table are made in staging."""
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_mqa_paged

    p = problem(shape)
    KB = p["KB"]
    single_row = not p["F"] and p["n"] == 1

    def stage(inputs):
        cache = inputs["k_cache"][: p["pool"]].reshape(p["pool"] // KB, KB * PAGE, 1, DIM)
        table = (inputs["page_table"][:, ::KB] // KB).contiguous()
        return {**inputs, "block_cache": cache, "block_table": table}

    def call(staged, outputs):
        return qsa_mqa_paged(staged["q"], staged["block_cache"], staged["block_table"], staged["token_to_request"],
                             staged["query_positions"], staged["context_lens"], RATIO, num_columns=p["W"],
                             single_row_decode=single_row)

    return stage, _Held(call)


def _pages8(inputs, p):
    """The cache as 8-key compressed pages (the SGLang cookbook's 32-token pages): each 16-key page of the task is two
    consecutive 8-key pages, so the view is exact; one table row per query row."""
    cache = inputs["k_cache"][: p["pool"]].reshape(p["pool"] * 2, PAGE // 2, 1, DIM)
    t16 = inputs["page_table"].long()
    t8 = torch.stack((2 * t16, 2 * t16 + 1), dim=-1).flatten(1).to(torch.int32)
    return cache, t8[inputs["token_to_request"].long()].contiguous()


def external_sglang_cb_tilelang_qsa_decode(shape, inputs, outputs):
    """The SGLang cookbook's Qwen3.8-Flash-Next decode scorer on MI355X (TP8, image f2e3928c: sglang-qwen-next,
    TileLang 0.1.7.post3; 32-token pages, so 8 compressed keys a page): `QSAIndexer.select_decode_tokens` ->
    `qsa.mqa.qsa_mqa_decode(q [R, 8, 128] bf16 (the 4 index heads zero-padded to 8 by the fused prep; the wrapper pads
    on to 16 on ROCm, a copy inside the call), compressed_cache [pages, 8, 1, 128], page table one row per query row,
    compressed_lengths = vis, max_model_len = W)`, new [R, W] fp32 logits. The 8-key view, the per-row table and the
    padded queries are made in staging. Known deviation: production's 8-key pages are placed independently; here each
    pair of them is one of the task's 16-key pages."""
    from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode

    p = problem(shape)

    def stage(inputs):
        qp = torch.zeros(p["R"], 8, DIM, dtype=torch.bfloat16, device=inputs["q"].device)
        qp[:, :HEADS] = inputs["q"]
        cache, table = _pages8(inputs, p)
        return {**inputs, "qp": qp, "cache8": cache, "table8": table}

    def call(staged, outputs):
        return qsa_mqa_decode(staged["qp"], staged["cache8"], staged["table8"], staged["visible"], p["W"]), staged["visible"]

    return stage, _Held(call)


def external_sglang_cb_tilelang_qsa_prefill(shape, inputs, outputs):
    """The SGLang cookbook's Qwen3.8-Flash-Next prefill scorer on MI355X (TP8, image f2e3928c, TileLang 0.1.7.post3):
    `QSAIndexer.select_prefill_tokens` -> `qsa.mqa.qsa_mqa_prefill(q [R, 4, 128], compressed_keys [N, 1, 128] (the
    batch's keys packed by `get_prefill_mqa_inputs`), row_starts, row_ends)` in calls of at most 2^27 B of logits, new
    [R, N] fp32 logits (TileLang score kernel, divide, TileLang mask kernel). One request a shape (its columns are the
    request's keys); the packed keys and row ranges are made in staging (production gathers them once per layer)."""
    from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_prefill

    p = problem(shape)
    if p["B"] != 1:
        raise ValueError("the cookbook prefill scorer's bar takes one request a shape")

    def stage(inputs):
        count = p["L"][0] // RATIO
        pages = inputs["page_table"][0, : -(-count // PAGE)].long()
        packed = inputs["k_cache"][pages].reshape(-1, 1, DIM)[:count].contiguous()
        starts = torch.zeros(p["R"], dtype=torch.int32, device=packed.device)
        return {**inputs, "packed": packed, "row_starts": starts, "row_ends": starts + inputs["visible"]}

    def call(staged, outputs):
        return qsa_mqa_prefill(staged["q"], staged["packed"], staged["row_starts"], staged["row_ends"]), staged["visible"]

    return stage, _Held(call)


def external_sglang_tilelang_qsa_decode(shape, inputs, outputs):
    """SGLang main's Qwen4 decode scorer, the alternative to the served image's (cookbook pin main 95fd438, TileLang
    2d63708c; its image is unpublished): `QSAIndexer.select_decode_tokens`
    -> `qsa.mqa.qsa_mqa_decode(q [R, 16, 128] bf16 (the 4 index heads zero-padded to 16 by the projection on gfx95),
    k_cache [pages, 16, 1, 128], page_table one row per query row, compressed_lengths = vis, max_model_len = W,
    min_scored_len=512, rows_per_request=n for a verify graph, num_query_heads=4)`, which returns new [R, W] fp32
    logits. With min_scored_len 512 it skips rows of <= 512 visible keys (its fast top-512 takes them whole); a shape
    with such a row calls it with 0, so every row is scored as the task asks. The padded queries and the per-row
    table are made in staging (production makes them before the call)."""
    from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode

    p = problem(shape)
    min_scored = SGLANG_MIN_SCORED if min(p["vis"]) > SGLANG_MIN_SCORED else 0

    def stage(inputs):
        q16 = torch.zeros(p["R"], 16, DIM, dtype=torch.bfloat16, device=inputs["q"].device)
        q16[:, :HEADS] = inputs["q"]
        rows = inputs["page_table"][inputs["token_to_request"].long()].contiguous()
        return {**inputs, "q16": q16, "row_table": rows}

    def call(staged, outputs):
        logits = qsa_mqa_decode(staged["q16"], staged["k_cache"], staged["row_table"], staged["visible"], p["W"],
                                min_scored_len=min_scored, rows_per_request=p["n"], num_query_heads=HEADS)
        return logits, staged["visible"]

    return stage, _Held(call)


def external_sglang_tilelang_qsa_decode_v0(shape, inputs, outputs, heads=8):
    """SGLang's decode scorer as the published images serve it, whose `qsa_mqa_decode` predates `rows_per_request`:
    the Qwen4 image 13d190d0 (sglang 4cbe4cbf, TileLang 0.1.7.post3 a55a8230; queries padded to `heads` 8 by the
    projection, the wrapper pads on to 16 itself, a copy inside the call, and launches with its CTAs-per-row rule) and
    the InferenceX Qwen3.8 image 08e2fbd5 (sglang a8411498, TileLang 0.1.12 2d63708c; `heads` 16 on gfx95, the
    gfx95 launch): `QSAIndexer.select_decode_tokens` -> `qsa.mqa.qsa_mqa_decode(q [R, heads, 128] bf16 (the 4 index
    heads zero-padded), k_cache [pages, 16, 1, 128], page_table one row per query row, compressed_lengths = vis,
    max_model_len = W, min_scored_len=512)`, new [R, W] fp32 logits. min_scored_len as in
    `external_sglang_tilelang_qsa_decode`. The padded queries and the per-row table are made in staging."""
    from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode

    p = problem(shape)
    min_scored = SGLANG_MIN_SCORED if min(p["vis"]) > SGLANG_MIN_SCORED else 0

    def stage(inputs):
        qp = torch.zeros(p["R"], int(heads), DIM, dtype=torch.bfloat16, device=inputs["q"].device)
        qp[:, :HEADS] = inputs["q"]
        rows = inputs["page_table"][inputs["token_to_request"].long()].contiguous()
        return {**inputs, "qp": qp, "row_table": rows}

    def call(staged, outputs):
        logits = qsa_mqa_decode(staged["qp"], staged["k_cache"], staged["row_table"], staged["visible"], p["W"],
                                min_scored_len=min_scored)
        return logits, staged["visible"]

    return stage, _Held(call)


def external_sglang_tilelang_qsa_prefill(shape, inputs, outputs):
    """SGLang's Qwen4 prefill scorer: the published image 13d190d0 (TileLang 0.1.7.post3) and the cookbook pin main
    95fd438 (TileLang 2d63708c) call it the same way, so one callable serves both environments (each runs its own
    mqa.py): `QSAIndexer.select_prefill_tokens`
    -> `qsa.mqa.qsa_mqa_prefill_relative(q [R, 4, 128], compressed_keys [N, 1, 128] (the batch's requests' keys
    packed by `gather_qsa_compressed_keys`), row_starts, row_ends, max_row_keys = longest L // 4)`, which returns new
    [R, max_row_keys] fp32 request-relative logits (column j = the request's key j). The packed keys and row ranges are
    made in staging (production gathers them once per layer before the call)."""
    from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_prefill_relative

    p = problem(shape)
    width = max(p["L"]) // RATIO

    def stage(inputs):
        keys, starts, offset = [], [], 0
        for b in range(p["B"]):
            count = p["L"][b] // RATIO
            pages = inputs["page_table"][b, : -(-count // PAGE)].long()
            keys.append(inputs["k_cache"][pages].reshape(-1, 1, DIM)[:count])
            starts.append(offset)
            offset += count
        packed = torch.cat(keys).contiguous()
        row_starts = torch.tensor(starts, dtype=torch.int32, device=packed.device)[inputs["token_to_request"].long()]
        return {**inputs, "packed": packed, "row_starts": row_starts, "row_ends": row_starts + inputs["visible"]}

    def call(staged, outputs):
        logits = qsa_mqa_prefill_relative(staged["q"], staged["packed"], staged["row_starts"], staged["row_ends"],
                                          width)
        return logits, staged["visible"]

    return stage, _Held(call)
