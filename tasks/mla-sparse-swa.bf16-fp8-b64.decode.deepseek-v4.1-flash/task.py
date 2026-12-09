"""FlyDSL bench task: sparse MLA over a sliding window plus top-k compressed keys (DeepSeek-V4.1), bf16 query, 584-byte
fp8 records with one E8M0 exponent per 64 dims, attention sink, inverse-RoPE epilogue, bf16 or MXFP8 output.

Stock: `kernels/attention/mla_sparse_swa.py::mla_sparse_swa`, which the stock patch adds (no FlyDSL kernel serves this
record: aiter's and SGLang's are Gluon / HIP). The served case is DeepSeek-V4.1-Flash on MI355X outside the
monokernels: every attention layer reads, per query row, its 128-token window from the SWA cache and (compressed
layers) the 512 compressed entries its indexer picked from the compressed cache, one online softmax over both plus a
per-head sink; SGLang (pa_decode_sparse + gfx_sparse_split_reduce, bf16 out) and vLLM (sparse_mla_fwd, MXFP8 out).

Trusted task layer: inputs, the fp32 reference, the PyTorch eager baseline, the adapter and production's kernels as
external baselines. Shape keys: `N` query rows, `H` heads, `R` rows per request (decode: the verify width), `O`
tokens of the request before the chunk (prefill), `W` window entries per row (128), `K` the segments (2 window and
compressed; 1 a window-only layer), `E` compressed entries per row (512), `X` the layer's compression ratio (1 or 2: one compressed entry per X tokens), `A`
and `B` the window and compressed caches' page rows, `S` and `U` their page counts, `F` the output (1 bf16, 2 MXFP8),
`C` the deployment (1 SGLang, 2 vLLM).
"""

import math

import torch

#: The dtype the task layer's float draws and reference math name (D11: fp32).
REF = torch.float32

HEAD_DIM, NOPE, ROPE, DATA, RECORD, GROUP = 512, 448, 64, 576, 584, 64
#: softmax scale: 512 ** -0.5, as both engines pass it.
SCALE = 0.04419417382415922
MAX_POS = 1 << 20
ROPE_THETA = 10000.0
#: A request's rows pick their compressed entries out of 1.25x as many candidates.
SPREAD = 1.25
#: Rows that share one draw of compressed-entry scores (prefill).
BLOCK = 64
ROW_NOISE = 0.3


def page_bytes(rows):
    return -(-rows * RECORD // DATA) * DATA


def _heads(h):
    """Heads a rank holds: 4, 8, 12 or 16, or a multiple of 16 (a drawn count rounds down to one; served ones are)."""
    return max(4, h // 4 * 4) if h <= 16 else h // 16 * 16


def _pow2(rows):
    """Records a page holds: a power of two (a drawn count rounds down to one; served ones are)."""
    return 1 << max(0, int(rows).bit_length() - 1)


def problem(shape):
    N, H = int(shape["N"]), _heads(int(shape["H"]))
    R = max(1, int(shape.get("R", 1)))
    return {"rows": N, "heads": H, "per_req": R, "requests": -(-N // R), "prefix": int(shape.get("O", 0)),
            "window": int(shape.get("W", 128)),
            "extra": int(shape.get("E", 512)) if int(shape.get("K", 2)) == 2 else 0, "ratio": max(1, int(shape.get("X", 1))),
            "rows_main": _pow2(shape.get("A", 256)), "rows_extra": _pow2(shape.get("B", 256)),
            "pages_main": int(shape["S"]), "pages_extra": int(shape.get("U", 1)), "mxfp8": int(shape.get("F", 1)) == 2,
            "config": int(shape.get("C", 1))}


def output_specs(shape):
    p = problem(shape)
    if p["mxfp8"]:
        return {"out": ((p["rows"], p["heads"] * HEAD_DIM), torch.float8_e4m3fn),
                "out_scale": ((p["rows"], p["heads"] * HEAD_DIM // 32), torch.uint8)}
    return {"out": ((p["rows"], p["heads"], HEAD_DIM), torch.bfloat16)}


def _pool(pages, rows, gen, device):
    """`pages` pages of `rows` records as production allocates them ([pages, page bytes] uint8, arbitrary bytes)."""
    return torch.randint(0, 256, (pages, page_bytes(rows)), dtype=torch.uint8, generator=gen, device=device)


def page_view(pool, rows):
    """The [pages, rows, 584] handle both engines pass (stride(0) the page's bytes)."""
    return pool[:, :rows * RECORD].view(pool.shape[0], rows, RECORD)


def _write(pool, rows, slots, keys):
    """Store `keys` [n, 512] (f32) as records at token slots `slots` the way the cache writers do: per 64 NoPE dims
    one E8M0 exponent b = clamp(ceil(log2(amax / 448)) + 127, 0, 254) and e4m3 payloads x 2^(127 - b); the rope dims
    as bf16."""
    n = slots.numel()
    if not n:
        return
    nope = keys[:, :NOPE].view(n, NOPE // GROUP, GROUP)
    amax = nope.abs().amax(-1).clamp_min(1e-30)
    bits = (torch.ceil(torch.log2(amax / 448.0)) + 127).clamp(0, 254)
    payload = (nope * torch.pow(2.0, 127 - bits)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    data = torch.cat([payload.view(n, NOPE).view(torch.uint8),
                      keys[:, NOPE:].to(torch.bfloat16).contiguous().view(torch.uint8)], dim=1)       # [n, 576]
    trailer = torch.zeros(n, 8, dtype=torch.uint8, device=keys.device)
    trailer[:, :NOPE // GROUP] = bits.to(torch.uint8)
    page, sip = slots // rows, slots % rows
    base = page * pool.shape[1]
    flat = pool.view(-1)
    flat[(base + sip * DATA)[:, None] + torch.arange(DATA, device=keys.device)] = data
    flat[(base + rows * DATA + sip * 8)[:, None] + torch.arange(8, device=keys.device)] = trailer


def decode_records(view, slots, dtype=None):
    dtype = REF if dtype is None else dtype
    """The [..., 512] keys stored at token slots `slots` (any shape; -1 gives zeros) of a [pages, rows, 584] page
    view."""
    shape = slots.shape
    rows, stride = view.shape[1], view.stride(0)
    flat = torch.as_strided(view, (view.shape[0] * stride,), (1,), view.storage_offset())
    s = slots.reshape(-1).long().clamp(min=0)
    page, sip = s // rows, s % rows
    base = page * stride
    data = flat[(base + sip * DATA)[:, None] + torch.arange(DATA, device=view.device)]
    trailer = flat[(base + rows * DATA + sip * 8)[:, None] + torch.arange(NOPE // GROUP, device=view.device)]
    nope = data[:, :NOPE].contiguous().view(torch.float8_e4m3fn).to(dtype).view(-1, NOPE // GROUP, GROUP)
    nope = nope * torch.pow(2.0, trailer.to(dtype) - 127)[..., None]
    rope = data[:, NOPE:].contiguous().view(torch.bfloat16).to(dtype)
    keys = torch.cat([nope.view(-1, NOPE), rope], dim=1)
    return keys.masked_fill((slots.reshape(-1) < 0)[:, None], 0).view(*shape, HEAD_DIM)


def cos_sin_table(device):
    """[MAX_POS, 64] f32: the cos of the 32 rope pairs, then their sin (vLLM's layout; SGLang's interleaves them)."""
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, ROPE // 2, dtype=REF, device=device) * 2 / ROPE))
    ang = torch.outer(torch.arange(MAX_POS, dtype=REF, device=device), inv)
    return torch.cat([ang.cos(), ang.sin()], dim=1).to(torch.float32)


#: GLM-5.3's served request contexts (p10 / p50 / p90 tokens), borrowed: our DeepSeek-V4.1 capture's own traffic is
#: short-prompt (p50 1.5K); the vLLM AgentX replay's is long (p50 141K).
CONTEXT_P10, CONTEXT_P50, CONTEXT_P90 = 29800, 106960, 206600
Z90 = 1.2815515655446004


def context_lengths(count, generator, device):
    z = torch.randn(count, generator=generator, device=device, dtype=REF)
    low = math.log(CONTEXT_P50 / CONTEXT_P10) / Z90
    high = math.log(CONTEXT_P90 / CONTEXT_P50) / Z90
    return torch.exp(math.log(CONTEXT_P50) + z * torch.where(z < 0, low, high)).round().long()


def _queries(N, H, gen, device):
    return torch.randn(N, H, HEAD_DIM, generator=gen, device=device)


def _keys(n, gen, device):
    return torch.randn(n, HEAD_DIM, generator=gen, device=device)


def _scatter_pages(count, pages, gen, device):
    """`count` distinct pages out of 1 .. pages - 1 (page 0 is the pool's padding page)."""
    if count > pages - 1:
        raise ValueError("the pool is too small for the shape's requests")
    return 1 + torch.randperm(pages - 1, generator=gen, device=device)[:count]


def _common(p, gen, device):
    """Pools, sink, rope table."""
    main = _pool(p["pages_main"], p["rows_main"], gen, device)
    extra = _pool(p["pages_extra"], p["rows_extra"], gen, device) if p["extra"] else None
    sink = torch.randn(p["heads"], generator=gen, device=device) * 2
    return main, extra, sink, cos_sin_table(device)


def _attention(inputs, shape, dtype, chunk=16):
    """out [N, H, 512]: softmax over both segments' listed keys and the sink, then the inverse GPT-J rotation of the
    last 64 dims at the row's position."""
    p = problem(shape)
    q, sink, cs, positions = inputs["q"], inputs["sink"], inputs["cos_sin"], inputs["positions"]
    N, H = p["rows"], p["heads"]
    out = torch.empty((N, H, HEAD_DIM), dtype=dtype, device=q.device)
    for first in range(0, N, chunk):
        last = min(N, first + chunk)
        ind = [inputs["main_indices"][first:last]]
        keys = [decode_records(inputs["main_kv"], ind[0], dtype)]
        if p["extra"]:
            ind.append(inputs["extra_indices"][first:last])
            keys.append(decode_records(inputs["extra_kv"], ind[1], dtype))
        ind, keys = torch.cat(ind, 1), torch.cat(keys, 1)                                  # [c, K], [c, K, 512]
        valid = ind >= 0
        logits = torch.einsum("chd,ckd->chk", q[first:last].to(dtype), keys) * SCALE
        logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
        s = sink.to(dtype)[None, :, None].expand(last - first, H, 1)
        prob = torch.softmax(torch.cat([logits, s], -1), -1)[..., :-1]
        o = torch.einsum("chk,ckd->chd", prob, keys)
        c = cs[positions[first:last]].to(dtype)
        cos, sin = c[:, None, :ROPE // 2], c[:, None, ROPE // 2:]
        ev, od = o[..., NOPE::2].clone(), o[..., NOPE + 1::2].clone()
        o[..., NOPE::2] = ev * cos + od * sin
        o[..., NOPE + 1::2] = od * cos - ev * sin
        out[first:last] = o
    return out


def reference(inputs, shape):
    out = _attention(inputs, shape, torch.float32)
    p = problem(shape)
    return {"out": out.view(p["rows"], -1) if p["mxfp8"] else out}


DECODED_OUTPUTS = ("out",)
WHOLE_OUTPUTS = ("out_scale",)


def decode(name, stored, index, outputs, inputs, shape):
    """An MXFP8 output's values: each e4m3 code times 2^(b - 127), b its 32-value block's `out_scale` byte; whole
    (`index` None) or at the sampled flat positions. A bf16 output is its values."""
    p = problem(shape)
    if not p["mxfp8"]:
        return stored, index
    scales = outputs.get("out_scale")
    if scales is None or isinstance(scales, dict):
        raise ValueError("the scales are missing or were sampled")
    scales = scales.to(stored.device).view(torch.uint8).to(REF).view(-1)
    values = stored.view(torch.float8_e4m3fn).to(REF).view(-1)
    if index is None:
        return (values * torch.pow(2.0, scales.repeat_interleave(32) - 127)).view(p["rows"], -1), None
    index = index.to(stored.device)
    return values * torch.pow(2.0, scales[index // 32] - 127), index


def torch_eager(inputs, outputs, shape):
    p = problem(shape)
    out = _attention(inputs, shape, torch.float32)
    if not p["mxfp8"]:
        outputs["out"].copy_(out)
        return
    blocks = out.view(p["rows"], p["heads"] * HEAD_DIM // 32, 32)
    bits = (torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-30) / 448.0)) + 127).clamp(0, 254)
    outputs["out_scale"].copy_(bits.to(torch.uint8))
    outputs["out"].copy_((blocks * torch.pow(2.0, 127 - bits)[..., None]).clamp(-448, 448).view(p["rows"], -1)
                         .to(torch.float8_e4m3fn))


def prepare(shape, inputs, outputs, launch=None):
    from kernels.attention.mla_sparse_swa import compile_mla_sparse_swa

    return compile_mla_sparse_swa()


def run(prepared, inputs, outputs, shape):
    p = problem(shape)
    prepared(outputs["out"], inputs["q"], inputs["main_kv"], inputs["main_indices"], inputs.get("extra_kv"),
             inputs.get("extra_indices"), inputs["sink"], SCALE, inputs["cos_sin"], inputs["positions"],
             outputs["out_scale"] if p["mxfp8"] else None)


def post_call(prepared, inputs, outputs, shape):
    """An external side whose production call leaves its output elsewhere copies it in here, outside the timed
    window (the evaluator runs this hook after every call and after every batched window)."""
    take = getattr(prepared, "take", None)
    if take is not None:
        for name, value in take(outputs).items():
            outputs[name].copy_(value)


class _Held:
    def __init__(self, call, view):
        self.call, self.view, self.results = call, view, []

    def __call__(self, inputs, outputs):
        result = self.call(inputs, outputs)
        for i, (held, _) in enumerate(self.results):  # a repeated call on the same outputs replaces its result
            if held is outputs:
                self.results[i] = (outputs, result)
                return
        self.results.append((outputs, result))

    def take(self, outputs):
        return self.view(self._pop(outputs))

    def _pop(self, outputs):
        """The result of the call that was given `outputs` (matched by identity: a freed dict's id can be reused)."""
        i = next(i for i, (held, _) in enumerate(self.results) if held is outputs)
        return self.results.pop(i)[1]


def make_inputs(shape, seed, device):
    """Pools of arbitrary bytes in production's page layout (page 0 is padding). Each of the N / R requests holds a
    context drawn from the served contexts (at least W + R tokens): its last W + R - 1 tokens on window-cache pages
    scattered over the window pool, its compressed entries (one per X tokens) on compressed-cache pages scattered over
    the compressed pool. Row i of a request (position ctx - R + i) lists its W window tokens in position order and E
    compressed entries picked out of one shared set of SPREAD x E candidates, in random order; only listed records
    hold drawn keys, written the way the cache writers write them. q and the keys are drawn standard normal. Positions
    index a [2^20, 64] cos | sin table; sinks are normal with deviation 2."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    N, H, R, B, W, E, X = (p[k] for k in ("rows", "heads", "per_req", "requests", "window", "extra", "ratio"))
    A, Bx = p["rows_main"], p["rows_extra"]
    main, extra, sink, cs = _common(p, gen, device)
    cand = max(E, int(math.ceil(SPREAD * E)))
    ctx = context_lengths(B, gen, device).clamp(min=max(W + R, X * cand + R))
    span = W + R - 1
    per_req = -(-span // A) + 1
    pages_m = _scatter_pages(B * per_req, p["pages_main"], gen, device).view(B, per_req)
    q = _queries(N, H, gen, device)
    main_ind = torch.full((N, W), -1, dtype=torch.int32, device=device)
    extra_ind = torch.full((N, E), -1, dtype=torch.int32, device=device) if E else None
    positions = torch.empty(N, dtype=torch.int64, device=device)
    window_slots, window_keys, extra_slots, extra_keys = [], [], [], []
    if E:
        comp = (ctx // X).tolist()
        free_e = _scatter_pages(p["pages_extra"] - 1, p["pages_extra"], gen, device)
    first_e = 0
    for b in range(B):
        L = int(ctx[b])
        lo = L - span                                    # the first token any row's window reaches
        tok = torch.arange(lo, L, device=device)
        slot = (pages_m[b][(tok // A) - lo // A] * A + tok % A).to(torch.int32)
        window_slots.append(slot)
        window_keys.append(_keys(span, gen, device))
        rows = range(b * R, min(N, (b + 1) * R))
        for i, t in enumerate(rows):
            pos = L - R + i
            positions[t] = pos
            main_ind[t] = slot[pos - W + 1 - lo:pos + 1 - lo]
        if E:
            c = comp[b]
            picks = torch.randperm(c, generator=gen, device=device)[:cand]
            # the request's compressed pages the candidates sit on, each on its own pool page
            logical, which = (picks // Bx).unique(return_inverse=True)
            if first_e + logical.numel() > free_e.numel():  # a drawn shape whose compressed pool cannot hold its
                grow = first_e + logical.numel() - free_e.numel()  # requests: the pool grows by the pages it lacks
                base = extra.shape[0]
                extra = torch.cat([extra, _pool(grow, Bx, gen, device)])
                free_e = torch.cat([free_e, torch.arange(base, base + grow, device=device)])
            table = free_e[first_e:first_e + logical.numel()]
            first_e += logical.numel()
            eslot = (table[which] * Bx + picks % Bx).to(torch.int32)
            keys = _keys(cand, gen, device)
            extra_slots.append(eslot)
            extra_keys.append(keys)
            for t in rows:
                extra_ind[t] = eslot[torch.randperm(cand, generator=gen, device=device)[:E]]
    _write(main, A, torch.cat(window_slots).long(), torch.cat(window_keys))
    inputs = {"q": q.to(torch.bfloat16), "main_kv": page_view(main, A), "main_indices": main_ind, "sink": sink,
              "cos_sin": cs, "positions": positions}
    if E:
        _write(extra, Bx, torch.cat(extra_slots).long(), torch.cat(extra_keys))
        inputs.update(extra_kv=page_view(extra, Bx), extra_indices=extra_ind)
    return inputs


def external_sglang_pa_decode_sparse(shape, inputs, outputs):
    """SGLang's DeepSeek-V4.1 sparse attention outside the monokernel (hip_flash_mla.py aiter_sparse_decode_fwd at
    sglang v0.5.23 / v0.5.22; aiter 285579b6): `pa_decode_sparse(q, cache [pages, 256, 584], idx, indptr
    = arange * W, attn_sink, 512**-0.5, skip_reduce=True, extra_cache, extra_indices, extra_indptr = arange * E,
    kv_splits=1 when N >= 1024)` and, on split partials, `gfx_sparse_split_reduce(part_acc, part_m, part_l,
    attn_sink, bf16, inv_rope=(freqs [2^20, 64] interleaved cos, sin, positions))` (a single-split output gets
    SGLang's torch inverse rope). The uniform indptrs and the interleaved table are built outside the timed window,
    as production builds them per step / once."""
    from aiter.ops.triton.attention.pa_decode_sparse import pa_decode_sparse
    from sglang.kernels.ops.attention.sparse_decode_reduce_hip import gfx_sparse_split_reduce

    p = problem(shape)
    N, W, E = p["rows"], p["window"], p["extra"]

    def stage(inputs):
        dev = inputs["q"].device
        cs = inputs["cos_sin"]
        freqs = torch.stack((cs[:, :ROPE // 2], cs[:, ROPE // 2:]), dim=-1).reshape(cs.shape[0], ROPE).contiguous()
        staged = {**inputs, "idx": inputs["main_indices"].reshape(-1), "freqs": freqs,
                  "indptr": torch.arange(N + 1, dtype=torch.int32, device=dev) * W}
        if E:
            staged.update(extra_idx=inputs["extra_indices"].reshape(-1),
                          extra_indptr=torch.arange(N + 1, dtype=torch.int32, device=dev) * E)
        return staged

    def call(staged, outputs):
        kw = {}
        if E:
            kw = dict(extra_cache=staged["extra_kv"], extra_indices=staged["extra_idx"],
                      extra_indptr=staged["extra_indptr"])
        if N >= 1024:
            kw["kv_splits"] = 1
        out = pa_decode_sparse(staged["q"], staged["main_kv"], staged["idx"], staged["indptr"], staged["sink"], SCALE,
                               skip_reduce=True, **kw)
        if isinstance(out, tuple):
            return gfx_sparse_split_reduce(*out, staged["sink"], torch.bfloat16,
                                           inv_rope=(staged["freqs"], staged["positions"]))
        # hip_flash_mla.py's single-split path: SGLang's inverse rope on the bf16 rows
        x = out.view(N, p["heads"], HEAD_DIM)
        c = staged["freqs"][staged["positions"]].view(N, 1, ROPE // 2, 2)
        ev, od = x[..., NOPE::2].float(), x[..., NOPE + 1::2].float()
        rot = torch.stack((ev * c[..., 0] + od * c[..., 1], od * c[..., 0] - ev * c[..., 1]), dim=-1)
        x[..., NOPE:] = rot.view(N, p["heads"], ROPE).to(x.dtype)
        return x

    return stage, _Held(call, lambda out: {"out": out.view(N, p["heads"], HEAD_DIM)})


def external_vllm_sparse_mla_fwd(shape, inputs, outputs):
    """vLLM's DeepSeek-V4.1 sparse attention (models/deepseek_v41/amd/rocm.py -> rocm_aiter_ops.triton_sparse_mla_fwd
    at vLLM 8a136163): `sparse_mla_fwd(q, kv [pages, 32, 584], indptr = arange * W, indices, 512**-0.5, kv_scale=None,
    kv_lora_rank=512, qk_rope_head_dim=64, kv_splits=None, skip_reduce=False, has_invalid=True, dot_precision="bf16",
    q_scale=None, out=None, attn_sink, extra_kv, extra_indptr = arange * E, extra_indices, inv_rope_positions,
    inv_rope_cos_sin_cache [2^20, 64] (cos | sin), out_mxfp8=(out, out_scale), return_lse=False)`, writing the MXFP8
    outputs in place. The indptrs are built outside the timed window (vLLM's metadata builder, once per step)."""
    from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

    p = problem(shape)
    N, W, E = p["rows"], p["window"], p["extra"]

    def stage(inputs):
        dev = inputs["q"].device
        staged = {**inputs, "idx": inputs["main_indices"].reshape(-1),
                  "indptr": torch.arange(N + 1, dtype=torch.int32, device=dev) * W}
        if E:
            staged.update(extra_idx=inputs["extra_indices"].reshape(-1),
                          extra_indptr=torch.arange(N + 1, dtype=torch.int32, device=dev) * E)
        return staged

    def call(staged, outputs):
        sparse_mla_fwd(staged["q"], staged["main_kv"], staged["indptr"], staged["idx"], SCALE, kv_scale=None,
                       kv_lora_rank=512, qk_rope_head_dim=64, kv_splits=None, skip_reduce=False, has_invalid=True,
                       dot_precision="bf16", q_scale=None, out=None, attn_sink=staged["sink"],
                       extra_kv=staged.get("extra_kv"), extra_indptr=staged.get("extra_indptr"),
                       extra_indices=staged.get("extra_idx"), inv_rope_positions=staged["positions"],
                       inv_rope_cos_sin_cache=staged["cos_sin"], out_mxfp8=(outputs["out"], outputs["out_scale"]),
                       return_lse=False)

    return stage, call


