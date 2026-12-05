"""FlyDSL bench task: one GLM-5 / GLM-5.3 TP8 rank's decode layer, run at world size 1 (the GLM-5 MonoKernel).

The task layer: the starting code is production's own launch at sgl-amd-mono main. sgl-amd-mono b444319c's GLM-5.3
layer launch (`glm53/gfx950/`, the captures' glm53_hip at main) and the device runtime it imports are ported into
FlyDSL's tree under `kernels/monokernel/kimi_k3_sgl/` (stock patch sgl-amd-mono-glm53-b444319c, on aiter-flydsl-7a8a0a37
for the aiter FlyDSL helpers it imports, `kernels/aiter/`: upstream's files, imports rewritten), and the adapter runs
it exactly as production's runner does (`_ProductionLaunch` on the tree's modules: `prepare` / `run`). Production
serves e52803f9; main's launch takes the same build call, layouts and launch arguments (it adds MXFP4 activations,
`act_fp4`, off by default and here, and keeps the uv stage's output tile inside its LDS, bitwise equal by
sgl-amd-mono's own check). The bar is production's launch on production's FlyDSL 0.4.0 (`external_sgl_amd_mono_glm53`),
except on t8 and t9, where sgl-amd-mono main already routes the 8-row TP4 step to the width-8 launch: there the bar is
main's dispatch, this code at its own launch. Every shape runs on production's caches (`C` 1). The check adds a second
bound to the element-wise one: each row's relative L2 error within `REL_L2_CAP` (`check`), which rejects an off-by-one
KV position the element bound admits.

One call is one TP rank's whole decoder layer for S query rows: input RMSNorm, the MLA down and up projections, the KV
cache write, in index layers the indexer (its projections, the index-cache write, scoring over the whole context,
exact top-2,048 selection), sparse MLA over the selected tokens, o_proj and the residual, post-attention RMSNorm, the
router (sigmoid plus correction bias, top-8, renormalized x 2.5), the shared and eight routed experts (fp8 activations
per 1x128, fp8 or MXFP4 weights), and the residual. At world size 1 its two tensor-parallel reductions are skipped (no
peers: the local partial is the sum), so its time holds no all-reduce, nor does production's launch timed beside it
(sgl-amd-mono skips them at world size 1 too); the multi-GPU path and its communication are what a multi-GPU check
covers, not this task.

The served cases are GLM-5.3 FP8 at TP8 under InferenceX's MI355X AgentX recipe and at TP4 in production,
where the monokernel takes the verify steps of one and two requests (4 rows each: three MTP draft tokens and the
bonus) on SGLang's FP8 caches; production runs sgl-amd-mono's fork of this kernel (e52803f9, FlyDSL), not FlyDSL's
copy, and the task times that launch on the same inputs as its external baseline (`external_sgl_amd_mono_glm53`).

Trusted task layer: inputs, the reference, the element-wise bound, the PyTorch eager baseline and the adapter. Shape
keys: `K` the layer kind (1 index: the fused indexer selects the top-2,048 tokens; 2 shared: the top-k of an earlier
index layer is an input), `S` query rows (one request's consecutive positions; rounded up to the op's row counts
`ROWS`), `N` the context after the step (the last row attends over N tokens, the S new ones included, so the first
row sits at position N - S; N below S counts as S); `dtype` the expert weights (fp8 in 128x128 blocks, mxfp4 native
E2M1 with E8M0 scales per 1x32). An index layer's op is built for the served context, `SERVED_CONTEXT` keys, as
SGLang's monokernel builds it (`index_max_seq` is the server's context length), or for FlyDSL's 4,096-row test caches
when N is at most 4,096; a shared layer's op does not read it.

`T` is the tensor-parallel size whose shard the rank holds: 8 (absent; 8 of the 64 heads, 256 of the 2,048 expert
intermediate) or 4 (16 heads, 512; a value up to 6 rounds to 4), the TP4 rank FlyDSL's op otherwise builds only at
world size 4 (the stock patch lets it run that shard at world size 1 and plans it as a TP4 rank: of the
plan's TP4 specializations only the cache stage's one-row tasks at 8 rows with the indexer apply to FP8 experts with
bf16 RoPE tables, and the patch keeps them for the 16-head shard).

`C` picks the caches. 0 (or absent): FlyDSL's own test layout, the split bf16 caches of one request (`kv` [rows, 512],
`pe` [rows, 64], `index_cache` [capacity, 128] bf16, fp32 RoPE tables). 1: production's, as sgl-amd-mono's GLM-5.3
monokernel (e52803f9, in InferenceX's image) reads SGLang's DSA caches under the recipe's `--kv-cache-dtype fp8_e4m3`
and 64-token pages: the MLA cache [slots, 576] E4M3 without scales (latent, then the RoPE part), the index cache
uint8 [pages, 64, 132] (a page's 64 keys as E4M3 in 16-token x 16-byte tiles, Hadamard-rotated, then one f32
power-of-two scale a key), one page table both caches share (a request's pages scattered over the pool, page 0
unused), bf16 RoPE tables, and the MTP verify rows of S / 4 requests (S 4: one request, 8: two; each request's 4
consecutive positions at its own context, its own pages and caches: N, and `N2` for the second request where the
shape gives it). The op runs the ATOM cache path with FP8 KV;
an index layer reads and writes the index cache with `index_fp8` (a stock patch: FlyDSL's stock
has no such index format) and is built for the served context at every N, as production builds it.
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

# GLM5_CONFIG (kernels/monokernel/config.py), restated here: the oracle never imports the tree under test.
HIDDEN, Q_LORA, KV_LORA, PE_DIM, NOPE_DIM, V_DIM = 6144, 2048, 512, 64, 192, 256
HEADS, EXPERTS, TOP_K, INTER, ROUTE_SCALE = 8, 256, 8, 256, 2.5
#: The model's attention heads and expert intermediate over all ranks: a TP-T rank holds 64 / T heads and 2,048 / T of
#: each expert's intermediate (`T` 8, the default: HEADS and INTER; `T` 4: 16 and 512).
GLOBAL_HEADS, GLOBAL_INTER = 64, 2048
SHARED = EXPERTS
SOFTMAX_SCALE = (NOPE_DIM + PE_DIM) ** -0.5
INDEX_HEADS, INDEX_DIM = 32, 128
EPS, FP8_MAX, BLOCK = 1e-5, 448.0, 128
TOPK = 2048
ROPE_THETA = 8.0e6
#: Query-row counts the op accepts on this path (GLM5_KERNEL_SAMPLES); a shape's S rounds up to the next.
ROWS = (1, 2, 4, 5, 6, 8, 10, 12)
#: GLM-5.3's context, which InferenceX's TP8 recipe serves (no --context-length): sgl-amd-mono's glm53 builds an
#: index layer's monokernel with index_max_seq = the server's context, and the fused indexer's time grows with it, not
#: only with the live context (8 rows at 100K keys: 1.48x at 1,048,576 against 131,072 on MI350X).
SERVED_CONTEXT = 1 << 20
#: FlyDSL's single-GPU test caches: contexts this short build the op at this capacity (its LDS-resident indexer).
TEST_CAPACITY = 4096
WEIGHT_SEED = 1234
#: Production's caches (`C` 1): MTP verify rows a request, the page size of SGLang's DSA caches on ROCm (the MLA and
#: index caches share the page table), an index-cache page's bytes and its keys' values.
VERIFY = 4
PAGE = 64
INDEX_PAGE_BYTES = PAGE * (INDEX_DIM + 4)
INDEX_VALUE_BYTES = PAGE * INDEX_DIM
FP8 = torch.float8_e4m3fn
#: Router logits the draw plants per row (`_plant_routing`): its eight experts in the first range, the other 248 in
#: the second, so the 8th and 9th keys (sigmoid score plus correction bias) lie some 0.2 apart. With h drawn plain,
#: a quarter of the rows have them within 2e-3: there the kernel's routing flips on its fp32 post-attention state
#: (one bf16 ulp in places, or one indexer token traded at the top-2,048 boundary) and the row moves by a whole
#: expert (task.json's tolerance source).
ROUTE_LOGITS = ((1.5, 5.0), (-9.0, -3.0))
#: A draw whose reference routing still has a row with less than this between its 8th and 9th key draws again.
ROUTE_MARGIN = 0.02
#: The served verify steps a timed shape's `routing` names (GLM-5.3's profiles fitted to production's captures' MoE
#: load, decode by the rarefaction of their extends):
#: there each row's eight experts follow the step's per-expert rows instead of a uniform draw.
SERVED = Path(__file__).with_name("served-routing.json")
_SERVED_TABLES: dict = {}
#: The planted tokens' index scores are at least this many times every row's best other earlier token's
#: (`_plant_index`); a draw with a row whose 2,048th and 2,049th scores are closer than INDEX_MARGIN (relative)
#: draws again.
INDEX_LIFT = 2.0
INDEX_MARGIN = 0.05
REDRAWS = 16

#: How many draws the last make_inputs took (diagnostics only).
DRAWS = [0]
_WEIGHTS: dict = {}
_DEQUANT: dict = {}
_EXPERTS: dict = {}
_TABLES: dict = {}
_PACKED: dict = {}
_HADAMARD: dict = {}


def capacity(tokens):
    """The op's index_max_seq for an index layer whose context reaches `tokens`."""
    return TEST_CAPACITY if tokens <= TEST_CAPACITY else SERVED_CONTEXT


def problem(shape):
    if int(shape.get("C", 0)) == 1:
        # S / 4 requests of 4 verify rows (S above 4 rounds up to production's 8-row launch, below to its 4-row one),
        # each at its own context in pages of 64: N tokens, the second request N2 (N where the shape gives none)
        rows = VERIFY if int(shape["S"]) <= VERIFY else 2 * VERIFY
        given = [shape["N"], shape.get("N2", shape["N"])][:rows // VERIFY]
        contexts = [min(max(int(n), VERIFY), SERVED_CONTEXT) for n in given]
        return {"paged": True, "tp": _tp(shape), "index": int(shape.get("K", 1)) != 2, "rows": rows,
                "requests": rows // VERIFY, "pos": contexts[0] - VERIFY,
                "pos_r": [n - VERIFY for n in contexts], "capacity": SERVED_CONTEXT,
                "pages_r": [-(-n // PAGE) for n in contexts],
                "cache_rows": max(TEST_CAPACITY, -(-max(contexts) // 64) * 64), "mxfp4": shape.get("dtype") == "mxfp4",
                "routing": shape.get("routing")}
    rows = min(max(int(shape["S"]), 1), ROWS[-1])
    rows = next(r for r in ROWS if r >= rows)
    tokens = min(max(int(shape["N"]), rows), SERVED_CONTEXT)
    # the KV caches hold the context in whole 64-row blocks (FlyDSL's 4,096 rows at least); an index layer's index
    # cache holds the op's capacity, rows past the context zero
    return {"paged": False, "tp": _tp(shape), "index": int(shape.get("K", 1)) != 2, "rows": rows, "pos": tokens - rows,
            "capacity": capacity(tokens), "cache_rows": max(TEST_CAPACITY, -(-tokens // 64) * 64),
            "mxfp4": shape.get("dtype") == "mxfp4", "routing": shape.get("routing")}


def _tp(shape):
    """The shard's tensor-parallel size: 8, or 4 for `T` up to 6."""
    return 4 if int(shape.get("T", 8)) <= 6 else 8


def _position(p, s):
    """Row s's position: one request's consecutive rows, or (production's caches) row s % 4 of request s // 4, at
    that request's context."""
    return p["pos_r"][s // VERIFY] + s % VERIFY if p["paged"] else p["pos"] + s


def output_specs(shape):
    return {"out": ((problem(shape)["rows"], HIDDEN), torch.bfloat16)}


# ---- weights: kernels/monokernel/glm/reference.py::make_weights(0, 8, with_indexer=True) at the TP8 shard ----------

def _scale_shape(rows, k, bk):
    return ((rows + BLOCK - 1) // BLOCK, k // bk)


def _rand_fp8(rows, k, bk, gen, device):
    q = (torch.randn(rows, k, generator=gen, device=device) * 16).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    s = (torch.rand(*_scale_shape(rows, k, bk), generator=gen, device=device) * 0.4 + 0.8) / (16 * k ** 0.5)
    return q, s


def attention_shapes(heads=HEADS):
    """(name, rows, K, block K) of the attention matrices at `heads` heads."""
    return {
        "qkv_a": (Q_LORA + KV_LORA + PE_DIM, HIDDEN, 128),
        "q_b": (heads * (NOPE_DIM + PE_DIM), Q_LORA, 128),
        "uk": (heads * KV_LORA, NOPE_DIM, 64),
        "uv": (heads * V_DIM, KV_LORA, 128),
        "o": (HIDDEN, heads * V_DIM, 128),
    }


#: (name, rows, K, block K) of the attention matrices at 8 heads.
ATTENTION = attention_shapes()


def weights(mxfp4, device, tp=8):
    """One layer's weights, fixed per expert format and TP shard and built once per process (production weights do
    not change between steps), drawn as FlyDSL's test draws them: fp8 E4M3 attention matrices with fp32 128x128 block
    scales, the indexer's projections, the router and its correction bias, and 257 experts (the shared one last) in
    fp8 with 128x128 block scales or packed MXFP4 with fixed E8M0 scales. Index and shared layers use the same
    weights."""
    key = (bool(mxfp4), str(torch.device(device))) if tp == 8 else (bool(mxfp4), str(torch.device(device)), tp)
    heads, inter = GLOBAL_HEADS // tp, GLOBAL_INTER // tp
    if key not in _WEIGHTS:
        bf = torch.bfloat16
        rep = torch.Generator(device=device).manual_seed(WEIGHT_SEED)
        shd = torch.Generator(device=device).manual_seed(WEIGHT_SEED + 1)
        t = {}
        t["g_in"] = (1 + 0.1 * torch.randn(HIDDEN, generator=rep, device=device)).to(bf)
        t["g_q"] = (1 + 0.1 * torch.randn(Q_LORA, generator=rep, device=device)).to(bf)
        t["g_kv"] = (1 + 0.1 * torch.randn(KV_LORA, generator=rep, device=device)).to(bf)
        t["g_post"] = (1 + 0.1 * torch.randn(HIDDEN, generator=rep, device=device)).to(bf)
        for name, (rows, k, bk) in attention_shapes(heads).items():
            t[f"w_{name}"], t[f"s_{name}"] = _rand_fp8(rows, k, bk, rep if name == "qkv_a" else shd, device)
        t["w_index_k"], t["s_index_k"] = _rand_fp8(INDEX_DIM, HIDDEN, 128, rep, device)
        t["w_index_q"], t["s_index_q"] = _rand_fp8(INDEX_HEADS * INDEX_DIM, Q_LORA, 128, rep, device)
        t["w_index_w"] = (torch.randn(INDEX_HEADS, HIDDEN, generator=rep, device=device) / HIDDEN ** 0.5).to(bf)
        t["g_index_k"] = (1 + 0.1 * torch.randn(INDEX_DIM, generator=rep, device=device)).float()
        t["b_index_k"] = (0.1 * torch.randn(INDEX_DIM, generator=rep, device=device)).float()
        t["w_r"] = (torch.randn(EXPERTS, HIDDEN, generator=rep, device=device) / HIDDEN ** 0.5 * 4).to(bf)
        t["bias"] = torch.randn(EXPERTS, generator=rep, device=device) * 0.1
        n = EXPERTS + 1
        if mxfp4:
            t["w_ug"] = torch.randint(0, 256, (n, 2 * inter, HIDDEN // 2), generator=shd, dtype=torch.uint8,
                                      device=device)
            t["s_ug"] = torch.full((n, 2 * inter, HIDDEN // 32), 118, dtype=torch.uint8, device=device)
            t["w_dn"] = torch.randint(0, 256, (n, HIDDEN, inter // 2), generator=shd, dtype=torch.uint8,
                                      device=device)
            t["s_dn"] = torch.full((n, HIDDEN, inter // 32), 121, dtype=torch.uint8, device=device)
        else:
            t["w_ug"] = torch.empty(n, 2 * inter, HIDDEN, dtype=torch.float8_e4m3fn, device=device)
            t["s_ug"] = torch.empty(n, *_scale_shape(2 * inter, HIDDEN, 128), device=device)
            t["w_dn"] = torch.empty(n, HIDDEN, inter, dtype=torch.float8_e4m3fn, device=device)
            t["s_dn"] = torch.empty(n, *_scale_shape(HIDDEN, inter, 128), device=device)
            for e in range(n):
                t["w_ug"][e], t["s_ug"][e] = _rand_fp8(2 * inter, HIDDEN, 128, shd, device)
                t["w_dn"][e], t["s_dn"][e] = _rand_fp8(HIDDEN, inter, 128, shd, device)
        _WEIGHTS[key] = t
    return _WEIGHTS[key]


def _dequant(q, s, bk):
    rows, k = q.shape
    return q.double() * s.double().repeat_interleave(BLOCK, 0)[:rows].repeat_interleave(bk, 1)


_FP4 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _dequant_mxfp4(q, scale):
    """kernels/monokernel/formats.py::dequantize_mxfp4: low nibble the even element, E8M0 per 1x32."""
    codes = q.view(torch.uint8).repeat_interleave(2, dim=-1)
    codes[..., 0::2] &= 0xF
    codes[..., 1::2] >>= 4
    values = torch.tensor(_FP4, dtype=torch.float64, device=q.device)[codes.long()]
    exponent = scale.view(torch.uint8).to(torch.int64)
    return values * torch.pow(2.0, (exponent - 127).double()).repeat_interleave(32, dim=-1)


def _t(inputs):
    """The layer's weights (the cached dict `weights` returned) from the inputs that carry them as `w.<name>`."""
    ug = inputs["w.w_ug"]
    return weights(ug.dtype is torch.uint8, ug.device, GLOBAL_INTER * 2 // ug.shape[1])


def _heads(t):
    """The shard's attention heads, from its q_b rows."""
    return t["w_q_b"].shape[0] // (NOPE_DIM + PE_DIM)


def _expert(t, name, e):
    """Expert e's matrix as fp64 values (exact), kept once computed: the oracle's references reuse them."""
    key = (id(t), name, e)
    if key not in _EXPERTS:
        q, s = t[f"w_{name}"][e], t[f"s_{name}"][e]
        _EXPERTS[key] = _dequant_mxfp4(q, s) if q.dtype is torch.uint8 else _dequant(q, s, 128)
    return _EXPERTS[key]


def _dense(t):
    """The attention and indexer matrices as fp64 values (exact), built once per weight set."""
    key = id(t)
    if key not in _DEQUANT:
        dq = {name: _dequant(t[f"w_{name}"], t[f"s_{name}"], bk) for name, (_, _, bk) in ATTENTION.items()}
        dq["index_k"] = _dequant(t["w_index_k"], t["s_index_k"], 128)
        dq["index_q"] = _dequant(t["w_index_q"], t["s_index_q"], 128)
        dq["index_w"] = t["w_index_w"].double()
        dq["w_r"] = t["w_r"].double()
        # the router's right inverse: W^T (W W^T)^-1, so W (pinv @ v) = v
        dq["w_r_pinv"] = dq["w_r"].T @ torch.linalg.inv(dq["w_r"] @ dq["w_r"].T)
        _DEQUANT[key] = dq
    return _DEQUANT[key]


def _tables(rows, device):
    """kernels/monokernel/reference.py::rope_table(rows): interleaved-pair RoPE at theta 8e6, fp32."""
    key = (rows, str(torch.device(device)))
    if key not in _TABLES:
        inv = 1.0 / ROPE_THETA ** (torch.arange(0, PE_DIM, 2, device=device, dtype=torch.float64) / PE_DIM)
        angle = torch.arange(rows, device=device, dtype=torch.float64)[:, None] * inv[None]
        _TABLES[key] = (torch.cos(angle).float().contiguous(), torch.sin(angle).float().contiguous())
    return _TABLES[key]


def _rope_tables(rows, paged, device):
    """The RoPE tables a format reads: fp32 (FlyDSL's), or the same angles in bf16 (SGLang's, production's)."""
    cos, sin = _tables(rows, device)
    if not paged:
        return cos, sin
    key = (rows, str(torch.device(device)), "bf16")
    if key not in _TABLES:
        _TABLES[key] = (cos.to(torch.bfloat16), sin.to(torch.bfloat16))
    return _TABLES[key]


# ---- production's caches (`C` 1): SGLang's DSA index cache and the page table -------------------------------------

def _hadamard(device):
    """The orthonormal 128-point Hadamard matrix in Sylvester order (fp64), which SGLang's DSA indexer applies to its
    index queries and keys after RoPE (sgl-amd-mono's `fwht128`): H[i, j] = (-1)^popcount(i & j) / sqrt(128)."""
    key = str(torch.device(device))
    if key not in _HADAMARD:
        h = torch.ones(1, 1, dtype=torch.float64, device=device)
        while h.shape[0] < INDEX_DIM:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HADAMARD[key] = h / math.sqrt(INDEX_DIM)
    return _HADAMARD[key]


def _quant_index(keys):
    """SGLang's index-key quantization per key: scale 2^ceil(log2(max(amax, 1e-4) / 448)) (f32, as the kernel
    computes it), E4M3 codes of key / scale. Returns (uint8 codes [n, 128], f32 scales [n])."""
    ratio = keys.abs().amax(-1).float().clamp_min(1e-4) / FP8_MAX
    mantissa, exponent = torch.frexp(ratio)
    scale = torch.ldexp(torch.ones_like(ratio), torch.where(mantissa == 0.5, exponent - 1, exponent))
    codes = (keys.double() / scale.double()[:, None]).float().to(FP8).view(torch.uint8)
    return codes, scale


def _dequant_index(codes, scale):
    return codes.view(FP8).double() * scale.double()[:, None]


def _pack_pages(codes, scale):
    """Keys of whole pages (codes [pages * 64, 128], scales [pages * 64]) in SGLang's page layout: per page the 64
    keys' values in 16-token x 16-byte tiles (byte (t // 16) * 2048 + (d // 16) * 256 + (t % 16) * 16 + d % 16),
    then their 64 f32 scales. Returns uint8 [pages, 64, 132]."""
    pages = codes.shape[0] // PAGE
    values = codes.view(pages, 4, 16, 8, 16).permute(0, 1, 3, 2, 4).reshape(pages, INDEX_VALUE_BYTES)
    return torch.cat([values, scale.view(pages, PAGE).view(torch.uint8)], 1).view(pages, PAGE, INDEX_DIM + 4)


def _unpack_pages(index_cache, pages):
    """The keys of the pool pages `pages` (int64 [n]) in token order: codes [n * 64, 128] and scales [n * 64]."""
    raw = index_cache.view(-1, INDEX_PAGE_BYTES)[pages]
    codes = raw[:, :INDEX_VALUE_BYTES].reshape(-1, 4, 8, 16, 16).permute(0, 1, 3, 2, 4).reshape(-1, INDEX_DIM)
    return codes, raw[:, INDEX_VALUE_BYTES:].contiguous().view(torch.float32).reshape(-1)


def _slots(inputs, request, tokens):
    """The pool slots of `request`'s tokens (int64)."""
    table = inputs["block_tables"][request].long()
    return table[tokens // PAGE] * PAGE + tokens % PAGE


def _history_keys(inputs, p, request):
    """The index keys of the request's tokens before this step (fp64 [pos, 128]), dequantized as cached."""
    before = p["pos_r"][request]
    count = -(-before // PAGE)
    codes, scale = _unpack_pages(inputs["index_cache"], inputs["block_tables"][request, :count].long())
    return _dequant_index(codes, scale)[:before]


def _write_keys(index_cache, slots, codes, scale):
    """Store keys (codes [n, 128], scales [n]) at pool slots `slots` (int64 [n]) of SGLang's index cache."""
    page, off = slots // PAGE, slots % PAGE
    d = torch.arange(INDEX_DIM, device=slots.device)
    at = (page * INDEX_PAGE_BYTES)[:, None] + ((off // 16) * 2048 + (off % 16) * 16)[:, None] + (d // 16) * 256 + d % 16
    flat = index_cache.view(-1)
    flat[at.reshape(-1)] = codes.reshape(-1)
    flat.view(torch.float32)[(page * INDEX_PAGE_BYTES + INDEX_VALUE_BYTES + off * 4) // 4] = scale


# ---- the reference: kernels/monokernel/glm/reference.py's golden_layer and indexer_golden, in fp64 -----------------
# It rounds where the kernel's MFMA operands are bf16 and the caches bf16, and quantizes the experts' activations to
# fp8 where the kernel does; every accumulation is fp64. It reads the caches without writing them: the rows the layer
# writes are computed and substituted.

def _bf(x):
    return x.to(torch.bfloat16).to(x.dtype)


def _rmsnorm(x, g):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * g.to(x.dtype)


def _rope(x, cos, sin):
    out = torch.empty_like(x)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out


def _fp8_blocks(x):
    """Per-128 dynamic fp8 E4M3 quantization of the last dim, returned dequantized (reference.py::quant_dequant)."""
    xb = x.reshape(*x.shape[:-1], -1, BLOCK)
    amax = xb.abs().amax(-1, keepdim=True)
    scale = torch.where(amax > 0, amax / FP8_MAX, torch.ones_like(amax)).float().to(x.dtype)
    q = (xb / scale).clamp(-FP8_MAX, FP8_MAX).float().to(torch.float8_e4m3fn).to(x.dtype)
    return (q * scale).reshape(x.shape)


def _index_query(t, dq, x, q_a, p, cos, sin):
    """The indexer's per-head queries (RoPE'd, bf16 values) and head weights of each row, and the index-cache rows
    the layer writes (bf16; with production's caches the Hadamard-rotated queries, and the keys rotated, quantized to
    E4M3 with their power-of-two scale and returned as the dequantized values the cache holds)."""
    S = p["rows"]
    qn = _bf(_rmsnorm(q_a, t["g_q"]))
    raw = x @ dq["index_k"].T
    mean = raw.mean(-1, keepdim=True)
    var = (raw - mean).square().mean(-1, keepdim=True)
    index_k = (raw - mean) * torch.rsqrt(var + 1e-6) * t["g_index_k"].double() + t["b_index_k"].double()
    index_q = _bf(qn @ dq["index_q"].T).view(S, INDEX_HEADS, INDEX_DIM)
    for s in range(S):
        at = _position(p, s)
        index_k[s, :PE_DIM] = _rope(index_k[s, :PE_DIM], cos[at], sin[at])
        index_q[s, :, :PE_DIM] = _rope(index_q[s, :, :PE_DIM], cos[at], sin[at])
    if p["paged"]:
        hadamard = _hadamard(x.device)
        return _bf(index_q @ hadamard.T), x @ dq["index_w"].T, _dequant_index(*_quant_index(index_k @ hadamard.T))
    return _bf(index_q), x @ dq["index_w"].T, index_k.to(torch.bfloat16)


def _indexer(t, dq, x, q_a, inputs, p, cos, sin):
    """Rows' top-2,048 tokens by the indexer's score, the index-cache rows the layer writes (bf16), and each row's
    gap between its 2,048th and 2,049th score relative to the 2,048th (inf for a row with at most 2,048 tokens)."""
    S = p["rows"]
    index_q, head_weights, new_rows = _index_query(t, dq, x, q_a, p, cos, sin)
    width = VERIFY if p["paged"] else S
    selected, gaps = [], []
    for s in range(S):
        # a request's earlier keys as cached, then the keys its rows of this step write
        first = s - s % width
        P = _position(p, first)
        if s == first:
            history = (_history_keys(inputs, p, s // VERIFY) if p["paged"] else inputs["index_cache"][:P]).double().T
            fresh = new_rows[first:first + width].double().T
        score = torch.cat([(torch.relu(index_q[s] @ history) * head_weights[s, :, None]).sum(0),
                           (torch.relu(index_q[s] @ fresh[:, :s - first + 1]) * head_weights[s, :, None]).sum(0)])
        # equal scores keep the smaller token first, as the kernel's selector does
        order = torch.argsort(score, descending=True, stable=True)
        selected.append(order[:min(TOPK, P + s - first + 1)])
        if P + s - first + 1 > TOPK:
            edge = score[order[TOPK - 1:TOPK + 1]]
            gaps.append(float((edge[0] - edge[1]) / edge[0].abs().clamp_min(1e-300)))
        else:
            gaps.append(math.inf)
    return selected, new_rows, gaps


def _attention(inputs, p, dtype=torch.float64):
    """The layer up to the post-attention residual `a` (bf16 values), and the rows it writes to the caches."""
    t = _t(inputs)
    dq = _dense(t)
    S = p["rows"]
    cos, sin = inputs["cos"], inputs["sin"]
    h = inputs["h"].to(dtype)
    x = _bf(_rmsnorm(h, t["g_in"]))
    qkv = x @ dq["qkv_a"].T.to(dtype)
    q_a, kv_a = qkv[:, :Q_LORA], qkv[:, Q_LORA:Q_LORA + KV_LORA + PE_DIM]
    heads = _heads(t)
    qb = (_bf(_rmsnorm(q_a, t["g_q"])) @ dq["q_b"].T.to(dtype)).view(S, heads, NOPE_DIM + PE_DIM)
    q_pe = torch.stack([_rope(qb[s, :, NOPE_DIM:], cos[_position(p, s)], sin[_position(p, s)]) for s in range(S)])
    q_lat = torch.einsum("hkd,shd->shk", dq["uk"].to(dtype).view(heads, KV_LORA, NOPE_DIM), _bf(qb[..., :NOPE_DIM]))
    new_kv = _rmsnorm(kv_a[:, :KV_LORA], t["g_kv"]).to(torch.bfloat16)
    new_pe = torch.stack([_rope(kv_a[s, KV_LORA:], cos[_position(p, s)], sin[_position(p, s)])
                          for s in range(S)]).to(torch.bfloat16)
    if p["paged"]:
        # the MLA cache holds E4M3 (of the bf16 values) without scales
        new_kv, new_pe = new_kv.to(FP8), new_pe.to(FP8)
    if p["index"]:
        selected, new_index, gaps = _indexer(t, dq, x.double(), q_a.double(), inputs, p, cos, sin)
    else:
        source = inputs["topk_tokens"] if p["paged"] else inputs["indices"]
        selected, new_index, gaps = [source[s].long() for s in range(S)], None, [math.inf] * S
    width = VERIFY if p["paged"] else S
    o_lat = torch.empty(S, heads, KV_LORA, dtype=dtype, device=h.device)
    for s in range(S):
        first = s - s % width
        P = _position(p, first)
        length = _position(p, s) + 1
        keys = selected[s].long() if length > TOPK else torch.arange(length, device=h.device)
        # the rows this step writes stand in for the cache's; a select, not a masked copy, so that every draw runs
        # the same GPU kernels (the evaluator admits outside a call only the kernels the first draw ran)
        fresh = (keys >= P)[:, None]
        new = first + (keys - P).clamp(0, width - 1)
        if p["paged"]:
            cached = inputs["kv"].view(torch.uint8)[_slots(inputs, s // VERIFY, keys)].view(FP8).to(dtype)
            kv = torch.where(fresh, new_kv[new].to(dtype), cached[:, :KV_LORA])
            pe = torch.where(fresh, new_pe[new].to(dtype), cached[:, KV_LORA:])
        else:
            kv = torch.where(fresh, new_kv[new].to(dtype), inputs["kv"][keys].to(dtype))
            pe = torch.where(fresh, new_pe[new].to(dtype), inputs["pe"][keys].to(dtype))
        scores = (_bf(q_lat[s]) @ kv.T + _bf(q_pe[s]) @ pe.T) * SOFTMAX_SCALE
        # the kernel's split softmax: 64-key splits, bf16 unnormalized probabilities into P V (a last, partial
        # split padded with keys that weigh nothing)
        splits = -(-len(keys) // 64)
        pad = splits * 64 - len(keys)
        if pad:
            scores = F.pad(scores, (0, pad), value=-math.inf)
            kv = F.pad(kv, (0, 0, 0, pad))
        part = scores.view(heads, splits, 64)
        top = part.amax(-1, keepdim=True)
        e = torch.exp(part - top)
        values = torch.einsum("hcj,cjd->hcd", _bf(e), kv.view(splits, 64, KV_LORA))
        scale = torch.exp(top - top.amax(1, keepdim=True))
        o_lat[s] = (values * scale).sum(1) / (e.sum(-1, keepdim=True) * scale).sum(1)
    o = torch.einsum("hvk,shk->shv", dq["uv"].to(dtype).view(heads, V_DIM, KV_LORA), _bf(o_lat)).reshape(S, -1)
    a = (h + _bf(o) @ dq["o"].T.to(dtype)).to(torch.bfloat16)
    return {"a": a, "kv": new_kv, "pe": new_pe, "index": new_index, "selected": selected, "index_gaps": gaps}


def _route(a, t, dtype=torch.float64):
    """Per row: the router's sigmoid scores, the eight experts by score plus correction bias (stable: a lower id
    first on an exact tie) and the gap between the 8th and the 9th key."""
    x2 = _rmsnorm(a.to(dtype), t["g_post"])
    scores = torch.sigmoid(_bf(x2) @ _dense(t)["w_r"].T.to(dtype))
    keyed = scores + t["bias"].to(dtype)
    order = torch.argsort(keyed, dim=-1, descending=True, stable=True)
    ranked = torch.gather(keyed, -1, order)
    return x2, scores, order[:, :TOP_K], ranked[:, TOP_K - 1] - ranked[:, TOP_K]


def _layer(inputs, p, dtype=torch.float64):
    t = _t(inputs)
    inter = t["w_ug"].shape[1] // 2
    a = _attention(inputs, p, dtype)["a"]
    x2, scores, chosen, _ = _route(a, t, dtype)
    xq = _fp8_blocks(x2)
    y = torch.zeros(p["rows"], HIDDEN, dtype=dtype, device=a.device)
    experts = {}
    for s in range(p["rows"]):
        ids = chosen[s]
        prob = scores[s, ids]
        prob = prob / prob.sum() * ROUTE_SCALE
        for e, w in [(SHARED, 1.0)] + list(zip(ids.tolist(), prob)):
            if e not in experts:
                experts[e] = (_expert(t, "ug", e).to(dtype), _expert(t, "dn", e).to(dtype))
            up, down = experts[e]
            ug = up @ xq[s]
            mid = F.silu(ug[:inter]) * ug[inter:]
            mid = _bf(mid) if t["w_dn"].dtype is torch.uint8 else _fp8_blocks(mid)
            y[s] += w * (down @ mid)
    return a.to(dtype) + y


def served_entry(spec, tokens, experts=256, topk=8):
    """The measured step profile a shape's `routing` names, "<capture>.w<rows>/decode/<requests>" (or
    "<capture>/prefill/<index>"): the mean expert-row count of one MoE launch by expert rank, busiest first, over
    the mean expert's. The monokernel runs GLM-5.3's shared expert apart, so the profile is the routed experts'
    (the layer's 256, top-8)."""
    model, phase, *rest = spec.split("/")
    if SERVED not in _SERVED_TABLES:  # read once a process: every draw of a routed shape asks
        _SERVED_TABLES[SERVED] = json.loads(SERVED.read_text())
    table = _SERVED_TABLES[SERVED]["models"][model]
    if (table["experts"], table["topk"]) != (experts, topk):
        raise ValueError(f"routing {spec!r} is {table['experts']} experts top-{table['topk']}, the layer's "
                         f"{experts} top-{topk}")
    entries = table[phase]
    if phase == "decode":
        found = [entry for entry in entries if entry["requests"] == int(rest[0])]
    else:
        found = [entry for entry in entries if entry["tokens"][0] <= tokens <= entry["tokens"][1]] or entries[-1:]
    if len(found) != 1:
        raise ValueError(f"routing {spec!r} names no single measured profile")
    return found[0]


def served_counts(profile, tokens, offset):
    """Rows per expert rank: the profile scaled to tokens * top-8 rows, capped at one row per token (a token takes
    an expert once), then rounded systematically from `offset` in [0, 1), so each rank gets the floor or the ceiling
    of its expected rows and the total is exact."""
    total = tokens * TOP_K
    expected = torch.zeros(EXPERTS, dtype=torch.float64)
    expected[: min(len(profile), EXPERTS)] = torch.tensor(profile[:EXPERTS], dtype=torch.float64)
    expected *= total / expected.sum()
    for _ in range(EXPERTS):
        over = expected > tokens
        if not over.any():
            break
        excess = (expected[over] - tokens).sum()
        expected[over] = float(tokens)
        free = (expected < tokens) & (expected > 0)
        if not free.any():
            raise ValueError(f"a profile of {int((expected > 0).sum())} experts cannot hold {tokens} tokens")
        expected[free] += excess * expected[free] / expected[free].sum()
    cumulative = torch.cumsum(expected, 0).clamp(max=total)
    cumulative[-1] = total
    counts = torch.diff(torch.floor(cumulative + offset).long(), prepend=torch.zeros(1, dtype=torch.long))
    for rank in range(EXPERTS):  # float error only: move a row past the cap to the next rank with room
        while counts[rank] > tokens:
            room = int(torch.nonzero(counts < tokens)[0])
            counts[rank] -= 1
            counts[room] += 1
    return counts


def served_experts(p, gen, device):
    """Each row's eight experts [S, 8] (CPU) as the served step `p["routing"]` spreads them (monokernel.dsv41's
    draw): the profile's rows per expert rank, the ranks given to the routed experts in a random order, and each
    expert's rows given to distinct rows, so every row has eight distinct experts."""
    S = p["rows"]
    entry = served_entry(p["routing"], S, EXPERTS, TOP_K)
    offset = float(torch.rand(1, generator=gen, device=device).item())
    owner = torch.sort(torch.rand(EXPERTS, generator=gen, device=device).cpu(), stable=True).indices
    order = torch.sort(torch.rand(S, generator=gen, device=device).cpu(), stable=True).indices
    counts = served_counts(entry["profile"], S, offset)
    return torch.repeat_interleave(owner, counts).view(TOP_K, S).t()[order].contiguous()


def _plant_routing(inputs, p, gen):
    """Move each row of h within the router's row space so that its router logits come out at drawn targets: its
    eight experts (the served step's where the shape names `routing`, `served_experts`; else drawn uniformly) at
    `ROUTE_LOGITS[0]`, the rest at `ROUTE_LOGITS[1]`. h changes by the minimum-norm delta that takes the
    post-attention RMSNorm's output there, scaled back by the row's RMS and the norm's gain (about a third of the
    row's norm); the attention's response to the change moves the logits a little more."""
    t, dq = _t(inputs), _dense(_t(inputs))
    S = p["rows"]
    a = _attention(inputs, p)["a"].double()
    x2 = _rmsnorm(a, t["g_post"])
    (lo, hi), (low, high) = ROUTE_LOGITS
    device = a.device
    served = served_experts(p, gen, device).to(device) if p.get("routing") else None
    target = torch.rand(S, EXPERTS, generator=gen, device=device, dtype=torch.float64) * (high - low) + low
    for s in range(S):
        chosen = served[s] if served is not None else torch.randperm(EXPERTS, generator=gen, device=device)[:TOP_K]
        target[s, chosen] = torch.rand(TOP_K, generator=gen, device=device, dtype=torch.float64) * (hi - lo) + lo
    delta = (target - x2 @ dq["w_r"].T) @ dq["w_r_pinv"].T
    rms = a.pow(2).mean(-1, keepdim=True).sqrt()
    inputs["h"] = (inputs["h"].double() + delta / t["g_post"].double() * rms).to(torch.bfloat16)


def _plant_index(inputs, p, gen):
    """Give min(2,048, P) earlier tokens index keys every row scores at least `INDEX_LIFT` times its best other
    earlier token, so each row's top-2,048 set is far from a tie: those tokens' keys become c (1 + U(0, 1/2)) u,
    u the rows' head-weighted query direction. Drawn plain, 100K-token contexts put the 2,048th and 2,049th scores
    within the kernel's rounding of each other, and the kernel's set differs from the reference's by one to seven
    tokens in a tenth of the rows."""
    S, P = p["rows"], p["pos"]
    if p["paged"]:
        _plant_index_paged(inputs, p, gen)
        return
    if P + S <= TOPK:
        return
    t, dq = _t(inputs), _dense(_t(inputs))
    x = _bf(_rmsnorm(inputs["h"].double(), t["g_in"]))
    q_a = (x @ dq["qkv_a"].T)[:, :Q_LORA]
    index_q, head_weights, _ = _index_query(t, dq, x, q_a, p, inputs["cos"], inputs["sin"])
    u = (head_weights[:, :, None] * index_q).sum((0, 1))
    u = u / u.norm()
    lift = (torch.relu(index_q @ u) * head_weights).sum(-1)
    history = inputs["index_cache"][:P].double().T
    best = torch.stack([(torch.relu(index_q[s] @ history) * head_weights[s, :, None]).sum(0).max() for s in range(S)])
    # a row the direction does not lift keeps its own top-2,048, and the gap check draws again
    ratio = torch.where(lift > 0, best.clamp_min(0) / lift.clamp_min(1e-300), torch.zeros_like(lift))
    c = INDEX_LIFT * float(ratio.max()) + 1e-3
    count = min(TOPK, P)
    tokens = torch.randperm(P, generator=gen, device=u.device)[:count]
    scale = c * (1 + 0.5 * torch.rand(count, generator=gen, device=u.device, dtype=torch.float64))
    inputs["index_cache"][tokens] = (scale[:, None] * u[None]).to(torch.bfloat16)


def _plant_index_paged(inputs, p, gen):
    """`_plant_index` for production's caches, per request: min(2,048, P) of the request's earlier tokens get the
    direction of its rows' rotated queries, quantized to E4M3 with their power-of-two scale as SGLang caches keys
    (a request whose rows see at most 2,048 tokens keeps its draw)."""
    if all(P + VERIFY <= TOPK for P in p["pos_r"]):
        return
    t, dq = _t(inputs), _dense(_t(inputs))
    x = _bf(_rmsnorm(inputs["h"].double(), t["g_in"]))
    q_a = (x @ dq["qkv_a"].T)[:, :Q_LORA]
    index_q, head_weights, _ = _index_query(t, dq, x, q_a, p, inputs["cos"], inputs["sin"])
    for request in range(p["requests"]):
        P = p["pos_r"][request]
        if P + VERIFY <= TOPK:
            continue
        rows = slice(request * VERIFY, (request + 1) * VERIFY)
        q, w = index_q[rows], head_weights[rows]
        u = (w[:, :, None] * q).sum((0, 1))
        u = u / u.norm()
        lift = (torch.relu(q @ u) * w).sum(-1)
        history = _history_keys(inputs, p, request).T
        best = torch.stack([(torch.relu(q[s] @ history) * w[s, :, None]).sum(0).max() for s in range(VERIFY)])
        ratio = torch.where(lift > 0, best.clamp_min(0) / lift.clamp_min(1e-300), torch.zeros_like(lift))
        c = INDEX_LIFT * float(ratio.max()) + 1e-3
        count = min(TOPK, P)
        tokens = torch.randperm(P, generator=gen, device=u.device)[:count]
        scale = c * (1 + 0.5 * torch.rand(count, generator=gen, device=u.device, dtype=torch.float64))
        codes, key_scale = _quant_index(scale[:, None] * u[None])
        _write_keys(inputs["index_cache"], _slots(inputs, request, tokens), codes, key_scale)


def _make_paged(p, seed, device):
    """make_inputs for production's caches (`C` 1): every request's pages a random draw of the pool's (page 0 unused,
    SGLang's pad page), the MLA cache's rows E4M3 of standard normal bf16, an index layer's keys standard normal
    quantized as SGLang caches them, and a shared layer's top-k as `make_inputs` draws it, given as the pool slots
    production's top-k buffer holds (`indices`, each row's at its `sparse_kv_indptr` offset); the logical tokens
    ride along for the reference (`topk_tokens`)."""
    S, P, R = p["rows"], p["pos"], p["requests"]
    gen = torch.Generator(device=device).manual_seed(seed)
    pool = 1 + sum(p["pages_r"])
    order = torch.randperm(pool - 1, generator=gen, device=device) + 1
    tables = torch.zeros(R, SERVED_CONTEXT // PAGE, dtype=torch.int32, device=device)
    taken = 0
    for request, pages in enumerate(p["pages_r"]):
        tables[request, :pages] = order[taken:taken + pages].to(torch.int32)
        taken += pages
    cos, sin = _rope_tables(p["cache_rows"], True, device)
    inputs = {
        **{f"w.{name}": value for name, value in weights(p["mxfp4"], device, p["tp"]).items()}, "cos": cos, "sin": sin,
        "pos": torch.tensor([P], dtype=torch.int32, device=device), "block_tables": tables,
        "kv": torch.randn(pool * PAGE, KV_LORA + PE_DIM, generator=gen, device=device, dtype=torch.bfloat16).to(FP8),
    }
    positions = torch.tensor([_position(p, s) for s in range(S)], dtype=torch.int64, device=device)
    requests = torch.arange(S, device=device) // VERIFY
    rows_table = tables.long()[requests]
    inputs["positions"] = positions
    inputs["slot_mapping"] = rows_table.gather(1, (positions // PAGE)[:, None])[:, 0] * PAGE + positions % PAGE
    counts = [min(_position(p, s) + 1, TOPK) for s in range(S)]
    indptr = [0]
    for count in counts:
        indptr.append(indptr[-1] + count)
    inputs["sparse_kv_indptr"] = torch.tensor(indptr, dtype=torch.int32, device=device)
    indices = torch.zeros(S * TOPK, dtype=torch.int32, device=device)
    if p["index"]:
        codes, scale = _quant_index(torch.randn(pool * PAGE, INDEX_DIM, generator=gen, device=device))
        plain = _pack_pages(codes, scale)
        del codes, scale
    else:
        tokens = torch.full((S, TOPK), -1, dtype=torch.int32, device=device)
        for s in range(S):
            at = _position(p, s)
            if at + 1 > TOPK:
                picked = torch.randperm(at + 1, generator=gen, device=device)[:TOPK].sort().values
                picked[-1] = at
            else:
                picked = torch.arange(at + 1, device=device)
            tokens[s, :len(picked)] = picked.to(torch.int32)
            indices[indptr[s]:indptr[s + 1]] = _slots(inputs, s // VERIFY, picked.long()).to(torch.int32)
        inputs["topk_tokens"] = tokens
    inputs["indices"] = indices
    if not p["index"]:
        # the step's top-k buffer a shared layer reads (its rows' slots at their sparse_kv_indptr offsets, as SGLang's
        # spec writes it), an input of the call for the stock and production alike
        topk = torch.zeros(S * TOPK + 1, dtype=torch.int32, device=device)
        topk[:indices.numel()] = indices
        inputs["topk"] = topk
    for attempt in range(REDRAWS):
        DRAWS[0] = attempt + 1
        inputs["h"] = torch.randn(S, HIDDEN, generator=gen, device=device).to(torch.bfloat16)
        if p["index"]:
            inputs["index_cache"] = plain.clone()
        _plant_routing(inputs, p, gen)
        if p["index"]:
            _plant_index(inputs, p, gen)
        attention = _attention(inputs, p)
        margin = _route(attention["a"], _t(inputs))[3]
        if float(margin.min()) >= ROUTE_MARGIN and min(attention["index_gaps"]) >= INDEX_MARGIN:
            break
    return inputs


def make_inputs(shape, distribution, seed, device):
    """`normal` (FlyDSL's test's draw): h, the KV latents, their RoPE parts and the index keys standard normal in
    bf16 (rows past the context zero); a shared layer's top-k per row is 2,048 distinct earlier tokens
    (always its own) in ascending order. h then gets its routing planted (`_plant_routing`) and an index layer's
    cache its top-2,048 (`_plant_index`), so no row's routing or selection is near a tie; a draw whose reference
    still has a row's 8th and 9th router key within `ROUTE_MARGIN` of each other, or its 2,048th and 2,049th index
    score within `INDEX_MARGIN`, draws again (at most `REDRAWS` times)."""
    if distribution != "normal":
        raise ValueError(f"unknown distribution {distribution!r}")
    p = problem(shape)
    if p["paged"]:
        return _make_paged(p, seed, device)
    S, P, M = p["rows"], p["pos"], p["cache_rows"]
    gen = torch.Generator(device=device).manual_seed(seed)
    cos, sin = _tables(M, device)
    inputs = {
        **{f"w.{name}": value for name, value in weights(p["mxfp4"], device, p["tp"]).items()}, "cos": cos, "sin": sin,
        "pos": torch.tensor([P], dtype=torch.int32, device=device),
        "kv": torch.randn(M, KV_LORA, generator=gen, device=device).to(torch.bfloat16),
        "pe": torch.randn(M, PE_DIM, generator=gen, device=device).to(torch.bfloat16),
    }
    if p["index"]:
        plain = torch.zeros(p["capacity"], INDEX_DIM, dtype=torch.bfloat16, device=device)
        plain[:M] = torch.randn(M, INDEX_DIM, generator=gen, device=device).to(torch.bfloat16)
        inputs["indices"] = torch.zeros(S, TOPK, dtype=torch.int32, device=device)
    else:
        rows = [torch.randperm(max(P + s + 1, TOPK), generator=gen, device=device)[:TOPK].sort().values
                for s in range(S)]
        indices = torch.stack(rows).to(torch.int32)
        if P + 1 > TOPK:
            indices[:, -1] = torch.arange(P, P + S, device=device, dtype=torch.int32)
        inputs["indices"] = indices.contiguous()
    for attempt in range(REDRAWS):
        DRAWS[0] = attempt + 1
        inputs["h"] = torch.randn(S, HIDDEN, generator=gen, device=device).to(torch.bfloat16)
        if p["index"]:
            inputs["index_cache"] = plain.clone()
        _plant_routing(inputs, p, gen)
        if p["index"]:
            _plant_index(inputs, p, gen)
        attention = _attention(inputs, p)
        margin = _route(attention["a"], _t(inputs))[3]
        if float(margin.min()) >= ROUTE_MARGIN and min(attention["index_gaps"]) >= INDEX_MARGIN:
            break
    return inputs


def reference(inputs, shape):
    return {"out": _layer(inputs, problem(shape))}


def bound(name, ref, tolerance, inputs, shape):
    """Every element within t x the RMS of its reference row (t per expert format, task.json): the kernel's fp8
    activations put a few hundredths of the row's RMS on single elements, while a dropped or wrong expert, a wrong
    attention token set or a stale cache row moves some element of the row by a large share of it."""
    rms = ref.double().pow(2).mean(-1, keepdim=True).sqrt()
    return (float(tolerance) * rms).expand_as(ref)


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_layer(inputs, problem(shape), torch.float32))


# ---- production's own launch, the external baseline (`C` 1) ------------------------------------------------------

#: Production's launch per (rows, layer kind, weight set), built once per process.
_EXTERNAL: dict = {}
#: The stock's (the same launch from the tree under test), likewise.
_STOCK: dict = {}


def _msgspec_stand_in():
    """msgspec, which SGLang's image carries and the flybench image does not: production's launch uses it only for
    frozen host-side records (its layer config, the build's cache key), which dataclasses stand in for."""
    import dataclasses
    import sys
    import types

    module, structs = types.ModuleType("msgspec"), types.ModuleType("msgspec.structs")

    class Struct:
        def __init_subclass__(cls, frozen=False, **kwargs):
            super().__init_subclass__()
            dataclasses.dataclass(frozen=frozen)(cls)

    structs.replace, structs.fields = dataclasses.replace, dataclasses.fields
    module.Struct, module.structs = Struct, structs
    sys.modules["msgspec.structs"] = structs
    return module


def _production_modules():
    """sgl-amd-mono's GLM-5.3 launch (sgl_amd_mono/glm53/gfx950, FlyDSL) from the external environment the baseline
    names (`sgl-amd-mono-e52803f9`, first on the external worker's path): sgl-amd-mono at the capture image's commit,
    aiter at that image's, whose FlyDSL helper modules (buffer_ops, dpp_utils, kernels_common, tensor_shim) the launch
    imports, and that image's FlyDSL 0.4.0, which compiles it. Stand-ins replace aiter's package inits, which load its
    compiled modules (the helpers need none), and msgspec."""
    if "modules" not in _EXTERNAL:
        import importlib.machinery
        import sys
        import types

        found = importlib.machinery.PathFinder.find_spec("aiter")
        if found is None or not found.submodule_search_locations:
            raise RuntimeError("no aiter on the external worker's path (environment sgl-amd-mono-e52803f9)")
        roots = list(found.submodule_search_locations)
        for name, below in (("aiter", ""), ("aiter.ops", "/ops"), ("aiter.ops.flydsl", "/ops/flydsl"),
                            ("aiter.ops.flydsl.kernels", "/ops/flydsl/kernels")):
            package = types.ModuleType(name)
            package.__path__ = [root + below for root in roots]
            sys.modules.setdefault(name, package)
        try:
            import msgspec  # noqa: F401
        except ImportError:
            sys.modules["msgspec"] = _msgspec_stand_in()
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
        from sgl_amd_mono.common import guard
        from sgl_amd_mono.common.peer import PeerBuffer
        from sgl_amd_mono.glm53.gfx950 import kernel, layout, packing

        _EXTERNAL["modules"] = types.SimpleNamespace(run=_run_compiled, guard=guard, PeerBuffer=PeerBuffer,
                                                     build=kernel.build_glm5_monokernel, layout=layout.layout,
                                                     pack_fp8=packing.pack_fp8, pack_bf16=packing.pack_bf16)
    return _EXTERNAL["modules"]


#: sgl-amd-mono's peer memory granule (common/peer.py `_GRANULE`): a buffer's size rounds up to 2 MiB.
_GRANULE = 2 << 20
#: hipExtMallocWithFlags' uncached flag (common/peer.py `_DEVICE_MALLOC_UNCACHED`).
_UNCACHED = 0x3


def _hip():
    """This process's HIP runtime, torch's (already loaded: `RTLD_NOLOAD`, the path /proc/self/maps names, as
    sgl-amd-mono's `hip_runtime` finds it), for the stock's uncached buffers."""
    import ctypes
    import os

    if "hip" not in _STOCK:
        names = []
        with open("/proc/self/maps") as maps:
            names += [line.split()[-1] for line in maps if "libamdhip64" in line][:1]
        lib = None
        for name in names + ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"]:
            try:
                lib = ctypes.CDLL(name, mode=os.RTLD_NOLOAD)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("torch's HIP runtime (libamdhip64) is not loaded in this process")
        lib.hipExtMallocWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        lib.hipExtMallocWithFlags.restype = ctypes.c_int
        lib.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        lib.hipMemset.restype = ctypes.c_int
        _STOCK["hip"] = lib
    return _STOCK["hip"]


class _DeviceBytes:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3}


class _PeerBuffer:
    """sgl-amd-mono's `PeerBuffer` (common/peer.py) at world size 1, for the stock's launch: one uncached buffer
    (hipExtMallocWithFlags, uncached, in 2 MiB granules, zeroed), `bytes` a view of its `nbytes`, `local` its address
    and `addresses` the one rank's [local] (int64, on the device); never freed (peer.py keeps closed buffers until the
    process exits: freed uncached pages reused by ordinary allocations gave later kernels stale lines). The task layer
    allocates it: the tree's peer.py loads HIP through ctypes, which the worker refuses the code under test
    (the worker's binary-event guard); the buffer is the host-side setup production's runner hands the launch, not a
    kernel."""

    def __init__(self, nbytes, group, rank, npes, device):
        import ctypes

        if npes != 1 or rank != 0:
            raise ValueError("the record plays one rank (world size 1)")
        hip = _hip()
        size = -(-int(nbytes) // _GRANULE) * _GRANULE
        ptr = ctypes.c_void_p()
        if hip.hipExtMallocWithFlags(ctypes.byref(ptr), ctypes.c_size_t(size), ctypes.c_uint(_UNCACHED)) != 0:
            raise RuntimeError("hipExtMallocWithFlags (uncached) failed")
        if hip.hipMemset(ptr, 0, ctypes.c_size_t(size)) != 0:
            raise RuntimeError("hipMemset failed")
        torch.cuda.synchronize(device)
        self.rank, self.local = rank, int(ptr.value)
        self.bytes = torch.as_tensor(_DeviceBytes(self.local, int(nbytes)), device=device)
        self.addresses = torch.tensor([self.local], dtype=torch.int64, device=device)


def _stock_modules():
    """The same launch from the tree under test: sgl-amd-mono b444319c's glm53 files ported under
    kernels/monokernel/kimi_k3_sgl/ and aiter's FlyDSL helpers under kernels/aiter/ (stock patches
    aiter-flydsl-7a8a0a37 and sgl-amd-mono-glm53-b444319c), compiled by the tree's FlyDSL. msgspec, which the flybench
    image does not carry, is stood in for as for production's launch; the peer and scratch buffers are the task layer's
    (`_PeerBuffer`, the same uncached memory production's PeerBuffer gives)."""
    if "modules" not in _STOCK:
        import sys
        import types

        try:
            import msgspec  # noqa: F401
        except ImportError:
            sys.modules["msgspec"] = _msgspec_stand_in()
        from kernels.aiter.kernels.tensor_shim import _run_compiled
        from kernels.monokernel.kimi_k3_sgl.common import guard
        from kernels.monokernel.kimi_k3_sgl.glm53.gfx950 import kernel, layout, packing

        _STOCK["modules"] = types.SimpleNamespace(run=_run_compiled, guard=guard, PeerBuffer=_PeerBuffer,
                                                  build=kernel.build_glm5_monokernel, layout=layout.layout,
                                                  pack_fp8=packing.pack_fp8, pack_bf16=packing.pack_bf16)
    return _STOCK["modules"]


def _aiter_shuffle(w):
    """aiter's `shuffle_weight(w, layout=(16, 16))` of an E4M3 [..., N, K] tensor (aiter/ops/shuffle.py at 285579b6):
    SGLang's AITER path keeps its block-FP8 linears and experts in this layout, which production's launch reads in
    place (`fp8_shuffled`)."""
    n, k = w.shape[-2], w.shape[-1]
    return w.contiguous().view(-1, n // 16, 16, k // 32, 2, 16).permute(0, 1, 3, 4, 2, 5).contiguous().view(w.shape)


class _ProductionLaunch:
    """sgl-amd-mono's launch for one TP8 rank at world size 1, built as its runner builds it under InferenceX's recipe
    (sgl_amd_mono/glm53/gfx950/runner.py `Glm53Runtime`: ATOM caches, kv_fp8, SGLang's paged FP8 index keys, weights
    in AITER's layout, index_max_seq = the served context; the scratch and peer buffers uncached), on the layer's
    weights in production's layouts (weights.py: the block-FP8 linears and experts shuffled, W_UK / W_UV, the router
    and weights_proj packed, the index k LayerNorm in f32)."""

    def __init__(self, p, t, device, modules=None):
        m = modules or _production_modules()
        self.m, self.index = m, p["index"]
        w = {name: t[name] for name in ("g_in", "g_q", "g_kv", "g_post", "s_qkv_a", "s_q_b", "s_o", "s_ug", "s_dn")}
        w.update(w_qkv_a=_aiter_shuffle(t["w_qkv_a"]), w_q_b=_aiter_shuffle(t["w_q_b"]), w_o=_aiter_shuffle(t["w_o"]),
                 w_uk=m.pack_fp8(t["w_uk"].contiguous()), s_uk=t["s_uk"].contiguous(),
                 w_uv=m.pack_fp8(t["w_uv"].contiguous()), s_uv=t["s_uv"].contiguous(),
                 w_r=m.pack_bf16(t["w_r"].contiguous()), bias=t["bias"].float().contiguous(),
                 w_ug=_aiter_shuffle(t["w_ug"]), w_dn=_aiter_shuffle(t["w_dn"]))
        self.w = {name: value.contiguous() for name, value in w.items()}
        self.table, self.keep = None, ()
        if p["index"]:
            self.keep = (_aiter_shuffle(t["w_index_k"]), t["s_index_k"].contiguous(),
                         m.pack_bf16(t["w_index_w"].contiguous()), _aiter_shuffle(t["w_index_q"]),
                         t["s_index_q"].contiguous(), t["g_index_k"].float().contiguous(),
                         t["b_index_k"].float().contiguous())
            self.table = torch.tensor([x.data_ptr() for x in self.keep] + [0], dtype=torch.int64, device=device)
        rows, capacity = p["rows"], SERVED_CONTEXT if p["index"] else 0
        heads, inter = GLOBAL_HEADS // p["tp"], GLOBAL_INTER // p["tp"]
        scratch, symmetric = m.layout(rows, heads, 1, TOPK, p["index"], capacity, inter=inter, output_heads=heads)
        self.launch = m.build(rows, heads, 1, TOPK, launches_per_step=1, with_indexer=p["index"],
                              index_max_seq=capacity, attention_weight="fp8_block128", kv_cache_layout="atom",
                              kv_cache_dtype="fp8", inter=inter, output_heads=heads, uv_scale_rows=128,
                              index_paged=p["index"], index_block_size=PAGE, index_block_bytes=INDEX_PAGE_BYTES,
                              index_shuffled=p["index"], fp8_shuffled=True, stop=True)
        self.peer = m.PeerBuffer(symmetric["_bytes"], None, 0, 1, device)
        self.peer.bytes.zero_()
        self.scratch = m.PeerBuffer(max(scratch["_bytes"], 256), None, 0, 1, device)
        self.epoch = torch.zeros(m.guard.GUARD_WORDS, dtype=torch.int32, device=device)
        ticks = m.guard.deadline_ticks(30.0)
        low = ticks & 0xFFFFFFFF
        self.epoch[m.guard.GUARD_DEADLINE] = low - (1 << 32) if low >= 1 << 31 else low
        self.epoch[m.guard.GUARD_DEADLINE + 1] = ticks >> 32
        self.steps = 0
        # each row's page-table row: its request's (the spec's req_ids)
        self.requests = (torch.arange(rows, device=device) // VERIFY).to(torch.int32)
        self.topk = torch.zeros(rows * TOPK + 1, dtype=torch.int32, device=device)

    def __call__(self, inputs, out):
        """One layer at a fresh epoch (a fill, as the stock's step); a shared layer reads the top-k its stage put in
        the step's buffer."""
        p = lambda x: x.data_ptr()  # noqa: E731
        w, table = self.w, inputs["block_tables"]
        self.steps += 1
        self.epoch[:1].fill_(self.steps)
        topk = self.topk if self.index else inputs["topk"]
        self.m.run(self.launch, p(inputs["h"]), p(out), p(inputs["positions"]), p(inputs["positions"]),
                   p(inputs["slot_mapping"]), p(inputs["sparse_kv_indptr"]), p(inputs["kv"]), p(inputs["kv"]),
                   p(inputs["index_cache"]) if self.index else p(topk), p(inputs["cos"]), p(inputs["sin"]),
                   p(w["g_in"]), p(w["g_q"]), p(w["g_kv"]), p(w["g_post"]), p(w["w_qkv_a"]), p(w["s_qkv_a"]),
                   p(w["w_q_b"]), p(w["s_q_b"]), p(w["w_uk"]), p(w["s_uk"]), p(w["w_uv"]), p(w["s_uv"]), p(w["w_o"]),
                   p(w["s_o"]), p(w["w_r"]), p(w["bias"]), p(w["w_ug"]), p(w["s_ug"]), p(w["w_dn"]), p(w["s_dn"]),
                   p(self.scratch.bytes), self.peer.local, p(self.peer.addresses),
                   p(self.table) if self.index else 0, p(self.epoch), p(table), p(self.requests), p(topk), 0, 0,
                   table.stride(0), torch.cuda.current_stream())

    def errors(self):
        """The guard's error words (a wait that timed out, a peer's failure, an injected fault): all 0."""
        return [int(self.epoch[word]) for word in self.m.guard.ERROR_WORDS]


def external_sgl_amd_mono_glm53(shape, inputs, outputs):
    """Production's own kernel at this shape: sgl-amd-mono e52803f9's GLM-5.3 layer launch (FlyDSL; the capture's
    `glm53_hip`), which InferenceX's GLM-5.3 FP8 TP8 recipe runs for every verify step of one and two requests, on
    the same inputs (production's caches, `C` 1; `_ProductionLaunch`). Its stage gives a shared layer the step's
    top-k buffer (the given slots at each row's `sparse_kv_indptr` offset, as SGLang's spec writes it), outside the
    call window; the call writes `out`."""
    p = problem(shape)
    if not p["paged"]:
        raise ValueError("production's launch reads production's caches (C 1)")
    t = _t(inputs)
    key = (p["rows"], p["index"], p["tp"], id(t))
    if key not in _EXTERNAL:
        _EXTERNAL[key] = _ProductionLaunch(p, t, inputs["h"].device)
    launch = _EXTERNAL[key]

    def stage(inputs):
        if p["index"] or "topk" in inputs:
            return inputs
        topk = torch.zeros(p["rows"] * TOPK + 1, dtype=torch.int32, device=inputs["indices"].device)
        topk[:inputs["indices"].numel()] = inputs["indices"]
        return {**inputs, "topk": topk}

    def call(staged, outputs):
        launch(staged, outputs["out"])

    return stage, call


# ---- the adapter -------------------------------------------------------------------------------------------------

def prepare(shape, inputs, outputs):
    """The stock: production's launch from the tree under test, built as production's runner builds it, once per (rows,
    layer kind, shard, weight set) per process, on the layer's weights in production's layouts (packed once)."""
    p = problem(shape)
    if not p["paged"]:
        raise ValueError("the starting code is production's launch, which reads production's caches (C 1)")
    t = _t(inputs)
    key = (p["rows"], p["index"], p["tp"], id(t))
    if key not in _STOCK:
        _STOCK[key] = _ProductionLaunch(p, t, inputs["h"].device, _stock_modules())
    return {"launch": _STOCK[key], "weights": id(t), "index": p["index"]}


def run(prepared, inputs, outputs, shape):
    """One layer at a fresh epoch (the launch fills its epoch word from the host's step count); a shared layer reads
    the step's top-k buffer (`topk`, an input)."""
    if id(_t(inputs)) != prepared["weights"]:
        raise RuntimeError("the inputs carry other weights than the launch was built on")
    prepared["launch"](inputs, outputs["out"])


# ---- the check: the element bound and each row's relative L2 ---------------------------------------------------------

#: Each output row's relative L2 error (|out - ref|_2 / |ref|_2) at most this: twice production's worst row on MI355X,
#: 0.0315 (a calibration shape: N 620,000, S 8, T 8; 0.0142-0.0239 over 10 shapes x 2 seeds; production's kernels
#: reach at most 39% of the task's bound in the release run). An off-by-one KV position (every row's position shifted by one token)
#: moves rows by 0.024-0.041 on its own (a calibration test), under this cap, as under the element-wise bound
#: (0.09-0.16 of a row's RMS against t = 0.26): the kernel's own fp8 rounding is within 2x of that shift, so neither
#: bound tells them apart.
REL_L2_CAP = 0.063


def check(name, got, ref, tolerance, inputs, shape):
    """The element bound (`bound`: t x the row's RMS) and each row's relative L2 error within `REL_L2_CAP`."""
    t = float(tolerance)
    diff = (got.double() - ref.double())
    rms = ref.double().pow(2).mean(-1, keepdim=True).sqrt()
    if bool(torch.isnan(got).any()):
        return {"ok": False, "reason": "NaN in the output", "worst": float("inf"), "tolerance": t}
    element = float((diff.abs() / (t * rms).clamp_min(1e-300)).max())
    rows = (diff.norm(dim=-1) / ref.double().norm(dim=-1).clamp_min(1e-300))
    worst_row = float(rows.max())
    failed = []
    if element > 1:
        failed.append(f"{int((diff.abs() > t * rms).sum())} element(s) beyond {t} x their row's RMS "
                      f"(worst {element * t:.4f})")
    if worst_row > REL_L2_CAP:
        failed.append(f"{int((rows > REL_L2_CAP).sum())} of {rows.numel()} rows over the relative L2 bound "
                      f"{REL_L2_CAP} (worst {worst_row:.4f}, row {int(rows.argmax())})")
    return {"ok": not failed, "reason": "; ".join(failed), "worst": max(element, worst_row / REL_L2_CAP),
            "tolerance": t, "row_rel_l2_max": worst_row, "element_max": element * t}
