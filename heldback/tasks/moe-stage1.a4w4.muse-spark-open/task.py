"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): MXFP4 MoE stage 1, MX fp4 tokens x MX fp4 gate/up experts.

`out[t, s, :] = act(g, u)` with `[g | u] = dequant(a[t]) @ dequant(W1[e])^T`, `e` the expert of route `(t, s)`,
the gate rows of W1 first and the up rows second (aiter's `gate_mode="separated"`, the order Quark checkpoints
store). `act` is SiLU, `silu(g) * u`, unless the shape states `act` 2: Kimi's SiTUv2, `4 tanh(g / 4) sigmoid(g) *
25 tanh(u / 25)`, or `act` 3: MiniMax-M3.1-Flash's SwiGLU-OAI (aiter's `swiglu`), `g' sigmoid(1.702 g') (u' + 1)`
with `g' = min(g, 7)` and `u' = clamp(u, -7, 7)`.

The stock is aiter's `aiter/ops/flydsl/moe_kernels.py::flydsl_moe_stage1` (kernel `kernels/mixed_moe_gemm_2stage.py`)
with `a_dtype="fp4"`, in FlyDSL's tree as `kernels/aiter/moe_kernels.py` (stock patch aiter-flydsl-7a8a0a37), which
serves stage 1 of every MoE layer of GLM-5.3 MXFP4 at TP4 EP4, Qwen3.5-397B MXFP4 at TP2 and TP4 and
Qwen3.8-Flash-Next MXFP4 under SGLang (InferenceX's MI355X AgentX recipes; captures: 948K, 2.21M, 131K and 248K calls,
target and draft model), and GLM-5.3 MXFP4 TP8's prefill (aiter's glm5 a4w4 table; its decode runs the MXMOE gemm1),
and Kimi-K3 / Kimi-K3.1-Pro under vLLM (aiter's kimik3_a4w4 table, the same rows at amd-aiter 0.1.28.post1,
0.1.29.post1 and 98237ce4: 896 routed experts and no shared one, top 16, K 3584, N 384 on a TP8 rank, SiTUv2, sorted
fp4, at 65-1,024 tokens; the Kimi-K3.1-Pro vLLM AgentX capture's calls), and, for the models added on 12-04 (derived
shapes, no capture): MiniMax-M3.1-Flash at TP4 from 256 tokens under SGLang (InferenceX's image) and ATOM (padded 512
only), Muse Spark Open's a4w4 prefill and widest verify steps under SGLang (TP8 EP8, TP4 EP4) and every expert call
under vLLM's expert parallelism (TP8 EP8, each route its own row, `expand`) and from 128 rows under its plain TP (TP8
EP1, each route its own row, topk 1), and Qwen4-35B-A3B under vLLM at TP1 (verify
steps above the monokernel's 16 rows, the MTP draft and prefill). Inputs are made in the layouts production
feeds it, in plain torch, so neither the oracle nor the reference imports the tree under test: tokens are MX fp4
(e2m1, two codes a byte, one e8m0 scale per 32 values) in token order, their scales sorted into the routed-row tile
layout `fused_dynamic_mxfp4_quant_moe_sort` writes; experts are MX fp4 shuffled as SGLang's Quark MoE loader shuffles
them on gfx950 (`shuffle_weight(w, (16, 16))`, scales `e8m0_shuffle`); routes are sorted in `moe_sorting`'s format,
with an expert mask on an EP rank. The reference dequantizes exactly those codes and scales and computes in fp32.

D11: the routes are the top-k of standard-normal router logits, never a recorded serving profile. A shape with
`shared` 0 (a model whose shared expert, if any, runs outside this kernel: Qwen4-35B-A3B under vLLM,
MiniMax-M3.1-Flash, Muse Spark Open) routes all its slots to distinct routed experts of the model's `E * ep`, this
rank holding routed experts `0 .. E - 1`. A shape with `expand` > 1 is vLLM's Muse Spark Open
expert-parallel call (each route its own row, `expand` rows a token): every row routes `topk - 1` routed experts, a
token's `expand` rows distinct ones, and a sentinel expert in its last slot, `E * ep`, which no rank owns (aiter's
expert mask drops it; the model's expert count is `E * ep + 1`, 257).

EP (`ep` > 1): the shape is one rank's view. Each token picks `topk - 1` of the `(E - 1) * ep` routed experts of
the whole model plus the shared expert; this rank (rank 0) holds routed experts `0 .. E - 2` and the shared expert
as its expert `E - 1`, and runs only the routes that land on them, as SGLang's GLM-5.3 TP4 EP4 does (EP4: 65 local
experts of 257, top 9, about 3 local routes a token). The rows of the other routes are left as they are: production
never reads them, and the scored output starts as NaN there, as the evaluator fills every output.

The epilogue is the shape's `dtype`, production's at that launch (the captures' `out_dtype` and
`v2_output_layout`): `bf16` in token order `[M, topk, N]` (GLM-5.3's verify steps of 72 rows and more and its prefill
graphs of 1-4 tokens, every stage-1 call of Qwen3.5 TP4 and Qwen3.8-Flash-Next); `fp4`, the MX fp4 quantization
production fuses into the epilogue (packed e2m1 codes `[M, topk, N / 2]` in token order, one e8m0 scale per 32 values,
the scales in the routed-row tile layout by sorted row, the buffer `flydsl_moe_stage1` allocates and returns; GLM-5.3's
steps of 5-64 rows); `fp4-sorted`, the same with the codes in sorted-row order `[rows, N / 2]`
(`v2_output_layout`: GLM-5.3's eager prefill, every Qwen3.5 TP2 call, GLM-5.3 TP8's prefill). The oracle decodes
codes and scales (`decode`) and compares the values with the reference; the bound adds the format's rounding to the
accumulation's. On an EP rank a route another rank owns has no row: its codes must stay as the evaluator filled them.

The stock copies the A tile asynchronously, as production does (fused_moe passes `use_async_copy=True`): at aiter
7a8a0a37 the kernel waits for the A copy before the barrier that hands its LDS buffer to the other waves, and every
compile-time key the task reaches compiles free of the stage-1 race's pattern (`ASYNC_UNSAFE`, empty). A key found
to leave an A copy in flight at a barrier goes in `ASYNC_UNSAFE` and copies synchronously.

Trusted task layer: shapes and inputs, the fp32 reference, the PyTorch-eager baseline, the adapter that calls
the entry point of the tree under test and the element-wise bound. Loaded by path by the worker and the oracle.

Shape keys: `M` tokens, `E` this rank's experts (the shared expert, the last, included), `topk` slots a token routes
(the shared slot, the last, included), `ep` EP ranks (1: every expert is local), `K` model dim (a multiple of 512:
two K waves of 256-wide steps), `N` inter dim (a multiple of 128), `dtype` (the epilogue: `bf16`, `fp4` or
`fp4-sorted`), `act` where it is not SiLU (2: SiTUv2, 3: SwiGLU-OAI; absent: 1), `shared` 0 where no shared expert
is fused (absent: 1), `expand` for vLLM's Muse expert-parallel rows (absent: 1), and `table`
where a layer's deployments dispatch it differently (the launch table of the named deployment, `_LAUNCHES`).
"""

import importlib
import json
import math

import torch
import torch.nn.functional as F


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

#: SiTUv2's betas (Kimi-K3 / K3.1-Pro, as aiter.moe-stage1-fp8xfp4 and aiter.moe-gemm1-mxmoe-a4w4 run them).
SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0
ACTS = {1: "silu", 2: "situv2", 3: "swiglu"}
#: SwiGLU-OAI's sigmoid slope and clamp (MiniMax-M3.1-Flash: config swiglu_alpha 1.702, swiglu_limit 7.0; aiter's
#: `swiglu`, whose limit production passes as 7).
SWIGLU_ALPHA, SWIGLU_LIMIT = 1.702, 7.0

#: Each epilogue (the shape's `dtype`): production's `out_dtype` and whether the codes are in sorted-row order
#: (`v2_output_layout`).
EPILOGUES = {"bf16": ("bf16", False), "fp4": ("fp4", False), "fp4-sorted": ("fp4", True)}
#: The MX fp4 epilogue's scale: the e8m0 code of the 32 values' absolute maximum rounded to a power of two (a mantissa
#: of 1.5 or more rounds up), less this headroom, so the largest code stays below 1.5 x 2^2 = 6 (no value clips).
FP4_HEADROOM = 2
#: The byte the evaluator fills a uint8 output with (the type's minimum + 7).
SENTINEL = 7
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_RMS = math.sqrt(sum(v * v for v in _FP4_VALUES) / 16)
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def shared_of(shape):
    """1 where the shape's last expert is a shared expert in every token's last slot (the default), 0 where every
    expert is routed (`shared` 0)."""
    shared = int(shape.get("shared", 1))
    if shared not in (0, 1):
        raise ValueError(f"shared must be 0 or 1, not {shared}")
    return shared


def sentinel_of(shape):
    """(sentinel, expand): with `expand` > 1 (vLLM's Muse expert-parallel call) a token's routes take `expand`
    consecutive rows and every row's last slot is a sentinel expert no rank owns; (0, 1) by default."""
    expand = int(shape.get("expand", 1))
    sentinel = int(expand > 1)
    if expand < 1 or (sentinel and shared_of(shape)):
        raise ValueError(f"expand {expand}: rows with a sentinel slot need `shared` 0")
    return sentinel, expand


def model_experts(experts, ep, shared, sentinel=0):
    """The whole model's expert count: `E - shared` routed experts on each of `ep` ranks, plus the shared one, plus a
    sentinel."""
    return (experts - shared) * ep + shared + sentinel


def dims(shape):
    """(M, E, topk, ep, K, N) as the kernel runs them."""
    model = max(512, _up(shape["K"], 512))
    inter = max(128, _up(shape["N"], 128))
    ep = max(1, int(shape.get("ep", 1)))
    shared = shared_of(shape)
    sentinel, expand = sentinel_of(shape)
    experts = max(2, int(shape["E"]))
    topk = max(1 + shared + sentinel, min(int(shape["topk"]), model_experts(experts, ep, shared) + sentinel))
    topk = min(topk, model_experts(experts, ep, shared) + sentinel)
    if sentinel and (int(shape["M"]) % expand or expand * (topk - 1) > model_experts(experts, ep, shared)):
        raise ValueError(f"M {shape['M']} rows are not whole tokens of {expand} rows, or a token's routes outnumber "
                         f"the experts")
    return int(shape["M"]), experts, topk, ep, model, inter


def act_of(shape):
    """The shape's activation: 1 SiLU (no `act`), 2 SiTUv2, 3 SwiGLU-OAI."""
    act = int(shape.get("act", 1))
    if act not in ACTS:
        raise ValueError(f"unknown activation {act}")
    return act


#: Production's launch at a model's layer (the captures' flydsl_moe_stage1 calls, aiter 285579b6 and acf8fdf9
#: dispatch, or the tuned table it reads), by aiter's padded token count (`get_padded_M`): (largest padded M, block_m,
#: tile_n, k_wave, waves_per_eu, b_nt, xcd_swizzle). Keyed by (K, N, E, topk, ep), plus the shape's `table` where a
#: layer's deployments dispatch it differently; any other layer takes `_DEFAULT`,
#: the tiles the dispatcher picks where it has no tuned row (what Qwen3.5 TP4 and Qwen3.8-Flash-Next ran in every
#: bucket).
#: The dispatcher's FlyDSL fallback tiles where no tuned row matches (aiter's fused_moe heuristic, the same from
#: 0.1.24.post1 to 285579b6): what `_DEFAULT` below runs.
_DEFAULT_ROWS = ((1024, 32, 128, 1, 2, 2, 0), (2048, 64, 128, 1, 3, 0, 0), (8192, 128, 128, 1, 2, 0, 0),
                 (1 << 30, 64, 128, 1, 4, 0, 0))
_LAUNCHES = {
    (6144, 2048, 65, 9, 4): (  # GLM-5.3 MXFP4 TP4 EP4: verify graphs, prefill graphs, eager prefill
        (1024, 32, 128, 1, 2, 2, 0), (2048, 64, 128, 1, 3, 0, 0), (8192, 128, 128, 1, 2, 0, 0),
        (16384, 64, 128, 1, 3, 0, 0), (1 << 30, 128, 128, 1, 1, 0, 0)),
    (4096, 512, 513, 11, 1): (  # Qwen3.5-397B MXFP4 TP2: tuned rows in every bucket
        (4, 32, 64, 1, 2, 2, 0), (8, 32, 64, 1, 4, 2, 0), (32, 32, 64, 2, 4, 2, 4), (64, 32, 64, 2, 4, 2, 0),
        (512, 32, 64, 1, 3, 2, 0), (1024, 32, 64, 2, 3, 2, 0), (2048, 64, 64, 1, 4, 2, 0),
        (4096, 128, 64, 1, 4, 2, 0), (8192, 64, 64, 1, 4, 0, 0), (1 << 30, 64, 128, 1, 2, 0, 0)),
    # GLM-5.3 MXFP4 TP8 (InferenceX, derived; no capture): aiter's configs/model_configs/glm5_fp4_tuned_fmoe.csv,
    # identical at 285579b6 and 98237ce4, every row with the fp4 epilogue in sorted-row order. Padded M 4-128 run the
    # MXMOE gemm1 (flydsl_mxmoe_g1_a4w4_*), not this kernel; the stock takes the 2-token row there.
    (6144, 256, 257, 9, 1): (
        (1, 32, 32, 4, 1, 2, 0), (128, 32, 32, 4, 2, 0, 0), (256, 32, 64, 2, 3, 2, 0), (512, 32, 64, 2, 4, 2, 0),
        (1024, 64, 64, 1, 3, 2, 0), (2048, 64, 128, 1, 4, 0, 4), (8192, 64, 128, 1, 3, 0, 4),
        (16384, 64, 128, 1, 2, 0, 4), (1 << 30, 128, 128, 1, 2, 0, 0)),
    # Kimi-K3 / Kimi-K3.1-Pro MXFP4 TP8 under vLLM (SiTUv2): aiter's configs/model_configs/kimik3_a4w4_tuned_fmoe.csv,
    # identical at 98237ce4, amd-aiter 0.1.28.post1 (InferenceX's image) and 0.1.29.post1 (vLLM nightly), every row
    # with the fp4 epilogue in sorted-row order behind a layout stage 2; the Kimi-K3.1-Pro vLLM AgentX capture ran
    # these at 128, 256 and 1,024. Padded M 1-64, 512 and from 2,048 run the MXMOE gemm1 (aiter.moe-gemm1-mxmoe-a4w4),
    # not this kernel; the stock takes the nearest row there.
    (3584, 384, 896, 16, 1): (
        (128, 32, 64, 2, 4, 2, 0), (256, 32, 64, 2, 3, 2, 0), (1 << 30, 32, 128, 1, 4, 2, 0)),
    # Qwen3.8-2.4T-A95B MXFP4 TP8 under SGLang (the cookbook cell; no capture): aiter 285579b6's
    # configs/model_configs/qwen3_8_2400b_fp4_tuned_fmoe.csv (E 513, top 11), every row from 32 tokens with the fp4
    # epilogue in sorted-row order behind a layout stage 2. Padded M 1-16 run aiter's asm one-stage kernel
    # (fmoe_bf16_pertokenMXfp4_g1u1), not this kernel; the stock takes the 32-token row there.
    (8192, 256, 513, 11, 1): (
        (512, 32, 32, 2, 3, 2, 0), (1024, 32, 32, 2, 4, 2, 0), (2048, 64, 64, 1, 3, 2, 0),
        (4096, 128, 128, 1, 3, 2, 0), (8192, 64, 128, 1, 2, 0, 4), (16384, 128, 128, 1, 3, 0, 4),
        (1 << 30, 64, 128, 1, 3, 0, 4)),
    # MiniMax-M3.1-Flash at TP4 (128 routed experts, top 4, K 6144, N 768 a rank, SwiGLU-OAI; the shared expert runs
    # outside this kernel): aiter's fused MoE takes MX fp4 tokens from 256 rows (Swiglu with separated gates; below
    # that, bf16 tokens on the a16w4 kernels). Its deployments dispatch differently (`table`):
    # - SGLang, InferenceX's image 2d74f6ea (aiter acf8fdf9): SGLang's own minimax_m31_tp4_mxfp4_tuned_fmoe.csv, every
    #   row with the fp4 epilogue in sorted-row order behind flydsl_moe2_layout;
    (6144, 768, 128, 4, 1, "sgl"): (
        (256, 32, 64, 2, 3, 2, 0), (512, 32, 128, 1, 3, 2, 0), (1024, 64, 128, 1, 3, 2, 0), (2048, 64, 128, 1, 3, 0, 0),
        (4096, 64, 128, 1, 2, 0, 4), (16384, 64, 128, 1, 3, 0, 4), (1 << 30, 128, 128, 1, 2, 0, 4)),
    # - ATOM, InferenceX's image 57c08153 (aiter a485545d3): aiter's minimax_m3_fp4_tuned_fmoe.csv runs this kernel at
    #   padded M 512 only (256 and from 1,024 its rows run the MXMOE gemm1, the moe-gemm1 task).
    (6144, 768, 128, 4, 1, "atom"): ((1 << 30, 32, 128, 1, 4, 2, 0),),
    # - the vLLM recipe's Quark checkpoint (image ae868121, aiter 0.1.26): no tuned row, the dispatcher's FlyDSL
    #   fallback (fused_moe.py:4315-4322), its defaults with the bf16 epilogue.
    (6144, 768, 128, 4, 1, "vllm"): _DEFAULT_ROWS,
    # Muse Spark Open (no shared expert, top 8, K 4096 and N 4096 behind its expert pooler) at TP8 EP8 and TP4 EP4 under
    # SGLang, InferenceX's image d231181d: run_a4w4's own launch (rocm_muse_spark/mxfp4_moe.py): routing block 32 up to
    # 1,024 rows, else 64; tile_n 128, 3 waves per EU, flydsl_moe_stage1's default b_nt 0; the fp4 epilogue in token order.
    (4096, 4096, 32, 8, 8): ((1024, 32, 128, 1, 3, 0, 0), (1 << 30, 64, 128, 1, 3, 0, 0)),
    (4096, 4096, 64, 8, 4): ((1024, 32, 128, 1, 3, 0, 0), (1 << 30, 64, 128, 1, 3, 0, 0)),
    # Qwen4-35B-A3B under vLLM at TP1 (image qwen4 f0b1907a: aiter cfd29639 with the qwen4 tuned tables; 256 routed
    # experts, top 8, the shared expert outside): the dispatcher's defaults, but at padded M 8192 the qwen4 table's row
    # (qwen4_35b_a3b_a4w4_tuned_fmoe.csv, the fp4 epilogue in sorted-row order behind flydsl_moe2_layout).
    (2048, 512, 256, 8, 1): (
        (1024, 32, 128, 1, 2, 2, 0), (2048, 64, 128, 1, 3, 0, 0), (4096, 128, 128, 1, 2, 0, 0),
        (8192, 64, 128, 1, 4, 0, 0), (1 << 30, 64, 128, 1, 4, 0, 0)),
    # Muse Spark Open under vLLM's plain-TP strategy (TP8 EP1, image 1fe0f5f2: amd-aiter 0.1.24.post1 with the image's
    # muse_spark_mxfp4_tuned_fmoe.csv): every route its own row, topk 1 over all 256 experts, N 512. The CSV's rows at
    # padded M 1,024, 2,048, 4,096 and 32,768 (from 32,768 rows aiter pads to 32,768) with the fp4 epilogue in
    # sorted-row order behind flydsl_moe2_layout; the dispatcher's defaults at the others (padded M 8-64 run the asm
    # one-stage kernel, the moe.a16w4 task).
    (4096, 512, 256, 1, 1): (
        (512, 32, 128, 1, 2, 2, 0), (1024, 32, 128, 1, 3, 2, 0), (2048, 32, 128, 1, 1, 2, 0),
        (4096, 32, 128, 1, 2, 2, 0), (8192, 128, 128, 1, 2, 0, 0), (16384, 64, 128, 1, 4, 0, 0),
        (1 << 30, 128, 128, 1, 1, 2, 0)),
}
_DEFAULT = _DEFAULT_ROWS


#: The compile-time keys, (K, N, E, topk, act, dtype, block_m, tile_n, k_wave, waves_per_eu, b_nt, xcd_swizzle) with
#: tile_k 256 and gate_mode separated, whose compiled K loop leaves an A copy (an LDS DMA) in flight at a barrier, the
#: pattern of the stage-1 race: the stock copies A synchronously there and a launch may not ask for the asynchronous
#: copy. None at aiter 7a8a0a37 on the pinned FlyDSL release (gfx950): its K loop waits for the copy before the
#: half-step barrier, and the ISA of every key the task reaches (each timed and held-out shape at the stock's launch,
#: each baseline launch, 33 keys) has no barrier with an A copy in flight, where aiter 98237ce4's had it in 9.
ASYNC_UNSAFE = frozenset()


def padded_m(tokens):
    """aiter's `get_padded_M` below 32,768 tokens: the next power of two."""
    return 1 << max(0, math.ceil(math.log2(max(1, tokens))))


def launch(shape):
    """The launch parameters production picks at this size, and the routing block the routes are sorted in. The
    adapter's launch; `block_m` fixes the sorted layout."""
    tokens, experts, topk, ep, model, inter = dims(shape)
    key = (model, inter, experts, topk, ep) + ((shape["table"],) if shape.get("table") else ())
    if shape.get("table") and key not in _LAUNCHES:
        raise ValueError(f"no launch table {shape['table']!r} for layer {key[:5]}")
    table = _LAUNCHES.get(key, _DEFAULT)
    bucket = padded_m(tokens)
    for top, block, tile_n, k_wave, wpe, b_nt, xcd in table:
        if bucket <= top:
            break
    if inter % tile_n:
        tile_n = 64 if inter % 128 else 128
    cfg = {"block_m": block, "tile_n": tile_n, "tile_k": 256, "k_wave": k_wave, "waves_per_eu": wpe, "b_nt": b_nt,
           "xcd_swizzle": xcd}
    if xcd_lost(shape, cfg):  # the XCD swizzle only where no tile a routing can fill is lost to the stock's remap
        cfg["xcd_swizzle"] = 0
    return cfg


launch_for = launch


def async_key(shape, cfg=None):
    """The compile-time key ASYNC_UNSAFE is keyed on, of a launch `cfg` (`launch`'s keys; the stock's by default)."""
    _, experts, topk, _, model, inter = dims(shape)
    cfg = cfg or launch(shape)
    return (model, inter, experts, topk, act_of(shape), shape["dtype"], cfg["block_m"], cfg["tile_n"], cfg["k_wave"],
            cfg["waves_per_eu"], cfg["b_nt"], cfg["xcd_swizzle"])


def async_copy(shape):
    """Whether the stock copies A asynchronously at this shape: everywhere but a schedule in ASYNC_UNSAFE."""
    return async_key(shape) not in ASYNC_UNSAFE


# ---- MX formats -------------------------------------------------------------------------------------------------


def e8m0_value(code, dtype=None):
    dtype = REF if dtype is None else dtype
    """2^(code - 127) of e8m0 bytes (code 255, NaN, is never made here). The exponent arithmetic runs in fp32/fp64;
    a float8 output dtype is cast at the end (exp2 on float8 is not implemented on the ROCm build)."""
    compute = torch.float64 if dtype == torch.float64 else torch.float32
    return torch.exp2(code.to(torch.int32).to(compute) - 127.0).to(dtype)


def rceil_e8m0(amax, max_pos):
    """The e8m0 code of ceil_pow2(amax / max_pos) (RCEIL: no value clips); 127 for amax 0."""
    ratio = (amax.to(torch.float32) / max_pos).clamp_min(2.0 ** -126)
    mantissa, exponent = torch.frexp(ratio)
    exponent = exponent - (mantissa == 0.5).to(exponent.dtype)
    code = (exponent + 127).clamp(1, 254)
    return torch.where(amax > 0, code, torch.full_like(code, 127)).to(torch.uint8)


def fp4_values(packed, dtype=None):
    dtype = REF if dtype is None else dtype
    """e2m1 codes, two per byte (low nibble first), as values: [..., C / 2] -> [..., C].

    The codes are decoded arithmetically: a float table lookup through `torch.stack(...).flatten` built two int64
    index tensors per element (16 bytes of index for one byte of code) and dominated the reference's time and memory
    on the prefill shapes. The values are identical (e2m1: exp (c >> 1) & 3, mant c & 1, sign c & 8)."""
    compute = torch.float64 if dtype == torch.float64 else torch.float32
    def e2m1(code):
        exp, mant = (code >> 1) & 3, code & 1
        value = torch.where(exp == 0, mant.to(compute) * 0.5,
                            (1.0 + 0.5 * mant.to(compute)) * torch.pow(2.0, exp.to(compute) - 1.0))
        return torch.where((code & 8) != 0, -value, value).to(dtype)
    return torch.stack((e2m1(packed & 0xF), e2m1(packed >> 4)), dim=-1).flatten(-2)


def fp4_codes(x):
    """The nearest e2m1 code of each fp32 value (|x| <= 6 after its scale), ties to the even code."""
    pos = torch.tensor(_E2M1_POS, dtype=torch.float32, device=x.device)
    mids = (pos[1:] + pos[:-1]) / 2
    mag = x.abs().clamp(max=6.0)
    index = torch.bucketize(mag, mids)
    tie = (index < 7) & (mag == mids[index.clamp(max=6)])
    index = torch.where(tie & (index % 2 == 1), index + 1, index)
    return (index + 8 * torch.signbit(x).long()).to(torch.uint8)


def quantize_mxfp4(x):
    """MX fp4 of fp32 rows [R, C] (C a multiple of 32): packed e2m1 codes [R, C / 2] and e8m0 scales [R, C / 32]."""
    rows, cols = x.shape
    blocks = x.reshape(rows, cols // 32, 32)
    code = rceil_e8m0(blocks.abs().amax(dim=-1), 6.0)
    q = fp4_codes(blocks / e8m0_value(code, torch.float32)[..., None]).reshape(rows, cols)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous(), code.contiguous()


# ---- aiter layouts --------------------------------------------------------------------------------------------


def shuffle_weight(w):
    """aiter `shuffle_weight(w, layout=(16, 16))` on fp4 bytes [E, R, K / 2]: 16-row x 32-byte tiles, each stored
    as two 16 x 16 byte halves."""
    experts, rows, cols = w.shape
    return w.view(experts, rows // 16, 16, cols // 32, 2, 16).permute(0, 1, 3, 4, 2, 5).contiguous().view(experts, rows, cols)


def unshuffle_weight(w):
    """The inverse of `shuffle_weight` on [E', R, K / 2] (any leading count of experts)."""
    experts, rows, cols = w.shape
    return w.view(experts, rows // 16, cols // 32, 2, 16, 16).permute(0, 1, 4, 2, 3, 5).contiguous().view(experts, rows, cols)


def tile_scales(dense):
    """The routed-row tile layout of e8m0 scales [R, C] (R a multiple of 32, C of 8): byte (r, c) at
    aiter::mx_scale_shuffle_idx(C, r, c), as `e8m0_shuffle`, `mxfp4_moe_sort_fwd` and the stage-1 epilogue write it."""
    rows, cols = dense.shape
    return dense.view(rows // 32, 2, 16, cols // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).contiguous().view(rows, cols)


def untile_scales(tiled):
    rows, cols = tiled.shape
    return tiled.view(rows // 32, cols // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).contiguous().view(rows, cols)


def e8m0_shuffle(scale):
    """aiter `e8m0_shuffle` on e8m0 bytes [R, C]: rows padded to 256 and columns to 8 with 127 (x1), tiled."""
    rows, cols = scale.shape
    padded = torch.full((_up(rows, 256), _up(cols, 8)), 127, dtype=torch.uint8, device=scale.device)
    padded[:rows, :cols] = scale
    return tile_scales(padded)


def local_experts(global_ids, experts, ep, shared=1):
    """Each route's expert on this rank (rank 0), -1 where another rank owns it."""
    routed = (experts - shared) * ep
    ids = global_ids.long()
    local = torch.where(ids < experts - shared, ids, torch.full_like(ids, -1))
    if not shared:
        return local
    return torch.where(ids == routed, torch.full_like(ids, experts - 1), local)


def sort_routes(global_ids, topk_weights, experts, ep, block, shared=1, sentinel=0):
    """moe_sorting's buffers on this rank (aiter's layout, with `expert_mask` when ep > 1): the routes of each local
    expert in token order, padded to whole blocks; ids pack `slot << 24 | token`, padding `topk << 24 | M`; one local
    expert id per block (-1 past the used ones); `num_valid` = [rows in used blocks, M]. The buffers are sized for
    the whole model's expert count, as production sizes them."""
    tokens, topk = global_ids.shape
    device = global_ids.device
    local = local_experts(global_ids, experts, ep, shared).reshape(-1)
    token = torch.arange(tokens, device=device).repeat_interleave(topk)
    slot = torch.arange(topk, device=device).repeat(tokens)
    keep = local >= 0
    local, token, slot, weight = local[keep], token[keep], slot[keep], topk_weights.reshape(-1)[keep]
    counts = torch.bincount(local, minlength=experts)
    padded = (counts + block - 1) // block * block
    start = torch.cumsum(padded, 0) - padded
    order = torch.argsort(local * tokens + token)
    expert = local[order]
    dest = start[expert] + torch.arange(expert.numel(), device=device) - (torch.cumsum(counts, 0) - counts)[expert]
    size = _up(tokens * topk + model_experts(experts, ep, shared, sentinel) * block - topk, block)
    ids = torch.full((size,), (topk << 24) | tokens, dtype=torch.int32, device=device)
    ids[dest] = ((slot[order] << 24) | token[order]).to(torch.int32)
    weights = torch.zeros(size, dtype=torch.float32, device=device)
    weights[dest] = weight[order].float()
    expert_ids = torch.full((size // block,), -1, dtype=torch.int32, device=device)
    owners = torch.repeat_interleave(torch.arange(experts, device=device), padded // block)
    expert_ids[: owners.numel()] = owners.to(torch.int32)
    valid = torch.tensor([int(padded.sum()), tokens], dtype=torch.int32, device=device)
    return ids, weights, expert_ids, valid


def sorted_scales(per_row, ids, valid, tokens, topk_rows, rows_to=32):
    """The e8m0 scales of each valid sorted row (of its token, or of its (token, slot) when the scales are per
    route), zero elsewhere, in the routed-row tile layout; rows padded to `rows_to`, columns to 8."""
    rows = _up(ids.numel(), rows_to)
    cols = _up(per_row.shape[1], 8)
    dense = torch.zeros((rows, cols), dtype=torch.uint8, device=per_row.device)
    used = int(valid[0])
    info = ids[:used].long()
    token, slot = info & 0xFFFFFF, info >> 24
    keep = token < tokens
    src = token * topk_rows + slot if topk_rows > 1 else token
    dense[torch.arange(used, device=ids.device)[keep], : per_row.shape[1]] = per_row[src[keep]]
    return tile_scales(dense)


# ---- inputs -----------------------------------------------------------------------------------------------------


def _values(size, generator, device):
    """Token activations: one standard-normal draw (D11)."""
    return torch.randn(size, generator=generator, device=device, dtype=torch.float32)


def routing(tokens, experts, topk, ep, generator, device, shared=1, sentinel=0, expand=1):
    """Each token's `topk - 1` distinct routed experts of the model's `(E - 1) * ep`, the top-k of standard-normal
    router logits, and the shared expert in its last slot with weight 1; ids in the model's numbering (the shared
    expert is `(E - 1) * ep`). With `shared` 0, `topk` distinct routed experts of the model's `E * ep` and no shared
    slot; with `sentinel` 1, each token's routes are spread over `expand` consecutive rows of `topk - 1` routed
    experts plus the sentinel expert `E * ep` (weight 1) in the last slot. The routed weights are positive and sum to
    1. A stable sort, not torch.topk: the worker and the oracle draw the inputs in separate processes, and topk on
    the GPU orders tied scores differently from call to call (D11: randn router logits, no recorded profile)."""
    routed = (experts - shared) * ep
    if sentinel:
        owners, picks = tokens // expand, expand * (topk - 1)
        ids, _ = routing(owners, routed + 1, picks + 1, 1, generator, device, shared=1)
        ids = ids[:, :picks].reshape(tokens, topk - 1).long()
        weights = torch.softmax(torch.rand((tokens, topk - 1), generator=generator, device=device), dim=1)
        ids = torch.cat((ids, torch.full((tokens, 1), routed, dtype=ids.dtype, device=device)), dim=1)
        weights = torch.cat((weights, torch.ones((tokens, 1), device=device)), dim=1)
        return ids.to(torch.int32), weights.float()
    score = torch.randn((tokens, routed), generator=generator, device=device)
    ids = torch.sort(score, dim=1, descending=True, stable=True).indices[:, : topk - shared].contiguous()
    weights = torch.softmax(torch.rand((tokens, topk - shared), generator=generator, device=device), dim=1)
    if shared:
        ids = torch.cat((ids, torch.full((tokens, 1), routed, dtype=ids.dtype, device=device)), dim=1)
        weights = torch.cat((weights, torch.ones((tokens, 1), device=device)), dim=1)
    return ids.to(torch.int32), weights.float()


def experts_mxfp4(experts, rows, cols, generator, device):
    """MX fp4 expert weights [E, rows, cols]: uniform e2m1 codes and e8m0 scales per (row, 32 values) at
    2^(e0 + r + j), e0 so a row's dot product with unit tokens is about 1, r ~ U{-3..3} per row (rows differ up
    to 64x), j ~ U{-1, 0, 1} per block. Made directly as codes, never as floats."""
    codes = torch.randint(0, 256, (experts, rows, cols // 2), generator=generator, device=device, dtype=torch.uint8)
    e0 = 127 - round(math.log2(_E2M1_RMS * math.sqrt(cols)))
    row = torch.randint(-3, 4, (experts, rows, 1), generator=generator, device=device, dtype=torch.int16)
    jitter = torch.randint(-1, 2, (experts, rows, cols // 32), generator=generator, device=device, dtype=torch.int16)
    scale = (e0 + row + jitter).clamp(1, 254).to(torch.uint8)
    return codes, scale.view(experts * rows, cols // 32)


def epilogue(shape):
    """(production's `out_dtype`, whether the codes are in sorted-row order) of the shape's `dtype`."""
    if shape["dtype"] not in EPILOGUES:
        raise ValueError(f"unknown epilogue {shape['dtype']!r}")
    return EPILOGUES[shape["dtype"]]


def sorted_rows(shape):
    """Rows of the sorted buffers (`sort_routes`), sized for the whole model's expert count."""
    tokens, experts, topk, ep, _, _ = dims(shape)
    block = launch(shape)["block_m"]
    return _up(tokens * topk + model_experts(experts, ep, shared_of(shape), sentinel_of(shape)[0]) * block - topk,
               block)


#: The XCDs aiter's stage-1 remap (kernels/mixed_moe_gemm_2stage_common.py, `xcd_swizzle > 0`) spreads workgroups
#: over, and the most M blocks grid.y takes before persist_m grows (moe_kernels.resolve_flydsl_grid_y_persist_m).
XCDS, GRID_Y_MAX = 8, 65535


def xcd_grid(shape, cfg):
    """(grid_x, grid_y, persist_m) the stock kernel launches with `cfg` at `shape`, as aiter's flydsl_moe_stage1
    sizes it (moe_kernels: grid_y = min(dense M blocks, the sorted buffer's blocks), persist_m keeping grid_y under
    HIP's limit; the kernel: grid_x from the gate/up width and tile_n)."""
    tokens, experts, topk = dims(shape)[:3]
    inter = dims(shape)[5]
    block = cfg["block_m"]
    rows = _up(tokens * topk + model_experts(experts, dims(shape)[3], shared_of(shape), sentinel_of(shape)[0]) * block
               - topk, block)  # sorted_rows(shape)
    grid_y = min(min(tokens * topk * block, rows) // block, rows // block)
    persist_m = max(1, -(-grid_y // GRID_Y_MAX))
    tile_n = cfg["tile_n"]
    grid_x = (2 * inter + 2 * tile_n - 1) // tile_n // 2  # gate and up separated: the kernel's grid_x
    return grid_x, -(-grid_y // persist_m), persist_m


def xcd_lost(shape, cfg):
    """The M blocks whose tiles the stock's XCD remap never runs at `shape` under `cfg`, that a routing can fill:
    the remap (`workgroup_id = (lin % 8) * (n // 8) + lin // 8`) is a bijection only when the grid's n workgroups
    are a whole number of rounds over the 8 XCDs, else the last n % 8 workgroup ids never run (below 8 workgroups,
    every one but the first; aiter#7567). A
    skipped workgroup is harmless only past the most sorted blocks a routing can fill,
    (M x topk + min(E, M x topk) x (block - 1)) // block. Empty where the swizzle is off or nothing is lost."""
    swizzle = int(cfg.get("xcd_swizzle") or 0)
    if not swizzle:
        return []
    grid_x, grid_y, persist_m = xcd_grid(shape, cfg)
    total = grid_x * grid_y
    whole = max(1, total // XCDS * XCDS) if total % XCDS else total
    tokens, experts, topk = dims(shape)[:3]
    routes, block = tokens * topk, cfg["block_m"]
    reach = (routes + min(experts, routes) * (block - 1)) // block
    lost = set()
    for skipped in range(whole, total):
        first = skipped // (swizzle * grid_x) * swizzle
        size = min(grid_y - first, swizzle)
        m_block = first + skipped % (swizzle * grid_x) % size
        lost.update(block_id for block_id in range(m_block * persist_m, (m_block + 1) * persist_m)
                    if block_id < reach)
    return sorted(lost)


def output_specs(shape):
    tokens, _, topk, _, _, inter = dims(shape)
    quant, by_row = epilogue(shape)
    if quant == "bf16":
        return {"out": ((tokens, topk, inter), torch.bfloat16)}
    rows = sorted_rows(shape)
    lead = (rows,) if by_row else (tokens, topk)
    # The scales are the buffer flydsl_moe_stage1 allocates: rows padded to 256, the N/32 groups to 8.
    return {"out": ((*lead, inter // 2), torch.uint8),
            "out_scale": ((_up(rows, 256), _up(inter // 32, 8)), torch.uint8)}


#: The host threads make_inputs runs its route sort and gathers on: the process's default (one per core, 128 on
#: MI355X's hosts) spends more on the thread pool than on these small CPU ops (a 16,384-token route sort took 0.45 s,
#: 0.04 s on 8 threads, the same values), and every timed call builds its inputs twice (the worker and the oracle).
HOST_THREADS = 8


def make_inputs(shape, seed, device):
    """`_make_inputs` on at most `HOST_THREADS` host threads, the process's count restored after."""
    held = torch.get_num_threads()
    torch.set_num_threads(min(held, HOST_THREADS))
    try:
        return _make_inputs(shape, seed, device)
    finally:
        torch.set_num_threads(held)


def _make_inputs(shape, seed, device):
    tokens, experts, topk, ep, model, inter = dims(shape)
    block = launch(shape)["block_m"]
    generator = torch.Generator(device=device).manual_seed(seed)
    shared = shared_of(shape)
    topk_ids, topk_weights = routing(tokens, experts, topk, ep, generator, device, shared, *sentinel_of(shape))
    a, a_scale = quantize_mxfp4(_values((tokens, model), generator, device))
    w1, w1_scale = experts_mxfp4(experts, 2 * inter, model, generator, device)
    # The sort and every gather by route run on the host: on an EP rank the count of local routes changes with the
    # seed, and torch picks a GPU index kernel by index size, so a call's inputs could launch a kernel the evaluator
    # never ran before its fence (a foreign kernel outside every call window).
    ids, _, expert_ids, valid = sort_routes(topk_ids.cpu(), topk_weights.cpu(), experts, ep, block, shared,
                                            sentinel_of(shape)[0])
    return {
        "a": a,
        "a1_scale": sorted_scales(a_scale.cpu(), ids, valid, tokens, 1).to(device),
        "w1": shuffle_weight(w1),
        "w1_scale": e8m0_shuffle(w1_scale),
        "sorted_token_ids": ids.to(device),
        "sorted_expert_ids": expert_ids.to(device),
        "num_valid_ids": valid.to(device),
        "a_scale_tokens": a_scale,
        "topk_ids": topk_ids,
    }


# ---- reference ---------------------------------------------------------------------------------------------------


def _tokens(inputs, shape, dtype):
    tokens, _, _, _, model, _ = dims(shape)
    a = fp4_values(inputs["a"], dtype).view(tokens, model // 32, 32)
    return (a * e8m0_value(inputs["a_scale_tokens"], dtype)[..., None]).view(tokens, model)


#: The expert weights the reference dequantizes at once, in bytes (a host sync and some twenty launches per
#: expert were most of a timed call's cost).
REFERENCE_BYTES = 1 << 30



def _concurrently(calls, device):
    """Run `calls` one after another on the current stream (each writes its own output, so the values are unchanged).

    The reference once queued them on eight CUDA streams. On this MI355X/ROCm 7.2 stack that path did
    not complete inside the oracle's 60 s reply deadline for a 16,384-token shape (a 96-matmul reference), while the
    same calls on the current stream took 1.2 s and produce the same tensors: rocBLAS on eight streams serialises
    and the stream waits add to it. Sequential is both faster here and one GPU kernel at a time."""
    for call in calls:
        call()


def _experts_w1(inputs, shape, chosen, dtype):
    """Dequantized W1 [len(chosen), 2N, K] of experts `chosen` (gate rows, then up rows), from the shuffled codes
    and scales."""
    _, _, _, _, model, inter = dims(shape)
    rows, count = 2 * inter, len(chosen)
    index = torch.tensor(chosen, dtype=torch.long, device=inputs["w1"].device)
    codes = unshuffle_weight(inputs["w1"].index_select(0, index))
    scale_rows = (index[:, None] * rows + torch.arange(rows, device=index.device)).flatten()
    scale = untile_scales(inputs["w1_scale"].index_select(0, scale_rows))[:, : model // 32]
    values = fp4_values(codes, dtype).view(count, rows, model // 32, 32)
    return (values * e8m0_value(scale, dtype).view(count, rows, model // 32, 1)).view(count, rows, model)


def _by_expert(ids):
    """The routes of `ids` [M, topk] (-1: none) grouped by expert, each expert's in the order `torch.where(ids ==
    expert)` lists them: `(expert, start, count)` per routed expert, ascending, over the routes' `tokens` and `slots`
    in that order (one host sync, the counts)."""
    order = torch.argsort(ids.flatten(), stable=True)
    counts = torch.bincount(ids.flatten() + 1).tolist()
    groups, start = [], counts[0]
    for expert, count in enumerate(counts[1:]):
        if count:
            groups.append((expert, start, count))
            start += count
    return groups, order // ids.shape[1], order % ids.shape[1]


def activation(g, u, act):
    """SiLU's `silu(g) * u` (1), SiTUv2's `4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)` (2) or SwiGLU-OAI's
    `g' sigmoid(1.702 g') (u' + 1)`, `g' = min(g, 7)`, `u' = clamp(u, -7, 7)` (3)."""
    if act == 1:
        return F.silu(g) * u
    if act == 3:
        gc, uc = g.clamp(max=SWIGLU_LIMIT), u.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
        return gc * torch.sigmoid(SWIGLU_ALPHA * gc) * (uc + 1)
    linear = SITU_LINEAR_BETA * torch.tanh(u / SITU_LINEAR_BETA)
    return SITU_BETA * torch.tanh(g / SITU_BETA) * torch.sigmoid(g) * linear


def _activation_slopes(g, u, act):
    """|d act / d g| and |d act / d u| (SwiGLU-OAI: the unclamped slopes at the clamped point, which bound the
    change across a clamp edge too)."""
    if act == 1:
        sig = torch.sigmoid(g)
        return (sig * (1 + g * (1 - sig)) * u).abs(), F.silu(g).abs()
    if act == 3:
        gc, uc = g.clamp(max=SWIGLU_LIMIT), u.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
        sig = torch.sigmoid(SWIGLU_ALPHA * gc)
        return (sig * (1 + SWIGLU_ALPHA * gc * (1 - sig)) * (uc + 1)).abs(), (gc * sig).abs()
    sig, tg = torch.sigmoid(g), torch.tanh(g / SITU_BETA)
    left = SITU_BETA * tg * sig
    right = SITU_LINEAR_BETA * torch.tanh(u / SITU_LINEAR_BETA)
    dg = ((1 - tg * tg) * sig + SITU_BETA * tg * sig * (1 - sig)) * right
    du = left * (1 - torch.tanh(u / SITU_LINEAR_BETA) ** 2)
    return dg.abs(), du.abs()


def _stage1(inputs, shape, dtype, scales=False):
    """The routes this rank runs, NaN at the others (never written): per local expert, ascending, the products
    `a[token] @ W1[expert].T` (and with `scales` their RMS sizes); the activation and its slopes run on a group of
    experts' routes at once, element by element, the same values. `dtype` is the operands' and the accumulator's:
    fp32 (`REF` under the reference), not bf16 operands, because `torch.matmul` returns bf16 for bf16 operands and
    rounds g/u before the activation, which in SiLU's tail (g about -60) moves the output by up to ~6% (F270)."""
    tokens, experts, topk, ep, model, inter = dims(shape)
    act = act_of(shape)
    a = _tokens(inputs, shape, dtype)
    groups, token, slot = _by_expert(local_experts(inputs["topk_ids"], experts, ep, shared_of(shape)))
    out = torch.full((tokens, topk, inter), float("nan"), dtype=dtype, device=a.device)
    spread = torch.zeros_like(out) if scales else None
    per = max(1, REFERENCE_BYTES // (2 * inter * model * a.element_size()))
    for at in range(0, len(groups), per):
        group = groups[at : at + per]
        w = _experts_w1(inputs, shape, [expert for expert, _, _ in group], dtype)
        ww = w * w if scales else None
        lo, hi = group[0][1], group[-1][1] + group[-1][2]
        t, s = token[lo:hi], slot[lo:hi]
        rows = a[t]
        squares = rows * rows if scales else None
        y = torch.empty((hi - lo, 2 * inter), dtype=dtype, device=a.device)
        r = torch.empty_like(y) if scales else None
        calls = []
        for index, (_, start, count) in enumerate(group):
            part = slice(start - lo, start - lo + count)
            calls.append(lambda part=part, index=index: torch.matmul(rows[part], w[index].T, out=y[part]))
            if scales:
                calls.append(lambda part=part, index=index: torch.matmul(squares[part], ww[index].T, out=r[part]))
        _concurrently(calls, a.device)
        g, u = y[:, :inter], y[:, inter:]
        out[t, s] = activation(g, u, act)
        if scales:
            rms = r.sqrt()
            dg, du = _activation_slopes(g, u, act)
            spread[t, s] = ((dg * rms[:, :inter]) ** 2 + (du * rms[:, inter:]) ** 2).sqrt()
    return (out, spread) if scales else out


def _route_rows(inputs, shape):
    """Each sorted row's route `token * topk + slot`, -1 where the row is padding."""
    tokens, _, topk, _, _, _ = dims(shape)
    ids = inputs["sorted_token_ids"].long()
    token, slot = ids & 0xFFFFFF, ids >> 24
    valid = (token < tokens) & (torch.arange(ids.numel(), device=ids.device) < int(inputs["num_valid_ids"][0]))
    return torch.where(valid, token * topk + slot, torch.full_like(ids, -1))


def _row_of_route(inputs, shape):
    """Each route's sorted row (the row its scales are stored at), -1 where no row holds it (another rank's)."""
    tokens, _, topk, _, _, _ = dims(shape)
    rows = _route_rows(inputs, shape)
    keep = rows >= 0
    out = torch.full((tokens * topk,), -1, dtype=torch.long, device=rows.device)
    out[rows[keep]] = torch.arange(rows.numel(), device=rows.device)[keep]
    return out


def _laid_out(values, inputs, shape):
    """Token-order values `[M, topk, N]` in the epilogue's layout: `[rows, N]` by sorted row for `fp4-sorted`, NaN at
    the padding rows; unchanged otherwise."""
    if not epilogue(shape)[1]:
        return values
    rows = _route_rows(inputs, shape)
    keep = rows >= 0
    out = torch.full((rows.numel(), values.shape[-1]), float("nan"), dtype=values.dtype, device=values.device)
    out[keep] = values.reshape(-1, values.shape[-1])[rows[keep]]
    return out


#: The last reference's error scales, keyed by its inputs: the oracle asks for `bound` right after `reference`.
_SPREAD = {}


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
    out, spread = _stage1(inputs, shape, REF, scales=True)
    _SPREAD.clear()
    _SPREAD["key"] = inputs["a"]
    _SPREAD["value"] = _laid_out(spread, inputs, shape)
    return {"out": _laid_out(out, inputs, shape)}


def scale(name, ref, inputs, shape):
    """Each output element's error scale: the RMS sizes sqrt(sum_k (a_k w_k)^2) of its gate and up dot products,
    carried through the activation's slopes; what an fp32 accumulation's error grows with."""
    spread = _SPREAD.get("value") if _SPREAD.get("key") is inputs["a"] else None
    return spread if spread is not None else _laid_out(_stage1(inputs, shape, REF, scales=True)[1], inputs,
                                                       shape)




def _group_amax(values):
    """Each element's 32-value group's largest magnitude (NaN as 0), the size an MX scale is made from."""
    inter = values.shape[-1]
    amax = values.abs().nan_to_num(0.0).reshape(-1, inter // 32, 32).amax(-1, keepdim=True)
    return amax.expand(-1, -1, 32).reshape(values.shape)


def _quantization_step(ref, shape):
    """One output-quantization step of the shape's epilogue (F8's q = 1), computed with the task's own quantizer:
    the MX fp4 epilogue's code and e8m0 scale of each 32-value group, or the bf16 epilogue's exact value (no step).
    No bound constant: this is the format's own rounding."""
    quant, _ = epilogue(shape)
    if quant == "bf16":
        return torch.zeros_like(ref)
    flat = ref.reshape(-1, ref.shape[-1] // 32, 32)
    headroom = FP4_HEADROOM
    code = mx_scale_code(flat.abs().nan_to_num(0.0).amax(-1), headroom)
    scale = torch.exp2(127.0 - code.float())[..., None]
    q = fp4_codes((flat.nan_to_num(0.0) * scale).reshape(-1))
    values = fp4_values(q[0::2] | (q[1::2] << 4), torch.float32).reshape(flat.shape)
    deq = values / scale
    return (deq - flat).abs().reshape(ref.shape)


def bound(name, ref, tolerance, inputs, shape):
    """The task-layer form at the family value (F9): t (|ref| + S) + one output-quantization step (q = 1, F8), S the
    element's error scale, t = 5e-2 from task.json. 1 where the reference is NaN (a route this rank does not run, or
    a padding row of the sorted layout, which the comparison requires to stay NaN)."""
    ref = ref.to(torch.float32)
    owned = ~torch.isnan(ref)
    limit = float(tolerance) * (ref.abs() + scale(name, ref, inputs, shape)) + _quantization_step(ref, shape)
    return torch.where(owned, limit, torch.ones_like(limit))


# ---- the MX fp4 epilogue ---------------------------------------------------------------------------------------


#: The outputs `decode` turns into values, and the scales it reads beside them (dumped whole even when the codes are
#: sampled).
DECODED_OUTPUTS = ("out",)
WHOLE_OUTPUTS = ("out_scale",)


def decode(name, stored, index, outputs, inputs, shape):
    """The values an MX fp4 epilogue wrote: each e2m1 code (two a byte, the low nibble first) times the e8m0 scale of
    its sorted row and 32-value group (`out_scale`, the routed-row tile layout), as production's stage 2 reads them;
    whole (`index` None, in the reference's shape) or at the sampled flat byte positions, two values each. A padding
    row of the sorted layout decodes to NaN, as the reference states it; so does a route another rank owns in token
    order whose byte still holds the evaluator's fill, and any other byte there decodes to 0, which the comparison
    rejects. A bf16 epilogue's output is its values."""
    quant, by_row = epilogue(shape)
    if quant == "bf16":
        return stored, index
    tokens, _, topk, _, _, inter = dims(shape)
    device = inputs["sorted_token_ids"].device
    scales = outputs.get("out_scale")
    if scales is None or isinstance(scales, dict):
        raise ValueError("the scales are missing or were sampled")
    scales = untile_scales(scales.to(device).view(torch.uint8))
    if by_row:
        row = torch.arange(sorted_rows(shape), device=device)
        has = _route_rows(inputs, shape) >= 0
    else:
        row = _row_of_route(inputs, shape)
        has = row >= 0
    nan = torch.tensor(float("nan"), dtype=REF, device=device)
    zero = torch.zeros((), dtype=REF, device=device)
    raw = stored.to(device).view(torch.uint8)
    if index is None:
        raw = raw.reshape(-1, inter // 2)
        code = scales[row.clamp(min=0)][:, : inter // 32]
        values = (fp4_values(raw).view(-1, inter // 32, 32) * e8m0_value(code)[..., None]).view(-1, inter)
        untouched = torch.where((raw == SENTINEL).repeat_interleave(2, dim=1), nan, zero)
        values = torch.where(has[:, None], values, nan if by_row else untouched)
        shape_out = (sorted_rows(shape), inter) if by_row else (tokens, topk, inter)
        return values.view(shape_out), None
    flat = index.to(device).long()
    lead, byte = flat // (inter // 2), flat % (inter // 2)
    values = fp4_values(raw).view(-1, 2)  # the byte's two values, low nibble first
    group = (2 * byte) // 32
    values = values * e8m0_value(scales[row[lead].clamp(min=0), group])[:, None]
    untouched = torch.where(raw == SENTINEL, nan, zero)[:, None].expand(-1, 2)
    values = torch.where(has[lead][:, None], values, nan if by_row else untouched)
    at = torch.stack((2 * flat, 2 * flat + 1), dim=1)
    return values.flatten(), at.flatten()


def mx_scale_code(amax, headroom):
    """The epilogue's e8m0 code of 32 values' largest magnitude: its float32 exponent after rounding the mantissa to
    a power of two (1.5 and up rounds up), less `headroom`, at least 0."""
    bits = amax.to(torch.float32).contiguous().view(torch.int32)
    exponent = ((bits + 0x400000) & 0x7F800000) >> 23
    return (exponent - headroom).clamp(min=0).to(torch.uint8)


def torch_eager(inputs, outputs, shape):
    tokens, experts, _, ep, _, inter = dims(shape)
    quant, by_row = epilogue(shape)
    got = _stage1(inputs, shape, torch.float32)
    owned = local_experts(inputs["topk_ids"], experts, ep, shared_of(shape)) >= 0
    if quant == "bf16":
        outputs["out"][owned] = got[owned].to(outputs["out"].dtype)
        return
    laid = _laid_out(got, inputs, shape).reshape(-1, inter // 32, 32)
    has = (_route_rows(inputs, shape) >= 0) if by_row else owned.reshape(-1)
    row = torch.arange(laid.shape[0], device=laid.device) if by_row else _row_of_route(inputs, shape)
    code = mx_scale_code(laid.abs().nan_to_num(0.0).amax(-1), FP4_HEADROOM)
    q = fp4_codes((laid.nan_to_num(0.0) * torch.exp2(127.0 - code.float())[..., None]).reshape(-1, inter))
    packed = q[:, 0::2] | (q[:, 1::2] << 4)
    outputs["out"].view(-1, inter // 2)[has] = packed[has]
    dense = torch.zeros(tuple(outputs["out_scale"].shape), dtype=torch.uint8, device=laid.device)
    dense[row[has], : inter // 32] = code[has]
    outputs["out_scale"].copy_(tile_scales(dense))


# ---- adapter -----------------------------------------------------------------------------------------------------


#: The launch keywords a production baseline may set: every launch keyword but the routing block, which fixes the
#: sorted layout the inputs are made in, plus the copy mode.
LAUNCH_KEYS = ("tile_n", "tile_k", "k_wave", "waves_per_eu", "b_nt", "xcd_swizzle", "use_async_copy")


#: Where the stock's entry is: aiter's file ported into FlyDSL's tree (stock patch aiter-flydsl-7a8a0a37), and where
#: production's own copy is in an external environment at a configuration's pin (the own-pin external).
STOCK, PRODUCTION = "kernels.aiter", "aiter.ops.flydsl"


def prepare(shape, inputs, outputs, launch=None, package=STOCK):
    """The stock entry (`package`'s: the tree's, or production's own for the own-pin external) with the launch
    `launch(shape)` picks, or with a production baseline's `launch` (its keys in LAUNCH_KEYS; `block_m`, when given,
    must be the stock's). The A copy is asynchronous, as production's, but on a schedule in ASYNC_UNSAFE, where it is
    synchronous and a launch's `use_async_copy` may not be true."""
    flydsl_moe_stage1 = importlib.import_module(f"{package}.moe_kernels").flydsl_moe_stage1

    _, _, topk, _, _, _ = dims(shape)
    quant, by_row = epilogue(shape)
    cfg = launch_for(shape)
    override = dict(launch or {})
    if override.pop("block_m", cfg["block_m"]) != cfg["block_m"]:
        raise ValueError(f"a launch's block_m must be the routing block the inputs are sorted in ({cfg['block_m']})")
    unknown = sorted(set(override) - set(LAUNCH_KEYS))
    if unknown:
        raise ValueError(f"unknown launch keys {unknown}")
    requested = override.pop("use_async_copy", None)
    cfg.update(override)
    safe = async_key(shape, cfg) not in ASYNC_UNSAFE
    if requested and not safe:
        raise ValueError(f"an asynchronous A copy leaves an A DMA in flight at {async_key(shape, cfg)} (ASYNC_UNSAFE)")
    if xcd_lost(shape, cfg):
        raise ValueError(f"xcd_swizzle {cfg['xcd_swizzle']} loses the tiles of M blocks {xcd_lost(shape, cfg)[:4]} "
                         f"to the stock's XCD remap here (its grid is not whole over 8 XCDs)")
    kwargs = {
        "topk": topk, "tile_m": cfg["block_m"], "tile_n": cfg["tile_n"], "tile_k": cfg["tile_k"], "a_dtype": "fp4",
        "b_dtype": "fp4", "out_dtype": quant, "act": ACTS[act_of(shape)], "swiglu_limit": None,
        "gate_mode": "separated",
        # Production's asynchronous A copy, but where the whole compile-time key compiles to the stage-1 race's
        # pattern (an A DMA in flight at a barrier; ASYNC_UNSAFE, empty at aiter 7a8a0a37).
        "use_async_copy": safe if requested is None else bool(requested), "k_batch": 1,
        "k_wave": cfg["k_wave"], "waves_per_eu": cfg["waves_per_eu"],
        "b_nt": cfg["b_nt"], "xcd_swizzle": cfg["xcd_swizzle"], "v2_output_layout": by_row,
    }
    if act_of(shape) == 2:  # Kimi's SiTUv2, its betas as aiter's fused MoE passes them
        kwargs.update(situ_beta=SITU_BETA, situ_linear_beta=SITU_LINEAR_BETA)
    if act_of(shape) == 3:  # MiniMax's SwiGLU-OAI, its clamp as production passes it
        kwargs.update(swiglu_limit=SWIGLU_LIMIT)
    # torch's views of the MX bytes (aiter.dtypes' own values: torch's dtype where it has one, else bytes)
    views = {"fp4": getattr(torch, "float4_e2m1fn_x2", torch.uint8),
             "e8m0": getattr(torch, "float8_e8m0fnu", torch.uint8)}
    return flydsl_moe_stage1, kwargs, views


def run(launch_, inputs, outputs, shape):
    """One call; an MX epilogue's scales are the buffer the entry allocates and returns beside the codes."""
    entry, kwargs, views = launch_
    out = outputs["out"] if kwargs["out_dtype"] == "bf16" else outputs["out"].view(views["fp4"])
    got = entry(
        inputs["a"].view(views["fp4"]), inputs["w1"].view(views["fp4"]), inputs["sorted_token_ids"],
        inputs["sorted_expert_ids"], inputs["num_valid_ids"], out,
        w1_scale=inputs["w1_scale"].view(views["e8m0"]), a1_scale=inputs["a1_scale"].view(views["e8m0"]), **kwargs,
    )
    if kwargs["out_dtype"] != "bf16":
        outputs["out_scale"] = got[1].view(torch.uint8)


# ---- external: production's own kernel at the configuration's pin -----------------------------------------------


def external_aiter_own_pin(shape, inputs, outputs, launch=None):
    """What production runs where it runs this task's kernel: aiter's `flydsl_moe_stage1` as the configuration's
    own image carries it (the external environment's aiter and FlyDSL, at the configuration's pin; the stock is aiter
    7a8a0a37's copy on the pinned FlyDSL release), through this task's own entry on the same inputs and
    outputs, with production's launch (`launch`, as `prepare` takes it: a dict or its JSON; none: the task's launch
    table) and the A copy asynchronous as production runs it everywhere (fused_moe's `_flydsl_stage1_wrapper`
    passes `use_async_copy=True`, whatever the schedule: production as run, checked like any side)."""
    global ASYNC_UNSAFE
    launch = json.loads(launch) if isinstance(launch, str) else dict(launch or {})
    cfg = launch_for(shape)
    cfg.update({key: value for key, value in launch.items() if key not in ("use_async_copy", "block_m")})
    held = ASYNC_UNSAFE
    ASYNC_UNSAFE = held - {async_key(shape, cfg)}
    try:
        made = prepare(shape, inputs, outputs, launch={**launch, "use_async_copy": True}, package=PRODUCTION)
    finally:
        ASYNC_UNSAFE = held
    return lambda staged, outs: run(made, staged, outs, shape)
