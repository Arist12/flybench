"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): MXFP8 batched GEMM, DeepSeek-V4.1-Flash's grouped `wo_a`
output projection.

`out[m, g, n] = sum_k (x[m, g, k] * 2^(xs[m, g, k // 32] - 127)) * (w[g, n, k] * 2^(ws[g, n // 32, k // 32] - 127))`:
fp8 e4m3fn codes, e8m0 scale bytes (1x32 activation groups along K, 32x32 weight blocks), fp32 accumulation, bf16
out.

The stock is aiter's `aiter/ops/flydsl/batched_gemm_a8w8_gfx950.py::run_bmm_a8w8_mxfp8_gfx950` (kernel
`kernels/bmm_a8w8_mxscale_gfx950.py`; rows that name the persistent 4-wave MXFP8 GEMM run
`gemm_a8w8_mxfp8_4wave.py` and `kernels/mxfp8_gemm_4wave.py`) at aiter commit 7a8a0a37, under `kernels/aiter/` in
FlyDSL's tree (imports rewritten only). It is launched with the kernelName aiter's tuned table
(`kernels/aiter/_deps/configs/model_configs/dsv4_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv`, gfx950,
256 CUs, 32x32 blocks) gives the shape: the exact M, then aiter's two padded-M levels, as aiter's
`batched_gemm_a8w8_mxscale_bpreshuffle` looks it up; a row of another library (OPUS) or no row passes no name and the
runner's own heuristic picks. That entry is what vLLM's `rocm_dsv41_mxfp8_wo_a_bmm` calls on MI355X. One stock fix
rides on the port: the 4-wave batched path always reads the row-major activation scales itself (aiter reorders them
with a Triton kernel once its tiles exceed one round), so every kernel of a call is FlyDSL's.

Shape keys: `G` head groups on the rank (8 at TP1, 4 at TP2, 2 at TP4), `M` rows (decode: target-verify steps 6 rows a
request, draft steps 5; prefill: the step's tokens), `N` 1024 (o_lora_rank), `K` 4096 (a group's input width),
`dtype` the output, bf16. The weight is preshuffled (16, 16) per group, as aiter's `shuffle_weight` and vLLM's loader
leave it.

Trusted task layer: inputs, the reference, the bound, the fp32 eager baseline, the stock adapter and production's
kernel. Loaded by path by the worker and the oracle.
"""

import functools
from pathlib import Path

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float32

FP8 = torch.float8_e4m3fn
OUT = {"bf16": torch.bfloat16}
XBLOCK = 32  # activation scale group along K
WBLOCK = 32  # weight scale block edge (this task's format)
FP8_MAX = 448.0
CSV = "_deps/configs/model_configs/dsv4_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv"


def problem(shape):
    """(G, M, N, K) as the kernel runs them."""
    return int(shape["G"]), int(shape["M"]), int(shape.get("N", 1024)), int(shape.get("K", 4096))


def output_specs(shape):
    G, M, N, _ = problem(shape)
    return {"out": ((M, G, N), OUT[shape.get("dtype", "bf16")])}


# ---- inputs -----------------------------------------------------------------------------------------------------


def _values(lead, rows, cols, gen, device):
    """Standard-normal values [lead, rows, cols] (D11, F2)."""
    return torch.randn((lead, rows, cols), generator=gen, device=device, dtype=torch.float32)


def _e8m0_quant(blocks):
    """MXFP8 codes and e8m0 bytes of `blocks` [..., B] (one scale per last-dim block): scale 2^ceil(log2(amax/448))
    (aiter's default MX round mode, round up), byte = exponent + 127; a zero block gets byte 127."""
    amax = blocks.abs().amax(dim=-1)
    exp = torch.where(amax > 0, torch.ceil(torch.log2(amax / FP8_MAX)), torch.zeros_like(amax)).clamp(-127, 127)
    codes = (blocks / torch.exp2(exp)[..., None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return codes, (exp + 127).to(torch.uint8)


def quantize_act(x):
    """[M, G, K] -> fp8 [M, G, K], e8m0 [M, G, K/32] (row-major), 1x32 groups along K."""
    M, G, K = x.shape
    codes, scale = _e8m0_quant(x.view(M, G, K // XBLOCK, XBLOCK))
    return codes.view(M, G, K).contiguous(), scale.contiguous()


def quantize_weight(w):
    """[G, N, K] -> fp8 [G, N, K], e8m0 [G, N/32, K/32], 32x32 blocks."""
    G, N, K = w.shape
    b = WBLOCK
    blk = w.view(G, N // b, b, K // b, b).permute(0, 1, 3, 2, 4).reshape(G, N // b, K // b, -1)
    codes, scale = _e8m0_quant(blk)
    codes = codes.view(G, N // b, K // b, b, b).permute(0, 1, 3, 2, 4).reshape(G, N, K)
    return codes.contiguous(), scale.contiguous()


def shuffle(w):
    """aiter's shuffle_weight(w, layout=(16, 16)) on fp8 [..., N, K]: 16 rows x 16 bytes per tile, tiles in (N/16, K)
    order, per group."""
    *lead, n, k = w.shape
    v = w.reshape(-1, n // 16, 16, k // 32, 2, 16).permute(0, 1, 3, 4, 2, 5)
    return v.contiguous().view(*lead, n, k)


def unshuffle(w):
    *lead, n, k = w.shape
    v = w.reshape(-1, n // 16, k // 32, 2, 16, 16).permute(0, 1, 4, 2, 3, 5)
    return v.contiguous().view(*lead, n, k)


def make_inputs(shape, seed, device):
    """`x` [M, G, K] fp8 and `xs` [M, G, K/32] e8m0 bytes (the activation, row-major scales), `w` [G, N, K] fp8
    preshuffled (16, 16) and `ws` [G, N/32, K/32] e8m0 bytes (the weight, in the layout served)."""
    G, M, N, K = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    x, xs = quantize_act(_values(G, M, K, gen, device).permute(1, 0, 2).contiguous())
    w, ws = quantize_weight(_values(G, N, K, gen, device))
    return {"x": x, "xs": xs, "w": shuffle(w), "ws": ws}


# ---- reference ---------------------------------------------------------------------------------------------------


def _e8m0(scale, dtype):
    return torch.exp2(scale.to(dtype) - 127)


def _operands(inputs, dtype):
    """Dequantized A [M, G, K] and W [G, N, K] in `dtype` from the exact codes and scales."""
    w = unshuffle(inputs["w"])
    a = inputs["x"].to(torch.float32).to(dtype) * _e8m0(inputs["xs"], dtype).repeat_interleave(XBLOCK, dim=-1)
    ws = _e8m0(inputs["ws"], dtype).repeat_interleave(WBLOCK, dim=1).repeat_interleave(WBLOCK, dim=2)
    return a, w.to(torch.float32).to(dtype) * ws


#: The RMS scale of the last reference's inputs (the oracle computes the bound right after the reference).
_SCALE = {}


def _held(cache, tensor):
    """The value cached for `tensor`, held with the tensor itself: an address-keyed cache could hand a later input,
    allocated at a freed one's address, that input's value."""
    entry = cache.get("last")
    return entry[1] if entry is not None and entry[0] is tensor else None


def reference(inputs, shape):
    """The fp8 codes with their power-of-two e8m0 scales are exact in bf16; the batched matmul accumulates in fp32
    (Reference precision)."""
    a, w = _operands(inputs, torch.bfloat16)
    _SCALE.clear()
    _SCALE["last"] = (inputs["x"], torch.einsum("mgk,gnk->mgn", a * a, w * w).float().sqrt())
    return {"out": torch.einsum("mgk,gnk->mgn", a, w)}


def scale(inputs):
    """Each element's RMS scale sqrt(sum_k (a_mgk w_gnk)^2) of the exact bf16 operands."""
    found = _held(_SCALE, inputs["x"])
    if found is not None:
        return found
    a, w = _operands(inputs, torch.bfloat16)
    return torch.einsum("mgk,gnk->mgn", a * a, w * w).float().sqrt()


def bound(name, ref, tolerance, inputs, shape):
    """The task-layer form at the family value (F9): rtol * |ref| + atol * S, S the element's RMS magnitude
    sqrt(sum_k (a_mgk w_gnk)^2). No other constant: task.json carries the family's rtol = atol = 1e-2."""
    return float(tolerance["rtol"]) * ref.float().abs() + float(tolerance["atol"]) * scale(inputs)


def torch_eager(inputs, outputs, shape):
    a, w = _operands(inputs, torch.float32)
    outputs["out"].copy_(torch.einsum("mgk,gnk->mgn", a, w))


# ---- the stock launch: aiter's tuned-table lookup -----------------------------------------------------------------


def _next_pow2(m):
    return 1 if m <= 1 else 1 << (m - 1).bit_length()


def padded_m(m, n, level):
    """aiter's getPaddedM: level 0 rounds M up to its bucket's step, level 1 to a power of two."""
    if level == 0:
        if 0 < m < 16:
            return _next_pow2(m)
        for top, step in ((256, 16), (1024, 32), (4096, 64)):
            if m <= top:
                return (m + step - 1) // step * step
        return (m + 127) // 128 * 128
    return 8192 if (m > 8192 and n > 4096) else _next_pow2(m)


@functools.lru_cache(maxsize=None)
def _tuned(path):
    import csv

    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[(r["gfx"], int(r["cu_num"]), int(r["b"]), int(r["m"]), int(r["n"]), int(r["k"]),
                  r["w_scale_block"])] = r
    return rows


def table_path():
    """The tuned table of the tree under test (`kernels/aiter/` + CSV)."""
    import kernels.aiter

    return str(Path(kernels.aiter.__file__).parent / CSV)


def stock_kernel_name(shape, path=None, cu_num=256):
    """The kernelName aiter's lookup passes the FlyDSL runner for this shape (exact M, then the two padded-M levels,
    gfx950, 256 CUs, 32x32 weight blocks); None where the row is another library's or there is none."""
    G, M, N, K = problem(shape)
    rows = _tuned(path or table_path())
    for level in (None, 0, 1):
        m = M if level is None else padded_m(M, N, level)
        row = rows.get(("gfx950", cu_num, G, m, N, K, f"{WBLOCK}x{WBLOCK}"))
        if row is not None:
            return row["kernelName"] if row["libtype"] == "flydsl" else None
    return None


# ---- adapter -----------------------------------------------------------------------------------------------------


def prepare(shape, inputs, outputs, launch=None):
    """The stock entry and the kernelName it runs: `launch["kernel_name"]` (a name of the kernel's own launch space,
    a bar's frozen launch), else the tuned table's row for the shape."""
    from kernels.aiter.batched_gemm_a8w8_gfx950 import run_bmm_a8w8_mxfp8_gfx950

    name = (launch or {}).get("kernel_name") or stock_kernel_name(shape)
    return run_bmm_a8w8_mxfp8_gfx950, name


def run(prepared, inputs, outputs, shape):
    entry, name = prepared
    entry(inputs["x"], inputs["w"], inputs["xs"], inputs["ws"], outputs["out"], kernel_name=name)


# ---- production's kernel at its pin (run in its external environment) -------------------------------------------


def external_aiter_flydsl_bmm(shape, inputs, outputs, kernel_name):
    """Production's FlyDSL rows: aiter's `batched_gemm_a8w8_mxscale_bpreshuffle` looks up the tuned row and, for a
    FlyDSL row, runs `aiter.ops.flydsl.batched_gemm_a8w8.run_bmm_a8w8_mxfp8(x, w, xs, ws, out, kernel_name=<the
    row's kernelName>)` on a fresh output; here the same backend call with the row's kernelName (`kernel_name`, from
    bars.json) writes the task's output, the lookup done once outside the timed call."""
    from aiter.ops.flydsl.batched_gemm_a8w8 import run_bmm_a8w8_mxfp8

    def call(inputs, outputs):
        run_bmm_a8w8_mxfp8(inputs["x"], inputs["w"], inputs["xs"], inputs["ws"], outputs["out"],
                           kernel_name=kernel_name)

    return call


# merged from the other phase's task layer (D14: one task holds both)

def external_aiter_opus_bmm(shape, inputs, outputs, kernel_id, split_k):
    """Production's OPUS rows: where the tuned row's libtype is opus (32x32 blocks at G 4 from 8,192 rows),
    `batched_gemm_a8w8_mxscale_bpreshuffle` runs `aiter.ops.opus.gemm_op_a8w8.bmm_a8w8_mxscale_opus_bpreshuffle(x, w,
    xs, ws, None, dtype=bf16, kernelId=<the row's kernelId>, splitK=<the row's splitK>, group_size=32, group_n=32)`
    (aiter cfd29639 aiter/ops/batched_gemm_op_a8w8.py:398-416) on a fresh output; here the same backend call with the
    row's kernelId and splitK (`kernel_id`, `split_k`, from bars.json) writes the task's output (its `out=`), the lookup
    done once outside the timed call. The OPUS module (`module_deepgemm_opus`) is aiter cfd29639's, built in the
    external environment vllm-0dba2518-cfd29639-opus."""
    from aiter.ops.opus.gemm_op_a8w8 import bmm_a8w8_mxscale_opus_bpreshuffle

    def call(inputs, outputs):
        bmm_a8w8_mxscale_opus_bpreshuffle(inputs["x"], inputs["w"], inputs["xs"], inputs["ws"], outputs["out"],
                                          dtype=OUT[shape.get("dtype", "bf16")], kernelId=int(kernel_id),
                                          splitK=int(split_k), group_size=XBLOCK, group_n=WBLOCK)

    return call
