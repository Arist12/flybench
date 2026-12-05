"""FlyDSL bench task: MLA prefill attention in its MHA form as production calls it, one varlen call of vLLM's
chunked-context prefill: bf16, QK head dim 192 and V head dim 128, B packed requests (cu_seqlens), causal or not,
returning the log-sum-exp.

Stock: `kernels/attention/mla_prefill.py::mla_prefill_varlen`, which the stock patches add (mla-prefill,
then mla-prefill-varlen). The served case is Kimi-K3 on MI355X under vLLM (TP8: 12 query heads a rank). vLLM
8586ccbcf's ROCM_AITER_FA prefill (the Kimi-K3 recipe's MLA prefill backend) runs a prefill step's attention as
several calls of aiter's `flash_attn_varlen_func` (the opus kernel `fmha_fwd_bf16_opus` on gfx950) over the step's
packed requests: the new tokens over themselves, bottom-right causal; then the new tokens over each chunk of at most
65,536 tokens of their cached prefixes, no mask; every call returns its log-sum-exp, and `merge_attn_states` folds the
partial outputs (calibrated 2026-12-02: an earlier formulation timed one causal call of a single request over the
whole context, which production never makes). One task call is one of those calls; production's kernel runs the same
call as the
external baseline, call by call.

Trusted task layer: inputs, the fp64 reference, the PyTorch eager baseline, the adapter and production's kernel as the
external baseline. Shape keys: `B` packed requests, `M` each request's new tokens (query rows), `N` each request's
keys in this call (the new tokens themselves for a causal call, `N` >= `M`; a prefix chunk's tokens otherwise),
`causal` 2 (bottom-right per request: query i of a request attends keys 0 .. N - M + i) or 1 (none), `L` 1 (the call
returns the log-sum-exp, as every call of a step with a prefix does) or 0, `H` heads; `dtype` bf16.
"""

import math

import torch

D_QK, D_NOPE, D_ROPE, D_V = 192, 128, 64, 128
#: Keys planted per request and head in the `structured` distribution (`_plant`).
PLANTED = 16
#: Elements of a reference logits block (fp64): the reference walks query rows in blocks of this many logits.
BLOCK = 1 << 26
#: vLLM's chunked-context prefix chunk (tokens): the most keys a prefix call reads a request.
CHUNK = 65536


def problem(shape):
    B = max(int(shape.get("B", 1)), 1)
    M = max(int(shape["M"]), 1)
    causal = int(shape.get("causal", 2)) == 2
    N = max(int(shape["N"]), M if causal else 1)
    return {"b": B, "m": M, "n": N, "heads": max(int(shape.get("H", 12)), 1), "causal": causal,
            "lse": int(shape.get("L", 1)) == 1, "tq": B * M, "tk": B * N}


def output_specs(shape):
    p = problem(shape)
    out = {"out": ((p["tq"], p["heads"], D_V), torch.bfloat16)}
    if p["lse"]:
        out["lse"] = ((p["heads"], p["tq"]), torch.float32)
    return out


def _plant(query, kv, rope, p, generator):
    """Per request: give each head PLANTED keys that align with a direction its query rows lean to (`3 u` on top of
    their noise): the request's first key, the first key its first query sees past the causal limit (causal), its last
    key and random positions. Their logits are about 11 +- 4 against the bulk's N(0, 1), so they hold most of each
    row's attention and the output stays O(1) at any context length."""
    M, N, heads = p["m"], p["n"], p["heads"]
    device = query.device
    scale = 11.0 * math.sqrt(D_QK) / 3.0
    for b in range(p["b"]):
        extra = torch.randint(0, N, (PLANTED - 3,), generator=generator, device=device)
        first = N - M if p["causal"] else 0
        positions = b * N + torch.unique(torch.cat([torch.tensor([0, first, N - 1], device=device), extra]))
        rows = slice(b * M, (b + 1) * M)
        for h in range(heads):
            u = torch.randn(D_QK, generator=generator, device=device)
            u = u / u.norm()
            query[rows, h] = (query[rows, h].float() + 3.0 * u).to(query.dtype)
            kv[positions, h, :D_NOPE] = (scale * u[:D_NOPE]).to(kv.dtype)
            if h == 0:  # the rope dims are shared by every head: plant them once, along head 0's direction
                rope[positions, 0] = (scale * u[D_NOPE:]).to(rope.dtype)


def make_inputs(shape, distribution, seed, device):
    """Production's operands: `q` [B M, H, 192] (the requests' new tokens, packed); the key-value up-projection's output
    `kv` [B N, H, 128 + 128], whose second half is `v` (a strided view, as vLLM slices it), and `k` [B N, H, 192] = its
    first half with the rope dims [B N, 1, 64] broadcast over the heads (contiguous, as `torch.cat` writes it);
    `cu_seqlens_q` / `cu_seqlens_k` int32 [B + 1]. `structured`: standard normal in bf16 with planted keys (`_plant`).
    `uniform`: uniform in [-1, 1], whose outputs average to about 0 over long key sets."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    B, M, N, H = p["b"], p["m"], p["n"], p["heads"]
    if distribution == "structured":
        draw = lambda *size: torch.randn(size, generator=gen, device=device).to(torch.bfloat16)  # noqa: E731
    elif distribution == "uniform":
        draw = lambda *size: (torch.rand(size, generator=gen, device=device) * 2 - 1).to(torch.bfloat16)  # noqa: E731
    else:
        raise ValueError(f"unknown distribution {distribution!r}")
    query = draw(B * M, H, D_QK)
    kv = draw(B * N, H, D_NOPE + D_V)
    rope = draw(B * N, 1, D_ROPE)
    if distribution == "structured":
        _plant(query, kv, rope, p, gen)
    keys = torch.cat([kv[..., :D_NOPE], rope.expand(B * N, H, D_ROPE)], dim=-1)
    cu_q = torch.arange(0, B + 1, device=device, dtype=torch.int32) * M
    cu_k = torch.arange(0, B + 1, device=device, dtype=torch.int32) * N
    return {"query": query, "keys": keys, "values": kv[..., D_NOPE:], "kv": kv, "cu_seqlens_q": cu_q,
            "cu_seqlens_k": cu_k}


def _attention(inputs, shape, dtype):
    """Per request and head: query row i attends keys 0 .. N - M + i (causal) or all N, scale 192^-1/2, softmax over
    them, times V; and each row's natural-log log-sum-exp of its scaled logits. By blocks of query rows."""
    p = problem(shape)
    M, N, H = p["m"], p["n"], p["heads"]
    q, k, v = inputs["query"], inputs["keys"], inputs["values"]
    out = torch.empty((p["tq"], H, D_V), dtype=dtype, device=q.device)
    lse = torch.empty((H, p["tq"]), dtype=dtype, device=q.device)
    rows = max(1, min(M, BLOCK // N))
    for b in range(p["b"]):
        q0, k0 = b * M, b * N
        for h in range(H):
            kh, vh = k[k0:k0 + N, h].to(dtype), v[k0:k0 + N, h].to(dtype)
            for first in range(0, M, rows):
                last = min(M, first + rows)
                seen = N - M + last if p["causal"] else N
                logits = (q[q0 + first:q0 + last, h].to(dtype) @ kh[:seen].T) * D_QK ** -0.5
                if p["causal"]:
                    limit = N - M + torch.arange(first, last, device=q.device)
                    logits.masked_fill_(torch.arange(seen, device=q.device)[None, :] > limit[:, None], float("-inf"))
                lse[h, q0 + first:q0 + last] = torch.logsumexp(logits, dim=-1)
                out[q0 + first:q0 + last, h] = torch.softmax(logits, dim=-1) @ vh[:seen]
                del logits
    return out, lse


def reference(inputs, shape):
    out, lse = _attention(inputs, shape, torch.float64)
    return {"out": out, "lse": lse} if problem(shape)["lse"] else {"out": out}


#: The log-sum-exp's bound: LSE_TOL x (1 + |ref|) (natural log units) on every row. An LSE computed in fp32 from the
#: bf16 operands sits within a few 1e-6 of the fp64 one (relative); a row that drops keys moves it by log(N / kept),
#: and an LSE in log2 by (1 - ln 2) |ref|; the merge weighs two partials by exp(lse difference), so 1e-3 keeps the
#: merged output within the output's own bound.
LSE_TOL = 1e-3


def bound(name, ref, tolerance, inputs, shape):
    """`out`: per element `t (|ref| + rms / 2)`, `t` the task.json tolerance and `rms` the RMS of the element's
    request's and head's values over its keys: relative where the output is large, the scale of what attention
    averages where it is not. `lse`: `LSE_TOL (1 + |ref|)`."""
    if name == "lse":
        return LSE_TOL * (1.0 + ref.abs())
    p = problem(shape)
    values = inputs["values"]
    rms = torch.empty((p["tq"], p["heads"], 1), dtype=torch.float64, device=values.device)
    for b in range(p["b"]):
        part = values[b * p["n"]:(b + 1) * p["n"]].double()
        rms[b * p["m"]:(b + 1) * p["m"]] = part.square().mean(dim=(0, 2)).sqrt()[None, :, None]
    return float(tolerance) * (ref.abs() + rms / 2)


def torch_eager(inputs, outputs, shape):
    out, lse = _attention(inputs, shape, torch.float32)
    outputs["out"].copy_(out)
    if "lse" in outputs:
        outputs["lse"].copy_(lse)


def prepare(shape, inputs, outputs, launch=None):
    from kernels.attention.mla_prefill import mla_prefill_varlen

    return mla_prefill_varlen


def run(prepared, inputs, outputs, shape):
    p = problem(shape)
    prepared(outputs["out"], inputs["query"], inputs["keys"], inputs["values"], inputs["cu_seqlens_q"],
             inputs["cu_seqlens_k"], p["m"], p["n"], causal=p["causal"], softmax_scale=D_QK ** -0.5,
             lse=outputs.get("lse"))


def external_aiter_flash_attn_varlen(shape, inputs, outputs):
    """Production's call: aiter's `flash_attn_varlen_func` on the same packed requests (cu_seqlens; max_q_len M,
    max_kv_len N; the layer's scaling 192^-1/2; the shape's causal flag; `return_lse` where the shape returns it), as
    vLLM's ROCM_AITER_FA chunked-context prefill makes each of its calls (vllm 8586ccbcf
    `_run_prefill_context_chunk_fa` / `_run_prefill_new_tokens_fa`). On gfx950 at bf16, QK 192 / V 128 aiter routes it
    to the opus kernel `fmha_fwd_bf16_opus`; the environment holds the aiter of the configuration's pin. The returned
    log-sum-exp ([H, total_q] fp32) is the call's `lse` output."""
    from aiter import flash_attn_varlen_func

    p = problem(shape)

    def call(staged, outputs):
        got = flash_attn_varlen_func(staged["query"], staged["keys"], staged["values"], staged["cu_seqlens_q"],
                                     staged["cu_seqlens_k"], p["m"], p["n"], softmax_scale=D_QK ** -0.5,
                                     causal=p["causal"], return_lse=p["lse"], out=outputs["out"])
        if p["lse"]:
            lse = got[1] if isinstance(got, tuple) else None
            if lse is None or tuple(lse.shape) not in ((p["heads"], p["tq"]), (p["tq"], p["heads"])):
                raise RuntimeError(f"flash_attn_varlen_func returned no [H, total_q] log-sum-exp: "
                                   f"{None if lse is None else tuple(lse.shape)}")
            outputs["lse"] = lse if tuple(lse.shape) == (p["heads"], p["tq"]) else lse.t()

    return call
