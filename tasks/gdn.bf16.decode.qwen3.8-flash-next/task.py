"""FlyDSL bench task: the gated delta rule (GDN, Gated DeltaNet linear attention) recurrence of one decode or
speculative-verify step, bf16 operands, the recurrent state in a slot pool (Qwen3.8-Flash-Next, Qwen4-35B-A3B).

Starting code: aiter's FlyDSL GDN kernels under `kernels/aiter/` (aiter commit 7a8a0a37, byte-identical at 86f6e516;
imports rewritten): `linear_attention_kernels.py` (`flydsl_gdr_decode`, `flydsl_gdr_mtp_sglang`, `flydsl_gdr_mtp`) over
`kernels/gdr_decode.py`.

Per sequence n of the step, T tokens (1 in plain decode; the draft window in verify), per value head h (k head
h // G), from the state S (V x K) the step starts from:
  g_t = -exp(A_log[h]) softplus(a_t,h + dt_bias[h])   (softplus(x) = x above 20),  beta_t = sigmoid(b_t,h)
  q, k l2-normalized over K (x / sqrt(sum x^2 + 1e-6)), q scaled by K^-1/2
  S <- exp(g_t) S;  S <- S + beta_t (v_t - S k_t) k_t^T;  o_t = S q_t
The state is f32 or bf16 in a pool `[slots, HV, V, K]` (K contiguous), kept in f32 inside a step and rounded where
stored.

Shape keys:
- `N` sequences, `T` tokens each (`E` 1: T is 1), `HK` k heads per rank, `G` v heads per k head (HV = HK G).
- `E` production's entry, which fixes where the step reads and writes states:
  1 plain decode: read slot `idx[n]`, write the final state back to it (SGLang's packed decode, vLLM's decode);
  2 SGLang target verify: read slot `idx[n]`, leave the pool unchanged, write the state after each token t to
    `snap[pos[n], t]` (a buffer of N rows, `pos` a permutation);
  3 vLLM spec decode: per-token slots `idx[n, t]`; read the state at `idx[n, acc[n] - 1]` (the last accepted token
    of the previous step), write the state after token t to `idx[n, t]`.
- `F` the state's storage: 1 bf16, 2 f32 (the engine's `--mamba-ssm-dtype`); q, k, v, a, b, dt_bias and o are bf16,
  A_log f32 (`dtype` "bf16").
Slot 0 is never live (vLLM's null block; aiter's chain kernel skips it); 4 spare slots hold states no call may touch.
"""

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64


class _Results:
    """Outputs a production entry returns, each held with the output tensor it belongs to (matched with `is`; an
    address-keyed map could hand a later output, allocated at a freed one's address, another call's result)."""

    def __init__(self):
        self.items = []

    def __setitem__(self, tensor, value):
        self.items.append((tensor, value))

    def pop(self, tensor, default=None):
        for index, (held, value) in enumerate(self.items):
            if held is tensor:
                del self.items[index]
                return value
        return default

SCENARIO = "decode"
HEAD_K = 128
HEAD_V = 128
SPARE = 4
EPS = 1e-6
SOFTPLUS_THRESHOLD = 20.0


def problem(shape):
    entry = min(3, max(1, int(shape.get("E", 1))))
    hk = min(64, max(1, int(shape.get("HK", 16))))
    group = min(8, max(1, int(shape.get("G", 3))))
    tokens = 1 if entry == 1 else min(8, max(1, int(shape.get("T", 4))))
    n = min(512, max(1, int(shape.get("N", 1))))
    live = n * tokens if entry == 3 else n
    return {"n": n, "t": tokens, "hk": hk, "hv": hk * group, "group": group, "entry": entry,
            "state_dtype": torch.float32 if int(shape.get("F", 1)) >= 2 else torch.bfloat16,
            "slots": 1 + live + SPARE}


def output_specs(shape):
    p = problem(shape)
    specs = {"out": ((p["n"], p["t"], p["hv"], HEAD_V), torch.bfloat16),
             "pool": ((p["slots"], p["hv"], HEAD_V, HEAD_K), p["state_dtype"])}
    if p["entry"] == 2:
        specs["snap"] = ((p["n"], p["t"], p["hv"], HEAD_V, HEAD_K), p["state_dtype"])
    return specs


#: `pool` is collected after the call (`post_call`): the kernel writes the input pool in place.
WHOLE_OUTPUTS = ("pool",)


def _views(qkv, p):
    n, t, hk, hv = p["n"], p["t"], p["hk"], p["hv"]
    q = qkv[:, : hk * HEAD_K].view(n, t, hk, HEAD_K)
    k = qkv[:, hk * HEAD_K: 2 * hk * HEAD_K].view(n, t, hk, HEAD_K)
    v = qkv[:, 2 * hk * HEAD_K:].view(n, t, hv, HEAD_V)
    return q, k, v


def make_inputs(shape, seed, device):
    """The step's operands as production hands them over, one GPU MODE-style standard-normal draw (D11, F2).

    - `qkv` `[N T, 2 HK 128 + HV 128]` bf16: the short convolution's output, q | k | v per token (the kernels read q,
      k and v as strided views of it); `a`, `b` `[N T, HV]` bf16; `A_log` `[HV]` f32; `dt_bias` `[HV]` bf16;
    - `pool` `[slots, HV, 128, 128]` (V, K) of the shape's state dtype; `idx` int32 (`E` 1, 2: `[N]`; `E` 3:
      `[N, T]`) distinct live slots in 1 .. slots - 1, shuffled; `E` 2: `pos` int32 `[N]`, a permutation of the
      snapshot buffer's rows; `E` 3: `acc` int32 `[N]` in 1 .. T.
    """
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    n, tokens, hk, hv = p["n"], p["t"], p["hk"], p["hv"]
    rows = n * tokens
    width = 2 * hk * HEAD_K + hv * HEAD_V
    qkv = torch.randn(rows, width, generator=gen, device=device)
    a = torch.randn(rows, hv, generator=gen, device=device)
    b = torch.randn(rows, hv, generator=gen, device=device)
    A_log = torch.randn(hv, generator=gen, device=device)
    dt_bias = torch.randn(hv, generator=gen, device=device)
    pool = torch.randn(p["slots"], hv, HEAD_V, HEAD_K, generator=gen, device=device)
    live = n * tokens if p["entry"] == 3 else n
    order = torch.randperm(p["slots"] - 1, generator=gen, device=device)[:live] + 1
    if p["entry"] == 3:
        idx = order.view(n, tokens).to(torch.int32).contiguous()
        accepted = torch.randint(0, tokens, (n,), generator=gen, device=device) + 1
    else:
        idx = order.to(torch.int32).contiguous()
    inputs = {"qkv": qkv.to(torch.bfloat16), "a": a.to(torch.bfloat16), "b": b.to(torch.bfloat16),
              "A_log": A_log.float(), "dt_bias": dt_bias.to(torch.bfloat16), "pool": pool.to(p["state_dtype"]),
              "idx": idx}
    if p["entry"] == 3:
        inputs["acc"] = accepted.to(torch.int32)
    if p["entry"] == 2:
        inputs["pos"] = torch.randperm(n, generator=gen, device=device).to(torch.int32)
    return inputs


def _gates(inputs, p):
    """g (natural-log decay) and beta `[N, T, HV]`, fp32 from the operands as stored."""
    x = inputs["a"].to(REF).view(p["n"], p["t"], p["hv"]) + inputs["dt_bias"].to(REF)
    softplus = torch.where(x > SOFTPLUS_THRESHOLD, x, torch.log1p(torch.exp(x.clamp(max=SOFTPLUS_THRESHOLD))))
    g = -torch.exp(inputs["A_log"].to(REF)) * softplus
    beta = torch.sigmoid(inputs["b"].to(REF).view(p["n"], p["t"], p["hv"]))
    return g, beta


def _start(inputs, p):
    if p["entry"] == 3:
        return inputs["idx"].long().gather(1, inputs["acc"].long()[:, None] - 1)[:, 0]
    return inputs["idx"].long()


def _recurrence(inputs, p):
    """fp32: o `[N, T, HV, V]` and the state after each token `[N, T, HV, V, K]`."""
    q, k, v = (x.to(REF) for x in _views(inputs["qkv"], p))
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + EPS) * HEAD_K ** -0.5
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + EPS)
    q = q.repeat_interleave(p["group"], dim=2)
    k = k.repeat_interleave(p["group"], dim=2)
    g, beta = _gates(inputs, p)
    pool = inputs["pool"]
    state = pool[_start(inputs, p)].to(REF)
    shape4 = (p["n"], p["t"], p["hv"], HEAD_V)
    out = torch.empty(shape4, dtype=REF, device=pool.device)
    states = torch.empty(*shape4, HEAD_K, dtype=REF, device=pool.device)
    for t in range(p["t"]):
        decay = torch.exp(g[:, t])
        state = state * decay[..., None, None]
        kt = k[:, t]
        delta = (v[:, t] - torch.einsum("nhvk,nhk->nhv", state, kt)) * beta[:, t][..., None]
        state = state + delta[..., :, None] * kt[..., None, :]
        out[:, t] = torch.einsum("nhvk,nhk->nhv", state, q[:, t])
        states[:, t] = state
    return out, states




def _fp32_reference(fn):
    """Run the reference math in fp32 (RULES D11); the oracle casts the result to the output dtype."""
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
    """`out`; `pool` after the call (the live slots the entry writes hold their new states, every other slot its
    drawn value); `E` 2: `snap`, sequence n's states at row `pos[n]`."""
    p = problem(shape)
    out, states = _recurrence(inputs, p)
    return _assemble(inputs, p, out.clone(), states)


def _assemble(inputs, p, out, states):
    pool = inputs["pool"].to(REF).clone()
    result = {"out": out}
    if p["entry"] == 1:
        pool[inputs["idx"].long()] = states[:, -1]
    elif p["entry"] == 3:
        pool[inputs["idx"].long().flatten()] = states.flatten(0, 1)
    else:
        snap = torch.empty_like(states)
        snap[inputs["pos"].long()] = states
        result["snap"] = snap
    result["pool"] = pool
    return result


def _entry_tensors(inputs, p):
    q, k, v = _views(inputs["qkv"], p)
    a = inputs["a"].view(p["n"], p["t"], p["hv"])
    b = inputs["b"].view(p["n"], p["t"], p["hv"])
    return q, k, v, a, b


def prepare(shape, inputs, outputs, launch=None):
    """aiter's FlyDSL entry for the shape's `E`; the task has no launch space (each entry picks its own tiling)."""
    if launch:
        raise ValueError("this task's bars name no launch")
    from kernels.aiter import linear_attention_kernels as gdn

    return gdn


def run(prepared, inputs, outputs, shape):
    gdn = prepared
    p = problem(shape)
    q, k, v, a, b = _entry_tensors(inputs, p)
    if p["entry"] == 1:
        gdn.flydsl_gdr_decode(q, k, v, a, b, inputs["dt_bias"], inputs["A_log"], inputs["idx"], inputs["pool"],
                              outputs["out"], True, False)
    elif p["entry"] == 2:
        gdn.flydsl_gdr_mtp_sglang(q, k, v, a, b, inputs["dt_bias"], inputs["A_log"], inputs["pool"], outputs["out"],
                                  inputs["idx"], intermediate_states_buffer=outputs["snap"],
                                  intermediate_state_indices=inputs["pos"], disable_state_update=True,
                                  use_qk_l2norm=True)
    else:
        gdn.flydsl_gdr_mtp(q, k, v, a, b, inputs["dt_bias"], inputs["A_log"], inputs["pool"], outputs["out"],
                           inputs["idx"], inputs["acc"], use_qk_l2norm=True)


def post_call(prepared, inputs, outputs, shape):
    """The pool, which the entry writes in place, collected into the `pool` output, and a production entry's returned
    output into `out` (outside the timed window)."""
    outputs["pool"].copy_(inputs["pool"])
    result = getattr(prepared, "results", _Results()).pop(outputs["out"])
    if result is not None:
        outputs["out"].copy_(result.view(outputs["out"].shape))


# ---- production's kernels (external sides) ------------------------------------------------------------------------
#
# Each production file is the engine's file at the image pin, byte for byte, in the external environment's `vendor/`
# tree; it runs with stand-ins for the engine modules it imports (`_stubs`), which return what the engine's own
# helpers return on gfx950 (HIP, gfx95, no CUDA, no PDL). A production entry that allocates its output returns it, and
# `post_call` copies it into `out` outside the timed window.


class _Off:
    def get(self):
        return False


class _Envs:
    def __getattr__(self, name):
        return _Off()


def _stubs(table):
    import sys
    import types

    for name, attrs in table.items():
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            sys.modules.setdefault(".".join(parts[:depth]), types.ModuleType(".".join(parts[:depth])))
        for key, value in attrs.items():
            setattr(sys.modules[name], key, value)


def _vendored(module, table):
    import importlib

    _stubs(table)
    return importlib.import_module(module)


def _sglang_table():
    gfx95 = "gfx95" in torch.cuda.get_device_properties(0).gcnArchName
    return {
        "sglang.kernels.jit.utils": {"is_arch_support_pdl": lambda: False},
        "sglang.srt.environ": {"envs": _Envs()},
        "sglang.srt.utils": {"get_device_sm": lambda: 0, "is_cuda": lambda: False, "is_hip": lambda: True,
                             "is_gfx95_supported": lambda: gfx95, "is_sm90_supported": lambda: False},
    }


def _cu_seqlens(p, device):
    return torch.arange(0, p["n"] * p["t"] + 1, p["t"], dtype=torch.int32, device=device)


def external_sglang_gdn_verify(shape, inputs, outputs, vendor="sgl_a841149"):
    """SGLang's GDN target verify (`TritonGDNKernel.target_verify` -> `fused_sigmoid_gating_delta_rule_update`,
    `python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py`), entry `E` 2: q, k, v the strided
    views `[1, N T, H, 128]` of the convolution's output, a, b `[N T, HV]`, the pool and its slots, the per-request
    snapshot buffer and its rows, `cu_seqlens` (SGLang's query_start_loc), `disable_state_update`, l2norm in kernel,
    softplus beta 1 / threshold 20, `cache_steps` T. It allocates and returns `o`."""
    p = problem(shape)
    if p["entry"] != 2:
        raise ValueError("SGLang's verify entry serves E 2")
    fused = _vendored(f"{vendor}.fused_sigmoid_gating_recurrent", _sglang_table())
    cu = _cu_seqlens(p, inputs["qkv"].device)

    def call(inputs, outputs):
        q, k, v = (x.reshape(1, p["n"] * p["t"], *x.shape[2:]) for x in _views(inputs["qkv"], p))
        call.results[outputs["out"]] = fused.fused_sigmoid_gating_delta_rule_update(
            A_log=inputs["A_log"], a=inputs["a"], dt_bias=inputs["dt_bias"], softplus_beta=1.0,
            softplus_threshold=SOFTPLUS_THRESHOLD, q=q, k=k, v=v, b=inputs["b"], initial_state_source=inputs["pool"],
            initial_state_indices=inputs["idx"], use_qk_l2norm_in_kernel=True, cu_seqlens=cu, is_kda=False,
            disable_state_update=True, intermediate_states_buffer=outputs["snap"],
            intermediate_state_indices=inputs["pos"], cache_steps=p["t"])

    call.results = _Results()
    return call


def external_vllm_gdn_mtp_update(shape, inputs, outputs, vendor="vllm_683f0b06"):
    """vLLM's spec-decode GDN update (`fused_gdn_decode_post_conv_mtp_triton`'s first launch, `_gdn_mtp_update_kernel`,
    `vllm/third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_mtp.py`), entry `E` 3, at the wrapper's
    launch (BV 32 below one (request, value head) pair per CU, else 64; 2 warps above four per CU) with its fp32
    `sum_sq` scratch. Its second launch, the gated RMSNorm epilogue, is the next op (the norm), not this task's."""
    import triton

    p = problem(shape)
    if p["entry"] != 3:
        raise ValueError("vLLM's spec-decode update serves E 3")
    mtp = _vendored(f"{vendor}.fused_gdn_decode_post_conv_mtp", {
        "vllm.triton_utils": {"tl": triton.language, "triton": triton},
        "vllm.utils.platform_utils": {
            "num_compute_units": lambda device_id=0: torch.cuda.get_device_properties(device_id).multi_processor_count},
    })
    device = inputs["qkv"].device
    cu = _cu_seqlens(p, device)
    heads = p["n"] * p["hv"]
    cus = torch.cuda.get_device_properties(device.index or 0).multi_processor_count
    bv = 32 if heads < cus else 64
    warps = 2 if heads > 4 * cus else 4
    scale = HEAD_K ** -0.5

    def call(inputs, outputs):
        out = outputs["out"].view(p["n"] * p["t"], p["hv"], HEAD_V)
        sum_sq = torch.empty((out.shape[0], p["hv"], HEAD_V // bv), dtype=torch.float32, device=device)
        qkv, idx = inputs["qkv"], inputs["idx"]
        mtp._gdn_mtp_update_kernel[(HEAD_V // bv, p["n"], p["hv"])](
            qkv, inputs["b"], inputs["a"], inputs["A_log"], inputs["dt_bias"], inputs["pool"], idx, cu,
            inputs["acc"], out, sum_sq, qkv.stride(0), inputs["b"].stride(0), inputs["a"].stride(0),
            inputs["pool"].stride(0), idx.stride(0), idx.shape[1], scale, H=p["hk"], HV=p["hv"], K=HEAD_K, V=HEAD_V,
            BV=bv, num_warps=warps)

    return call


def _aiter_flydsl():
    """aiter's FlyDSL GDN entry from the external environment's aiter tree (first on the worker's path), compiled by
    that environment's FlyDSL. Stand-ins replace aiter's package inits, which load its compiled modules (the FlyDSL
    kernels need none); `get_num_sms` falls back to torch's CU count without aiter's chip_info, as aiter's does."""
    import importlib
    import importlib.machinery
    import sys
    import types

    found = importlib.machinery.PathFinder.find_spec("aiter")
    if found is None or not found.submodule_search_locations:
        raise RuntimeError("no aiter on the external worker's path")
    roots = list(found.submodule_search_locations)
    for name in ("aiter", "aiter.ops", "aiter.ops.flydsl", "aiter.ops.flydsl.kernels", "aiter.ops.triton",
                 "aiter.ops.triton.utils", "aiter.utility"):
        below = name[len("aiter"):].replace(".", "/")
        package = types.ModuleType(name)
        package.__path__ = [root + below for root in roots]
        sys.modules.setdefault(name, package)
    return importlib.import_module("aiter.ops.flydsl.linear_attention_kernels")


def external_aiter_gdr_mtp_sglang(shape, inputs, outputs):
    """SGLang's `--linear-attn-verify-backend aiter` (`AiterGDNKernel.target_verify`,
    `srt/layers/attention/linear/kernels/gdn_aiter.py`): aiter's FlyDSL `flydsl_gdr_mtp_sglang` at the image's aiter and
    FlyDSL, entry `E` 2, called as SGLang calls it: q, k, v, a, b viewed `[N, T, ...]`, `out` allocated by the entry
    (returned), the pool and its slots, the snapshot buffer and its rows, `disable_state_update`, l2norm in kernel."""
    p = problem(shape)
    if p["entry"] != 2:
        raise ValueError("SGLang's verify entry serves E 2")
    gdn = _aiter_flydsl()

    def call(inputs, outputs):
        q, k, v, a, b = _entry_tensors(inputs, p)
        out = q.new_empty(p["n"], p["t"], p["hv"], HEAD_V)
        gdn.flydsl_gdr_mtp_sglang(q, k, v, a, b, inputs["dt_bias"], inputs["A_log"], inputs["pool"], out, inputs["idx"],
                                  intermediate_states_buffer=outputs["snap"], intermediate_state_indices=inputs["pos"],
                                  retrieve_parent_token=None, disable_state_update=True, use_qk_l2norm=True)
        call.results[outputs["out"]] = out

    call.results = _Results()
    return call


def _sglang_fla(vendor):
    """SGLang's FLA kernels package (`sglang.kernels.ops.attention.fla`) from the environment's `vendor/<vendor>/fla`
    (the image's files, which import each other by their package names), with a stand-in for the one SGLang helper
    they import (`sglang.srt.utils.common.torch_release`, torch's release tuple)."""
    import importlib
    import importlib.machinery
    import sys
    import types

    found = importlib.machinery.PathFinder.find_spec(vendor)
    if found is None or not found.submodule_search_locations:
        raise RuntimeError(f"no {vendor} on the external worker's path")
    release = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:3] if part.isdigit())
    _stubs({"sglang.srt.utils.common": {"torch_release": release}, "sglang.kernels.ops.attention": {}})
    package = types.ModuleType("sglang.kernels.ops.attention.fla")
    package.__path__ = [root + "/fla" for root in found.submodule_search_locations]
    sys.modules.setdefault("sglang.kernels.ops.attention.fla", package)
    return importlib.import_module("sglang.kernels.ops.attention.fla.fused_recurrent")


def external_sglang_packed_decode(shape, inputs, outputs, vendor="sgl_f2e3928c"):
    """SGLang's plain GDN decode (`TritonGDNKernel.packed_decode` -> `fused_recurrent_gated_delta_rule_packed_decode`,
    `python/sglang/kernels/ops/attention/fla/fused_recurrent.py`), entry `E` 1: the convolution's packed output
    `[N, 2 H 128 + HV 128]`, a, b `[N, HV]`, A_log, dt_bias, scale 128^-1/2, the pool, `out` `[N, 1, HV, V]`, slots,
    l2norm in kernel; the final state written in place."""
    p = problem(shape)
    if p["entry"] != 1:
        raise ValueError("SGLang's packed decode serves E 1")
    fused = _sglang_fla(vendor)

    def call(inputs, outputs):
        fused.fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=inputs["qkv"], a=inputs["a"], b=inputs["b"], A_log=inputs["A_log"], dt_bias=inputs["dt_bias"],
            scale=HEAD_K ** -0.5, initial_state=inputs["pool"], out=outputs["out"], ssm_state_indices=inputs["idx"],
            use_qk_l2norm_in_kernel=True)

    return call
