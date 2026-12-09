"""FlyDSL bench task: the gated delta rule (GDN, Gated DeltaNet linear attention) over a prefill chunk, bf16 operands,
each sequence's recurrent state read from and written back to a slot pool (Qwen3.8-Flash-Next, Qwen4-35B-A3B).

Starting code: aiter's single-kernel FlyDSL GDN chunked prefill under `kernels/aiter/` (aiter commit 7a8a0a37,
byte-identical at 86f6e516; imports rewritten): `gdn_fused_prefill.py` (`gdn_fused_prefill_fwd`) over
`kernels/gdr_prefill/gdn_fused_prefill.py`, for bf16 state pools; for f32 state pools the same kernel with its pool
loads and stores at f32 (`kernels/aiter/kernels/gdr_prefill/gdn_fused_prefill_f32pool.py`, this benchmark's own copy
of aiter's kernel with that one change), since aiter's takes bf16 pools only.

Per sequence b (tokens cu[b] .. cu[b + 1] - 1 of the call), per value head h (k head h // G), from the state S
(V x K) in its slot, for every token t in order:
  q, k l2-normalized over K (x / sqrt(sum x^2 + 1e-6)), q scaled by K^-1/2
  S <- exp(g_t) S;  S <- S + beta_t (v_t - S k_t) k_t^T;  o_t = S q_t
with g (natural-log decay) and beta (post-sigmoid) given per token and head; the final state goes back to the slot.

Shape keys: `L` tokens of the call, `B` sequences (lengths: one sequence holds `L - (B - 1) S` tokens and the
others `S` = max(1, L // (4 B)) each, the shape of a chunked-prefill step that carries one long prompt's chunk and some
short ones), `I` 2: every slot holds a state (continued prompts), 1: every slot is zero (fresh prompts), `HK` k
heads, `G` v heads per k head, `F` the state's storage (1 bf16, 2 f32); `dtype` "bf16".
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

SCENARIO = "prefill"
HEAD_K = 128
HEAD_V = 128
SPARE = 4
EPS = 1e-6


def problem(shape):
    tokens = min(1 << 15, max(1, int(shape.get("L", 1))))
    seqs = min(tokens, min(64, max(1, int(shape.get("B", 1)))))
    hk = min(64, max(1, int(shape.get("HK", 16))))
    group = min(8, max(1, int(shape.get("G", 3))))
    short = max(1, tokens // (4 * seqs))
    lengths = [tokens - (seqs - 1) * short] + [short] * (seqs - 1)
    return {"l": tokens, "b": seqs, "hk": hk, "hv": hk * group, "group": group, "lengths": lengths,
            "init": int(shape.get("I", 2)) >= 2,
            "state_dtype": torch.float32 if int(shape.get("F", 1)) >= 2 else torch.bfloat16,
            "slots": 1 + seqs + SPARE}


def output_specs(shape):
    p = problem(shape)
    return {"out": ((p["l"], p["hv"], HEAD_V), torch.bfloat16),
            "pool": ((p["slots"], p["hv"], HEAD_V, HEAD_K), p["state_dtype"])}


#: `pool` is collected after the call (`post_call`): the kernel writes the input pool in place.
WHOLE_OUTPUTS = ("pool",)


def _views(qkv, p):
    hk, hv = p["hk"], p["hv"]
    q = qkv[:, : hk * HEAD_K].view(1, p["l"], hk, HEAD_K)
    k = qkv[:, hk * HEAD_K: 2 * hk * HEAD_K].view(1, p["l"], hk, HEAD_K)
    v = qkv[:, 2 * hk * HEAD_K:].view(1, p["l"], hv, HEAD_V)
    return q, k, v


def make_inputs(shape, seed, device):
    """The chunk's operands as production hands them over, one GPU MODE-style standard-normal draw (D11, F2).

    - `qkv` `[L, 2 HK 128 + HV 128]` bf16: the short convolution's output (q | k | v per token; the kernels read q, k
      and v as strided views `[1, L, H, 128]`); `g` `[L, HV]` f32, the gate's natural-log decay; `beta` `[L, HV]` f32;
    - `pool` `[slots, HV, 128, 128]` (V, K) of the state dtype, `idx` int32 `[B]` distinct live slots in
      1 .. slots - 1, shuffled, `cu` int32 `[B + 1]` the sequences' token offsets.
    """
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    tokens, hv = p["l"], p["hv"]
    width = 2 * p["hk"] * HEAD_K + hv * HEAD_V
    qkv = torch.randn(tokens, width, generator=gen, device=device)
    a = torch.randn(tokens, hv, generator=gen, device=device)
    braw = torch.randn(tokens, hv, generator=gen, device=device)
    A_log = torch.randn(hv, generator=gen, device=device)
    dt_bias = torch.randn(hv, generator=gen, device=device).to(torch.bfloat16)
    pool = torch.randn(p["slots"], hv, HEAD_V, HEAD_K, generator=gen, device=device)
    order = torch.randperm(p["slots"] - 1, generator=gen, device=device)[: p["b"]] + 1
    if not p["init"]:
        pool[order] = 0.0
    x = a.to(REF) + dt_bias.to(REF)
    softplus = torch.where(x > 20.0, x, torch.log1p(torch.exp(x.clamp(max=20.0))))
    g = (-torch.exp(A_log.to(REF)) * softplus).float()
    beta = torch.sigmoid(braw.to(torch.bfloat16).float())
    cu = torch.tensor([0] + list(torch.tensor(p["lengths"]).cumsum(0).tolist()), dtype=torch.int32, device=device)
    return {"qkv": qkv.to(torch.bfloat16), "g": g.contiguous(), "beta": beta.contiguous(),
            "pool": pool.to(p["state_dtype"]), "idx": order.to(torch.int32).contiguous(), "cu": cu}


def _recurrence(inputs, p):
    """fp32, every sequence's tokens in order: o `[L, HV, V]` and each sequence's final state `[B, HV, V, K]`."""
    q, k, v = (x.to(REF)[0] for x in _views(inputs["qkv"], p))
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + EPS) * HEAD_K ** -0.5
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + EPS)
    q = q.repeat_interleave(p["group"], dim=1)
    k = k.repeat_interleave(p["group"], dim=1)
    g, beta = inputs["g"].to(REF), inputs["beta"].to(REF)
    pool = inputs["pool"]
    cu = inputs["cu"].tolist()
    lengths = p["lengths"]
    longest = max(lengths)
    state = pool[inputs["idx"].long()].to(REF)
    out = torch.zeros(p["l"], p["hv"], HEAD_V, dtype=REF, device=pool.device)
    starts = torch.tensor(cu[:-1], device=pool.device)
    lens = torch.tensor(lengths, device=pool.device)
    for step in range(longest):
        live = step < lens
        rows = (starts + step).clamp(max=p["l"] - 1)
        decay = torch.exp(g[rows]) * live[:, None]
        decay = torch.where(live[:, None], decay, torch.ones_like(decay))
        kt = k[rows] * live[:, None, None]
        new = state * decay[..., None, None]
        delta = (v[rows] - torch.einsum("bhvk,bhk->bhv", new, kt)) * beta[rows][..., None] * live[:, None, None]
        new = new + delta[..., :, None] * kt[..., None, :]
        o = torch.einsum("bhvk,bhk->bhv", new, q[rows])
        state = torch.where(live[:, None, None, None], new, state)
        out[rows[live]] = o[live]
    return out, state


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
    """`out`; `pool` after the call: each sequence's slot holds its final state, every other slot its drawn value."""
    p = problem(shape)
    out, final = _recurrence(inputs, p)
    pool = inputs["pool"].to(REF).clone()
    pool[inputs["idx"].long()] = final
    return {"out": out.clone(), "pool": pool}


def _entry_tensors(inputs, p):
    q, k, v = _views(inputs["qkv"], p)
    g = inputs["g"].view(1, p["l"], p["hv"])
    beta = inputs["beta"].view(1, p["l"], p["hv"])
    return q, k, v, g, beta


def prepare(shape, inputs, outputs, launch=None):
    """aiter's FlyDSL fused prefill for a bf16 pool, the f32-pool copy for an f32 pool; no launch space."""
    if launch:
        raise ValueError("this task's bars name no launch")
    p = problem(shape)
    if p["state_dtype"] == torch.float32:
        from kernels.aiter import gdn_fused_prefill_f32pool as fused
    else:
        from kernels.aiter import gdn_fused_prefill as fused

    def call(inputs, outputs):
        q, k, v, g, beta = _entry_tensors(inputs, p)
        call.results[outputs["out"]] = fused.gdn_fused_prefill_fwd(q, k, v, g, beta, ssm_states=inputs["pool"],
                                                  cache_indices=inputs["idx"], cu_seqlens=inputs["cu"])

    call.results = _Results()
    return call


def run(prepared, inputs, outputs, shape):
    prepared(inputs, outputs)


def post_call(prepared, inputs, outputs, shape):
    """The pool, which the call writes in place, collected into `pool`, and the call's returned output into `out`
    (outside the timed window)."""
    outputs["pool"].copy_(inputs["pool"])
    result = getattr(prepared, "results", _Results()).pop(outputs["out"])
    if result is not None:
        outputs["out"].copy_(result.view(outputs["out"].shape))


# ---- production's kernels (external sides) ------------------------------------------------------------------------
#
# Each production file is the engine's file at the image pin, byte for byte, in the external environment's `vendor/`
# tree, run with stand-ins for the engine modules it imports, which return what the engine's helpers return on gfx950
# (HIP, gfx95, no CUDA, no NPU/XPU/CPU paths, batch-invariant mode off). Production's split of the convolution output
# into contiguous q, k, v (SGLang's fused_qkv_split, the op before this one) is staged outside the window.


class _Off:
    def get(self):
        return False


class _Envs:
    def __getattr__(self, name):
        return _Off()


class _Arch:
    def is_sm(self, *args):
        return False

    def __getattr__(self, name):
        return lambda *args, **kwargs: False


def _stubs(table):
    import sys
    import types

    for name, attrs in table.items():
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            sys.modules.setdefault(".".join(parts[:depth]), types.ModuleType(".".join(parts[:depth])))
        for key, value in attrs.items():
            setattr(sys.modules[name], key, value)


def _sglang_fla(vendor):
    """SGLang's FLA package (`sglang.kernels.ops.attention.fla`) from the environment's `vendor/<vendor>/fla` (the
    image's files, which import each other by their package names) with stand-ins for the SGLang helpers they
    import."""
    import contextlib
    import importlib
    import importlib.machinery
    import sys
    import types

    found = importlib.machinery.PathFinder.find_spec(vendor)
    if found is None or not found.submodule_search_locations:
        raise RuntimeError(f"no {vendor} on the external worker's path")
    release = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:3] if part.isdigit())
    gfx95 = "gfx95" in torch.cuda.get_device_properties(0).gcnArchName
    false = lambda *args, **kwargs: False  # noqa: E731
    _stubs({
        "sglang.srt.utils.common": {"torch_release": release},
        "sglang.srt.utils": {"is_cuda": false, "is_hip": lambda: True, "is_npu": false, "is_cpu": false, "is_xpu": false,
                             "cpu_has_amx_support": false, "use_gfx115_kernels": false,
                             "is_gfx95_supported": lambda: gfx95, "get_device_sm": lambda: 0,
                             "cdiv": lambda a, b: -(-a // b), "next_power_of_2": lambda n: 1 << max(0, int(n) - 1).bit_length(),
                             "device_context": lambda *args, **kwargs: contextlib.nullcontext()},
        "sglang.srt.batch_invariant_ops": {"is_batch_invariant_mode_enabled": false},
        "sglang.srt.environ": {"envs": _Envs()},
        "sglang.kernels.jit.utils": {"is_arch_support_pdl": false},
        "sglang.kernels.arch": {"current_arch": lambda: _Arch()},
        "sglang.kernels.fused_op": {"BaseFusedOp": object},
        "sglang.srt.model_executor.cuda_graph_config": {"Backend": types.SimpleNamespace(), "Phase": types.SimpleNamespace(),
                                                        "check_cuda_graph_backend": false},
        "sglang.kernels.ops.attention": {},
    })
    package = types.ModuleType("sglang.kernels.ops.attention.fla")
    package.__path__ = [root + "/fla" for root in found.submodule_search_locations]
    sys.modules.setdefault("sglang.kernels.ops.attention.fla", package)
    return importlib.import_module("sglang.kernels.ops.attention.fla.chunk")


def external_sglang_chunk_gdn(shape, inputs, outputs, vendor="sgl_a841149"):
    """SGLang's GDN extend (`TritonGDNKernel.extend` -> `chunk_gated_delta_rule`, `python/sglang/kernels/ops/attention/
    fla/chunk.py`, chunk 64): q, k, v `[1, L, H, 128]` (contiguous, as SGLang's split hands them over; staged), g and
    beta `[1, L, HV]` f32, the pool and its slots (`initial_state_indices`), `cu_seqlens`, `head_first=False`, l2norm
    in kernel, `inplace_update=True`; it returns o."""
    import inspect

    p = problem(shape)
    fla = _sglang_fla(vendor)
    # Older SGLang (the cookbook's qwen38flashnext image) has no `inplace_update` and always writes in place.
    extra = ({"inplace_update": True} if "inplace_update" in inspect.signature(fla.chunk_gated_delta_rule).parameters
             else {})

    def stage(inputs):
        q, k, v = (x.contiguous() for x in _views(inputs["qkv"], p))
        return {**inputs, "q": q, "k": k, "v": v}

    def call(inputs, outputs):
        result = fla.chunk_gated_delta_rule(
            q=inputs["q"], k=inputs["k"], v=inputs["v"], g=inputs["g"].view(1, p["l"], p["hv"]),
            beta=inputs["beta"].view(1, p["l"], p["hv"]), initial_state=inputs["pool"],
            initial_state_indices=inputs["idx"], cu_seqlens=inputs["cu"], head_first=False,
            use_qk_l2norm_in_kernel=True, **extra)
        call.results[outputs["out"]] = result[0] if isinstance(result, tuple) else result

    call.results = _Results()
    return stage, call


def _vllm_gdn_prefill():
    """vLLM's fused GDN prefill on ROCm (`qwen_gdn_linear_attn.py`): its f32 state rows gathered into a bf16 pool
    (`ops/gather_initial_states.py`), amd-kernels' FlyDSL fused prefill (`amd_kernels/attention/
    gdn_fused_prefill_common`, its (16, 32, 128) package), the pool scattered back (`ops/scatter_states.py`
    `_scatter_states_kernel`). The files are the image's, from the environment's `vendor/vllm_683f0b06` and
    `vendor/amd_kernels_9015fa38` trees; stand-ins replace vLLM's platform probe (no PDL on ROCm), Triton re-export,
    its warm-up dispatcher (`scatter_states` is called as the launch it dispatches) and amd-kernels' package inits."""
    import importlib
    import importlib.machinery
    import sys
    import types

    import triton

    def path_package(name, vendor, below=""):
        found = importlib.machinery.PathFinder.find_spec(vendor)
        if found is None or not found.submodule_search_locations:
            raise RuntimeError(f"no {vendor} on the external worker's path")
        package = types.ModuleType(name)
        package.__path__ = [root + below for root in found.submodule_search_locations]
        sys.modules.setdefault(name, package)

    _stubs({
        "vllm.platforms": {"current_platform": types.SimpleNamespace(is_arch_support_pdl=lambda: False)},
        "vllm.triton_utils": {"tl": triton.language, "triton": triton},
        "vllm.model_executor.warmup.jit_warmup": {"WarmupIntRange": lambda *args, **kwargs: None},
        "vllm.model_executor.warmup.jit_warmup_triton_helper": {
            "DispatchSpec": tuple, "TritonWarmupTensor": lambda *args, **kwargs: None,
            "triton_kernel_dispatcher_with_warmup": lambda **kwargs: (lambda fn: fn)},
    })
    path_package("vllm_683f0b06_ops", "vllm_683f0b06")
    path_package("amd_kernels", "amd_kernels_9015fa38")
    path_package("amd_kernels.attention", "amd_kernels_9015fa38", "/attention")
    gather = importlib.import_module("vllm_683f0b06_ops.gather_initial_states")
    scatter = importlib.import_module("vllm_683f0b06_ops.scatter_states")
    host = importlib.import_module("amd_kernels.attention.gdn_fused_prefill_common.host")
    # The entry's first-call warm-up compiles every variant in worker processes that import amd_kernels by name;
    # off, as amd-kernels' own tests run it: the worker's warm-up calls compile the variant a shape reaches.
    importlib.import_module("amd_kernels.warm_up").set_auto(False)
    return gather, scatter, host


def external_vllm_gdn_prefill(shape, inputs, outputs):
    """vLLM's prefill of an f32 state cache (`F` 2) on ROCm with the fused FlyDSL prefill: gather the sequences'
    states into a bf16 pool (zeros where a sequence has no prior state, `I` 1), amd-kernels' `gdn_fused_prefill`
    (q, k, v views of the convolution output, g, beta, the bf16 pool with identity slots, `cu_seqlens`, writing `out`),
    scatter the pool back into the f32 slots: three launches, timed as one call."""
    import triton

    p = problem(shape)
    if p["state_dtype"] != torch.float32:
        raise ValueError("vLLM's Qwen4 prefill serves the f32 state cache")
    gather, scatter, host = _vllm_gdn_prefill()
    device = inputs["qkv"].device
    has_init = torch.full((p["b"],), p["init"], dtype=torch.bool, device=device)
    slots = torch.arange(p["b"], dtype=torch.int32, device=device)
    row = p["hv"] * HEAD_V * HEAD_K
    block = min(triton.next_power_of_2(row), 1024)

    def call(inputs, outputs):
        q, k, v, g, beta = _entry_tensors(inputs, p)
        pool = gather.gather_initial_states(inputs["pool"], inputs["idx"], has_init, dtype=torch.bfloat16)
        host.gdn_fused_prefill(q, k, v, g, beta, ssm_states=pool, cache_indices=slots, cu_seqlens=inputs["cu"],
                               o=outputs["out"].view(1, p["l"], p["hv"], HEAD_V))
        state = inputs["pool"]
        scatter._scatter_states_kernel[(triton.cdiv(row, block), p["b"])](
            state, pool, inputs["idx"], state.stride(0), pool.stride(0), inputs["idx"].stride(0), row_size=row,
            BLOCK_SIZE=block, num_warps=8, launch_pdl=False)

    return call
