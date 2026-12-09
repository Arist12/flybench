"""kda.bf16.decode: Kimi delta attention speculative-verify decode (SGLang's target verify), bf16 activations.

One call verifies N requests x T draft tokens of one KDA layer: the depthwise causal convolution (width 4, SiLU) of the
pre-convolution q | k | v over each request's conv history, the per-channel lower-bounded gate
g = lb sigmoid(exp(A_log) (a + dt_bias)) (lb = -5), beta = sigmoid(b), q / k l2 normalization (q * 128^-1/2), the
delta rule S <- exp(g) S; S += beta (v - S k) k^T; o = S q on each request's f32 state (read only), and the per-head
gated RMSNorm o / sqrt(mean(o^2) + 1e-5) * w * sigmoid(z). It writes the normalized output, each step's convolution
window (the commit after acceptance restores the conv history from it) and each step's f32 state (the commit restores
the state from it).

The starter is this benchmark's own FlyDSL (starter_origin adoption): aiter's FlyDSL causal_conv1d update (SGLang's
contract), aiter's FlyDSL GDN MTP recurrence with KDA's gate (`kernels/kda_mtp.py`) and a FlyDSL gated RMSNorm, in
`kernels/aiter/kda_attention.py` (`kda_verify`).
"""

from __future__ import annotations

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float32  # the task contract's bound math runs in fp32 too (D11 reference)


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
HEAD = 128
WIDTH = 4
LOWER_BOUND = -5.0
EPS = 1e-6
NORM_EPS = 1e-5
SPARE = 4
#: Production slices q | k | v out of a fused projection whose rows also carry beta (H) and the gate's low-rank
#: input (2 x 128): x and b are views of one row buffer.
TAIL = 2 * HEAD


def problem(shape):
    n, t, h = int(shape["N"]), int(shape["T"]), int(shape["H"])
    dim = 3 * h * HEAD
    return {"n": n, "t": t, "h": h, "dim": dim, "rows": n * t, "slots": 1 + n + SPARE, "row_stride": dim + h + TAIL}


def output_specs(shape):
    p = problem(shape)
    return {"out": ((p["rows"], p["h"], HEAD), torch.bfloat16),
            "window": ((p["n"], p["t"], WIDTH - 1, p["dim"]), torch.bfloat16),
            "snap": ((p["n"], p["t"], p["h"], HEAD, HEAD), torch.float32)}


def views(inputs, p):
    """x `[N T, 3 H 128]` and b `[N T, H]`: strided views of the fused projection rows `proj`."""
    proj = inputs["proj"]
    return proj[:, : p["dim"]], proj[:, p["dim"]: p["dim"] + p["h"]]


# ---- inputs ------------------------------------------------------------------------------------------------------


def _silu(y):
    return y / (1 + torch.exp(-y))


def _conv_window(history, x, t):
    """The 4 taps of token t (oldest first): `history` `[N, 3, D]` then x `[N, T, D]`."""
    taps = torch.cat([history, x[:, : t + 1]], dim=1)
    return taps[:, -WIDTH:]


def make_inputs(shape, seed, device):
    """The step's operands as production hands them over, one GPU MODE-style standard-normal draw (D11, F2):
    x `[N T, 3 H 128]` and b `[N T, H]` are views of the fused projection's rows (`proj`); the convolution weight
    `[3 H 128, 4]` and the requests' three history taps; a, dt_bias, A_log and b the gate's operands; the state pool
    and the norm's gate z and weight."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    n, t, h, dim, rows = p["n"], p["t"], p["h"], p["dim"], p["rows"]
    hk = h * HEAD

    def randn(*size):
        return torch.randn(size, generator=gen, device=device)

    x = randn(n, t, dim)
    history = randn(n, 3, dim)
    weight = randn(dim, WIDTH)
    a = randn(rows, hk)
    dt_bias = randn(hk)
    A_log = randn(h)
    b = randn(rows, h)
    state = randn(n, h, HEAD, HEAD)
    z = randn(rows, hk)
    norm_w = randn(HEAD)
    idx = (torch.randperm(p["slots"] - 1, generator=gen, device=device)[:n] + 1).to(torch.int32)
    conv_state = randn(p["slots"], 3, dim).to(torch.bfloat16)
    conv_state[idx.long()] = history.to(torch.bfloat16)
    pool = randn(p["slots"], h, HEAD, HEAD)
    pool[idx.long()] = state
    proj = randn(rows, p["row_stride"]).to(torch.bfloat16)
    proj[:, :dim] = x.view(rows, dim).to(torch.bfloat16)
    proj[:, dim: dim + h] = b.to(torch.bfloat16)
    return {"proj": proj, "conv_weight": weight.float(), "conv_state": conv_state, "a": a.to(torch.bfloat16),
            "A_log": A_log.float(), "dt_bias": dt_bias.float(), "pool": pool.float(), "idx": idx,
            "rows_of": torch.randperm(n, generator=gen, device=device).to(torch.int32),
            "z": z.to(torch.bfloat16), "norm_w": norm_w.to(torch.bfloat16)}


def _forward(inputs, p):
    """fp32: the windows `[N, T, 3, D]`, the pre-norm output `[N, T, H, V]` (convolution output rounded to bf16) and
    the states after each token `[N, T, H, V, K]`."""
    n, t, h, dim = p["n"], p["t"], p["h"], p["dim"]
    hk = h * HEAD
    x, b = views(inputs, p)
    x = x.reshape(n, t, dim).to(REF)
    idx = inputs["idx"].long()
    history = inputs["conv_state"][idx].to(REF)
    w = inputs["conv_weight"].to(REF)
    windows = torch.empty(n, t, WIDTH - 1, dim, dtype=REF, device=x.device)
    conv = torch.empty(n, t, dim, dtype=REF, device=x.device)
    for step in range(t):
        taps = _conv_window(history, x, step)
        windows[:, step] = taps[:, 1:]
        terms = taps * w.t()[None]
        conv[:, step] = _silu(terms.sum(1))
    conv = conv.to(torch.bfloat16).to(REF)
    q_raw = conv[..., :hk].view(n, t, h, HEAD)
    k_raw = conv[..., hk: 2 * hk].view(n, t, h, HEAD)
    v = conv[..., 2 * hk:].view(n, t, h, HEAD)
    q = q_raw * torch.rsqrt(q_raw.square().sum(-1, keepdim=True) + EPS) * HEAD ** -0.5
    k = k_raw * torch.rsqrt(k_raw.square().sum(-1, keepdim=True) + EPS)
    a = inputs["a"].to(REF).view(n, t, h, HEAD) + inputs["dt_bias"].to(REF).view(h, HEAD)
    g = LOWER_BOUND * torch.sigmoid(torch.exp(inputs["A_log"].to(REF)).view(h, 1) * a)
    beta = torch.sigmoid(b.to(REF).reshape(n, t, h))
    state = inputs["pool"][idx].to(REF)
    shape4 = (n, t, h, HEAD)
    out = torch.empty(shape4, dtype=REF, device=x.device)
    states = torch.empty(*shape4, HEAD, dtype=REF, device=x.device)
    for step in range(t):
        state = state * torch.exp(g[:, step])[:, :, None, :]
        kt = k[:, step]
        delta = (v[:, step] - torch.einsum("nhvk,nhk->nhv", state, kt)) * beta[:, step][..., None]
        state = state + delta[..., :, None] * kt[..., None, :]
        out[:, step] = torch.einsum("nhvk,nhk->nhv", state, q[:, step])
        states[:, step] = state
    return windows, out, states


def _norm(o, inputs):
    """The gated RMSNorm of the pre-norm output (rounded to bf16, as production's SGLang seam rounds it)."""
    o = o.to(torch.bfloat16).to(REF)
    rstd = torch.rsqrt(o.square().mean(-1, keepdim=True) + NORM_EPS)
    gate = torch.sigmoid(inputs["z"].to(REF).view(o.shape)) * inputs["norm_w"].to(REF)
    return o * rstd * gate


def _assemble(inputs, p, windows, o, states):
    out = _norm(o, inputs)
    rows = inputs["rows_of"].long()
    window = torch.empty_like(windows)
    window[rows] = windows
    snap = torch.empty_like(states)
    snap[rows] = states
    return {"out": out.reshape(p["rows"], p["h"], HEAD), "window": window, "snap": snap}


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
    """`out` (post-norm, `[N T, H, 128]`), `window` and `snap` at row `rows_of[n]` of request n."""
    p = problem(shape)
    windows, o, states = _forward(inputs, p)
    return _assemble(inputs, p, windows, o, states)


# ---- starter -----------------------------------------------------------------------------------------------------


def prepare(shape, inputs, outputs, launch=None):
    """This benchmark's FlyDSL KDA verify (`kernels/aiter/kda_attention.py`); no launch space."""
    if launch:
        raise ValueError("this task's bars name no launch")
    from kernels.aiter import kda_attention

    return kda_attention


def run(prepared, inputs, outputs, shape):
    p = problem(shape)
    x, b = views(inputs, p)
    prepared.kda_verify(x, inputs["conv_weight"], inputs["conv_state"], inputs["a"], b, inputs["A_log"],
                        inputs["dt_bias"], inputs["pool"], inputs["idx"], outputs["window"], outputs["snap"],
                        inputs["rows_of"], inputs["z"], inputs["norm_w"], outputs["out"], lower_bound=LOWER_BOUND,
                        eps=NORM_EPS)


def post_call(prepared, inputs, outputs, shape):
    """A production entry's returned output into `out` (outside the timed window)."""
    result = getattr(prepared, "results", _Results()).pop(outputs["out"])
    if result is not None:
        outputs["out"].copy_(result.reshape(outputs["out"].shape))


# ---- production's kernels (external sides) ------------------------------------------------------------------------
#
# The engine's files at the image pin, byte for byte, from the external environment's `vendor/<vendor>/` tree, run
# with stand-ins for the SGLang helpers they import (HIP, gfx95, no CUDA / NPU / CPU, no PDL).


def _sglang_kda(vendor):
    import importlib.machinery
    import importlib.util
    import sys
    import types

    found = importlib.machinery.PathFinder.find_spec(vendor)
    if found is None or not found.submodule_search_locations:
        raise RuntimeError(f"no {vendor} on the external worker's path")
    root = list(found.submodule_search_locations)[0]
    false = lambda *args, **kwargs: False  # noqa: E731
    table = {
        "sglang.kernels.jit.utils": {"is_arch_support_pdl": false, "is_hip_runtime": lambda: True,
                                     "get_jit_cuda_arch": lambda: None},
        "sglang.srt.utils": {"get_device_sm": lambda: 0, "is_cuda": false, "is_hip": lambda: True,
                             "is_gfx95_supported": lambda: "gfx95" in torch.cuda.get_device_properties(0).gcnArchName,
                             "is_sm90_supported": false, "cdiv": lambda a, b: -(-a // b),
                             "cpu_has_amx_support": false, "is_cpu": false, "is_npu": false,
                             "next_power_of_2": lambda n: 1 << max(0, int(n) - 1).bit_length()},
    }
    for name, attrs in table.items():
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            sys.modules.setdefault(".".join(parts[:depth]), types.ModuleType(".".join(parts[:depth])))
        for key, value in attrs.items():
            setattr(sys.modules[name], key, value)
    modules = {}
    for name in ("fused_kda_conv_recurrent_verify", "fused_sigmoid_gating_recurrent", "fused_norm_gate",
                 "causal_conv1d_triton"):
        spec = importlib.util.spec_from_file_location(f"{vendor}_{name}", f"{root}/{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[name] = module
    return modules


def external_sglang_kda_verify(shape, inputs, outputs, vendor="sgl_1438dd8b"):
    """SGLang's KDA target verify on GLM-5.3-Flash (`KDAAttnBackend._forward_target_verify`,
    `srt/layers/attention/linear/kda_backend.py:1300-1430`) and the layer's gated RMSNorm after it
    (`FusedRMSNormGated`, `srt/models/glm5_next.py:568, 677`). Up to 16 requests (T 6 or 8): the fused Triton kernel
    `fused_kda_conv_gating_verify` (conv + gate + recurrence, snapshots); above: `causal_conv1d_update` over the
    [N, D, T] view, the contiguous copy SGLang makes of its output, and `fused_sigmoid_gating_delta_rule_update`
    (`is_kda`, `disable_state_update`). Then `rms_norm_gated` (sigmoid, eps 1e-5) on the bf16 output."""
    p = problem(shape)
    mods = _sglang_kda(vendor)
    n, t, h, dim = p["n"], p["t"], p["h"], p["dim"]
    fused = 1 <= n <= 16 and t in (6, 8)
    qsl = torch.arange(0, n * t + 1, t, dtype=torch.int32, device=inputs["proj"].device)

    def call(inputs, outputs):
        x, b = views(inputs, p)
        a = inputs["a"].unsqueeze(0)
        b = b.unsqueeze(0)
        A_log = inputs["A_log"].view(1, 1, h, 1)
        conv_state = inputs["conv_state"].transpose(-1, -2)
        window = outputs["window"].transpose(-1, -2)
        if fused:
            core = mods["fused_kda_conv_recurrent_verify"].fused_kda_conv_gating_verify(
                mixed_qkv=x, conv_weight=inputs["conv_weight"], conv_bias=None, conv_state=conv_state,
                conv_state_indices=inputs["idx"], intermediate_conv_window=window,
                intermediate_state_indices=inputs["rows_of"], a=a, b=b, A_log=A_log, dt_bias=inputs["dt_bias"],
                ssm_states=inputs["pool"], cache_indices=inputs["idx"], intermediate_states_buffer=outputs["snap"],
                scale=HEAD ** -0.5, T=t, num_q_heads=h, num_v_heads=h, head_k_dim=HEAD, head_v_dim=HEAD,
                lower_bound=LOWER_BOUND)
        else:
            conv = mods["causal_conv1d_triton"].causal_conv1d_update(
                x.view(n, t, -1).transpose(1, 2), conv_state, inputs["conv_weight"], None, activation="silu",
                conv_state_indices=inputs["idx"], intermediate_conv_window=window,
                intermediate_state_indices=inputs["rows_of"])
            flat = conv.transpose(1, 2).reshape(n * t, -1)
            q, k, v = flat.split([dim // 3] * 3, dim=-1)
            q, k, v = (part.unflatten(-1, (-1, HEAD)).unsqueeze(0) for part in (q, k, v))
            core = mods["fused_sigmoid_gating_recurrent"].fused_sigmoid_gating_delta_rule_update(
                A_log=A_log, a=a, dt_bias=inputs["dt_bias"], softplus_beta=1.0, softplus_threshold=20.0, q=q, k=k, v=v,
                b=b, initial_state_source=inputs["pool"], initial_state_indices=inputs["idx"], cu_seqlens=qsl,
                use_qk_l2norm_in_kernel=True, is_kda=True, disable_state_update=True,
                intermediate_states_buffer=outputs["snap"], intermediate_state_indices=inputs["rows_of"],
                cache_steps=t, lower_bound=LOWER_BOUND)
        core = core.view(1, n * t, h, HEAD)
        call.results[outputs["out"]] = mods["fused_norm_gate"].rms_norm_gated(
            core, inputs["z"].view(1, n * t, h, HEAD), inputs["norm_w"], None, activation="sigmoid", eps=NORM_EPS)

    call.results = _Results()
    return call
