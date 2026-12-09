"""FlyDSL bench task: the mix on normalized streams of the Qwen gated-residual hyper-connections (HyperConnections, gated
variant), bf16, prefill (Qwen3.8-Flash-Next, Qwen4-35B-A3B).

The hidden state carries four residual streams r[s] (s = 0..3, width HS, flattened [M, K], K = 4 HS, stream outer).
At a sub-layer boundary production combines the pending block output y into the streams and mixes them into the next
block's input (lowrank R):
  combine  r2[s] = r[s] + y * 2 sigmoid(inj[s] / 4)
  norm     xn[s] = r2[s] / sqrt(mean(r2[s]^2) + 1e-6) * (1 + w[s])        (per stream, of r2 as stored in bf16)
  mix      d = silu((xn @ W_down^T) / 4);  g = sigmoid(d @ W_up^T);  x = mean_s g[s] * xn[s]   ([HS])
The inject logits are a projection of the normalized streams, inj = xn @ W_inject^T. The engines place it two ways:
  carried (vLLM, TokenSpeed, ATOM, aiter): the mix emits the next combine's logits from its own xn (`inj_next`, extra
    rows of a merged down weight) and the combine reads them; xn never reaches memory;
  at the combine (SGLang): each mix keeps its xn in memory, and the combine computes its logits from the previous
    mix's xn (`xn_prev`) and that mixer's W_inject.

This task (`OP` mix): the mix on a normalized input, `(xn) -> x`.

Starting code (`kernels/aiter/`, aiter commit 7a8a0a37, byte-identical at 86f6e516, imports rewritten): aiter's FlyDSL
`hc_mix` (`hc_mix.py`; its 128-row limit lifted by running 128-row tiles).

Shape keys: `M` rows (tokens), `HS` stream width (2048 Qwen4, 2560 Qwen3.8), `R` lowrank (256 Qwen4, 320 Qwen3.8).
"""

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

OP = "mix"
SCENARIO = "prefill"
HC = 4
EPS = 1e-6
#: (inject logits at the combine, combine, norm inside the op, mix, the mix emits inject logits) per op.
_PARTS = {
    "combine": (False, True, False, False, False),
    "mix-inject": (False, False, True, True, True),
    "combine-mix-inject": (False, True, True, True, True),
    "inject-combine": (True, True, False, False, False),
    "mix": (False, False, False, True, False),
    "inject-combine-mix": (True, True, True, True, False),
}
#: An op with `-quant` also emits the per-token FP8 copy of its x (ATOM's attention sites, for their FP8 GEMM).
QUANT = OP.endswith("-quant")
BASE = OP[: -len("-quant")] if QUANT else OP
FP8_MAX = 448.0
AT_COMBINE, COMBINE, NORM, MIX, EMITS = _PARTS[BASE]
#: Ops that compute the inject logits at the combine (`AT_COMBINE`) or carry them from the mix.
L2MIX = BASE in ("combine-mix-inject", "mix-inject") and not (QUANT and SCENARIO == "prefill")


def _pad16(n):
    return -(-n // 16) * 16


def problem(shape):
    m = min(1 << 16, max(1, int(shape.get("M", 1))))
    # a drawn width snaps to the kernels' granules: HS a multiple of 512, R of 32
    hs = max(512, 512 * round(int(shape.get("HS", 2048)) / 512))
    r = max(32, 32 * round(int(shape.get("R", 256)) / 32))
    inject = 4 if EMITS and int(shape.get("S", 1)) == 1 else 0
    return {"m": m, "hs": hs, "k": HC * hs, "r": r, "inject": inject,
            # the merged [down | inject | 0] weight of this mixer and of the previous one (whose down output carries
            # the logits a combine reads), padded to 16 rows as vLLM stores them; R rows for a final mixer
            "np": _pad16(r + inject) if inject else r, "np_prev": _pad16(r + HC)}


def output_specs(shape):
    p = problem(shape)
    specs = {}
    if COMBINE:
        specs["r2"] = ((p["m"], p["k"]), torch.bfloat16)
    if NORM and AT_COMBINE:
        specs["xn"] = ((p["m"], p["k"]), torch.bfloat16)
    if MIX:
        specs["x"] = ((p["m"], p["hs"]), torch.bfloat16)
    if p["inject"]:
        specs["inj_next"] = ((p["m"], HC), torch.bfloat16)
    if QUANT:
        specs["q"] = ((p["m"], p["hs"]), torch.float8_e4m3fn)
        specs["scale"] = ((p["m"], 1), torch.float32)
    return specs


#: The output a side's returned results are filed under (one per call).
KEY = "x" if MIX else "r2"


def _bf16(x):
    return x.to(torch.bfloat16)


def pack_mfma(w):
    """aiter hc_mix's CDNA4 MFMA operand layout of an [N, K] bf16 matrix: [N/16, K/32, 4, 16, 8]."""
    n, k = w.shape
    return w.reshape(n // 16, 16, k // 32, 4, 8).permute(0, 2, 3, 1, 4).contiguous()


def pack_hc(w_down, w_up):
    """aiter's `pack_hc_weights` (what SGLang caches per layer at its first mix): W_down packed, and W_up with its four
    streams' rows interleaved, packed."""
    k, r = w_up.shape
    return pack_mfma(w_down), pack_mfma(w_up.reshape(HC, k // HC, r).permute(1, 0, 2).reshape(k, r))


def make_inputs(shape, seed, device):
    """The operands as production holds them (bf16 throughout), one GPU MODE-style standard-normal draw (D11, F2).

    `xn` `[M, K]`, the normalized streams; `w_down` `[R, K]`, `w_up` `[K, R]`; `w_down_p`, `w_up_p`: W_down and W_up
    in aiter hc_mix's packed layout (`pack_hc`), as SGLang caches them."""
    p = problem(shape)
    m, hs, k, r = p["m"], p["hs"], p["k"], p["r"]
    gen = torch.Generator(device=device).manual_seed(seed)

    def randn(*dims):
        return torch.randn(*dims, generator=gen, device=device)

    res = randn(m, HC, hs)
    y = randn(m, hs)
    inj = randn(m, HC)
    w = randn(k)
    prev = randn(m, HC, hs)
    w = _bf16(w)
    inputs = {}
    if not MIX or NORM:
        inputs["r"] = _bf16(res.reshape(m, k))
    if COMBINE:
        inputs["y"] = _bf16(y)
    if NORM:
        inputs["w"] = w
        if EMITS:
            # aiter's two-stage kernels read the norm weight as f32; a caller holding it so passes it through
            inputs["w32"] = w.float()
    if COMBINE and not AT_COMBINE:
        carried = torch.zeros(m, p["np_prev"], device=device)
        carried[:, :r] = randn(m, r)
        carried[:, r:r + HC] = inj
        carried = _bf16(carried)
        inputs["inj"] = carried[:, r:r + HC]
    if AT_COMBINE:
        xn_prev = prev * torch.rsqrt(prev.square().mean(-1, keepdim=True) + EPS)
        inputs["xn_prev"] = _bf16(xn_prev.reshape(m, k) * (1.0 + w.float()))
        inputs["w_inj"] = _bf16(randn(HC, k) * k ** -0.5)
    if MIX:
        w_down = randn(r, k) * k ** -0.5
        w_up = _bf16(randn(k, r) * r ** -0.5)
        inputs["w_up"] = w_up
        if EMITS:
            w_dm = torch.zeros(p["np"], k, device=device)
            w_dm[:r] = w_down
            if p["inject"]:
                w_dm[r:r + HC] = randn(HC, k) * k ** -0.5
            w_dm = _bf16(w_dm)
            inputs["w_dm"] = w_dm
            inputs["w_dmf"] = _bf16(w_dm.float() * (1.0 + w.float())[None, :])
        else:
            w_down = _bf16(w_down)
            down_p, up_p = pack_hc(w_down, w_up)
            inputs.update(w_down=w_down, w_down_p=down_p, w_up_p=up_p)
        if not NORM:
            xn = res * torch.rsqrt(res.square().mean(-1, keepdim=True) + EPS)
            inputs["xn"] = _bf16(xn.reshape(m, k) * (1.0 + w.float()))
    return inputs


# ---- reference -------------------------------------------------------------------------------------------------------


def _forward(inputs, p):
    """fp32 from the operands as stored: each output of the op."""
    m, hs, k, r = p["m"], p["hs"], p["k"], p["r"]
    out = {}
    if COMBINE:
        res = inputs["r"].to(REF).view(m, HC, hs)
        y = inputs["y"].to(REF)
        if AT_COMBINE:
            logit = inputs["xn_prev"].to(REF) @ inputs["w_inj"].to(REF).t()
        else:
            logit = inputs["inj"].to(REF)
        gate = 2.0 * torch.sigmoid(logit / HC)
        out["r2"] = (res + y[:, None, :] * gate[:, :, None]).reshape(m, k)
    elif NORM:
        r2 = inputs["r"].to(REF).view(m, HC, hs)
    if NORM:
        # The norm reads the combined residual as stored (bf16), as the next sub-layer reads it.
        stored = r2.to(torch.bfloat16).to(REF)
        w1 = 1.0 + inputs["w"].to(REF).view(HC, hs)
        out["xn"] = (stored * torch.rsqrt(stored.square().mean(-1, keepdim=True) + EPS) * w1).reshape(m, k)
    elif MIX:
        xn = inputs["xn"].to(REF).view(m, HC, hs)
    if not MIX:
        return out
    xf = xn.reshape(m, k)
    w_d = inputs["w_dm"].to(REF)[:r] if EMITS else inputs["w_down"].to(REF)
    d = torch.nn.functional.silu((xf @ w_d.t()) / HC)
    g = (d @ inputs["w_up"].to(REF).t()).view(m, HC, hs)
    out["x"] = (torch.sigmoid(g) * xn).mean(1)
    if p["inject"]:
        out["inj_next"] = xf @ inputs["w_dm"].to(REF)[r:r + HC].t()
    if QUANT:
        x = out["x"]
        scale = x.abs().amax(1, keepdim=True) / FP8_MAX
        u = torch.where(scale > 0, x / scale.clamp_min(1e-300), torch.zeros_like(x))
        out["q"] = _fp8_rne(u)
        out["scale"] = scale
    return out


def _fp8_rne(u):
    """E4M3FN round-to-nearest-even of u (saturating at +-448), as fp32."""
    return u.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(REF)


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
    return _forward(inputs, problem(shape))


# ---- the starting code ----------------------------------------------------------------------------------------------


class _Held:
    """Results a call returned, kept until `post_call` collects them: each held with the output tensor it belongs to
    and found by identity (`is`), so a later tensor allocated at the same address is never taken for it."""

    def __init__(self):
        self.items = []

    def __setitem__(self, key, value):
        self.items = [item for item in self.items if item[0] is not key] + [(key, value)]

    def pop(self, key, default=None):
        for index, (held, value) in enumerate(self.items):
            if held is key:
                del self.items[index]
                return value
        return default


class _Prepared:
    def __init__(self, op):
        self.op = op
        self.results = _Held()


def prepare(shape, inputs, outputs, launch=None):
    """The starting code's entry (`kernels/aiter/hc_entry.py` `hc_launcher`); the task has no launch space (the entry
    picks its own tiling)."""
    if launch:
        raise ValueError("this task's bars name no launch")
    from kernels.aiter.hc_entry import hc_launcher

    return _Prepared(hc_launcher(OP))


def run(prepared, inputs, outputs, shape):
    """`hc_mix(xn, w_down_p, w_up_p)`.
    The entries return their outputs, which `post_call` copies outside the timed window."""
    p = problem(shape)
    r = p["r"]
    op = prepared.op
    if OP == "combine":
        got = op(inputs["r"], inputs["y"], inputs["inj"], None, HC, EPS)
        names = ("r2",)
        got = None if got is None else (got,)
    elif BASE in ("mix-inject", "combine-mix-inject"):
        w_dm = inputs["w_dm"]
        lead = (inputs["r"], inputs["y"], inputs["inj"]) if COMBINE else (inputs["r"],)
        got = op(*lead, inputs["w32"], w_dm[:r], inputs["w_up"], w_dm[r:r + HC] if p["inject"] else None, HC, EPS,
                 w_down_merged=w_dm)
        names = ("r2", "x", "inj_next", "q", "scale") if QUANT else ("r2", "x", "inj_next")
    elif OP == "mix":
        got = op(inputs["xn"], inputs["w_down_p"], inputs["w_up_p"])
        names = ("x",)
        got = None if got is None else (got,)
    elif OP == "inject-combine":
        got = op(inputs["r"], inputs["y"], inputs["xn_prev"], inputs["w_inj"], None, eps=EPS)
        names = ("r2",)
        got = None if got is None else got[:1]
    else:
        got = op(inputs["r"], inputs["y"], inputs["xn_prev"], inputs["w_inj"], inputs["w"], inputs["w_down_p"],
                 inputs["w_up_p"], eps=EPS)
        names = ("r2", "xn", "x")
    if got is not None:  # a call that returns nothing leaves the outputs as they were
        prepared.results[outputs[KEY]] = dict(zip(names, got))


def post_call(prepared, inputs, outputs, shape):
    """A side's returned tensors copied into the outputs (outside the timed window): a dict by output name."""
    result = getattr(prepared, "results", _Held()).pop(outputs[KEY], None)
    if result is None:
        return
    for name, value in result.items():
        if callable(value):  # a production convention undone here, outside the timed window
            value = value()
        if name in outputs and value is not None:
            outputs[name].copy_(value)


# ---- production's kernels (external sides) ------------------------------------------------------------------------
#
# Each production file is the engine's file at the image pin, byte for byte, in the external environment (`vendor/`, or
# the environment's aiter tree); it runs with stand-ins for the engine modules it imports, which return what the
# engine's own helpers return on gfx950 (HIP, no CUDA, no PDL). Production's load-time weight packing runs in the
# side's `stage`, outside the timed window. A production entry returns its outputs; `post_call` copies them.


def _stubs(table):
    import sys
    import types

    for name, attrs in table.items():
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            sys.modules.setdefault(".".join(parts[:depth]), types.ModuleType(".".join(parts[:depth])))
        for key, value in attrs.items():
            setattr(sys.modules[name], key, value)


def _packages(top, names):
    """Stand-ins for package inits (`names`, dotted, under `top`) that load compiled modules or the rest of the engine:
    each gets the real directory as its `__path__`, so the submodules the externals import are the environment's
    files, unchanged."""
    import importlib.machinery
    import sys
    import types

    found = importlib.machinery.PathFinder.find_spec(top)
    if found is None or not found.submodule_search_locations:
        raise RuntimeError(f"no {top} on the external worker's path")
    roots = list(found.submodule_search_locations)
    for name in names:
        below = name[len(top):].replace(".", "/")
        package = types.ModuleType(name)
        package.__path__ = [root + below for root in roots]
        sys.modules.setdefault(name, package)


def _gfx():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0].lower()


def _aiter_env():
    """aiter's FlyDSL packages from the external environment's aiter tree, with stand-ins for its package inits (which
    load its compiled modules) and for `aiter.jit.utils.chip_info`, whose `get_gfx_runtime` and
    `get_lds_capacity_bytes` return what aiter's do on the GPU (its LDS table: 160 KiB on gfx950, 64 KiB on gfx942)."""
    _packages("aiter", ("aiter", "aiter.ops", "aiter.ops.flydsl", "aiter.ops.flydsl.kernels", "aiter.jit",
                        "aiter.jit.utils", "aiter.utility"))
    lds = {"gfx942": 64 * 1024, "gfx950": 160 * 1024}
    _stubs({"aiter.jit.utils.chip_info": {
        "get_gfx_runtime": _gfx, "get_gfx": _gfx,
        "get_cu_num": lambda: torch.cuda.get_device_properties(0).multi_processor_count,
        "get_lds_capacity_bytes": lambda gfx=None: lds[(gfx or _gfx()).split(":")[0]]}})


class _Off:
    def __call__(self, *args, **kwargs):
        return False


def _vllm_hc(vendor="vllm_f0b1907a"):
    """vLLM's AMD qwen4_exp HC Triton glue (`vllm/models/qwen4_exp/amd/ops/hc.py`, and the NVIDIA module's up + gate
    mix kernel it imports) from the environment's `vendor/`, with stand-ins for the vLLM modules they import:
    `current_platform.is_arch_support_pdl()` False (ROCm), `vllm.triton_utils` the environment's Triton, and
    `direct_register_custom_op` a no-op (the ops are called directly)."""
    import importlib
    import types

    import triton

    platform = types.SimpleNamespace(is_arch_support_pdl=_Off())
    _stubs({"vllm.platforms": {"current_platform": platform},
            "vllm.triton_utils": {"tl": triton.language, "triton": triton},
            "vllm.utils.torch_utils": {"direct_register_custom_op": lambda *args, **kwargs: None}})
    nvidia = importlib.import_module(f"{vendor}.nvidia_ops_hc")
    _stubs({"vllm.models.qwen4_exp.nvidia.ops.hc": {"_hc_up_gate_mix_triton_kernel":
                                                     nvidia._hc_up_gate_mix_triton_kernel}})
    return importlib.import_module(f"{vendor}.amd_ops_hc")


def _amd_kernels_hc():
    """amd-kernels' FlyDSL HC package for (4 streams, 2048, rank 256) from the environment's `vendor/`
    (`amd_kernels.norm` is a stand-in for its init, which imports every norm family), over aiter's FlyDSL helpers."""
    import importlib

    _aiter_env()
    _packages("amd_kernels", ("amd_kernels.norm",))
    return importlib.import_module("amd_kernels.norm.hc_mix_hc4_h2048_r256")


#: vLLM's AMD qwen4_exp HC row thresholds (`hyperconnection.py`): the AITER two-stage kernels up to 2 rows (with the
#: fused HC on; combine_and_mix only), the amd-kernels two-kernel site up to 16, its four-kernel site up to 192, the
#: Triton + GEMM chain above.
VLLM_TWO_STAGE_MAX, VLLM_TWO_KERNEL_MAX, VLLM_FUSED_MAX = 2, 16, 192
#: aiter cfd29639's tuned rows for vLLM's down GEMM on the merged weight (`aiter/configs/model_configs/
#: qwen4_35b_a3b_bf16_tuned_gemm.csv`, gfx950, 256 CUs, K 8192): one row per width N at M 8192, a hipBLASLt solution
#: by index; `getPaddedM` level 1 maps M 4097..8192 to it. Every other M runs `F.linear`.
VLLM_HIPBLASLT = {272: 17162, 256: 20160}
VLLM_HIPBLASLT_M = (4097, 8192)


def _vllm_down_gemm(p):
    """Refuses the shapes where production's down GEMM is a tuned hipBLASLt solution: this side runs `F.linear`, and
    the solution's kernel is not in the evaluation image's hipBLASLt, so those shapes are unjudged."""
    low, high = VLLM_HIPBLASLT_M
    if low <= p["m"] <= high and p["k"] == 8192 and p["np"] in VLLM_HIPBLASLT:
        raise ValueError(f"production's down GEMM at M {p['m']} (N {p['np']}, K 8192) is aiter's tuned hipBLASLt "
                         f"solution {VLLM_HIPBLASLT[p['np']]}, which this side does not carry")


def _vllm_qwen4(p):
    if (p["hs"], p["r"]) != (2048, 256):
        raise ValueError("vLLM's fused HC serves (4, 2048, 256) only (amd-kernels' route table)")


def _amd_stage(hc, p):
    r, ni = p["r"], p["inject"]

    def stage(inputs):
        w_dm = inputs["w_dm"]
        down, up, w1 = hc.pack_hc_mix_weights(w_dm[:r], inputs["w_up"], w_dm[r:r + ni] if ni else None, inputs["w"])
        return {**inputs, "fused_down": down, "fused_up": up, "fused_w1": w1}

    return stage


def external_vllm_combine_and_mix(shape, inputs, outputs):
    """vLLM's `GatedResidual.combine_and_mix` (vllm 683f0b06, image f0b1907a, `vllm/models/qwen4_exp/amd/
    hyperconnection.py` `_hc_fused_combine_and_mix`), as Qwen4-35B-A3B's (4, 2048, 256) sites run it:
    - rows <= 2 with inject rows: aiter cfd29639's `flydsl_gr_two_stage_combine_and_mix` on the norm-folded merged
      weight (`fold_w=True`, `w_down_merged=w_dmf`);
    - rows <= 16: amd-kernels `hc_combine_mix` (ticketed split-K down + up, two kernels);
    - rows <= 192: amd-kernels `hc_apply_inject` then `hc_mix` with its sums of squares (four kernels);
    - above: Triton `_hc_combine_norm`, the down GEMM on the merged weight (vLLM's `rocm_unquantized_gemm_impl` ->
      aiter `tgemm.mm`: no tuned row at these M, so `F.linear`, hipBLASLt), Triton `_hc_silu` and `hc_up_gate_mix`.
      At M 4097..8192 the tuned row's hipBLASLt solution runs instead (`VLLM_HIPBLASLT`): refused here.
    `stage` packs the weights for amd-kernels (`pack_hc_mix_weights`, load time in vLLM)."""
    if OP != "combine-mix-inject":
        raise ValueError("vLLM's combine_and_mix is the combine-mix-inject op")
    p = problem(shape)
    m, r, ni = p["m"], p["r"], p["inject"]
    _vllm_qwen4(p)
    if m <= VLLM_TWO_STAGE_MAX and ni:
        _aiter_env()
        from aiter.ops.flydsl.kernels.hyper_connection_gated_residual import flydsl_gr_two_stage_combine_and_mix

        def call(inputs, outputs):
            w = inputs["w_dmf"]
            r2, x, inj_next = flydsl_gr_two_stage_combine_and_mix(
                residual=inputs["r"], block_output=inputs["y"], injection=inputs["inj"], norm_weight=inputs["w"],
                w_down=w[:r], w_up=inputs["w_up"], w_inject=w[r:r + HC], hc_count=HC, eps=EPS, w_down_merged=w,
                fold_w=True)
            call.results[outputs[KEY]] = {"r2": r2, "x": x, "inj_next": inj_next}

        call.results = _Held()
        return call
    if m <= VLLM_FUSED_MAX:
        hc = _amd_kernels_hc()

        def call(inputs, outputs):
            args = (inputs["fused_down"], inputs["fused_up"], inputs["fused_w1"], r, ni, EPS)
            if m <= VLLM_TWO_KERNEL_MAX:
                out, x, inj_next = hc.hc_combine_mix(inputs["r"], inputs["y"], inputs["inj"], *args)
            else:
                out, sumsq = hc.hc_apply_inject(inputs["r"], inputs["y"], inputs["inj"])
                x, inj_next = hc.hc_mix(out, *args, sumsq)
            call.results[outputs[KEY]] = {"r2": out, "x": x, "inj_next": inj_next}

        call.results = _Held()
        return _amd_stage(hc, p), call
    _vllm_down_gemm(p)
    ops = _vllm_hc()

    def call(inputs, outputs):
        out, xn = ops._hc_combine_norm(inputs["r"], inputs["y"], inputs["inj"], inputs["w"], EPS, HC)
        down = torch.nn.functional.linear(xn, inputs["w_dm"])
        x = ops.hc_up_gate_mix(ops._hc_silu(down[:, :r], HC), xn, inputs["w_up"])
        call.results[outputs[KEY]] = {"r2": out, "x": x, "inj_next": down[:, r:r + ni]}

    call.results = _Held()
    return call


def external_vllm_mix(shape, inputs, outputs):
    """vLLM's `GatedResidual.mix` (vllm 683f0b06, image f0b1907a, `_hc_fused_mix`), as Qwen4-35B-A3B's (4, 2048, 256)
    sites run it (layer 0's attention site, the layer after a per-layer embedding, the MTP layer): rows <= 16
    amd-kernels `hc_combine_mix(h, None, None, ...)` (two kernels, no combine); rows <= 192 amd-kernels `hc_mix` (it
    computes the sums of squares itself); above, Triton `_grouped_gemma_rmsnorm`, the down GEMM on the merged weight
    (`F.linear`: aiter tuned_gemm has no row for these M; at M 4097..8192 its row's hipBLASLt solution, refused here),
    Triton `_hc_silu` and `hc_up_gate_mix`."""
    if OP != "mix-inject":
        raise ValueError("vLLM's mix is the mix-inject op")
    p = problem(shape)
    m, r, ni = p["m"], p["r"], p["inject"]
    _vllm_qwen4(p)
    if m <= VLLM_FUSED_MAX:
        hc = _amd_kernels_hc()

        def call(inputs, outputs):
            args = (inputs["fused_down"], inputs["fused_up"], inputs["fused_w1"], r, ni, EPS)
            if m <= VLLM_TWO_KERNEL_MAX:
                _, x, inj_next = hc.hc_combine_mix(inputs["r"], None, None, *args)
            else:
                x, inj_next = hc.hc_mix(inputs["r"], *args)
            call.results[outputs[KEY]] = {"x": x, "inj_next": inj_next}

        call.results = _Held()
        return _amd_stage(hc, p), call
    _vllm_down_gemm(p)
    ops = _vllm_hc()

    def call(inputs, outputs):
        xn = ops._grouped_gemma_rmsnorm(inputs["r"], inputs["w"], EPS, HC)
        down = torch.nn.functional.linear(xn, inputs["w_dm"])
        x = ops.hc_up_gate_mix(ops._hc_silu(down[:, :r], HC), xn, inputs["w_up"])
        call.results[outputs[KEY]] = {"x": x, "inj_next": down[:, r:r + ni]}

    call.results = _Held()
    return call


def external_vllm_combine(shape, inputs, outputs):
    """vLLM's `GatedResidual.combine` (vllm 683f0b06, image f0b1907a; the combine before a per-layer embedding):
    `hc_combine` -> Triton `_hc_combine` (`vllm/models/qwen4_exp/amd/ops/hc.py`)."""
    if OP != "combine":
        raise ValueError("vLLM's combine is the combine op")
    ops = _vllm_hc()

    def call(inputs, outputs):
        call.results[outputs[KEY]] = {"r2": ops._hc_combine(inputs["r"], inputs["y"], inputs["inj"], HC)}

    call.results = _Held()
    return call


#: ATOM's Qwen3.8 HC thresholds (`atom/model_ops/qwen4_exp/hyperconnection.py` HC_ROWS_MAX, HC_QUANT_ROWS_MAX): the
#: fused row kernels (`hc_rows`, no quant) up to 2 rows; above, the combine + norm kernel, the two GEMMs aiter's
#: tuned_gemm routes, the scaled SiLU and the gated mean (an attention site up to 1024 rows quantizes its mix for its
#: per-token FP8 consumer: the -quant ops).
ATOM_ROWS_MAX, ATOM_QUANT_ROWS_MAX = 2, 1024


def _atom_hc(vendor="atom_73442a39"):
    """ATOM's HC files (`ops/hc_fused.py`, `ops/gated.py` at 73442a39) and aiter e161aeea8's GEMM backends from the
    environment: stand-ins for aiter's package inits (they load its compiled core; `aiter.plugin`, which holds `route`,
    runs as written), `aiter.logger`, `aiter.QuantType` (gated.py's import; no quant path here reads it) and
    `aiter.jit.utils.chip_info`, returning what aiter's does on the GPU."""
    import enum
    import importlib
    import importlib.machinery
    import logging
    import os
    import sys

    found = importlib.machinery.PathFinder.find_spec("aiter")
    if found is None or not found.submodule_search_locations:
        raise RuntimeError("no aiter tree on the external worker's path")
    root = list(found.submodule_search_locations)[0]
    names = []
    for here, _, files in os.walk(root):
        if "__init__.py" in files:
            rel = os.path.relpath(here, root)
            name = "aiter" if rel == "." else "aiter." + rel.replace(os.sep, ".")
            if name != "aiter.plugin":
                names.append(name)
    _packages("aiter", tuple(sorted(names)))

    class QuantType(enum.Enum):
        per_Token = 1

    sys.modules["aiter"].logger = logging.getLogger("aiter")
    sys.modules["aiter"].QuantType = QuantType
    _stubs({"aiter.jit.utils.chip_info": {
        "get_gfx_runtime": _gfx, "get_gfx": _gfx,
        "get_cu_num": lambda *args, **kwargs: torch.cuda.get_device_properties(0).multi_processor_count,
        "get_lds_capacity_bytes": lambda gfx=None: {"gfx942": 64 * 1024, "gfx950": 160 * 1024}[(gfx or _gfx())]}})
    return (importlib.import_module(f"{vendor}.hc_fused"), importlib.import_module(f"{vendor}.gated"),
            os.path.join(root, "configs", "model_configs", "qwen38_flash_next_bf16_tuned_gemm.csv"))


def _next_pow2(n):
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _padded_m(m, n, k, level):
    """aiter's `getPaddedM` (csrc/py_itfs_cu/gemm_common.cu at e161aeea8), transcribed."""
    if level == 0:
        if 0 < m < 16:
            return _next_pow2(m)
        for top, step in ((256, 16), (1024, 32), (4096, 64)):
            if m <= top:
                return (m + step - 1) // step * step
        return (m + 127) // 128 * 128
    return 8192 if m > 8192 and n > 4096 else _next_pow2(m)


def _skinny_default(m, n, k, cu_num):
    """aiter tuned_gemm's `is_skinny_default_shape` for bf16, transcribed."""
    return k % 8 == 0 and ((((m == 1 and n <= 2 * cu_num) or (1 < m <= 4 and n <= cu_num)) and k <= 9216)
                           or (4 < m <= 8 and n <= cu_num and k <= 5120) or (8 < m <= 16 and n <= cu_num and k <= 256))


def _atom_gemm(table, m, n, k):
    """The bf16 GEMM `a [m, k] @ w [n, k]^T` as ATOM's `tgemm.mm(a, w, otype=bf16)` runs it: aiter e161aeea8 tuned_gemm's
    `get_GEMM_A16W16_config` on gfx950 (transcribed): the tuned row (gfx950, CU count, M, N, K, bf16 in and out, no
    bias / scale / preshuffle) at M, then at `getPaddedM` level 0, then 1; no row: the skinny kernel where
    `is_skinny_default_shape` holds (no such shape here), else torch (`F.linear`). A FlyDSL row runs aiter's
    `flydsl_hgemm` with the row's kernel parameters (tuned_gemm `flydsl_gemm`), a Triton row aiter's
    `gemm_a16w16`. Returns `(gemm, description)`."""
    import csv

    cu_num = torch.cuda.get_device_properties(0).multi_processor_count
    rows = {}
    with open(table) as f:
        for row in csv.DictReader(f):
            if (row["gfx"], int(row["cu_num"]), row["bias"], row["dtype"], row["outdtype"], row["scaleAB"],
                    row["bpreshuffle"]) == (_gfx(), cu_num, "False", "torch.bfloat16", "torch.bfloat16", "False",
                                            "False"):
                rows[(int(row["M"]), int(row["N"]), int(row["K"]))] = row
    config = None
    for level in (None, 0, 1):
        config = rows.get((m if level is None else _padded_m(m, n, k, level), n, k))
        if config is not None:
            break
    if config is None:
        if _skinny_default(m, n, k, cu_num):
            raise ValueError(f"aiter's skinny default for M {m} N {n} K {k} is not carried")
        return (lambda a, w: torch.nn.functional.linear(a, w)), "F.linear (aiter tuned_gemm: no tuned row)"
    if config["libtype"] == "triton":
        from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

        return (lambda a, w: gemm_a16w16(a, w, bias=None, dtype=torch.bfloat16, y=None)), "aiter Triton gemm_a16w16"
    if config["libtype"] != "flydsl":
        raise ValueError(f"aiter tuned row libtype {config['libtype']} is not carried")
    from aiter.ops.flydsl import gemm_kernels

    c = gemm_kernels.get_flydsl_hgemm_kernel_params(config["kernelName"])
    skinny = c["policy"] in (gemm_kernels.SKINNY_POLICY, gemm_kernels.RING_POLICY, gemm_kernels.RING_SPLITK_POLICY)
    if skinny or c["policy"] in ("bs", *gemm_kernels.TDM_POLICIES):
        policy = c["policy"]
    else:
        policy = "ht" if c["use_half_tile_interleaved"] else "ft"

    def gemm(a, w):
        y = gemm_kernels.flydsl_hgemm(a, w, out=None, bias=None, block_m=c["block_m"], block_n=c["block_n"],
                                      block_k=c["block_k"], split_k=c["split_k"], m_waves=c["m_waves"],
                                      n_waves=c["n_waves"], k_waves=c["k_waves"], stages=c["stages"],
                                      group_m=c["group_m"], k_stagger=c["k_stagger"],
                                      b_non_temporal=c["b_non_temporal"], policy=policy,
                                      out_dtype=None if skinny else torch.bfloat16, bpreshuffle=False)
        return y if y.dtype == torch.bfloat16 else y.to(torch.bfloat16)

    return gemm, f"aiter FlyDSL hgemm {config['kernelName']}"


def _atom_mix(p, combine, quant=False):
    """ATOM's `Qwen4ExpHyperConnection._mix_fused` for `p`'s rows, `combine` with the deferred combine of the previous
    sub-layer, `quant` with the per-token FP8 copy (`mix_fused_quant`, 3 to 1024 rows): returns `call(inputs) ->
    (streams, mixed, inject logits[, fp8, scale])`."""
    hcf, gated, table = _atom_hc()
    m, hs, k, r, ni = p["m"], p["hs"], p["k"], p["r"], p["inject"]
    if (hs, r) != (2560, 320):
        raise ValueError("ATOM's fused HC serves Qwen3.8's (4, 2560, 320)")
    if quant and not ATOM_ROWS_MAX < m <= ATOM_QUANT_ROWS_MAX:
        raise ValueError(f"ATOM quantizes the mix for 3 to {ATOM_QUANT_ROWS_MAX} rows, not {m}")
    if m <= ATOM_ROWS_MAX:
        chunks = hcf.hc_row_chunks(hs, HC)

        def call(inputs):
            return hcf.hc_rows(inputs["r"], inputs["w"], inputs["w_dm"][:r + ni], inputs["w_up"], EPS, HC, bool(ni),
                               chunks, inputs["y"] if combine else None, inputs["inj"] if combine else None)

        return call
    down, _ = _atom_gemm(table, m, r + ni, k)
    up, _ = _atom_gemm(table, m, k, r)

    def call(inputs):
        h, normed = hcf.hc_combine_norm(inputs["r"], inputs["w"], EPS, HC, inputs["y"] if combine else None,
                                        inputs["inj"] if combine else None)
        d = down(normed, inputs["w_dm"][:r + ni])
        gate = gated.scaled_silu(d[:, :r], HC)
        raw = d[:, r:r + ni] if ni else None
        if quant:
            mixed, q, scale = hcf.hc_gated_mean_quant(normed, up(gate, inputs["w_up"]), HC, torch.float8_e4m3fn)
            return h, mixed, raw, q, scale
        return h, hcf.hc_gated_mean(normed, up(gate, inputs["w_up"]), HC), raw

    return call


def external_atom_combine_and_mix(shape, inputs, outputs):
    """ATOM's MLP-side hyper-connection (73442a39, `models/qwen4_exp.py` decoder layer `mlp_hyper_connection.mix_fused(
    streams, (sub_output, raw))`, `model_ops/qwen4_exp/hyperconnection.py` `_mix_fused`), as Qwen3.8's (4, 2560, 320)
    sites run it: up to 2 rows `hc_rows` (Triton `_hc_pre_kernel` + `_hc_mix_kernel`); above, Triton
    `hc_combine_norm` (`_hc_combine_norm_kernel`, its rows variant from 256 rows), the [down | inject] GEMM
    (`tgemm.mm`), Triton `scaled_silu`, the up GEMM and Triton `hc_gated_mean`; the GEMMs as aiter e161aeea8's
    tuned_gemm routes each M (`_atom_gemm`). ATOM keeps the merged weight unpadded (R + 4 rows) and its logits at
    that row pitch: the side reads the task's merged weight's first R + 4 rows (a view, the same bytes) and the logits
    at the task's pitch (its kernels take any stride)."""
    if OP != "combine-mix-inject":
        raise ValueError("ATOM's mix_fused with a pending combine is the combine-mix-inject op")
    call_mix = _atom_mix(problem(shape), True)

    def call(inputs, outputs):
        h, mixed, raw = call_mix(inputs)
        call.results[outputs[KEY]] = {"r2": h, "x": mixed, "inj_next": raw}

    call.results = _Held()
    return call


def external_atom_mix(shape, inputs, outputs):
    """ATOM's hyper-connection without a pending combine (layer 0's and the per-layer-embedding layer's attention
    sites above the quant range: `mix_fused(streams, None)`), the same chain with the combine off."""
    if OP != "mix-inject":
        raise ValueError("ATOM's mix_fused without a pending combine is the mix-inject op")
    call_mix = _atom_mix(problem(shape), False)

    def call(inputs, outputs):
        _, mixed, raw = call_mix(inputs)
        call.results[outputs[KEY]] = {"x": mixed, "inj_next": raw}

    call.results = _Held()
    return call


def external_atom_combine_and_mix_quant(shape, inputs, outputs):
    """ATOM's attention-side hyper-connection with a pending combine, quantized for its per-token FP8 consumer (73442a39,
    decoder layer `attn_hyper_connection.mix_fused_quant(streams, pending, float8_e4m3fn)`, 3 to 1024 rows): the
    `_mix_fused` chain of `external_atom_combine_and_mix` with Triton `hc_gated_mean_quant`
    (`_hc_gated_mean_quant_kernel`: the bf16 mix, its FP8 copy and per-token scale) in place of the gated mean."""
    if OP != "combine-mix-inject-quant":
        raise ValueError("ATOM's mix_fused_quant with a pending combine is the combine-mix-inject-quant op")
    call_mix = _atom_mix(problem(shape), True, quant=True)

    def call(inputs, outputs):
        h, mixed, raw, q, scale = call_mix(inputs)
        call.results[outputs[KEY]] = {"r2": h, "x": mixed, "inj_next": raw, "q": q, "scale": scale}

    call.results = _Held()
    return call


def external_atom_mix_quant(shape, inputs, outputs):
    """ATOM's attention-side hyper-connection without a pending combine (layer 0, the per-layer-embedding layer),
    quantized for its per-token FP8 consumer (`mix_fused_quant(streams, None, float8_e4m3fn)`, 3 to 1024 rows)."""
    if OP != "mix-inject-quant":
        raise ValueError("ATOM's mix_fused_quant without a pending combine is the mix-inject-quant op")
    call_mix = _atom_mix(problem(shape), False, quant=True)

    def call(inputs, outputs):
        _, mixed, raw, q, scale = call_mix(inputs)
        call.results[outputs[KEY]] = {"x": mixed, "inj_next": raw, "q": q, "scale": scale}

    call.results = _Held()
    return call


def external_atom_combine(shape, inputs, outputs):
    """ATOM's deferred combine materialized without a mix (`Qwen4ExpHyperConnection.apply_pending` before the
    per-layer embedding and as the MTP drafter's final state): `combine_inject` -> Triton `_combine_inject_kernel`
    (`model_ops/qwen4_exp/ops/gated.py`; it makes the strided logits contiguous first)."""
    if OP != "combine":
        raise ValueError("ATOM's apply_pending is the combine op")
    _, gated, _ = _atom_hc()

    def call(inputs, outputs):
        call.results[outputs[KEY]] = {"r2": gated.combine_inject(inputs["r"], inputs["y"], inputs["inj"], HC)}

    call.results = _Held()
    return call


#: SGLang 13d190d0's HIP row thresholds (`srt/layers/hyperconnection.py`, `hc_mix_flydsl.py`): the Triton combine +
#: next norm up to 512 rows, aiter's FlyDSL hc_mix up to 128, the BLAS + Triton prefill mix from 2048.
SGLANG_COMBINE_NORM_MAX, SGLANG_FLYDSL_MIX_MAX, SGLANG_PREFILL_MIX_MIN = 512, 128, 2048
#: SGLang's split combine serves up to 32 rows (`hyperconnection.py` `combine`); Qwen3.8's HS 2560 meets its layout
#: test (HC HS / 8 vectors a multiple of 8 x 160), Qwen4's 2048 does not.
SGLANG_SPLIT_COMBINE_MAX = 32


def _split_combine_ok(hs):
    vecs = HC * hs // 8
    return vecs % (8 * 160) == 0 and (hs // 8) % (vecs // 8) == 0


def _sglang_jit():
    """SGLang's JIT op wrappers (`sglang.kernels.ops.elementwise.hc_combine`, `...layernorm.grouped_gemma_rmsnorm`)
    from the environment's `vendor/sglang` (the image's files; `load_jit` builds the HIP sources it carries with
    hipcc against the environment's tvm_ffi), with a stand-in for the SGLang module the wrappers' imports reach that
    a kernel build never uses (`sglang.srt.utils.device.is_cuda`: False on ROCm)."""
    import importlib
    import sys
    import types

    importlib.import_module("sglang.srt.utils")  # the vendored package inits first: a stand-in leaf goes under them
    device = types.ModuleType("sglang.srt.utils.device")
    device.is_cuda, device.get_cuda_version = (lambda: False), (lambda: None)
    sys.modules.setdefault("sglang.srt.utils.device", device)
    combine = importlib.import_module("sglang.kernels.ops.elementwise.hc_combine")
    norm = importlib.import_module("sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm")
    return combine, norm


def _sglang_mix(p, vendor=None):
    """SGLang's mix body on a given xn (`GatedResidual.mix` past its `hc_norm`) by rows: aiter's FlyDSL `hc_mix` (the
    image's aiter, byte-identical to main's file, on the image's FlyDSL 0.4.2) up to 128 rows; from 2048 rows on HIP
    where the image has it (`vendor`, 13d190d0), `hc_mix_prefill` (`srt/layers/hc_triton.py`: the down GEMM through
    `F.linear`, then Triton `_hc_mix_up_kernel` with the gate and the stream mean in its epilogue); in between,
    torch.compile (pending)."""
    import importlib

    m = p["m"]
    if m <= SGLANG_FLYDSL_MIX_MAX:
        _aiter_env()
        from aiter.ops.flydsl.hc_mix import hc_mix

        return lambda inputs, xn: hc_mix(xn, inputs["w_down_p"], inputs["w_up_p"])
    if vendor is not None and m >= SGLANG_PREFILL_MIX_MIN:
        triton_hc = importlib.import_module(f"{vendor}.hc_triton")
        return lambda inputs, xn: triton_hc.hc_mix_prefill(xn, inputs["w_down"], inputs["w_up"], HC, p["hs"])
    raise ValueError(f"{m} rows: SGLang's torch.compile mix (pending)")


def external_sglang_qwen4_boundary(shape, inputs, outputs, vendor="sgl_13d190d0"):
    """SGLang's Qwen4 sub-layer boundary (image 13d190d0, `srt/models/qwen4_exp.py` `_attn_combine` / `_ffn_combine`
    then the next `GatedResidual.mix`): up to 512 rows `combine_and_normalize` -> Triton `hc_combine_norm`
    (`srt/layers/hc_triton.py`: the combine with its inject dot products and the next sub-layer's per-stream norm),
    above it the JIT HIP `hc_combine` then the mix's `hc_norm` (JIT HIP `grouped_gemma_rmsnorm`); then the mix body
    on that xn (`_sglang_mix`)."""
    import importlib

    if OP != "inject-combine-mix":
        raise ValueError("SGLang's boundary is the inject-combine-mix op")
    p = problem(shape)
    if p["hs"] & (p["hs"] - 1):
        raise ValueError("SGLang's hc_combine_norm needs a power-of-two stream width (Qwen4's 2048)")
    mix = _sglang_mix(p, vendor)
    if p["m"] <= SGLANG_COMBINE_NORM_MAX:
        triton_hc = importlib.import_module(f"{vendor}.hc_triton")

        def combine_norm(inputs):
            return triton_hc.hc_combine_norm(inputs["y"], inputs["r"], inputs["xn_prev"], inputs["w_inj"],
                                             inputs["w"], EPS, HC, p["hs"])
    else:
        combine, norm = _sglang_jit()

        def combine_norm(inputs):
            r2 = combine.hc_combine(inputs["y"], inputs["r"], inputs["xn_prev"], inputs["w_inj"], HC, p["hs"])
            return r2, norm.grouped_gemma_rmsnorm(r2, inputs["w"], p["hs"], EPS)

    def call(inputs, outputs):
        r2, xn = combine_norm(inputs)
        call.results[outputs[KEY]] = {"r2": r2, "xn": xn, "x": mix(inputs, xn)}

    call.results = _Held()
    return call


def external_sglang_q38_boundary(shape, inputs, outputs):
    """SGLang's Qwen3.8-Flash-Next sub-layer boundary at a841149 (InferenceX qwen3.8next-fp8, image 08e2fbd5; the
    `combine` of one GatedResidual, then the next one's `mix`, `srt/layers/hyperconnection.py`): the combine with its
    inject dot products, JIT HIP `hc_combine_split` up to 32 rows else `hc_combine`
    (`sglang/kernels/jit/csrc/elementwise/hc_combine.cuh`); the mix's `hc_norm`, JIT HIP `grouped_gemma_rmsnorm`
    (group HS); the mix body on that xn, aiter's FlyDSL `hc_mix` up to 128 rows."""
    if OP != "inject-combine-mix":
        raise ValueError("SGLang's boundary is the inject-combine-mix op")
    p = problem(shape)
    m, hs = p["m"], p["hs"]
    mix = _sglang_mix(p)
    combine, norm = _sglang_jit()
    split = m <= SGLANG_SPLIT_COMBINE_MAX and _split_combine_ok(hs)

    def call(inputs, outputs):
        fn = combine.hc_combine_split if split else combine.hc_combine
        r2 = fn(inputs["y"], inputs["r"], inputs["xn_prev"], inputs["w_inj"], HC, hs)
        xn = norm.grouped_gemma_rmsnorm(r2, inputs["w"], hs, EPS)
        call.results[outputs[KEY]] = {"r2": r2, "xn": xn, "x": mix(inputs, xn)}

    call.results = _Held()
    return call


def external_sglang_combine(shape, inputs, outputs):
    """SGLang's `GatedResidual.combine` where no mix follows it directly (the combine before a per-layer embedding):
    JIT HIP `hc_combine_split` up to 32 rows (where the layout allows it) else `hc_combine`
    (`sglang/kernels/ops/elementwise/hc_combine.py`, image 08e2fbd5 / 13d190d0: the same `hc_combine.cuh`)."""
    if OP != "inject-combine":
        raise ValueError("SGLang's combine is the inject-combine op")
    p = problem(shape)
    m, hs = p["m"], p["hs"]
    combine, _ = _sglang_jit()
    split = m <= SGLANG_SPLIT_COMBINE_MAX and _split_combine_ok(hs)

    def call(inputs, outputs):
        fn = combine.hc_combine_split if split else combine.hc_combine
        call.results[outputs[KEY]] = {"r2": fn(inputs["y"], inputs["r"], inputs["xn_prev"], inputs["w_inj"], HC,
                                                   hs)}

    call.results = _Held()
    return call


def external_sglang_mix(shape, inputs, outputs, vendor=None):
    """SGLang's mix body on a normalized input (`GatedResidual.mix` past its `hc_norm`, images 08e2fbd5 / 13d190d0;
    `vendor` names the image's `hc_triton.py` where it has the prefill mix): `_sglang_mix`."""
    if OP != "mix":
        raise ValueError("SGLang's mix body is the mix op")
    mix = _sglang_mix(problem(shape), vendor)

    def call(inputs, outputs):
        call.results[outputs[KEY]] = {"x": mix(inputs, inputs["xn"])}

    call.results = _Held()
    return call


# ---- TokenSpeed D3 (tokenspeed 0.1.1.post20261130 + tokenspeed-kernel 0.1.5.post20261130 on tokenspeed-triton
# 3.9.10.post20261028; runtime/layers/hyperconnection.py GatedResidualSimple) ------------------------------------------
#
# TokenSpeed folds 1 / hc_count into the loaded down | inject projection (`_load_projection_shard`, hc_count a power of
# two) and pads it to a multiple of 8 rows (`pad_gated_residual_projection_weight`: 328 at Qwen3.8), so the inject
# logits it carries are this task's logits / 4 (exact in bf16): `stage` folds the weight and the carried logits at
# load time, and `post_call` multiplies the emitted logits back, both outside the timed window.


def _ts_stage(p, carried):
    def stage(inputs):
        from tokenspeed_kernel.ops.residual import pad_gated_residual_projection_weight, \
            prepare_gated_residual_up_weight

        rows = p["r"] + p["inject"]
        out = dict(inputs)
        if MIX:
            out["ts_w"] = pad_gated_residual_projection_weight((inputs["w_dm"][:rows] / HC).contiguous(),
                                                               projection_rows=rows)
            out["ts_up"] = prepare_gated_residual_up_weight(inputs["w_up"], HC, p["hs"], p["r"])
        if carried:
            out["ts_inj"] = (inputs["inj"] / HC).contiguous()
        return out

    return stage


def _ts_mix(p, inputs, normalized):
    from tokenspeed_kernel.ops.residual import gated_residual_mix

    x, inj = gated_residual_mix(normalized, inputs["ts_w"], inputs["w_up"], HC, p["hs"], p["r"],
                                projection_rows=p["r"] + p["inject"], weights_independent=True, projection_scale=1.0,
                                packed_up_weight=inputs["ts_up"])
    return x, ((lambda: inj * HC) if p["inject"] and inj is not None else None)


def _ts_qwen38(p):
    if (p["hs"], p["r"]) != (2560, 320):
        raise ValueError("TokenSpeed D3 serves Qwen3.8-Flash-Next (4, 2560, 320) only")


def external_tokenspeed_combine_and_mix(shape, inputs, outputs):
    """TokenSpeed's mixer after a sublayer (`GatedResidualSimple.combine_norm` -> tokenspeed-kernel Triton
    `gated_residual_combine_norm` (the combine and this mixer's grouped Gemma RMSNorm in one launch), then `.mix(...,
    normalized=...)` -> `gated_residual_mix`: <= 192 rows Gluon `gluon_hyperconnection_mix_gfx950` +
    `..._mix_up_gfx950`; above, `F.linear` on the 328-row projection + Triton `_projection_epilogue_kernel` + Gluon
    `..._mix_up_prefill_gfx950`)."""
    if OP != "combine-mix-inject":
        raise ValueError("TokenSpeed's combine_norm + mix is the combine-mix-inject op")
    from tokenspeed_kernel.ops.layernorm import gated_residual_combine_norm

    p = problem(shape)
    _ts_qwen38(p)

    def call(inputs, outputs):
        r2, xn = gated_residual_combine_norm(inputs["y"], inputs["r"], inputs["ts_inj"], inputs["w"], HC, p["hs"], EPS,
                                             preload_residual=True)
        x, inj_next = _ts_mix(p, inputs, xn)
        call.results[outputs[KEY]] = {"r2": r2, "x": x, "inj_next": inj_next}

    call.results = _Held()
    return _ts_stage(p, True), call


def external_tokenspeed_mix(shape, inputs, outputs):
    """TokenSpeed's first mixer of a layer whose input no combine produced (layer 0, the layer after the per-layer
    embedding): `GatedResidualSimple.mix(h, normalized=None)` -> `_normalize` (tokenspeed-kernel Triton
    `grouped_gemma_rmsnorm`, group 2560) -> `gated_residual_mix` (as above)."""
    if OP != "mix-inject":
        raise ValueError("TokenSpeed's norm + mix is the mix-inject op")
    from tokenspeed_kernel.ops.layernorm import grouped_gemma_rmsnorm

    p = problem(shape)
    _ts_qwen38(p)

    def call(inputs, outputs):
        x, inj_next = _ts_mix(p, inputs, grouped_gemma_rmsnorm(inputs["r"], inputs["w"], p["hs"], EPS))
        call.results[outputs[KEY]] = {"x": x, "inj_next": inj_next}

    call.results = _Held()
    return _ts_stage(p, False), call


def external_tokenspeed_combine(shape, inputs, outputs):
    """TokenSpeed's plain combine before the per-layer embedding (`GatedResidualSimple.combine` -> tokenspeed-kernel
    `gated_residual_combine` -> Triton `_combine_kernel`)."""
    if OP != "combine":
        raise ValueError("TokenSpeed's combine is the combine op")
    from tokenspeed_kernel.ops.residual import gated_residual_combine

    p = problem(shape)
    _ts_qwen38(p)

    def call(inputs, outputs):
        call.results[outputs[KEY]] = {"r2": gated_residual_combine(inputs["y"], inputs["r"], inputs["ts_inj"], HC,
                                                                   p["hs"])}

    call.results = _Held()
    return _ts_stage(p, True), call
