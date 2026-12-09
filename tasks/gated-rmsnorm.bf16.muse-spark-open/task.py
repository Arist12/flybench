"""Gated RMSNorm on the linear- and sparse-attention output (Qwen3.8-Flash-Next / Qwen4-35B-A3B GDN, GLM-5.3-Flash /
Kimi-K3.1-Pro KDA, Muse Spark Open), prefill, on MI355X (gfx950).

Per token t and head h (row r = t H + h of x), over the head dim D:
  y[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w * sigmoid(z[t, h])        (W 1; W 2 is weightless: no w)
x bf16 [T H, D] contiguous (the attention output); z, the output gate, bf16 [T, H, D] read through a token stride ZS
(heads and D contiguous): ZS = H D is a contiguous gate, a larger ZS a view of the projection row the gate sits at
the end of; w bf16 [D]; eps = 10^-E. y bf16 [T H, D].

Shape keys: T tokens, H heads per rank, D head dim, ZS the gate's token stride (elements), W weight mode, E eps.
"""

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

SCENARIO = "prefill"


def problem(shape):
    t = min(1 << 17, max(1, int(shape.get("T", 1))))
    h = min(128, max(1, int(shape.get("H", 16))))
    d = 64 if int(shape.get("D", 128)) <= 96 else 128
    zs = max(h * d, int(shape.get("ZS", h * d)))
    return {"t": t, "h": h, "d": d, "zs": zs, "weighted": int(shape.get("W", 1)) == 1,
            "eps": 10.0 ** -int(shape.get("E", 6))}


def output_specs(shape):
    p = problem(shape)
    return {"y": ((p["t"] * p["h"], p["d"]), torch.bfloat16)}


def make_inputs(shape, seed, device):
    """One GPU MODE-style draw: x, the attention output, bf16 [T H, D]; z bf16 [T, H, D] read at token stride ZS
    (the last H D columns of a [T, ZS] standard-normal buffer); w bf16 [D] (W 1)."""
    p = problem(shape)
    t, h, d, zs = p["t"], p["h"], p["d"], p["zs"]
    rows = t * h
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(rows, d, generator=gen, device=device)
    buf = torch.randn(t, zs, generator=gen, device=device).bfloat16()
    z = buf[:, zs - h * d:]
    inputs = {"x": x.bfloat16(), "z": z.view(t, h, d) if zs > h * d else z.reshape(t, h, d)}
    if p["weighted"]:
        inputs["w"] = torch.randn(d, generator=gen, device=device).bfloat16()
    return inputs


# ---- reference --------------------------------------------------------------------------------------------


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
    p = problem(shape)
    x = inputs["x"].to(REF)
    normed = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + p["eps"])
    if p["weighted"]:
        normed = normed * inputs["w"].to(REF)[None, :]
    return {"y": normed * torch.sigmoid(inputs["z"].to(REF).reshape(x.shape))}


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
    """The starting code's entry (`kernels/aiter/gated_rmsnorm.py` `gated_rmsnorm_launcher`); no launch space."""
    if launch:
        raise ValueError("this task's bars name no launch")
    from kernels.aiter.gated_rmsnorm import gated_rmsnorm_launcher

    return _Prepared(gated_rmsnorm_launcher(problem(shape)["eps"]))


def run(prepared, inputs, outputs, shape):
    """`launch(x, z, w) -> y` (w None for a weightless norm); `post_call` copies y outside the timed window."""
    y = prepared.op(inputs["x"], inputs["z"], inputs.get("w"))
    if y is not None:  # a call that returns nothing leaves the output as it was
        prepared.results[outputs["y"]] = y


def post_call(prepared, inputs, outputs, shape):
    """A side's returned y copied into the output (outside the timed window)."""
    y = getattr(prepared, "results", _Held()).pop(outputs["y"], None)
    if y is not None:
        outputs["y"].copy_(y.reshape(outputs["y"].shape))


# ---- production's kernels (external sides) ------------------------------------------------------------------------
#
# Each production file is the engine's file at the image pin, byte for byte, in the external environment's `vendor/`
# (one package per image); it runs with stand-ins for the engine modules it imports, which return what the engine's
# own helpers return on gfx950 (HIP: no NPU, no AMX CPU path, no PDL, no batch-invariant mode, no piecewise prefill
# graph). A production entry returns y; `post_call` copies it.


def _stubs(table):
    import sys
    import types

    for name, attrs in table.items():
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            sys.modules.setdefault(".".join(parts[:depth]), types.ModuleType(".".join(parts[:depth])))
        for key, value in attrs.items():
            setattr(sys.modules[name], key, value)


def _off(*args, **kwargs):
    return False


def _cdiv(a, b):
    return -(-a // b)


def _side(fn):
    def call(inputs, outputs):
        call.results[outputs["y"]] = fn(inputs)

    call.results = _Held()
    return call


def _gate_2d(inputs, p):
    """The gate as production hands a contiguous one over: `[T H, D]`; a strided one stays `[T, H, D]`."""
    z = inputs["z"]
    return z.reshape(p["t"] * p["h"], p["d"]) if z.is_contiguous() else z


def external_sglang_gated_norm(shape, inputs, outputs, vendor="sgl_a841149"):
    """SGLang's GDN output norm (`Qwen3_5GatedDeltaNet.forward` -> `self.norm(core_attn_out, z)` -> `RMSNorm.forward_hip`
    -> `layernorm_fn(x, w, None, z=z, eps, group_size=None, norm_before_gate=True, is_rms_norm=True,
    activation="sigmoid")` -> Triton `_layer_norm_fwd_1pass_kernel`, `kernels/ops/attention/fla/layernorm_gated.py`):
    a contiguous gate as `[T H, D]`, the strided prefill view as `[T, H, D]`."""
    import contextlib
    import enum
    import importlib

    import triton

    class Phase(enum.Enum):
        PREFILL = "prefill"
        DECODE = "decode"

    class Backend(enum.Enum):
        TC_PIECEWISE = "tc_piecewise"
        FULL = "full"

    p = problem(shape)
    _stubs({"sglang.kernels.fused_op": {"BaseFusedOp": torch.nn.Module},
            "sglang.kernels.jit.utils": {"is_arch_support_pdl": _off},
            "sglang.srt.batch_invariant_ops": {"is_batch_invariant_mode_enabled": _off},
            "sglang.srt.model_executor.cuda_graph_config": {"Backend": Backend, "Phase": Phase,
                                                            "check_cuda_graph_backend": _off},
            "sglang.srt.utils": {"cdiv": _cdiv, "cpu_has_amx_support": _off, "is_cpu": _off, "is_npu": _off,
                                 "device_context": lambda device: contextlib.nullcontext(),
                                 "next_power_of_2": triton.next_power_of_2}})
    mod = importlib.import_module(f"{vendor}.layernorm_gated")
    return _side(lambda i: mod.layernorm_fn(i["x"], i["w"], None, z=_gate_2d(i, p), eps=p["eps"], group_size=None,
                                            norm_before_gate=True, is_rms_norm=True, activation="sigmoid"))


def external_tokenspeed_gated_norm(shape, inputs, outputs):
    """TokenSpeed's GDN output norm in prefill (tokenspeed 0.1.1.post20261130 `runtime/models/qwen3_5.py`
    `KdaOutputNorm(z, norm.weight, norm.eps)` -> `backends/state/mamba.py` `apply_kda_output_norm` ->
    tokenspeed-kernel 0.1.5 `ops/activation/triton.py` `rmsnorm_gated_sigmoid(out [T, H D], gate, weight, eps, H, D,
    enable_pdl=pdl_enabled())` -> Triton `_rmsnorm_gated_kernel`, on the tokenspeed-triton fork): the gate the
    column view of the merged `in_proj_qkvzba` row (`[T, H D]`, token stride ZS)."""
    from tokenspeed_kernel.ops.activation.triton import rmsnorm_gated_sigmoid
    from tokenspeed_kernel.platform import pdl_enabled

    p = problem(shape)
    if not p["weighted"]:
        raise ValueError("TokenSpeed's sigmoid output norm is weighted")
    return _side(lambda i: rmsnorm_gated_sigmoid(i["x"].reshape(p["t"], p["h"] * p["d"]),
                                                 i["z"].reshape(p["t"], p["h"] * p["d"]), i["w"], p["eps"],
                                                 p["h"], p["d"], enable_pdl=pdl_enabled()))


def external_vllm_gated_norm(shape, inputs, outputs, vendor="vllm_683f0b06", path="rms_norm_gated_cuda"):
    """vLLM's GDN output norm, Triton `layer_norm_fwd_kernel` (`vllm/third_party/flash_linear_attention/ops/
    layernorm_guard.py`). `path` "rms_norm_gated_cuda" (vLLM Qwen4 prefill, `qwen_gdn_linear_attn.py`
    `_rms_norm_gated_cuda`): `layer_norm_fwd(x [T, H D], w.expand(H, D), None, eps, z=z [T, H D] (the strided gate in
    place), out=x, group_size=D, ...)`, in place over x; "rmsnorm_fn" (vLLM 0.34.0's ROCm aiter path, `RMSNormGated.
    forward`): `rmsnorm_fn(x [T, H, D], w, None, z [T, H, D], eps, group_size=None, norm_before_gate=True,
    activation="sigmoid")`. Stand-ins: the JIT-warmup
    base class and its helpers (used only by warmup, never by a call), `num_compute_units` (the device's CU count),
    `vllm.triton_utils` the environment's Triton."""
    import importlib
    import types
    from typing import Generic, TypeVar

    import triton

    key = TypeVar("key")

    class VllmJitKernel(Generic[key]):
        def __init__(self):
            pass

    platform = types.SimpleNamespace(is_rocm=lambda: True, is_cuda=lambda: False, is_xpu=lambda: False,
                                     is_cuda_alike=lambda: True, is_device_capability=_off,
                                     is_arch_support_pdl=_off)
    _stubs({"vllm.model_executor.warmup.jit_warmup": {"VllmJitKernel": VllmJitKernel},
            "vllm.model_executor.warmup.jit_warmup_triton_helper": {
                "TritonPointerInputVariant": object, "TritonWarmupTensor": object,
                "triton_scalar_specialization_rep": lambda value: value},
            "vllm.triton_utils": {"tl": triton.language, "triton": triton},
            "vllm.utils.math_utils": {"cdiv": _cdiv, "next_power_of_2": triton.next_power_of_2},
            "vllm.utils.platform_utils": {
                "num_compute_units": lambda device=None: torch.cuda.get_device_properties(
                    device if device is not None else 0).multi_processor_count,
                "cuda_get_device_properties": lambda device, names: tuple(
                    getattr(torch.cuda.get_device_properties(device), n) for n in names)},
            "vllm.platforms": {"current_platform": platform}})
    mod = importlib.import_module(f"{vendor}.layernorm_guard")
    p = problem(shape)
    t, h, d = p["t"], p["h"], p["d"]

    def in_place(i):
        x = i["x"].view(t, h * d)
        mod.layer_norm_fwd(x, i["w"].expand(h, d), None, p["eps"], z=i["z"].flatten(-2), out=x, group_size=d,
                           norm_before_gate=True, is_rms_norm=True, activation="sigmoid")
        return x

    def module(i):
        return mod.rmsnorm_fn(i["x"].view(t, h, d), i["w"], None, z=i["z"], eps=p["eps"], group_size=None,
                              norm_before_gate=True, activation="sigmoid")

    return _side(module if path == "rmsnorm_fn" else in_place)


def external_sglang_fla_gated_norm(shape, inputs, outputs, vendor="sgl_1438dd8b"):
    """SGLang's KDA output norm (GLM-5.3-Flash / Kimi-K3.1-Pro: `self.o_norm(core_attn_out, norm_gate)` ->
    `FusedRMSNormGated.forward` -> `rms_norm_gated(x, g, w, None, "sigmoid", eps=eps)` -> Triton
    `layer_norm_gated_fwd_kernel`, `kernels/ops/attention/fla/fused_norm_gate.py`), in place over x."""
    import importlib
    import types

    import triton

    p = problem(shape)
    _stubs({"sglang.kernels.jit.utils": {"is_arch_support_pdl": _off,
                                         "get_jit_cuda_arch": lambda: types.SimpleNamespace(major=9, minor=5)},
            "sglang.kernels.arch": {"current_arch": types.SimpleNamespace(is_hip=True, is_cuda=False)},
            "sglang.srt.utils": {"cdiv": _cdiv, "cpu_has_amx_support": _off, "is_cpu": _off, "is_npu": _off,
                                 "next_power_of_2": triton.next_power_of_2}})
    mod = importlib.import_module(f"{vendor}.fused_norm_gate")
    t, h, d = p["t"], p["h"], p["d"]
    return _side(lambda i: mod.rms_norm_gated(i["x"].view(t, h, d), i["z"], i.get("w"), None, "sigmoid",
                                              eps=p["eps"]))


def _vllm_common_stubs():
    import types

    import triton

    class CustomOp(torch.nn.Module):
        @classmethod
        def register(cls, name):
            return lambda op: op

    platform = types.SimpleNamespace(is_rocm=lambda: True, is_cuda=lambda: False, is_xpu=lambda: False,
                                     is_cuda_alike=lambda: True, is_device_capability=_off,
                                     is_arch_support_pdl=_off)
    _stubs({"vllm.model_executor.custom_op": {"CustomOp": CustomOp},
            "vllm.platforms": {"current_platform": platform},
            "vllm.triton_utils": {"tl": triton.language, "triton": triton,
                                  "tldevice": __import__("triton.language.extra.libdevice", fromlist=["x"])},
            "vllm.utils.math_utils": {"cdiv": _cdiv, "next_power_of_2": triton.next_power_of_2,
                                      "RCP_LN2": 1.4426950216},
            "vllm.utils.platform_utils": {"cuda_get_device_properties": lambda device, names: tuple(
                getattr(torch.cuda.get_device_properties(device), n) for n in names)}})


def external_vllm_kda_gated_norm(shape, inputs, outputs, vendor="vllm_f2cef9ee"):
    """vLLM's KDA output norm (Kimi-K3.1-Pro: `kimi_gdn_linear_attn.py` `self.o_norm(core_attn_out, g2)` ->
    `FusedRMSNormGated.forward_cuda` -> `rms_norm_gated(x, g, w, None, "sigmoid", eps=1e-5)` -> Triton
    `layer_norm_gated_fwd_kernel`, all in `vllm/third_party/flash_linear_attention/ops/kda.py`). Stand-ins: the KDA
    chunk/recurrence modules kda.py imports for its other kernels (never called by the norm), the custom-op base."""
    import importlib

    _vllm_common_stubs()

    def unused(*args, **kwargs):
        raise RuntimeError("not part of the norm")

    importlib.import_module(vendor)  # the vendored package first: the stand-ins go under it
    _stubs({f"{vendor}.chunk_delta_h": {"chunk_gated_delta_rule_fwd_h": unused},
            f"{vendor}.cumsum": {"chunk_local_cumsum": unused},
            f"{vendor}.fused_recurrent": {"fused_recurrent_gated_delta_rule_fwd_kernel": unused},
            f"{vendor}.index": {"prepare_chunk_indices": unused},
            f"{vendor}.l2norm": {"l2norm_fwd": unused},
            f"{vendor}.solve_tril": {"solve_tril": unused}})
    mod = importlib.import_module(f"{vendor}.kda")
    p = problem(shape)
    t, h, d = p["t"], p["h"], p["d"]
    return _side(lambda i: mod.rms_norm_gated(i["x"].view(t, h, d), i["z"], i.get("w"), None, "sigmoid",
                                              eps=p["eps"]))


def external_vllm_fla_gated_norm(shape, inputs, outputs, vendor="vllm_720fcc7d"):
    """vLLM's Muse attention output norm (`models/muse_spark/amd/model.py` `rms_norm_gated(attn_output [T, H, 64], og,
    None, None, "sigmoid", eps)` -> Triton `layer_norm_gated_fwd_kernel`,
    `vllm/third_party/flash_linear_attention/ops/fused_norm_gate.py`): weightless."""
    import importlib

    _vllm_common_stubs()
    mod = importlib.import_module(f"{vendor}.fused_norm_gate")
    p = problem(shape)
    t, h, d = p["t"], p["h"], p["d"]
    return _side(lambda i: mod.rms_norm_gated(i["x"].view(t, h, d), i["z"], i.get("w"), None, "sigmoid",
                                              eps=p["eps"]))


def external_sglang_muse_norm_gate(shape, inputs, outputs, vendor="sgl_c722c0a1"):
    """SGLang's Muse attention output norm + gate in prefill (`srt/rocm_muse_spark/model.py`
    `self._fused_o_norm_gate.forward(output, o_gate)` -> `FusedRMSNormGate.forward_triton` -> Triton
    `_rms_norm_gate_fwd_kernel`, `srt/rocm_muse_spark/fused_norm_gate.py`), weightless (the o_norm has no weight), its
    launch from `fused_op_tuning.resolve` (the image ships no tuned table: block_m 8, 4 warps). Stand-ins: the fused-op
    base class and the verify-path merge it imports (not this call)."""
    import enum
    import importlib
    import sys
    import types

    class FusedOpBackend(enum.Enum):
        TRITON = "triton"
        NATIVE = "native"
        TORCH_COMPILE = "torch_compile"

    tuning = importlib.import_module(f"{vendor}.fused_op_tuning")
    sys.modules.setdefault("sglang.srt.rocm_muse_spark.fused_op_tuning", tuning)
    _stubs({"sglang.kernels.ops.attention.verify_reduce_norm_gate": {"verify_reduce_norm_gate": None},
            "sglang.srt.rocm_muse_spark": {"fused_op_tuning": tuning},
            "sglang.srt.rocm_muse_spark.base_fused_op": {"BaseFusedOp": object, "FusedOpBackend": FusedOpBackend}})
    mod = importlib.import_module(f"{vendor}.fused_norm_gate")
    p = problem(shape)
    t, h, d = p["t"], p["h"], p["d"]
    op = mod.FusedRMSNormGate(types.SimpleNamespace(eps=p["eps"], has_weight=False), True, d)
    return _side(lambda i: op.forward_triton(i["x"].view(t, h * d), i["z"].flatten(-2)))
