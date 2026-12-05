"""shapecap: record the shapes an SGLang or vLLM server hands to its kernels.

Loaded from sitecustomize in every Python process of a serving container when
SHAPECAP_DIR is set. Nothing is recorded until a model forward runs, so the
launcher, tokenizer and detokenizer processes write nothing.

Five views of the same forward, each a dict of unique keys with call counts:

  mod     every nn.Module call: class, module path (layer index folded to *),
          input tensor shapes/dtypes
  fn      every call into a kernel library function (aiter, sgl_kernel, flydsl,
          sgl_amd_mono, tilelang, sglang.kernels, ...) that receives tensors
  op      every dispatcher op inside the forward that is a GEMM/norm/softmax/
          top-k/sort aten op, or any non-aten (custom) op: aiter::, sglang::,
          sgl_kernel::, _c10d_functional:: ...
  triton  every Triton kernel launch (JITFunction.run), autotune benchmarking
          excluded
  attn/qm method calls of attention backends and of quantization / MoE runner
          classes (the call that picks the kernel and quant format)
  flydsl  every host launch of a FlyDSL kernel (`flyc.jit` launchers, `flyc.compile`
          and the compiled callables it returns), named after the launcher; integer
          arguments outside 32 bits (raw device pointers) are written as "ptr"

vLLM compiles the model forward (torch.compile + Inductor), so inside it no
module, torch function or library function runs in Python at serving time. Two
more views cover what does: `cop`, every call of a vLLM custom op
(`direct_register_custom_op`: attention, linear attention, MoE, AITER GEMM and
norm ops), and `inductor`, every launch of an Inductor-generated Triton kernel
(`CachingAutotuner.run`; the fused norms, activations, quantization and
elementwise work). Calls inside a custom op (aiter, Triton) are recorded too.

Each key also carries the context it was seen in: epoch (a label the driver
writes to $SHAPECAP_DIR/epoch), model tag (target/draft), graph state
(eager / capture), the CUDA-graph key being captured, and the forward mode.
Decode steps that replay a CUDA graph run no Python, so their shapes are the
capture-time records; the replays themselves are counted per graph key with the
real batch size and sequence-length histograms ('replay' view). Every real
step is described once ('batch' view). Eager MoE calls also count tokens per
expert ('moe_load').

Each process writes $SHAPECAP_DIR/rec-<role>-<pid>.json every few seconds
(atomic replace) and at exit.
"""

from __future__ import annotations

import atexit
import functools
import importlib.abc
import importlib.machinery
import json
import os
import re
import socket
import sys
import threading
import time
import types

OUT = os.environ.get("SHAPECAP_DIR", "")
TAG = os.environ.get("SHAPECAP_TAG", "")
FLUSH_S = float(os.environ.get("SHAPECAP_FLUSH_S", "30"))
MAX_KEYS = int(os.environ.get("SHAPECAP_MAX_KEYS", "400000"))
USE_MODE = os.environ.get("SHAPECAP_DISPATCH", "0") == "1"
MOE_LOAD = os.environ.get("SHAPECAP_MOE_LOAD", "1") != "0"

LIB_PREFIXES = (
    "aiter",
    "sgl_kernel",
    "sgl_amd_mono",
    "sglang.kernels",
    "deep_gemm",
    "flash_mla",
    "triton_kernels",
)
VLLM_LIB_PREFIXES = (
    "vllm._custom_ops",
    "vllm.model_executor.layers.fla.ops",
    "vllm.third_party.flash_linear_attention.ops",
    "vllm.model_executor.layers.mamba.ops",
    "vllm.v1.attention.ops",
    "vllm.model_executor.layers.fused_moe.fused_moe",
    # Kimi-K3.1's AMD path (InferenceX's MI355X vLLM image): its ops (FlyDSL sparse MLA, the MXFP4
    # indexer, linear attention, AttnRes) and the latency-specialized decode's host launchers
    "vllm.models.kimi_k3.amd",
    # the models/ layout (DeepSeek-V4.1 and later): per-model and shared kernel wrappers
    "vllm.models.deepseek_v41.amd.ops",
    "vllm.models.deepseek_v41.common.ops",
    "vllm.models.deepseek_v4.common.ops",
    "vllm.models.common.ops",
    "vllm.model_executor.kernels",
)
# vLLM's FlyDSL launcher (`_run_compiled(launcher, *args)`): its arguments are raw pointers,
# so it gets its own wrapper (`flydsl` view: the launcher and its small integer arguments)
VLLM_FLYDSL_LAUNCH = "vllm.v1.attention.ops.flydsl_kernels"
# vLLM's DeepSeek-V4.1 mono decode runner (`--monokernel`): two FlyDSL launches a layer
VLLM_DSV41_MONO = "vllm.models.deepseek_v41.amd.mono.runner"
# ... and where a step does not take it (`MonoDecodeLayer._skip(why)`, view `mono`, name `skip`)
VLLM_DSV41_MONO_DECODE = "vllm.models.deepseek_v41.amd.mono_decode"
# DeepSeek-V4.1's decoder SWA bounded replay: the layers past the last KV source run on each request's last
# `window` rows in a prefill step, in breakable PIECEWISE graphs of their own manager (role target_replay)
VLLM_DSV41_REPLAY_CG = "vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph"
ALL_LIB_PREFIXES = LIB_PREFIXES + VLLM_LIB_PREFIXES
ATTN_PREFIX = "sglang.srt.layers.attention"
QM_PREFIXES = ("sglang.srt.layers.quantization", "sglang.srt.layers.moe")
VLLM_ATTN_PREFIX = "vllm.v1.attention.backends"
VLLM_QM_PREFIXES = ("vllm.model_executor.layers.quantization", "vllm.model_executor.layers.fused_moe")
ATTN_METHODS = (
    "forward",
    "forward_extend",
    "forward_decode",
    "forward_target_verify",
    "forward_draft_extend",
    "forward_mixed",
    "forward_prefill",
    "forward_sparse",
)
QM_METHODS = ("apply", "apply_weights", "run", "forward_impl", "apply_with_router_logits")
ATEN_KEEP = {
    "mm", "addmm", "bmm", "baddbmm", "_scaled_mm", "_scaled_mm_v2", "_scaled_grouped_mm",
    "_grouped_mm", "_int_mm", "_softmax", "_log_softmax", "_safe_softmax",
    "native_layer_norm", "_fused_rms_norm", "rms_norm", "topk", "sort", "argsort",
    "embedding", "_efficient_attention_forward", "_flash_attention_forward",
    "_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention", "convolution", "linear", "matmul",
}
OP_SKIP_NS = {"aten", "prim", "prims", "profiler", "debugprims"}
EPOCH_FILE = os.path.join(OUT, "epoch") if OUT else ""
FLUSH_FILE = os.path.join(OUT, "flush") if OUT else ""

_LAYER_RE = re.compile(r"\.(\d+)(?=\.|$)")
_lock = threading.Lock()
_counts: dict = {}
_profiles: dict = {}
_errors: dict = {}
_meta = {
    "pid": os.getpid(),
    "host": socket.gethostname(),
    "argv": sys.argv[:6],
    "tag": TAG,
    "role": None,
    "tp_rank": None,
    "started": time.time(),
    "overflow": 0,
}
_tls = threading.local()
_ON = [bool(OUT)]
_SUPPRESS = [0]
_DIRTY = [False]
_EPOCH = ["startup"]
_EPOCH_AT = [0.0]
_FLUSH_SEEN = [0.0]
_THREAD = [None]
_torch = [None]
_is_compiling = [lambda: False]
_is_capturing = [lambda: False]
_MODE_CLS = [None]
_FB_TYPES: dict = {}
_OP_CACHE: dict = {}
_WRAPPED: set = set()


def _err(where: str, exc: BaseException) -> None:
    n = _errors.get(where, 0)
    _errors[where] = n + 1
    if n == 0:
        try:
            sys.stderr.write(f"[shapecap] {where}: {type(exc).__name__}: {exc}\n")
        except Exception:
            pass


# ── context ──────────────────────────────────────────────────────────────────


def _st():
    t = _tls
    if not hasattr(t, "depth"):
        t.depth = 0
        t.sites = []
        t.lstack = []
        t.ctx = {}
        t.in_rec = False
        t.in_op = False
        t.in_bench = False
        t.mode = None
        t.replayed = None
        t.reentry = 0
    return t


def _epoch() -> str:
    now = time.monotonic()
    if now - _EPOCH_AT[0] > 1.0:
        _EPOCH_AT[0] = now
        try:
            with open(EPOCH_FILE) as f:
                e = f.read().strip()[:48]
            if e:
                _EPOCH[0] = e
        except OSError:
            pass
        try:
            m = os.stat(FLUSH_FILE).st_mtime
            if m > _FLUSH_SEEN[0]:
                _FLUSH_SEEN[0] = m
                _flush()
        except OSError:
            pass
    return _EPOCH[0]


def _norm_site(name: str):
    layers = _LAYER_RE.findall(name)
    site = _LAYER_RE.sub(".*", name)
    return site, (int(layers[0]) if layers else None)


def _cur_site(t) -> str:
    return t.sites[-1] if t.sites else ""


# ── signatures ───────────────────────────────────────────────────────────────

_DT = {}


def _dt(d) -> str:
    s = _DT.get(d)
    if s is None:
        s = str(d).replace("torch.", "")
        s = (
            s.replace("bfloat16", "bf16")
            .replace("float16", "f16")
            .replace("float32", "f32")
            .replace("float64", "f64")
            .replace("float8_e4m3fnuz", "f8e4m3fnuz")
            .replace("float8_e4m3fn", "f8e4m3fn")
            .replace("float8_e5m2fnuz", "f8e5m2fnuz")
            .replace("float8_e5m2", "f8e5m2")
            .replace("float8_e8m0fnu", "e8m0")
            .replace("float4_e2m1fn_x2", "f4x2")
            .replace("int64", "i64")
            .replace("int32", "i32")
            .replace("int16", "i16")
            .replace("int8", "i8")
            .replace("uint8", "u8")
        )
        _DT[d] = s
    return s


class _Skip(Exception):
    """A tensor that is not a plain eager tensor (fake, functional, symbolic): record nothing."""


_PLAIN = []
_PARAM_T = [None]
_EAGER_T: dict = {}


def _eager_type(tp) -> bool:
    """Plain tensors, and Parameter subclasses: the engines keep their weights in those
    (vLLM's and SGLang's ModelWeightParameter, BlockQuantScaleParameter, ...). The type is
    checked, not isinstance: Parameter's isinstance also accepts fake tensors flagged _is_param."""
    r = _EAGER_T.get(tp)
    if r is None:
        r = _EAGER_T[tp] = tp in _PLAIN or (_PARAM_T[0] is not None and issubclass(tp, _PARAM_T[0]))
    return r


def _tsig(x):
    if type(x) not in _PLAIN and not _eager_type(type(x)):
        raise _Skip()
    shape = tuple(x.shape)
    st = x.stride()
    lay = "c"
    n = len(shape)
    if n:
        exp = 1
        contig = True
        for i in range(n - 1, -1, -1):
            if shape[i] != 1 and st[i] != exp:
                contig = False
                break
            exp *= shape[i]
        if not contig:
            if n >= 2 and st[-2] == 1 and (shape[-1] == 1 or st[-1] == shape[-2]):
                lay = "t"
            else:
                lay = "s" + ",".join(map(str, st))
    return ("T", shape, _dt(x.dtype), lay)


def _msig(m):
    d = m.__dict__
    site = d.get("_sc_site") or ""
    ps = []
    try:
        for pn, p in d.get("_parameters", {}).items():
            if p is not None and len(ps) < 10:
                ps.append((pn, tuple(p.shape), _dt(p.dtype)))
    except Exception:
        pass
    return ("M", type(m).__name__, site, tuple(ps))


def _osig(x, depth=0):
    torch = _torch[0]
    if torch is not None and isinstance(x, torch.Tensor):
        return _tsig(x)
    if x is None or isinstance(x, (bool, int, float)):
        return x
    if isinstance(x, str):
        return x if len(x) <= 48 else x[:48] + "..."
    tp = type(x)
    if tp in (tuple, list):
        if depth > 2:
            return ("L", len(x))
        if len(x) <= 8:
            return tuple(_osig(e, depth + 1) for e in x)
        return ("L", len(x), _osig(x[0], depth + 1))
    if torch is not None and isinstance(x, torch.nn.Module):
        return _msig(x)
    if _is_fb(x):
        try:
            return ("FB", x.forward_mode.name, int(x.batch_size))
        except Exception:
            return ("FB",)
    if isinstance(x, dict):
        return ("D", len(x))
    if hasattr(tp, "_fields") and depth <= 2:
        try:
            return (tp.__name__,) + tuple(_osig(getattr(x, f), depth + 1) for f in tp._fields[:8])
        except Exception:
            return (tp.__name__,)
    if hasattr(x, "name") and hasattr(x, "value") and type(getattr(x, "name", None)) is str:
        return f"{tp.__name__}.{x.name}"
    if torch is not None and isinstance(x, (torch.dtype, torch.device)):
        return str(x)
    return ("O", tp.__name__)


def _has_tensor(s) -> bool:
    if type(s) is tuple:
        if s and s[0] == "T":
            return True
        return any(_has_tensor(e) for e in s)
    return False


def _sig_args(args, kwargs):
    s = tuple(_osig(a) for a in args)
    if kwargs:
        s = s + tuple((k, _osig(v)) for k, v in sorted(kwargs.items()))
    return s


def _is_fb(x) -> bool:
    tp = type(x)
    r = _FB_TYPES.get(tp)
    if r is None:
        r = hasattr(tp, "forward_mode") or (
            "ForwardBatch" in tp.__name__ and hasattr(x, "forward_mode")
        )
        if not r:
            try:
                r = hasattr(x, "forward_mode") and hasattr(x, "batch_size") and hasattr(x, "seq_lens")
            except Exception:
                r = False
        _FB_TYPES[tp] = r
    return r


# ── the record ───────────────────────────────────────────────────────────────


def _graph_state() -> str:
    try:
        return "capture" if _is_capturing[0]() else "eager"
    except Exception:
        return "eager"


def _rec(view, name, sig, site=None, extra=None, layer=None, t=None, n=1):
    if _SUPPRESS[0]:
        return
    if t is None:
        t = _st()
    if layer is None and site is None and t.lstack:
        layer = t.lstack[-1]
    ctx = t.ctx
    key = (
        _epoch(),
        ctx.get("tag"),
        _graph_state(),
        ctx.get("gkey"),
        ctx.get("fmode"),
        view,
        name,
        _cur_site(t) if site is None else site,
        sig,
    )
    with _lock:
        e = _counts.get(key)
        if e is None:
            if len(_counts) >= MAX_KEYS:
                _meta["overflow"] += 1
                return
            e = _counts[key] = [0, None, None]
        e[0] += n
        if layer is not None:
            ls = e[2]
            if ls is None:
                e[2] = {layer}
            elif len(ls) < 256:
                ls.add(layer)
        if extra is not None:
            _merge(e, extra)
        _DIRTY[0] = True
    if _THREAD[0] is None:
        _start_flusher()


def _merge(e, extra):
    cur = e[1]
    if cur is None:
        e[1] = cur = {}
    for k, v in extra.items():
        if isinstance(v, dict):
            d = cur.setdefault(k, {})
            for kk, vv in v.items():
                d[kk] = d.get(kk, 0) + vv
        elif k.startswith("max_"):
            cur[k] = max(cur.get(k, v), v)
        elif k.startswith("min_"):
            cur[k] = min(cur.get(k, v), v)
        else:
            cur[k] = cur.get(k, 0) + v


# ── flushing ─────────────────────────────────────────────────────────────────


def _jsonable(x):
    if isinstance(x, tuple):
        return [_jsonable(e) for e in x]
    if isinstance(x, set):
        return sorted(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    return x


def _flush():
    if not OUT:
        return
    try:
        with _lock:
            items = [(k, list(v)) for k, v in _counts.items()]
            profiles = dict(_profiles)
            _DIRTY[0] = False
        if not items and not profiles:
            return
        role = _meta.get("role") or "proc"
        path = os.path.join(OUT, f"rec-{_meta['host']}-{role}-{os.getpid()}.json")
        doc = {
            "meta": dict(_meta, flushed=time.time(), errors=dict(_errors), keys=len(items)),
            "key_fields": ["epoch", "tag", "graph", "gkey", "fmode", "view", "name", "site", "sig"],
            "records": [
                {"k": _jsonable(k), "n": v[0], "x": _jsonable(v[1]), "layers": _jsonable(v[2])}
                for k, v in items
            ],
            "profiles": _jsonable(profiles),
        }
        tmp = f"{path}.{threading.get_ident()}.tmp"
        with open(tmp, "w") as f:
            json.dump(doc, f, separators=(",", ":"), default=str)
        os.replace(tmp, path)
    except Exception as exc:
        _err("flush", exc)


def _flusher():
    while True:
        time.sleep(FLUSH_S)
        if _DIRTY[0]:
            _flush()


def _start_flusher():
    with _lock:
        if _THREAD[0] is not None:
            return
        th = threading.Thread(target=_flusher, name="shapecap-flush", daemon=True)
        _THREAD[0] = th
    th.start()


atexit.register(_flush)


# ── torch hooks ──────────────────────────────────────────────────────────────


def _on_torch(torch):
    _torch[0] = torch
    try:
        _PLAIN[:] = [torch.Tensor, torch.nn.Parameter]
        _PARAM_T[0] = torch.nn.Parameter
        _EAGER_T.clear()
    except Exception:
        pass
    try:
        _is_compiling[0] = torch.compiler.is_compiling
    except Exception:
        pass
    try:
        _is_capturing[0] = torch.cuda.is_current_stream_capturing
    except Exception:
        pass


TORCH_FNS = (
    "mm", "bmm", "addmm", "baddbmm", "matmul", "einsum", "softmax", "log_softmax", "topk", "sort",
    "argsort", "rms_norm", "layer_norm", "_scaled_mm", "_scaled_grouped_mm", "_grouped_mm",
    "embedding", "cdist",
)
F_FNS = ("linear", "softmax", "log_softmax", "rms_norm", "layer_norm", "scaled_dot_product_attention",
         "embedding", "grouped_mm")
TENSOR_METHODS = ("matmul", "mm", "bmm", "softmax", "log_softmax", "topk", "sort", "argsort",
                  "__matmul__", "__rmatmul__")


def _patch_torch_fns(torch):
    """Python-level wrappers on the torch entry points that launch GEMM/norm/softmax/top-k kernels.

    Not a TorchDispatchMode: a mode that is on for some calls of a torch.compile'd
    function and off for others changes its guards, and the recompile then happens
    inside CUDA graph capture (EAGLE's select_top_k_tokens, 2026-11-11).
    """
    if getattr(torch, "_sc_fns_patched", False):
        return
    torch._sc_fns_patched = True
    import torch.nn.functional as F

    for owner, names, prefix in ((torch, TORCH_FNS, "torch."), (F, F_FNS, "F.")):
        for n in names:
            f = getattr(owner, n, None)
            if f is None or getattr(f, "_sc_wrapped", False):
                continue
            try:
                setattr(owner, n, _wrap_fn(f, prefix + n, view="op"))
            except Exception as exc:
                _err(f"torchfn:{n}", exc)
    T = torch.Tensor
    for n in TENSOR_METHODS:
        f = T.__dict__.get(n) or getattr(T, n, None)
        if f is None or getattr(f, "_sc_wrapped", False):
            continue
        try:
            setattr(T, n, _wrap_tensor_method(f, "Tensor." + n))
        except Exception as exc:
            _err(f"tensormethod:{n}", exc)


def _wrap_tensor_method(f, qual):
    ON, compiling, st, sig_args, rec, err, Skip = (_ON, _is_compiling, _st, _sig_args, _rec, _err, _Skip)

    def w(self, *a, **k):
        if ON[0] and not compiling[0]():
            t = st()
            if not t.in_rec and not t.in_bench and not t.in_op:
                t.in_rec = True
                try:
                    rec("op", qual, sig_args((self,) + a, k), t=t)
                except Skip:
                    pass
                except Exception as exc:
                    err("tm:" + qual, exc)
                finally:
                    t.in_rec = False
                t.in_op = True
                try:
                    return f(self, *a, **k)
                finally:
                    t.in_op = False
        return f(self, *a, **k)

    try:
        functools.update_wrapper(w, f)
    except Exception:
        pass
    w._sc_wrapped = True
    return w


def _make_mode():
    torch = _torch[0]
    from torch.utils._python_dispatch import TorchDispatchMode

    class ShapecapMode(TorchDispatchMode):
        @classmethod
        def ignore_compile_internals(cls):
            return True

        def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
            kwargs = kwargs or {}
            t = _st()
            if not t.in_rec:
                try:
                    c = _OP_CACHE.get(func)
                    if c is None:
                        ns = getattr(func, "namespace", "") or ""
                        opn = getattr(func, "_opname", "") or ""
                        keep = (ns not in OP_SKIP_NS) or (ns == "aten" and opn in ATEN_KEEP)
                        c = _OP_CACHE[func] = (keep, str(func))
                    if c[0]:
                        t.in_rec = True
                        try:
                            _rec("op", c[1], _sig_args(args, kwargs), t=t)
                        finally:
                            t.in_rec = False
                except Exception as exc:
                    _err("dispatch", exc)
            return func(*args, **kwargs)

    _MODE_CLS[0] = ShapecapMode


class _ModeScope:
    """Enter the dispatch mode for the outermost scope of this thread only."""

    __slots__ = ("t", "m")

    def __init__(self, t):
        self.t = t
        self.m = None

    def __enter__(self):
        t = self.t
        if USE_MODE and t.mode is None and _MODE_CLS[0] is not None:
            try:
                m = _MODE_CLS[0]()
                m.__enter__()
                t.mode = m
                self.m = m
            except Exception as exc:
                _err("mode-enter", exc)
        return self

    def __exit__(self, *exc):
        if self.m is not None:
            self.t.mode = None
            try:
                self.m.__exit__(*exc)
            except Exception as e:
                _err("mode-exit", e)
        return False


def _fb_ctx(fb, ctx):
    try:
        ctx["fmode"] = fb.forward_mode.name
    except Exception:
        pass
    try:
        ctx["bs"] = int(fb.batch_size)
    except Exception:
        pass


def _patch_module_call(nn_module):
    Module = nn_module.Module
    if getattr(Module.__call__, "_sc_wrapped", False):
        return
    orig = Module.__call__

    def __call__(self, *args, **kwargs):
        if not _ON[0] or _is_compiling[0]():
            return orig(self, *args, **kwargs)
        t = _st()
        if t.in_rec:
            return orig(self, *args, **kwargs)
        d = self.__dict__
        site = d.get("_sc_site")
        if site is None:
            site = type(self).__name__
        fb = None
        for a in args:
            if _is_fb(a):
                fb = a
                break
        if fb is None and kwargs:
            for v in kwargs.values():
                if _is_fb(v):
                    fb = v
                    break
        old_ctx = t.ctx
        tag = d.get("_sc_tag")
        if fb is not None or (tag is not None and tag != old_ctx.get("tag")):
            ctx = dict(old_ctx)
            if tag is not None:
                ctx["tag"] = tag
            if fb is not None:
                _fb_ctx(fb, ctx)
            t.ctx = ctx
        try:
            t.in_rec = True
            try:
                sig = _sig_args(args, kwargs)
                _rec("mod", type(self).__name__, sig, site=site, layer=d.get("_sc_layer"), t=t)
                if MOE_LOAD and d.get("_sc_moe") and not _is_capturing[0]():
                    _moe_load(self, args, kwargs, t)
            except _Skip:
                pass
            except Exception as exc:
                _err("mod-rec", exc)
            finally:
                t.in_rec = False
            t.sites.append(site)
            lay = d.get("_sc_layer")
            t.lstack.append(lay if lay is not None else (t.lstack[-1] if t.lstack else None))
            t.depth += 1
            try:
                if t.depth == 1:
                    with _ModeScope(t):
                        return orig(self, *args, **kwargs)
                return orig(self, *args, **kwargs)
            finally:
                t.depth -= 1
                t.sites.pop()
                t.lstack.pop()
        finally:
            t.ctx = old_ctx

    __call__._sc_wrapped = True
    Module.__call__ = __call__


def _moe_load(mod, args, kwargs, t):
    torch = _torch[0]
    topk = None
    for v in list(args) + list(kwargs.values()):
        ids = getattr(v, "topk_ids", None)
        if ids is not None and isinstance(ids, torch.Tensor):
            topk = ids
            break
    if topk is None or topk.dim() != 2 or topk.numel() == 0:
        return
    d = mod.__dict__
    E = 0
    for a in ("num_local_experts", "num_experts"):
        v = d.get(a)
        if isinstance(v, int) and v > 0:
            E = v
            break
    extra_e = d.get("num_fused_shared_experts")
    if isinstance(extra_e, int):
        E += extra_e
    _moe_load_ids(mod, topk, E, t)


def _moe_load_ids(mod, topk, E, t):
    torch = _torch[0]
    d = mod.__dict__
    ids = topk.reshape(-1).to(torch.int64)
    ids = ids[ids >= 0]
    cnt = torch.bincount(ids, minlength=max(E, 1)).tolist()
    M, k = int(topk.shape[0]), int(topk.shape[1])
    hist = {}
    active = 0
    mx = 0
    for c in cnt:
        if c:
            active += 1
            b = 1 << (c - 1).bit_length()
            hist[b] = hist.get(b, 0) + 1
            if c > mx:
                mx = c
    _rec(
        "moe_load",
        type(mod).__name__,
        (M, k, len(cnt)),
        site=d.get("_sc_site") or "",
        extra={"calls": 1, "active_experts": active, "max_tokens_per_expert": mx, "tokens_per_expert_hist": hist},
        layer=d.get("_sc_layer"),
        t=t,
    )


# ── model runner hooks ───────────────────────────────────────────────────────


def _annotate(runner, model, tag=None):
    torch = _torch[0]
    if tag is None:
        tag = "draft" if getattr(runner, "is_draft_worker", False) else "target"
    try:
        rank = None
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                rank = dist.get_rank()
        except Exception:
            rank = None
        if rank is None:
            rank = int(getattr(runner, "tp_rank", 0) or 0)
        _meta["tp_rank"] = rank
        _meta["gpu_id"] = getattr(runner, "gpu_id", None)
        _meta["role"] = f"rank{rank}"
    except Exception:
        pass
    n = 0
    # The shortest path names a module: DeepSeek-V4 layers also reach the next layer
    # through `_next_layer`, so the first DFS path of layer k is layers.0._next_layer...
    order = []
    seen = {id(model)}
    queue = [("", model)]
    while queue:
        nxt = []
        for name, m in queue:
            order.append((name, m))
            for cn, c in m.__dict__.get("_modules", {}).items():
                if c is not None and id(c) not in seen:
                    seen.add(id(c))
                    nxt.append((f"{name}.{cn}" if name else cn, c))
        queue = nxt
    for name, m in order:
        site, layer = _norm_site(name or type(m).__name__)
        d = m.__dict__
        d["_sc_site"] = f"{tag}:{site}"
        d["_sc_layer"] = layer
        d["_sc_tag"] = tag
        cname = type(m).__name__
        d["_sc_moe"] = ("MoE" in cname or "Experts" in cname) and hasattr(m, "num_experts") or (
            "MoE" in cname and hasattr(m, "num_local_experts")
        )
        pkey = f"{tag}|{cname}|{site}"
        prof = _profiles.get(pkey)
        if prof is None:
            prof = {"class": f"{type(m).__module__}.{cname}", "layers": [], "params": {}, "buffers": {}, "attrs": {}}
            try:
                for pn, p in d.get("_parameters", {}).items():
                    if p is not None:
                        prof["params"][pn] = [list(p.shape), _dt(p.dtype)]
                for bn, b in d.get("_buffers", {}).items():
                    if b is not None:
                        prof["buffers"][bn] = [list(b.shape), _dt(b.dtype)]
                for an, av in list(d.items()):
                    if an.startswith("_") or an in ("training",):
                        continue
                    if isinstance(av, (bool, int, float)) or av is None:
                        prof["attrs"][an] = av
                    elif isinstance(av, str) and len(av) <= 80:
                        prof["attrs"][an] = av
                    elif isinstance(av, (tuple, list)) and len(av) <= 16 and all(
                        isinstance(e, (int, float, bool, str)) for e in av
                    ):
                        prof["attrs"][an] = list(av)
                    elif torch is not None and isinstance(av, torch.Tensor) and av.numel() <= 4096:
                        prof["attrs"][an] = ["tensor", list(av.shape), _dt(av.dtype)]
                    elif hasattr(av, "__dict__") and not isinstance(av, (torch.nn.Module, type)):
                        if an in ("quant_method", "quant_config", "scheme", "runner", "moe_runner_config", "moe_runner"):
                            sub = {"class": type(av).__name__}
                            for sn, sv in list(vars(av).items())[:60]:
                                if isinstance(sv, (bool, int, float, str)) or sv is None:
                                    sub[sn] = sv if not isinstance(sv, str) else sv[:80]
                                elif isinstance(sv, (tuple, list)) and len(sv) <= 8 and all(
                                    isinstance(e, (int, float, bool, str)) for e in sv
                                ):
                                    sub[sn] = list(sv)
                                elif hasattr(sv, "__dict__") and sn in ("quant_config", "weight_block_size"):
                                    sub[sn] = type(sv).__name__
                            prof["attrs"][an] = sub
                        else:
                            prof["attrs"][an] = ["obj", type(av).__name__]
            except Exception as exc:
                _err("profile", exc)
            _profiles[pkey] = prof
        if layer is not None and layer not in prof["layers"] and len(prof["layers"]) < 512:
            prof["layers"].append(layer)
        n += 1
    _DIRTY[0] = True
    if _THREAD[0] is None:
        _start_flusher()
    sys.stderr.write(f"[shapecap] annotated {n} modules of the {tag} model (pid {os.getpid()})\n")


def _bucket(v: int) -> int:
    if v <= 0:
        return 0
    return 1 << (int(v) - 1).bit_length()


def _seq_extra(fb, allow_sync=False):
    """Histograms of per-request kv length, and for extends of new tokens and prefix."""
    torch = _torch[0]
    out = {}
    try:
        sl = getattr(fb, "seq_lens_cpu", None)
        if sl is None and allow_sync and not _is_capturing[0]():
            g = getattr(fb, "seq_lens", None)
            if isinstance(g, torch.Tensor) and g.numel() <= 4096:
                sl = g.detach().to("cpu")
                out["kv_len_source"] = {"seq_lens(gpu)": 1}
        if sl is not None:
            vals = sl.tolist() if isinstance(sl, torch.Tensor) else list(sl)
            h = {}
            for v in vals:
                b = _bucket(int(v))
                h[b] = h.get(b, 0) + 1
            out["kv_len_hist"] = h
            if vals:
                out["max_kv_len"] = int(max(vals))
                out["sum_kv_len"] = int(sum(vals))
    except Exception as exc:
        _err("seq-extra", exc)
    try:
        ex = getattr(fb, "extend_seq_lens_cpu", None)
        pre = getattr(fb, "extend_prefix_lens_cpu", None)
        if ex is not None:
            ex = ex.tolist() if isinstance(ex, torch.Tensor) else list(ex)
            pre = (pre.tolist() if isinstance(pre, torch.Tensor) else list(pre)) if pre is not None else [0] * len(ex)
            h = {}
            hp = {}
            pairs = {}
            for q, p in zip(ex, pre):
                bq, bp = _bucket(int(q)), _bucket(int(p))
                h[bq] = h.get(bq, 0) + 1
                hp[bp] = hp.get(bp, 0) + 1
                pk = f"{bq}|{bp}"
                pairs[pk] = pairs.get(pk, 0) + 1
            out["extend_len_hist"] = h
            out["prefix_len_hist"] = hp
            out["extend_prefix_pairs"] = pairs
            if ex:
                out["max_extend_len"] = int(max(ex))
                out["max_prefix_len"] = int(max(pre)) if pre else 0
    except Exception as exc:
        _err("ext-extra", exc)
    return out


def _ntok(fb):
    try:
        ids = getattr(fb, "input_ids", None)
        if ids is not None:
            return int(ids.shape[0])
    except Exception:
        pass
    return None


def _patch_model_runner(mod):
    MR = getattr(mod, "ModelRunner", None)
    if MR is None:
        return
    lm = MR.__dict__.get("load_model")
    if lm is not None and not getattr(lm, "_sc_wrapped", False):

        @functools.wraps(lm)
        def load_model(self, *a, **k):
            r = lm(self, *a, **k)
            try:
                _annotate(self, self.model)
            except Exception as exc:
                _err("annotate", exc)
            return r

        load_model._sc_wrapped = True
        MR.load_model = load_model

    fw = MR.__dict__.get("forward")
    if fw is not None and not getattr(fw, "_sc_wrapped", False):

        @functools.wraps(fw)
        def forward(self, *a, **k):
            forward_batch = a[0] if a else k.get("forward_batch")
            if not _ON[0] or forward_batch is None or not _is_fb(forward_batch):
                return fw(self, *a, **k)
            t = _st()
            old = t.ctx
            ctx = {"tag": "draft" if getattr(self, "is_draft_worker", False) else "target"}
            _fb_ctx(forward_batch, ctx)
            t.ctx = ctx
            t.replayed = None
            ntok = _ntok(forward_batch)
            extra = None
            try:
                t.in_rec = True
                extra = _seq_extra(forward_batch, allow_sync=True)
                ctx["seq_extra"] = extra
            except Exception as exc:
                _err("fw-pre", exc)
            finally:
                t.in_rec = False
            try:
                with _ModeScope(t):
                    out = fw(self, *a, **k)
                return out
            finally:
                try:
                    rp = t.replayed
                    graph = f"replay:{rp}" if rp is not None else "eager"
                    t.in_rec = True
                    _rec(
                        "batch",
                        ctx.get("fmode") or "?",
                        (ctx.get("bs"), ntok, graph),
                        site="",
                        extra=dict(extra or {}, steps=1),
                        t=t,
                    )
                except Exception as exc:
                    _err("fw-post", exc)
                finally:
                    t.in_rec = False
                    t.ctx = old
                    t.replayed = None

        forward._sc_wrapped = True
        MR.forward = forward

    sm = MR.__dict__.get("sample")
    if sm is not None and not getattr(sm, "_sc_wrapped", False):

        @functools.wraps(sm)
        def sample(self, *a, **k):
            if not _ON[0]:
                return sm(self, *a, **k)
            t = _st()
            old = t.ctx
            ctx = {"tag": "draft" if getattr(self, "is_draft_worker", False) else "target", "fmode": "SAMPLE"}
            for v in list(a) + list(k.values()):
                if _is_fb(v):
                    try:
                        ctx["fmode"] = "SAMPLE:" + v.forward_mode.name
                        ctx["bs"] = int(v.batch_size)
                    except Exception:
                        pass
                    break
            t.ctx = ctx
            try:
                with _ModeScope(t):
                    return sm(self, *a, **k)
            finally:
                t.ctx = old

        sample._sc_wrapped = True
        MR.sample = sample


def _gkey_str(shape_key):
    try:
        size = getattr(shape_key, "size", None)
        if size is None:
            size = getattr(shape_key, "batch_size", None)
        parts = [str(size)]
        for a in ("variant_label", "attention_variant", "stream_idx", "tokens_per_request", "forward_mode"):
            v = getattr(shape_key, a, None)
            if v is not None:
                parts.append(f"{a}={v}")
        return ",".join(parts)
    except Exception:
        return str(shape_key)[:80]


def _gkey_full(cname, runner, fmode, shape_key):
    """Backend, runner and the runner's capture mode, then the shape: two runners of one
    worker (EAGLE draft decode and draft extend) both key their graphs by batch size."""
    rn = type(runner).__name__ if runner is not None else "-"
    return f"{cname}/{rn}/{fmode or '-'}:{_gkey_str(shape_key)}"


def _runner_tag_mode(backend):
    runner = getattr(backend, "_cuda_graph_runner", None) or getattr(backend, "cuda_graph_runner", None)
    tag = None
    fmode = None
    if runner is not None:
        mr = getattr(runner, "model_runner", None)
        if mr is not None:
            tag = "draft" if getattr(mr, "is_draft_worker", False) else "target"
        cm = getattr(runner, "capture_forward_mode", None)
        if cm is not None:
            fmode = getattr(cm, "name", str(cm))
    return tag, fmode, runner


def _patch_graph_backends(mod):
    for cname, cls in list(vars(mod).items()):
        if not isinstance(cls, type) or cls.__module__ != mod.__name__:
            continue
        co = cls.__dict__.get("capture_one")
        if isinstance(co, types.FunctionType) and not getattr(co, "_sc_wrapped", False):

            def mk_co(co, cname):
                @functools.wraps(co)
                def capture_one(self, *a, **k):
                    shape_key = a[0] if a else k.get("shape_key")
                    if not _ON[0]:
                        return co(self, *a, **k)
                    t = _st()
                    old = t.ctx
                    tag, fmode, runner = _runner_tag_mode(self)
                    ctx = dict(old)
                    ctx["gkey"] = _gkey_full(cname, runner, fmode, shape_key)
                    if tag:
                        ctx["tag"] = tag
                    if fmode:
                        ctx["fmode"] = fmode
                    t.ctx = ctx
                    try:
                        t.in_rec = True
                        _rec("graph", "capture_one", (cname, _gkey_str(shape_key)), site="", t=t)
                    finally:
                        t.in_rec = False
                    try:
                        with _ModeScope(t):
                            return co(self, *a, **k)
                    finally:
                        t.ctx = old

                capture_one._sc_wrapped = True
                return capture_one

            setattr(cls, "capture_one", mk_co(co, cname))
        rp = cls.__dict__.get("replay")
        if not hasattr(cls, "capture_one"):
            continue
        if isinstance(rp, types.FunctionType) and not getattr(rp, "_sc_wrapped", False):
            try:
                import inspect

                params = list(inspect.signature(rp).parameters)
            except Exception:
                params = []
            if len(params) < 3:
                continue

            def mk_rp(rp, cname):
                @functools.wraps(rp)
                def replay(self, *a, **k):
                    shape_key = a[0] if a else k.get("shape_key")
                    fb = a[1] if len(a) > 1 else (k.get("static_forward_batch") or k.get("forward_batch"))
                    if _ON[0]:
                        t = _st()
                        try:
                            t.in_rec = True
                            tag, fmode, runner = _runner_tag_mode(self)
                            gk = _gkey_str(shape_key)
                            mode = None
                            bs = None
                            extra = {"replays": 1}
                            if fb is not None and _is_fb(fb):
                                mode = fb.forward_mode.name
                                bs = int(fb.batch_size)
                                se = t.ctx.get("seq_extra") if t.ctx.get("tag") == tag else None
                                extra.update(se if se else _seq_extra(fb))
                            rawn = None
                            if runner is not None:
                                rawn = getattr(runner, "raw_num_token", None)
                                rb = getattr(runner, "raw_bs", None)
                                if isinstance(rb, int):
                                    bs = rb
                            full = _gkey_full(cname, runner, fmode, shape_key)
                            t.replayed = full
                            old = t.ctx
                            t.ctx = dict(old, tag=tag or old.get("tag"), gkey=full, fmode=mode or fmode)
                            try:
                                _rec(
                                    "replay",
                                    cname,
                                    (gk, mode, bs, rawn if isinstance(rawn, int) else None),
                                    site="",
                                    extra=extra,
                                    t=t,
                                )
                            finally:
                                t.ctx = old
                        except Exception as exc:
                            _err("replay", exc)
                        finally:
                            t.in_rec = False
                    return rp(self, *a, **k)

                replay._sc_wrapped = True
                return replay

            setattr(cls, "replay", mk_rp(rp, cname))


def _patch_mono_binding(mod):
    inst = mod.__dict__.get("_install_forward")
    if inst is None or getattr(inst, "_sc_wrapped", False):
        return

    class BuiltProxy:
        def __init__(self, built, spec):
            object.__setattr__(self, "_b", built)
            name = getattr(spec, "name", "mono")
            fwd = built.forward

            @functools.wraps(fwd)
            def forward(plan, *args, **kwargs):
                if _ON[0]:
                    t = _st()
                    try:
                        t.in_rec = True
                        key = getattr(plan, "key", None)
                        ks = (
                            getattr(key, "forward_mode", None),
                            getattr(key, "batch_size", None),
                            getattr(key, "tokens_per_request", None),
                        )
                        fb = kwargs.get("forward_batch") if "forward_batch" in kwargs else (args[2] if len(args) > 2 else None)
                        old = t.ctx
                        ctx = dict(old)
                        if fb is not None and _is_fb(fb):
                            _fb_ctx(fb, ctx)
                        t.ctx = ctx
                        try:
                            _rec("mono", name, (ks, _sig_args(args[:2], {})), site="", t=t)
                        finally:
                            t.ctx = old
                    except Exception as exc:
                        _err("mono", exc)
                    finally:
                        t.in_rec = False
                return fwd(plan, *args, **kwargs)

            object.__setattr__(self, "forward", forward)

        def __getattr__(self, n):
            return getattr(object.__getattribute__(self, "_b"), n)

    @functools.wraps(inst)
    def _install_forward(*a, **k):
        try:
            if "built" in k:
                k["built"] = BuiltProxy(k["built"], k.get("spec"))
        except Exception as exc:
            _err("mono-install", exc)
        return inst(*a, **k)

    _install_forward._sc_wrapped = True
    mod._install_forward = _install_forward


# ── vLLM hooks (model runner V2, vllm/v1/worker/gpu) ─────────────────────────
#
# Phases use SGLang's forward-mode names where they mean the same thing: target
# EXTEND (only prefill tokens), MIXED (prefill chunks and decode rows in one step),
# TARGET_VERIFY (every request verifies its drafts), DECODE (one token per request);
# draft DRAFT_EXTEND (the MTP pass over the target step's tokens) and DECODE (the
# later draft steps). Graph keys are `<runner>/<FULL|PIECEWISE>:<tokens>[,reqs=..,q=..]`
# with runner target, draft_prefill or draft_decode.

_VLLM = {"prompt_len": {}, "step": None}


def _vllm_role(manager):
    return getattr(manager, "_sc_role", None) or "target"


def _vllm_desc_key(role, desc):
    mode = getattr(getattr(desc, "cg_mode", None), "name", None) or str(getattr(desc, "cg_mode", "?"))
    parts = [f"{role}/{mode}:{getattr(desc, 'num_tokens', '?')}"]
    nr = getattr(desc, "num_reqs", None)
    if nr is not None:
        parts.append(f"reqs={nr}")
    q = getattr(desc, "uniform_token_count", None)
    if q is not None:
        parts.append(f"q={q}")
    mq = getattr(desc, "max_query_len", None)
    if mq is not None and q is None:
        parts.append(f"maxq={mq}")
    k = getattr(desc, "num_speculative_tokens", None)
    if k:
        parts.append(f"k={k}")
    lo = getattr(desc, "num_active_loras", 0)
    if lo:
        parts.append(f"loras={lo}")
    ub = getattr(desc, "num_ubatches", 1)
    if ub and ub != 1:
        parts.append(f"ub={ub}")
    return ",".join(parts)


def _vllm_fmode(role, mode, uniform):
    if role == "draft_prefill":
        return "DRAFT_EXTEND"
    if role == "draft_decode":
        return "DECODE"
    if role == "draft_query":
        # DFlash/DSpark: one draft forward over the query block proposes every draft token
        return "DRAFT_BLOCK"
    if mode == "FULL" and uniform is not None:
        return "TARGET_VERIFY" if uniform > 1 else "DECODE"
    return "MIXED"


def _vllm_step_info(so):
    """Phase and KV/extend-length histograms of one scheduler step."""
    pl = _VLLM["prompt_len"]
    for rid in getattr(so, "finished_req_ids", None) or ():
        pl.pop(rid, None)
    comp = {}
    for r in getattr(so, "scheduled_new_reqs", None) or []:
        ids = getattr(r, "prompt_token_ids", None)
        if ids is not None:
            pl[r.req_id] = len(ids)
        comp[r.req_id] = int(getattr(r, "num_computed_tokens", 0) or 0)
    cr = getattr(so, "scheduled_cached_reqs", None)
    if cr is not None:
        for rid, c in zip(getattr(cr, "req_ids", ()) or (), getattr(cr, "num_computed_tokens", ()) or ()):
            comp[rid] = int(c)
    spec = getattr(so, "scheduled_spec_decode_tokens", None) or {}
    nst = getattr(so, "num_scheduled_tokens", None) or {}
    kvh, exh, prh, pairs = {}, {}, {}, {}
    n_pre = n_dec = 0
    max_kv = sum_kv = max_ex = max_pre = 0
    for rid, n in nst.items():
        n = int(n)
        c = comp.get(rid, 0)
        p = pl.get(rid)
        decoding = bool(spec.get(rid)) or (p is not None and c >= p)
        kv = c + n
        b = _bucket(kv)
        kvh[b] = kvh.get(b, 0) + 1
        max_kv = max(max_kv, kv)
        sum_kv += kv
        if decoding:
            n_dec += 1
            continue
        n_pre += 1
        bq, bp = _bucket(n), _bucket(c)
        exh[bq] = exh.get(bq, 0) + 1
        prh[bp] = prh.get(bp, 0) + 1
        pk = f"{bq}|{bp}"
        pairs[pk] = pairs.get(pk, 0) + 1
        max_ex = max(max_ex, n)
        max_pre = max(max_pre, c)
    if n_pre:
        fmode = "MIXED" if n_dec else "EXTEND"
    else:
        fmode = "TARGET_VERIFY" if spec else "DECODE"
    extra = {"kv_len_hist": kvh, "max_kv_len": max_kv, "sum_kv_len": sum_kv}
    if n_pre:
        extra.update(extend_len_hist=exh, prefix_len_hist=prh, extend_prefix_pairs=pairs,
                     max_extend_len=max_ex, max_prefix_len=max_pre)
    return {"fmode": fmode, "reqs": len(nst), "tokens": int(getattr(so, "total_num_scheduled_tokens", 0) or 0),
            "extra": extra}


def _vllm_replay(manager, desc, key, t, mark=True):
    role = _vllm_role(manager)
    tag = "draft" if role.startswith("draft") else "target"
    gk = key or _vllm_desc_key(role, desc)
    step = _VLLM["step"] or {}
    if tag == "target":
        fm = step.get("fmode")
        extra = dict(step.get("extra") or {})
    else:
        mode = "FULL" if key is None else "PIECEWISE"
        fm = _vllm_fmode(role, mode, getattr(desc, "uniform_token_count", None))
        extra = {}
    extra["replays"] = 1
    old = t.ctx
    t.in_rec = True
    try:
        t.ctx = dict(old, tag=tag, gkey=gk, fmode=fm)
        _rec("replay", role, (gk, fm, step.get("reqs"), step.get("tokens")), site="", extra=extra, t=t)
    finally:
        t.ctx = old
        t.in_rec = False
    if tag == "target" and mark:
        t.replayed = gk


def _patch_vllm_custom_op(mod):
    reg = mod.__dict__.get("direct_register_custom_op")
    if reg is None or getattr(reg, "_sc_wrapped", False):
        return

    @functools.wraps(reg)
    def direct_register_custom_op(*a, **k):
        try:
            a = list(a)
            name = k.get("op_name", a[0] if a else None)
            lib = k.get("target_lib")
            ns = getattr(lib, "ns", None) or "vllm"
            if "op_func" in k:
                k["op_func"] = _wrap_cop(k["op_func"], f"{ns}::{name}")
            elif len(a) > 1:
                a[1] = _wrap_cop(a[1], f"{ns}::{name}")
        except Exception as exc:
            _err("cop-register", exc)
        return reg(*a, **k)

    direct_register_custom_op._sc_wrapped = True
    mod.direct_register_custom_op = direct_register_custom_op


def _patch_inductor(mod):
    CA = getattr(mod, "CachingAutotuner", None)
    if not isinstance(CA, type):
        return
    run = CA.__dict__.get("run")
    if isinstance(run, types.FunctionType) and not getattr(run, "_sc_wrapped", False):

        @functools.wraps(run)
        def ind_run(self, *args, **kwargs):
            if _ON[0]:
                t = _st()
                if not t.in_rec and not t.in_bench:
                    t.in_rec = True
                    try:
                        nm = self.__dict__.get("_sc_name")
                        if nm is None:
                            meta = getattr(self, "inductor_meta", None) or {}
                            fn = getattr(self, "fn", None)
                            nm = (meta.get("kernel_name") if isinstance(meta, dict) else None) or getattr(fn, "__name__", None) \
                                or getattr(getattr(fn, "fn", None), "__name__", None) or "?"
                            self.__dict__["_sc_name"] = nm
                        _rec("inductor", str(nm), _sig_args(args, {}), t=t)
                    except _Skip:
                        pass
                    except Exception as exc:
                        _err("inductor", exc)
                    finally:
                        t.in_rec = False
            return run(self, *args, **kwargs)

        ind_run._sc_wrapped = True
        CA.run = ind_run
    for mname in ("benchmark_all_configs", "autotune_to_one_config", "coordinate_descent_tuning"):
        f = CA.__dict__.get(mname)
        if isinstance(f, types.FunctionType) and not getattr(f, "_sc_wrapped", False):

            def mk(f):
                @functools.wraps(f)
                def bench(self, *a, **k):
                    t = _st()
                    prev = t.in_bench
                    t.in_bench = True
                    try:
                        return f(self, *a, **k)
                    finally:
                        t.in_bench = prev

                bench._sc_wrapped = True
                return bench

            setattr(CA, mname, mk(f))


def _patch_vllm_model_runner(mod):
    GMR = getattr(mod, "GPUModelRunner", None)
    if not isinstance(GMR, type):
        return
    lm = GMR.__dict__.get("load_model")
    if isinstance(lm, types.FunctionType) and not getattr(lm, "_sc_wrapped", False):

        @functools.wraps(lm)
        def load_model(self, *a, **k):
            r = lm(self, *a, **k)
            try:
                _annotate(self, self.model, tag="target")
                dm = getattr(getattr(self, "speculator", None), "model", None)
                if dm is not None:
                    _annotate(self, dm, tag="draft")
            except Exception as exc:
                _err("annotate", exc)
            return r

        load_model._sc_wrapped = True
        GMR.load_model = load_model

    cm = GMR.__dict__.get("capture_model")
    if isinstance(cm, types.FunctionType) and not getattr(cm, "_sc_wrapped", False):

        @functools.wraps(cm)
        def capture_model(self, *a, **k):
            # profile_only: the memory-profiling capture, discarded and captured again
            prof = bool(k.get("profile_only", False))
            if prof:
                _SUPPRESS[0] += 1
            try:
                return cm(self, *a, **k)
            finally:
                if prof:
                    _SUPPRESS[0] -= 1

        capture_model._sc_wrapped = True
        GMR.capture_model = capture_model

    ex = GMR.__dict__.get("execute_model")
    if isinstance(ex, types.FunctionType) and not getattr(ex, "_sc_wrapped", False):

        @functools.wraps(ex)
        def execute_model(self, scheduler_output, *a, **k):
            dummy = bool(k.get("dummy_run", False)) or (len(a) > 1 and a[1] is True)
            if not _ON[0] or dummy:
                return ex(self, scheduler_output, *a, **k)
            t = _st()
            old = t.ctx
            info = None
            try:
                info = _vllm_step_info(scheduler_output)
                _VLLM["step"] = info
                t.ctx = {"tag": "target", "fmode": info["fmode"], "seq_extra": info["extra"]}
            except Exception as exc:
                _err("vllm-step", exc)
            t.replayed = None
            try:
                return ex(self, scheduler_output, *a, **k)
            finally:
                try:
                    if info is not None and info["tokens"]:
                        graph = f"replay:{t.replayed}" if t.replayed else "eager"
                        t.in_rec = True
                        _rec("batch", info["fmode"], (info["reqs"], info["tokens"], graph), site="",
                             extra=dict(info["extra"], steps=1), t=t)
                except Exception as exc:
                    _err("vllm-batch", exc)
                finally:
                    t.in_rec = False
                    t.ctx = old
                    t.replayed = None

        execute_model._sc_wrapped = True
        GMR.execute_model = execute_model

    st_ = GMR.__dict__.get("sample_tokens")
    if isinstance(st_, types.FunctionType) and not getattr(st_, "_sc_wrapped", False):

        @functools.wraps(st_)
        def sample_tokens(self, *a, **k):
            if not _ON[0]:
                return st_(self, *a, **k)
            t = _st()
            old = t.ctx
            step = _VLLM["step"] or {}
            t.ctx = {"tag": "target", "fmode": f"SAMPLE:{step.get('fmode') or '?'}"}
            try:
                return st_(self, *a, **k)
            finally:
                t.ctx = old

        sample_tokens._sc_wrapped = True
        GMR.sample_tokens = sample_tokens


def _patch_vllm_cg_manager(mod):
    CGM = getattr(mod, "CudaGraphManager", None)
    if not isinstance(CGM, type):
        return
    cap = CGM.__dict__.get("capture")
    if isinstance(cap, types.FunctionType) and not getattr(cap, "_sc_wrapped", False):

        @functools.wraps(cap)
        def capture(self, create_forward_fn, *a, **k):
            if not _ON[0]:
                return cap(self, create_forward_fn, *a, **k)
            role = _vllm_role(self)
            tag = "draft" if role.startswith("draft") else "target"

            def cff(desc, warmup, *fa, **fk):
                fwd = create_forward_fn(desc, warmup, *fa, **fk)
                gk = _vllm_desc_key(role, desc)
                mode = getattr(getattr(desc, "cg_mode", None), "name", "?")
                fm = _vllm_fmode(role, mode, getattr(desc, "uniform_token_count", None))

                def f(cg_mode, *xa, **xk):
                    t = _st()
                    old = t.ctx
                    t.ctx = dict(old, tag=tag, fmode=fm, gkey=gk)
                    try:
                        if _is_capturing[0]() or getattr(cg_mode, "name", "") == "PIECEWISE":
                            t.in_rec = True
                            try:
                                _rec("graph", "capture_one", (role, gk), site="", t=t)
                            finally:
                                t.in_rec = False
                        return fwd(cg_mode, *xa, **xk)
                    finally:
                        t.ctx = old

                return f

            return cap(self, cff, *a, **k)

        capture._sc_wrapped = True
        CGM.capture = capture

    rf = CGM.__dict__.get("run_fullgraph")
    if isinstance(rf, types.FunctionType) and not getattr(rf, "_sc_wrapped", False):

        @functools.wraps(rf)
        def run_fullgraph(self, desc, *a, **k):
            if not _ON[0]:
                return rf(self, desc, *a, **k)
            t = _st()
            if t.reentry == 0:
                try:
                    _vllm_replay(self, desc, None, t)
                except Exception as exc:
                    _err("vllm-replay", exc)
            t.reentry += 1
            try:
                return rf(self, desc, *a, **k)
            finally:
                t.reentry -= 1

        run_fullgraph._sc_wrapped = True
        CGM.run_fullgraph = run_fullgraph

    rp = CGM.__dict__.get("run_pw_graph")
    if isinstance(rp, types.FunctionType) and not getattr(rp, "_sc_wrapped", False):

        @functools.wraps(rp)
        def run_pw_graph(self, *a, **k):
            if _ON[0]:
                t = _st()
                try:
                    from vllm.forward_context import get_forward_context

                    n = get_forward_context().batch_descriptor.num_tokens
                    _vllm_replay(self, None, f"{_vllm_role(self)}/PIECEWISE:{n}", t)
                except Exception as exc:
                    _err("vllm-pw-replay", exc)
            return rp(self, *a, **k)

        run_pw_graph._sc_wrapped = True
        CGM.run_pw_graph = run_pw_graph


def _ctx_method(cls, mname, tag, fmode):
    """Run cls.mname under the given model tag and forward mode (keeping a graph key)."""
    f = cls.__dict__.get(mname)
    if not isinstance(f, types.FunctionType) or getattr(f, "_sc_wrapped", False):
        return

    @functools.wraps(f)
    def w(self, *a, **k):
        if not _ON[0]:
            return f(self, *a, **k)
        t = _st()
        old = t.ctx
        t.ctx = dict(old, tag=tag, fmode=fmode)
        try:
            return f(self, *a, **k)
        finally:
            t.ctx = old

    w._sc_wrapped = True
    setattr(cls, mname, w)


def _patch_vllm_ar_speculator(mod):
    AR = getattr(mod, "AutoRegressiveSpeculator", None)
    if not isinstance(AR, type):
        return
    icm = AR.__dict__.get("init_cudagraph_manager")
    if isinstance(icm, types.FunctionType) and not getattr(icm, "_sc_wrapped", False):

        @functools.wraps(icm)
        def init_cudagraph_manager(self, *a, **k):
            r = icm(self, *a, **k)
            for attr, role in (("prefill_cudagraph_manager", "draft_prefill"), ("decode_cudagraph_manager", "draft_decode")):
                m = getattr(self, attr, None)
                if m is not None:
                    try:
                        m._sc_role = role
                    except Exception:
                        pass
            return r

        init_cudagraph_manager._sc_wrapped = True
        AR.init_cudagraph_manager = init_cudagraph_manager
    for mname in ("_multi_step_decode", "_fused_multi_step_decode"):
        _ctx_method(AR, mname, "draft", "DECODE")


def _patch_vllm_tdar_speculator(mod):
    TD = getattr(mod, "TargetDependentARSpeculator", None)
    if not isinstance(TD, type):
        return
    _ctx_method(TD, "_prefill", "draft", "DRAFT_EXTEND")
    _ctx_method(TD, "_decode", "draft", "DECODE")


def _patch_vllm_routed_experts(mod):
    RE = getattr(mod, "RoutedExperts", None)
    if not isinstance(RE, type):
        return
    fm = RE.__dict__.get("forward_modular")
    if isinstance(fm, types.FunctionType) and not getattr(fm, "_sc_wrapped", False):

        @functools.wraps(fm)
        def forward_modular(self, *a, **k):
            if _ON[0] and MOE_LOAD and not _is_capturing[0]() and not _is_compiling[0]():
                t = _st()
                if not t.in_rec:
                    t.in_rec = True
                    try:
                        ids = k.get("topk_ids", a[2] if len(a) > 2 else None)
                        torch = _torch[0]
                        if isinstance(ids, torch.Tensor) and ids.dim() == 2 and ids.numel():
                            E = int(getattr(self, "local_num_experts", 0) or getattr(self, "global_num_experts", 0) or 0)
                            _moe_load_ids(self, ids, E, t)
                    except _Skip:
                        pass
                    except Exception as exc:
                        _err("vllm-moe-load", exc)
                    finally:
                        t.in_rec = False
            return fm(self, *a, **k)

        forward_modular._sc_wrapped = True
        RE.forward_modular = forward_modular


def _patch_vllm_dflash_speculator(mod):
    """DFlash and its subclass DSpark, labelled as the build at hand was in its committed capture.

    - A build whose speculator has `_precompute_context_kv` (the DeepSeek-V4.1 and GLM-5.3 vLLM captures): one
      parallel draft pass a step, the query forward in a FULL graph of its own manager (role draft_decode, phase
      draft:DECODE), and the context step that writes the draft's K/V for the target step's tokens (phase
      draft:DRAFT_EXTEND).
    - Otherwise (InferenceX's Kimi-K3.1-Pro vLLM fork): the draft runs once per step over the query block, in eager
      mode or from its query CUDA graphs (role draft_query, phase draft:DRAFT_BLOCK)."""
    DF = getattr(mod, "DFlashSpeculator", None)
    if not isinstance(DF, type):
        return
    split = isinstance(DF.__dict__.get("_precompute_context_kv"), types.FunctionType)
    role = "draft_decode" if split else "draft_query"
    icm = DF.__dict__.get("init_cudagraph_manager")
    if isinstance(icm, types.FunctionType) and not getattr(icm, "_sc_wrapped", False):

        @functools.wraps(icm)
        def init_cudagraph_manager(self, *a, **k):
            r = icm(self, *a, **k)
            m = getattr(self, "query_cudagraph_manager", None)
            if m is not None:
                try:
                    m._sc_role = role
                except Exception:
                    pass
            return r

        init_cudagraph_manager._sc_wrapped = True
        DF.init_cudagraph_manager = init_cudagraph_manager
    if split:
        _ctx_method(DF, "propose", "draft", "DECODE")
        _ctx_method(DF, "_precompute_context_kv", "draft", "DRAFT_EXTEND")
    else:
        _ctx_method(DF, "_run_model", "draft", "DRAFT_BLOCK")


def _small_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and -(1 << 24) < v < (1 << 24)


def _patch_vllm_flydsl_launch(mod):
    """`_run_compiled(launcher, *args)`: a FlyDSL host launcher and its arguments, which are raw
    pointers, sizes and a stream. Recorded as the launcher's name with the small integers kept
    and every pointer written as "p"."""
    fn = mod.__dict__.get("_run_compiled")
    if not isinstance(fn, types.FunctionType) or getattr(fn, "_sc_wrapped", False):
        return

    @functools.wraps(fn)
    def _run_compiled(launcher, *args):
        if _ON[0]:
            t = _st()
            if not t.in_rec and not t.in_bench:
                t.in_rec = True
                try:
                    nm = getattr(launcher, "__qualname__", None) or getattr(launcher, "__name__", None) \
                        or type(launcher).__name__
                    mm = getattr(launcher, "__module__", "") or ""
                    sig = tuple(a if _small_int(a) or isinstance(a, float) else ("p" if isinstance(a, int) else ("O", type(a).__name__))
                                for a in args)
                    _rec("flydsl", f"{mm}.{nm}" if mm else str(nm), sig, t=t)
                except _Skip:
                    pass
                except Exception as exc:
                    _err("flydsl-launch", exc)
                finally:
                    t.in_rec = False
        return fn(launcher, *args)

    _run_compiled._sc_wrapped = True
    mod._run_compiled = _run_compiled


def _patch_vllm_dsv41_mono(mod):
    """DeepSeek-V4.1's mono decode runner: `forward` (K1 + K2: the attention seam, attention,
    FFN seam, MoE and both TP reductions of one layer) and `ffn` (the FFN launch of a layer
    whose attention vLLM ran). Recorded in view `mono` with the build parameters and the
    shapes of the step's tensors."""
    ML = getattr(mod, "DSV41MonoLayer", None)
    if not isinstance(ML, type):
        return

    def mk(f, which):
        @functools.wraps(f)
        def w(self, wts, *a, **k):
            if _ON[0]:
                t = _st()
                if not t.in_rec and not t.in_bench:
                    t.in_rec = True
                    try:
                        x = a[0] if a else None
                        M = int(x.shape[0]) if x is not None else None
                        attn = getattr(wts, "attn", None)
                        ratio = getattr(attn, "ratio", None) if attn is not None else 0
                        gate = getattr(wts, "gate_w", None)
                        experts = int(gate.shape[0]) if gate is not None else getattr(self, "experts", None)
                        if which == "forward":
                            fold = k.get("fold", True)
                            index = k.get("select") is not None
                            topk = getattr(self, "topk", None)
                            extra_t = tuple((n, _osig(k.get(n))) for n in ("topk_indices", "comp_cache", "comp_block_table")
                                            if k.get(n) is not None)
                            swa = a[7] if len(a) > 7 else k.get("swa_cache")
                            extra_t = (("swa_cache", _osig(swa)),) + extra_t
                            try:
                                tuned = bool(self.tuned(M, ratio)) if M else None
                            except Exception:
                                tuned = None
                        else:
                            fold, index, tuned = None, None, None
                            topk = k.get("topk", 6)
                            extra_t = ()
                        sig = (("M", M), ("tp", getattr(self, "tp", None)), ("ratio", ratio), ("fold", fold),
                               ("index", index), ("experts", experts), ("topk", topk),
                               ("swa_width", getattr(self, "swa_width", None)), ("tuned", tuned),
                               ("x", _osig(x))) + extra_t
                        _rec("mono", f"DSV41MonoLayer.{which}", sig, t=t)
                    except _Skip:
                        pass
                    except Exception as exc:
                        _err("dsv41-mono", exc)
                    finally:
                        t.in_rec = False
            return f(self, wts, *a, **k)

        w._sc_wrapped = True
        return w

    for which in ("forward", "ffn"):
        f = ML.__dict__.get(which)
        if isinstance(f, types.FunctionType) and not getattr(f, "_sc_wrapped", False):
            setattr(ML, which, mk(f, which))


def _patch_vllm_dsv41_mono_decode(mod):
    MD = getattr(mod, "MonoDecodeLayer", None)
    if not isinstance(MD, type):
        return
    sm = MD.__dict__.get("_skip")
    f = getattr(sm, "__func__", None)
    if not isinstance(sm, staticmethod) or not isinstance(f, types.FunctionType) or getattr(f, "_sc_wrapped", False):
        return

    @functools.wraps(f)
    def _skip(why, *a, **k):
        if _ON[0]:
            t = _st()
            if not t.in_rec:
                t.in_rec = True
                try:
                    _rec("mono", "MonoDecodeLayer.skip", (str(why)[:64],), t=t)
                except Exception as exc:
                    _err("dsv41-mono-skip", exc)
                finally:
                    t.in_rec = False
        return f(why, *a, **k)

    _skip._sc_wrapped = True
    MD._skip = staticmethod(_skip)


def _patch_vllm_dsv41_replay_cg(mod):
    """The decoder-replay graph manager: its graphs get their own role (graph keys `target_replay/PIECEWISE:<n>`,
    not the model's) and every `run` counts as a replay of its graph, inside the step it serves (the step keeps its
    own graph state: a replay graph runs inside an eager step or a model graph's eager break)."""
    RM = getattr(mod, "DecoderReplayCudaGraphManager", None)
    if not isinstance(RM, type):
        return
    init = RM.__dict__.get("__init__")
    if isinstance(init, types.FunctionType) and not getattr(init, "_sc_wrapped", False):

        @functools.wraps(init)
        def __init__(self, *a, **k):
            init(self, *a, **k)
            try:
                self._sc_role = "target_replay"
            except Exception:
                pass

        __init__._sc_wrapped = True
        RM.__init__ = __init__
    run = RM.__dict__.get("run")
    if isinstance(run, types.FunctionType) and not getattr(run, "_sc_wrapped", False):

        @functools.wraps(run)
        def run_(self, *a, **k):
            if _ON[0]:
                t = _st()
                try:
                    from vllm.forward_context import get_forward_context

                    n = get_forward_context().batch_descriptor.num_tokens
                    _vllm_replay(self, None, f"{_vllm_role(self)}/PIECEWISE:{n}", t, mark=False)
                except Exception as exc:
                    _err("vllm-replay-layers", exc)
            return run(self, *a, **k)

        run_._sc_wrapped = True
        RM.run = run_


def _wrap_cop(fn, qual):
    """A vLLM custom op's implementation; the layer it serves (its layer_name argument) is its site."""
    if getattr(fn, "_sc_wrapped", False):
        return fn
    ON, compiling, st, sig_args, rec, err, Skip, norm_site = (
        _ON, _is_compiling, _st, _sig_args, _rec, _err, _Skip, _norm_site)

    def w(*a, **k):
        if ON[0] and not compiling[0]():
            t = st()
            if not t.in_rec and not t.in_bench and not t.in_op:
                t.in_rec = True
                site = None
                layer = None
                try:
                    raw = None
                    for v in list(k.values()) + list(a):
                        s = v if type(v) is str else getattr(v, "value", None)
                        if type(s) is str and "layers." in s and len(s) < 240:
                            raw = s
                            break
                    sa, sk = a, k
                    if raw is not None:
                        site, layer = norm_site(raw)
                        sa = tuple(site if (type(v) is str and v == raw) else v for v in a)
                        if k:
                            sk = {kk: (site if (type(vv) is str and vv == raw) else vv) for kk, vv in k.items()}
                        site = f"{t.ctx.get('tag') or 'target'}:{site}"
                    rec("cop", qual, sig_args(sa, sk), site=site, layer=layer, t=t)
                except Skip:
                    pass
                except Exception as exc:
                    err("cop:" + qual, exc)
                finally:
                    t.in_rec = False
                if site is not None:
                    t.sites.append(site)
                    t.lstack.append(layer)
                    try:
                        return fn(*a, **k)
                    finally:
                        t.sites.pop()
                        t.lstack.pop()
        return fn(*a, **k)

    try:
        w = _rebind(w, fn)
        w._sc_wrapped = True
    except Exception:
        return fn
    return w


# ── generic wrappers ─────────────────────────────────────────────────────────


def _rebind(w, fn):
    """Give the wrapper the wrapped function's globals.

    torch.library.infer_schema evaluates string annotations in the function's
    __globals__, and SGLang registers some library functions as custom ops; the
    wrapper reaches every name it needs through its closure, so only builtins
    resolve in the borrowed globals.
    """
    g = getattr(fn, "__globals__", None)
    if isinstance(g, dict):
        try:
            w = types.FunctionType(w.__code__, g, w.__name__, w.__defaults__, w.__closure__)
        except Exception:
            pass
    functools.update_wrapper(w, fn)
    return w


def _wrap_fn(fn, qual, view="fn"):
    if getattr(fn, "_sc_wrapped", False):
        return fn
    ON, compiling, st, sig_args, has_tensor, rec, err, Skip = (
        _ON, _is_compiling, _st, _sig_args, _has_tensor, _rec, _err, _Skip)

    is_op = view == "op"
    in_fly = _in_flydsl_trace

    def w(*a, **k):
        if ON[0] and not compiling[0]() and not in_fly():
            t = st()
            if not t.in_rec and not t.in_bench and not t.in_op:
                t.in_rec = True
                try:
                    s = sig_args(a, k)
                    if has_tensor(s):
                        rec(view, qual, s, t=t)
                except Skip:
                    pass
                except Exception as exc:
                    err("fn:" + qual, exc)
                finally:
                    t.in_rec = False
                if is_op:
                    t.in_op = True
                    try:
                        return fn(*a, **k)
                    finally:
                        t.in_op = False
        return fn(*a, **k)

    try:
        w = _rebind(w, fn)
        w._sc_wrapped = True
    except Exception:
        return fn
    return w


def _wrap_method(f, qual, view):
    ON, compiling, st, sig_args, has_tensor, rec, err, Skip = (
        _ON, _is_compiling, _st, _sig_args, _has_tensor, _rec, _err, _Skip)

    def w(self, *a, **k):
        if ON[0] and not compiling[0]():
            t = st()
            if not t.in_rec:
                t.in_rec = True
                try:
                    s = sig_args(a, k)
                    if has_tensor(s):
                        rec(view, qual, s, t=t)
                except Skip:
                    pass
                except Exception as exc:
                    err("meth:" + qual, exc)
                finally:
                    t.in_rec = False
        return f(self, *a, **k)

    w = _rebind(w, f)
    w._sc_wrapped = True
    return w


def _patch_lib_module(mod):
    name = mod.__name__
    for an, obj in list(vars(mod).items()):
        if an.startswith("__"):
            continue
        if isinstance(obj, types.FunctionType):
            om = getattr(obj, "__module__", "") or ""
            if not om.startswith(ALL_LIB_PREFIXES) or getattr(obj, "_sc_wrapped", False):
                continue
            if om != name and om in sys.modules:
                # re-export: wrap at the defining module's object, reuse here
                src = sys.modules[om].__dict__.get(obj.__name__)
                if src is not None and getattr(src, "_sc_wrapped", False) and getattr(src, "__wrapped__", None) is obj:
                    setattr(mod, an, src)
                    continue
            setattr(mod, an, _wrap_fn(obj, f"{om}.{obj.__qualname__}"))
        elif isinstance(obj, types.BuiltinFunctionType):
            om = getattr(obj, "__module__", None) or name
            if getattr(obj, "_sc_wrapped", False):
                continue
            if not (om.startswith(ALL_LIB_PREFIXES) or om.startswith("module_") or om == name):
                continue
            try:
                setattr(mod, an, _wrap_fn(obj, f"{om}.{getattr(obj, '__name__', an)}"))
            except Exception:
                pass


def _patch_methods(mod, names, view, skip_modules=True):
    torch = _torch[0]
    for cname, cls in list(vars(mod).items()):
        if not isinstance(cls, type) or cls.__module__ != mod.__name__:
            continue
        if skip_modules and torch is not None and issubclass(cls, torch.nn.Module):
            continue
        for m in names:
            f = cls.__dict__.get(m)
            if isinstance(f, types.FunctionType) and not getattr(f, "_sc_wrapped", False):
                setattr(cls, m, _wrap_method(f, f"{cname}.{m}", view))


def _patch_triton_jit(mod):
    JIT = getattr(mod, "JITFunction", None)
    if JIT is None:
        return
    run = JIT.__dict__.get("run")
    if run is None or getattr(run, "_sc_wrapped", False):
        return

    def jit_run(self, *args, **kwargs):
        if _ON[0]:
            t = _st()
            if not t.in_rec and not t.in_bench:
                t.in_rec = True
                try:
                    nm = self.__dict__.get("_sc_name")
                    if nm is None:
                        fn = getattr(self, "fn", None)
                        nm = f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__name__', '?')}"
                        self.__dict__["_sc_name"] = nm
                    kw = {k: v for k, v in kwargs.items() if k not in ("grid", "warmup", "stream")}
                    _rec("triton", nm, _sig_args(args, kw), t=t)
                except _Skip:
                    pass
                except Exception as exc:
                    _err("triton", exc)
                finally:
                    t.in_rec = False
        return run(self, *args, **kwargs)

    jit_run._sc_wrapped = True
    JIT.run = jit_run


def _patch_triton_autotuner(mod):
    AT = getattr(mod, "Autotuner", None)
    if AT is None:
        return
    for mname in ("_bench", "bench"):
        f = AT.__dict__.get(mname)
        if isinstance(f, types.FunctionType) and not getattr(f, "_sc_wrapped", False):

            def mk(f):
                @functools.wraps(f)
                def bench(self, *a, **k):
                    t = _st()
                    prev = t.in_bench
                    t.in_bench = True
                    try:
                        return f(self, *a, **k)
                    finally:
                        t.in_bench = prev

                bench._sc_wrapped = True
                return bench

            setattr(AT, mname, mk(f))


def _patch_tilelang(mod):
    for cname in ("JITKernel", "AutoTuneImpl"):
        cls = getattr(mod, cname, None)
        if not isinstance(cls, type):
            continue
        f = cls.__dict__.get("__call__")
        if isinstance(f, types.FunctionType) and not getattr(f, "_sc_wrapped", False):

            def mk(f, cname):
                @functools.wraps(f)
                def call(self, *a, **k):
                    if _ON[0]:
                        t = _st()
                        if not t.in_rec:
                            t.in_rec = True
                            try:
                                nm = getattr(self, "_sc_name", None)
                                if nm is None:
                                    src = getattr(self, "prim_func", None) or getattr(self, "func", None)
                                    nm = f"tilelang.{getattr(src, '__name__', None) or getattr(getattr(src, 'attrs', None), 'global_symbol', None) or cname}"
                                    try:
                                        self._sc_name = nm
                                    except Exception:
                                        pass
                                _rec("tilelang", str(nm), _sig_args(a, k), t=t)
                            except Exception as exc:
                                _err("tilelang", exc)
                            finally:
                                t.in_rec = False
                    return f(self, *a, **k)

                call._sc_wrapped = True
                return call

            setattr(cls, "__call__", mk(f, cname))


# ── FlyDSL ───────────────────────────────────────────────────────────────────

_FLY_CTX = [None]
_FLY_CF: dict = {}


def _in_flydsl_trace() -> bool:
    """True while FlyDSL traces a kernel (an MLIR context is current).

    Library helpers then receive IR values, not tensors, and run once per compile: the wrappers
    pass them straight through, so nothing is recorded and no attribute of an IR value is read.
    """
    c = _FLY_CTX[0]
    if c is None:
        m = sys.modules.get("flydsl._mlir.ir")
        if m is None:
            return False
        c = _FLY_CTX[0] = getattr(m, "Context", False)
    if c is False:
        return False
    try:
        return c.current is not None
    except Exception:
        return False


def _fly_sig(a, k):
    """Arguments of a FlyDSL host launch; device pointers passed as integers become "ptr"."""

    def one(x):
        if type(x) is int and not -(2**31) <= x < 2**32:
            return "ptr"
        return _osig(x)

    s = tuple(one(x) for x in a)
    if k:
        s = s + tuple((kk, one(v)) for kk, v in sorted(k.items()))
    return s


def _fly_name(f):
    f = getattr(f, "_original_func", None) or getattr(f, "func", None) or f
    if isinstance(f, types.MethodType):
        f = f.__func__
    return f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', type(f).__name__)}"


def _fly_rec(name, a, k):
    if not _ON[0] or _in_flydsl_trace():
        return
    t = _st()
    if t.in_rec or t.in_bench:
        return
    t.in_rec = True
    try:
        _rec("flydsl", name, _fly_sig(a, k), t=t)
    except _Skip:
        pass
    except Exception as exc:
        _err("flydsl:" + name, exc)
    finally:
        t.in_rec = False


def _patch_flydsl(mod):
    """Host launches of FlyDSL kernels: JitFunction calls, flyc.compile (which also launches once)
    and the CompiledFunction it returns (named after the function it compiled)."""
    jf = getattr(mod, "JitFunction", None)
    f = jf.__dict__.get("__call__") if isinstance(jf, type) else None
    if isinstance(f, types.FunctionType) and not getattr(f, "_sc_wrapped", False):

        def mk_jit(f):
            @functools.wraps(f)
            def call(self, *a, **k):
                if _ON[0] and not _in_flydsl_trace():
                    nm = self.__dict__.get("_sc_name")
                    if nm is None:
                        nm = self.__dict__["_sc_name"] = _fly_name(self)
                    _fly_rec(nm, a, k)
                return f(self, *a, **k)

            call._sc_wrapped = True
            return call

        jf.__call__ = mk_jit(f)
    cc = getattr(mod, "CompileCallable", None)
    f = cc.__dict__.get("__call__") if isinstance(cc, type) else None
    if isinstance(f, types.FunctionType) and not getattr(f, "_sc_wrapped", False):

        def mk_compile(f):
            @functools.wraps(f)
            def call(self, func, *a, **k):
                nm = None
                if _ON[0] and (a or k) and not _in_flydsl_trace():
                    try:
                        nm = _fly_name(func)
                    except Exception:
                        nm = "flydsl.compile"
                    _fly_rec(nm, a, k)
                res = f(self, func, *a, **k)
                if nm is not None and res is not None and res is not func:
                    # keep the object: its id names it until the process ends
                    _FLY_CF[id(res)] = (res, nm)
                return res

            call._sc_wrapped = True
            return call

        cc.__call__ = mk_compile(f)
    cf = getattr(mod, "CompiledFunction", None)
    f = cf.__dict__.get("__call__") if isinstance(cf, type) else None
    if isinstance(f, types.FunctionType) and not getattr(f, "_sc_wrapped", False):

        def mk_cf(f):
            @functools.wraps(f)
            def call(self, *a):
                if _ON[0]:
                    e = _FLY_CF.get(id(self))
                    _fly_rec(e[1] if e is not None else "flydsl.CompiledFunction", a, None)
                return f(self, *a)

            call._sc_wrapped = True
            return call

        cf.__call__ = mk_cf(f)


# ── import hook ──────────────────────────────────────────────────────────────


def _after_import(mod):
    name = mod.__name__
    if name in _WRAPPED:
        return
    _WRAPPED.add(name)
    try:
        if name == "torch":
            _on_torch(mod)
            _patch_torch_fns(mod)
        elif name == "torch.nn.modules.module":
            if _torch[0] is None and "torch" in sys.modules:
                _on_torch(sys.modules["torch"])
            _patch_module_call(mod)
        elif name == "torch.utils._python_dispatch":
            if _torch[0] is None and "torch" in sys.modules:
                _on_torch(sys.modules["torch"])
            _make_mode()
        elif name == "triton.runtime.jit":
            _patch_triton_jit(mod)
        elif name == "triton.runtime.autotuner":
            _patch_triton_autotuner(mod)
        elif name.startswith("tilelang.jit") or name.startswith("tilelang.autotuner"):
            _patch_tilelang(mod)
        elif name == "sglang.srt.model_executor.model_runner":
            _patch_model_runner(mod)
        elif name.startswith("sglang.srt.model_executor.runner_backend"):
            _patch_graph_backends(mod)
        elif name == "sglang.srt.kernel_plugins.amd.binding":
            _patch_mono_binding(mod)
        elif name == "torch._inductor.runtime.triton_heuristics":
            _patch_inductor(mod)
        elif name == "vllm.utils.torch_utils":
            _patch_vllm_custom_op(mod)
        elif name == "vllm.v1.worker.gpu.model_runner":
            _patch_vllm_model_runner(mod)
        elif name == "vllm.v1.worker.gpu.cudagraph_utils":
            _patch_vllm_cg_manager(mod)
        elif name == "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator":
            _patch_vllm_ar_speculator(mod)
        elif name == "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator":
            _patch_vllm_tdar_speculator(mod)
        elif name == "vllm.v1.worker.gpu.spec_decode.dflash.speculator":
            _patch_vllm_dflash_speculator(mod)
        elif name == "vllm.model_executor.layers.fused_moe.routed_experts":
            _patch_vllm_routed_experts(mod)
        elif name == "flydsl.compiler.jit_function":
            _patch_flydsl(mod)
        elif name == VLLM_FLYDSL_LAUNCH:
            _patch_vllm_flydsl_launch(mod)
        elif name == VLLM_DSV41_MONO:
            _patch_vllm_dsv41_mono(mod)
        elif name == VLLM_DSV41_MONO_DECODE:
            _patch_vllm_dsv41_mono_decode(mod)
        elif name == VLLM_DSV41_REPLAY_CG:
            _patch_vllm_dsv41_replay_cg(mod)
        if name.startswith(ALL_LIB_PREFIXES):
            _patch_lib_module(mod)
        if name.startswith(ATTN_PREFIX) or name.startswith(VLLM_ATTN_PREFIX):
            _patch_methods(mod, ATTN_METHODS, "attn")
        if name.startswith(QM_PREFIXES) or name.startswith(VLLM_QM_PREFIXES):
            _patch_methods(mod, QM_METHODS, "qm")
    except Exception as exc:
        _err(f"patch:{name}", exc)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _after_import(module)

    def __getattr__(self, n):
        return getattr(self.inner, n)


_WATCH = (
    "torch",
    "triton.runtime.jit",
    "triton.runtime.autotuner",
    "tilelang.jit",
    "flydsl.compiler.jit_function",
    "sglang",
    "vllm",
) + LIB_PREFIXES
VLLM_WATCH = (
    "vllm.utils.torch_utils",
    "vllm.v1.worker.gpu.model_runner",
    "vllm.v1.worker.gpu.cudagraph_utils",
    "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator",
    "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator",
    "vllm.v1.worker.gpu.spec_decode.dflash.speculator",
    VLLM_DSV41_MONO,
    VLLM_DSV41_MONO_DECODE,
    VLLM_DSV41_REPLAY_CG,
    VLLM_ATTN_PREFIX,
) + VLLM_QM_PREFIXES + VLLM_LIB_PREFIXES


def _watched(name: str) -> bool:
    for p in _WATCH:
        if name == p or name.startswith(p + "."):
            if p == "torch":
                return name in ("torch", "torch.nn.modules.module", "torch.utils._python_dispatch",
                                "torch._inductor.runtime.triton_heuristics")
            if p == "vllm":
                return name.startswith(VLLM_WATCH)
            if p == "sglang":
                return name.startswith(
                    (
                        "sglang.srt.model_executor.model_runner",
                        "sglang.srt.model_executor.runner_backend",
                        "sglang.srt.kernel_plugins.amd.binding",
                        ATTN_PREFIX,
                        QM_PREFIXES[0],
                        QM_PREFIXES[1],
                        "sglang.kernels",
                    )
                )
            return True
    return False


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if not _watched(name):
            return None
        for f in sys.meta_path:
            if f is self or isinstance(f, _Finder):
                continue
            try:
                spec = f.find_spec(name, path, target) if hasattr(f, "find_spec") else None
            except Exception:
                spec = None
            if spec is not None:
                if spec.loader is not None and hasattr(spec.loader, "exec_module") and not isinstance(spec.loader, _Loader):
                    spec.loader = _Loader(spec.loader)
                return spec
        return None


def install():
    if not OUT:
        return
    try:
        os.makedirs(OUT, exist_ok=True)
    except Exception:
        pass
    sys.meta_path.insert(0, _Finder())
    # modules imported before this hook (rare: sitecustomize runs first)
    for name, mod in list(sys.modules.items()):
        if mod is not None and _watched(name):
            _after_import(mod)
