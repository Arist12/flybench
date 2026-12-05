"""Makes SGLang's built-in expert distribution recorder (per_pass mode) usable for routing statistics.

Loaded through PYTHONPATH in every process of the server container. It changes no
routing and no serving kernel; it wraps methods of the recorder and two helpers:

1. _ExpertDistributionRecorderReal._on_forward_pass_start remembers the pass's
   forward mode, batch size, real token count and time, and _DetailAccumulator.append
   stores them as record["routing"] next to the pass's global_physical_count, so prefill
   (EXTEND) and verify (TARGET_VERIFY) passes can be told apart and split by phase.
2. _SelectExpertsSinglePassGatherer.on_select_experts drops rows at or beyond the
   pass's real token count. A CUDA graph runs a batch padded to the next captured
   size, the padded rows go through the router too, and on these paths SGLang hands
   their expert ids to the recorder, which would count them as tokens. The count
   lives in a device tensor that (1) refreshes before every recorded pass, so graph
   replays read the current pass's value. It counts with torch scatter_add (the
   stock recorder's own non-Triton path: ids outside [0, experts) are not counted)
   instead of the stock Triton histogram kernel (ROUTE_TRITON_COUNT=1 keeps that
   kernel; ROUTE_NO_PADMASK=1 disables this wrapper).
3. Only world rank 0 keeps the full [layers, experts] count of a pass; other ranks
   keep per-layer sums and a per-layer checksum (sum of count x (expert id + 1)),
   enough to show that every TP rank routed the same tokens the same way.
   ROUTE_ALL_RANKS_FULL=1 keeps the full count on every rank.
4. sglang.srt.layers.moe.topk.select_experts: when no decoder layer is set in the
   recorder (a wide-backbone model can run verify steps without with_current_layer),
   the call's own layer_id is set for the duration of the call;
   a route still without a layer is not counted. The stock hook would index the
   count buffer with None, count into a flattened [layers x experts] row and compile
   a 131,072-bin Triton histogram, which ran in LLVM register allocation for more
   than 10 minutes during the verify-graph capture.
5. sglang.srt.models.kimi_k3: images whose Kimi-K3 model lacks
   get_model_config_for_expert_location (without it the recorder refuses to start)
   get the method as later SGLang defines it (num_hidden_layers, num_experts,
   num_expert_group of the text config). It only describes the model to the
   recorder.
"""

import importlib.abc
import os
import sys
import time

_TARGET = "sglang.srt.eplb.expert_distribution"
_KIMI = "sglang.srt.models.kimi_k3"


def _patch(m):
    import torch

    R = m._ExpertDistributionRecorderReal
    orig_start = R._on_forward_pass_start

    def _on_forward_pass_start(self, forward_batch):
        meta = {}
        try:
            fm = forward_batch.forward_mode
            meta["mode"] = getattr(fm, "name", str(fm))
            meta["bs"] = int(forward_batch.batch_size)
            ids = getattr(forward_batch, "input_ids", None)
            meta["n"] = int(ids.shape[0]) if ids is not None else None
            ent = getattr(forward_batch, "extend_num_tokens", None)
            meta["ext"] = int(ent) if ent is not None else None
            pl = getattr(forward_batch, "extend_prefix_lens_cpu", None)
            meta["prefix"] = int(sum(pl)) if pl is not None else None
            sl = getattr(forward_batch, "seq_lens_sum", None)
            meta["kv"] = int(sl) if sl is not None else None
            meta["t"] = round(time.time(), 3)
        except Exception as exc:  # never break serving
            meta["err"] = repr(exc)[:200]
        self._yz_meta = meta
        n_real = meta.get("n")
        if n_real is not None and getattr(self, "_recording", False):
            for g in getattr(self, "_single_pass_gatherers", {}).values():
                t = getattr(g, "_yz_n", None)
                if t is not None:
                    t.fill_(n_real)
        return orig_start(self, forward_batch)

    R._on_forward_pass_start = _on_forward_pass_start

    A = m._DetailAccumulator
    orig_append = A.append

    full = os.environ.get("ROUTE_ALL_RANKS_FULL") == "1"

    def append(self, *args, **kwargs):
        orig_append(self, *args, **kwargs)
        try:
            rec = m.get_global_expert_distribution_recorder()
            if self._records:
                r = self._records[-1]
                r["routing"] = dict(getattr(rec, "_yz_meta", None) or {})
                wr = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                r["routing"]["world_rank"] = wr
                if wr != 0 and not full:
                    c = r.pop("global_physical_count").to(torch.int64)
                    ids = torch.arange(1, c.shape[1] + 1, dtype=torch.int64)
                    r["layer_sum"] = c.sum(dim=1)
                    r["layer_check"] = (c * ids).sum(dim=1)
        except Exception as exc:
            sys.stderr.write(f"[routing-capture] append tag failed: {exc!r}\n")

    A.append = append

    if os.environ.get("ROUTE_NO_PADMASK") != "1":
        G = m._SelectExpertsSinglePassGatherer
        orig_init = G.__init__
        orig_sel = G.on_select_experts

        def __init__(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            # the pass's real token count on the device, set before every recorded pass (also
            # before a CUDA graph replay, which reads it): rows at or past it are graph padding
            self._yz_n = torch.full((1,), 1 << 40, dtype=torch.int64, device=self._data.device)

        def on_select_experts(self, layer_idx, topk_ids):
            if layer_idx is None:
                # no layer to file the routes under (the stock code would count them into a flattened
                # [layers x experts] buffer); select_experts below sets the layer where it can
                _LOST[0] += 1
                return None
            n = getattr(self, "_yz_n", None)
            if n is None or topk_ids.dim() != 2 or not topk_ids.is_cuda or os.environ.get("ROUTE_TRITON_COUNT") == "1":
                return orig_sel(self, layer_idx, topk_ids)
            # count with torch, the stock recorder's own non-Triton path (ids outside [0, experts) are not
            # counted), plus the padding mask; the stock Triton histogram kernel's compile ran for more than
            # 10 minutes in Kimi-K3.1's monokernel verify-graph capture (896 experts)
            row = torch.arange(topk_ids.shape[0], device=topk_ids.device).unsqueeze(1)
            data = self._data[layer_idx]
            valid = (row < n) & (topk_ids >= 0) & (topk_ids < data.shape[0])
            ids = torch.where(valid, topk_ids, torch.zeros_like(topk_ids)).long().reshape(-1)
            data.scatter_add_(0, ids, valid.reshape(-1).to(data.dtype))

        G.__init__ = __init__
        G.on_select_experts = on_select_experts
    sys.stderr.write(f"[routing-capture] patched {_TARGET} in pid {os.getpid()}\n")


_LOST = [0]


def _patch_topk(m):
    """select_experts knows its layer (TopK's layer_id); the recorder takes the layer from
    with_current_layer, which a model forward sets around each decoder layer. Forwards that do not
    (a wide-backbone model in verify steps) leave it unset; set it here then."""
    orig = m.select_experts

    def select_experts(*args, **kwargs):
        lid = kwargs.get("layer_id")
        rec = None
        if lid is not None:
            try:
                from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder

                rec = get_global_expert_distribution_recorder()
                cur = getattr(rec, "_current_layer_idx", None)
                if cur is None or cur.value is not None:
                    rec = None
            except Exception:
                rec = None
        if rec is None:
            return orig(*args, **kwargs)
        with rec.with_current_layer(lid):
            return orig(*args, **kwargs)

    m.select_experts = select_experts
    sys.stderr.write(f"[routing-capture] select_experts sets the recorder layer in pid {os.getpid()}\n")


def _patch_kimi(m):
    def _cfg(config):
        from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation

        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_experts,
            num_groups=config.num_expert_group,
        )

    done = []
    lin = getattr(m, "KimiK3LinearForCausalLM", None)
    if lin is not None and not hasattr(lin, "get_model_config_for_expert_location"):
        lin.get_model_config_for_expert_location = staticmethod(_cfg)
        done.append(lin.__name__)
    for name in ("KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration"):
        cls = getattr(m, name, None)
        if cls is not None and not hasattr(cls, "get_model_config_for_expert_location"):
            cls.get_model_config_for_expert_location = staticmethod(
                lambda config: _cfg(getattr(config, "text_config", config))
            )
            done.append(name)
    sys.stderr.write(f"[routing-capture] kimi_k3 expert-location config added to {done} in pid {os.getpid()}\n")


_PATCHES = {_TARGET: _patch, _KIMI: _patch_kimi, "sglang.srt.layers.moe.topk": _patch_topk}


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _PATCHES:
            return None
        spec = None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(name, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            try:
                _PATCHES[name](module)
            except Exception as exc:
                sys.stderr.write(f"[routing-capture] patch of {name} failed: {exc!r}\n")

        loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
for _n, _f in _PATCHES.items():
    if _n in sys.modules:
        _f(sys.modules[_n])
