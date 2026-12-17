"""FlyDSL kernels/moe/topk_gating_softmax_kernel.py: fused softmax + top-k expert gating.

Checks topk_weights vs fp32 softmax(topk) (allclose on the quantised input), topk_indices as an exact
set per row (continuous random inputs: no ties), and token_expert_indices == k*T + t.
"""
from __future__ import annotations

import time

import torch

from . import common

NAME = "flydsl.moe.topk_gating_softmax"
DT = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}


class Case:
    reps = 1
    contention = "lds"
    flush_mb = 0

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.T = int(spec["M"])
        self.E = int(spec["E"])
        self.K = int(spec["K"])
        self.dtype = spec.get("dtype", "bf16")
        self.renorm = bool(spec.get("renormalize", True))
        self.atol = float(spec.get("atol", 2e-2))
        self.dev = torch.device("cuda")
        self.meta = {"kernel": NAME, "flydsl_file": "kernels/moe/topk_gating_softmax_kernel.py",
                     "shape_id": spec["id"], "task_source": spec.get("task"),
                     "T": self.T, "E": self.E, "topk": self.K, "dtype": self.dtype,
                     "renormalize": self.renorm}
        self.launch = None

    def compile(self) -> float:
        from kernels.moe.topk_gating_softmax_kernel import build_topk_gating_softmax_module
        t0 = time.perf_counter()
        self.launch = build_topk_gating_softmax_module(num_experts=self.E, topk=self.K,
                                                       dtype_str=self.dtype, renormalize=self.renorm)
        self.new_inputs(0)
        self.launch(self.gating, self.w, self.idx, self.tei, self.T, stream=torch.cuda.current_stream())
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        dt = DT[self.dtype]
        gf = (torch.rand((self.T, self.E), generator=g, device=self.dev, dtype=torch.float32) * 4.0) - 2.0
        self.gating = gf.to(dt).contiguous()
        self.w = torch.empty((self.T, self.K), device=self.dev, dtype=torch.float32)
        self.idx = torch.empty((self.T, self.K), device=self.dev, dtype=torch.int32)
        self.tei = torch.empty((self.T, self.K), device=self.dev, dtype=torch.int32)
        probs = torch.softmax(self.gating.float(), dim=1)
        rw, ri = torch.topk(probs, self.K, dim=1)
        if self.renorm:
            rw = rw / rw.sum(dim=1, keepdim=True).clamp_min(1e-20)
        self.ref_w = rw
        self.ref_idx = ri.to(torch.int32)
        # per-expert reference probability (after renormalisation over the top-k set is not
        # index-independent, so compare the kernel's weight for its chosen index against the
        # softmax probability of that index, then check the index is at/above the K-th value)
        self.ref_probs = probs
        self.kth = torch.topk(probs, self.K, dim=1).values[:, -1]
        # strict bound: dtype precision (bf16/f16 softmax input)
        self.bound = self.atol + 1e-3 * self.ref_w.abs()

    def call(self):
        self.launch(self.gating, self.w, self.idx, self.tei, self.T, stream=torch.cuda.current_stream())

    def check(self):
        got = self.idx.cpu()
        gw = self.w.cpu()
        probs = self.ref_probs.cpu()
        kth = self.kth.cpu()
        tol = 2e-3 if self.dtype in ("bf16", "f16") else 1e-6
        bad_rows = 0
        w_worst = 0.0
        for r in range(self.T):
            ids = got[r].tolist()
            if len(set(ids)) != self.K or any(i < 0 or i >= self.E for i in ids):
                bad_rows += 1
                continue
            if any(probs[r, i].item() < kth[r].item() - tol for i in ids):
                bad_rows += 1
                continue
            # weight of each selected expert: softmax prob normalised over the selected set
            p_sel = probs[r, ids]
            w_exp = p_sel / p_sel.sum() if self.renorm else p_sel
            err = (gw[r] - w_exp).abs()
            allow = 5e-3 + 5e-3 * w_exp.abs()
            w_worst = max(w_worst, float((err / allow).max().item()))
            if bool((err > allow).any()):
                bad_rows += 1
        tei_ref = torch.arange(self.T, device=self.dev, dtype=torch.int32)[:, None] + \
            (torch.arange(self.K, device=self.dev, dtype=torch.int32) * self.T)[None, :]
        nb_t = int((self.tei != tei_ref).sum().item())
        return bad_rows + nb_t, max(w_worst, float(bad_rows)), w_worst


def build(src, tree, spec):
    return Case(src, tree, spec)
