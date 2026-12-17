"""aiter main ops/flydsl/fp8_mqa_logits_kernels.py: flydsl_fp8_mqa_logits (Kimi-K3.1-Pro indexer)."""
from __future__ import annotations

import time

import torch

from . import common

NAME = "aiter_main.fp8_mqa_logits"
FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0


class Case:
    reps = 1
    contention = None
    flush_mb = 0

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.M = int(spec.get("M", 64))
        self.N = int(spec.get("N", 16384))
        self.H = 32 * int(spec.get("H32", 1))  # H32 packs 32 query heads per block
        self.D = int(spec.get("D", 128))
        self.T = int(spec.get("T", 16384))
        self.atol = float(spec.get("atol", 0.01))
        self.rtol = float(spec.get("rtol", 0.01))
        self.dev = torch.device("cuda")
        self.meta = {"kernel": NAME, "flydsl_file": "aiter/ops/flydsl/fp8_mqa_logits_kernels.py",
                     "entry": "flydsl_fp8_mqa_logits", "shape_id": spec["id"], "task_source": spec.get("task"),
                     "M": self.M, "N": self.N, "H32": self.H // 32, "num_heads": self.H, "D": self.D, "T": self.T}

    def compile(self) -> float:
        from kernels.aiter.fp8_mqa_logits_kernels import flydsl_fp8_mqa_logits
        self.fn = flydsl_fp8_mqa_logits
        t0 = time.perf_counter()
        self.new_inputs(0)
        self.call()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        M, N, H, D, T = self.M, self.N, self.H, self.D, self.T
        q = torch.randn(M, H, D, generator=g, device=self.dev).clamp(-FP8_MAX, FP8_MAX).to(FP8)
        k = torch.randn(N, D, generator=g, device=self.dev)
        scale = (k.abs().amax(dim=1).clamp(min=1e-4) / FP8_MAX).float()
        kv = (k / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
        w = torch.randn(M, H, generator=g, device=self.dev, dtype=torch.float32)
        pos = torch.arange(M, device=self.dev)
        # causal windows of length T over the key axis (production: T=16384); for M<T the
        # rows are the last M queries of a T-token chunk
        ke = (pos + 1 + max(0, T - M)).clamp(max=N).to(torch.int32)
        ks = (ke - T).clamp(min=0).to(torch.int32)
        self.q, self.kv, self.kv_scales, self.weights = q, kv, scale, w
        self.ks, self.ke = ks, ke
        self.ref = self._ref()
        self.bound = self.atol + self.rtol * self.ref.abs()

    def _ref(self):
        M, N, H = self.M, self.N, self.H
        k = self.kv.float() * self.kv_scales[:, None]
        out = torch.full((M, N), float("-inf"), dtype=torch.float32, device=self.dev)
        end = max(1, int(self.ke.max()))
        cols = torch.arange(end, device=self.dev)
        score = torch.einsum("mhd,nd->mhn", self.q.float(), k[:end]).relu_()
        block = torch.einsum("mhn,mh->mn", score, self.weights)
        out[:, :end] = block.masked_fill((cols[None, :] < self.ks[:, None]) | (cols[None, :] >= self.ke[:, None]),
                                         float("-inf"))
        return out

    def call(self):
        self.out = self.fn(self.q, self.kv, self.kv_scales, self.weights, self.ks, self.ke,
                           clean_logits=True, variant=None)

    def check(self):
        # -inf outside the windows in both; compare only the finite (in-window) entries
        fin = torch.isfinite(self.ref) & torch.isfinite(self.out)
        bad_inf = int((torch.isfinite(self.out) != torch.isfinite(self.ref)).sum().item())
        diff = (self.out[fin] - self.ref[fin]).abs()
        b = self.bound[fin]
        n_bad = int((diff > b).sum().item())
        worst = float((diff / b.clamp_min(1e-30)).max().item()) if diff.numel() else 0.0
        return n_bad + bad_inf, max(worst, float(bad_inf)), float(diff.max().item()) if diff.numel() else 0.0


def build(src, tree, spec):
    return Case(src, tree, spec)
