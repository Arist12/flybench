"""FlyDSL kernels/attention/swa_gfx950.py: sliding-window GQA attention (gfx950, D=128 H=32 HKV=16)."""
from __future__ import annotations

import math
import time

import torch

import flydsl.expr as fx

from . import common

NAME = "flydsl.attention.swa_gfx950"
D, H, H_KV = 128, 32, 16
GROUP = H // H_KV
DTYPE = torch.bfloat16


def _band_mask(n, left, right, dev):
    i = torch.arange(n, device=dev)[:, None]
    j = torch.arange(n, device=dev)[None, :]
    return (j >= i - left) & (j <= i + right)


class Case:
    reps = 5
    contention = "lds"
    flush_mb = 0

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.B = int(spec.get("B", 2))
        self.N = int(spec["N"])
        self.left = int(spec.get("left", 512))
        self.right = int(spec.get("right", 0))
        self.atol = float(spec.get("atol", 0.1))
        self.rtol = float(spec.get("rtol", 0.1))
        self.dev = torch.device("cuda")
        self.meta = {"kernel": NAME, "flydsl_file": "kernels/attention/swa_gfx950.py",
                     "entry": "build_gqa_attn", "shape_id": spec["id"], "task_source": spec.get("task"),
                     "B": self.B, "N": self.N, "left": self.left, "right": self.right,
                     "D": D, "H": H, "H_KV": H_KV}
        self.compiled = None

    def compile(self) -> float:
        from kernels.attention.swa_gfx950 import build_gqa_attn
        t0 = time.perf_counter()
        self.new_inputs(0)
        launch = build_gqa_attn(ATTN_B=self.B, ATTN_H=H, ATTN_H_KV=H_KV, ATTN_D=D,
                                sliding_window=(self.left, self.right))
        args = self._args()
        self.compiled = launch.compile(*args)
        self.compiled(*args)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def _args(self):
        st = fx.Stream(torch.cuda.current_stream())
        return (self.q.reshape(-1), self.k.reshape(-1), self.v.reshape(-1), self.out.reshape(-1),
                H * D, H_KV * D, H_KV * D, H * D, self.N, self.N, st)

    def new_inputs(self, seed: int):
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        self.q = torch.randn(self.B, self.N, H, D, generator=g, device=self.dev, dtype=DTYPE)
        self.k = torch.randn(self.B, self.N, H_KV, D, generator=g, device=self.dev, dtype=DTYPE)
        self.v = torch.randn(self.B, self.N, H_KV, D, generator=g, device=self.dev, dtype=DTYPE)
        self.out = torch.zeros(self.B, self.N, H, D, dtype=DTYPE, device=self.dev)
        self.ref = self._ref()
        self.bound = self.atol + self.rtol * self.ref.abs()

    def _ref(self):
        n = self.N
        qf = self.q.float().permute(0, 2, 1, 3)
        kf = self.k.float().permute(0, 2, 1, 3).repeat_interleave(GROUP, dim=1)
        vf = self.v.float().permute(0, 2, 1, 3).repeat_interleave(GROUP, dim=1)
        sc = torch.matmul(qf, kf.transpose(-1, -2)) * (1.0 / math.sqrt(D))
        keep = _band_mask(n, self.left, self.right, self.dev).view(1, 1, n, n)
        sc = sc.masked_fill(~keep, float("-inf"))
        p = torch.softmax(sc, dim=-1)
        return torch.matmul(p, vf).permute(0, 2, 1, 3).contiguous()

    def call(self):
        self.compiled(*self._args())

    def check(self):
        return common.whole_check(self.out, self.ref, self.bound)


def build(src, tree, spec):
    return Case(src, tree, spec)
