"""aiter main ops/flydsl/gemm_a8w8_bpreshuffle_8wave.py: 8-wave a8w8 ptpc GEMM (B preshuffled 16x16)."""
from __future__ import annotations

import time

import torch

from . import common

NAME = "aiter_main.gemm_a8w8_bpreshuffle_8wave"
FP8 = torch.float8_e4m3fn


def pertoken_quant(x):
    xf = x.float()
    amax = xf.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = amax / 448.0
    q = (xf / scale).clamp(-448.0, 448.0).to(FP8).contiguous()
    return q, scale.squeeze(1).contiguous()


class Case:
    reps = 1
    contention = None
    flush_mb = 256

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.M, self.N, self.K = int(spec["M"]), int(spec["N"]), int(spec["K"])
        self.rtol = float(spec.get("rtol", 0.1))
        self.atol = float(spec.get("atol", 0.1))
        self.dev = torch.device("cuda")
        self.kname = spec.get("kernel_name", "flydsl_bpreshuffle_8w_256x256x128_F8_F8_B16_2x1")
        self.meta = {"kernel": NAME, "flydsl_file": "aiter/ops/flydsl/gemm_a8w8_bpreshuffle_8wave.py",
                     "entry": "run_gemm_a8w8_bpreshuffle_8wave", "shape_id": spec["id"],
                     "task_source": spec.get("task"), "M": self.M, "N": self.N, "K": self.K,
                     "kernel_name": self.kname}

    def compile(self) -> float:
        from kernels.aiter.gemm_a8w8_bpreshuffle_8wave import run_gemm_a8w8_bpreshuffle_8wave
        self.fn = run_gemm_a8w8_bpreshuffle_8wave
        t0 = time.perf_counter()
        self.new_inputs(0)
        self.call()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        from tests.kernels.utils.gemm_common_utils import preshuffle_b_16x16
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        a = torch.randn(self.M, self.K, generator=g, device=self.dev, dtype=torch.float32)
        b = torch.randn(self.N, self.K, generator=g, device=self.dev, dtype=torch.float32)
        self.xq, self.xs = pertoken_quant(a)
        bq, self.ws = pertoken_quant(b)
        self.wq = preshuffle_b_16x16(bq.view(torch.uint8), self.N, self.K).view(FP8).contiguous()
        self.out = torch.zeros((self.M, self.N), dtype=torch.bfloat16, device=self.dev)
        self.ref = (self.xq.float() * self.xs.view(-1, 1)) @ (bq.float() * self.ws.view(-1, 1)).T
        self.bound = self.atol + self.rtol * self.ref.abs()

    def call(self):
        self.fn(self.xq, self.wq, self.xs, self.ws, self.out, self.kname)

    def check(self):
        return common.whole_check(self.out, self.ref, self.bound)


def build(src, tree, spec):
    return Case(src, tree, spec)
