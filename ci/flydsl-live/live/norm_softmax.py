"""FlyDSL kernels/norm/softmax_kernel.py: row softmax."""
from __future__ import annotations

import time

import torch

import flydsl.compiler as flyc

from . import common

NAME = "flydsl.norm.softmax"
DT = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}


class Case:
    reps = 5
    contention = "lds"
    flush_mb = 0

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.M = int(spec["M"])
        self.N = int(spec["N"])
        self.dtype = spec.get("dtype", "bf16")
        self.atol = float(spec.get("atol", 0.01))
        self.rtol = float(spec.get("rtol", 0.01))
        self.dev = torch.device("cuda")
        self.meta = {"kernel": NAME, "flydsl_file": "kernels/norm/softmax_kernel.py", "shape_id": spec["id"],
                     "M": self.M, "N": self.N, "dtype": self.dtype}
        self.compiled = None
        self.args = None

    def compile(self) -> float:
        from kernels.norm.softmax_kernel import build_softmax_module
        t0 = time.perf_counter()
        self.new_inputs(0)
        fn = build_softmax_module(self.M, self.N, self.dtype)
        self.args = (self.x, self.out, self.M, torch.cuda.current_stream())
        self.compiled = flyc.compile(fn, *self.args)
        self.compiled(*self.args)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        dt = DT[self.dtype]
        xf = (torch.rand((self.M, self.N), generator=g, device=self.dev, dtype=torch.float32) * 4.0) - 2.0
        self.x = xf.to(dt).contiguous()
        self.out = torch.empty((self.M, self.N), dtype=dt, device=self.dev)
        self.ref = torch.softmax(self.x.float(), dim=1)
        self.bound = self.atol + self.rtol * self.ref.abs()
        self.args = (self.x, self.out, self.M, torch.cuda.current_stream())

    def call(self):
        self.compiled(*self.args)

    def check(self):
        return common.whole_check(self.out, self.ref, self.bound)


def build(src, tree, spec):
    return Case(src, tree, spec)
