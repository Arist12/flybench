"""FlyDSL kernels/gemm/fp8_gemm_8wave.py (8-wave FP8 row-scale GEMM, 256x256x128 tile).

Runs the FlyDSL repository's own 8-wave FP8 GEMM at (M, N, K) production shapes from the flybench
task inventory (the rowwise-scale quantizer is built in, the production shape keys are used as-is).
K=7168 is the fully unrolled 8-wave case of FlyDSL#1617 (+11 VGPR spills under the v0.5.5 LLVM).
"""
from __future__ import annotations

import time

import torch

import flydsl.compiler as flyc

from . import common

NAME = "flydsl.gemm.fp8_8wave"


def pertoken_quant(x: torch.Tensor, dtype=torch.float8_e4m3fn):
    """Per-row fp8 e4m3 quantisation with one fp32 scale per row (amax / 448), as FlyDSL's test uses."""
    xf = x.float()
    amax = xf.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = amax / 448.0
    q = (xf / scale).clamp(-448.0, 448.0).to(dtype)
    return q.contiguous(), scale.squeeze(1).contiguous()


class Case:
    reps = 1
    contention = None
    flush_mb = 256

    def __init__(self, src: str, tree: str, spec: dict):
        self.M, self.N, self.K = int(spec["M"]), int(spec["N"]), int(spec["K"])
        self.spec = spec
        self.rtol = float(spec.get("rtol", 0.1))
        self.atol = float(spec.get("atol", 0.1))
        self.dev = torch.device("cuda")
        self.meta = {
            "kernel": NAME,
            "flydsl_file": "kernels/gemm/fp8_gemm_8wave.py",
            "entry": "compile_fp8_gemm_8w",
            "shape_id": spec["id"],
            "task_source": spec.get("task"),
            "M": self.M, "N": self.N, "K": self.K,
            "tile": "256x256x128 8-wave (waves_per_eu=2)",
            "tolerance": {"rtol": self.rtol, "atol": self.atol},
        }
        self.compiled = None
        self.launcher = None
        self._args = None
        self.ref = None
        self.bound = None

    # -- compile ---------------------------------------------------------------
    def compile(self) -> float:
        from kernels.gemm.fp8_gemm_8wave import compile_fp8_gemm_8w

        t0 = time.perf_counter()
        self.launcher = compile_fp8_gemm_8w(K=self.K, BLOCK_M=256, BLOCK_N=256, b_preshuffled=False)
        a, b, c, sa, sb = self._alloc()
        self.compiled = flyc.compile(self.launcher, *self._args_for(a, b, c, sa, sb))
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    # -- inputs ----------------------------------------------------------------
    def _alloc(self):
        g = torch.Generator(device=self.dev)
        g.manual_seed(0)
        a = torch.empty((self.M, self.K), dtype=torch.float8_e4m3fn, device=self.dev)
        b = torch.empty((self.N, self.K), dtype=torch.float8_e4m3fn, device=self.dev)
        c = torch.zeros((self.M, self.N), dtype=torch.bfloat16, device=self.dev)
        sa = torch.ones((self.M,), dtype=torch.float32, device=self.dev)
        sb = torch.ones((self.N,), dtype=torch.float32, device=self.dev)
        return a, b, c, sa, sb

    def _args_for(self, a, b, c, sa, sb):
        return (
            a.view(torch.int8).reshape(-1),
            b.view(torch.int8).reshape(-1),
            c.reshape(-1),
            sa.reshape(-1),
            sb.reshape(-1),
            self.M,
            self.N,
            torch.cuda.current_stream(),
        )

    def new_inputs(self, seed: int):
        gen = torch.Generator(device=self.dev).manual_seed(int(seed))
        af = torch.randn((self.M, self.K), generator=gen, device=self.dev, dtype=torch.float32)
        bf = torch.randn((self.N, self.K), generator=gen, device=self.dev, dtype=torch.float32)
        a, sa = pertoken_quant(af)
        b, sb = pertoken_quant(bf)
        quant = (a.float() * sa.view(-1, 1)) @ (b.float() * sb.view(-1, 1)).T
        c = torch.zeros((self.M, self.N), dtype=torch.bfloat16, device=self.dev)
        self.a, self.b, self.sa, self.sb, self.c = a, b, sa, sb, c
        self.ref = quant
        self.bound = self.rtol * quant.abs() + self.atol
        self._args = self._args_for(a, b, c, sa, sb)

    # -- call / check ----------------------------------------------------------
    def call(self):
        self.compiled(*self._args)

    def check(self):
        return common.whole_check(self.c, self.ref, self.bound)


def build(src: str, tree: str, spec: dict):
    return Case(src, tree, spec)
