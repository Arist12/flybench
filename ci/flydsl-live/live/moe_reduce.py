"""FlyDSL kernels/moe/moe_gemm_2stage/moe_reduce.py: MoE top-k reduction (sum over topk)."""
from __future__ import annotations

import time

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx

from . import common

NAME = "flydsl.moe.moe_reduce"
DT = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}


def _ptr(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


class Case:
    reps = 5
    contention = "lds"
    flush_mb = 0

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.M = int(spec["M"])
        self.N = int(spec["N"])
        self.K = int(spec["K"])
        self.dtype = spec.get("dtype", "bf16")
        self.atol = float(spec.get("atol", 0.01))
        self.rtol = float(spec.get("rtol", 0.01))
        self.dev = torch.device("cuda")
        self.meta = {"kernel": NAME, "flydsl_file": "kernels/moe/moe_gemm_2stage/moe_reduce.py",
                     "entry": "compile_moe_reduction", "shape_id": spec["id"], "task_source": spec.get("task"),
                     "M": self.M, "N": self.N, "K": self.K, "dtype": self.dtype}

    def compile(self) -> float:
        from kernels.common.tensor_shim import _run_compiled
        from kernels.moe.moe_gemm_2stage import compile_moe_reduction
        t0 = time.perf_counter()
        self.exe = compile_moe_reduction(topk=self.K, model_dim=self.N, dtype_str=self.dtype,
                                         use_mask=False, num_experts=0)
        self.new_inputs(0)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        dt = DT[self.dtype]
        xf = torch.randn((self.M, self.K, self.N), generator=g, device=self.dev, dtype=torch.float32)
        self.x = xf.to(dt).contiguous()
        self.y = torch.empty((self.M, self.N), dtype=dt, device=self.dev)
        self.ref = self.x.float().sum(dim=1)
        # kernel accumulates in fp32 and rounds once to the output dtype: allow 2 output ulps
        rtol = {"bf16": 0.016, "f16": 0.002, "f32": 1e-5}[self.dtype]
        self.bound = self.atol + rtol * self.ref.abs()
        self.em = torch.empty(0, device=self.dev, dtype=torch.int32)
        self.ti = torch.empty(0, device=self.dev, dtype=torch.int32)

    def call(self):
        from kernels.common.tensor_shim import _run_compiled
        _run_compiled(self.exe, _ptr(self.x), _ptr(self.y), _ptr(self.em), _ptr(self.ti),
                      self.M, torch.cuda.current_stream())

    def check(self):
        return common.whole_check(self.y, self.ref, self.bound)


def build(src, tree, spec):
    return Case(src, tree, spec)
