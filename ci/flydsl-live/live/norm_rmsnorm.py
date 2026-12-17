"""FlyDSL kernels/norm/rmsnorm_kernel.py: RMSNorm (and fused-add / quantized variants).

Modes: rmsnorm (build_rmsnorm_module), fused_add (build_fused_add_rmsnorm_module),
dynamicquant / smoothquant (build_*_quant_module, int8 output + per-row fp32 scale).
Shapes are flybench production rows (rmsnorm.bf16.kimi-k3.1-pro N=3584, deepseek-v4.1-flash
N=5120, add-rmsnorm.bf16.kimi-k3.1-pro N=7168; rmsnorm-fp8group N=4096).
"""
from __future__ import annotations

import time

import torch

import flydsl.compiler as flyc

from . import common

NAME = "flydsl.norm.rmsnorm"
DT = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}


class Case:
    reps = 5
    contention = "lds"
    flush_mb = 0

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.mode = spec.get("mode", "rmsnorm")
        self.M = int(spec["M"])
        self.N = int(spec["N"])
        self.dtype = spec.get("dtype", "bf16")
        self.eps = float(spec.get("eps", 1e-6))
        self.rtol = float(spec.get("rtol", 0.01))
        self.atol = float(spec.get("atol", 0.01))
        self.dev = torch.device("cuda")
        self.meta = {"kernel": NAME, "flydsl_file": "kernels/norm/rmsnorm_kernel.py", "shape_id": spec["id"],
                     "task_source": spec.get("task"), "mode": self.mode, "M": self.M, "N": self.N,
                     "dtype": self.dtype, "eps": self.eps}
        self.compiled = None
        self.args = None
        self.ref = None
        self.bound = None
        self._alloc()

    def _alloc(self):
        dev, dt = self.dev, DT[self.dtype]
        self.x = torch.empty((self.M, self.N), dtype=dt, device=dev)
        self.gamma = torch.empty((self.N,), dtype=dt, device=dev)
        if self.mode in ("fused_add",):
            self.res = torch.empty((self.M, self.N), dtype=dt, device=dev)
            self.out = torch.empty((self.M, self.N), dtype=dt, device=dev)
            self.res_out = torch.empty((self.M, self.N), dtype=dt, device=dev)
        elif self.mode in ("dynamicquant", "smoothquant"):
            self.out = torch.empty((self.M, self.N), dtype=torch.int8, device=dev)
            self.yscale = torch.empty((self.M,), dtype=torch.float32, device=dev)
            if self.mode == "smoothquant":
                self.xscale = torch.empty((self.N,), dtype=dt, device=dev)
        else:
            self.out = torch.empty((self.M, self.N), dtype=dt, device=dev)

    def _module(self):
        import kernels.norm.rmsnorm_kernel as K
        wrap = self.spec.get("wrap", True)
        m = self.mode
        if m == "fused_add":
            fn = K.build_fused_add_rmsnorm_module(self.N, self.dtype, eps=self.eps)
            return fn, (self.x, self.res, self.gamma, self.out, self.res_out, self.M, torch.cuda.current_stream())
        if m == "dynamicquant":
            fn = K.build_rmsnorm_dynamicquant_module(self.N, self.dtype, eps=self.eps)
            return fn, (self.x, self.gamma, self.out, self.yscale, self.M, torch.cuda.current_stream())
        if m == "smoothquant":
            fn = K.build_rmsnorm_smoothquant_module(self.N, self.dtype, eps=self.eps)
            return fn, (self.x, self.gamma, self.xscale, self.out, self.yscale, self.M, torch.cuda.current_stream())
        fn = K.build_rmsnorm_module(self.N, self.dtype, weight_dtype_str=self.dtype)
        return fn, (self.x, self.gamma, self.out, self.M, torch.cuda.current_stream())

    def compile(self) -> float:
        t0 = time.perf_counter()
        self.new_inputs(0)
        fn, args = self._module()
        self.compiled = flyc.compile(fn, *args)
        self.compiled(*args)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        dt = DT[self.dtype]
        xf = torch.randn((self.M, self.N), generator=g, device=self.dev, dtype=torch.float32)
        gf = torch.rand((self.N,), generator=g, device=self.dev, dtype=torch.float32)
        self.x.copy_(xf.to(dt))
        self.gamma.copy_(gf.to(dt))
        x = self.x.float()
        gam = self.gamma.float()
        if self.mode == "fused_add":
            rf = torch.randn((self.M, self.N), generator=g, device=self.dev, dtype=torch.float32)
            self.res.copy_(rf.to(dt))
            added = x + self.res.float()
            self.ref_res = added
            ref = (added / torch.sqrt((added * added).mean(dim=1, keepdim=True) + self.eps)) * gam
            self.ref = ref
            self.bound = self.atol + self.rtol * ref.abs()
        elif self.mode in ("dynamicquant", "smoothquant"):
            norm = (x / torch.sqrt((x * x).mean(dim=1, keepdim=True) + self.eps)) * gam
            if self.mode == "smoothquant":
                xsf = (torch.rand((self.N,), generator=g, device=self.dev, dtype=torch.float32) + 0.5)
                self.xscale.copy_(xsf.to(dt))
                norm = norm * self.xscale.float()
            yscale = norm.abs().amax(dim=1) / 127.0
            yscale = torch.where(yscale == 0, torch.ones_like(yscale), yscale)
            q = torch.clamp(torch.trunc(norm / yscale.unsqueeze(1)), -127, 127)
            self.ref_q = q
            self.ref_scale = yscale
        else:
            ref = (x / torch.sqrt((x * x).mean(dim=1, keepdim=True) + self.eps)) * gam
            self.ref = ref
            self.bound = self.atol + self.rtol * ref.abs()
        _, self.args = self._module()

    def call(self):
        self.compiled(*self.args)

    def check(self):
        if self.mode == "fused_add":
            nb1, w1, m1 = common.whole_check(self.res_out, self.ref_res, self.atol + 0.01 * self.ref_res.abs())
            nb2, w2, m2 = common.whole_check(self.out, self.ref, self.bound)
            return nb1 + nb2, max(w1, w2), max(m1, m2)
        if self.mode in ("dynamicquant", "smoothquant"):
            qerr = (self.out.to(torch.int16) - self.ref_q.to(torch.int16)).abs()
            scerr = (self.yscale - self.ref_scale).abs()
            nb = int((qerr > 1).sum().item()) + int((scerr >= 1e-3).sum().item())
            return nb, float(qerr.max().item()), float(scerr.max().item())
        return common.whole_check(self.out, self.ref, self.bound)


def build(src, tree, spec):
    return Case(src, tree, spec)
