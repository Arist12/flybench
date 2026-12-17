"""FlyDSL kernels/norm/layernorm_kernel.py: LayerNorm (and fused-add / quantized variants)."""
from __future__ import annotations

import time

import torch

import flydsl.compiler as flyc

from . import common

NAME = "flydsl.norm.layernorm"
DT = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}


class Case:
    reps = 5
    contention = "lds"
    flush_mb = 0

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.mode = spec.get("mode", "layernorm")
        self.M = int(spec["M"])
        self.N = int(spec["N"])
        self.dtype = spec.get("dtype", "bf16")
        self.eps = float(spec.get("eps", 1e-6))
        self.rtol = float(spec.get("rtol", 0.01))
        self.atol = float(spec.get("atol", 0.01))
        self.dev = torch.device("cuda")
        self.meta = {"kernel": NAME, "flydsl_file": "kernels/norm/layernorm_kernel.py", "shape_id": spec["id"],
                     "mode": self.mode, "M": self.M, "N": self.N, "dtype": self.dtype}
        self.compiled = None
        self.args = None
        self._alloc()

    def _alloc(self):
        dt = DT[self.dtype]
        self.x = torch.empty((self.M, self.N), dtype=dt, device=self.dev)
        self.gamma = torch.empty((self.N,), dtype=dt, device=self.dev)
        self.beta = torch.empty((self.N,), dtype=dt, device=self.dev)
        if self.mode == "fused_add":
            self.res = torch.empty((self.M, self.N), dtype=dt, device=self.dev)
            self.out = torch.empty((self.M, self.N), dtype=dt, device=self.dev)
            self.res_out = torch.empty((self.M, self.N), dtype=dt, device=self.dev)
        elif self.mode in ("dynamicquant", "smoothquant"):
            self.out = torch.empty((self.M, self.N), dtype=torch.int8, device=self.dev)
            self.yscale = torch.empty((self.M,), dtype=torch.float32, device=self.dev)
            if self.mode == "smoothquant":
                self.xscale = torch.empty((self.N,), dtype=dt, device=self.dev)
        else:
            self.out = torch.empty((self.M, self.N), dtype=dt, device=self.dev)

    def _module(self):
        import kernels.norm.layernorm_kernel as K
        st = torch.cuda.current_stream()
        if self.mode == "fused_add":
            fn = K.build_fused_add_layernorm_module(self.N, self.dtype, eps=self.eps)
            return fn, (self.x, self.res, self.gamma, self.beta, self.out, self.res_out, self.M, st)
        if self.mode == "dynamicquant":
            fn = K.build_layernorm_dynamicquant_module(self.N, self.dtype, eps=self.eps)
            return fn, (self.x, self.gamma, self.beta, self.out, self.yscale, self.M, st)
        if self.mode == "smoothquant":
            fn = K.build_layernorm_smoothquant_module(self.N, self.dtype, eps=self.eps)
            return fn, (self.x, self.gamma, self.beta, self.xscale, self.out, self.yscale, self.M, st)
        fn = K.build_layernorm_module(self.N, self.dtype, eps=self.eps)
        if self.spec.get("pointers", True):
            from flydsl.expr import typing as fxt
            ed = {"bf16": fxt.BFloat16, "f16": fxt.Float16, "f32": fxt.Float32}[self.dtype]
            ap = lambda t: flyc.from_c_void_p(ed, t.data_ptr())
            return fn, (ap(self.x), ap(self.gamma), ap(self.beta), ap(self.out), self.M, st)
        return fn, (self.x, self.gamma, self.beta, self.out, self.M, st)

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
        bf = torch.rand((self.N,), generator=g, device=self.dev, dtype=torch.float32)
        self.x.copy_(xf.to(dt)); self.gamma.copy_(gf.to(dt)); self.beta.copy_(bf.to(dt))
        x = self.x.float(); gam = self.gamma.float(); bet = self.beta.float()

        def ln(t):
            mean = t.mean(dim=1, keepdim=True)
            var = t.var(dim=1, keepdim=True, unbiased=False)
            return (t - mean) / torch.sqrt(var + self.eps) * gam + bet

        if self.mode == "fused_add":
            rf = torch.randn((self.M, self.N), generator=g, device=self.dev, dtype=torch.float32)
            self.res.copy_(rf.to(dt))
            added = x + self.res.float()
            self.ref_res = added
            ref = ln(added)
            self.ref = ref
            self.bound = self.atol + self.rtol * ref.abs()
        elif self.mode in ("dynamicquant", "smoothquant"):
            norm = ln(x)
            if self.mode == "smoothquant":
                xsf = torch.rand((self.N,), generator=g, device=self.dev, dtype=torch.float32) + 0.5
                self.xscale.copy_(xsf.to(dt))
                norm = norm * self.xscale.float()
            yscale = norm.abs().amax(dim=1) / 127.0
            yscale = torch.where(yscale == 0, torch.ones_like(yscale), yscale)
            q = torch.clamp(torch.trunc(norm / yscale.unsqueeze(1)), -127, 127)
            self.ref = q * yscale.unsqueeze(1)
            self.bound = self.atol + self.rtol * self.ref.abs()
        else:
            ref = ln(x)
            self.ref = ref
            self.bound = self.atol + self.rtol * ref.abs()
        _, self.args = self._module()

    def call(self):
        if self.spec.get("pointers", True):
            st = torch.cuda.current_stream()
            self.compiled(self.x.data_ptr(), self.gamma.data_ptr(), self.beta.data_ptr(), self.out.data_ptr(),
                          self.M, st)
        else:
            self.compiled(*self.args)

    def check(self):
        if self.mode == "fused_add":
            nb1, w1, m1 = common.whole_check(self.res_out, self.ref_res, self.atol + 0.01 * self.ref_res.abs())
            nb2, w2, m2 = common.whole_check(self.out, self.ref, self.bound)
            return nb1 + nb2, max(w1, w2), max(m1, m2)
        if self.mode in ("dynamicquant", "smoothquant"):
            got = self.out.float() * self.yscale.unsqueeze(1)
            return common.whole_check(got, self.ref, self.bound)
        return common.whole_check(self.out, self.ref, self.bound)


def build(src, tree, spec):
    return Case(src, tree, spec)
