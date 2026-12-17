"""FlyDSL kernels/gemm/fp4_gemm_4wave.py: MXFP4 4-wave GEMM (A row-major fp4, B preshuffled, e8m0 scales).

Inputs are built with the kernel's own test helpers (tests/kernels/utils/gemm_common_utils.py):
per-1x32 fp4 quantisation of a random fp32 matrix, preshuffled weights and scales; the reference
dequantises both operands and multiplies in fp32 (the kernel's `_run_torch_w4`).
"""
from __future__ import annotations

import time

import torch

import flydsl.compiler as flyc

from . import common

NAME = "flydsl.gemm.fp4_4wave"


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
        self.meta = {"kernel": NAME, "flydsl_file": "kernels/gemm/fp4_gemm_4wave.py",
                     "entry": "compile_fp4_gemm_4w", "shape_id": spec["id"], "task_source": spec.get("task"),
                     "M": self.M, "N": self.N, "K": self.K,
                     "tolerance": {"rtol": self.rtol, "atol": self.atol}}
        self.compiled = None

    def compile(self) -> float:
        from kernels.gemm.fp4_gemm_4wave import compile_fp4_gemm_4w
        t0 = time.perf_counter()
        self.new_inputs(0)
        fn = compile_fp4_gemm_4w(K=self.K, MN=(self.M, self.N))
        args = self._args()
        self.compiled = flyc.compile(fn, *args)
        self.compiled(*args)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def _args(self):
        u8 = lambda t: t if t.dtype in (torch.uint8, torch.int8) else t.view(torch.uint8)
        return (u8(self.a_q).contiguous().view(-1), u8(self.b_shuf).contiguous().view(-1),
                self.c.contiguous().view(-1), u8(self.scale_a).contiguous().view(-1),
                u8(self.scale_b).contiguous().view(-1), self.M, self.N, torch.cuda.current_stream())

    def new_inputs(self, seed: int):
        from tests.kernels.utils import gemm_common_utils as G
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        M, N, K = self.M, self.N, self.K
        M_a = (M + 31) // 32 * 32
        N_a = (N + 31) // 32 * 32
        a_pad = torch.zeros(M_a, K, device=self.dev, dtype=torch.float32)
        b_pad = torch.zeros(N_a, K, device=self.dev, dtype=torch.float32)
        a_pad[:M] = torch.randn(M, K, generator=g, device=self.dev, dtype=torch.float32)
        b_pad[:N] = torch.randn(N, K, generator=g, device=self.dev, dtype=torch.float32)
        a_q, scale_a, _ = G.per_1x32_f4_quant(a_pad)
        b_q, scale_b, _ = G.per_1x32_f4_quant(b_pad)
        self.a_q = a_q[:M].contiguous()
        b_q = b_q[:N].contiguous()
        self.ref = self._ref(a_q[:M].contiguous(), b_q, scale_a, scale_b)
        self.b_shuf = G.shuffle_weight_w4(b_q, 16, False, False)
        self.scale_a = G.shuffle_scale_w4(scale_a, 1, False)
        self.scale_b = G.shuffle_scale_w4(scale_b, 1, False)
        self.c = torch.zeros((M, N), dtype=torch.bfloat16, device=self.dev)
        self.bound = self.atol + self.rtol * self.ref.abs()

    def _ref(self, a_q, b_q, sa, sb):
        from tests.kernels.utils import gemm_common_utils as G
        x = G.mxfp4_to_f32(a_q)
        w = G.mxfp4_to_f32(b_q)
        xs = G.e8m0_to_f32(sa[: a_q.shape[0]].repeat_interleave(32, dim=1))
        ws = G.e8m0_to_f32(sb[: b_q.shape[0]].repeat_interleave(32, dim=1))
        return torch.mm(x * xs, (w * ws).T).float()

    def call(self):
        self.compiled(*self._args())

    def check(self):
        return common.whole_check(self.c, self.ref, self.bound)


def build(src, tree, spec):
    return Case(src, tree, spec)
