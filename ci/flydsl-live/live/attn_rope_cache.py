"""FlyDSL kernels/attention/fused_rope_cache_kernel.py: fused NeoX RoPE + paged KV cache write."""
from __future__ import annotations

import time

import torch

from . import common

NAME = "flydsl.attention.fused_rope_cache"
DT = {"bf16": torch.bfloat16, "f16": torch.float16}
BLOCK = 16
MAX_POS = 4096


class Case:
    reps = 5
    contention = "lds"
    flush_mb = 0

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.T = int(spec["M"])
        self.D = int(spec.get("D", 128))
        self.H = int(spec.get("H", 8))
        self.HKV = int(spec.get("HKV", 1))
        self.dtype = spec.get("dtype", "bf16")
        self.atol = float(spec.get("atol", 2e-2))
        self.rtol = float(spec.get("rtol", 0.01))
        self.dev = torch.device("cuda")
        self.meta = {"kernel": NAME, "flydsl_file": "kernels/attention/fused_rope_cache_kernel.py",
                     "entry": "build_fused_rope_cache_module", "shape_id": spec["id"],
                     "T": self.T, "D": self.D, "H": self.H, "HKV": self.HKV, "dtype": self.dtype}
        self.launch = None

    def compile(self) -> float:
        from kernels.attention.fused_rope_cache_kernel import build_fused_rope_cache_module
        t0 = time.perf_counter()
        self.launch = build_fused_rope_cache_module(
            head_dim=self.D, num_q_heads=self.H, num_kv_heads=self.HKV, block_size=BLOCK,
            is_neox=True, flash_layout=True, dtype_str=self.dtype, apply_scale=False,
            reuse_freqs_front_part=True, pos_dtype="i32")
        self.new_inputs(0)
        self.call()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        dt = DT[self.dtype]
        T, D, H, HKV = self.T, self.D, self.H, self.HKV
        nb = max(32, (T + BLOCK - 1) // BLOCK + 4)
        self.q = torch.randn(T, H, D, generator=g, device=self.dev, dtype=torch.float32).to(dt)
        self.k = torch.randn(T, HKV, D, generator=g, device=self.dev, dtype=torch.float32).to(dt)
        self.v = torch.randn(T, HKV, D, generator=g, device=self.dev, dtype=torch.float32).to(dt)
        self.cos = torch.randn(MAX_POS, D // 2, generator=g, device=self.dev, dtype=torch.float32).to(dt)
        self.sin = torch.randn(MAX_POS, D // 2, generator=g, device=self.dev, dtype=torch.float32).to(dt)
        self.pos = torch.randint(0, MAX_POS, (T,), generator=g, device=self.dev, dtype=torch.int32)
        self.slot = torch.arange(T, device=self.dev, dtype=torch.int32)
        self.kc = torch.zeros(nb, BLOCK, HKV, D, device=self.dev, dtype=dt)
        self.vc = torch.zeros(nb, BLOCK, HKV, D, device=self.dev, dtype=dt)
        self.q_out = torch.empty_like(self.q)
        self.k_out = torch.empty_like(self.k)
        self.ref = self._ref(self.kc.clone(), self.vc.clone())
        self.bound = self.atol + self.rtol * self.ref[0].abs()

    def _ref(self, kc, vc):
        dtype = self.q.dtype
        cos = self.cos[self.pos.long()].unsqueeze(1).to(dtype)
        sin = self.sin[self.pos.long()].unsqueeze(1).to(dtype)
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
        hd = self.D
        q1, q2 = self.q[..., : hd // 2], self.q[..., hd // 2:]
        k1, k2 = self.k[..., : hd // 2], self.k[..., hd // 2:]
        q_out = torch.cat([q1 * cos[..., : hd // 2] - q2 * sin[..., : hd // 2],
                           q2 * cos[..., hd // 2:] + q1 * sin[..., hd // 2:]], dim=-1)
        k_out = torch.cat([k1 * cos[..., : hd // 2] - k2 * sin[..., : hd // 2],
                           k2 * cos[..., hd // 2:] + k1 * sin[..., hd // 2:]], dim=-1)
        for i, s in enumerate(self.slot.cpu().tolist()):
            if s < 0:
                continue
            bi, bp = s // BLOCK, s % BLOCK
            kc[bi, bp] = k_out[i]
            vc[bi, bp] = self.v[i]
        return q_out, k_out, kc, vc

    def call(self):
        self.launch(self.q, self.k, self.v, self.pos, self.cos, self.sin, self.slot,
                    self.kc, self.vc, self.q_out, self.k_out, self.T,
                    torch.ones(1, dtype=torch.float32, device=self.dev),
                    torch.ones(1, dtype=torch.float32, device=self.dev),
                    stream=torch.cuda.current_stream())

    def check(self):
        q_ref, k_ref, kc_ref, vc_ref = self.ref
        nb = 0
        worst = 0.0
        ma = 0.0
        for got, ref in ((self.q_out, q_ref), (self.k_out, k_ref), (self.kc, kc_ref), (self.vc, vc_ref)):
            b = self.atol + self.rtol * ref.float().abs()
            n_, w_, m_ = common.whole_check(got, ref, b)
            nb += n_; worst = max(worst, w_); ma = max(ma, m_)
        return nb, worst, ma


def build(src, tree, spec):
    return Case(src, tree, spec)
