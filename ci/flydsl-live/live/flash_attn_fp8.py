"""FlyDSL kernels/attention/flash_attn_fp8_gfx950.py via flash_attn_interface.flydsl_flash_attn_func.

Runs the gfx950 fp8 flash-attention entry (DUALWAVE_SWP, stagger schedule on) at a flybench production
attention geometry: the Muse Spark Open prefill chunk of gqa.bf16-fp8.prefill.muse-spark-open
(32 query heads / 4 KV heads / head_dim 64 / 16384 tokens, fp8 KV) on its full (non-sliding) layer.
Compares every output element with an fp32 attention of the dequantised fp8 inputs, on peaked rows
(75% of rows attend to one key, as the FlyDSL#1503 reproducer builds them, so a stale K/V row is visible).
"""
from __future__ import annotations

import math
import time

import torch

from . import common

NAME = "flydsl.attention.flash_attn_fp8"
FP8 = torch.float8_e4m3fn


class Case:
    reps = 10
    contention = "hbm"
    flush_mb = 768

    def __init__(self, src: str, tree: str, spec: dict):
        self.spec = spec
        self.B = int(spec["B"])
        self.S = int(spec["S"])
        self.SKV = int(spec["SKV"])
        self.H = int(spec["H"])
        self.HKV = int(spec.get("HKV", spec["H"]))
        self.D = int(spec["D"])
        self.causal = bool(spec.get("causal", False))
        self.descale = bool(spec.get("descale", True))
        self.rtol = float(spec.get("rtol", 0.1))
        self.atol = float(spec.get("atol", 0.1))
        self.contention = spec.get("contention", self.contention)
        self.reps = int(spec.get("reps", self.reps))
        self.flush_mb = int(spec.get("flush_mb", self.flush_mb))
        self.dev = torch.device("cuda")
        self.meta = {
            "kernel": NAME,
            "flydsl_file": "kernels/attention/flash_attn_fp8_gfx950.py",
            "entry": "kernels.attention.flash_attn_interface.flydsl_flash_attn_func",
            "shape_id": spec["id"],
            "task_source": spec.get("task"),
            "B": self.B, "S": self.S, "SKV": self.SKV, "H": self.H, "HKV": self.HKV,
            "D": self.D, "causal": self.causal, "descale": self.descale,
            "tolerance": {"rtol": self.rtol, "atol": self.atol},
        }
        self.fn = None
        self.q = self.k = self.v = None
        self.dq = self.dk = self.dv = None
        self.out = None
        self.ref = None
        self.bound = None

    # -- compile ---------------------------------------------------------------
    def compile(self) -> float:
        from kernels.attention.flash_attn_interface import flydsl_flash_attn_func

        self.fn = flydsl_flash_attn_func
        t0 = time.perf_counter()
        self.new_inputs(0)
        self.call()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    # -- inputs ----------------------------------------------------------------
    def _make_inputs(self, gen):
        B, S, SKV, H, HKV, D = self.B, self.S, self.SKV, self.H, self.HKV, self.D
        group = H // HKV
        k = torch.randn(B, SKV, HKV, D, generator=gen, device=self.dev).to(FP8)
        v = torch.randn(B, SKV, HKV, D, generator=gen, device=self.dev).to(FP8)
        target = torch.randint(0, SKV, (B, S, H), generator=gen, device=self.dev)
        bi = torch.arange(B, device=self.dev)[:, None, None]
        hi = torch.arange(H, device=self.dev)[None, None, :]
        kvh = hi // group
        peaked = torch.rand(B, S, H, generator=gen, device=self.dev) < 0.75
        kf = k.float()
        base = kf[bi, target, kvh]  # [B, S, H, D]
        q = torch.where(peaked[..., None], 1.5 * base,
                        0.5 * torch.randn(B, S, H, D, generator=gen, device=self.dev))
        if self.descale:
            d = [0.9 + 0.2 * float(x) for x in torch.rand(3, generator=gen, device=self.dev)]
        else:
            d = [1.0, 1.0, 1.0]
        return q.to(FP8), k, v, d

    def new_inputs(self, seed: int):
        gen = torch.Generator(device=self.dev).manual_seed(int(seed))
        q, k, v, d = self._make_inputs(gen)
        self.q, self.k, self.v = q, k, v
        self.dq = torch.tensor([d[0]], dtype=torch.float32, device=self.dev)
        self.dk = torch.tensor([d[1]], dtype=torch.float32, device=self.dev)
        self.dv = torch.tensor([d[2]], dtype=torch.float32, device=self.dev)
        self.out = torch.full((self.B, self.S, self.H, self.D), float("nan"), dtype=torch.bfloat16,
                              device=self.dev)
        self.ref = self._reference(q, k, v, d)
        self.bound = self.atol + self.rtol * self.ref.abs()

    def _reference(self, q, k, v, d):
        """fp32 attention of the dequantised fp8 values, chunked over query rows and heads."""
        B, S, SKV, H, HKV, D = self.B, self.S, self.SKV, self.H, self.HKV, self.D
        group = H // HKV
        scale = 1.0 / math.sqrt(D)
        out = torch.empty(B, S, H, D, dtype=torch.float32, device=self.dev)
        qf = q.float() * d[0]
        kf = k.float() * d[1]
        vf = v.float() * d[2]
        qchunk = min(S, 1024)
        for b in range(B):
            for h in range(H):
                kh = kf[b, :, h // group, :]  # [SKV, D]
                vh = vf[b, :, h // group, :]
                for q0 in range(0, S, qchunk):
                    q1 = min(S, q0 + qchunk)
                    # bf16 matmul with fp32 accumulation: 1e-2 relative accuracy, far inside the 0.1 bound
                    scores = (qf[b, q0:q1, h, :].to(torch.bfloat16) @ kh.to(torch.bfloat16).T).float() * scale
                    if self.causal:
                        # bottom-right aligned causal mask (the API's convention when Sq != Skv)
                        rows = torch.arange(q0, q1, device=self.dev)[:, None] + (SKV - S)
                        keys = torch.arange(SKV, device=self.dev)[None, :]
                        scores = scores.masked_fill(keys > rows, float("-inf"))
                    p = torch.softmax(scores, dim=-1)
                    out[b, q0:q1, h, :] = p.to(torch.bfloat16) @ vh.to(torch.bfloat16)
        return out

    # -- call / check ----------------------------------------------------------
    def call(self):
        self.fn(self.q, self.k, self.v, causal=self.causal, num_kv_heads=self.HKV, num_kv_splits=1,
                out=self.out, q_descale=self.dq, k_descale=self.dk, v_descale=self.dv)

    def check(self):
        return common.whole_check(self.out, self.ref, self.bound)


def build(src: str, tree: str, spec: dict):
    return Case(src, tree, spec)
