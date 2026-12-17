"""FlyDSL kernels/moe/mxfp_moe/gemm1.py stage-1 (fused gate+up GEMM + SiLU + fp4 re-quant) at BM=128.

Runs kernels.moe.mxfp_moe.host.flydsl_mxfp4_gemm1 (BM=128, fp4 activations/weights) at a flybench
MoE production shape from the task inventory. The check is the FlyDSL#1513 reproducer's: random fp4 codes
and power-of-two e8m0 scales make the float64/float32 reference of silu(gate)*up exact, and every fp4 code
and e8m0 scale of the output must match it within the kernel's own fp4 rounding.
"""
from __future__ import annotations

import time

import torch

from . import common

NAME = "flydsl.moe.mxfp_moe_gemm1"
BM = 128
FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
HALF_STEP = [0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 1.0, 1.0] * 2


def pack_nibbles(codes):
    c = codes.reshape(*codes.shape[:-1], codes.shape[-1] // 2, 2)
    return c[..., 0] | (c[..., 1] << 4)


def shuffle_weight(x):
    """The (16, 16) preshuffle the upstream tests apply to packed fp4 weight bytes."""
    x_ = x.view(-1, x.shape[-2] // 16, 16, x.shape[-1] // 32, 2, 16)
    return x_.permute(0, 1, 3, 4, 2, 5).contiguous().view(*x.shape)


def e8m0_shuffle(scale):
    m, n = scale.shape
    sp = torch.zeros(((m + 255) // 256 * 256, (n + 7) // 8 * 8), dtype=scale.dtype, device=scale.device)
    sp[:m, :n] = scale
    sm, sn = sp.shape
    return sp.view(sm // 32, 2, 16, sn // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).contiguous().view(sm, sn)


def e8m0_unshuffle(buf, sm, sn):
    return buf[: sm * sn].view(sm // 32, sn // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).reshape(sm, sn)


class Case:
    reps = 10
    contention = "lds"
    flush_mb = 0

    def __init__(self, src: str, tree: str, spec: dict):
        self.spec = spec
        self.H = int(spec["D_HIDDEN"])
        self.I = int(spec["D_INTER"])
        self.NE = int(spec["NE"])
        self.TOPK = int(spec["TOPK"])
        self.T = int(spec["T"])
        self.contention = spec.get("contention", self.contention)
        self.reps = int(spec.get("reps", self.reps))
        self.dev = torch.device("cuda")
        self.host = None
        self.meta = {
            "kernel": NAME,
            "flydsl_file": "kernels/moe/mxfp_moe/gemm1.py",
            "entry": "kernels.moe.mxfp_moe.host.flydsl_mxfp4_gemm1",
            "shape_id": spec["id"],
            "task_source": spec.get("task"),
            "D_HIDDEN": self.H, "D_INTER": self.I, "NE": self.NE, "TOPK": self.TOPK, "T": self.T,
            "BM": BM, "BN": 256, "BK": 256, "a_dtype": "fp4",
            "check": "exact fp4 code + e8m0 scale vs float32 silu(gate)*up reference",
        }
        self._alloc()

    def _alloc(self):
        H, I, NE, TOPK, T, dev = self.H, self.I, self.NE, self.TOPK, self.T, self.dev
        self.max_pad = T * TOPK + NE * BM - TOPK
        self.rows = (self.max_pad + BM - 1) // BM * BM
        self.sorted_ids = torch.empty(self.rows, dtype=torch.int32, device=dev)
        self.eids = torch.empty(self.rows // BM, dtype=torch.int32, device=dev)
        self.cumsum = torch.empty(2, dtype=torch.int32, device=dev)
        self.aq = torch.empty(T, H // 2, dtype=torch.uint8, device=dev)
        self.hidden = torch.zeros(16, dtype=torch.bfloat16, device=dev)
        self.sm, self.sn = (self.rows + 255) // 256 * 256, (I // 32 + 7) // 8 * 8
        self.out = torch.empty(self.rows, I // 2, dtype=torch.uint8, device=dev)
        self.out_scale = torch.empty(self.sm * self.sn, dtype=torch.uint8, device=dev)
        self.fp4 = torch.tensor(FP4, dtype=torch.float32, device=dev)
        self.half_step = torch.tensor(HALF_STEP, dtype=torch.float32, device=dev)

    # -- compile ---------------------------------------------------------------
    def compile(self) -> float:
        impl = self.spec.get("impl", "flydsl")
        if impl == "aiter_main":
            import kernels.aiter.mxfp4_gemm1_kernels as host
            self._aiter_main = True
        else:
            import kernels.moe.mxfp_moe.host as host
            self._aiter_main = False
        self.host = host
        t0 = time.perf_counter()
        self.new_inputs(0)
        self.call()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    # -- inputs ----------------------------------------------------------------
    def new_inputs(self, seed: int):
        gen = torch.Generator(device=self.dev).manual_seed(int(seed))
        T, H, I, NE, TOPK, dev = self.T, self.H, self.I, self.NE, self.TOPK, self.dev
        bm = BM
        _, topk_ids = torch.topk(torch.rand(T, NE, generator=gen, device=dev), TOPK, dim=1)
        self.sorted_ids.fill_((TOPK << 24) | T)
        self.eids.fill_(-1)
        row = blk = 0
        for e in range(NE):
            t_idx, s_idx = torch.where(topk_ids == e)
            n = int(t_idx.numel())
            self.sorted_ids[row:row + n] = (s_idx.to(torch.int32) << 24) | t_idx.to(torch.int32)
            nb = (n + bm - 1) // bm
            self.eids[blk:blk + nb] = e
            row, blk = row + nb * bm, blk + nb
        self.cumsum[0], self.cumsum[1] = row, T
        self.n_pad = row
        tok = (self.sorted_ids[:row] & 0xFFFFFF).long()
        self.valid = (tok < T).nonzero().flatten()
        self.m_idx = (self.sorted_ids & 0xFFFFFF).contiguous()
        codes = torch.randint(0, 16, (T, H), generator=gen, device=dev, dtype=torch.uint8)
        self.aq.copy_(pack_nibbles(codes))
        xs = torch.randint(124, 127, (T, H // 32), generator=gen, device=dev, dtype=torch.uint8)
        a32 = self.fp4[codes.long()] * torch.exp2(xs.float() - 127).repeat_interleave(32, dim=1)
        xs_sorted = torch.zeros((self.rows + 31) // 32 * 32, H // 32, dtype=torch.uint8, device=dev)
        xs_sorted[self.valid] = xs[tok[self.valid]]
        self.xs_sorted = e8m0_shuffle(xs_sorted).contiguous().view(-1)
        wcodes = torch.randint(0, 16, (NE * 2 * I, H), generator=gen, device=dev, dtype=torch.uint8)
        ws = torch.randint(121, 124, (NE * 2 * I, H // 32), generator=gen, device=dev, dtype=torch.uint8)
        self.w = shuffle_weight(pack_nibbles(wcodes)).contiguous().view(-1)
        self.ws = e8m0_shuffle(ws).contiguous().view(-1)
        rows_e = self.eids[: row // bm].long().repeat_interleave(bm)[self.valid]
        self.ref = torch.empty(self.valid.numel(), I, dtype=torch.float32, device=dev)
        for e in range(NE):
            sel = (rows_e == e).nonzero().flatten()
            if sel.numel():
                we = slice(e * 2 * I, (e + 1) * 2 * I)
                wd = self.fp4[wcodes[we].long()] * torch.exp2(ws[we].float() - 127).repeat_interleave(32, dim=1)
                acc = a32[tok[self.valid[sel]]] @ wd.T
                self.ref[sel] = acc[:, :I] * torch.sigmoid(acc[:, :I]) * acc[:, I:]

    # -- call / check ----------------------------------------------------------
    def call(self):
        self.out.fill_(0xEE)
        self.out_scale.fill_(0xFF)
        kw = dict(
            a_quant=self.aq, a_scale_sorted_shuffled=self.xs_sorted, w1_u8=self.w, w1_scale_u8=self.ws,
            sorted_expert_ids=self.eids, cumsum_tensor=self.cumsum, m_indices=self.m_idx,
            inter_sorted_quant=self.out, inter_sorted_shuffled_scale=self.out_scale, hidden_states=self.hidden,
            n_tokens=self.T, BM=BM, use_nt=False, inline_quant=False, NE=self.NE, D_HIDDEN=self.H,
            D_INTER=self.I, topk=self.TOPK)
        if getattr(self, "_aiter_main", False):
            kw.update(a_dtype="fp4", out_dtype="fp4", act="silu", BN=256, BK=256)
        self.host.flydsl_mxfp4_gemm1(**kw)

    def check(self):
        I, packed = self.I, self.out[self.valid]
        got_c = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).long()
        got_e = e8m0_unshuffle(self.out_scale, self.sm, self.sn)[self.valid][:, : I // 32].long()
        amax = self.ref.abs().view(-1, I // 32, 32).amax(-1)
        q = (amax.float() * torch.tensor(1.0 / 6.0)).view(torch.int32).long()
        e_ref = torch.clamp(((q + 0x7FFFFF) >> 23) & 0xFF, max=254)
        near_pow2 = ((q & 0x7FFFFF) < 32) | ((q & 0x7FFFFF) > 0x7FFFFF - 32)
        sc = torch.exp2(got_e.float() - 127).repeat_interleave(32, dim=1)
        err = (self.fp4[got_c] * sc - self.ref).abs()
        allow = self.half_step[got_c] * sc + 1e-4 * amax.repeat_interleave(32, dim=1)
        bad = ~(err <= allow) | ((got_e != e_ref) & ~near_pow2).repeat_interleave(32, dim=1)
        n_bad = int(bad.sum()) + int((self.out[self.n_pad:] != 0xEE).sum())
        worst = float((err / allow.clamp_min(1e-30)).max())
        return n_bad, worst, float(err.max())


def build(src: str, tree: str, spec: dict):
    return Case(src, tree, spec)
