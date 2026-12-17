"""aiter main ops/flydsl/qsa_sparse_decode.py: Qwen3.8 QSA sparse decode attention."""
from __future__ import annotations

import math
import time

import torch

from . import common

NAME = "aiter_main.qsa_sparse_decode"
D = 256


class Case:
    reps = 5
    contention = "hbm"
    flush_mb = 0

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.rows = int(spec.get("M", 4))
        self.H = int(spec.get("H", 24))
        self.HKV = int(spec.get("HKV", 12))
        self.seq = int(spec.get("S", 4096))
        self.topk = int(spec.get("K", 2051))
        self.splits = int(spec.get("splits", 1))
        self.atol = float(spec.get("atol", 0.1))
        self.rtol = float(spec.get("rtol", 0.1))
        self.dev = torch.device("cuda")
        self.meta = {"kernel": NAME, "flydsl_file": "aiter/ops/flydsl/qsa_sparse_decode.py",
                     "entry": "flydsl_qsa_sparse_decode", "shape_id": spec["id"],
                     "rows": self.rows, "H": self.H, "HKV": self.HKV, "seq": self.seq,
                     "topk": self.topk, "splits": self.splits}

    def compile(self) -> float:
        from kernels.aiter.qsa_sparse_decode import flydsl_qsa_sparse_decode
        self.fn = flydsl_qsa_sparse_decode
        t0 = time.perf_counter()
        self.new_inputs(0)
        self.call()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        rows, H, HKV, seq, topk, D = self.rows, self.H, self.HKV, self.seq, self.topk, 256
        self.q = torch.randn(rows, H, D, generator=g, device=self.dev, dtype=torch.bfloat16)
        self.k = torch.randn(seq, HKV, D, generator=g, device=self.dev, dtype=torch.bfloat16)
        self.v = torch.randn(seq, HKV, D, generator=g, device=self.dev, dtype=torch.bfloat16)
        # one request per row, slot = position
        self.req_to_token = torch.arange(seq, dtype=torch.int32, device=self.dev)[None, :].repeat(rows, 1).contiguous()
        self.row_req = torch.arange(rows, dtype=torch.int32, device=self.dev)
        self.seq_lens = torch.full((rows,), seq, dtype=torch.int32, device=self.dev)
        # up to topk logical positions per row (some invalid -> filtered by seq_lens)
        idx = torch.randint(0, seq + 8, (rows, topk), generator=g, device=self.dev, dtype=torch.int32)
        self.indices = idx.contiguous()
        self.scale = 1.0 / math.sqrt(D)
        self.out = self.fn(self.q, self.k, self.v, self.req_to_token, self.row_req, self.indices,
                           self.seq_lens, self.scale, num_splits=self.splits)
        self.ref = self._ref()
        self.bound = self.atol + self.rtol * self.ref.abs()

    def _ref(self):
        G = self.H // self.HKV
        out = torch.zeros(self.rows, self.H, 256, dtype=torch.float32, device=self.dev)
        qf = self.q.float()
        kf = self.k.float()
        vf = self.v.float()
        for r in range(self.rows):
            sl = int(self.seq_lens[r].item())
            ix = self.indices[r]
            ix = ix[(ix >= 0) & (ix < sl)].long()
            if ix.numel() == 0:
                continue
            slots = self.req_to_token[self.row_req[r].long(), ix].long()
            kk = kf[slots]  # [n, HKV, D]
            vv = vf[slots]
            for h in range(self.H):
                kh = kk[:, h // G, :]
                vh = vv[:, h // G, :]
                s = (qf[r, h] @ kh.T) * self.scale
                p = torch.softmax(s, dim=-1)
                out[r, h] = p @ vh
        return out

    def call(self):
        self.fn(self.q, self.k, self.v, self.req_to_token, self.row_req, self.indices,
                self.seq_lens, self.scale, num_splits=self.splits, )

    def check(self):
        return common.whole_check(self.out, self.ref, self.bound)


def build(src, tree, spec):
    return Case(src, tree, spec)
