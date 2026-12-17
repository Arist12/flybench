"""aiter main ops/flydsl/topk/topk_per_row.py: flydsl_radix_topk_one_block (prefill/decode top-k sampling)."""
from __future__ import annotations

import time

import torch

from . import common

NAME = "aiter_main.radix_topk_one_block"


class Case:
    reps = 1
    contention = "hbm"
    flush_mb = 0

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.R = int(spec["R"])
        self.W = int(spec["W"])
        self.K = int(spec["K"])
        self.decode = bool(spec.get("decode", False))
        self.dev = torch.device("cuda")
        self.meta = {"kernel": NAME, "flydsl_file": "aiter/ops/flydsl/topk/topk_per_row.py",
                     "entry": "flydsl_radix_topk_one_block", "shape_id": spec["id"],
                     "task_source": spec.get("task"), "R": self.R, "W": self.W, "K": self.K,
                     "decode": self.decode}

    def compile(self) -> float:
        from kernels.aiter.topk.topk_per_row import flydsl_radix_topk_one_block
        self.fn = flydsl_radix_topk_one_block
        t0 = time.perf_counter()
        self.new_inputs(0)
        self.call()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        R, W = self.R, self.W
        self.logits = torch.randn(R, W, generator=g, device=self.dev, dtype=torch.float32).contiguous()
        # window per row: [ks, ke)
        ks = torch.zeros(R, dtype=torch.int32, device=self.dev)
        ke = torch.full((R,), W, dtype=torch.int32, device=self.dev)
        self.ks, self.ke = ks, ke
        self.indices = torch.full((R, self.K), -1, dtype=torch.int32, device=self.dev)
        self.values = torch.full((R, self.K), float("-inf"), dtype=torch.float32, device=self.dev)
        # reference: top-k values per row (descending); selection is a set
        self.ref_vals, self.ref_idx = torch.topk(self.logits, self.K, dim=1)
        self.bound = 0.0

    def call(self):
        self.fn(self.logits, None if self.decode else self.ks, self.ke, self.indices,
                self.values if self.decode else None,
                self.R, self.logits.stride(0), 1, self.K, False, is_decode=self.decode,
                **({"next_n": 1} if self.decode else {}))

    def check(self):
        """The task-layer contract: a selection is a SET. Check (a) returned positions are unique and
        inside the row's window, (b) the multiset of logits at the returned positions equals the row's
        true top-k values (ties at the K boundary are legitimate), (c) in decode mode `values` equals
        the logits at the returned positions in the same order."""
        got_i = self.indices.cpu()
        got_v = self.values.cpu()
        lg = self.logits.cpu()
        bad_rows = 0
        worst = 0.0
        for r in range(self.R):
            gi = got_i[r].tolist()
            lo = int(self.ks[r].item()) if not self.decode else 0
            hi = int(self.ke[r].item())
            if len(set(gi)) != self.K or any(i < lo or i >= hi for i in gi):
                bad_rows += 1
                continue
            v_at = lg[r, torch.tensor(gi, dtype=torch.long)].sort(descending=True).values
            ref = self.ref_vals[r].cpu()
            err = (v_at - ref).abs().max().item()
            worst = max(worst, err)
            if err > 1e-5:
                bad_rows += 1
                continue
            if self.decode:
                e2 = (got_v[r].float() - lg[r, torch.tensor(gi, dtype=torch.long)]).abs().max().item()
                worst = max(worst, e2)
                if e2 > 1e-5:
                    bad_rows += 1
        return bad_rows, max(worst, float(bad_rows)), worst


def build(src, tree, spec):
    return Case(src, tree, spec)
