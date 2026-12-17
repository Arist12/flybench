"""FlyDSL kernels/moe/moe_sorting_kernel.py: moe_sorting_flydsl (CK-compatible routing sort)."""
from __future__ import annotations

import time

import torch

from . import common

NAME = "flydsl.moe.moe_sorting"
UNIT = 128


class Case:
    reps = 5
    contention = "lds"
    flush_mb = 0

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.T = int(spec["M"])
        self.E = int(spec["E"])
        self.K = int(spec["K"])
        self.unit = int(spec.get("unit_size", UNIT))
        self.dev = torch.device("cuda")
        self.meta = {"kernel": NAME, "flydsl_file": "kernels/moe/moe_sorting_kernel.py",
                     "entry": "moe_sorting_flydsl", "shape_id": spec["id"], "task_source": spec.get("task"),
                     "T": self.T, "E": self.E, "topk": self.K, "unit_size": self.unit}

    def compile(self) -> float:
        t0 = time.perf_counter()
        self.new_inputs(0)
        self.call()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def _ref(self, topk_ids, topk_weights):
        T, topk = self.T, self.K
        E, unit = self.E, self.unit
        dev = self.dev
        max_pad = topk_ids.numel() + E * unit - topk
        max_blk = (max_pad + unit - 1) // unit
        sentinel = (topk << 24) | T
        s_ids = torch.full((max_pad,), sentinel, dtype=torch.int32, device=dev)
        s_w = torch.zeros((max_pad,), dtype=torch.float32, device=dev)
        s_e = torch.full((max_blk,), -1, dtype=torch.int32, device=dev)
        nv = torch.zeros(2, dtype=torch.int32, device=dev)
        cur = ec = 0
        for e in range(E):
            ti, tp = torch.where(topk_ids == e)
            n = ti.numel()
            if n == 0:
                continue
            nb = (n + unit - 1) // unit
            s_ids[cur:cur + n] = (tp << 24) | ti
            s_w[cur:cur + n] = topk_weights[ti, tp]
            cur += nb * unit
            s_e[ec:ec + nb] = e
            ec += nb
        nv[0], nv[1] = cur, T
        return s_ids, s_w, s_e, nv, max_pad, max_blk

    def new_inputs(self, seed: int):
        from kernels.moe.moe_sorting_kernel import moe_sorting_flydsl
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        T, E, topk, unit = self.T, self.E, self.K, self.unit
        # unique experts per token
        ids = torch.zeros(T, topk, dtype=torch.int32, device=self.dev)
        for t in range(T):
            ids[t] = torch.randperm(E, generator=g, device=self.dev)[:topk].to(torch.int32)
        w = torch.rand(T, topk, generator=g, device=self.dev, dtype=torch.float32)
        self.topk_ids, self.topk_weights = ids, w
        ref_ids, ref_w, ref_e, ref_nv, max_pad, max_blk = self._ref(ids, w)
        self.ref = (ref_ids, ref_w, ref_e, ref_nv)
        self.s_ids = torch.full((max_pad,), 0x7FFFFFFF, dtype=torch.int32, device=self.dev)
        self.s_w = torch.full((max_pad,), 7.0, dtype=torch.float32, device=self.dev)
        self.s_e = torch.full((max_blk,), 999, dtype=torch.int32, device=self.dev)
        self.nv = torch.full((2,), 999, dtype=torch.int32, device=self.dev)
        self.buf = torch.full((T, 4096), 3.0, dtype=torch.bfloat16, device=self.dev)
        self.fn = moe_sorting_flydsl

    def call(self):
        self.fn(self.topk_ids, self.topk_weights, self.s_ids, self.s_w, self.s_e, self.nv,
                self.buf, self.E, self.unit, None)

    def check(self):
        ref_ids, ref_w, ref_e, ref_nv = self.ref
        nb = 0
        if not torch.equal(self.nv, ref_nv):
            nb += 1
        n = int(ref_nv[0].item())
        sentinel = (self.K << 24) | self.T
        got_flat = self.s_ids[:n].cpu()
        exp_flat = ref_ids[:n].cpu()
        # per-block multiset equality of packed ids (order inside a block is not part of the contract;
        # entries beyond num_valid_ids[0] are uninitialised and not compared)
        got_blk = got_flat.view(-1, self.unit)
        exp_blk = exp_flat.view(-1, self.unit)
        bad_blocks = 0
        for b in range(got_blk.shape[0]):
            if sorted(got_blk[b].tolist()) != sorted(exp_blk[b].tolist()):
                bad_blocks += 1
        # expert ids over the valid blocks
        nblk = n // self.unit
        eid_bad = int((self.s_e[:nblk] != ref_e[:nblk]).sum().item())
        # weights: each GPU (packed_id, weight) pair must match the reference lookup
        ref_lut = {}
        for i in range(n):
            pid = int(exp_flat[i].item())
            if pid != sentinel:
                ref_lut[pid] = float(ref_w[i].item())
        w_bad = 0
        for i in range(n):
            pid = int(got_flat[i].item())
            if pid == sentinel:
                continue
            exp = ref_lut.get(pid)
            if exp is None or abs(float(self.s_w[i].item()) - exp) > 1e-5:
                w_bad += 1
        # moe_buf must be zeroed
        buf_bad = int((self.buf.view(torch.int32) != 0).sum().item())
        total = bad_blocks + eid_bad + w_bad + buf_bad + nb
        worst = float(max(bad_blocks, eid_bad, w_bad, buf_bad, nb))
        return total, worst, worst


def build(src, tree, spec):
    return Case(src, tree, spec)
