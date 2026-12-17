"""FlyDSL mxfp_moe stage1 -> stage2 (gemm1 -> fp4 re-quant -> gemm2) end-to-end strict check.

Exercises kernels/moe/mxfp_moe/gemm2.py + host.flydsl_mxfp4_gemm2 the way the fused a4w4 pipeline runs
them (the a4w4/a8w4 path FlyDSL's own tests xfail under a strict gate, tests/kernels/test_moe_gemm.py:854-876).
Shape: production MoE dimensions (Muse: E=64, model 4096, inter 512, topk 1; or MiniMax: E=128, K=6144, N=768, topk 4).
"""
from __future__ import annotations

import time

import torch

from . import common

NAME = "flydsl.moe.mxfp_moe_gemm2_e2e"


class Case:
    reps = 1
    contention = "lds"
    flush_mb = 0

    def __init__(self, src, tree, spec):
        self.spec = spec
        self.tokens = int(spec.get("T", 256))
        self.model = int(spec.get("D_HIDDEN", 4096))
        self.inter = int(spec.get("D_INTER", 512))
        self.experts = int(spec.get("NE", 64))
        self.topk = int(spec.get("TOPK", 1))
        self.BM = int(spec.get("BM", 128))
        self.a_dtype = spec.get("a_dtype", "fp4")
        self.stage = spec.get("stage", "e2e")
        self.atol = float(spec.get("atol", 0.02))
        self.rtol = float(spec.get("rtol", 0.02))
        self.contention = spec.get("contention", self.contention)
        self.dev = torch.device("cuda")
        self.meta = {"kernel": NAME, "flydsl_file": "kernels/moe/mxfp_moe/gemm2.py",
                     "entry": "kernels.moe.mxfp_moe.host.flydsl_mxfp4_gemm2",
                     "shape_id": spec["id"], "task_source": spec.get("task"),
                     "T": self.tokens, "NE": self.experts, "D_HIDDEN": self.model,
                     "D_INTER": self.inter, "TOPK": self.topk, "BM": self.BM, "a_dtype": self.a_dtype}

    def compile(self) -> float:
        from kernels.moe.mxfp_moe import host as H
        self.H = H
        t0 = time.perf_counter()
        self.new_inputs(0)
        self.call()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        from tests.kernels.test_moe_gemm import _per_1x32_fp4_quant, _per_1x32_mxfp8_quant
        from tests.utils import shuffle_weight
        from tests.kernels.utils import gemm_common_utils as gcu
        from tests.kernels.test_moe_gemm import build_routing_buffers
        from tests.kernels.test_ref import torch_moe_gemm1, torch_moe_gemm2
        dev = self.dev
        g = torch.Generator(device=dev).manual_seed(int(seed))
        T, H, I, E, K, BM = self.tokens, self.model, self.inter, self.experts, self.topk, self.BM
        s = 0.2
        x_fp32 = torch.randn((T, H), generator=g, device=dev, dtype=torch.float32) * s
        w1_fp32 = torch.randn((E, 2 * I, H), generator=g, device=dev, dtype=torch.float32) * s
        w2_fp32 = torch.randn((E, H, I), generator=g, device=dev, dtype=torch.float32) * (s / (I ** 0.5))
        score = torch.rand((T, E), generator=g, device=dev, dtype=torch.float32)
        vals, topk_ids = torch.topk(score, k=K, dim=1)
        topk_weights = torch.softmax(vals, dim=1).to(torch.float32)
        routing = build_routing_buffers(topk_ids=topk_ids, topk_weights=topk_weights, experts=E,
                                        model_dim=H, tile_m=BM, moe_sort_mode="torch")
        sorted_token_ids, sorted_weights, sorted_expert_ids, num_valid_ids, sorted_size, _ = routing
        sorted_token_ids = sorted_token_ids.to(dev); sorted_weights = sorted_weights.to(dev)
        sorted_expert_ids = sorted_expert_ids.to(dev); num_valid_ids = num_valid_ids.to(dev)

        if self.a_dtype == "fp8":
            x_q, x_scale = _per_1x32_mxfp8_quant(x_fp32)
        else:
            x_q, x_scale = _per_1x32_fp4_quant(x_fp32)
        w1_q, w1_scale = _per_1x32_fp4_quant(w1_fp32.reshape(E * 2 * I, H))
        w2_q, w2_scale = _per_1x32_fp4_quant(w2_fp32.reshape(E * H, I))

        cumsum = num_valid_ids.to(torch.int32).contiguous()
        m_indices = (sorted_token_ids & 0x00FFFFFF).to(torch.int32).contiguous()
        w1_shuf = shuffle_weight(w1_q.view(torch.float4_e2m1fn_x2)).view(torch.uint8).contiguous()
        w1_scale_1d = gcu.e8m0_shuffle(w1_scale.view(E * 2 * I, H // 32)).view(torch.uint8).contiguous()
        x_scale_sort = gcu.moe_mxfp4_sort(
            x_scale[:T].view(T, 1, -1), sorted_ids=sorted_token_ids, num_valid_ids=num_valid_ids,
            token_num=T, block_size=BM).view(torch.uint8).contiguous()
        scale_cols = I // 32
        padded_rows = (sorted_size + 255) // 256 * 256
        padded_cols = (scale_cols + 7) // 8 * 8
        aqout = torch.zeros(sorted_size, I // 2, dtype=torch.uint8, device=dev)
        ascaleout = torch.zeros(padded_rows * padded_cols, dtype=torch.uint8, device=dev)
        hidden = torch.zeros(T, H, dtype=torch.bfloat16, device=dev)
        w2_shuf = shuffle_weight(w2_q.view(torch.float4_e2m1fn_x2)).view(torch.uint8).contiguous()
        w2_scale_1d = gcu.e8m0_shuffle(w2_scale.view(E * H, I // 32)).view(torch.uint8).contiguous()
        self.args = dict(x_q=x_q.view(torch.uint8).contiguous() if x_q.dtype != torch.uint8 else x_q,
                         x_scale_sort=x_scale_sort, w1_shuf=w1_shuf, w1_scale_1d=w1_scale_1d,
                         sorted_expert_ids=sorted_expert_ids, cumsum=cumsum, m_indices=m_indices,
                         aqout=aqout, ascaleout=ascaleout, hidden=hidden,
                         w2_shuf=w2_shuf, w2_scale_1d=w2_scale_1d, sorted_token_ids=sorted_token_ids,
                         sorted_weights=sorted_weights, sorted_size=sorted_size)
        # reference
        ref1 = torch_moe_gemm1(x_q, w1_q, x_scale, w1_scale, topk_ids.long(), topk_weights,
                               inter_dim=I, doweight_stage1=False)
        a2_q, a2_scale = _per_1x32_fp4_quant(ref1.reshape(T * K, I))
        ref2 = torch_moe_gemm2(a2_q.view(T, K, -1), w2_q, a2_scale.view(T, K, -1), w2_scale,
                               topk_ids.long(), topk_weights, model_dim=H, doweight_stage2=True)
        self.ref2 = ref2
        self.ref1 = ref1  # [T, K, I] fp32
        self.bound = self.atol + self.rtol * ref2.abs()
        self.out = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)

    def call(self):
        a = self.args
        if self.stage == "stage1":
            T, H, I, E, K, BM = self.tokens, self.model, self.inter, self.experts, self.topk, self.BM
            self.H.flydsl_mxfp4_gemm1(
                a_quant=a["x_q"], a_scale_sorted_shuffled=a["x_scale_sort"], w1_u8=a["w1_shuf"],
                w1_scale_u8=a["w1_scale_1d"], sorted_expert_ids=a["sorted_expert_ids"],
                cumsum_tensor=a["cumsum"], m_indices=a["m_indices"], inter_sorted_quant=a["aqout"],
                inter_sorted_shuffled_scale=a["ascaleout"], hidden_states=a["hidden"], n_tokens=T, BM=BM,
                use_nt=(BM == 32), inline_quant=False, NE=E, D_HIDDEN=H, D_INTER=I, topk=K,
                a_dtype=self.a_dtype)
            return
        T, H, I, E, K, BM = self.tokens, self.model, self.inter, self.experts, self.topk, self.BM
        g1_use_nt = (BM == 32)
        self.H.flydsl_mxfp4_gemm1(
            a_quant=a["x_q"], a_scale_sorted_shuffled=a["x_scale_sort"], w1_u8=a["w1_shuf"],
            w1_scale_u8=a["w1_scale_1d"], sorted_expert_ids=a["sorted_expert_ids"],
            cumsum_tensor=a["cumsum"], m_indices=a["m_indices"], inter_sorted_quant=a["aqout"],
            inter_sorted_shuffled_scale=a["ascaleout"], hidden_states=a["hidden"], n_tokens=T, BM=BM,
            use_nt=g1_use_nt, inline_quant=False, NE=E, D_HIDDEN=H, D_INTER=I, topk=K,
            a_dtype=self.a_dtype)
        if BM == 128:
            flat = torch.zeros(a["sorted_size"] * H, dtype=torch.bfloat16, device=self.dev)
            self.H.flydsl_mxfp4_gemm2(
                inter_sorted_quant=a["aqout"], inter_sorted_shuffled_scale=a["ascaleout"],
                w2_u8=a["w2_shuf"], w2_scale_u8=a["w2_scale_1d"],
                sorted_expert_ids=a["sorted_expert_ids"], cumsum_tensor=a["cumsum"],
                sorted_token_ids=a["sorted_token_ids"], sorted_weights=a["sorted_weights"],
                flat_out=flat, M_logical=T, max_sorted=a["sorted_size"], BM=BM, use_nt=False,
                epilog="nonatomic", NE=E, D_HIDDEN=H, D_INTER=I, topk=K, stream=torch.cuda.current_stream())
            torch.cuda.synchronize()
            flat = flat.view(a["sorted_size"], H).float()
            tok = (a["sorted_token_ids"] & 0x00FFFFFF).long()
            valid = tok < T
            self.out.zero_()
            acc = torch.zeros(T, H, dtype=torch.float32, device=self.dev)
            acc.index_add_(0, tok[valid], flat[valid] * a["sorted_weights"][valid].unsqueeze(-1))
            self.out.copy_(acc.to(torch.bfloat16))
        else:
            self.out.zero_()
            self.H.flydsl_mxfp4_gemm2(
                inter_sorted_quant=a["aqout"], inter_sorted_shuffled_scale=a["ascaleout"],
                w2_u8=a["w2_shuf"], w2_scale_u8=a["w2_scale_1d"],
                sorted_expert_ids=a["sorted_expert_ids"], cumsum_tensor=a["cumsum"],
                sorted_token_ids=a["sorted_token_ids"], sorted_weights=a["sorted_weights"],
                flat_out=self.out.view(-1), M_logical=T, max_sorted=a["sorted_size"], BM=BM, use_nt=True,
                epilog="atomic", NE=E, D_HIDDEN=H, D_INTER=I, topk=K, stream=torch.cuda.current_stream())

    def check(self):
        if self.stage != "stage1":
            return common.whole_check(self.out, self.ref2, self.bound)
        # stage1 only: dequantise the kernel's fp4 intermediate + e8m0 scales and compare to ref1
        from tests.kernels.utils import gemm_common_utils as gcu
        a = self.args
        T, K, I = self.tokens, self.topk, self.inter
        packed = a["aqout"]
        codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).long()
        sc = gcu.e8m0_to_f32(a["ascaleout"].view(torch.uint8))  # flat
        # ascaleout layout: padded_rows (256-aligned) x padded_cols (8-aligned) shuffle of (row, col/32)
        # reconstruct via the inverse of e8m0_shuffle for the sorted rows
        sm = (a["sorted_size"] + 255) // 256 * 256
        sn = (I // 32 + 7) // 8 * 8
        buf = torch.zeros(sm * sn, dtype=torch.uint8, device=self.dev)
        buf[: a["ascaleout"].numel()] = a["ascaleout"].view(torch.uint8)
        un = buf.view(sm // 32, 2, 16, sn // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).contiguous().view(sm, sn)
        tok = (a["sorted_token_ids"] & 0x00FFFFFF).long()
        pos = (a["sorted_token_ids"] >> 24).long()
        n = a["sorted_size"]
        got = gcu.mxfp4_to_f32(packed[:n]) * un[:n, : I // 32].to(torch.float32).repeat_interleave(32, dim=1)
        valid = tok < T
        ref = self.ref1[tok[valid], pos[valid]]
        got = got[valid]
        bound = 0.2 * ref.abs() + 0.2
        return common.whole_check(got, ref, bound)


def build(src, tree, spec):
    return Case(src, tree, spec)
