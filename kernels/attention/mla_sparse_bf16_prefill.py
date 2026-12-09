# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Sparse MLA prefill over per-row (CSR) top-k KV indices: bf16 query and bf16 latent cache, bf16 output, per-head
attention sink.

Adapted for this benchmark from `kernels/attention/mla_sparse_prefill.py` (the fp8 e4m3fn cache starter written for
flybench) so that it computes exactly Hy4-flash's op: one shared latent KV head of 512 dims that are also the value,
plus 64 rope dims; each query row attends only the cache rows its indexer picked, and one virtual key per head with
logit `sink[h]` and value 0:

* ``q``       [T, H, 576] bf16, a row's heads contiguous
* ``kv``      [S, 576] bf16 cache rows (``[S, 1, 576]`` / ``[S, 1, 1, 576]`` views accepted)
* ``indptr``  [T + 1] int32: row t's entries are indices[indptr[t] : indptr[t + 1]] (CSR, no -1 sentinels)
* ``indices`` [nnz] int32: global cache row ids
* ``sink``    [H] f32: one more key per head with logit ``sink[h]`` and value 0
* ``output``  [T, H, 512] bf16: ``softmax([scale * q k^T] ++ [sink]) k[:, :512]`` over row t's listed keys

The bench's starting kernel (clear and correct at every shape, not tuned): a split pass in which each wave owns a
contiguous run of a row's keys, scores 64 keys at a time with one key per lane (q in LDS as f32, FMA, no MFMA), keeps
an online softmax per head, and accumulates P.V with one 8-dim slice of the value per lane; then a reduce pass merges
the waves' partial outputs and the sink by their log2-sum-exp. The FMA math, the per-wave partials in global memory
and the uncoalesced key reads are the obvious first things to make faster.
"""

import functools
import math

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.protocol import dsl_size_of
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from kernels.common import buffer_ops
from kernels.common.mem_ops import global_load
from kernels.common.tensor_shim import _run_compiled

__all__ = ["mla_sparse_bf16_prefill", "QK_DIM", "V_DIM", "compile_mla_sparse_bf16_prefill"]

QK_DIM = 576
V_DIM = 512
WAVE = 64
NWAVE = 4
THREADS = NWAVE * WAVE
TILE = 64  # keys per wave per step: one per lane
LOG2E = 1.4426950408889634
NEG = -1.0e30
#: Bytes of partial output the split pass may write (the split count shrinks to fit).
PARTIAL_BUDGET = 64 << 20


def _bf16x8_to_f32(raw):
    """A vector of four i32 words (8 bf16, little-endian) -> 8 f32, in element order."""
    vals = fx.Vector(raw).bitcast(fx.BFloat16).to(fx.Float32)
    return [vals[e] for e in range_constexpr(8)]


@functools.lru_cache(maxsize=None)
def _build_split(heads: int, hb: int, nsplit: int):
    """The split pass for `heads` query heads, `hb` of them per block, `nsplit` blocks per (row, head group)."""
    hg_count = heads // hb
    q_units = hb * (QK_DIM // 8)  # 8-element (16-byte) query units a block loads
    qk_units = QK_DIM // 8         # 8-element (16-byte) key loads per row
    q_iters = -(-q_units // THREADS)
    q_lds_floats = q_iters * THREADS * 8
    p_floats = NWAVE * TILE * hb
    slot_ints = NWAVE * TILE
    total_words = q_lds_floats + p_floats + slot_ints
    p_off = q_lds_floats * 4
    slot_off = p_off + p_floats * 4
    parts = nsplit * NWAVE

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Int32, total_words, 16]

    @flyc.kernel(known_block_size=(THREADS, 1, 1))
    def mla_sparse_bf16_prefill_split_kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        Indptr: fx.Tensor,
        Indices: fx.Tensor,
        PartO: fx.Tensor,
        PartL: fx.Tensor,
        rows: fx.Int32,
        kv_stride: fx.Int32,
        scale_log2: fx.Float32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wave = tid // WAVE
        lane = tid - wave * WAVE
        row = fx.Int32(gpu.block_id("x"))
        z = fx.Int32(gpu.block_id("z"))
        split = z // hg_count
        hg = z - split * hg_count

        idx_rsrc = buffer_ops.create_buffer_resource(Indices, max_size=True)
        indptr_rsrc = buffer_ops.create_buffer_resource(Indptr, max_size=False,
                                                        num_records_bytes=fx.Index(rows + 1) * 4)
        q_rsrc = buffer_ops.create_buffer_resource(Q, max_size=True)
        po_rsrc = buffer_ops.create_buffer_resource(PartO, max_size=True)
        pl_rsrc = buffer_ops.create_buffer_resource(PartL, max_size=True)
        kv_ptr = buffer_ops.create_llvm_ptr(buffer_ops.extract_base_index(KV), address_space=1)
        kv0 = fx.Int32(buffer_ops.buffer_load(indptr_rsrc, row, vec_width=1, dtype=fx.Int32))
        seen = fx.Int32(buffer_ops.buffer_load(indptr_rsrc, row + 1, vec_width=1, dtype=fx.Int32)) - kv0

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_base = fx.recast_iter(fx.Uint8, lds.buf.ptr)

        def _lds_ptr(byte_off, elem_ty):
            p = fx.add_offset(lds_base, fx.make_int_tuple(byte_off))
            ptr_ty = fx.PointerType.get(elem_ty.ir_type, fx.AddressSpace.Shared, dsl_size_of(elem_ty))
            return fx.recast_iter(ptr_ty, p)

        def _lds_load(byte_off, elem_ty, n):
            return fx.ptr_load(_lds_ptr(byte_off, elem_ty), result_type=fx.Vector.make_type(n, elem_ty))

        def _lds_store(byte_off, elem_ty, vec):
            fx.ptr_store(vec, _lds_ptr(byte_off, elem_ty))

        # ---- stage this block's heads of the query row as f32, pre-scaled by scale * log2(e) ----
        q_row_base = (row * heads + hg * hb) * QK_DIM  # elements
        for it in range_constexpr(q_iters):
            unit = tid + it * THREADS
            ok = unit < q_units
            safe = ok.select(unit, fx.Int32(0))
            h = safe // (QK_DIM // 8)
            c = safe - h * (QK_DIM // 8)
            vals = _bf16x8_to_f32(buffer_ops.buffer_load(q_rsrc, (q_row_base + h * QK_DIM + c * 8) // 2,
                                                         vec_width=4, dtype=fx.Int32))
            scaled = [ok.select(v * scale_log2, fx.Float32(0.0)) for v in vals]
            _lds_store(unit * 32, fx.Float32, fx.Vector.from_elements(scaled[0:4], fx.Float32))
            _lds_store(unit * 32 + 16, fx.Float32, fx.Vector.from_elements(scaled[4:8], fx.Float32))
        gpu.barrier()

        # ---- this wave's run of keys ----
        part = split * NWAVE + wave
        tiles = (seen + (TILE - 1)) // TILE
        per_part = (tiles + (parts - 1)) // parts
        t_begin = part * per_part
        t_end = t_begin + per_part
        t_end = (t_end > tiles).select(tiles, t_end)
        t_begin = (t_begin > t_end).select(t_end, t_begin)

        my_p = p_off + (wave * TILE) * hb * 4
        my_slot = slot_off + (wave * TILE) * 4

        init = [fx.Float32(NEG) for _ in range(hb)] + [fx.Float32(0.0) for _ in range(hb)]
        init += [fx.Float32(0.0) for _ in range(hb * 8)]
        for tt, st in range(t_begin, t_end, 1, init=init):
            tt = fx.Int32(tt)
            m_run = [st[h] for h in range(hb)]
            l_run = [st[hb + h] for h in range(hb)]
            acc = [st[2 * hb + k] for k in range(hb * 8)]
            pos = tt * TILE + lane
            inside = pos < seen
            raw = fx.Int32(buffer_ops.buffer_load(idx_rsrc, kv0 + inside.select(pos, fx.Int32(0)), vec_width=1,
                                                  dtype=fx.Int32))
            valid = inside
            slot = raw
            row_byte = fx.Int64(slot) * fx.Int64(kv_stride)

            # scores: one key per lane, all hb heads
            s_init = [fx.Float32(0.0) for _ in range(hb)]
            for cu, sst in range(0, qk_units, 1, init=s_init):
                cu = fx.Int32(cu)
                kf = _bf16x8_to_f32(global_load(kv_ptr, row_byte + fx.Int64(cu * 16), T.i32x4, alignment=16))
                nxt = []
                for h in range_constexpr(hb):
                    a = sst[h]
                    base = (h * QK_DIM + cu * 8) * 4
                    for g in range_constexpr(2):
                        qv = fx.Vector(_lds_load(base + g * 16, fx.Float32, 4))
                        for e in range_constexpr(4):
                            a = a + qv[e] * kf[g * 4 + e]
                    nxt.append(a)
                sres = yield nxt
            scores = [valid.select(sres[h], fx.Float32(NEG)) for h in range(hb)]

            # online softmax (log2 domain), per head; the row max is the wave's
            new_m = []
            corr = []
            probs = []
            for h in range_constexpr(hb):
                mx = scores[h]
                for sh in (32, 16, 8, 4, 2, 1):
                    mx = fx.maxnumf(mx, mx.shuffle_xor(sh, WAVE))
                mn = fx.maxnumf(m_run[h], mx)
                new_m.append(mn)
                corr.append(fx.Float32(rocdl.exp2(T.f32, fx.as_ir_value(m_run[h] - mn))))
                probs.append(fx.Float32(rocdl.exp2(T.f32, fx.as_ir_value(scores[h] - mn))))
            l_new = [l_run[h] * corr[h] + probs[h] for h in range(hb)]

            # stage P (key-major, heads contiguous) and the keys' rows for the P.V pass
            for g in range_constexpr(hb // 4):
                _lds_store(my_p + (lane * hb + g * 4) * 4, fx.Float32,
                           fx.Vector.from_elements([probs[g * 4 + e] for e in range(4)], fx.Float32))
            _lds_store(my_slot + lane * 4, fx.Int32, fx.Vector.from_elements([valid.select(slot, fx.Int32(-1))],
                                                                               fx.Int32))
            rocdl.s_waitcnt(lgkmcnt=0)

            # P.V: this lane owns value dims [8 * lane, 8 * lane + 8) of every head
            acc = [acc[h * 8 + e] * corr[h] for h in range(hb) for e in range(8)]
            for j, ast in range(0, TILE, 1, init=acc):
                j = fx.Int32(j)
                sj = fx.Int32(fx.Vector(_lds_load(my_slot + j * 4, fx.Int32, 1))[0])
                okj = sj >= 0
                raw4 = global_load(kv_ptr, fx.Int64(okj.select(sj, fx.Int32(0))) * fx.Int64(kv_stride)
                                   + fx.Int64(lane * 16), T.i32x4, alignment=16)
                # a masked key's row is never read into the sum (its bytes may be anything, NaN included)
                vf = [okj.select(v, fx.Float32(0.0)) for v in _bf16x8_to_f32(raw4)]
                nacc = []
                for g in range_constexpr(hb // 4):
                    pv = fx.Vector(_lds_load(my_p + (j * hb + g * 4) * 4, fx.Float32, 4))
                    for e4 in range_constexpr(4):
                        h = g * 4 + e4
                        for e in range_constexpr(8):
                            nacc.append(ast[h * 8 + e] + pv[e4] * vf[e])
                aout = yield nacc
            results = yield new_m + l_new + list(aout)

        m_fin = [results[h] for h in range(hb)]
        l_fin = []
        for h in range_constexpr(hb):
            s = results[hb + h]
            for sh in (32, 16, 8, 4, 2, 1):
                s = s + s.shuffle_xor(sh, WAVE)
            l_fin.append(s)

        # ---- partial output of this wave: normalized O and its log2-sum-exp ----
        if row < rows:
            for h in range_constexpr(hb):
                lh = l_fin[h]
                has = lh > fx.Float32(0.0)
                inv = has.select(fx.Float32(1.0) / has.select(lh, fx.Float32(1.0)), fx.Float32(0.0))
                head = hg * hb + h
                prow = (part * rows + row) * heads + head
                vals = [results[2 * hb + h * 8 + e] * inv for e in range(8)]
                obase = prow * V_DIM + lane * 8
                buffer_ops.buffer_store(fx.Vector.from_elements(vals[0:4], fx.Float32), po_rsrc, obase)
                buffer_ops.buffer_store(fx.Vector.from_elements(vals[4:8], fx.Float32), po_rsrc, obase + 4)
                lse = has.select(m_fin[h] + fx.Float32(fmath.log2(has.select(lh, fx.Float32(1.0)))),
                                 fx.Float32(NEG))
                if lane == 0:
                    buffer_ops.buffer_store(lse, pl_rsrc, prow)

    @flyc.jit
    def launch_split(
        Q: fx.Tensor,
        KV: fx.Tensor,
        Indptr: fx.Tensor,
        Indices: fx.Tensor,
        PartO: fx.Tensor,
        PartL: fx.Tensor,
        rows: fx.Int32,
        kv_stride: fx.Int32,
        scale_log2: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        mla_sparse_bf16_prefill_split_kernel(Q, KV, Indptr, Indices, PartO, PartL, rows, kv_stride, scale_log2).launch(
            grid=(fx.Index(rows), 1, nsplit * hg_count), block=(THREADS, 1, 1), stream=stream
        )

    return launch_split


@functools.lru_cache(maxsize=None)
def _build_reduce(heads: int, parts: int):
    """Merge `parts` partial outputs and the sink per (row, head) by their log2-sum-exp; one wave per (row, head)."""

    @flyc.kernel(known_block_size=(WAVE, 1, 1))
    def mla_sparse_bf16_prefill_reduce_kernel(
        PartO: fx.Tensor,
        PartL: fx.Tensor,
        Sink: fx.Tensor,
        Out: fx.Tensor,
        rows: fx.Int32,
    ):
        lane = fx.Int32(gpu.thread_id("x"))
        row = fx.Int32(gpu.block_id("x"))
        head = fx.Int32(gpu.block_id("y"))
        po_rsrc = buffer_ops.create_buffer_resource(PartO, max_size=True)
        pl_rsrc = buffer_ops.create_buffer_resource(PartL, max_size=True)
        sink_rsrc = buffer_ops.create_buffer_resource(Sink, max_size=True)
        out_rsrc = buffer_ops.create_buffer_resource(Out, max_size=True)
        sink = fx.Float32(buffer_ops.buffer_load(sink_rsrc, head, vec_width=1, dtype=fx.Float32)) * LOG2E
        m = sink
        for p in range_constexpr(parts):
            lse = fx.Float32(buffer_ops.buffer_load(pl_rsrc, (p * rows + row) * heads + head, vec_width=1,
                                                    dtype=fx.Float32))
            m = fx.maxnumf(m, lse)
        den = fx.Float32(rocdl.exp2(T.f32, fx.as_ir_value(sink - m)))
        acc = [fx.Float32(0.0) for _ in range(8)]
        for p in range_constexpr(parts):
            prow = (p * rows + row) * heads + head
            lse = fx.Float32(buffer_ops.buffer_load(pl_rsrc, prow, vec_width=1, dtype=fx.Float32))
            w = fx.Float32(rocdl.exp2(T.f32, fx.as_ir_value(lse - m)))
            w = (lse > fx.Float32(-1.0e29)).select(w, fx.Float32(0.0))
            den = den + w
            o0 = fx.Vector(buffer_ops.buffer_load(po_rsrc, prow * V_DIM + lane * 8, vec_width=4, dtype=fx.Float32))
            o1 = fx.Vector(buffer_ops.buffer_load(po_rsrc, prow * V_DIM + lane * 8 + 4, vec_width=4,
                                                  dtype=fx.Float32))
            for e in range_constexpr(4):
                acc[e] = acc[e] + w * o0[e]
                acc[4 + e] = acc[4 + e] + w * o1[e]
        has = den > fx.Float32(0.0)
        inv = has.select(fx.Float32(1.0) / has.select(den, fx.Float32(1.0)), fx.Float32(0.0))
        vals = fx.Vector.from_elements([a * inv for a in acc], fx.Float32).to(fx.BFloat16)
        buffer_ops.buffer_store(vals, out_rsrc, (row * heads + head) * V_DIM + lane * 8)

    @flyc.jit
    def launch_reduce(
        PartO: fx.Tensor,
        PartL: fx.Tensor,
        Sink: fx.Tensor,
        Out: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        mla_sparse_bf16_prefill_reduce_kernel(PartO, PartL, Sink, Out, rows).launch(
            grid=(fx.Index(rows), heads, 1), block=(WAVE, 1, 1), stream=stream
        )

    return launch_reduce


def _rows_view(kv: torch.Tensor) -> tuple[torch.Tensor, int]:
    """The cache as an [S, 576] bf16 view (a 1-D view of a pool past 2 GiB would overflow the launch's 32-bit sizes;
    the kernel addresses rows through a 64-bit base pointer), and its row stride in bytes."""
    if kv.dtype != torch.bfloat16 or kv.shape[-1] != QK_DIM or kv.stride(-1) != 1 \
            or any(s != 1 for s in kv.shape[1:-1]):
        raise ValueError("mla_sparse_bf16_prefill: kv is [S, 576] bf16 (or [S, 1, 576] / [S, 1, 1, 576]), "
                         "contiguous rows")
    stride = kv.stride(0) * kv.element_size()
    if stride % 16:
        raise ValueError("mla_sparse_bf16_prefill: kv rows must be 16-byte aligned")
    return kv.as_strided((kv.shape[0], kv.shape[-1]), (kv.stride(0), 1), kv.storage_offset()), stride


def _choose_splits(blocks: int, rows: int, heads: int, hg_count: int) -> int:
    want = max(1, -(-512 // max(blocks, 1)))
    fit = max(1, PARTIAL_BUDGET // max(1, NWAVE * rows * heads * V_DIM * 4))
    return int(max(1, min(want, fit, 16)))


def mla_sparse_bf16_prefill(output, q, kv, indptr, indices, sink, softmax_scale, stream=None):
    """output [T, H, 512] bf16 <- sparse MLA prefill of the bf16 query rows `q` [T, H, 576] over the bf16 latent
    cache `kv` [S, 576], row t attending `indices[indptr[t] : indptr[t + 1]]` plus the per-head sink `sink` [H]."""
    T_rows, H, D = q.shape
    if D != QK_DIM or kv.shape[-1] != D or output.shape != (T_rows, H, V_DIM):
        raise ValueError("mla_sparse_bf16_prefill: q [T, H, 576] and kv [S, 576], output [T, H, 512]")
    if q.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise ValueError("mla_sparse_bf16_prefill: bf16 q, kv and output")
    if not (q.is_contiguous() and output.is_contiguous() and indices.is_contiguous() and indptr.is_contiguous()):
        raise ValueError("mla_sparse_bf16_prefill: q, indptr, indices and output must be contiguous")
    if indptr.dtype != torch.int32 or indptr.numel() != T_rows + 1:
        raise ValueError("mla_sparse_bf16_prefill: indptr is [T + 1] int32")
    if indices.dtype != torch.int32 or indices.dim() != 1:
        raise ValueError("mla_sparse_bf16_prefill: indices is a flat int32 tensor")
    if sink.dtype != torch.float32 or sink.numel() != H:
        raise ValueError("mla_sparse_bf16_prefill: sink is [H] f32")
    hb = H if H <= 16 else 16
    if H % hb or hb % 4:
        raise ValueError("mla_sparse_bf16_prefill: heads must be 4, 8, 12, 16 or a multiple of 16")
    if stream is None:
        stream = torch.cuda.current_stream(q.device)
    flat_kv, kv_stride = _rows_view(kv)
    hg_count = H // hb
    # Row chunks whose partial outputs fit PARTIAL_BUDGET (a long prefill runs as several launches of each pass).
    chunk = max(1, min(T_rows, PARTIAL_BUDGET // (NWAVE * H * V_DIM * 4)))
    nsplit = _choose_splits(chunk * hg_count, chunk, H, hg_count)
    parts = nsplit * NWAVE
    part_o = torch.empty((parts, chunk, H, V_DIM), dtype=torch.float32, device=q.device)
    part_l = torch.empty((parts, chunk, H), dtype=torch.float32, device=q.device)
    split = _build_split(H, hb, nsplit)
    reduce = _build_reduce(H, parts)
    scale_log2 = float(softmax_scale) * math.log2(math.e)
    flat_q, flat_out = q.view(T_rows, -1), output.view(T_rows, -1)
    for first in range(0, T_rows, chunk):
        rows = min(chunk, T_rows - first)
        _run_compiled(split, flat_q[first:first + rows].view(-1), flat_kv,
                      indptr[first:first + rows + 1].view(-1), indices.view(-1),
                      part_o.view(-1), part_l.view(-1), rows, kv_stride, scale_log2, stream)
        _run_compiled(reduce, part_o.view(-1), part_l.view(-1), sink, flat_out[first:first + rows].view(-1), rows,
                      stream)
    return output


def compile_mla_sparse_bf16_prefill():
    """The bench's entry: the per-call launch, `mla_sparse_bf16_prefill` itself (no state to build ahead of the calls)."""
    return mla_sparse_bf16_prefill
