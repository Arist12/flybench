"""FlyDSL bench task: GLM-5.3-Flash's k-pool top-k (the DSA indexer's selection over pooled index keys).

Stock: `kernels/attention/kpool_topk.py::kpool_topk`, which the stock patch adds over the tree's FlyDSL top-k
(`kernels/aiter/topk`). GLM-5.3-Flash's indexer scores one pooled key per 4 tokens (index_kpool 4); per query row it keeps
the 512 best pooled keys of its window, expands each into its 4 token ids and appends the row's open-pool tail tokens
(up to 3): 2,051 token ids for the sparse attention (SGLang's `fast_kpool_topk_transform_fused`, a JIT HIP kernel).

Shape keys: `R` rows; `W` the score buffer's width (columns); decode: `B` requests of R // B rows (verify rows, each
one token shorter than the next), `L` the longest request's tokens; prefill: one chunk of R rows at token positions
O .. O + R - 1 (`O` the tokens before it), its score rows starting at column 0. `S` 2 marks the prefill entry
(row_starts given), 1 decode.
"""

import math

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

KPOOL, TOPK = 4, 2048
GROUPS = TOPK // KPOOL
OUT_COLS = TOPK + KPOOL - 1
#: Score positions outside every row's window: a kernel that reads them selects them.
OUTSIDE = 3.0e38
EMPTY = float(torch.finfo(torch.float32).min)


def problem(shape):
    R, W = int(shape["R"]), int(shape["W"])
    if int(shape.get("S", 1)) == 2:  # a prefill chunk's buffer holds its pools
        W = max(W, -(-(int(shape.get("O", 0)) + R) // KPOOL))
    # a row cannot hold more tokens than its W pools cover: cap it so the check never asks for tail token ids
    # past the score buffer (`lengths * KPOOL .. seq_len - 1`)
    longest = min(int(shape.get("L", W * KPOOL)), W * KPOOL)
    return {"rows": R, "width": W, "requests": max(1, min(int(shape.get("B", 1)), R)),
            "longest": longest, "prefix": int(shape.get("O", 0)),
            "prefill": int(shape.get("S", 1)) == 2}


def output_specs(shape):
    return {"tokens": ((problem(shape)["rows"], OUT_COLS), torch.int32)}


def seq_lens(p, device):
    """Each row's tokens: decode, request b's `L - (b L) // (2 B)` with its rows one token shorter each before the
    last; prefill, the chunk's rows O + 1 .. O + R."""
    R = p["rows"]
    if p["prefill"]:
        return (p["prefix"] + 1 + torch.arange(R, device=device)).to(torch.int32)
    lens, B, L = [], p["requests"], p["longest"]
    for b in range(B):
        n = R // B + (1 if b < R % B else 0)
        top = L - (b * L) // (2 * B)
        lens += [max(1, top - (n - 1 - j)) for j in range(n)]
    return torch.tensor(lens, dtype=torch.int32, device=device)


def make_inputs(shape, seed, device):
    """Scores `[R, W]` fp32, one standard-normal draw (D11): per row its closed pools' scores in columns
    0 .. seq_len // 4 (the window), +3e38 beyond; `lengths` = seq_len // 4, `seq_lens`, and (prefill) `row_starts` 0.
    The exact-set check keeps its tie handling; a randn draw rarely ties."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    R, W = p["rows"], p["width"]
    score = torch.randn(R, W, generator=gen, device=device)
    sl = seq_lens(p, device)
    lengths = (sl // KPOOL).clamp(max=W).to(torch.int32)
    cols = torch.arange(W, device=device)
    step = max(1, (1 << 28) // W)
    for first in range(0, R, step):
        last = min(R, first + step)
        score[first:last].masked_fill_(cols[None, :] >= lengths[first:last, None], OUTSIDE)
    inputs = {"score": score, "lengths": lengths, "seq_lens": sl}
    if p["prefill"]:
        inputs["row_starts"] = torch.zeros(R, dtype=torch.int32, device=device)
    return inputs




def _fp32_reference(fn):
    """Run the reference math in fp32 (RULES D11): `REF` is the dtype every task-layer float computation names.
    The tolerance and check math reads `REF` after the reference returns, when it is the module default (double)."""
    def wrapped(inputs, shape):
        global REF
        saved, REF = REF, torch.float32
        try:
            return fn(inputs, shape)
        finally:
            REF = saved
    return wrapped


@_fp32_reference
def reference(inputs, shape):
    """`tokens` as checked: in its first 512 columns each row's 512 best window scores, descending (EMPTY past the
    window), the rest EMPTY. `check` compares the scores of the returned pools against it."""
    p = problem(shape)
    R, W = p["rows"], p["width"]
    out = torch.full((R, OUT_COLS), EMPTY, dtype=torch.float32, device=inputs["score"].device)
    cols = torch.arange(W, device=out.device)
    lengths = inputs["lengths"].long()
    step = max(1, (1 << 26) // W)
    for first in range(0, R, step):
        last = min(R, first + step)
        block = inputs["score"][first:last].float().masked_fill(cols[None, :] >= lengths[first:last, None],
                                                                 float("-inf"))
        top = torch.topk(block, min(GROUPS, W), dim=1, sorted=True).values
        out[first:last, :top.shape[1]] = top.masked_fill(top == float("-inf"), EMPTY)
    return {"tokens": out}


def _fail(reason):
    return {"ok": False, "reason": reason, "worst": float("inf")}


def check(name, got, ref, tolerance, inputs, shape):
    """Exact check of a whole selection (ties at the 512th score may go either way): per row, the non-negative entries
    are distinct token ids, the tail tokens `lengths * 4 .. seq_len - 1` all present, every other id inside a pool of
    the window with all 4 of that pool's tokens present, min(lengths, 512) pools in all, -1 in every other slot, and
    the selected pools' scores, sorted, equal the window's best ones exactly."""
    device = inputs["score"].device
    tok = got.to(device).long()
    lengths, sl = inputs["lengths"].long(), inputs["seq_lens"].long()
    tail = sl - lengths * KPOOL
    picks = lengths.clamp(max=GROUPS)
    valid = tok >= 0
    want_count = picks * KPOOL + tail
    counted = valid.sum(1)
    if not torch.equal(counted, want_count):
        r = int((counted != want_count).nonzero()[0])
        return _fail(f"row {r}: {int(counted[r])} token ids, want {int(want_count[r])}")
    if bool((tok < -1).any()) or bool((valid & (tok >= sl[:, None])).any()):
        r = int(((tok < -1) | (valid & (tok >= sl[:, None]))).any(1).nonzero()[0])
        return _fail(f"row {r}: a token id outside the row's tokens")
    ordered = tok.masked_fill(~valid, -1).sort(1).values
    twice = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
    if bool(twice.any()):
        r = int(twice.any(1).nonzero()[0])
        return _fail(f"row {r}: a token id returned twice")
    in_tail = valid & (tok >= (lengths * KPOOL)[:, None])
    if not torch.equal(in_tail.sum(1), tail):
        r = int((in_tail.sum(1) != tail).nonzero()[0])
        return _fail(f"row {r}: the tail tokens are not all there")
    pooled = valid & ~in_tail
    # the pooled ids, ascending, come in whole pools: runs g * 4 + 0 .. g * 4 + 3 (ids are distinct)
    big = torch.iinfo(torch.int64).max
    run = torch.where(pooled, tok, big).sort(1).values[:, :TOPK].view(-1, GROUPS, KPOOL)
    live = torch.arange(GROUPS, device=device)[None, :] < picks[:, None]
    whole = (run[..., 0] % KPOOL == 0) & (run == run[..., :1] + torch.arange(KPOOL, device=device)).all(-1)
    if bool((live & ~whole).any()):
        r = int((live & ~whole).any(1).nonzero()[0])
        return _fail(f"row {r}: a pool without all its {KPOOL} tokens")
    pools = torch.where(live, run[..., 0] // KPOOL, 0)
    have = torch.gather(inputs["score"], 1, pools).to(REF).masked_fill(~live, float("-inf"))
    have = have.sort(1, descending=True).values
    want = ref.to(device).to(REF)[:, :GROUPS]
    want = want.masked_fill(want == EMPTY, float("-inf"))
    width = GROUPS
    if not torch.equal(have[:, :width], want[:, :width]):
        diff = have[:, :width] != want[:, :width]
        r = int(diff.any(1).nonzero()[0])
        c = int(diff[r].nonzero()[0])
        return _fail(f"row {r}: rank {c} pool scores {float(have[r, c])!r}, the best has {float(want[r, c])!r}")
    return {"ok": True, "reason": "", "worst": 0.0}


def prepare(shape, inputs, outputs, launch=None):
    from kernels.attention.kpool_topk import compile_kpool_topk

    return compile_kpool_topk()


def run(prepared, inputs, outputs, shape):
    prepared(outputs["tokens"], inputs["score"], inputs["lengths"], inputs["seq_lens"], inputs.get("row_starts"),
             KPOOL, TOPK)


def external_sglang_kpool_topk(shape, inputs, outputs):
    """SGLang's GLM-5.3-Flash indexer selection (image 1438dd8b, sglang baa9befa): `fast_kpool_topk_transform_fused(score,
    lengths, kpool=4, topk=2048, page_table=None, topk_indices_offset=None, row_starts (extend) or None (verify),
    seq_lens, page_table_row_index=None)`, a JIT HIP kernel (csrc/dsa/kpool_topk_transform.cuh, group top-k 512) that
    returns a new [R, 2051] int32 tensor, copied into `tokens` after the timed window (`post_call`)."""
    from sglang.kernels.ops.attention.dsa.kpool_topk_transform import fast_kpool_topk_transform_fused

    def call(staged, outputs):
        return fast_kpool_topk_transform_fused(score=staged["score"], lengths=staged["lengths"], kpool=KPOOL, topk=TOPK,
                                               page_table=None, topk_indices_offset=None,
                                               row_starts=staged.get("row_starts"), seq_lens=staged["seq_lens"],
                                               page_table_row_index=None)

    return None, _Held(call)


def post_call(prepared, inputs, outputs, shape):
    take = getattr(prepared, "take", None)
    if take is not None:
        outputs["tokens"].copy_(take(outputs))


class _Held:
    def __init__(self, call):
        self.call, self.results = call, []

    def __call__(self, inputs, outputs):
        result = self.call(inputs, outputs)
        for i, (held, _) in enumerate(self.results):  # a repeated call on the same outputs replaces its result
            if held is outputs:
                self.results[i] = (outputs, result)
                return
        self.results.append((outputs, result))

    def take(self, outputs):
        return self._pop(outputs)

    def _pop(self, outputs):
        """The result of the call that was given `outputs` (matched by identity: a freed dict's id can be reused)."""
        i = next(i for i, (held, _) in enumerate(self.results) if held is outputs)
        return self.results.pop(i)[1]
