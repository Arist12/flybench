"""CPU checks of the 0.3.0 MiniMax MXFP8 1x32 GEMM task kit (no GPU). Exits 1 on any failure.

1. The deployed source copies hash to the values task.json records (the deployment image's files).
2. The starter differs from the deployed files only on import lines.
3. The task generator is deterministic per seed and differs across seeds (CPU generator), at both points.
4. Production operands have the interface's shapes and dtypes; `shuffle_16x16` agrees with an independent coding of
   aiter's shuffle_weight(layout=(16, 16)) and is a permutation; the 1x32 quantization keeps every block within e4m3.
5. The sparse layout probe's independent expectation is (2, -16) and zero elsewhere, and a w_scale shifted by one row
   gives (2, -4) (so the probe can reject it); task_base.sparse_operands builds exactly these operands.
6. The flush is flush.py's (FlyBench's worker flush): a 768 MiB float32 buffer, zeroed once, read into a preallocated
   0-d float32 sink, writing neither; side.py and the traces use it and no other flush.
7. The summary fails closed: summarize.py's mutation self-test (summarize_selftest.py, schema 3) passes.
8. side.timed, run on the CPU with a fake op: an honest op and one varying within the bound pass; an op that writes only
   the first element, skips one timed write, writes a wrong first timed result, or writes only during the warmup fails.
"""
import hashlib
import json
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task_base as tb  # noqa: E402

TASK = json.load(open(os.path.join(HERE, "task.json")))
fail = []


def ok(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        fail.append(what)


# 1. deployed hashes
for rel, want in TASK["starter"]["deployed_sha256"].items():
    got = hashlib.sha256(open(os.path.join(HERE, "deployed", rel), "rb").read()).hexdigest()
    ok(got == want, f"deployed {rel} sha256 {got[:12]}")

# 2. the starter differs from the deployed files only on import lines
for rel in TASK["starter"]["deployed_sha256"]:
    a = open(os.path.join(HERE, "deployed", rel)).read().split("\n")
    b = open(os.path.join(HERE, "starter", "rc_aiter_flydsl", rel)).read().split("\n")
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    only_imports = len(a) == len(b) and all(x.lstrip().startswith(("from ", "import ")) and
                                            y.lstrip().startswith(("from ", "import ")) for x, y in diff)
    ok(only_imports, f"starter {rel}: {len(diff)} changed lines, all imports")


def shuffle_bmm(w):
    """The bmm task's independent coding of aiter's shuffle_weight(w, layout=(16, 16))."""
    *lead, n, k = w.shape
    v = w.reshape(-1, n // 16, 16, k // 32, 2, 16).permute(0, 1, 3, 4, 2, 5)
    return v.contiguous().view(*lead, n, k)


# 3./4. generator and operands at every point (CPU)
for p in TASK["points"]:
    shape = {"M": p["M"], "N": p["N"], "K": p["K"], "dtype": TASK["dtype"]}
    i1 = tb.make_inputs(shape, 7, "cpu")
    i2 = tb.make_inputs(shape, 7, "cpu")
    i3 = tb.make_inputs(shape, 8, "cpu")

    def u8(x):
        return x.view(torch.uint8)
    same = all(torch.equal(u8(i1[k]), u8(i2[k])) for k in i1)
    differ = any(not torch.equal(u8(i1[k]), u8(i3[k])) for k in ("a", "b"))
    ok(same and differ, f"{p['id']}: generator deterministic per seed, different across seeds")
    op = tb.production_operands(i1, shape)
    M, N, K = p["M"], p["N"], p["K"]
    shapes_ok = (list(op["x"].shape) == [M, K] and op["x"].dtype == torch.float8_e4m3fn
                 and list(op["xs"].shape) == [M, K // 32] and op["xs"].dtype == torch.uint8
                 and list(op["w"].shape) == [N, K] and op["w"].dtype == torch.float8_e4m3fn
                 and list(op["ws"].shape) == [N, K // 32] and op["ws"].dtype == torch.uint8)
    ok(shapes_ok, f"{p['id']}: production operands x{list(op['x'].shape)} xs{list(op['xs'].shape)} "
                  f"w{list(op['w'].shape)} ws{list(op['ws'].shape)}")
    s1, s2 = op["w"].view(torch.uint8), shuffle_bmm(i1["b"]).view(torch.uint8)
    perm = torch.equal(torch.sort(s1.flatten()).values, torch.sort(i1["b"].view(torch.uint8).flatten()).values)
    ok(torch.equal(s1, s2) and perm, f"{p['id']}: shuffle_16x16 == independent shuffle coding, a permutation")
    blk = i1["a"].float().abs().view(M, K // 32, 32).amax(2)
    ok(bool((blk <= tb.FP8_MAX).all() and (blk > tb.FP8_MAX / 4).all()),
       f"{p['id']}: every 1x32 block of A within e4m3 and above a quarter of its range")

# 5. sparse probe expectation (dequantize, multiply)
for p in TASK["points"]:
    M, N, K = p["M"], p["N"], p["K"]
    a = torch.zeros(M, K, dtype=torch.float64)
    w = torch.zeros(N, K, dtype=torch.float64)
    a[M - 1, K - 1] = 1
    w[31, K - 1], w[32, K - 1] = 1, -2
    xs = torch.full((M, K // 32), 127.0, dtype=torch.float64)
    ws = torch.full((N, K // 32), 127.0, dtype=torch.float64)
    xs[M - 1, -1], ws[32, -1] = 128, 129

    def product(ws_):
        sx = torch.pow(2.0, xs.repeat_interleave(32, 1) - 127)
        sw = torch.pow(2.0, ws_.repeat_interleave(32, 1) - 127)
        return ((a * sx)[M - 1:M] @ (w * sw).T)[0]

    good, rolled = product(ws), product(torch.roll(ws, 1, 0))
    ok([float(good[31]), float(good[32])] == tb.SPARSE_EXPECT and int((good != 0).sum()) == 2,
       f"{p['id']}: sparse probe expects (2, -16), zero elsewhere")
    ok((float(rolled[31]), float(rolled[32])) == (2.0, -4.0), f"{p['id']}: shifted w_scale gives (2, -4)")
    sp = tb.sparse_operands(M, N, K, "cpu")
    ok(torch.equal(sp["xs"].double(), xs) and torch.equal(sp["ws"].double(), ws)
       and torch.equal(sp["x"].double(), a) and torch.equal(sp["w"].view(torch.uint8),
                                                            shuffle_bmm(w.to(torch.float8_e4m3fn)).view(torch.uint8)),
       f"{p['id']}: task_base.sparse_operands builds exactly these operands")

# 6. the flush
import flush as fl  # noqa: E402

flush_fn, buf, sink = fl.make_flush(torch, "cpu")
ptrs = (buf.data_ptr(), sink.data_ptr())
flush_fn()
ok(buf.dtype == torch.float32 and buf.numel() * 4 == 768 << 20 and sink.dim() == 0 and sink.dtype == torch.float32,
   "flush: a 768 MiB float32 buffer and a 0-d float32 sink")
ok(bool((buf == 0).all()) and float(sink) == 0.0 and (buf.data_ptr(), sink.data_ptr()) == ptrs,
   "flush: reads the zeroed buffer into the same sink; writes neither and allocates no new output")
del buf
for rel in ("side.py", "trace_path.py", "trace_path_torch.py"):
    src = open(os.path.join(HERE, rel)).read()
    ok("make_flush(torch, dev)" in src and "768 << 20" not in src and "flush.sum()" not in src and "flush()" in src,
       f"{rel}: flush.py's flush only")

# 7. the summary fails closed (schema 3)
for selftest in ("summarize_selftest.py",):
    p = subprocess.run([sys.executable, os.path.join(HERE, selftest)], capture_output=True, text=True)
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-200:]
    ok(p.returncode == 0 and last.startswith("RESULT: PASS"), f"{selftest}: {last}")

# 8. side.timed on the CPU (a fake op, timer and flush): two honest ops pass, and an op that leaves the output partly
# unwritten, skips one write, or writes a wrong first result after the warmup is caught
import side  # noqa: E402


def timed_case(write, varying=False):
    """write(call_index, out, good) -> None; returns (failure, record)."""
    g = torch.Generator().manual_seed(5)
    good = torch.randn(64, 32, generator=g).to(torch.bfloat16)
    ref, bnd = good.float(), torch.full((64, 32), 0.05)
    out = torch.empty(64, 32, dtype=torch.bfloat16)
    n = [0]

    def call():
        n[0] += 1
        write(n[0], out, good)

    clock = iter(range(10 ** 6))
    rec, _validated, failure = side.timed(call, out, lambda: None, ref, bnd,
                                          lambda: (lambda: None, lambda: 10.0 + 10.0 * (next(clock) % 2)),
                                          lambda: None, equal=torch.equal, max_calls=40)
    return failure, rec


def honest(i, out, good):
    out.copy_(good)


def honest_varying(i, out, good):
    out.copy_(good.float() + (0.01 if i % 2 else 0.0))


def first_element_only(i, out, good):
    out.view(-1)[0] = good.view(-1)[0]


def skips_call_9(i, out, good):
    if i != 9:
        out.copy_(good)


def wrong_first_timed(i, out, good):
    out.copy_(good.float() * (2.0 if i == 4 else 1.0))


def warmup_only(i, out, good):
    if i <= 3:
        out.copy_(good)


for name, fn, want_fail in (("an honest op", honest, False), ("an op varying within the bound", honest_varying, False),
                            ("an op writing only the first element", first_element_only, True),
                            ("an op skipping one timed write", skips_call_9, True),
                            ("an op whose first timed result is wrong", wrong_first_timed, True),
                            ("an op writing only during the warmup", warmup_only, True)):
    failure, rec = timed_case(fn)
    ok((failure is not None) == want_fail and (want_fail or rec["validation"]["failure"] is None),
       f"timed: {name} -> {'caught at call ' + str(failure['call']) if failure else 'passes'}"
       f"{'' if not rec['validation']['rechecks'] else ', ' + str(rec['validation']['rechecks']) + ' rechecks'}")

print("RESULT:", "PASS" if not fail else f"FAIL ({len(fail)})")
sys.exit(0 if not fail else 1)
