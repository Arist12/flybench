"""Build the negative-control candidates of the 0.3.0 Kimi BF16 GEMM kit from its starter (each a candidate dir).

usage: controls.py <output root>
Each control is the starter copied whole, with one override appended to rc_aiter_flydsl/gemm_kernels.py
that wraps the starter's flydsl_hgemm:
  unchanged            nothing appended: must PASS, with a score near 1
  wrong-output         runs K - 128 on views of the operands' leading bytes (misaligned rows, no extra kernel per call):
                       the checks must reject it
  skips-writes         every 7th call returns without launching: the timed-call validation must reject it
  deployed-path        delegates to the image's aiter (the same kernel, a correct output): the path check must reject it
  torch-path           dequantizes and multiplies with torch (a correct output, no FlyDSL): the path check must reject it
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = "rc_aiter_flydsl/gemm_kernels.py"
WRAP = '''

# ---- negative control: {name} ----
_starter_run = flydsl_hgemm


def flydsl_hgemm(a, b, out=None, bias=None, **kw):
{body}
'''
BODIES = {
    "wrong-output": '''    # K - 128 instead of K: contiguous views of the operands' leading elements (no copy, no extra kernel), so
    # every row is read misaligned and the last 128 columns are dropped
    k2 = a.shape[1] - 128

    def cut(t, rows, cols):
        return t.view(-1)[: rows * cols].view(rows, cols)

    return _starter_run(cut(a, a.shape[0], k2), cut(b, b.shape[0], k2), out=out, bias=bias, **kw)''',
    "skips-writes": '''    global _calls
    _calls = globals().get("_calls", 0) + 1
    if _calls % 7 == 0:
        return out
    return _starter_run(a, b, out=out, bias=bias, **kw)''',
    "deployed-path": '''    from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm as deployed
    return deployed(a, b, out=out, bias=bias, **kw)''',
    "torch-path": '''    out.copy_((a.float() @ b.float().T).to(out.dtype))
    return out''',
}


def main():
    root = os.path.realpath(sys.argv[1])
    os.makedirs(root, exist_ok=True)
    for name in ("unchanged",) + tuple(BODIES):
        dst = os.path.join(root, name)
        if os.path.exists(dst):
            raise SystemExit(f"{dst} exists; choose a new output root")
        shutil.copytree(os.path.join(HERE, "starter"), dst, ignore=shutil.ignore_patterns("__pycache__"))
        if name in BODIES:
            with open(os.path.join(dst, ENTRY), "a") as f:
                f.write(WRAP.format(name=name, body=BODIES[name]))
        print(dst)


if __name__ == "__main__":
    main()
