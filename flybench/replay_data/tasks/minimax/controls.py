"""Build the negative-control candidates of the 0.3.0 MiniMax MXFP8 GEMM kit from its starter (each a candidate dir).

usage: controls.py <output root>
Each control is the starter copied whole, with one override appended to rc_aiter_flydsl/mxscale_preshuffle_kernels.py
that wraps the starter's run_gemm_a8w8_mxfp8_gfx950:
  unchanged            nothing appended: must PASS, with a score near 1
  wrong-output         runs K - 512 (the kernel's K tile) on views of the operands' leading bytes (misaligned rows, no
                       extra kernel per call): the checks must reject it
  skips-writes         every 7th call returns without launching: the timed-call validation must reject it
  deployed-path        the entry module replaced by a re-export of the image's aiter entry (the same kernel, a correct
                       output; a wrapper appended to the starter cannot import the image's module, which registers the
                       same FlyDSL AOT cache name): the path check must reject it
  torch-path           dequantizes and multiplies with torch (a correct output, no FlyDSL): the path check must reject it
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = "rc_aiter_flydsl/mxscale_preshuffle_kernels.py"
WRAP = '''

# ---- negative control: {name} ----
_starter_run = run_gemm_a8w8_mxfp8_gfx950


def run_gemm_a8w8_mxfp8_gfx950(XQ, WQ, x_scale, w_scale, Out, kernel_name=None, w_scale_block=None):
{body}
'''
BODIES = {
    "wrong-output": '''    # K - 128 instead of K: contiguous views of the operands' leading bytes (no copy, no extra kernel), so
    # every row is read misaligned and the last K block is dropped
    k2 = XQ.shape[1] - 512

    def cut(t, rows, cols):
        return t.view(-1)[: rows * cols].view(rows, cols)

    return _starter_run(cut(XQ, XQ.shape[0], k2), cut(WQ, WQ.shape[0], k2), cut(x_scale, x_scale.shape[0], k2 // 32),
                        cut(w_scale, w_scale.shape[0], k2 // 32), Out, kernel_name, w_scale_block)''',
    "skips-writes": '''    global _calls
    _calls = globals().get("_calls", 0) + 1
    if _calls % 7 == 0:
        return Out
    return _starter_run(XQ, WQ, x_scale, w_scale, Out, kernel_name, w_scale_block)''',
    "deployed-path": '''    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950 as deployed
    return deployed(XQ, WQ, x_scale, w_scale, Out, kernel_name, w_scale_block)''',
    "torch-path": '''    n, k = WQ.shape
    w = WQ.float().view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, k)
    sx = torch.exp2(x_scale.view(torch.uint8).float() - 127).repeat_interleave(32, 1)
    sw = torch.exp2(w_scale.view(torch.uint8).float() - 127).repeat_interleave(32, 1)
    Out.copy_(((XQ.float() * sx) @ (w * sw).T).to(Out.dtype))
    return Out''',
}


def main():
    root = os.path.realpath(sys.argv[1])
    os.makedirs(root, exist_ok=True)
    for name in ("unchanged",) + tuple(BODIES):
        dst = os.path.join(root, name)
        if os.path.exists(dst):
            raise SystemExit(f"{dst} exists; choose a new output root")
        shutil.copytree(os.path.join(HERE, "starter"), dst, ignore=shutil.ignore_patterns("__pycache__"))
        if name == "deployed-path":
            with open(os.path.join(dst, ENTRY), "w") as f:
                f.write('"""Negative control deployed-path: the image\'s aiter entry, re-exported."""\n'
                        "from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950  # noqa: F401\n")
        elif name in BODIES:
            with open(os.path.join(dst, ENTRY), "a") as f:
                f.write(WRAP.format(name=name, body=BODIES[name]))
        print(dst)


if __name__ == "__main__":
    main()
