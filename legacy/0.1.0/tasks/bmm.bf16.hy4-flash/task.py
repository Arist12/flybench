"""FlyDSL bench task (adopted starting code): bf16 batched GEMM (bmm) on gfx950, Hy4-flash's two MLA projections.

```
out[b, m, n] = sum_k a[b, m, k] * b[b, k, n]        for b in range(B)
```

The deployment's attention calls `torch.bmm` twice per layer on the absorbed MLA query: a [B, M, 192] times
B [192, 512] (the query's nope part times `W_UK`) and a [B, M, 512] times B [512, 256] (the attention latent times
`W_UV`). `B` is the rank's attention heads (8 on 30 layers, 4 on the 12 sliding-window layers at TP8), `M` the
graph's tokens (6/12/24 decode) or the chunked-prefill tokens (8192), and the two (K, N) pairs are 192x512 and
512x256. Both operands are bf16, the accumulation is fp32 and the output bf16.

Production's `torch.bmm` is a hipBLASLt batched GEMM, and no FlyDSL batched GEMM exists at the release pins (FlyDSL
0.5.5 and aiter's FlyDSL tree carry a single-matrix bf16 GEMM; aiter's only FlyDSL bmm is MXFP8 with preshuffled
operands). The starting code is therefore FlyDSL's own bf16 GEMM (`gemm_a16w16` from aiter's FlyDSL tree, the same
kernel the `gemm.bf16.hy4-flash` task starts from) launched once per batch element: the closest existing FlyDSL
kernel for the format, adapted to this op's batched layout. A whole-call batching (one launch for all B matrices) is
what production does and what a winning patch can adopt.

Shape keys: `B` batches (heads), `M` rows, `K` the contraction width, `N` the output width, `layout` the served
two-operand layout (`nn`: B is [K, N] row-major; `nt`: B is [K, N] column-major, stored [N, K]), `dtype` the output
(bf16). The first configuration is the deployment's `W_UK` bmm (K 192, N 512), the second its `W_UV` bmm (K 512,
N 256, served transposed); the sliding-window layers halve B.

Trusted task layer: shapes, inputs, the reference, and production's kernel. Loaded by path by the worker and the
oracle.
"""

import torch

#: The dtype the task layer's float math names. The operands are bf16 (D11 reference precision: bf16 operands stay
#: bf16 and the matmul accumulates in fp32, as hipBLASLt's bf16 GEMM does), and the output is bf16.
REF = torch.bfloat16

OUT = {"bf16": torch.bfloat16}


def problem(shape):
    """(B, M, N, K, layout) as the deployment runs them."""
    return (int(shape["B"]), int(shape["M"]), int(shape["N"]), int(shape["K"]), str(shape.get("layout", "nn")))


def output_specs(shape):
    b, m, n, _, _ = problem(shape)
    return {"out": ((b, m, n), OUT[shape.get("dtype", "bf16")])}


# ---- inputs -------------------------------------------------------------------------------------------------------


def make_inputs(shape, seed, device):
    """One GPU MODE-style draw: standard-normal `a` [B, M, K] and `b` [B, K, N] in the served layout, cast to bf16."""
    b, m, n, k, layout = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    a = torch.randn((b, m, k), generator=gen, device=device).to(REF)
    if layout == "nt":
        # the deployment stores this operand [N, K] and passes it as B's transpose; keep the served layout
        operand = torch.randn((b, n, k), generator=gen, device=device).to(REF).transpose(1, 2)
    else:
        operand = torch.randn((b, k, n), generator=gen, device=device).to(REF)
    return {"a": a, "b": operand}


# ---- reference ----------------------------------------------------------------------------------------------------


def reference(inputs, shape):
    """PyTorch's batched GEMM on the exact operands (bf16, fp32 accumulation), cast to the output dtype (bf16)."""
    return {"out": torch.bmm(inputs["a"], inputs["b"])}


# ---- the starting code --------------------------------------------------------------------------------------------


def prepare(shape, inputs, outputs, launch=None):
    """The starting code's entry (`kernels/aiter/bmm_a16w16.py` `bmm_a16w16`); no launch space."""
    if launch:
        raise ValueError("this task's bars name no launch")
    from kernels.aiter.bmm_a16w16 import bmm_a16w16

    return bmm_a16w16, problem(shape)[4]


def run(prepared, inputs, outputs, shape):
    entry, layout = prepared
    entry(inputs["a"], inputs["b"], outputs["out"], layout=layout, stream=torch.cuda.current_stream())


# ---- production's kernel at its pin -------------------------------------------------------------------------------


def external_torch_bmm(shape, inputs, outputs):
    """The deployment's `torch.bmm`: PyTorch dispatches a bf16 batched GEMM to hipBLASLt (fp32 accumulate) and
    returns the output tensor, as the model's attention does."""

    def call(inputs, outputs):
        torch.bmm(inputs["a"], inputs["b"], out=outputs["out"])

    return call
