"""Visible semantics test for the FlyDSL bench MoE top-k reduction task.

Checks only what the interface promises, on a few shapes, against an fp64 reference. The scored evaluation adds the
timed and drawn shapes and fresh seeds. The scored launcher runs through the task's own adapter (installed beside this
test as `flybench_task_moe_reduce.py`); the masked and weighted launchers, which must keep working, are built from the
entry point (kernels/aiter/kernels/moe_reduce.py) directly. The bound is the task's, at its production-set tolerance
(task.json).
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_moe_reduce", Path(__file__).with_name("flybench_task_moe_reduce.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

#: The production-set tolerance per dtype (task.json).
TOLERANCE = {
    "bf16": {"atol": 1.3e-07, "rtol": 0.0078125},
    "f16": {"atol": 1.2e-07, "rtol": 0.0009765625},
    "f32": {"atol": 1.2e-06, "rtol": 1.1920928955078125e-07},
}
SHAPES = [
    {"M": 1, "K": 8, "N": 7168, "dtype": "f16"},
    {"M": 5, "K": 8, "N": 7168, "dtype": "bf16"},
    {"M": 65, "K": 6, "N": 5120, "dtype": "f16"},
    {"M": 7, "K": 4, "N": 1032, "dtype": "f32"},
    {"M": 3, "K": 1, "N": 8, "dtype": "bf16"},
    {"M": 33, "K": 16, "N": 3584, "dtype": "bf16"},
]


def _pointer(tensor):
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    return flyc.from_c_void_p(fx.Uint8, tensor.data_ptr())


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"M{s['M']}-K{s['K']}-N{s['N']}-{s['dtype']}")
def test_reduce_matches_the_reference(shape):
    device = torch.device("cuda")
    inputs = task.make_inputs(shape, "normal", shape["M"] * 7919 + shape["N"], device)
    tokens, width = shape["M"], task.model_dim(shape)
    out = torch.full((tokens + 3, width), float("nan"), dtype=task.DTYPES[shape["dtype"]], device=device)
    prepared = task.prepare(shape, inputs, {"out": out[:tokens]})
    task.run(prepared, inputs, {"out": out[:tokens]}, shape)
    torch.cuda.synchronize()
    want = task.reference(inputs, shape)["out"]
    limit = task.bound("out", want, TOLERANCE[shape["dtype"]], inputs, shape)
    got = out[:tokens].double()
    assert torch.isfinite(got).all()
    assert ((got - want).abs() <= limit).all()
    assert torch.isnan(out[tokens:]).all(), "rows past M were written"


@pytest.mark.parametrize("mode", ["mask", "weight"])
def test_masked_and_weighted_launchers(mode):
    from kernels.aiter.kernels.moe_reduce import compile_moe_reduction

    device = torch.device("cuda")
    tokens, topk, width, experts = 37, 8, 7168, 16
    generator = torch.Generator(device=device).manual_seed(17 if mode == "mask" else 19)
    x = torch.randn((tokens, topk, width), generator=generator, device=device).to(torch.bfloat16)
    ids = torch.randint(0, experts, (tokens, topk), generator=generator, device=device, dtype=torch.int32)
    mask = torch.randint(0, 2, (experts,), generator=generator, device=device, dtype=torch.int32)
    weights = torch.rand((tokens, topk), generator=generator, device=device, dtype=torch.float32)
    out = torch.full((tokens + 3, width), float("nan"), dtype=torch.bfloat16, device=device)
    if mode == "mask":
        launch = compile_moe_reduction(topk=topk, model_dim=width, dtype_str="bf16", use_mask=True,
                                       num_experts=experts)
        factor = (mask[ids.long()] != 0).double()
    else:
        launch = compile_moe_reduction(topk=topk, model_dim=width, dtype_str="bf16", use_weight=True)
        factor = weights.double()
    launch(_pointer(x), _pointer(out), _pointer(mask), _pointer(ids), _pointer(weights), tokens,
           stream=torch.cuda.current_stream())
    torch.cuda.synchronize()
    terms = x.double() * factor[..., None]
    want = terms.sum(dim=1)
    scale = (terms * terms).sum(dim=1).sqrt()
    tiny = torch.finfo(torch.bfloat16)
    limit = 0.0078125 * want.abs() + 1e-6 * scale + tiny.tiny * tiny.eps
    got = out[:tokens].double()
    assert torch.isfinite(got).all()
    assert ((got - want).abs() <= limit).all()
    assert torch.isnan(out[tokens:]).all(), "rows past M were written"
