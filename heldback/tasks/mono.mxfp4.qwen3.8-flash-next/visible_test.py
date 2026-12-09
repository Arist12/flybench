"""Visible test of mono.qwen38fn-sgl-layer.decode: sgl-amd-mono's Qwen3.8-Flash-Next middle verify launch (plan
gdn,gdn,gdn,qsa) as the tree ports it (kernels/monokernel/kimi_k3_sgl/qwen38_flash_next/gfx950), built, bound, launched
and collected as the task's adapter does it (the task's task.py, installed beside this test as
`flybench_task_qwen38fn.py`), against the adapter's fp64 reference and per-output caps (task.json `tolerance`). Cases:
one request at a short context; one request whose block count crosses the 512 selected blocks inside the step; two
requests at different group offsets; three requests. The launch's guard error words stay 0. The scored evaluation
adds the timed and drawn shapes, seeds and HIP-graph replay.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_qwen38fn",
                                               Path(__file__).with_name("flybench_task_qwen38fn.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

SHAPES = [
    {"R": 1, "N1": 320, "dtype": "mxfp4"},
    {"R": 1, "N1": 2049, "dtype": "mxfp4"},
    {"R": 2, "N1": 4099, "N2": 701, "dtype": "mxfp4"},
    {"R": 3, "N1": 1500, "N2": 3000, "N3": 9001, "dtype": "mxfp4"},
]


def _name(shape):
    return f"R{shape['R']}-" + "-".join(str(shape[f"N{r + 1}"]) for r in range(shape["R"]))


@pytest.mark.parametrize("shape", SHAPES, ids=_name)
def test_the_layer_launch_matches_the_reference(shape):
    device = torch.device("cuda")
    inputs = task.make_inputs(shape, "normal", 7 + shape["R"], device)
    outputs = {name: torch.full(dims, float("nan"), dtype=dtype, device=device) if dtype.is_floating_point
               else torch.full(dims, -7, dtype=dtype, device=device)
               for name, (dims, dtype) in task.output_specs(shape).items()}
    reference = task.reference(inputs, shape)  # before the launch, which rewrites the ring and its positions in place
    prepared = task.prepare(shape, inputs, outputs)
    task.pre_call(prepared, inputs, outputs, shape)
    task.run(prepared, inputs, outputs, shape)
    torch.cuda.synchronize()
    task.post_call(prepared, inputs, outputs, shape)
    assert prepared["launch"].errors() == [0, 0, 0]
    failed = []
    for name, want in reference.items():
        got = task.check(name, outputs[name].to(want.device).double(), want, None, inputs, shape)
        if not got["ok"]:
            failed.append(f"{name}: {got['reason']}")
    assert not failed, "; ".join(failed)
