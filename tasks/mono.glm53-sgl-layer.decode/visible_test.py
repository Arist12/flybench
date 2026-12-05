"""Visible test of monokernel.glm5-decode-layer: sgl-amd-mono's GLM-5.3 layer launch as the tree
ports it (kernels/monokernel/kimi_k3_sgl/glm53/gfx950), built and called as the bench's adapter builds and calls it
(the task's task.py, installed beside this test as `flybench_task_glm5.py`) on production's caches (`C` 1), against
the adapter's fp64 reference and check: every element within t x its reference row's RMS and every row's relative L2
error within the adapter's REL_L2_CAP, at the task's production-set fp8 tolerance (task.json). Cases: an index
layer of one request past the top-2,048 (TP8), an index layer of two requests at different contexts (TP4), a shared
layer of two requests (TP4) and of one (TP8); the launch's guard error words stay 0. The scored evaluation adds the
timed and drawn shapes, seeds and the served routing.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_glm5", Path(__file__).with_name("flybench_task_glm5.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

#: The production-set tolerance of the fp8 layer (task.json).
TOLERANCE = 0.26
SHAPES = [
    {"C": 1, "K": 1, "N": 3000, "S": 4, "T": 8, "dtype": "fp8"},
    {"C": 1, "K": 1, "N": 3000, "N2": 700, "S": 8, "T": 4, "dtype": "fp8"},
    {"C": 1, "K": 2, "N": 2600, "S": 8, "T": 4, "dtype": "fp8"},
    {"C": 1, "K": 2, "N": 512, "S": 4, "T": 8, "dtype": "fp8"},
]


def _name(shape):
    return f"K{shape['K']}-S{shape['S']}-T{shape['T']}-N{shape['N']}" + (f"-N2{shape['N2']}" if "N2" in shape else "")


@pytest.mark.parametrize("shape", SHAPES, ids=_name)
def test_the_layer_launch_matches_the_reference(shape):
    device = torch.device("cuda")
    inputs = task.make_inputs(shape, "normal", shape["N"] * 7 + shape["S"], device)
    rows = task.problem(shape)["rows"]
    out = torch.full((rows, task.HIDDEN), float("nan"), dtype=torch.bfloat16, device=device)
    prepared = task.prepare(shape, inputs, {"out": out})
    task.run(prepared, inputs, {"out": out}, shape)
    torch.cuda.synchronize()
    assert prepared["launch"].errors() == [0] * len(prepared["launch"].errors())
    want = task.reference(inputs, shape)["out"]
    verdict = task.check("out", out, want, TOLERANCE, inputs, shape)
    assert verdict["ok"], verdict["reason"]
