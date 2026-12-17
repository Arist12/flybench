"""indexer.bf16.decode.hy4-flash's row-block check: `diff` is already the block's rows, so the worst-ratio
arithmetic must not slice it a second time. Used to raise `The size of tensor a (0) must match the size of tensor b
(256)` on the 8,192-row shape (and any shape taller than `CHUNK_ROWS`, F58). Runs where torch is installed; CPU is
enough."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

TASK = Path(__file__).resolve().parent.parent / "legacy" / "0.1.0" / "tasks" / "indexer.bf16.decode.hy4-flash" / "task.py"


@pytest.fixture(scope="module")
def task():
    spec = importlib.util.spec_from_file_location("indexer_hy4_task", TASK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_check_taller_than_one_row_block_slices_the_difference_once(task):
    # 300 rows: one full 256-row block and a 44-row tail, every row with live keys (`L=1024`, `n=300`) so the
    # scale-aware bound is a real tensor. The tail used to meet an empty second slice against 44/256 rows.
    shape = {"id": "regression-m300", "M": 300, "n": 300, "L": [1024], "W": 256, "pool": 2048,
             "KB": 64, "dtype": "fp8"}
    inputs = task.make_inputs(shape, 20261209, "cpu")
    ref = task.reference(inputs, shape)["logits"]
    assert task.check("logits", ref.clone(), ref, 0.01, inputs, shape) == {"ok": True, "reason": "", "worst": 0.0}
    # An element in the second block is still found and named, not hidden by an exception.
    got = ref.clone()
    got[260, 100] += 10.0
    result = task.check("logits", got, ref, 0.01, inputs, shape)
    assert not result["ok"] and "first at row 260" in result["reason"]
