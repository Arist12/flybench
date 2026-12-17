"""mla-sparse.bf16.prefill.hy4-flash's index generator: a DSA row lists the top-k of its causal context once the
context outgrows K, so it is a scattered subset of the earlier cache slots, not one contiguous block. A band/interval
kernel must not score this task for free. Runs where torch is installed; CPU is enough."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

TASK = Path(__file__).resolve().parent.parent / "legacy" / "0.1.0" / "tasks" / "mla-sparse.bf16.prefill.hy4-flash" / "task.py"


@pytest.fixture(scope="module")
def task():
    spec = importlib.util.spec_from_file_location("mla_sparse_prefill_hy4_task", TASK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(inputs):
    indptr = inputs["indptr"].tolist()
    indices = inputs["indices"].tolist()
    return [indices[indptr[t]:indptr[t + 1]] for t in range(len(indptr) - 1)]


def _shape(config, rows=160, width=64):
    return {"id": f"regression-c{config}", "M": rows, "O": 0, "H": 4, "K": width, "S": 256, "P": 64,
            "C": config}


def test_dsa_rows_are_scattered_topk_subsets(task):
    rows = _rows(task.make_inputs(_shape(1), 20261212, "cpu"))
    for t, row in enumerate(rows):
        assert len(row) == min(t + 1, 64), f"row {t} has {len(row)} entries"
        assert len(set(row)) == len(row), f"row {t} repeats a slot"
        assert all(0 <= slot <= t for slot in row), f"row {t} is not causal"
        if t + 1 <= 64:  # a context no wider than K lists every earlier position
            assert sorted(row) == list(range(t + 1)), f"row {t} drops a causal position"
    capped = rows[64:]
    assert capped
    assert any(max(row) - min(row) + 1 > len(row) for row in capped), \
        "every capped DSA row is one contiguous block of cache slots"


def test_swa_rows_are_the_trailing_window(task):
    rows = _rows(task.make_inputs(_shape(2), 20261212, "cpu"))
    for t, row in enumerate(rows):
        if t + 1 <= 64:
             assert sorted(row) == list(range(t + 1)), f"row {t} drops a causal position"
        else:
            assert sorted(row) == list(range(t - 63, t + 1)), f"row {t} is not the trailing window"
