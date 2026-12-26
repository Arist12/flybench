"""Top-k prefill draws and the exact-set check at a tied cutoff."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PATH = Path(__file__).resolve().parents[1] / "tasks" / "topk.f32.prefill.deepseek-v4.1-flash" / "task.py"


@pytest.fixture(scope="module")
def task():
    spec = importlib.util.spec_from_file_location("topk_task", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_one_seed_gives_bitwise_identical_inputs_across_100_draws(task):
    shape, seed = {"R": 8, "W": 16384, "K": 2048, "E": 1}, 257673036475869792
    first = task.make_inputs(shape, seed, DEVICE)
    for _ in range(99):
        again = task.make_inputs(shape, seed, DEVICE)
        assert first.keys() == again.keys()
        for key in first:
            assert torch.equal(first[key].view(torch.int32), again[key].view(torch.int32))
    other = task.make_inputs(shape, seed + 1, DEVICE)
    assert not torch.equal(first["logits"], other["logits"])


def test_exact_set_allows_either_tied_column_but_no_duplicate_or_lower_value(task):
    k, width = 512, 518
    shape = {"R": 1, "W": width, "K": k, "E": 1}
    inputs = task.make_inputs(shape, 2718, DEVICE)
    order = torch.randperm(width, generator=torch.Generator().manual_seed(1)).to(DEVICE)
    ranked = torch.arange(width, 0, -1, device=DEVICE, dtype=torch.float32)
    ranked[k] = ranked[k - 1]
    inputs["logits"][0, order] = ranked
    ref = task.reference(inputs, shape)["indices"]

    def accepted(rank):
        idx = order[:k].clone()
        idx[-1] = order[rank]
        return task.check("indices", idx[None].int(), ref, 0.0, inputs, shape)["ok"]

    assert accepted(k - 1) and accepted(k)
    assert not accepted(k - 2)
    assert not accepted(k + 1)
