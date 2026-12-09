"""The top-k tasks' `near_tie` inputs: one seed gives one input, bitwise, however torch orders tied logits (the
worker and the oracle each draw the inputs from the seed). Runs where torch is installed; on a GPU when there is one,
where torch.topk orders ties arbitrarily."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

TASKS = Path(__file__).resolve().parent.parent / "tasks"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#: decode: the input whose row 2 ties at its K-th logit (columns 11404 and 11466) and drew two inputs from one seed
CASES = {"topk.f32.decode.deepseek-v4.1-flash": ({"R": 5, "W": 16384, "K": 2048, "E": 2, "L": 16384}, 257673036475869792),
         "topk.f32.prefill.deepseek-v4.1-flash": ({"R": 8, "W": 16384, "K": 2048, "E": 1}, 257673036475869792)}


def _task(name):
    spec = importlib.util.spec_from_file_location(f"task_{name.replace('.', '_').replace('-', '_')}",
                                                  TASKS / name / "task.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bits(tensor):
    return tensor.view(torch.int32) if tensor.dtype == torch.float32 else tensor


@pytest.mark.parametrize("name", sorted(CASES))
def test_one_seed_gives_bitwise_identical_near_tie_inputs_across_100_draws(name):
    task, (shape, seed) = _task(name), CASES[name]
    first = task.make_inputs(shape, "near_tie", seed, DEVICE)
    for _ in range(99):
        again = task.make_inputs(shape, "near_tie", seed, DEVICE)
        assert all(torch.equal(_bits(first[key]), _bits(again[key])) for key in first), "two inputs from one seed"


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_tie_at_the_near_tie_edge_is_broken_by_column(name):
    """Ranks run by (-value, column): of two equal logits straddling the first planted rank, the lower column ranks
    first and keeps its value, the higher one takes the planted rank."""
    task = _task(name)
    k, count, width = 64, task.NEAR_TIE_COUNT, 512
    edge = k + count // 2 - count                       # the first planted rank (0-based)
    perm = torch.randperm(width, generator=torch.Generator().manual_seed(1))
    ranked = torch.linspace(9.0, 1.0, width)
    ranked[edge] = ranked[edge - 1]                     # ranks edge - 1 and edge tie
    logits = torch.empty(1, width)
    logits[0, perm] = ranked
    low, high = sorted((int(perm[edge - 1]), int(perm[edge])))
    before = logits.clone()
    ks, ke = torch.zeros(1, dtype=torch.int32), torch.full((1,), width, dtype=torch.int32)
    task._near_ties(logits, ks, ke, k, torch.Generator().manual_seed(2))
    assert logits[0, low] == before[0, low] and logits[0, high] != before[0, high]
