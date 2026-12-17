"""moe.a16w16.hy4-flash's routing selection: a tie at the k-th boundary must be broken the same way in
every process. The oracle regenerates the inputs from the seed in its own process, and torch.topk
orders a float32 tie at the boundary differently from process to process: the worker and the oracle
then draw different routing tables and a correct output fails the whole-output check on one token's
row (F331: 3/25 official results `incorrect`, and the production bar side failing the same way). The
selection is a stable descending sort, like the other MoE tasks' routing."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

TASKS = Path(__file__).resolve().parent.parent / "legacy" / "0.1.0" / "tasks"
TASK = TASKS / "moe.a16w16.hy4-flash" / "task.py"
#: c1-m24 at seed 993519566845726327: row 7's 16th and 17th choice values are bitwise equal
#: (2.3691234588623047, experts 342 and 312). torch.topk picked 342 in one process and 312 in another.
TIE_SEED = 993519566845726327


def _task():
    spec = importlib.util.spec_from_file_location("moe_hy4_task", TASK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_tie_at_the_kth_boundary_takes_the_lower_expert_index():
    """Ranks run by (-choice, expert index): of two equal values straddling the last kept rank, the lower
    expert index is kept. torch.topk picks either one from process to process."""
    task = _task()
    choice = torch.tensor([[3.0, 2.0, 1.0, 0.5, 0.5, 0.2, 0.1, 0.0],
                           [0.0, 0.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0]])
    ids = task.select_routes(choice, 4)
    assert ids.tolist() == [[0, 1, 2, 3], [2, 3, 4, 5]], ids.tolist()


def test_select_routes_is_a_stable_descending_sort():
    task = _task()
    gen = torch.Generator().manual_seed(7)
    choice = torch.randn(16, 64, generator=gen)
    choice[3, 10] = choice[3, 40] = 9.0            # a tie that is well inside the kept ranks
    ids = task.select_routes(choice, 8)
    values = choice.gather(1, ids)
    assert (values[:, :-1] >= values[:, 1:]).all()
    # every tie is separated by the lower expert index first
    for row in range(choice.shape[0]):
        ranked = sorted(range(choice.shape[1]), key=lambda j: (-float(choice[row, j]), j))[:8]
        assert sorted(ids[row].tolist()) == sorted(ranked)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="torch.topk orders ties arbitrarily on a GPU")
def test_one_seed_gives_bitwise_identical_inputs_across_processes_at_a_boundary_tie():
    """The seed with a boundary tie (F331): make_inputs in separate processes is bitwise identical."""
    script = (
        "import importlib.util, json, sys, torch\n"
        f"spec = importlib.util.spec_from_file_location('t', {str(TASK)!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "shape = json.loads(sys.argv[1])\n"
        "x = m.make_inputs(shape, int(sys.argv[2]), 'cuda')\n"
        "print(json.dumps({k: v.cpu().tolist() for k, v in x.items() if k in ('topk_ids', 'topk_weights', 'sorted_token_ids')}))\n"
    )
    shape = {"id": "c1-m24", "M": 24, "E": 512, "TOPK": 16, "K": 1536, "N": 192, "N_PAD": 256,
             "block_m": 32, "dtype": "bf16", "act": "silu"}
    task = _task()
    mine = task.make_inputs(shape, TIE_SEED, "cuda")
    want = {k: mine[k].cpu().tolist() for k in ("topk_ids", "topk_weights", "sorted_token_ids")}
    for _ in range(3):
        done = subprocess.run([sys.executable, "-c", script, json.dumps(shape), str(TIE_SEED)],
                              capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-500:]
        assert json.loads(done.stdout.strip().splitlines()[-1]) == want, \
            "two processes drew different routing tables from one seed"
