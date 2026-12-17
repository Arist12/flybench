"""The oracle's comparison is piece-wise: a whole-output fp64 copy is never made (a 32,768 x 206,600 output's fp64
copy is 54 GiB). These tests pin that the piece-wise comparison returns exactly the whole-output result on a small
case, for every metric, a task bound and a task check, and that a piece boundary does not move the first mismatch."""

import pytest

torch = pytest.importorskip("torch")

from flybench.oracle import CHUNK_ELEMENTS, compare


def _same(small, whole, *, cosine: bool = False):
    assert small.keys() == whole.keys()
    for key in whole:
        if cosine and key == "cosine":
            assert abs(small[key] - whole[key]) < 1e-12
        elif cosine and key == "worst":
            assert abs(small[key] - whole[key]) < 1e-9
        else:
            assert small[key] == whole[key], key


@pytest.mark.parametrize("metric,tolerance", [
    ("allclose", {"atol": 0.01, "rtol": 0.01}),
    ("max_abs", 0.01),
    ("max_rel", 0.01),
    ("exact", 0.0),
])
def test_every_metric_is_the_same_in_pieces(metric, tolerance):
    torch.manual_seed(7)
    ref = torch.randn(4, 9, dtype=torch.float32)
    out = ref + 0.003 * torch.randn_like(ref)
    out[1, 3] += 0.05  # one element outside every bound above
    out[2, 1] += 0.02
    whole = compare(torch, out, ref, metric, tolerance, chunk=1 << 30)
    pieces = compare(torch, out, ref, metric, tolerance, chunk=7)
    _same(pieces, whole)
    assert whole["elements"] == ref.numel()
    assert whole["mismatched"] >= 1


def test_a_task_bound_is_the_same_in_pieces_and_keeps_its_first_index():
    torch.manual_seed(11)
    ref = torch.randn(5, 7, dtype=torch.float32)
    out = ref.clone()
    out[3, 4] += 1.0
    out[4, 2] -= 1.0
    bound = 0.125 * (1.0 + ref.abs())
    whole = compare(torch, out, ref, "task", 1.0, limit=bound, chunk=1 << 30)
    pieces = compare(torch, out, ref, "task", 1.0, limit=bound, chunk=3)
    _same(pieces, whole)
    assert whole["reason"].endswith("first at flat index 25")
    assert whole["tolerance"] == pytest.approx(float(bound.min()))


def test_a_task_check_gets_the_stored_dtypes_and_the_result_is_unchanged():
    torch.manual_seed(13)

    def check(got, want):
        # a task check that needs float64 casts its own blocks (as the indexer's row-block check does)
        diff = (got.reshape(-1, 4).to(torch.float64) - want.reshape(-1, 4).to(torch.float64)).abs()
        worst = float(diff.max())
        return {"ok": worst <= 0.05, "reason": "" if worst <= 0.05 else "too wide", "worst": worst}

    ref = torch.randn(8, 4, dtype=torch.float32)
    out = ref + 0.01 * torch.randn_like(ref)
    whole = compare(torch, out, ref, "task", 0.05, check=check, chunk=1 << 30)
    pieces = compare(torch, out, ref, "task", 0.05, check=check, chunk=5)
    _same(pieces, whole)
    assert whole["ok"]


def test_non_finite_elements_fail_the_same_way_in_pieces():
    ref = torch.tensor([[1.0, float("inf"), float("nan")], [2.0, 3.0, 4.0]])
    out = ref.clone()
    out[1, 0] = float("nan")
    whole = compare(torch, out, ref, "allclose", {"atol": 1.0, "rtol": 1.0}, chunk=1 << 30)
    pieces = compare(torch, out, ref, "allclose", {"atol": 1.0, "rtol": 1.0}, chunk=1)
    _same(pieces, whole)
    assert not whole["ok"] and "non-finite" in whole["reason"]
    assert whole["mismatched"] == 1 and whole["elements"] == ref.numel()
    out2 = ref.clone()
    out2[0, 1] = 1.0
    whole2 = compare(torch, out2, ref, "allclose", {"atol": 1.0, "rtol": 1.0}, chunk=1 << 30)
    pieces2 = compare(torch, out2, ref, "allclose", {"atol": 1.0, "rtol": 1.0}, chunk=1)
    _same(pieces2, whole2)
    assert not whole2["ok"]


def test_cosine_is_the_same_in_pieces():
    torch.manual_seed(17)
    ref = torch.randn(33, dtype=torch.float64)
    out = ref + 0.01 * torch.randn_like(ref)
    whole = compare(torch, out, ref, "cosine", 0.9999, chunk=1 << 30)
    pieces = compare(torch, out, ref, "cosine", 0.9999, chunk=4)
    _same(pieces, whole, cosine=True)
    assert whole["ok"]


def test_an_empty_output_compares():
    ref = torch.zeros(0, dtype=torch.float32)
    out = torch.zeros(0, dtype=torch.float32)
    whole = compare(torch, out, ref, "allclose", {"atol": 0.0, "rtol": 0.0}, chunk=1 << 30)
    pieces = compare(torch, out, ref, "allclose", {"atol": 0.0, "rtol": 0.0}, chunk=1)
    _same(pieces, whole)
    assert whole["ok"] and whole["elements"] == 0


def test_the_default_piece_is_bounded():
    assert CHUNK_ELEMENTS * 8 <= (1 << 30)
