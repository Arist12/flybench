"""mhc.bf16.prefill's MXFP8 check (mhc-q-tie): the raw (exponent byte, e4m3 code) against tie bands driven by
the fp32 pre-quant reference and its upstream bound E(t'). Runs where torch is installed (CPU is enough)."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

TASK = Path(__file__).resolve().parent.parent / "tasks" / "mhc.bf16.prefill.deepseek-v4.1-flash" / "task.py"


@pytest.fixture()
def mhc(monkeypatch):
    spec = importlib.util.spec_from_file_location("mhc_task", TASK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # a fixed upstream budget e_out(t') = 4 t' |y| / t (affine in t'), and H = 64: two 32-groups per row
    monkeypatch.setattr(module, "problem", lambda shape: {"H": 64, "T": 2, "post": False, "mx": True})
    monkeypatch.setattr(module, "_calibrated_t", lambda: 1e-3)
    return module


def _encode(mhc, y):
    q, e = mhc.ue8m0_quant(y.to(torch.bfloat16))
    return q.view(torch.uint8), e


def _need(mhc, y, q, e, monkeypatch, scale=4.0):
    monkeypatch.setattr(mhc, "_out_error", lambda inputs, shape, tp: scale * tp * y.abs() / 1e-3 * 1e-3)
    return mhc._q_required(q, e, y, {}, {"id": "s"})


def test_production_encoding_passes_and_a_coarsened_block_or_rounding_fails(mhc, monkeypatch):
    torch.manual_seed(0)
    y = torch.randn(2, 64, dtype=torch.float64) * torch.tensor([1.0] * 32 + [37.0] * 32, dtype=torch.float64)
    q, e = _encode(mhc, y)
    assert float(_need(mhc, y, q, e, monkeypatch).max()) <= 1.0, "production's own rule meets its bands"
    # one scale per 64 values (the larger group's for both halves): the small group's codes lose precision
    coarse = e.clone()
    coarse[:, 0] = coarse[:, 1]
    g = y.view(2, 2, 32) / torch.exp2(coarse.double() - 127).unsqueeze(-1)
    q64 = g.clamp(-448, 448).to(torch.float8_e4m3fn).view(2, 64).view(torch.uint8)
    assert float(_need(mhc, y, q64, coarse, monkeypatch).max()) > 1.15
    # an e8m0 rounding choice off the boundary (floor instead of ceil): the exponent byte one below
    floor = e.clone()
    floor -= 1
    assert float(_need(mhc, y, q, floor, monkeypatch).max()) > 1.15


def test_a_code_across_an_rne_midpoint_within_the_upstream_bound_passes(mhc, monkeypatch):
    y = torch.ones(2, 64, dtype=torch.float64)
    y[:, 0] = y[:, 32] = 448.0                # each group's amax 448: scale 2^0, codes are the values themselves
    y[0, 5] = 1.0 + 2.0 ** -4 * (1 + 1e-6)   # just past the midpoint between 1.0 and 1.125 (e4m3 step 2^-3)
    q, e = _encode(mhc, y)
    flipped = q.clone()
    flipped[0, 5] = torch.tensor([1.0]).to(torch.float8_e4m3fn).view(torch.uint8)  # the neighbouring code
    need = _need(mhc, y, flipped, e, monkeypatch, scale=1e-3)
    assert float(need[5]) <= 1.0, "within E(t) of the midpoint: both neighbours are valid"
    far = flipped.clone()
    far[0, 7] = torch.tensor([1.25]).to(torch.float8_e4m3fn).view(torch.uint8)       # two steps from 1.0
    assert float(_need(mhc, y, far, e, monkeypatch, scale=1e-3)[7]) > 1.15


def test_a_nan_code_or_exponent_byte_255_fails(mhc, monkeypatch):
    y = torch.ones(2, 64, dtype=torch.float64)
    q, e = _encode(mhc, y)
    nan = q.clone()
    nan[1, 3] = 0x7F
    assert torch.isnan(_need(mhc, y, nan, e, monkeypatch)[64 + 3])
    bad = e.clone()
    bad[0, 1] = 255
    assert torch.isnan(_need(mhc, y, q, bad, monkeypatch)[40])
