"""Check the BF16 seam the current DeepSeek task actually times, including the carried pre gate."""

import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1] / "tasks" / "mhc.bf16.prefill.deepseek-v4.1-flash"


@pytest.fixture(scope="module")
def mhc():
    spec = importlib.util.spec_from_file_location("mhc_task", ROOT / "task.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_timed_shapes_have_a_reference_for_every_output(mhc):
    task = json.loads((ROOT / "task.json").read_text())
    rows = {s["id"]: s for s in task["shapes"]["visible"]}
    assert task["shapes"]["timed"]
    for name in task["shapes"]["timed"]:
        shape = rows[name]
        # Q=2 would add two raw outputs. They need their own check before admission.
        assert not mhc.problem(shape)["mx"]
        assert set(mhc.output_specs(shape)).isdisjoint({"q", "scale"})
        probe = dict(shape, M=2)
        inputs = mhc.make_inputs(probe, 11, "cpu")
        assert mhc.reference(inputs, probe).keys() == mhc.output_specs(probe).keys()


@pytest.mark.parametrize("post", [True, False])
def test_seam_uses_carried_pre_gate(mhc, post):
    shape = dict(M=2, P=1 if post else 2, H=5120, Q=1, dtype="bf16")
    inp = mhc.make_inputs(shape, 811, "cpu")
    # Make the incoming gate select a known stream. Changing it must change the
    # collapsed output while leaving the gates computed for the next seam alone.
    outputs = []
    for selected in (0, 3):
        x = dict(inp, pre_in=torch.zeros_like(inp["pre_in"]))
        x["pre_in"][:, selected] = 1
        streams = x["residual"].float()
        if post:
            streams = (x["comb_in"].transpose(1, 2) @ streams
                       + x["post_in"][:, :, None] * x["y"].float()[:, None, :])
        carried = streams[:, selected]
        want = carried / (carried.square().mean(-1, keepdim=True) + mhc.NORM_EPS).sqrt() * x["norm_w"].float()
        ref = mhc.reference(x, shape)
        torch.testing.assert_close(ref["out"], want, rtol=2e-5, atol=2e-6)
        if post:
            torch.testing.assert_close(ref["residual"], streams)
        out = {k: torch.full(size, float("nan"), dtype=dtype)
               for k, (size, dtype) in mhc.output_specs(shape).items()}
        mhc.torch_eager(x, out, shape)
        tol = json.loads((ROOT / "task.json").read_text())["tolerance"]["values"]["bf16"]
        for key in ref:
            torch.testing.assert_close(out[key].float(), ref[key].float(), **tol)
        outputs.append(ref)
    for key in ("pre", "post", "comb"):
        assert torch.equal(outputs[0][key], outputs[1][key])
    assert not torch.allclose(outputs[0]["out"], outputs[1]["out"], **tol)
