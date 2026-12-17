"""The GPU MODE tolerance ladder (RULES D11): family bases, the 1e-2 -> 2e-2 -> 5e-2 -> 1e-1 ladder, and the stop."""
import pytest

from flybench import tolerance


@pytest.mark.parametrize(("task_id", "family", "base"), [
    ("gemm.bf16.glm-5.3", "gemm", 1e-2),
    ("bmm.mxfp8.deepseek-v4.1-flash", "gemm", 1e-2),
    ("moe.fp8-b128.glm-5.3-flash", "moe", 5e-2),
    ("moe.a16w4.minimax-m3.1-flash", "moe", 5e-2),
    ("rmsnorm.bf16.glm-5.3", "norm", 1e-2),
    ("mla-sparse.fp8.decode.glm-5.3", "attention", 1e-1),
    ("mdla.bf16.decode.x", "attention", 2e-2),
])
def test_family_bases_are_gpu_modes(task_id, family, base):
    assert tolerance.base_level(task_id, family) == base


def test_ladder_moves_up_from_the_family_value_and_stops():
    assert tolerance.ladder("gemm.bf16.glm-5.3", "gemm") == (1e-2, 2e-2, 5e-2, 1e-1)
    assert tolerance.next_level("gemm.bf16.glm-5.3", "gemm", 1e-2) == 2e-2
    assert tolerance.next_level("gemm.bf16.glm-5.3", "gemm", 1e-1) is None
    assert tolerance.ladder("moe.fp8-b128.x", "moe") == (5e-2, 1e-1)
    assert tolerance.next_level("moe.fp8-b128.x", "moe", 5e-2) == 1e-1
    assert tolerance.next_level("moe.fp8-b128.x", "moe", 1e-1) is None


def test_index_outputs_keep_the_exact_set_check():
    assert tolerance.family_of("topk.f32.decode.glm-5.3", "attention") == "exact"
    with pytest.raises(ValueError):
        tolerance.base_level("topk.f32.decode.glm-5.3", "attention")


def test_record_carries_the_level_and_its_ladder():
    rec = tolerance.record("gemm.bf16.x", "gemm", 2e-2, ["bf16"], evidence="job j-1")
    assert rec["level"] == 2e-2 and rec["base"] == 1e-2 and rec["family"] == "dense_gemm"
    assert rec["values"]["bf16"] == {"atol": 2e-2, "rtol": 2e-2} and "job j-1" in rec["source"]
