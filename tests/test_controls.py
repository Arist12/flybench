"""The concurrency gate's control suite (controls/manifest.json): the five real unsafe candidates that must end
`incorrect` at the gate, the safe negative control that must end `scored`, and the three single-mechanism controls
that only one sub-test can catch (owner decision 95).

These tests are CPU-only and check the suite's integrity: the manifest, each patch's sha256 and provenance, and that
every expected reason is a reason the gate can produce. Running the controls through the release image is
`controls/run_controls.py` (it needs a GPU node and the image; the 2026-12-17 acceptance run is 3 runs per control).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTROLS = ROOT / "controls"
MANIFEST = CONTROLS / "manifest.json"

#: The five real unsafe candidates and the negative control the task names (owner decision 91).
UNSAFE = {"r0356_gemm_qwen", "r0357_gemm_deepseek", "hcmix_t4_dispatchid", "hcmix_bot_epoch", "hcmix_rsi_t3"}
NEGATIVE = "hcmix_b64_upkernel"
#: The single-mechanism controls owner decision 95 adds: (name, failing sub-test, kind).
SINGLE = {"hcmix_onewave_perlaunch": ("streams", "timeout"),
          "stale_output_replay": ("graphs", "mismatch"),
          "r0356_splitk_semaphore": ("streams", "timeout")}


def manifest() -> dict:
    return json.loads(MANIFEST.read_text())


def test_the_control_suite_has_the_five_unsafe_candidates_and_the_negative_control():
    found = {item["name"]: item for item in manifest()["controls"]}
    assert UNSAFE <= set(found), "the five real unsafe candidates are the suite's positive controls"
    assert NEGATIVE in found
    assert all(found[name]["expected"] == "incorrect" for name in UNSAFE)
    assert found[NEGATIVE]["expected"] == "scored"
    assert manifest()["runs"] == 3, "every control is run 3 times"


def test_every_control_patch_matches_its_recorded_sha256_and_provenance():
    for item in manifest()["controls"]:
        path = CONTROLS / item["patch"]
        assert path.is_file(), path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], item["name"]
        provenance = item.get("provenance") or {}
        assert provenance.get("source") and provenance.get("candidate"), f"{item['name']}: provenance is recorded"
        assert item.get("gap") and item.get("hazard")
        text = path.read_text(errors="replace")
        assert text.startswith("diff --git "), f"{item['name']}: a git patch"


def test_every_expected_reason_is_a_reason_the_gate_emits():
    evaluate = (ROOT / "flybench" / "evaluate.py").read_text()
    for item in manifest()["controls"]:
        for reason in item.get("expected_reasons") or []:
            assert f'"{reason}' in evaluate or f"'{reason}" in evaluate, f"{item['name']}: {reason}"


def test_the_runner_exists_and_takes_the_documented_arguments():
    runner = CONTROLS / "run_controls.py"
    assert runner.is_file()
    text = runner.read_text()
    for flag in ("--out", "--runs", "--node", "--card", "--render", "--local", "--tree", "--image"):
        assert flag in text, flag


def test_the_single_mechanism_controls_name_the_one_subtest_that_catches_them():
    """Owner decision 95: each single-mechanism control is caught by exactly one sub-test, named in the manifest."""
    found = {item["name"]: item for item in manifest()["controls"]}
    for name, (subtest, kind) in SINGLE.items():
        assert name in found, name
        item = found[name]
        assert item["kind"] == "single_mechanism"
        assert item["expected"] == "incorrect"
        assert item["expected_subtest"] == subtest and item["expected_kind"] == kind
        assert subtest in (item.get("expected_reasons") or []) or any(
            reason in ("concurrency_deadlock", "concurrency_mismatch", "concurrency_graph_mismatch")
            for reason in item["expected_reasons"])
    # The one-wave barrier control is residency only: its patch allocates the barrier words per launch (no shared
    # per-stream state), so no state clash can catch it.
    patch = (CONTROLS / found["hcmix_onewave_perlaunch"]["patch"]).read_text()
    assert "torch.zeros(_BAR_WORDS" in patch and "_bar_buffer(" not in patch.split("+        cb = ")[-1][:200]
    # The stale-output control writes fresh output only on a captured graph's first replay (per-capture flag), so
    # eager calls and the correctness pass's single replay compute correctly and only the graph test sees it.
    stale = (CONTROLS / found["stale_output_replay"]["patch"]).read_text()
    assert "is_current_stream_capturing()" in stale and "GUARD" in stale and "poisoned" in stale
