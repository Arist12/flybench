"""The generated documents: the coverage counts, the README's task table and well-formed figures."""

import xml.etree.ElementTree as ET

from fixtures import task_json, write_task

from flybench import catalog, report


def two_tasks(tmp_path):
    """The toy norm task (shapes from M1 and, for v1, also M2) and a toy GEMM task from M2."""
    norm = task_json()
    norm["shapes"]["provenance"] = {"v0": [{"model": "M1", "engine": "sglang", "recipe": "r1"}],
                                    "v1": [{"model": "M1", "engine": "sglang", "recipe": "r1"},
                                           {"model": "M2", "engine": "vllm", "recipe": "r2"}]}
    gemm = task_json(id="toygemm.bf16.prefill", family="gemm", title="toy GEMM")
    gemm["shapes"]["provenance"] = {shape: [{"model": "M2", "engine": "vllm"}] for shape in ("v0", "v1")}
    write_task(tmp_path, norm)
    write_task(tmp_path, gemm)
    return catalog.load_all(tmp_path / "tasks")


def test_coverage_counts_a_shared_shape_for_each_model_and_once_in_the_totals(tmp_path):
    data = report.coverage(two_tasks(tmp_path))
    assert data["families"] == ["gemm", "norm"] and data["models"] == ["M1", "M2"]
    assert data["cells"][("M1", "norm")][1] == 2 and data["cells"][("M2", "norm")][1] == 1
    assert data["rows"]["M2"] == [{"toygemm.bf16.prefill", "toynorm.bf16.prefill"}, 3]
    assert data["columns"]["norm"][1] == 2 and (data["tasks"], data["shapes"], data["shared"]) == (2, 4, 1)
    svg = report.coverage_svg(two_tasks(tmp_path))
    ET.fromstring(svg)
    assert "M1 and M2 share one Norm task: it counts in both rows and once in the totals." in svg


def test_the_readme_task_table_reads_the_example_task(tmp_path, monkeypatch):
    tasks = two_tasks(tmp_path)
    monkeypatch.setattr(report, "EXAMPLE_TASK", "toynorm.bf16.prefill")
    table = report.readme_task(tasks)
    assert "| part | rule | example: `toynorm.bf16.prefill` |" in table
    assert "| 2: 2 call sites × M 64, 128 |" in table
    assert "M1, M2 on SGLang, vLLM |" in table and "`kernels/norm/toy.py`" in table
    assert "production's FlyDSL kernel on 2 shapes" in table and "| 2e-2 (GPU MODE `test`) |" in table


def test_report_fills_the_readme_block_and_writes_well_formed_figures(tmp_path):
    two_tasks(tmp_path)
    (tmp_path / "README.md").write_text("# toy\n<!-- generated:task -->\nstale\n<!-- /generated:task -->\n")
    out = report.outputs(tmp_path)
    assert "stale" not in out["README.md"] and "| part | rule |" in out["README.md"]
    for name in ("pipeline", "coverage", "bar_sources", "opportunities"):
        ET.fromstring(out[f"docs/figures/{name}.svg"])
