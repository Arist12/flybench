"""aiter's FlyDSL copy production calls: kernels/aiter/kernels/gemm_a16w16_gfx950.py (A16W16 gfx950 GEMM).

Runs aiter 7a8a0a37's pinned copy of the kernel (in kernels/aiter/) under the FlyDSL release under test,
at gemm.bf16.deepseek-v4.1-flash production shapes and the task's production launch for the shape.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from . import common

NAME = "aiter.gemm_a16w16"
TASK = "gemm.bf16.deepseek-v4.1-flash"


class Case:
    reps = 1
    contention = None
    flush_mb = 256

    def __init__(self, src: str, tree: str, spec: dict):
        self.src = src
        self.spec = spec
        self.task = common.load_task_module(src, TASK)
        self.shape = common.shape_by_id(src, TASK, spec["id"])
        self.M, self.N, self.K = self.task.problem(self.shape)
        self.tol = common.tolerance_for(src, TASK, self.shape["dtype"])
        bars = json.loads((Path(src) / "tasks" / TASK / "bars.json").read_text())
        launch = (bars.get("shapes") or {}).get(spec["id"], {}).get("launch")
        self.launch = dict(launch) if isinstance(launch, dict) else {}
        self.dev = torch.device("cuda")
        self.meta = {
            "kernel": NAME,
            "flydsl_file": "kernels/aiter/kernels/gemm_a16w16_gfx950.py",
            "entry": "kernels.aiter.kernels.gemm_a16w16_gfx950.gemm_a16w16",
            "shape_id": spec["id"],
            "task_source": TASK,
            "M": self.M, "N": self.N, "K": self.K,
            "launch": self.launch,
            "tolerance": self.tol,
        }
        self.prepared = None
        self.inputs = None
        self.outputs = None
        self.ref = None
        self.bound = None

    def compile(self) -> float:
        t0 = time.perf_counter()
        inputs = self.task.make_inputs(self.shape, 0, "cuda")
        outputs = {n: torch.zeros(sz, dtype=dt, device="cuda")
                   for n, (sz, dt) in self.task.output_specs(self.shape).items()}
        self.prepared = self.task.prepare(self.shape, inputs, outputs, launch=dict(self.launch))
        self.task.run(self.prepared, inputs, outputs, self.shape)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        self.inputs = self.task.make_inputs(self.shape, int(seed), "cuda")
        self.outputs = {n: torch.zeros(sz, dtype=dt, device="cuda")
                        for n, (sz, dt) in self.task.output_specs(self.shape).items()}
        self.ref = self.task.reference(self.inputs, self.shape)["c"]
        self.bound = self.task.bound("c", self.ref, self.tol, self.inputs, self.shape)

    def call(self):
        self.task.run(self.prepared, self.inputs, self.outputs, self.shape)

    def check(self):
        return common.whole_check(self.outputs["c"], self.ref, self.bound)


def build(src: str, tree: str, spec: dict):
    return Case(src, tree, spec)
