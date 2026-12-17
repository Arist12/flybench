"""aiter's FlyDSL copy production calls: kernels/aiter/gemm_a8w8_blockscale.py (8-wave blockscale FP8).

The aiter tree is the pinned snapshot flybench 0.1.0 carries (aiter 7a8a0a37, kernels/aiter/*); the FlyDSL
release under test provides its compiler/runtime. Production shape from gemm.fp8-b128.mimo-v2.6-flash.
"""
from __future__ import annotations

import time

import torch

from . import common

NAME = "aiter.gemm_a8w8_blockscale"
TASK = "gemm.fp8-b128.mimo-v2.6-flash"


class Case:
    reps = 1
    contention = None
    flush_mb = 256

    def __init__(self, src: str, tree: str, spec: dict):
        self.src = src
        self.spec = spec
        self.task = common.load_task_module(src, TASK)
        self.shape = common.shape_by_id(src, TASK, spec["id"])
        self.M, self.N, self.K, self.preshuffled = self.task.problem(self.shape)
        self.tol = common.tolerance_for(src, TASK, self.shape["dtype"])
        self.dev = torch.device("cuda")
        self.meta = {
            "kernel": NAME,
            "flydsl_file": "kernels/aiter/kernels/gemm_a8w8_blockscale_8wave.py",
            "entry": "kernels.aiter.gemm_a8w8_blockscale.run_gemm_a8w8_blockscale",
            "shape_id": spec["id"],
            "task_source": TASK,
            "M": self.M, "N": self.N, "K": self.K, "layout": 2 if self.preshuffled else 1,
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
        self.prepared = self.task.prepare(self.shape, inputs, outputs)
        self.task.run(self.prepared, inputs, outputs, self.shape)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        self.inputs = self.task.make_inputs(self.shape, int(seed), "cuda")
        self.outputs = {n: torch.zeros(sz, dtype=dt, device="cuda")
                        for n, (sz, dt) in self.task.output_specs(self.shape).items()}
        self.ref = self.task.reference(self.inputs, self.shape)["out"]
        self.bound = self.task.bound("out", self.ref, self.tol, self.inputs, self.shape)

    def call(self):
        self.task.run(self.prepared, self.inputs, self.outputs, self.shape)

    def check(self):
        return common.whole_check(self.outputs["out"], self.ref, self.bound)


def build(src: str, tree: str, spec: dict):
    return Case(src, tree, spec)
