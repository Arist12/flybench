"""FlyDSL kernels/gemm/gemm_a16w16_gfx950.py (gfx950 A16W16 GEMM, half-tile-interleaved HTI kernel).

Runs FlyDSL's own gemm_a16w16 at a flybench gemm.bf16.* production shape. The launch config is a
spec field: the HTI 64x64x64 2x2-wave config of FlyDSL#1502's reproducer (use_half_tile_interleaved)
or the production default ({}), so the same source gives ISA/perf (default) and the LDS-race check (HTI).
"""
from __future__ import annotations

import time

import torch

from . import common

NAME = "flydsl.gemm.a16w16_hti"
TASK_DEFAULT = "gemm.bf16.deepseek-v4.1-flash"


class Case:
    reps = 1
    contention = None
    flush_mb = 256

    def __init__(self, src: str, tree: str, spec: dict):
        self.src = src
        self.spec = spec
        self.task_id = spec.get("task", TASK_DEFAULT)
        self.task = common.load_task_module(src, self.task_id)
        if "M" in spec and "N" in spec and "K" in spec:
            self.shape = {"id": spec["id"], "M": int(spec["M"]), "N": int(spec["N"]), "K": int(spec["K"]),
                          "dtype": spec.get("dtype", "bf16")}
            self.M, self.N, self.K = int(spec["M"]), int(spec["N"]), int(spec["K"])
        else:
            self.shape = common.shape_by_id(src, self.task_id, spec["id"])
            self.M, self.N, self.K = self.task.problem(self.shape)
        self.tol = common.tolerance_for(src, self.task_id, self.shape["dtype"])
        self.launch = dict(spec.get("launch") or {})
        self.contention = spec.get("contention")
        self.reps = int(spec.get("reps", 1))
        self.flush_mb = int(spec.get("flush_mb", 256))
        self.dev = torch.device("cuda")
        self.meta = {
            "kernel": NAME,
            "flydsl_file": "kernels/gemm/gemm_a16w16_gfx950.py",
            "entry": "gemm_a16w16",
            "shape_id": spec["id"],
            "task_source": self.task_id,
            "M": self.M, "N": self.N, "K": self.K,
            "launch": self.launch,
            "use_half_tile_interleaved": bool(self.launch.get("use_half_tile_interleaved", False)),
            "tolerance": self.tol,
        }
        self.gemm = None
        self.inputs = None
        self.outputs = None
        self.ref = None
        self.bound = None

    def compile(self) -> float:
        from kernels.gemm.gemm_a16w16_gfx950 import gemm_a16w16

        self.gemm = gemm_a16w16
        t0 = time.perf_counter()
        inputs = self.task.make_inputs(self.shape, 0, "cuda")
        outputs = {n: torch.zeros(sz, dtype=dt, device="cuda")
                   for n, (sz, dt) in self.task.output_specs(self.shape).items()}
        self.gemm(inputs["a"], inputs["b"].t(), outputs["c"], user_kwargs=dict(self.launch),
                  stream=torch.cuda.current_stream(), layout="nt")
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        self.inputs = self.task.make_inputs(self.shape, int(seed), "cuda")
        self.outputs = {n: torch.zeros(sz, dtype=dt, device="cuda")
                        for n, (sz, dt) in self.task.output_specs(self.shape).items()}
        self.ref = self.task.reference(self.inputs, self.shape)["c"]
        self.bound = self.task.bound("c", self.ref, self.tol, self.inputs, self.shape)

    def call(self):
        self.gemm(self.inputs["a"], self.inputs["b"].t(), self.outputs["c"], user_kwargs=dict(self.launch),
                  stream=torch.cuda.current_stream(), layout="nt")

    def check(self):
        return common.whole_check(self.outputs["c"], self.ref, self.bound)


def build(src: str, tree: str, spec: dict):
    return Case(src, tree, spec)
