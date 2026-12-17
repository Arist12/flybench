"""FlyDSL kernels/gemm/mxfp8_gemm_8wave.py (8-wave MXFP8 GEMM, 256x256 tile, gfx950).

Runs FlyDSL's own MXFP8 8-wave launcher at the flybench gemm.mxfp8.deepseek-v4.1-flash production
shapes, reusing that task's input quantiser, fp32 reference and RMS-scaled bound.

The launcher ABI changed in v0.6.0 (rewritten kernel, #1546/#1571): the 0.5.x launcher is
(A, B_T, C, A_scale, B_scale, M, N, stream); the 0.6.0 launcher adds `ldc` before `stream`.
The adapter inspects the launcher signature and fills the argument list accordingly.
"""
from __future__ import annotations

import inspect
import time

import torch

from . import common

NAME = "flydsl.gemm.mxfp8_8wave"
TASK = "gemm.mxfp8.deepseek-v4.1-flash"


def _param_names(launch):
    """Real parameter names of a @flyc.jit launcher (its _sig is resolved lazily; __call__ is *args)."""
    getters = []
    if getattr(launch, "_sig", None) is not None:
        getters.append(lambda: list(launch._sig.parameters))
    if getattr(launch, "func", None) is not None:
        getters.append(lambda: list(inspect.signature(launch.func).parameters))
    getters.append(lambda: list(inspect.signature(launch).parameters))
    for getter in getters:
        try:
            names = getter()
        except Exception:  # noqa: BLE001
            continue
        if names and names != ["args", "kwargs"]:
            return names
    return []


class Case:
    reps = 1
    contention = None
    flush_mb = 256

    def __init__(self, src: str, tree: str, spec: dict):
        self.src = src
        self.spec = spec
        self.task = common.load_task_module(src, TASK)
        if "M" in spec and "N" in spec and "K" in spec:
            self.shape = {"id": spec["id"], "M": int(spec["M"]), "N": int(spec["N"]), "K": int(spec["K"]),
                          "dtype": spec.get("dtype", "fp8")}
            self.M, self.N, self.K = self.task.problem(self.shape)  # the task rounds M/N to 256 and K to 256
        else:
            self.shape = common.shape_by_id(src, TASK, spec["id"])
            self.M, self.N, self.K = self.task.problem(self.shape)
        self.tol = common.tolerance_for(src, TASK, self.shape.get("dtype", "fp8"))
        self.dev = torch.device("cuda")
        self.meta = {
            "kernel": NAME,
            "flydsl_file": "kernels/gemm/mxfp8_gemm_8wave.py",
            "entry": "compile_mxfp8_gemm_8w",
            "shape_id": spec["id"],
            "task_source": TASK,
            "M": self.M, "N": self.N, "K": self.K,
            "dtype": self.shape.get("dtype", "fp8"),
            "tile": "256x256 (8-wave, waves_per_eu=2)",
            "tolerance": self.tol,
        }
        self.launch = None
        self.params = []
        self.inputs = None
        self.outputs = None
        self.ref = None
        self.bound = None
        self._args = None

    def _args_for(self, inputs, outputs):
        a = inputs["a"].view(torch.int8).reshape(-1)
        b = inputs["b"].view(torch.int8).reshape(-1)
        c = outputs["c"].reshape(-1)
        sa = inputs["sa"].reshape(-1)
        sb = inputs["sb"].reshape(-1)
        args = [a, b, c, sa, sb, self.M, self.N]
        if "ldc" in self.params:
            args.append(self.N)  # row-major C leading dimension
        args.append(torch.cuda.current_stream())
        return tuple(args)

    def compile(self) -> float:
        t0 = time.perf_counter()
        inputs = self.task.make_inputs(self.shape, 0, "cuda")
        outputs = {n: torch.zeros(sz, dtype=dt, device="cuda")
                   for n, (sz, dt) in self.task.output_specs(self.shape).items()}
        if self.launch is None:
            self.launch = self.task.prepare(self.shape, inputs, outputs)
            self.params = _param_names(self.launch)
        self.launch(*self._args_for(inputs, outputs))
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        self.inputs = self.task.make_inputs(self.shape, int(seed), "cuda")
        self.outputs = {n: torch.zeros(sz, dtype=dt, device="cuda")
                        for n, (sz, dt) in self.task.output_specs(self.shape).items()}
        self.ref = self.task.reference(self.inputs, self.shape)["c"]
        self.bound = self.task.bound("c", self.ref, self.tol, self.inputs, self.shape)
        self._args = self._args_for(self.inputs, self.outputs)

    def call(self):
        self.launch(*self._args)

    def check(self):
        return common.whole_check(self.outputs["c"], self.ref, self.bound)


def build(src: str, tree: str, spec: dict):
    return Case(src, tree, spec)
