"""Compile-only LLVM codegen probe for FlyDSL#1617 (mori ag_gemm plain 8-wave FP8 GEMM).

The 8-wave FP8 GEMM of ROCm/mori's ag_gemm op (256x256x128 tile, 8 waves, K=7168 unrolled, 1792 MFMAs,
1344 ds_read_b128) is compiled to gfx950 ISA by the FlyDSL wheel under test with its bundled LLVM
(`gpu-module-to-binary{format=isa}`), exactly the reproducer attached to FlyDSL#1617. No GPU is needed.
The module is the public reproducer from the issue (gist yangyuhuiling/8b207bd8, attribution in README).

Signal: .vgpr_spill_count / .private_segment_fixed_size / scratch_load|store / s_waitcnt / base VGPRs.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

NAME = "flydsl.compiler.ag_gemm_mlir_probe"


def _meta(isa: str, key: str):
    m = re.search(rf"\.{key}:\s+(\d+)", isa)
    return int(m.group(1)) if m else None


def parse_isa(isa: str) -> dict:
    lines = [l.split(";")[0].strip() for l in isa.splitlines()]
    ins = [l for l in lines if l and not l.startswith(".") and not l.endswith(":")]
    waits = [l for l in ins if l.startswith("s_waitcnt")]
    bases = {m.group(1) for l in ins for m in [re.match(r"ds_read_b128 v\[\d+:\d+\], (v\d+)", l)] if m}
    return {
        "kernel": next((re.search(r"\.amdhsa_kernel\s+(\S+)", isa).group(1)
                        for _ in [0] if re.search(r"\.amdhsa_kernel\s+(\S+)", isa)), "mori_ag_gemm_plain_8w_256x256x128_k7168_n6400_ml512_w8_c1_r0"),
        "vgpr": _meta(isa, "vgpr_count"),
        "agpr": _meta(isa, "agpr_count"),
        "vgpr_spill": _meta(isa, "vgpr_spill_count"),
        "private_bytes": _meta(isa, "private_segment_fixed_size"),
        "sgpr": _meta(isa, "sgpr_count"),
        "instrs": len(ins),
        "v_mfma": sum(1 for l in ins if l.startswith("v_mfma")),
        "ds_read_b128": sum(1 for l in ins if l.startswith("ds_read_b128")),
        "ds_read_b128_bases": len(bases),
        "scratch_loads": sum(1 for l in ins if l.startswith("scratch_load")),
        "scratch_stores": sum(1 for l in ins if l.startswith("scratch_store")),
        "s_waitcnt": len(waits),
        "s_waitcnt_lgkmcnt0": sum(1 for w in waits if "lgkmcnt(0)" in w),
        "s_waitcnt_vmcnt0": sum(1 for w in waits if "vmcnt(0)" in w),
        "buffer_load_dwordx4": sum(1 for l in ins if l.startswith("buffer_load_dwordx4")),
    }


class Case:
    probe = True
    reps = 1
    contention = None
    flush_mb = 0

    def __init__(self, src: str, tree: str, spec: dict):
        self.spec = spec
        self.mlir = Path(__file__).resolve().parent.parent / spec["mlir"]
        self.meta = {
            "kernel": NAME,
            "flydsl_file": "mori ag_gemm plain 8-wave FP8 (MLIR module from FlyDSL#1617)",
            "entry": "gpu-module-to-binary{format=isa}",
            "shape_id": spec.get("id", "ag_gemm_plain_gfx950"),
            "task_source": "FlyDSL#1617 reproducer gist yangyuhuiling/8b207bd8",
            "tolerance": None,
            "compile_only": True,
        }
        self.isa_rows = []

    def compile(self) -> float:
        import flydsl
        from flydsl._mlir import ir
        from flydsl._mlir.passmanager import PassManager

        raw = self.mlir.read_text()
        legacy = re.sub(r"(rocdl\.make\.buffer\.rsrc [^:\n]*): <(\d+)>, i64 to <(\d+)>", r"\1: <\2> to <\3>", raw)
        legacy = re.sub(r"(llvm\.(?:load|store) [^<\n]*?) <alignment = (\d+)>", r"\1 {alignment = \2 : i64}", legacy)
        t0 = time.perf_counter()
        asm = None
        last_err = None
        for text in (raw, legacy):
            try:
                with ir.Context():
                    module = ir.Module.parse(text)
                    PassManager.parse('builtin.module(gpu-module-to-binary{format=isa opts="" section= toolkit=""})').run(
                        module.operation)
                    asm = module.operation.get_asm(enable_debug_info=False)
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        if asm is None:
            raise last_err
        body = asm[asm.index('assembly = "') + len('assembly = "'):]
        isa = re.sub(r"\\([0-9A-Fa-f]{2})", lambda m: chr(int(m.group(1), 16)), body[: body.index('"')])
        self._isa_text = isa
        self.isa_rows = [parse_isa(isa)]
        return time.perf_counter() - t0

    def new_inputs(self, seed: int):
        pass

    def call(self):
        pass

    def check(self):
        return 0, 0.0, 0.0


def build(src: str, tree: str, spec: dict):
    return Case(src, tree, spec)
