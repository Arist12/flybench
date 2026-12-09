"""The GPU MODE tolerance ladder (RULES D11).

Every task starts at its family's tolerance in GPU MODE's AMD problems and, when either side of a shape misses it,
moves up the same ladder GPU MODE's problems use: 1e-2 -> 2e-2 -> 5e-2 -> 1e-1. A level is accepted only when both
production's side and the starting code pass on every shape and seed. Beyond 1e-1 a failing production side is
excluded as a bar (the starting code stands, reason recorded); a failing starting code is a task-layer bug or the
shape is dropped with its reason.

The evaluator itself only ever runs the task's frozen level (`task.json` `tolerance`); this module is the shared rule
the calibration writes and the catalog/brief read.
"""

from __future__ import annotations

#: GPU MODE's ladder, low to high (reference-kernels@5b8c7e9, problems/amd and amd_202602).
LEVELS = (1e-2, 2e-2, 5e-2, 1e-1)

#: Family bases (D11; RULES constants table).
BASES = {
    "dense_gemm": 1e-2,       # mxfp4-mm 2026: bf16/fp8/mxfp8/fp4 GEMM and BMM
    "moe_fp8_fp4": 5e-2,      # moe-mxfp4 2026: MoE stages with fp8/fp4 weights
    "moe_bf16": 1e-2,         # moe 2025: bf16/a16 MoE
    "attn_fp8_fp4": 1e-1,     # mixed-mla 2026: fp8/fp4-KV attention/MLA
    "attn_bf16": 2e-2,        # mla-decode 2025: bf16-KV attention/MLA
    "other": 1e-2,            # norms, mHC, GDN, KDA, indexer scores, sampling
}

#: The GPU MODE source each base cites.
SOURCES = {
    "dense_gemm": "mxfp4-mm 2026 (GPU MODE AMD): rtol = atol = 1e-2",
    "moe_fp8_fp4": "moe-mxfp4 2026 (GPU MODE AMD): fp8/fp4-weight MoE stages, rtol = atol = 5e-2",
    "moe_bf16": "moe 2025 (GPU MODE AMD): bf16/a16 MoE, rtol = atol = 1e-2",
    "attn_fp8_fp4": "mixed-mla 2026 (GPU MODE AMD): fp8/fp4-KV attention/MLA, rtol = atol = 1e-1",
    "attn_bf16": "mla-decode 2025 (GPU MODE AMD): bf16-KV attention/MLA, rtol = atol = 2e-2",
    "other": "GPU MODE recheck tolerance for other ops: rtol = atol = 1e-2",
}


def family_of(task_id: str, family: str | None = None) -> str:
    """The tolerance family of a task, from its id and its catalog family."""
    tid = task_id or ""
    fam = (family or "").lower()
    if tid.startswith("topk"):
        return "exact"
    if tid.startswith(("gemm.", "bmm.")):
        return "dense_gemm"
    if tid.startswith("moe"):
        if "a16w16" in tid:
            return "moe_bf16"        # bf16 weights through a16w16
        if "a16w4" in tid:
            return "moe_fp8_fp4"     # a16w4 in this release is MXFP4 weights (Muse)
        if ".bf16" in tid:
            return "moe_bf16"
        return "moe_fp8_fp4"
    if tid.startswith("indexer"):
        return "other"           # indexer scores: 1e-2, not the attention output rule
    if tid.startswith("mono."):
        return "attn_fp8_fp4"    # the monokernel contains fp4-KV QSA attention
    if fam in ("attention", "mla", "linear-attention"):
        if fam == "linear-attention":
            return "other"       # GDN/KDA: an op, not KV attention
        text = tid
        if any(mark in text for mark in ("fp8", "fp4", "nfp4", "mxfp4", "a8w4", "a4w4")):
            return "attn_fp8_fp4"
        return "attn_bf16"
    return "other"


def base_level(task_id: str, family: str | None = None) -> float:
    """The level a task starts at: its family's GPU MODE value."""
    fam = family_of(task_id, family)
    if fam == "exact":
        raise ValueError(f"{task_id}: index-output tasks keep their exact-set check, not a tolerance ladder")
    return BASES[fam]


def ladder(task_id: str, family: str | None = None) -> tuple[float, ...]:
    """The levels this task may use, starting at its family's base and moving up GPU MODE's ladder."""
    base = base_level(task_id, family)
    return tuple(level for level in LEVELS if level >= base)


def next_level(task_id: str, family: str | None = None, level: float | None = None) -> float | None:
    """The next level above `level`, or None when the ladder is exhausted (beyond 1e-1: exclude or fix)."""
    levels = ladder(task_id, family)
    if level is None:
        return levels[0]
    higher = [item for item in levels if item > level + 1e-12]
    return higher[0] if higher else None


def record(task_id: str, family: str | None, level: float, dtypes=(), *, evidence: str = "") -> dict:
    """The `tolerance` block task.json carries at a chosen level."""
    fam = family_of(task_id, family)
    return {
        "metric": "allclose",
        "values": {str(dtype): {"atol": level, "rtol": level} for dtype in (dtypes or ("__all__",))},
        "family": fam,
        "base": base_level(task_id, family),
        "level": level,
        "ladder": list(ladder(task_id, family)),
        "source": (f"{SOURCES[fam]}; tolerance ladder 1e-2 -> 2e-2 -> 5e-2 -> 1e-1, started at the family value"
                   + (f"; {evidence}" if evidence else "")),
    }
