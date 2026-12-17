#!/usr/bin/env python3
"""Vendor aiter main's ops/flydsl kernels into a FlyDSL tree as `kernels/aiter_main`.

aiter ships production's FlyDSL kernels under aiter/ops/flydsl/ and imports them as
`aiter.ops.flydsl.*`; the flybench release image does not install aiter. This copies aiter's
ops/flydsl tree (plus the runtime modules the kernels import) into `<tree>/kernels/aiter_main/`,
rewriting the aiter imports onto the copy and a small compat module, the way flybench's
`aiter-flydsl-*` patch does for aiter 7a8a0a37.
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

# aiter files copied under kernels/aiter_main/ (relative to aiter/).
DEPS = [
    "aot/flydsl/aot_launch.py",
    "aot/flydsl/aot_cache.py",
    "aot/flydsl/sources.py",
    "jit/utils/chip_info.py",
    "jit/utils/hip_runtime.py",
    "jit/utils/lds_capacity.py",
    "utility/graph_alloc.py",
    "utility/mx_types.py",
]

IMPORT_MAP = [
    (r"from aiter\.ops\.flydsl\.", "from kernels.aiter."),
    (r"from aiter\.ops\.flydsl import ", "from kernels.aiter import "),
    (r"import aiter\.ops\.flydsl\.([\w.]+) as (\w+)", r"import kernels.aiter.\1 as \2"),
    (r"from aiter\.aot\.flydsl\.aot_launch import ", "from kernels.aiter.aot_launch import "),
    (r"from aiter\.aot\.flydsl\.aot_cache import ", "from kernels.aiter.aot_cache import "),
    (r"from aiter\.aot\.flydsl\.sources import ", "from kernels.aiter._deps.aot.flydsl.sources import "),
    (r"from aiter\.jit\.utils\.chip_info import ", "from kernels.aiter._compat import "),
    (r"from aiter\.jit\.utils\.hip_runtime import ", "from kernels.aiter._deps.jit.utils.hip_runtime import "),
    (r"from aiter\.jit\.utils\.lds_capacity import ", "from kernels.aiter._deps.jit.utils.lds_capacity import "),
    (r"from aiter\.utility\.graph_alloc import ", "from kernels.aiter._deps.utility.graph_alloc import "),
    (r"from aiter\.utility\.mx_types import ", "from kernels.aiter._deps.utility.mx_types import "),
    (r"from aiter\.utility import dtypes", "from kernels.aiter._compat import dtypes"),
    (r"from aiter import dtypes", "from kernels.aiter._compat import dtypes"),
    (r"from aiter import logger", "from kernels.aiter._compat import logger"),
    (r"from aiter\.jit\.core import ([^\n]+)", r"from kernels.aiter._stubs import \1"),
    (r"from aiter\.ops\.enum import ([^\n]+)", r"from kernels.aiter._stubs import \1"),
    (r"from aiter\.jit\.utils\.build_targets import ([^\n]+)", r"from kernels.aiter._stubs import \1"),
    (r"from aiter\.jit\.utils\.torch_guard import ([^\n]+)", r"from kernels.aiter._stubs import \1"),
    (r"from \.\.\.jit\.utils\.chip_info import ", "from kernels.aiter._compat import "),
    (r"from \.\.\.\.jit\.utils\.chip_info import ", "from kernels.aiter._compat import "),
    (r"from \.\.\.jit\.utils\.lds_capacity import ", "from kernels.aiter._deps.jit.utils.lds_capacity import "),
    (r"from \.\.\.jit\.core import ([^\n]+)", r"from kernels.aiter._stubs import \1"),
    (r"from \.\.\.jit\.utils\.torch_guard import ([^\n]+)", r"from kernels.aiter._stubs import \1"),
    (r"from aiter\.utility\.dtypes import ([^\n]+)", r"from kernels.aiter._compat import \1"),
    (r"from aiter import ActivationType, QuantType, dtypes, logger", "from kernels.aiter._compat import ActivationType, QuantType, dtypes, logger"),
    (r"import aiter\.ops\.flydsl[^\n]*", "import kernels.aiter  # noqa: F401"),
    (r"^(\s*)import aiter\s*[^\n]*", r"\1import kernels.aiter as aiter"),
    (r"from aiter\.[\w.]+ import \(", "from kernels.aiter._stubs import ("),
    (r"from aiter import \(", "from kernels.aiter._stubs import ("),
    # generic fallback: any other aiter import becomes a stub name
    (r"from aiter\.[\w.]+ import ([^\n(]+)", r"from kernels.aiter._stubs import \1"),
    (r"from aiter import ([^\n(]+)", r"from kernels.aiter._stubs import \1"),
]

COMPAT = '''# SPDX-License-Identifier: MIT
"""Names aiter's FlyDSL files import from the rest of aiter (aiter.logger, dtypes, chip_info)."""
import functools
import logging
import os
import types

import torch

logger = logging.getLogger("aiter")


def _arch() -> str:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0].lower()


def _fp8():
    if torch.version.hip is None or not torch.cuda.is_available():
        return torch.uint8
    return torch.float8_e4m3fnuz if _arch() == "gfx942" else torch.float8_e4m3fn


fp8_e8m0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
dtypes = types.SimpleNamespace(
    fp4x2=getattr(torch, "float4_e2m1fn_x2", torch.uint8), fp8=_fp8(), fp8_e8m0=fp8_e8m0, fp16=torch.float16,
    bf16=torch.bfloat16, fp32=torch.float32, i8=torch.int8, u8=torch.uint8, i16=torch.int16, i32=torch.int32,
    u32=torch.uint32, i64=torch.int64, u64=torch.uint64)
MxDtypeInt = int
MxScaleRoundModeInt = int


@functools.lru_cache(maxsize=1)
def get_cu_num() -> int:
    return int(os.environ.get("CU_NUM", "0")) or torch.cuda.get_device_properties(0).multi_processor_count


@functools.lru_cache(maxsize=1)
def get_gfx() -> str:
    archs = os.environ.get("GPU_ARCHS", "native")
    return _arch() if archs == "native" else archs.split(";")[-1]


@functools.lru_cache(maxsize=1)
def get_gfx_runtime() -> str:
    return _arch()


def get_lds_capacity_bytes(gfx: str | None = None) -> int:
    g = gfx or get_gfx_runtime()
    return 163840 if str(g).startswith("gfx95") else 65536


def is_gfx1250_family(*_a, **_k) -> bool:
    return False


def get_cu_num_device(device_index=None) -> int:
    return int(os.environ.get("CU_NUM", "0")) or torch.cuda.get_device_properties(
        device_index if device_index is not None else torch.cuda.current_device()).multi_processor_count


def get_cdna4_num_xcds(*_a, **_k) -> int:
    return 8


def get_num_xcds(*_a, **_k) -> int:
    return 8


def get_gfx_runtime_for_device(device_index=None) -> str:
    return _arch()


def _get_pci_chip_id(*_a, **_k):
    return None


MI325X_CHIP_IDS = frozenset()


class ActivationType:
    Silu = 1
    Gelu = 2
    Swiglu = 3
    SwigluBias = 4
    SiluBias = 5


class QuantType:
    No = 0
    PerTensor = 1
    PerToken = 2
    Per1x32 = 3
'''

STUBS = '''# SPDX-License-Identifier: MIT
"""Stand-ins for the aiter modules the vendored FlyDSL kernels import but do not need on gfx950."""
import types as _types
import torch

AITER_CONFIGS = _types.SimpleNamespace(get=lambda *a, **k: None)


class ActivationType:
    Silu = 1
    Gelu = 2
    Swiglu = 3
    SwigluBias = 4
    SiluBias = 5


class QuantType:
    No = 0
    PerTensor = 1
    PerToken = 2
    Per1x32 = 3


fp8_e8m0 = getattr(torch, "float8_e8m0fnu", torch.uint8)


def __getattr__(name):
    """Any other aiter name: a no-op callable (only reached on paths this sweep does not run)."""
    def _missing(*_a, **_k):
        raise NotImplementedError(f"aiter stub {name}")
    return _missing


def is_gfx1250_family(*_a, **_k):
    return False


def torch_compile_guard(*_a, **_k):
    def deco(fn):
        return fn
    return deco
'''

INIT = '''# SPDX-License-Identifier: MIT
"""aiter main ops/flydsl kernels vendored into the FlyDSL tree (see vendor_aiter_main.py)."""
import os

os.environ.setdefault("AITER_FLYDSL_AOT_CACHE", "0")
'''


def rewrite(text: str) -> str:
    for pat, repl in IMPORT_MAP:
        text = re.sub(pat, repl, text, flags=re.M)
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aiter-src", required=True, help="aiter checkout at the commit under test")
    ap.add_argument("--dst", required=True, help="<tree>/kernels/aiter_main")
    ap.add_argument("--files", default=None, help="optional subdir list under aiter/ops/flydsl (default all)")
    a = ap.parse_args()
    src = Path(a.aiter_src)
    dst = Path(a.dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    n = 0
    op_src = src / "aiter" / "ops" / "flydsl"
    for f in sorted(op_src.rglob("*")):
        if not f.is_file() or f.suffix != ".py":
            continue
        rel = f.relative_to(op_src)
        d = dst / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text(rewrite(f.read_text()))
        n += 1
    for rel in DEPS:
        s = src / "aiter" / rel
        if not s.exists():
            continue
        if rel.startswith("aot/flydsl/"):
            d = dst / "_deps" / rel
            if rel.endswith("aot_launch.py"):
                (dst / "aot_launch.py").write_text(rewrite(s.read_text()))
            elif rel.endswith("aot_cache.py"):
                (dst / "aot_cache.py").write_text(rewrite(s.read_text()))
        else:
            d = dst / "_deps" / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text(rewrite(s.read_text()))
        n += 1
    (dst / "_compat.py").write_text(COMPAT)
    (dst / "_stubs.py").write_text(STUBS)
    (dst / "__init__.py").write_text(INIT)
    for mod in ("_deps", "_deps/aot", "_deps/aot/flydsl", "_deps/jit", "_deps/jit/utils", "_deps/utility"):
        p = dst / mod
        p.mkdir(parents=True, exist_ok=True)
        if not (p / "__init__.py").exists():
            (p / "__init__.py").write_text("")
    print(f"vendored {n} files into {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
