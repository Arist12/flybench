"""A task layer's call dimensions, probed for the brief without importing torch.

`task.json` holds production's raw shape values; `task.py::problem(shape)` is what the task layer actually calls the
kernel with, and it may round, cap or reinterpret a dimension (a GEMM's N/K to the kernel's granularity, an attention
task's row or pool counts). The brief reads the tuple-returning task layers by running this script in a separate
interpreter with a stub `torch`: `problem()` is pure Python, the stub only supplies the dtype constants the task module
reads at import, and no GPU is opened. The first line of `problem`'s docstring names a tuple return, `"(M, N, K)"` ->
positions `M`, `N`, `K`; a dict return is compared only where it stores a dimension under the table's own name
(case-insensitively), because its other keys do not always name the same dimension as the table's.

Run as `python -P flybench/call.py TASK_PY SHAPES_JSON`; prints `__flybench_call__` and `{shape_id: {name: value}}`
with the values that differ from the shape's own `task.json` value (the marker lets the brief ignore anything a task
layer prints).
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import types


class _Any:
    """Whatever a task module asks torch for at import time: a dtype constant, a module, a call."""

    def __init__(self, name: str = "torch"):
        object.__setattr__(self, "_name", name)

    def __getattr__(self, key: str):
        if key.startswith("__"):
            raise AttributeError(key)
        return _Any(f"{self._name}.{key}")

    def __call__(self, *args, **kwargs):
        return _Any(f"{self._name}()")

    def __getitem__(self, key):
        return _Any(f"{self._name}[]")

    def __iter__(self):
        return iter(())

    def __bool__(self):
        return False

    def __float__(self):
        return 0.0

    def __int__(self):
        return 0

    def __index__(self):
        return 0

    def __mul__(self, other):
        return self

    __rmul__ = __mul__
    __add__ = __mul__
    __radd__ = __mul__
    __sub__ = __mul__
    __rsub__ = __mul__
    __truediv__ = __mul__
    __rtruediv__ = __mul__
    __neg__ = lambda self: self

    def __eq__(self, other):
        return self is other

    def __hash__(self):
        return id(self)

    def __repr__(self):
        return self._name


class _Finfo:
    min = -3.4028234663852886e38
    max = 3.4028234663852886e38
    tiny = 1.1754943508222875e-38
    eps = 1.1920928955078125e-07


def _stub_torch() -> None:
    """A torch module with the dtype names task layers read at import; no tensor operation is provided."""
    torch = types.ModuleType("torch")
    torch.__path__ = []
    torch.__getattr__ = lambda key: _Any(f"torch.{key}")
    torch.finfo = lambda *args, **kwargs: _Finfo()
    sys.modules["torch"] = torch
    for name in ("nn", "nn.functional"):
        module = types.ModuleType(f"torch.{name}")
        module.__path__ = []
        module.__getattr__ = lambda key, prefix=name: _Any(f"torch.{prefix}.{key}")
        sys.modules[f"torch.{name}"] = module
        parent = torch
        for part in name.split(".")[:-1]:
            parent = getattr(parent, part)
        setattr(parent, name.split(".")[-1], module)


def _names(problem) -> list[str]:
    """The tuple positions `problem` documents on its first docstring line: `(M, N, K) ...` -> `["M", "N", "K"]`."""
    doc = (problem.__doc__ or "").strip().splitlines()
    match = re.match(r"^\(([^()]*)\)", doc[0]) if doc else None
    if not match:
        return []
    return [name.strip() for name in match.group(1).split(",") if name.strip()]


def _changes(problem, raw: dict) -> dict[str, object]:
    """The named scalar values `problem(raw)` changes; tuple positions come from its docstring, dict entries from a key
    of the table's own name (case-insensitively)."""
    names = _names(problem)
    try:
        value = problem(dict(raw))
    except Exception:
        return {}
    if isinstance(value, (tuple, list)) and names and len(value) == len(names):
        return {name: item for name, item in zip(names, value)
                if name in raw and isinstance(item, (int, float, str, bool)) and item != raw[name]}
    if isinstance(value, dict):
        changes = {}
        for name in raw:
            for key in (name, name.lower(), name.upper()):
                if key in value:
                    item = value[key]
                    if (isinstance(item, (int, float, str)) and not isinstance(item, bool)
                            and item != raw[name]):
                        changes[name] = item
                    break
        return changes
    return {}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print(f"usage: {sys.argv[0]} TASK_PY SHAPES_JSON", file=sys.stderr)
        return 2
    path, shapes_json = argv
    shapes = json.loads(shapes_json)
    _stub_torch()
    try:
        spec = importlib.util.spec_from_file_location("flybench_call_task", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        problem = getattr(module, "problem", None)
    except Exception:
        problem = None
    out: dict[str, dict[str, object]] = {}
    for shape_id, raw in shapes.items():
        if problem is None:
            break
        changes = _changes(problem, raw)
        if changes:
            out[shape_id] = changes
    print("__flybench_call__" + json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
