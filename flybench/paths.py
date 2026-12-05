"""Where the evaluator finds things. Every location can be overridden by an environment variable.

The defaults are the release image's layout (`docker/Dockerfile`):

| variable                 | default                     | what                                                         |
|--------------------------|-----------------------------|--------------------------------------------------------------|
| `FLYBENCH_ROOT`          | this package's parent       | `tasks/`, `patches/` and `suite.json`                         |
| `FLYBENCH_FLYDSL`        | `/opt/flybench/flydsl`      | the pristine FlyDSL checkout at the suite's pinned release    |
| `FLYBENCH_REPOSITORIES`  | `/opt/flybench/repositories`| production checkouts at their pins (`aiter`, ...)             |
| `FLYBENCH_EXTERNALS`     | `/opt/flybench/externals`   | external environments (production's kernels at their pins)   |
| `FLYBENCH_HIDDEN`        | unset                       | the evaluator-only held-out pool directory (never in the repo)|
| `FLYBENCH_PYTHON`        | the running interpreter     | the Python the worker and oracle processes run under          |
| `FLYBENCH_PYTHONPATH`    | unset                       | import paths every worker gets after its tree (a FlyDSL build)|
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


def root() -> Path:
    return Path(os.environ.get("FLYBENCH_ROOT") or PACKAGE.parent)


def tasks() -> Path:
    return root() / "tasks"


def patches() -> Path:
    return root() / "patches"


def suite_file() -> Path:
    return root() / "suite.json"


def flydsl() -> Path:
    return Path(os.environ.get("FLYBENCH_FLYDSL") or "/opt/flybench/flydsl")


def repositories() -> Path:
    return Path(os.environ.get("FLYBENCH_REPOSITORIES") or "/opt/flybench/repositories")


def externals() -> Path:
    return Path(os.environ.get("FLYBENCH_EXTERNALS") or "/opt/flybench/externals")


def hidden() -> Path | None:
    value = os.environ.get("FLYBENCH_HIDDEN")
    return Path(value) if value else None


def python() -> str:
    return os.environ.get("FLYBENCH_PYTHON") or sys.executable


def extra_pythonpath() -> list[str]:
    value = os.environ.get("FLYBENCH_PYTHONPATH") or ""
    return [item for item in value.split(os.pathsep) if item]
