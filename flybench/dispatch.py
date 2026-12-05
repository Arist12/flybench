"""A submission's declared dispatch range D: the shapes its kernel claims, in production's dispatch grammar.

Production dispatches per shape (tuned-table buckets, padding, heuristics), so a candidate need not win everywhere: it
declares where production would dispatch it, and every other shape keeps production's kernel (its ratio counts as 1).
The patch carries D as `dispatch.json` at the root of the task's kernel subtree (`Task.dispatch_path`), so the change
merges with its dispatch. D is at most three rules; a shape is in D when any rule matches it. A rule maps shape
parameters to an inclusive integer range `[low, high]` (any of `M`, `N`, `K`, `S`, `T`, ... the task's shapes carry)
or to one exact value (a configuration such as `E`, `topk` or `dtype`):

    {"rules": [{"M": [1, 64]}, {"M": [65, 256], "E": 384}]}

Without the file the whole task is claimed. Correctness is always checked on the whole task contract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

MAX_RULES = 3


class DispatchError(ValueError):
    pass


@dataclass(frozen=True)
class Dispatch:
    rules: tuple[dict[str, Any], ...] = ()

    @property
    def whole(self) -> bool:
        return not self.rules

    def contains(self, params: Mapping[str, Any]) -> bool:
        if not self.rules:
            return True
        return any(_matches(rule, params) for rule in self.rules)

    def as_dict(self) -> dict:
        return {"rules": [dict(rule) for rule in self.rules]} if self.rules else {"rules": [], "whole_task": True}


def _matches(rule: Mapping[str, Any], params: Mapping[str, Any]) -> bool:
    for key, want in rule.items():
        if key not in params:
            return False
        value = params[key]
        if isinstance(want, list):
            if not isinstance(value, int) or isinstance(value, bool) or not want[0] <= value <= want[1]:
                return False
        elif value != want:
            return False
    return True


def parse(raw: Any, keys: set[str] | None = None) -> Dispatch:
    if raw is None:
        return Dispatch()
    rules = raw.get("rules") if isinstance(raw, dict) else None
    if not isinstance(rules, list) or len(rules) > MAX_RULES:
        raise DispatchError(f"D is {{\"rules\": [...]}} with at most {MAX_RULES} rules")
    out = []
    for index, rule in enumerate(rules):
        if not isinstance(rule, dict) or not rule:
            raise DispatchError(f"rule {index} must be a non-empty object")
        for key, want in rule.items():
            if keys is not None and key not in keys:
                raise DispatchError(f"rule {index}: {key!r} is not a shape parameter of this task")
            if isinstance(want, list):
                if not (len(want) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in want)
                        and want[0] <= want[1]):
                    raise DispatchError(f"rule {index}: {key} must be [low, high] integers")
            elif not isinstance(want, (int, str)) or isinstance(want, bool):
                raise DispatchError(f"rule {index}: {key} must be a range or one integer or string")
        out.append(dict(rule))
    return Dispatch(tuple(out))


def load(path: Path | None, keys: set[str] | None = None) -> Dispatch:
    if path is None or not Path(path).is_file():
        return Dispatch()
    return parse(json.loads(Path(path).read_text()), keys)


def from_patch(patch: bytes, path: str, keys: set[str] | None = None) -> Dispatch:
    """D as the patch writes it at `path` (a new file in the diff); the whole task where the patch has none. The
    starting tree has no such file, so its content is the added lines of the file's one hunk."""
    text = patch.decode("utf-8", "surrogateescape")
    header = f"diff --git a/{path} b/{path}"
    start = text.find(header + "\n")
    if start < 0:
        return Dispatch()
    end = text.find("\ndiff --git ", start + len(header))
    entry = text[start:end if end >= 0 else len(text)].splitlines()
    if any(line.startswith("deleted file") for line in entry):
        return Dispatch()
    if not any(line.startswith("new file") for line in entry):
        raise DispatchError(f"{path} must be a new file in the patch")
    body = [line[1:] for line in entry if line.startswith("+") and not line.startswith("+++")]
    try:
        raw = json.loads("\n".join(body))
    except ValueError as exc:
        raise DispatchError(f"{path} is not JSON: {exc}") from None
    return parse(raw, keys)
