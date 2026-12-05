"""rocprofv3 JSON output into the normalised `flybench.trace/1`.

rocprofiler-sdk names a few fields differently across releases (kernel name
spellings, enum values as numbers or names), so every read here accepts the
spellings it knows and refuses a document it cannot place rather than guess.
A memory-backed code object gets the content hash the worker read from the
same memory range before it exited; one without a match gets none.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from .attribution import TRACE_SCHEMA, Trace, TraceError, parse

_STORAGE = {1: "file", 2: "memory", "FILE": "file", "MEMORY": "memory"}
_DIRECTIONS = {
    1: "h2h",
    2: "h2d",
    3: "d2h",
    4: "d2d",
    "HOST_TO_HOST": "h2h",
    "HOST_TO_DEVICE": "h2d",
    "DEVICE_TO_HOST": "d2h",
    "DEVICE_TO_DEVICE": "d2d",
}
_NAME_FIELDS = ("kernel_name", "formatted_kernel_name", "truncated_kernel_name", "demangled_kernel_name", "name")
_RANGE = re.compile(r"[#?]offset=(0[xX][0-9a-fA-F]+|\d+)&size=(0[xX][0-9a-fA-F]+|\d+)")


def _number(text: str) -> int:
    return int(text, 16) if text[:2] in ("0x", "0X") else int(text, 8) if len(text) > 1 and text[0] == "0" else int(text)


def memory_range(uri: str) -> tuple[int, int] | None:
    """(address, size) of a `memory://` code object URI, as the HSA loader writes it."""
    match = _RANGE.search(uri) if uri.startswith("memory://") else None
    return (_number(match.group(1)), _number(match.group(2))) if match else None


def find(trace_dir: Path) -> Path:
    candidates = sorted(Path(trace_dir).rglob("*.json"))
    tool = [path for path in candidates if '"rocprofiler-sdk-tool"' in path.read_text(errors="replace")[:4096]]
    if len(tool) != 1:
        raise TraceError(f"expected one rocprofv3 JSON result under {trace_dir}, found {len(tool)}")
    return tool[0]


def _enum(value: Any, table: dict, what: str) -> str:
    if isinstance(value, str):
        matches = [key for key in table if isinstance(key, str) and value.endswith(key)]
        if matches:
            return table[max(matches, key=len)]
    elif isinstance(value, int) and value in table:
        return table[value]
    raise TraceError(f"unknown {what} {value!r}")


def _handle(value: Any) -> int:
    if isinstance(value, dict):
        return int(value.get("handle", 0))
    return int(value or 0)


def _kernel_name(symbol: dict) -> str:
    for field in _NAME_FIELDS:
        value = symbol.get(field)
        if isinstance(value, str) and value:
            return value.removesuffix(".kd")
    raise TraceError(f"kernel symbol {symbol.get('kernel_id')} has no name")


def _placeholder(item: dict) -> bool:
    """rocprofiler-sdk 1.1 lists code object 0 with storage NONE and no URI; no dispatch names it."""
    return int(item.get("code_object_id", -1)) == 0 and item.get("storage_type") in (0, "NONE") and not item.get("uri")


def _storage(item: dict) -> str:
    if "storage_type" in item:
        return _enum(item["storage_type"], _STORAGE, "code object storage")
    uri = str(item.get("uri") or "")
    if uri.startswith("file://"):
        return "file"
    if uri.startswith("memory://"):
        return "memory"
    raise TraceError(f"code object {item.get('code_object_id')} has no storage type")


def normalise(
    document: dict, *, flydsl_code_objects: Iterable[str] | None = None, loaded: Iterable[dict] | None = None
) -> dict:
    tools = document.get("rocprofiler-sdk-tool")
    if not isinstance(tools, list) or len(tools) != 1:
        raise TraceError("a rocprofv3 result holds exactly one tool section per process")
    tool = tools[0]
    hashes = {memory_range(str(item.get("uri") or "")): item.get("sha256") for item in loaded or [] if item.get("sha256")}
    hashes.pop(None, None)
    objects = []
    for item in tool.get("code_objects") or []:
        if _placeholder(item):
            continue
        entry = {"code_object_id": int(item["code_object_id"]), "uri": str(item.get("uri") or ""), "storage": _storage(item)}
        digest = hashes.get(memory_range(entry["uri"])) if entry["storage"] == "memory" else None
        if digest:
            entry["sha256"] = digest
        objects.append(entry)
    symbols = {int(item["kernel_id"]): item for item in tool.get("kernel_symbols") or []}
    records = tool.get("buffer_records") or {}
    dispatches = []
    for item in records.get("kernel_dispatch") or []:
        info = item.get("dispatch_info") or {}
        kernel_id = int(info.get("kernel_id", item.get("kernel_id", -1)))
        symbol = symbols.get(kernel_id)
        if symbol is None:
            raise TraceError(f"dispatch of unknown kernel id {kernel_id}")
        dispatches.append(
            {
                "kind": "kernel",
                "name": _kernel_name(symbol),
                "start_ns": int(item["start_timestamp"]),
                "end_ns": int(item["end_timestamp"]),
                "queue": _handle(info.get("queue_id")),
                "code_object_id": int(symbol["code_object_id"]),
            }
        )
    for item in records.get("memory_copy") or []:
        dispatches.append(
            {
                "kind": "copy",
                "name": "",
                "start_ns": int(item["start_timestamp"]),
                "end_ns": int(item["end_timestamp"]),
                "direction": _enum(item.get("operation"), _DIRECTIONS, "memory copy direction"),
            }
        )
    out = {"schema": TRACE_SCHEMA, "code_objects": objects, "dispatches": dispatches}
    if flydsl_code_objects is not None:
        out["flydsl_code_objects"] = sorted(flydsl_code_objects)
    return out


def load(
    trace_dir: Path, *, flydsl_code_objects: Iterable[str] | None = None, loaded: Iterable[dict] | None = None
) -> Trace:
    document = json.loads(find(trace_dir).read_text())
    return parse(normalise(document, flydsl_code_objects=flydsl_code_objects, loaded=loaded))
