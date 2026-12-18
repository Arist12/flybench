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
#: The HIP runtime API calls that move or set memory: one that left no GPU work ran on the CPU (`normalise`).
HOST_MEMORY_APIS = ("hipMemcpy", "hipMemset", "hipMemPrefetch")
_RANGE = re.compile(r"[#?]offset=(0[xX][0-9a-fA-F]+|\d+)&size=(0[xX][0-9a-fA-F]+|\d+)")


def _number(text: str) -> int:
    return int(text, 16) if text[:2] in ("0x", "0X") else int(text, 8) if len(text) > 1 and text[0] == "0" else int(text)


def memory_range(uri: str) -> tuple[int, int] | None:
    """(address, size) of a `memory://` code object URI, as the HSA loader writes it."""
    match = _RANGE.search(uri) if uri.startswith("memory://") else None
    return (_number(match.group(1)), _number(match.group(2))) if match else None


def content_hashes(objects: list[dict], loaded: Iterable[dict] | None) -> dict[int, str]:
    """Per memory code object of the trace (its position in `objects`), the sha256 the worker read from the loader
    (`loaded`: each code object it saw loaded, in the order first seen). A memory range the loader reused (staging
    unloads a shape's code before the next shape's build) holds several code objects: the trace's, in load order, take
    the worker's, in the order seen, where the two counts agree; where they do not, the range's code objects get no
    hash (and are not FlyDSL's), unless the range only ever held one content."""
    seen: dict[tuple, list[str]] = {}
    for item in loaded or []:
        where = memory_range(str(item.get("uri") or ""))
        if where is not None and item.get("sha256"):
            seen.setdefault(where, []).append(item["sha256"])
    placed: dict[tuple, list[int]] = {}
    for position, entry in sorted(enumerate(objects), key=lambda pair: pair[1]["code_object_id"]):
        where = memory_range(entry["uri"]) if entry["storage"] == "memory" else None
        if where is not None:
            placed.setdefault(where, []).append(position)
    out: dict[int, str] = {}
    for where, positions in placed.items():
        digests = seen.get(where) or []
        if len(digests) == len(positions):
            out.update(zip(positions, digests))
        elif digests and len(set(digests)) == 1 and len(positions) == 1:
            out[positions[0]] = digests[0]
    return out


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


def _issuer(item: dict) -> dict:
    """Who enqueued a dispatch and where: `order`, the internal correlation id of the HIP API call that enqueued it
    (assigned at the call, in the one host thread's enqueue order), `stream`, its HIP stream, and `thread`, the host
    thread that made the call (attribution reads a call's work by these, never by kernel names or timestamps alone)."""
    out = {}
    correlation = item.get("correlation_id")
    if isinstance(correlation, dict) and correlation.get("internal") is not None:
        out["order"] = int(correlation["internal"])
    if isinstance(item.get("stream_id"), dict) and item["stream_id"].get("handle") is not None:
        out["stream"] = int(item["stream_id"]["handle"])
    if item.get("thread_id") is not None:
        out["thread"] = int(item["thread_id"])
    return out


def _handle(value: Any) -> int:
    if isinstance(value, dict):
        return int(value.get("handle", 0))
    return int(value or 0)


def _dims(value: Any) -> list[int] | None:
    """A rocprofv3 dispatch dimension: a {x, y, z} object, a list or a bare number, as a list of ints."""
    if isinstance(value, dict):
        parts = [value.get("x", value.get("X")), value.get("y", value.get("Y")), value.get("z", value.get("Z"))]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    elif isinstance(value, int) and not isinstance(value, bool):
        return [value]
    else:
        return None
    try:
        numbers = [int(part) for part in parts if part is not None]
    except (TypeError, ValueError):
        return None
    return numbers or None


def _grid(info: dict) -> int | None:
    """A dispatch's CTA (workgroup) count from rocprofv3's `dispatch_info`: `grid_size` and `workgroup_size` in
    work-items (this profiler reports grid_size as grid x block: a 32-workgroup, 64-thread launch reads 2048 and
    64), so the CTAs are `grid_size / workgroup_size`. A profiler that reports no workgroup size falls back to the
    product of `grid_size`."""
    grid = _dims(info.get("grid_size"))
    if not grid:
        return None
    work = _dims(info.get("workgroup_size"))
    if work and len(work) == len(grid) and all(part for part in work) and all(g % w == 0 for g, w in zip(grid, work)):
        grid = [g // w for g, w in zip(grid, work)]
    total = 1
    for number in grid:
        total *= number
    return total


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
    objects = []
    for item in tool.get("code_objects") or []:
        if _placeholder(item):
            continue
        objects.append({"code_object_id": int(item["code_object_id"]), "uri": str(item.get("uri") or ""),
                        "storage": _storage(item)})
    for entry, digest in content_hashes(objects, loaded).items():
        objects[entry]["sha256"] = digest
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
                **({"grid": grid} if (grid := _grid(info)) is not None else {}),
                **_issuer(item),
            }
        )
    # the HIP runtime's memory API calls that left no GPU work (no kernel and no copy shares their correlation id): the
    # runtime served them on the CPU (small copies go through the host's mapping of device memory), so the kernel and
    # copy traces never see them (`--hip-runtime-trace`). Each becomes a dispatch of kind `host` over
    # the API call's host time, on no queue: inside a call it fails it closed, from another thread it fails the run
    api = records.get("hip_api") or []
    if api:
        tables = (tool.get("strings") or {}).get("buffer_records") or []
        served = {int(item["correlation_id"]["internal"])
                  for item in (records.get("kernel_dispatch") or []) + (records.get("memory_copy") or [])
                  if isinstance(item.get("correlation_id"), dict) and item["correlation_id"].get("internal") is not None}
        for item in api:
            kind, operation = item.get("kind"), item.get("operation")
            table = tables[kind] if isinstance(kind, int) and 0 <= kind < len(tables) else None
            if not isinstance(table, dict) or "HIP_RUNTIME_API" not in str(table.get("kind")):
                raise TraceError(f"a HIP API record of an unknown kind {kind!r}")
            names = table.get("operations") or []
            if not isinstance(operation, int) or not 0 <= operation < len(names):
                raise TraceError(f"a HIP API record of an unknown operation {operation!r}")
            name = str(names[operation])
            if not name.startswith(HOST_MEMORY_APIS):
                continue
            correlation = item.get("correlation_id") or {}
            if not isinstance(correlation, dict) or correlation.get("internal") is None:
                raise TraceError(f"a HIP API record without a correlation id: {name}")
            if int(correlation["internal"]) in served:
                continue
            dispatches.append({"kind": "host", "name": name, "start_ns": int(item["start_timestamp"]),
                               "end_ns": int(item["end_timestamp"]), "queue": -1,
                               "order": int(correlation["internal"]),
                               **({"thread": int(item["thread_id"])} if item.get("thread_id") is not None else {})})
    for item in records.get("memory_copy") or []:
        dispatches.append(
            {
                "kind": "copy",
                "name": "",
                "start_ns": int(item["start_timestamp"]),
                "end_ns": int(item["end_timestamp"]),
                "direction": _enum(item.get("operation"), _DIRECTIONS, "memory copy direction"),
                **({"bytes": int(item["bytes"])} if item.get("bytes") is not None else {}),
                **_issuer(item),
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
