import json
from pathlib import Path

import pytest

from flybench import attribution, rocprof


def _tool(storage=(2, 1), copy_operation=2, names=("rms_kernel_0.kd", "_ZN2at4cuda12_GLOBAL__N_111spin_kernelEl")):
    return {
        "rocprofiler-sdk-tool": [
            {
                "metadata": {"pid": 7},
                "code_objects": [
                    {"code_object_id": 1, "uri": "memory://7#offset=0x1&size=10", "storage_type": storage[0]},
                    {"code_object_id": 2, "uri": "file:///opt/venv/lib/libtorch_hip.so#offset=0&size=1", "storage_type": storage[1]},
                ],
                "kernel_symbols": [
                    {"kernel_id": 10, "code_object_id": 1, "kernel_name": names[0]},
                    {"kernel_id": 11, "code_object_id": 2, "formatted_kernel_name": names[1]},
                ],
                "buffer_records": {
                    "kernel_dispatch": [
                        {"start_timestamp": 100, "end_timestamp": 101, "dispatch_info": {"kernel_id": 11, "queue_id": {"handle": 5}}},
                        {"start_timestamp": 110, "end_timestamp": 150, "dispatch_info": {"kernel_id": 10, "queue_id": {"handle": 5}}},
                        {"start_timestamp": 160, "end_timestamp": 161, "dispatch_info": {"kernel_id": 11, "queue_id": {"handle": 5}}},
                    ],
                    "memory_copy": [{"start_timestamp": 120, "end_timestamp": 125, "operation": copy_operation}],
                },
            }
        ]
    }


def test_dispatches_code_objects_and_their_hashes_are_normalised():
    loaded = [{"uri": "memory://7#offset=0x1&size=10", "sha256": "f" * 64}, {"uri": "file:///x.so", "sha256": "0" * 64}]
    trace = attribution.parse(rocprof.normalise(_tool(), flydsl_code_objects=["f" * 64], loaded=loaded))
    names = [item.name for item in trace.dispatches]
    assert names == ["_ZN2at4cuda12_GLOBAL__N_111spin_kernelEl", "rms_kernel_0", "", "_ZN2at4cuda12_GLOBAL__N_111spin_kernelEl"]
    assert trace.code_objects[1].storage == "memory" and trace.code_objects[2].storage == "file"
    assert trace.code_objects[1].sha256 == "f" * 64 and trace.code_objects[2].sha256 is None
    assert [item.direction for item in trace.dispatches if item.kind == "copy"] == ["h2d"]
    assert trace.flydsl_code_objects == {"f" * 64}
    windows, marker = attribution.windows(trace, "spin_kernel")
    assert marker == 2 and [(item.begin_ns, item.end_ns) for item in windows] == [(101, 160)]


def test_a_hash_belongs_only_to_the_same_memory_range():
    moved = [{"uri": "memory://7#offset=0x2&size=10", "sha256": "f" * 64}]
    assert "sha256" not in rocprof.normalise(_tool(), loaded=moved)["code_objects"][0]
    assert "sha256" not in rocprof.normalise(_tool(), loaded=None)["code_objects"][0]
    assert rocprof.memory_range("memory://7#offset=0x1&size=10") == (1, 10)
    assert rocprof.memory_range("memory://7?offset=010&size=0x10") == (8, 16)
    assert rocprof.memory_range("file:///x.so#offset=0&size=1") is None


def test_enum_spellings_by_name_are_accepted():
    document = _tool(
        storage=("ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_MEMORY", "ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_FILE"),
        copy_operation="ROCPROFILER_MEMORY_COPY_DEVICE_TO_DEVICE",
    )
    normalised = rocprof.normalise(document)
    assert [item["storage"] for item in normalised["code_objects"]] == ["memory", "file"]
    assert normalised["dispatches"][-1]["direction"] == "d2d"
    assert "flydsl_code_objects" not in normalised


def test_storage_falls_back_to_the_uri_scheme():
    document = _tool()
    for item in document["rocprofiler-sdk-tool"][0]["code_objects"]:
        item.pop("storage_type")
    assert [item["storage"] for item in rocprof.normalise(document)["code_objects"]] == ["memory", "file"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda doc: doc["rocprofiler-sdk-tool"].append({}), "exactly one tool"),
        (lambda doc: doc["rocprofiler-sdk-tool"][0]["kernel_symbols"].pop(), "unknown kernel id"),
        (lambda doc: doc["rocprofiler-sdk-tool"][0]["code_objects"][0].update(storage_type=9), "storage"),
        (lambda doc: doc["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"][0].update(operation=0), "direction"),
    ],
)
def test_documents_it_cannot_place_are_refused(change, match):
    document = _tool()
    change(document)
    with pytest.raises(attribution.TraceError, match=match):
        rocprof.normalise(document)


def test_find_takes_the_one_result_file_under_the_output_directory(tmp_path):
    nested = tmp_path / "host" / "7"
    nested.mkdir(parents=True)
    (nested / "candidate_results.json").write_text(json.dumps(_tool()))
    (tmp_path / "unrelated.json").write_text("{}")
    trace = rocprof.load(tmp_path, flydsl_code_objects=["f" * 64])
    assert len(trace.dispatches) == 4
    (tmp_path / "second_results.json").write_text(json.dumps(_tool()))
    with pytest.raises(attribution.TraceError, match="found 2"):
        rocprof.find(tmp_path)


def test_a_real_gfx950_trace_parses_and_only_a_hashed_flydsl_code_object_counts():
    """Trimmed from rocprofv3 1.1.0 on MI355X: code object 0 is a placeholder, torch's are memory-backed too. The
    HIP runtime's two copy blits are legal inside the call (RULES), timed in its span (D5)."""
    document = json.loads((Path(__file__).parent / "data" / "rocprofv3-gfx950.json").read_text())
    flydsl_uri = "memory://549#offset=0x7f7994018000&size=7624"

    def judge(document):
        trace = attribution.parse(rocprof.normalise(document, flydsl_code_objects=["a" * 64],
                                                    loaded=[{"uri": flydsl_uri, "sha256": "a" * 64}]))
        (call,) = attribution.judge_all(trace, attribution.Rules(), marker="spin_kernel", expected=1)
        return trace, call

    # the trimmed trace ran the FlyDSL kernel before the first fence too: a code object that ran before any code under
    # test was imported is no FlyDSL compile's, whatever the record says
    trace, call = judge(document)
    assert 0 not in trace.code_objects and {item.storage for item in trace.code_objects.values()} == {"memory"}
    assert [item.sha256 for item in trace.code_objects.values() if item.sha256] == ["a" * 64]
    assert call.flydsl_dispatches == 0 and any("record was forged" in item for item in call.violations)
    records = document["rocprofiler-sdk-tool"][0]["buffer_records"]
    records["kernel_dispatch"] = [item for item in records["kernel_dispatch"]
                                  if item["start_timestamp"] != 5786792256551594]
    trace, call = judge(document)
    assert call.flydsl_dispatches == 1 and call.busy_ns > 0
    assert call.ok and not call.violations, call.violations
    assert [item.name for item in trace.dispatches if item.name.startswith("__amd_rocclr_copyBuffer")] == [
        "__amd_rocclr_copyBuffer", "__amd_rocclr_copyBuffer"]
    assert [item.bytes for item in trace.dispatches if item.kind == "copy"] == [524288]


def test_only_the_placeholder_code_object_may_have_no_storage():
    document = _tool()
    objects = document["rocprofiler-sdk-tool"][0]["code_objects"]
    objects.insert(0, {"code_object_id": 0, "uri": "", "storage_type": 0})
    assert [item["code_object_id"] for item in rocprof.normalise(document)["code_objects"]] == [1, 2]
    objects[1]["storage_type"] = 0
    with pytest.raises(attribution.TraceError, match="storage 0"):
        rocprof.normalise(document)


def test_each_dispatch_keeps_its_enqueue_order_and_stream():
    """Attribution by issuer (`attribution.Window.holds`) reads the internal correlation id of the HIP API call that
    enqueued a dispatch and its HIP stream, kernels and copies alike."""
    document = _tool()
    records = document["rocprofiler-sdk-tool"][0]["buffer_records"]
    for order, item in enumerate(records["kernel_dispatch"], 1):
        item.update(correlation_id={"internal": order * 10, "external": 0}, stream_id={"handle": 3})
    records["memory_copy"][0].update(correlation_id={"internal": 15, "external": 0}, stream_id={"handle": 4})
    trace = attribution.parse(rocprof.normalise(document, flydsl_code_objects=["f" * 64], loaded=[]))
    assert [(item.order, item.stream) for item in trace.dispatches] == [(10, 3), (20, 3), (15, 4), (30, 3)]
    (window,), _ = attribution.windows(trace, "spin_kernel")
    assert (window.opened_order, window.closed_order, window.stream) == (10, 30, 3)
    assert all(window.holds(item) for item in trace.dispatches if item.order in (15, 20))


def test_a_memory_api_call_that_left_no_gpu_work_is_a_host_dispatch():
    """The HIP runtime serves small copies on the CPU (64 B and 4 KiB torch copies left no copy record
    on gfx950, fha1); a memcpy/memset API call whose correlation id no kernel or copy shares becomes kind `host`."""
    document = _tool()
    tool = document["rocprofiler-sdk-tool"][0]
    tables = [{"kind": "NONE", "operations": []}] * 21 + [
        {"kind": "HIP_RUNTIME_API_EXT", "operations": ["hipApiName", "hipLaunchKernel", "hipMemcpyWithStream",
                                                       "hipMemcpyAsync"]}]
    tool["strings"] = {"buffer_records": tables}
    tool["buffer_records"]["memory_copy"][0]["correlation_id"] = {"internal": 41}
    tool["buffer_records"]["hip_api"] = [
        {"kind": 21, "operation": 1, "correlation_id": {"internal": 40}, "start_timestamp": 105, "end_timestamp": 106,
         "thread_id": 3},
        {"kind": 21, "operation": 3, "correlation_id": {"internal": 41}, "start_timestamp": 111, "end_timestamp": 112,
         "thread_id": 3},
        {"kind": 21, "operation": 2, "correlation_id": {"internal": 42}, "start_timestamp": 130, "end_timestamp": 140,
         "thread_id": 3},
    ]
    trace = attribution.parse(rocprof.normalise(document))
    host = [item for item in trace.dispatches if item.kind == "host"]
    assert [(item.name, item.start_ns, item.order, item.thread) for item in host] == [("hipMemcpyWithStream", 130, 42, 3)]
    tool["buffer_records"]["hip_api"][0]["kind"] = 5
    with pytest.raises(attribution.TraceError, match="unknown kind"):
        rocprof.normalise(document)
