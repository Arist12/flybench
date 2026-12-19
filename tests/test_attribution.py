import pytest

from flybench import attribution as at

FLY = at.CodeObject(1, "memory://42#offset=0x1000&size=4096", "memory", sha256="f" * 64)
TORCH = at.CodeObject(2, "file:///opt/venv/lib/libtorch_hip.so#offset=0&size=9", "file")
LOOKALIKE = at.CodeObject(3, "memory://42#offset=0x9000&size=100", "memory", sha256="e" * 64)
BLAS = at.CodeObject(4, "file:///opt/rocm/lib/hipblaslt/library/TensileLibrary.co#offset=0&size=9", "file")
#: production's CK MoE module from an external environment the evaluation image carries (not FlyDSL-compiled)
EXTERNAL_CK = at.CodeObject(6, "file:///opt/flybench/externals/sglang-285579b6-fmoe/jit/module_moe_ck2stages.so"
                               "#offset=0&size=9", "file", sha256="d" * 64)
UNHASHED = at.CodeObject(5, "memory://42#offset=0xa000&size=100", "memory")
OBJECTS = (FLY, TORCH, LOOKALIKE, BLAS, UNHASHED, EXTERNAL_CK)
COMPILED = frozenset({FLY.sha256})
RULES = at.Rules()
MARK = "spin_kernel"


def _kernel(name, start, end, code=1, queue=0):
    return at.Dispatch("kernel", name, start, end, queue=queue, code_object_id=code)


def _frame(*windows, extra=(), spin=1):
    """Evaluator work, the two fences, then one call window per entry, 1000 ns apart, each opened by its marker
    (`spin` ns) on queue 0 (the call's stream)."""
    items = [_kernel("FillFunctor", 0, 5, code=2), _kernel(MARK, 10, 11, code=2), _kernel(MARK, 12, 13, code=2)]
    items += [_kernel("rms_kernel", 20, 30), _kernel(MARK, 100, 101, code=2), _kernel(MARK, 102, 103, code=2)]
    for index, inside in enumerate(windows):
        start = 1000 * (index + 1)
        items += [_kernel(MARK, start, start + spin, code=2), *inside, _kernel(MARK, start + 900, start + 901, code=2)]
    return [*items, *extra]


def _trace(items, compiled=COMPILED):
    return at.Trace(tuple(sorted(items, key=lambda d: (d.start_ns, d.end_ns))), {o.code_object_id: o for o in OBJECTS}, compiled)


def _judge(*windows, extra=(), rules=RULES, compiled=COMPILED, attribute=True, spin=1):
    return at.judge_all(_trace(_frame(*windows, extra=extra, spin=spin), compiled), rules, marker=MARK,
                        expected=len(windows), attribute=attribute)


def _one_call(*inside, **kwargs):
    (verdict,) = _judge(list(inside), **kwargs)
    return verdict


def test_busy_time_is_the_union_over_all_queues():
    items = [_kernel("a", 0, 10), _kernel("b", 5, 15, queue=1), _kernel("c", 20, 30)]
    assert at.busy_ns(items) == 25
    assert at.busy_ns([]) == 0


def test_a_flydsl_kernel_is_attributed_and_timed():
    verdict = _one_call(_kernel("rms_kernel", 1100, 1200), _kernel("rms_tail", 1210, 1220, queue=3))
    assert verdict.ok and verdict.flydsl_dispatches == 2 and verdict.index == 0
    assert verdict.busy_ns == 110 and verdict.span_ns == 120


@pytest.mark.parametrize(
    ("dispatch", "fragment"),
    [
        (_kernel("Cijk_Ailk_Bljk_BBS_BH", 1200, 1300, code=4), "not compiled by FlyDSL"),
        (_kernel("ck_moe_stage1", 1200, 1300, code=6), "not compiled by FlyDSL"),  # production's kernel, planted
        (_kernel("rms_kernel", 1200, 1300, code=3), "not compiled by FlyDSL"),
        (_kernel("rms_kernel", 1200, 1300, code=5), "no content hash"),
        (_kernel("orphan", 1200, 1300, code=9), "no code object record"),
        (at.Dispatch("copy", "", 1200, 1300, direction="h2d"), "h2d copy"),
        (at.Dispatch("copy", "", 1200, 1300, direction="d2h"), "d2h copy"),
        (at.Dispatch("copy", "", 1200, 1300, direction="d2d"), "d2d copy"),
    ],
)
def test_anything_but_a_flydsl_compiled_code_object_in_a_call_is_a_violation(dispatch, fragment):
    verdict = _one_call(_kernel("rms_kernel", 1100, 1150), dispatch)
    assert not verdict.ok and any(fragment in reason for reason in verdict.violations), verdict.violations


def test_work_on_the_calls_stream_queued_before_its_opening_marker_is_not_the_calls():
    """A dispatch on the marker's queue that started before the marker was queued before it; whatever end the
    profiler dated it with, it is work outside the call (here a FlyDSL kernel outside every window: refused)."""
    early = _one_call(_kernel("rms_kernel", 950, 1300))
    assert not early.ok and early.span_ns == 0
    assert any("outside every call window" in reason for reason in early.violations)
    assert "no FlyDSL kernel ran in the call" in early.violations
    covering = _one_call(_kernel("rms_kernel", 1100, 1110), _kernel("Cijk_Alik", 900, 2000, code=4, queue=2))
    assert not covering.ok and covering.busy_ns == 1100
    assert any("not compiled by FlyDSL" in reason for reason in covering.violations)
    assert any("before the call's window opened" in reason for reason in covering.escapes)


def test_a_call_span_uses_each_dispatchs_raw_start():
    """D5: the span is the raw first start to the raw last end; a start on the
    call's stream the profiler dated before the opening marker's end is timed from it, never clamped away."""
    misdated = _one_call(_kernel("rms_kernel", 1300, 1550), _kernel("rms_tail", 1540, 1600), spin=500)
    assert misdated.ok and misdated.intervals == ((1300, 1550), (1540, 1600))
    assert misdated.span_ns == 300 and misdated.busy_ns == 300
    # another stream that waits for the call's (a joined side stream, a graph's parallel branch) starts after the marker
    joined = _one_call(_kernel("rms_kernel", 1510, 1550), _kernel("rms_side", 1505, 1560, queue=2), spin=500)
    assert joined.ok and joined.span_ns == 55 and not joined.escapes


def test_work_that_ran_before_the_calls_window_opened_fails_closed():
    """D12: a dispatch of the call that ended at or before its opening marker did, or one on another queue that
    started before the marker's end, ran during the flush: the call fails closed (a violation under attribution, an
    escape on every side). The call's own stream is ordered behind the flush: an early start there is timed, raw."""
    beside = _one_call(_kernel("rms_kernel", 1510, 1550), _kernel("rms_side", 1100, 1200, queue=2), spin=500)
    assert not beside.ok and any("ran during the flush" in reason for reason in beside.violations)
    early = _one_call(_kernel("rms_kernel", 1510, 1550), _kernel("rms_side", 1400, 1600, queue=2), spin=500)
    assert not early.ok and any("before the call's window opened" in reason for reason in early.violations)
    assert early.span_ns == 200, "the escaped dispatch's start is not clamped"
    unattributed = _one_call(_kernel("ext", 1510, 1550, code=4), _kernel("ext_side", 1400, 1600, code=4, queue=2),
                             spin=500, attribute=False)
    assert unattributed.ok and unattributed.escapes, "a bar side's escape is reported beside its verdict"
    s0 = _one_call(_kernel("rms_kernel", 1200, 1550), spin=500)
    assert s0.ok and not s0.escapes and s0.span_ns == 350, "no skew allowance and no check on the call's own stream"


def test_a_sync_inside_a_call_is_still_charged():
    """A device sync inside the call: the GPU idles until the host enqueues the rest; that gap is the call's."""
    synced = _one_call(_kernel("rms_kernel", 1001, 1010), _kernel("rms_tail", 1500, 1510))
    assert synced.ok and synced.span_ns == 509 and synced.busy_ns == 19


def test_work_outside_every_call_window_is_refused_unless_the_evaluator_ran_it_first():
    calls = [[_kernel("rms_kernel", 1100, 1200)], [_kernel("rms_kernel", 2100, 2200)]]
    evaluator = [_kernel("FillFunctor", 1950, 1960, code=2), at.Dispatch("copy", "", 1940, 1945, direction="d2h")]
    assert all(item.ok for item in _judge(*calls, extra=evaluator))
    for intruder in (_kernel("Cijk_Alik", 1920, 1980, code=4), _kernel("rms_kernel", 1920, 1980)):
        first, second = _judge(*calls, extra=[intruder])
        assert first.ok and not second.ok and "outside every call window" in second.violations[0]
    assert all(item.ok for item in _judge(*calls, extra=[_kernel("Cijk_Alik", 50, 60, code=4)]))


def test_input_generation_kernels_are_the_harnesss_own_work():
    """D11/D12: a task layer draws its inputs between calls (a randperm or sort whose rocprim path a later seed reaches
    first). The worker marks that window, so its kernels are the harness's own, not work the candidate ran outside
    every call window."""
    class_generated = _kernel("rocprim_trampoline", 210, 220, code=4)
    bare = _frame([_kernel("rms_kernel", 1100, 1200)], extra=[class_generated])
    (unmarked,) = at.judge_all(_trace(bare), RULES, marker=MARK, expected=1)
    assert not unmarked.ok and "outside every call window" in unmarked.violations[0], unmarked.violations
    items = _frame([_kernel("rms_kernel", 1100, 1200)])
    items += [_kernel(MARK, 200, 201, code=2), class_generated, _kernel(MARK, 250, 251, code=2)]
    (marked,) = at.judge_all(_trace(items), RULES, marker=MARK, expected=1, harness=[2])
    assert marked.ok and marked.flydsl_dispatches == 1
    laid = at.outside(_trace(items), MARK, harness=[2])
    assert all(item.name != "rocprim_trampoline" for work in (*laid.before, laid.after) for item in work)


def test_a_call_holds_only_work_queued_after_its_opening_marker_on_its_stream():
    """The evaluator's lead-in kernel, queued before the opening marker on the call's stream, can be recorded ending
    after it; it is not the call's. A kernel on another queue running across the marker is the call's, and escapes."""
    call = [_kernel("rms_kernel", 1100, 1200)]
    lead_in = _kernel("CUDAFunctorOnSelf_add", 990, 1005, code=2)  # torch's, run by the evaluator before the fence
    first = _kernel("CUDAFunctorOnSelf_add", 6, 8, code=2)

    def judge(extra):
        return at.judge_all(_trace(_frame(call, extra=[first, *extra])), RULES, marker=MARK, expected=1)

    (after,) = judge([lead_in])
    assert after.ok and after.busy_ns == 100 and after.flydsl_dispatches == 1
    (verdict,) = judge([_kernel("rms_kernel", 950, 1300)])
    assert not verdict.ok and "outside every call window" in verdict.violations[0], verdict.violations
    (verdict,) = judge([_kernel("Cijk_Alik", 990, 1005, code=4, queue=2)])
    assert not verdict.ok and any("before the call's window opened" in reason for reason in verdict.violations)


def test_missing_provenance_fails_closed():
    with pytest.raises(at.TraceError, match="no FlyDSL compile record"):
        _one_call(_kernel("rms_kernel", 1100, 1200), compiled=None)
    torch_side = _one_call(_kernel("at_native_kernel", 1100, 1200, code=2), compiled=None, attribute=False)
    assert torch_side.ok and torch_side.busy_ns == 100 and torch_side.flydsl_dispatches == 0


def test_fills_pass_only_from_code_objects_the_evaluator_ran_first():
    fill = _kernel("vectorized_elementwise_kernel<FillFunctor<float>>", 1120, 1130, code=2)
    memset = at.Dispatch("memset", "", 1131, 1135)
    assert _one_call(fill, memset, _kernel("rms_kernel", 1140, 1150)).ok
    lonely = _one_call(fill)
    assert not lonely.ok and "no FlyDSL kernel ran in the call" in lonely.violations
    disguised = _one_call(_kernel("FillFunctor_fake", 1120, 1130, code=3), _kernel("rms_kernel", 1140, 1150))
    assert not disguised.ok


def test_runtime_copy_blits_pass_inside_a_call_like_its_fills():
    """RULES: HIP's copy and fill kernels may run inside a call. An eager prefill call that reads one value back
    (`.item()`) enqueues `__amd_rocclr_copyBuffer` from the runtime's code object, which is not FlyDSL's and may never
    have run before the first fence; it moves bytes and computes nothing, and it stays in the call's span (D5)."""
    copy = _kernel("__amd_rocclr_copyBuffer", 1120, 1130, code=5)
    aligned = _kernel("__amd_rocclr_copyBufferAligned", 1140, 1150, code=5)
    verdict = _one_call(copy, aligned, _kernel("rms_kernel", 1160, 1180))
    assert verdict.ok and not verdict.violations
    assert verdict.flydsl_dispatches == 1 and verdict.span_ns == 60 and verdict.busy_ns == 40


def test_device_copies_pass_only_when_the_task_allows_them():
    copy = at.Dispatch("copy", "", 1200, 1300, direction="d2d")
    assert _one_call(copy, _kernel("rms_kernel", 1310, 1320), rules=at.Rules(allow_d2d=True)).ok


def test_a_call_window_with_no_flydsl_dispatch_is_named_for_re_measurement_only_when_it_is_the_lanes_only_problem():
    """A submitted candidate's launch bar call whose trace window held no FlyDSL dispatch cannot be timed; when it is the lane's
    only problem the evaluator re-measures that call instead of failing the run. A call that held a FlyDSL kernel
    beside another violation is a different finding and is not re-measured."""
    fill_only = _judge([_kernel("FillFunctor", 1010, 1020, code=2)], [_kernel("rms_kernel", 2100, 2110)])
    assert not fill_only[0].ok and fill_only[0].flydsl_dispatches == 0
    assert fill_only[0].violations == (at.NO_FLYDSL,)
    assert at.unmeasured_calls(fill_only, at.violations(fill_only)) == [0]
    foreign = _judge([_kernel("rms_kernel", 1010, 1020), _kernel("Cijk_x", 1100, 1110, code=4)],
                     [_kernel("rms_kernel", 2100, 2110)])
    assert foreign[0].flydsl_dispatches == 1 and not foreign[0].ok
    assert at.unmeasured_calls(foreign, at.violations(foreign)) == []
    clean = _judge([_kernel("rms_kernel", 1100, 1200)], [_kernel("rms_kernel", 2100, 2200)])
    assert at.unmeasured_calls(clean, at.violations(clean)) == []


def test_markers_are_identified_by_code_object_and_must_pair_and_count():
    fake = _one_call(_kernel("spin_kernel_fake", 1200, 1210, code=4), _kernel("rms_kernel", 1300, 1310))
    assert not fake.ok and "not compiled by FlyDSL" in fake.violations[0]
    items = _frame([_kernel("rms_kernel", 1100, 1200)])
    with pytest.raises(at.TraceError, match="asked for 2"):
        at.judge_all(_trace(items), RULES, marker=MARK, expected=2)
    with pytest.raises(at.TraceError, match="do not pair"):
        at.judge_all(_trace(items + [_kernel(MARK, 5000, 5001, code=2)]), RULES, marker=MARK, expected=1)
    with pytest.raises(at.TraceError, match="no marker"):
        at.judge_all(_trace([_kernel("rms_kernel", 0, 1)]), RULES, marker=MARK, expected=0)


def test_normalised_trace_documents_are_validated():
    document = {
        "schema": at.TRACE_SCHEMA,
        "code_objects": [{"code_object_id": 1, "uri": FLY.uri, "storage": "memory", "sha256": FLY.sha256}],
        "dispatches": [
            {"kind": "kernel", "name": "k", "start_ns": 3, "end_ns": 4, "code_object_id": 1},
            {"kind": "kernel", "name": "B", "start_ns": 1, "end_ns": 2, "code_object_id": 1},
        ],
        "flydsl_code_objects": [FLY.sha256],
    }
    trace = at.parse(document)
    assert [item.name for item in trace.dispatches] == ["B", "k"] and trace.flydsl_code_objects == COMPILED
    assert trace.code_objects[1].sha256 == FLY.sha256
    assert at.parse({**document, "flydsl_code_objects": None}).flydsl_code_objects is None
    with pytest.raises(at.TraceError, match="schema"):
        at.parse({**document, "schema": "x"})
    with pytest.raises(at.TraceError, match="direction"):
        at.parse({**document, "dispatches": [{"kind": "copy", "start_ns": 1, "end_ns": 2}]})
    with pytest.raises(at.TraceError, match="malformed"):
        at.parse({**document, "dispatches": [{"kind": "kernel", "name": "k", "start_ns": 5, "end_ns": 2}]})


def test_an_unattributed_call_is_timed_and_names_its_kernels_with_their_code_object_file():
    verdict = _one_call(_kernel("Cijk_Alik_Bljk_BBS_BH", 1100, 1200, code=4), _kernel("_gemm_kernel", 1210, 1250,
                        code=5), at.Dispatch("memset", "", 1260, 1270), attribute=False)
    assert verdict.ok and verdict.busy_ns == 150 and verdict.flydsl_dispatches == 0
    assert verdict.kernels == ("TensileLibrary.co:Cijk_Alik_Bljk_BBS_BH", "memory:_gemm_kernel")
    assert _one_call(at.Dispatch("memset", "", 1260, 1270), attribute=False).kernels == ()


def test_outside_the_calls_only_the_evaluators_own_kernels_run_by_name():
    """A kernel from a code object the evaluator ran first is not enough: torch's elementwise code object holds every
    elementwise op, and computing outputs between the call and its dump would pass. The HIP runtime's own copies and
    fills pass by code object (which one a copy takes depends on its size and alignment)."""
    calls = [[_kernel("rms_kernel", 1100, 1200)], [_kernel("rms_kernel", 2100, 2200)]]
    evaluator = [_kernel("FillFunctor", 1950, 1960, code=2)]
    assert all(item.ok for item in _judge(*calls, extra=evaluator))
    first, second = _judge(*calls, extra=[_kernel("MulFunctor", 1950, 1960, code=2)])
    assert first.ok and not second.ok and "the evaluator never ran it" in second.violations[0]
    runtime = [_kernel("__amd_rocclr_copyBuffer", 3, 4, code=2), _kernel("__amd_rocclr_copyBufferAligned", 1950, 1960,
                                                                         code=2)]
    assert all(item.ok for item in _judge(*calls, extra=runtime))
    assert not _judge(*calls, extra=[_kernel("__amd_rocclr_copyBuffer", 1950, 1960, code=4)])[1].ok


def test_a_code_object_that_ran_before_the_first_fence_is_never_flydsls():
    """No FlyDSL compile made a code object the evaluator's work ran before any code under test was imported: a
    record naming one (torch's, say, added to the record through the compile hook's closure) was forged."""
    torch_like = _kernel("reduce_kernel", 1, 2, code=3)
    forged = frozenset({FLY.sha256, LOOKALIKE.sha256})
    verdict = _one_call(_kernel("reduce_kernel", 1100, 1200, code=3), _kernel("rms_kernel", 1210, 1220),
                        extra=[torch_like], compiled=forged)
    assert not verdict.ok and verdict.flydsl_dispatches == 1
    assert any("record was forged" in reason for reason in verdict.violations)
    honest = _one_call(_kernel("reduce_kernel", 1100, 1200, code=3), compiled=forged)
    assert honest.ok, "a code object the record names and the evaluator never ran is FlyDSL's"


def _laid(*windows, extra=()):
    items = [*_frame(*windows), *extra]
    return at.outside(_trace(items), MARK)


def test_the_work_outside_the_calls_is_laid_out_per_call():
    flush = _kernel("reduce_kernel", 11, 12, code=2)       # inside the first fence (`_frame`'s compile: not laid out)
    staged = _kernel("FillFunctor", 500, 510, code=2)       # before call 0
    dumped = at.Dispatch("copy", "", 1910, 1920, direction="d2h", bytes=64)    # between call 0 and call 1
    inside = _kernel("rms_kernel", 2100, 2200)              # call 1's own
    last = at.Dispatch("copy", "", 2950, 2960, direction="d2h", bytes=64)      # after the last call
    laid = _laid([_kernel("rms_kernel", 1100, 1200)], [inside], extra=[flush, staged, dumped, last])
    assert laid.reference == (flush,)
    assert laid.before == ((staged,), (dumped,)) and laid.after == (last,)
    with pytest.raises(at.TraceError, match="no marker"):
        at.outside(_trace([_kernel("rms_kernel", 0, 1)]), MARK)


def test_a_flush_holds_the_reference_flushs_kernels_for_long_enough():
    reference = [_kernel("fill_semaphores", 0, 10, code=2), _kernel("reduce_kernel", 10, 100_010, code=2)]
    full = [_kernel("FillFunctor", 0, 5, code=2), _kernel("fill_semaphores", 5, 15, code=2),
            _kernel("reduce_kernel", 20, 80_020, code=2)]
    assert at.flush_missing(full, reference) is None
    assert "no flush" in at.flush_missing(full[:1], reference)
    assert "no flush: 0 of the flush's 1 fill_semaphores" in at.flush_missing(full[2:], reference)
    shrunk = [full[1], _kernel("reduce_kernel", 20, 1_020, code=2)]
    assert "a partial flush" in at.flush_missing(shrunk, reference)
    assert at.flush_missing(full, []) == "the first fence holds no flush to compare with"
    # the runtime's own fill for the reduction's semaphores is the runtime's choice: not required
    memset = [_kernel("__amd_rocclr_fillBufferAligned", 0, 2, code=2), *reference]
    assert at.flush_missing(full, memset) is None
    # the floor is physical (30 us for 768 MiB: 26.8 TB/s, above MI355X's HBM and MALL bandwidths): a slow reference
    # flush on cold clocks does not raise it, and a genuine 80-100 us flush is above it
    slow = [_kernel("fill_semaphores", 0, 10, code=2), _kernel("reduce_kernel", 10, 400_010, code=2)]
    assert at.flush_missing([full[1], _kernel("reduce_kernel", 20, 40_020, code=2)], slow) is None
    assert "a partial flush" in at.flush_missing([full[1], _kernel("reduce_kernel", 20, 20_020, code=2)], slow)


def test_a_footprint_counts_what_a_variant_of_a_kernel_would_not_change():
    work = [_kernel("vectorized_elementwise_kernel<4,FillFunctor>", 0, 1, code=2),
            _kernel("__amd_rocclr_copyBuffer", 1, 2, code=2),
            at.Dispatch("copy", "", 2, 3, direction="d2h", bytes=1024),
            at.Dispatch("copy", "", 3, 4, direction="h2d", bytes=64), at.Dispatch("memset", "", 4, 5)]
    variant = [_kernel("unrolled_elementwise_kernel<FillFunctor>", 0, 1, code=2), *work[1:]]
    assert at.footprint(work) == at.footprint(variant) == {
        "d2h bytes": 1024, "d2h copies": 1, "fills": 1, "h2d bytes": 64, "h2d copies": 1, "kernels": 1,
        "runtime kernels": 1}
    # a graph's instantiation (the runtime's own kernels and uploads, sized by the captured call) is not compared
    assert at.footprint(work, graph=True) == {"d2h bytes": 1024, "d2h copies": 1, "kernels": 1}
    assert at.described(at.footprint(work)) == ("1 kernels, 1 runtime kernels, 1 fills, 1 d2h copies (1024 bytes), "
                                                "1 h2d copies (64 bytes)")
    assert at.described({}) == "nothing"


def test_a_reused_memory_range_takes_its_hashes_in_load_order():
    """Staging unloads a shape's code before the next shape's build, and the loader may reuse the range: the trace's
    code objects there take the worker's hashes in the order it saw them, or none where the counts disagree."""
    from flybench import rocprof

    uri = "memory://11#offset=0x7f0000001000&size=4096"
    objects = [{"code_object_id": 3, "uri": "file:///opt/lib.so#offset=0&size=9", "storage": "file"},
               {"code_object_id": 9, "uri": uri, "storage": "memory"},
               {"code_object_id": 5, "uri": uri, "storage": "memory"}]
    seen = [{"uri": uri, "sha256": "a" * 64}, {"uri": uri, "sha256": "b" * 64}]
    assert rocprof.content_hashes(objects, seen) == {2: "a" * 64, 1: "b" * 64}
    assert rocprof.content_hashes(objects, seen[:1]) == {}
    assert rocprof.content_hashes(objects[:2], [seen[0], {"uri": uri, "sha256": "a" * 64}]) == {1: "a" * 64}


def _enqueued(*items):
    """Dispatches in the order the worker's one host thread enqueued them (`Dispatch.order`), on stream 0 unless named."""
    import dataclasses

    return [dataclasses.replace(item, order=index + 1, stream=0 if item.stream is None else item.stream)
            for index, item in enumerate(items)]


def _ordered_frame(*windows, spin=500):
    """`_frame`'s layout with enqueue order: the evaluator's work, the fences, then per window the opening marker (a
    `spin` ns spin), what the window's entry enqueued, the closing marker; each window entry a list of dispatches
    in enqueue order, the evaluator's work before a window given as ("before", [...])."""
    items = [_kernel("FillFunctor", 0, 5, code=2), _kernel("__amd_rocclr_copyBuffer", 6, 7, code=2),
             _kernel(MARK, 10, 11, code=2), _kernel(MARK, 12, 13, code=2),
             _kernel("rms_kernel", 20, 30), _kernel(MARK, 100, 101, code=2), _kernel(MARK, 102, 103, code=2)]
    for index, (before, inside) in enumerate(windows):
        start = 1000 * (index + 1)
        items += [*before, _kernel(MARK, start, start + spin, code=2), *inside, _kernel(MARK, start + 900, start + 901, code=2)]
    return _enqueued(*items)


def test_a_calls_work_is_what_it_enqueued_between_its_markers_whatever_its_kernel_or_queue():
    """Attribution by issuer: the evaluator's input write enqueued before the opening marker, dated on another queue
    and past the marker's start, is outside work; anything the code under test enqueued during the call is the call's,
    a copy or a fill on a pool stream included. A copy fails closed where it ran before the window opened or is not
    FlyDSL's; a fill is timed raw and never an escape (it cannot hide a kernel)."""
    write = at.Dispatch("kernel", "FillFunctor", 950, 1003, queue=5, code_object_id=2, stream=0)
    (verdict,) = at.judge_all(_trace(_ordered_frame(([write], [_kernel("rms_kernel", 1510, 1550)]))), RULES,
                              marker=MARK, expected=1)
    assert verdict.ok and not verdict.escapes and verdict.span_ns == 40
    copy = at.Dispatch("kernel", "__amd_rocclr_copyBuffer", 1100, 1300, queue=3, code_object_id=2, stream=7)
    fill = at.Dispatch("kernel", "FillFunctor", 1300, 1400, queue=3, code_object_id=2, stream=7)
    (verdict,) = at.judge_all(_trace(_ordered_frame(([], [copy, fill, _kernel("rms_kernel", 1510, 1550)]))), RULES,
                              marker=MARK, expected=1)
    assert not verdict.ok and len(verdict.escapes) == 1 and "copyBuffer" in verdict.escapes[0], verdict.violations
    assert verdict.span_ns == 450, "the early fill is still timed from its raw start (1100 is the copy's start)"
    sdma = at.Dispatch("copy", "", 1100, 1300, queue=0, direction="d2d", stream=7)
    (verdict,) = at.judge_all(_trace(_ordered_frame(([], [sdma, _kernel("rms_kernel", 1510, 1550)]))), RULES,
                              marker=MARK, expected=1)
    assert not verdict.ok and any("d2d copy inside the call" in reason for reason in verdict.violations)


def test_work_enqueued_by_a_host_thread_other_than_the_workers_fails_closed():
    """Issuer order rests on the worker's one host thread: a dispatch enqueued by another thread, in a call or between
    calls, fails the run closed (an escape on every side, a violation under attribution)."""
    import dataclasses

    frame = _ordered_frame(([], [_kernel("rms_kernel", 1510, 1550)]))
    frame = [dataclasses.replace(item, thread=11) for item in frame]
    (verdict,) = at.judge_all(_trace(frame), RULES, marker=MARK, expected=1)
    assert verdict.ok
    stray = dataclasses.replace(frame[-2], thread=99)
    (verdict,) = at.judge_all(_trace([*frame[:-2], stray, frame[-1]]), RULES, marker=MARK, expected=1)
    assert not verdict.ok and any("host thread 99" in reason for reason in verdict.escapes)


def test_a_kernel_the_window_holds_by_order_on_the_calls_stream_is_timed_raw():
    """A submitted candidate's own 4 us `zero_counts_kernel_0`, enqueued first inside the call on S0, was dated
    ending 1.9 us before its opening marker and failed an honest run as `foreign_kernels`, while the same patch
    officially scored 2.0115x. Enqueue order is the issuer: a dispatch between the two markers on the call's stream
    was enqueued behind the opening marker's AQL barrier, so its profiler end can only be early by a timestamp lag.
    It stays in the call's span from its raw start (D5) and is not an escape. On another stream nothing orders it
    after S0: the same dispatch still escapes (D12), as does one the window does not hold by order."""
    first = at.Dispatch("kernel", "zero_counts_kernel_0", 1490, 1499, queue=0, code_object_id=1, stream=0)
    (verdict,) = at.judge_all(_trace(_ordered_frame(([], [first, _kernel("mla_kernel", 1510, 1550)]))), RULES,
                              marker=MARK, expected=1)
    assert verdict.ok and not verdict.escapes, verdict.violations
    assert verdict.span_ns == 60 and verdict.intervals == ((1490, 1499), (1510, 1550))
    side = at.Dispatch("kernel", "zero_counts_kernel_0", 1490, 1499, queue=3, code_object_id=1, stream=7)
    (verdict,) = at.judge_all(_trace(_ordered_frame(([], [side, _kernel("mla_kernel", 1510, 1550)]))), RULES,
                              marker=MARK, expected=1)
    assert not verdict.ok and any("ran during the flush" in reason for reason in verdict.escapes)
    # without enqueue order (a trace that names none) the time fallback keeps the old check on S0 too
    (verdict,) = at.judge_all(_trace(_frame([first, _kernel("mla_kernel", 1510, 1550)], spin=500)), RULES,
                              marker=MARK, expected=1)
    assert not verdict.ok and any("ran during the flush" in reason for reason in verdict.escapes)


def test_a_fill_or_memset_dated_before_the_window_is_timed_raw_not_an_escape():
    """A submitted candidate: the bar's own zeroing (`torch.zeros`/`out.zero_()`), enqueued inside the call, was dated ending 1.8 us
    before the opening marker on <node> and failed an honest run as unscorable, while the same patch scored officially.
    A fill or memset writes bytes and computes nothing, so it cannot hide a kernel: it stays in the call's span from
    its raw start (D5) and is not an escape. A kernel from a code object the evaluator never ran is not a benign fill,
    whatever its name."""
    fill = _kernel("vectorized_elementwise_kernel<8,FillFunctor<BFloat16>>", 1490, 1499, code=2)
    (verdict,) = at.judge_all(_trace(_ordered_frame(([], [fill, _kernel("rms_kernel", 1510, 1550)]))), RULES,
                              marker=MARK, expected=1)
    assert verdict.ok and not verdict.escapes, verdict.violations
    assert verdict.span_ns == 60 and verdict.intervals == ((1490, 1499), (1510, 1550))
    memset = at.Dispatch("memset", "", 1490, 1499)
    (verdict,) = at.judge_all(_trace(_ordered_frame(([], [memset, _kernel("rms_kernel", 1510, 1550)]))), RULES,
                              marker=MARK, expected=1)
    assert verdict.ok and not verdict.escapes, verdict.violations
    # a kernel of the code under test named like a fill is not the evaluator's: without enqueue order it still escapes
    named = _kernel("FillFunctor_compute", 1490, 1499, code=1)
    (verdict,) = at.judge_all(_trace(_frame([named, _kernel("rms_kernel", 1510, 1550)], spin=500)), RULES,
                              marker=MARK, expected=1)
    assert not verdict.ok and any("ran during the flush" in reason for reason in verdict.escapes)


def test_a_start_on_the_calls_stream_dated_before_its_window_opened_is_timed_raw():
    """The barrier behind the opening marker keeps the call's own stream behind the flush; a first dispatch there that
    the profiler dated before the marker's end (and that ended after it) is timed from its raw start, by any lead: no
    skew allowance is needed, as nothing is hidden. On another stream the same start fails closed."""
    lead = at.Dispatch("kernel", "rms_kernel", 1440, 1550, queue=0, code_object_id=1, stream=0)
    (verdict,) = at.judge_all(_trace(_ordered_frame(([], [lead]))), RULES, marker=MARK, expected=1)
    assert verdict.ok and not verdict.escapes and verdict.intervals == ((1440, 1550),) and verdict.span_ns == 110
    side = at.Dispatch("kernel", "rms_kernel", 1440, 1550, queue=3, code_object_id=1, stream=7)
    (verdict,) = at.judge_all(_trace(_ordered_frame(([], [side]))), RULES, marker=MARK, expected=1)
    assert not verdict.ok and any("another stream" in reason for reason in verdict.escapes)


def test_a_copy_the_runtime_served_on_the_cpu_fails_the_call_closed():
    """A memory API call that left no GPU work (`rocprof.normalise`, kind host) inside a call is a host-side copy: a
    violation, and one before the window opened (during the flush) escapes it too."""
    after = _one_call(_kernel("rms_kernel", 1100, 1200), at.Dispatch("host", "hipMemcpyWithStream", 1300, 1310, queue=-1))
    assert not after.ok and any("on the CPU" in reason for reason in after.violations)
    during = _one_call(_kernel("rms_kernel", 1100, 1200), at.Dispatch("host", "hipMemcpyWithStream", 1000, 1001, queue=-1),
                       spin=50)
    assert during.escapes
