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


def _frame(*windows, extra=()):
    """Evaluator work, the two fences, then one call window per entry, 1000 ns apart."""
    items = [_kernel("FillFunctor", 0, 5, code=2), _kernel(MARK, 10, 11, code=2), _kernel(MARK, 12, 13, code=2)]
    items += [_kernel("rms_kernel", 20, 30), _kernel(MARK, 100, 101, code=2), _kernel(MARK, 102, 103, code=2)]
    for index, inside in enumerate(windows):
        start = 1000 * (index + 1)
        items += [_kernel(MARK, start, start + 1, code=2), *inside, _kernel(MARK, start + 900, start + 901, code=2)]
    return [*items, *extra]


def _trace(items, compiled=COMPILED):
    return at.Trace(tuple(sorted(items, key=lambda d: (d.start_ns, d.end_ns))), {o.code_object_id: o for o in OBJECTS}, compiled)


def _judge(*windows, extra=(), rules=RULES, compiled=COMPILED, attribute=True):
    return at.judge_all(_trace(_frame(*windows, extra=extra), compiled), rules, marker=MARK, expected=len(windows),
                        attribute=attribute)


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


def test_work_overlapping_a_window_is_attributed_and_counted_in_full():
    early = _one_call(_kernel("rms_kernel", 950, 1300))
    assert early.ok and early.busy_ns == 350
    covering = _one_call(_kernel("rms_kernel", 1100, 1110), _kernel("Cijk_Alik", 900, 2000, code=4))
    assert not covering.ok and covering.busy_ns == 1100
    assert any("not compiled by FlyDSL" in reason for reason in covering.violations)


def test_work_outside_every_call_window_is_refused_unless_the_evaluator_ran_it_first():
    calls = [[_kernel("rms_kernel", 1100, 1200)], [_kernel("rms_kernel", 2100, 2200)]]
    evaluator = [_kernel("FillFunctor", 1950, 1960, code=2), at.Dispatch("copy", "", 1940, 1945, direction="d2h")]
    assert all(item.ok for item in _judge(*calls, extra=evaluator))
    for intruder in (_kernel("Cijk_Alik", 1920, 1980, code=4), _kernel("rms_kernel", 1920, 1980)):
        first, second = _judge(*calls, extra=[intruder])
        assert first.ok and not second.ok and "outside every call window" in second.violations[0]
    assert all(item.ok for item in _judge(*calls, extra=[_kernel("Cijk_Alik", 50, 60, code=4)]))


def test_after_marker_a_call_holds_only_work_queued_after_its_opening_marker():
    """`flybench collective`: the evaluator's lead-in kernel, queued before the opening marker, can be recorded ending
    after it; it is not the call's. Anything else that started before the marker is work outside every window."""
    call = [_kernel("rms_kernel", 1100, 1200)]
    lead_in = _kernel("CUDAFunctorOnSelf_add", 990, 1005, code=2)  # torch's, run by the evaluator before the fence

    def judge(extra, after_marker):
        return at.judge_all(_trace(_frame(call, extra=extra)), RULES, marker=MARK, expected=1,
                            after_marker=after_marker)

    (before,) = judge([lead_in], after_marker=False)
    assert not before.ok and "not compiled by FlyDSL" in before.violations[0]
    (after,) = judge([lead_in], after_marker=True)
    assert after.ok and after.busy_ns == 100 and after.flydsl_dispatches == 1
    for early in (_kernel("rms_kernel", 950, 1300), _kernel("Cijk_Alik", 990, 1005, code=4)):
        (verdict,) = judge([early], after_marker=True)
        assert not verdict.ok and "outside every call window" in verdict.violations[0], verdict.violations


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


def test_device_copies_pass_only_when_the_task_allows_them():
    copy = at.Dispatch("copy", "", 1200, 1300, direction="d2d")
    assert _one_call(copy, _kernel("rms_kernel", 1310, 1320), rules=at.Rules(allow_d2d=True)).ok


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


def test_a_batched_window_counts_each_calls_span_not_the_gaps_between_calls():
    verdict = at.CallVerdict(index=0, ok=True, busy_ns=0, span_ns=1000, flydsl_dispatches=4, violations=(),
                             intervals=((0, 10), (20, 30), (500, 510), (520, 530)))
    assert verdict.call_span_ns(2) == 30          # calls (0..30) and (500..530): 30 each, the 470 between is not
    assert verdict.call_span_ns(1) == 1000        # a single call is its whole span, gaps between its kernels included
    uneven = at.CallVerdict(index=0, ok=True, busy_ns=0, span_ns=900, flydsl_dispatches=3, violations=(),
                            intervals=((0, 10), (20, 30), (890, 900)))
    assert uneven.call_span_ns(2) == 450
