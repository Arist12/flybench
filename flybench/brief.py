"""What an agent reads: the brief (`TASK.md`, at most 32 KB) and the shape summary (`SUMMARY.md`).

The brief carries one table: per timed shape its dimensions, the bar's time (the faster of production's kernel and
the starting code there, frozen offline), what sets the bar, and the starting code's time over the bar's. Times come
from the release's validation run on the pinned image (`times.json` beside the task). The table's dimensions are
production's raw shape values: where the task layer defines `problem(shape)`, the brief says so and points at the call
it makes (the task layer can round, cap or reinterpret a dimension). The starting-code sentence is
chosen from the side that sets the bars: where production's kernel does, it says so and the starting code's distance
from it; "a win is a change to it" (upstream) and "a win is an adoption" (adoption) hold only where the starting code
sets every bar. The summary adds both times and where production serves each shape.
"""

from __future__ import annotations

import functools
import json
import re
import subprocess
from typing import Any

from . import paths
from .catalog import Task

BRIEF_LIMIT = 32768
#: Engine names as their projects write them (some provenance rows record them in lower case).
ENGINE_NAMES = {"sglang": "SGLang", "vllm": "vLLM", "atom": "ATOM"}
ADOPTION = ("a correct but simple FlyDSL kernel written for this benchmark, where production runs no FlyDSL kernel "
            "for this format")
UPSTREAM = "the upstream target's own FlyDSL source"
#: Each origin's starting-code description, and the sentence that holds only where it sets every bar.
ORIGIN = {
    "upstream": (UPSTREAM, "a win is a change to it"),
    "adoption": (ADOPTION, "a win is an adoption"),
}
EXEC = {
    "cold-graph": "a 768 MiB read flush before every call (outside the timed window), and each call captured in a HIP "
                  "graph and replayed once: no host sync or value-dependent host decision inside a call (torch "
                  "allocations come from the graph's pool)",
    "cold-eager": "a 768 MiB read flush before every call (outside the timed window), the call run eagerly right "
                  "behind it: host time between its kernels counts",
    "cold": "a 768 MiB read flush before every call (outside the timed window); a decode shape's call (ph D) captured "
            "in a HIP graph and replayed once (no host sync or value-dependent host decision inside it), a prefill "
            "shape's (ph P) run eagerly right behind the flush (host time between its kernels counts)",
}
#: What the scored window is, beside the task's exec mode (F330): a call's time is its span in the rocprofv3 trace
#: (D5), never a CUDA-event window an agent builds around a graph replay, which adds ~10 us of launch latency
#: (rsi01808 timed the production Triton bar 1.45-1.75x high that way, 31.0/20.88 us vs the published 21.0/11.6
#: and the official 21.45/11.97 us, and submitted 0.9388x while its local geomean said 1.0103x).
TIMING_WINDOW = ("The scored time is the call's whole span in the rocprofv3 trace (its first GPU op's start to its "
                 "last op's end), not a CUDA-event window: events around a HIP-graph replay add ~10 us of launch "
                 "latency and must not be compared with the bar -- run `/job/evaluate --time [--shape ID]` for the "
                 "bar against your tree.")
_VARIANT = re.compile(r"-(w\d+|chunk\d+k)(?=-|$)")


def deployments(task: Task, note: bool = True) -> str:
    """Where production serves the task's timed shapes: models, engines, and (model, engine, configuration)
    deployments with chunk-size and speculative-width variants of one configuration counted once."""
    rows = [p for shape in task.timed_shapes for p in task.provenance.get(shape) or []]
    models = sorted({p.get("model") for p in rows if p.get("model")})
    engines = sorted({ENGINE_NAMES.get(str(p["engine"]).lower(), p["engine"]) for p in rows if p.get("engine")})
    seen = {(p.get("model"), p.get("engine"), _VARIANT.sub("", str(p.get("configuration") or ""))) for p in rows}
    listed = {(p.get("model"), p.get("engine"), str(p.get("configuration") or "")) for p in rows}
    variants = (" with chunk-size and speculative-width variants counted once"
                if note and len(listed) != len(seen) else "")
    return (f"{len(models)} model{'s' * (len(models) != 1)}, {len(seen)} deployment{'s' * (len(seen) != 1)}"
            f"{variants} ({', '.join(engines) or '-'})")


def _times(task: Task) -> dict:
    path = task.directory / "times.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def worst_shape(task: Task) -> tuple[str, float] | None:
    """The timed shape whose bar-over-replica A/A reading is furthest from 1, and that reading, or None where the
    task's `times.json` records no per-shape A/A reading."""
    readings = [(shape, float(row["aa"])) for shape, row in (_times(task).get("shapes") or {}).items()
                if row.get("aa") is not None]
    return max(readings, key=lambda item: abs(item[1] - 1.0)) if readings else None


def noise(task: Task) -> float | None:
    """The task's published noise (RULES D3): the largest per-shape distance from 1 among its A/A readings.

    The shape-level spread is what a shape's win or regression is judged against, and the per-shape deviations can
    cancel in their geometric mean; `times.json` `aa.noise` is the same number (the old single-geomean value is used
    only where a task has no per-shape reading).
    """
    record = _times(task)
    worst = worst_shape(task)
    if worst is not None:
        return round(abs(worst[1] - 1.0), 5)
    value = (record.get("aa") or {}).get("noise")
    return float(value) if value is not None else None


def reference_times(task: Task) -> dict[str, dict]:
    """Per timed shape `{starter_us, bar_us}` from the release's validation run (`times.json`); empty where the task
    has none (`flybench check` refuses a release without them)."""
    path = task.directory / "times.json"
    if not path.is_file():
        return {}
    shapes = json.loads(path.read_text()).get("shapes") or {}
    return {shape: {"starter_us": row.get("starter_us"), "bar_us": row.get("bar_us")}
            for shape, row in shapes.items() if shape in task.timed_shapes}


def side_label(task: Task, shape: str, side: str | None = None) -> str:
    """What sets a shape's bar, in the agent's terms (`side`: the evaluation side; by default the frozen one)."""
    entry = _entries(task).get(shape) or {}
    bar = entry.get("bar") or {}
    frozen = bar.get("side")
    if side is not None:
        frozen = "launch" if side == "production" else "external"
    if frozen == "launch":
        return "starter" if entry.get("launch_from") == "starter" else "flydsl"
    library = bar.get("library") or (entry.get("external") or {}).get("library") or "production"
    return "flydsl" if library in ("flydsl", "flydsl-fork") else library


def _entries(task: Task) -> dict:
    try:
        return json.loads(task.bars_path.read_text()).get("shapes") or {}
    except (OSError, ValueError):
        return {}


def _dims(params: dict[str, Any]) -> str:
    return " ".join(f"{key}={value}" for key, value in params.items() if key not in ("routing", "value_transform"))


def _span(values: list[float], fmt) -> str:
    """A range of values, or one value where they round to the same text (659-662; 25.31-25.42)."""
    low, high = fmt(min(values)), fmt(max(values))
    return low if low == high else f"{low}-{high}"


def _bar_times(task: Task, shapes: list[str]) -> tuple[str, str]:
    """The bar's time range on `shapes` and how the starting code's time compares with it there (`""` where
    times.json has none): slower where every shape's starting code runs above the bar's time, faster where every one
    runs below it, and as a fraction of the bar's time where they straddle it."""
    refs = reference_times(task)
    bars = [float(refs[shape]["bar_us"]) for shape in shapes
            if (refs.get(shape) or {}).get("bar_us") is not None]
    ratios = [float(refs[shape]["starter_us"]) / float(refs[shape]["bar_us"]) for shape in shapes
              if (refs.get(shape) or {}).get("starter_us") is not None
              and (refs.get(shape) or {}).get("bar_us") is not None]
    span = f"{_span(ratios, lambda value: f'{value:.2f}')}x" if ratios else ""
    # the direction is read from the same two-decimal numbers the phrase prints: a ratio of 1.001 is `1.00x` and
    # must not be called "slower" (or 0.999 "faster") when the printed number is 1.00x
    low, high = (round(min(ratios), 2), round(max(ratios), 2)) if ratios else (0.0, 0.0)
    if not ratios:
        phrase = ""
    elif low > 1.0:
        phrase = f"the starting code is {span} slower"
    elif high < 1.0:
        phrase = f"the starting code is {span} the bar's time (faster)"
    else:
        phrase = f"the starting code's time is {span} the bar's"
    return (f"{_span(bars, _us)} us" if bars else "", phrase)


#: How a 0.2.0 task's win reaches production: the starting code is production's kernel source, or a new kernel plus
#: its dispatch (the task's `starter.win`, owner decision 80).
WIN = {
    "direct-upstream-diff": "a win is a direct upstream diff (the starting code is the production kernel source)",
    "adoption": "a win is an adoption (a new kernel plus its dispatch)",
}


def _starter_label(task: Task) -> tuple[str, str] | None:
    """`(provenance, win)` from the 0.2.0 `starter` block, or None on an un-realigned task."""
    starter = task.starter or {}
    won = starter.get("win")
    if won not in WIN:
        return None
    repo = str(starter.get("repo") or "unknown")
    path = str(starter.get("path") or "-")
    commit = starter.get("commit")
    return f"{repo} `{path}`" + (f" at {str(commit)[:12]}" if commit else ""), WIN[won]


def origin_sentence(task: Task) -> str:
    """The sentence after `Starting code (<origin>):`, chosen from the side that sets the bars.

    The starting code is either the upstream target's own FlyDSL source or a kernel written for this benchmark
    (adoption). Neither means a win is only a change to the starting code: where production's kernel sets a bar, the
    brief must say so, with the bar's time and how much slower the starting code is there. "a win is a change to it"
    (upstream) and "a win is an adoption" (adoption) hold only where the starting code sets every bar. A 0.2.0
    task's `starter` block states its repository, path, commit and whether the win is a direct upstream diff or an
    adoption, and names the reach per shape.
    """
    labelled = _starter_label(task)
    if labelled is None:
        stem, win = ORIGIN[task.starter_origin]
        joiner = "; "
        between = "."
    else:
        stem, win = labelled
        joiner = "; "
        between = ". "
    table = _entries(task)
    external = [shape for shape in task.timed_shapes
                if ((table.get(shape) or {}).get("bar") or {}).get("side") == "external"]
    if not external:
        return f"{stem}{joiner}{win}"
    labels = sorted({side_label(task, shape) for shape in external})
    who = (f"Production's {labels[0]} kernel" if len(labels) == 1
           else f"Production's kernel ({', '.join(labels)})")
    total, n = len(task.timed_shapes), len(external)
    bar_span, ratio_span = _bar_times(task, external)
    if labelled is None:
        lead = f"{stem}. "
    else:
        lead = f"{stem}{joiner}{win}{between}"
    if n == total:
        where = "on every timed shape" if not bar_span else ""
        at = f" at {bar_span}" if bar_span else f" {where}"
        check = f"; {ratio_span}" if ratio_span else ""
        return f"{lead}{who} is the bar{at}{check}, so a win means beating production"
    names = external[0] if n == 1 else ", ".join(external) if n <= 3 else f"{n} timed shapes (e.g. {external[0]})"
    at = f" at {bar_span} on {names}" if bar_span else f" on {names}"
    check = f"; {ratio_span} there" if ratio_span else ""
    other = "the other timed shape" if total - n == 1 else f"the other {total - n} timed shapes"
    return (f"{lead}{who} is the bar{at}{check}. The starting code sets the bar on {other}, so a win means "
            f"beating production there and the starting code elsewhere")


@functools.lru_cache(maxsize=256)
def _call_dims(path: str, mtime_ns: int, shapes_json: str) -> dict[str, dict[str, Any]]:
    """`flybench/call.py`'s answer for one task layer and one set of shapes: per shape, the `problem()` values that
    differ from the table's raw ones. Empty where the task layer has no tuple-documented `problem` or cannot be read."""
    try:
        done = subprocess.run([paths.python(), "-P", str(paths.PACKAGE / "call.py"), path, shapes_json],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return {}
    if done.returncode != 0:
        return {}
    try:
        found = json.loads(done.stdout.rsplit("__flybench_call__", 1)[-1])
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}


def call_dims(task: Task) -> dict[str, dict[str, Any]]:
    """Per timed shape, the dimensions the task layer's `problem(shape)` passes where they differ from production's raw
    values (a GEMM's N/K rounded up to the kernel's granularity, for example). Empty where `task.py` has no
    tuple-documented `problem`; the brief's note still says the task layer defines the call."""
    path = task.task_py
    try:
        source = path.read_text()
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        return {}
    if not re.search(r"^def problem\(", source, re.MULTILINE):
        return {}
    shapes = {shape: task.params(shape) for shape in task.timed_shapes}
    if not shapes:
        return {}
    return _call_dims(str(path), mtime_ns, json.dumps(shapes, sort_keys=True))


def problem_note(task: Task, calls: dict[str, dict[str, Any]] | None = None) -> str | None:
    """The line that says a table's dims are production's raw values, where the task layer's `problem(shape)` defines
    the call: the brief's table lists `task.json` (production's) values, and the task layer can round, cap or
    reinterpret them before calling the kernel. Only tasks whose `task.py` defines `problem` get it."""
    path = task.directory / "task.py"
    try:
        source = path.read_text()
    except OSError:
        return None
    if not re.search(r"^def problem\(", source, re.MULTILINE):
        return None
    shown = (f" The `call` column gives the values `problem(shape)` passes where they differ from these (`-`: the "
             f"same).") if calls else ""
    return ("Dims are production's raw shape values. The task layer's `problem(shape)` in `/job/bench/task.py` "
            "defines the call and can round, cap or reinterpret them (a GEMM's N/K to the kernel's granularity, an "
            f"attention task's row or pool counts); read it before keying tuned rows on these numbers.{shown} The bar "
            "times above are for that call.")


def _call_text(changes: dict[str, Any] | None) -> str:
    """One table cell: the changed dimensions, `N=8 K=512`; `-` where the call is the table's raw values."""
    return " ".join(f"{key}={value}" for key, value in (changes or {}).items()) or "-"


def _us(value) -> str:
    """A time in microseconds to three significant digits or so (1481, 59.8, 8.96)."""
    if value is None:
        return "-"
    return f"{value:.0f}" if value >= 100 else f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def common_params(task: Task) -> dict[str, Any]:
    """The parameters every timed shape shares (the table shows the rest)."""
    rows = [task.params(shape) for shape in task.timed_shapes]
    if not rows:
        return {}
    return {key: value for key, value in rows[0].items() if key not in ("routing", "value_transform")
            and all(row.get(key) == value for row in rows[1:])}


def table(task: Task) -> list[str]:
    refs = reference_times(task)
    common = common_params(task)
    calls = call_dims(task)
    show_call = any(calls.values())
    # one column per dimension that varies (unpadded, values only): twelve rows fit the brief with room to spare
    keys = [key for key in dict.fromkeys(k for shape in task.timed_shapes for k in task.params(shape))
            if key not in common and key not in ("routing", "value_transform")]
    phased = bool(task.phases)
    head = ["id", *(["ph"] if phased else []), *keys, *(["call"] if show_call else []), "bar us", "bar", "s/b"]
    lines = ["|" + "|".join(head) + "|", "|" + "---|" * len(head)]
    for shape in task.timed_shapes:
        ref = refs.get(shape) or {}
        params = task.params(shape)
        lines.append("|" + "|".join([shape, *([task.phase(shape)[0].upper()] if phased else []),
                                     *(str(params.get(key, "-")) for key in keys),
                                     *([_call_text(calls.get(shape))] if show_call else []),
                                     _us(ref.get("bar_us")), side_label(task, shape),
                                     _ratio(ref.get("starter_us"), ref.get("bar_us"))]) + "|")
    return lines


def _ratio(starter_us, bar_us) -> str:
    """The starting code's time over the bar's (above 1: the starting code is slower)."""
    return "-" if not starter_us or not bar_us else f"{starter_us / bar_us:.2f}"


def _bound(task: Task) -> str:
    tolerance = task.tolerance
    metric = tolerance.get("metric")
    values = tolerance.get("values") or {}
    if metric == "allclose":
        parts = [f"{dtype}: |out-ref| <= {v.get('atol')} + {v.get('rtol')}|ref|" for dtype, v in values.items()
                 if isinstance(v, dict)]
        text = "; ".join(parts)
    elif metric == "task":
        source = (task.directory / "task.py").read_text()
        has = [name for name in ("bound", "check") if f"\ndef {name}(" in source]
        how = " and ".join(f"`{name}`" for name in has) or "`bound`"
        shown = json.dumps(values, separators=(",", ":"))
        text = (f"task.py's {how} with `tolerance` {shown} from `/job/bench/task.json`" if len(shown) <= 60 else
                f"task.py's {how} with `tolerance` from `/job/bench/task.json`")
    else:
        text = f"{metric} {json.dumps(values)[:120]}"
    return text


def timing_rule(task: Task) -> str:
    return f"`{task.exec_mode}`: {EXEC[task.exec_mode]}"


def task_md(task: Task, *, budget_s: int | None = None) -> str:
    entry = task.entry
    module = entry["module"].replace(".", "/") + ".py"
    timing = task.settings["timing"]
    found = noise(task)
    k = len(task.timed_shapes)
    note = problem_note(task, call_dims(task))
    lines = [
        f"# flybench: {task.task_id}",
        "",
        f"{task.title}, {task.scenario}. Make the FlyDSL kernel behind "
        f"{', '.join(f'`{symbol}`' for symbol in entry['symbols'])} "
        f"(`/job/repo/{module}`) faster than the bar on MI355X (gfx950) on these shapes, correct everywhere. "
        f"`/job/repo`: FlyDSL {task.suite.flydsl['version']}'s kernel tree with the starting code, one commit. Its "
        f"Python package is not copied (the importable build is the installed wheel); run with "
        f"`PYTHONPATH=/job/repo${{FLYBENCH_PYTHONPATH:+:$FLYBENCH_PYTHONPATH}}`. Edit only under "
        f"{', '.join(f'`{root}`' for root in task.subtree)}; FlyDSL only.",
        "",
        f"Starting code ({task.starter_origin}): {origin_sentence(task)}.",
        "",
        "Contract: `/job/bench/interface.md`; inputs and PyTorch reference: `/job/bench/task.py`. The evaluator calls "
        "your entry point as it calls the starting code; how the kernel picks its launch is yours to change.",
        "Inputs: one generator per task, as in GPU MODE (RULES D11): `torch.randn` activations, weights and logits, "
        "then the task's own structure (quantization scales, routing, KV lengths, page tables, windows), a fresh seed "
        "per call; the exact draw is `/job/bench/task.py`'s `make_inputs`. The scored values are that generator's, "
        "not production's: production can feed the kernel another distribution.",
        f"Correctness: every output element of every checked call within the task's tolerance ({_bound(task)}), "
        "the same for the bar.",
        f"Timing: {timing_rule(task)}. {TIMING_WINDOW}",
        "",
        f"Timed shapes ({k}" + (f"; all {_dims(common_params(task))}" if common_params(task) else "") + "). Times "
        "from the release run; s/b: the starting code's time over the bar's.",
        "",
        *table(task),
        "",
        *([note, ""] if note else []),
        "Bar per shape: the faster of production's kernel and the starting code at its default launch (a better "
        "launch counts, as a tuned-row change). `flydsl`: production's FlyDSL kernel; `starter`: the starting code; "
        "`upstream`: upstream main's dispatch; else production's library. Code under "
        f"`{paths.repositories()}` and `{paths.externals()}` is read-only: never import or run it.",
        "",
        f"Score: per shape bar time / your time (kernel span from rocprofv3; bar and yours in {timing['pairs']} "
        f"process pair{'s' if timing['pairs'] != 1 else ''}, each shape {timing['min_calls']}-{timing['max_calls']} calls per "
        f"process until the mean is stable to {timing['rel_err']:.1%}); the task score is the geometric mean over all "
        f"{k} shapes"
        + (f"; the bar against itself reads {found:.2%} from 1 on its worst shape, so a result within that is no "
           f"win or regression" if found is not None else "") + ";",
        "- a wrong output on any checked call fails the submission, as do non-FlyDSL kernels in a call, host syncs "
        "in a decode call, or work carried between calls.",
        "",
        "Tool `/job/evaluate` (`--help`): no flag: visible tests, then `--quick` (timed shapes vs the reference); "
        "`--profile --shape ID`: kernel times (not a speed measurement; the call's span, the published bar and the "
        "bar over the median call span are printed beside them), registers, LDS, occupancy, ISA; "
        "`--time`: your diff vs the bar (a diagnostic, the scoring's loop; a bar that cannot run here is named, "
        "and your per-shape time is still printed); `--diff`: the submission (the diff "
        "of `/job/repo` against its first commit when the run ends, with changes outside the kernel subtree and "
        "binary files dropped). Profiler output belongs under `/tmp`: `rocprofv3` writes `.rocprofv3/` into the "
        "current directory by default, and such a file is not part of the submission.",
    ]
    if budget_s:
        limit = f"{budget_s // 60} minutes" if budget_s >= 60 and budget_s % 60 == 0 else f"{budget_s} seconds"
        lines.append(f"Time limit set by the harness: {limit} of wall time; at the limit `/job/evaluate` starts no "
                     f"new run and stops a `--time` run still going (no result); `--diff` still reads the "
                     f"submission.")
    text = "\n".join(lines) + "\n"
    rows = table(task)
    keep = len(rows)
    while len(text.encode()) > BRIEF_LIMIT and keep > 3:   # a last resort; `flybench check` fails a brief that cuts rows
        keep -= 1
        cut = rows[:keep] + [f"|...|{len(rows) - keep} more in /job/SUMMARY.md||||"]
        text = "\n".join(lines).replace("\n".join(rows), "\n".join(cut)) + "\n"
    return text


def summary_md(task: Task) -> str:
    """The task page: what it computes, where it runs, the timed shapes with their bars' kernels, its limits."""
    refs = reference_times(task)
    rows = [p for shape in task.timed_shapes for p in task.provenance.get(shape) or []]
    seen = sorted({(p.get("model"), p.get("engine"), p.get("configuration"), p.get("phase"), p.get("recipe"))
                   for p in rows})
    basis = {shape: "captured" if any(p.get("basis") == "captured" for p in task.provenance.get(shape) or [])
             else "derived" for shape in task.timed_shapes}
    reach = (task.starter or {}).get("production_reach") or {}
    reach_counts = ", ".join(f"{name} {sum(1 for value in reach.values() if value == name)}"
                             for name in ("production", "other-backend", "replaced", "moved", "none")
                             if any(value == name for value in reach.values()))
    provenance = (f" Starting code provenance: {_starter_label(task)[0]} ({_starter_label(task)[1]}); production "
                  f"reach per shape: {reach_counts}." if _starter_label(task) else "")
    lines = [f"# {task.task_id}", "",
             f"{task.title}, {task.scenario}. Starting code: {task.starter_origin} ({origin_sentence(task)}). "
             f"Timing: {timing_rule(task)}. {TIMING_WINDOW} FlyDSL {task.suite.flydsl['version']}; times in "
             f"microseconds on MI355X from the release's validation run.{provenance}", "",
             f"The workspace ships FlyDSL's kernel tree, not its Python package: import FlyDSL from the installed "
             f"{task.suite.flydsl['version']} build (the harness stages it on `FLYBENCH_PYTHONPATH`); "
             f"`/job/repo/python` is intentionally absent so an unbuilt source copy cannot shadow the wheel.", "",
             f"Where production serves the timed shapes ({deployments(task)}; model | engine | configuration | phase "
             f"| recipe):", ""]
    calls = call_dims(task)
    lines += [f"- {model} | {engine} | {config} | {phase} | {recipe}" for model, engine, config, phase, recipe in seen]
    lines += ["", f"Timed shapes: {sum(1 for v in basis.values() if v == 'derived')} derived from the model's "
              "configuration and the engine's sharding and batching rules at the recipe's pin, "
              f"{sum(1 for v in basis.values() if v == 'captured')} captured from serving runs.", "",
              "| id | dims |" + (" call |" if calls else "") + " bar us | bar | starter us | starter/bar | basis |"
             + (" reach |" if reach else ""),
             "|---|---|" + ("---|" if calls else "") + "---|---|---|---|---|" + ("---|" if reach else "")]
    for shape in task.timed_shapes:
        ref = refs.get(shape) or {}
        kernel = ((_entries(task).get(shape) or {}).get("bar") or {}).get("kernel")
        label = side_label(task, shape)
        who = label + (f" ({kernel})" if kernel else "")
        lines.append(f"| {shape} | {_dims(task.params(shape))} |"
                     + (f" {_call_text(calls.get(shape))} |" if calls else "")
                     + f" {_us(ref.get('bar_us'))} | {who} | "
                     f"{_us(ref.get('starter_us'))} | {_ratio(ref.get('starter_us'), ref.get('bar_us'))} | "
                     f"{basis[shape]} |" + (f" {reach.get(shape, '-')} |" if reach else ""))
    note = problem_note(task, calls)
    if note:
        lines += ["", note]
    untimed = len(task.visible_shapes) - len(task.timed_shapes)
    excluded = task.excluded
    lines += ["", f"{untimed} more visible shapes in `task.json` are not timed."]
    if excluded:
        reasons: dict[str, list[str]] = {}
        for shape, entry in excluded.items():
            why = entry.get("reason") if isinstance(entry, dict) else str(entry)
            reasons.setdefault(str(why), []).append(shape)
        lines += ["", "Production shapes left out of timing:", ""]
        lines += [f"- {', '.join(shapes)}: {why}" for why, shapes in reasons.items()]
    return "\n".join(lines) + "\n"


def show(task_id: str) -> str:
    from . import catalog

    return task_md(catalog.load_task(task_id))


__all__ = ["task_md", "summary_md", "reference_times", "side_label", "deployments", "origin_sentence", "call_dims",
           "problem_note", "show", "paths"]
