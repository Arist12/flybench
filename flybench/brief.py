"""What an agent reads: the brief (`TASK.md`, at most 32 KB) and the shape summary (`SUMMARY.md`).

The brief carries one table: per timed shape its dimensions, the bar's time (the faster of production's kernel and
the starting code there, frozen offline), what sets the bar, and the starting code's time over the bar's. Times come
from the release's validation run on the pinned image (`times.json` beside the task). The summary adds both times and
where production serves each shape.
"""

from __future__ import annotations

import json
import re
from typing import Any

from . import paths
from .catalog import Task

BRIEF_LIMIT = 32768
#: Engine names as their projects write them (some provenance rows record them in lower case).
ENGINE_NAMES = {"sglang": "SGLang", "vllm": "vLLM", "atom": "ATOM"}
ORIGIN = {
    "upstream": "the upstream target's own FlyDSL source; a win is a change to it",
    "adoption": "a correct but simple FlyDSL kernel written for this benchmark, where production runs no FlyDSL kernel "
                "for this format; a win is an adoption",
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


def noise(task: Task) -> float | None:
    """The task's published noise (RULES D3): its A/A reading's distance from 1 (`times.json` `aa.noise`), or None."""
    path = task.directory / "times.json"
    if not path.is_file():
        return None
    value = (json.loads(path.read_text()).get("aa") or {}).get("noise")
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
    # one column per dimension that varies (unpadded, values only): twelve rows fit the brief with room to spare
    keys = [key for key in dict.fromkeys(k for shape in task.timed_shapes for k in task.params(shape))
            if key not in common and key not in ("routing", "value_transform")]
    phased = bool(task.phases)
    lines = ["|" + "|".join(["id", *(["ph"] if phased else []), *keys, "bar us", "bar", "s/b"]) + "|",
             "|" + "---|" * (len(keys) + 4 + phased)]
    for shape in task.timed_shapes:
        ref = refs.get(shape) or {}
        params = task.params(shape)
        lines.append("|" + "|".join([shape, *([task.phase(shape)[0].upper()] if phased else []),
                                     *(str(params.get(key, "-")) for key in keys), _us(ref.get("bar_us")),
                                     side_label(task, shape), _ratio(ref.get("starter_us"), ref.get("bar_us"))]) + "|")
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
    lines = [
        f"# flybench: {task.task_id}",
        "",
        f"{task.title}, {task.scenario}. Make the FlyDSL kernel behind "
        f"{', '.join(f'`{symbol}`' for symbol in entry['symbols'])} "
        f"(`/job/repo/{module}`) faster than the bar on MI355X (gfx950) on these shapes, correct everywhere. "
        f"`/job/repo`: FlyDSL {task.suite.flydsl['version']} with the starting code, one commit. Edit only under "
        f"{', '.join(f'`{root}`' for root in task.subtree)}; FlyDSL only.",
        "",
        f"Starting code ({task.starter_origin}): {ORIGIN[task.starter_origin]}.",
        "",
        "Contract: `/job/bench/interface.md`; inputs and PyTorch reference: `/job/bench/task.py`. The evaluator calls "
        "your entry point as it calls the starting code; how the kernel picks its launch is yours to change.",
        f"Correctness: every output element of every checked call within the task's tolerance ({_bound(task)}), "
        "the same for the bar.",
        f"Timing: {timing_rule(task)}.",
        "",
        f"Timed shapes ({k}" + (f"; all {_dims(common_params(task))}" if common_params(task) else "") + "). Times "
        "from the release run; s/b: the starting code's time over the bar's.",
        "",
        *table(task),
        "",
        "Bar per shape: the faster of production's kernel and the starting code at its default launch (a better "
        "launch counts, as a tuned-row change). `flydsl`: production's FlyDSL kernel; `starter`: the starting code; "
        "`upstream`: upstream main's dispatch; else production's library. Code under "
        f"`{paths.repositories()}` and `{paths.externals()}` is read-only: never import or run it.",
        "",
        f"Score: per shape bar time / your time (kernel span from rocprofv3; bar and yours in {timing['pairs']} "
        f"process pair{'s' if timing['pairs'] != 1 else ''}, each shape {timing['min_calls']}-{timing['max_calls']} calls per "
        f"process until the mean is stable to {timing['rel_err']:.1%}); the task score is the geometric mean over all "
        f"{k} shapes"
        + (f"; the bar against itself reads {found:.2%} from 1, so a score within that is no gain" if found is not None
           else "") + ";",
        "- a wrong output on any checked call fails the submission, as do non-FlyDSL kernels in a call, host syncs "
        "in a decode call, or work carried between calls.",
        "",
        "Tool `/job/evaluate` (`--help`): no flag: visible tests, then `--quick` (timed shapes vs the reference); "
        "`--profile --shape ID`: kernel times, registers, LDS, occupancy, ISA; "
        "`--time`: your diff vs the bar (a diagnostic, the scoring's loop); `--diff`: the submission (the diff "
        "of `/job/repo` against its first commit when the run ends).",
    ]
    if budget_s:
        limit = f"{budget_s // 60} minutes" if budget_s >= 60 and budget_s % 60 == 0 else f"{budget_s} seconds"
        lines.append(f"Time limit set by the harness: {limit} of wall time.")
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
    lines = [f"# {task.task_id}", "",
             f"{task.title}, {task.scenario}. Starting code: {task.starter_origin} ({ORIGIN[task.starter_origin]}). "
             f"Timing: {timing_rule(task)}. FlyDSL {task.suite.flydsl['version']}; times in microseconds on MI355X "
             f"from the release's validation run.", "",
             f"Where production serves the timed shapes ({deployments(task)}; model | engine | configuration | phase "
             f"| recipe):", ""]
    lines += [f"- {model} | {engine} | {config} | {phase} | {recipe}" for model, engine, config, phase, recipe in seen]
    lines += ["", f"Timed shapes: {sum(1 for v in basis.values() if v == 'derived')} derived from the model's "
              "configuration and the engine's sharding and batching rules at the recipe's pin, "
              f"{sum(1 for v in basis.values() if v == 'captured')} captured from serving runs.", "",
              "| id | dims | bar us | bar | starter us | starter/bar | basis |", "|---|---|---|---|---|---|---|"]
    for shape in task.timed_shapes:
        ref = refs.get(shape) or {}
        kernel = ((_entries(task).get(shape) or {}).get("bar") or {}).get("kernel")
        label = side_label(task, shape)
        who = label + (f" ({kernel})" if kernel else "")
        lines.append(f"| {shape} | {_dims(task.params(shape))} | {_us(ref.get('bar_us'))} | {who} | "
                     f"{_us(ref.get('starter_us'))} | {_ratio(ref.get('starter_us'), ref.get('bar_us'))} | "
                     f"{basis[shape]} |")
    untimed = len(task.visible_shapes) - len(task.timed_shapes)
    excluded = task.raw.get("shapes", {}).get("excluded") or {}
    lines += ["", f"{untimed} more visible shapes in `task.json` are not timed."]
    if excluded:
        reasons: dict[str, list[str]] = {}
        for shape, why in excluded.items():
            reasons.setdefault(why, []).append(shape)
        lines += ["", "Production shapes left out of timing:", ""]
        lines += [f"- {', '.join(shapes)}: {why}" for why, shapes in reasons.items()]
    return "\n".join(lines) + "\n"


def show(task_id: str) -> str:
    from . import catalog

    return task_md(catalog.load_task(task_id))


__all__ = ["task_md", "summary_md", "reference_times", "side_label", "deployments", "show", "paths"]
