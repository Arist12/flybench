"""What an agent reads: the brief (`TASK.md`, at most 4 KB) and the shape summary (`SUMMARY.md`).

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

BRIEF_LIMIT = 4096
ORIGIN = {
    "upstream": "the upstream target's own FlyDSL source; a win is a change to it",
    "adoption": "a correct but simple FlyDSL kernel written for this benchmark, where production runs no FlyDSL kernel "
                "for this format; a win is an adoption",
}
EXEC = {
    "cold-graph": "a 512 MiB read flush before every call (outside the timed window), and each call captured in a HIP "
                  "graph and replayed once: no host sync or value-dependent host decision inside a call (torch "
                  "allocations come from the graph's pool)",
    "cold-eager": "a 512 MiB read flush before every call (outside the timed window), the call run eagerly",
    "fresh-eager": "each call's inputs written right before it and no flush, as the activation the previous kernel "
                   "wrote",
}
_VARIANT = re.compile(r"-(w\d+|chunk\d+k)(?=-|$)")


def _dispatch_example(task: Task) -> str:
    """A one-rule `dispatch.json` over the task's own token-like dimension: its smallest to its median timed value."""
    dims = [task.params(shape) for shape in task.timed_shapes]
    numeric = [key for key in dims[0] if all(isinstance(d.get(key), int) and not isinstance(d.get(key), bool)
                                               for d in dims)] if dims else []
    varied = [key for key in numeric if len({d[key] for d in dims}) > 1]
    key = next((k for k in ("M", "S", "T", "R") if k in varied), varied[0] if varied else
               numeric[0] if numeric else "M")
    values = sorted({d[key] for d in dims}) if numeric else [1, 64]
    high = values[len(values) // 2] if len(values) > 1 else values[0] * 2
    return json.dumps({"rules": [{key: [values[0], max(high, values[0] + 1)]}]})


def deployments(task: Task, note: bool = True) -> str:
    """Where production serves the task's timed shapes: models, engines, and (model, engine, configuration)
    deployments with chunk-size and speculative-width variants of one configuration counted once."""
    rows = [p for shape in task.timed_shapes for p in task.provenance.get(shape) or []]
    models = sorted({p.get("model") for p in rows if p.get("model")})
    engines = sorted({p.get("engine") for p in rows if p.get("engine")})
    seen = {(p.get("model"), p.get("engine"), _VARIANT.sub("", str(p.get("configuration") or ""))) for p in rows}
    listed = {(p.get("model"), p.get("engine"), str(p.get("configuration") or "")) for p in rows}
    variants = (" with chunk-size and speculative-width variants counted once"
                if note and len(listed) != len(seen) else "")
    return (f"{len(models)} model{'s' * (len(models) != 1)}, {len(seen)} deployment{'s' * (len(seen) != 1)}"
            f"{variants} ({', '.join(engines) or '-'})")


def reference_times(task: Task) -> dict[str, dict]:
    """Per timed shape `{starter_us, bar_us}` from the release's validation run (`times.json`); empty where the task
    has none (`flybench check` refuses a release without them)."""
    path = task.directory / "times.json"
    if not path.is_file():
        return {}
    shapes = json.loads(path.read_text()).get("shapes") or {}
    return {shape: {"starter_us": row.get("starter_us"), "bar_us": row.get("bar_us")}
            for shape, row in shapes.items() if shape in task.timed_shapes}


def starter_over_cap(task: Task) -> str:
    """One sentence where the starting code allocates more than a candidate may (from the release run), else ''."""
    path = task.directory / "times.json"
    over = (json.loads(path.read_text()).get("starter_over_cap") or {}) if path.is_file() else {}
    if not over:
        return ""
    worst = max(over.values(), key=lambda item: item["extra_mib"])
    return (f"It allocates more device memory per call than a candidate may on {len(over)} timed shape(s) (up to "
            f"{worst['extra_mib']:.0f} MiB beyond the bar's call, cap {worst['cap_mib']} MiB): submitted as is, it "
            "is refused as resource_exceeded.")


def side_label(task: Task, shape: str, side: str | None = None) -> str:
    """What sets a shape's bar, in the agent's terms (`side`: the evaluation side; by default the frozen one)."""
    entry = _entries(task).get(shape) or {}
    bar = entry.get("bar") or {}
    frozen = bar.get("side")
    if side is not None:
        frozen = "launch" if side == "production" else "external"
    if frozen == "launch":
        return {"upstream": "upstream", "starter": "starter"}.get(entry.get("launch_from"), "flydsl")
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
    lines = ["|" + "|".join(["id", *keys, "bar us", "bar", "s/b"]) + "|", "|" + "---|" * (len(keys) + 4)]
    for shape in task.timed_shapes:
        ref = refs.get(shape) or {}
        params = task.params(shape)
        lines.append("|" + "|".join([shape, *(str(params.get(key, "-")) for key in keys), _us(ref.get("bar_us")),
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
    margin = float(task.settings["scoring"]["margin"])
    caps = task.settings["resources"]
    keys = sorted({key for shape in task.visible_shapes for key, value in shape.params.items()
                   if isinstance(value, (int, str)) and not isinstance(value, bool)} - {"routing", "value_transform"})
    k = len(task.timed_shapes)
    lines = [
        f"# flybench: {task.task_id}",
        "",
        f"{task.title}, {task.scenario}. Make the FlyDSL kernel behind "
        f"{', '.join(f'`{symbol}`' for symbol in entry['symbols'])} "
        f"(`/job/repo/{module}`) faster than the bar on MI355X (gfx950) where you claim it, correct everywhere. "
        f"`/job/repo`: FlyDSL {task.suite.flydsl['version']} with the starting code, one commit. Edit only under "
        f"{', '.join(f'`{root}`' for root in task.subtree)}; FlyDSL only.",
        "",
        f"Starting code ({task.starter_origin}): {ORIGIN[task.starter_origin]}." + (
            f" {starter_over_cap(task)}" if starter_over_cap(task) else ""),
        "",
        "Contract: `/job/bench/interface.md`; inputs and fp64 reference: `/job/bench/task.py`. The evaluator calls "
        "your entry point as it calls the starting code; how the kernel picks its launch is yours to change.",
        f"Correctness: every output element of every checked call within the task's bound ({_bound(task)}), the "
        "same for the bar; same-seed repeats too.",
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
        f"Dispatch range D: `/job/repo/{task.dispatch_path}` in your diff, up to 3 rules over {', '.join(keys)}, "
        f"e.g. `{_dispatch_example(task)}`; none means the whole task. Shapes outside D count as 1, so "
        f"claiming |D| of the {k} timed shapes needs about {1 + margin:.2f}^({k}/|D|) on them.",
        "",
        "Score:",
        "- per timing pair: the mean of log(bar/yours) over the timed shapes (0 outside D); a 95% interval over the "
        "pairs (ABBA blocks in fresh processes, kernel time from rocprofv3);",
        f"- counted if the lower bound clears {1 + margin:.2f}x, held-out shapes in D clear it too, and no "
        f"shape in D is below {1 - margin:.2f}x at its upper bound; task score exp(mean), else 1.0;",
        f"- wrong outputs, non-FlyDSL kernels in a call, host syncs, work carried between calls, or a call allocating "
        f"more than the bar's call by max({caps['extra_floor_mib']} MiB, {caps['extra_ratio']:g}x its "
        f"footprint, at most {caps['extra_ceiling_mib']} MiB) score nothing.",
        "",
        "Tool `/job/evaluate` (`--help`): no flag: visible tests, then `--quick` (timed shapes vs the reference); "
        "`--correctness`: drawn shapes; `--profile --shape ID`: kernel times, registers, LDS, occupancy, ISA; "
        "`--time`: your diff vs the bar under your D (a diagnostic, not a score); `--diff`: the submission (the diff "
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
    if starter_over_cap(task):
        lines += ["", starter_over_cap(task)]
    untimed = len(task.visible_shapes) - len(task.timed_shapes)
    excluded = task.raw.get("shapes", {}).get("excluded") or {}
    lines += ["", f"{untimed} more visible shapes in `task.json` are checked for correctness, not timed."]
    if excluded:
        reasons: dict[str, list[str]] = {}
        for shape, why in excluded.items():
            reasons.setdefault(why, []).append(shape)
        lines += ["", "Production shapes left out of timing (checked for correctness):", ""]
        lines += [f"- {', '.join(shapes)}: {why}" for why, shapes in reasons.items()]
    return "\n".join(lines) + "\n"


def show(task_id: str) -> str:
    from . import catalog

    return task_md(catalog.load_task(task_id))


__all__ = ["task_md", "summary_md", "reference_times", "side_label", "deployments", "show", "paths",
           "starter_over_cap"]
