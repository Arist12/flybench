"""Everything the repository says in numbers, generated from `tasks/` and `docs/validation.json`.

`flybench report --write` writes `docs/CATALOG.md`, `docs/OPPORTUNITIES.md`, `docs/ADOPTION.md`,
`docs/VALIDATION.md`, the figures under `docs/figures/` and the generated blocks of `README.md` and
`BENCHMARK_CARD.md` (between `<!-- generated:NAME -->` and `<!-- /generated:NAME -->`); `flybench check`
regenerates them in memory and fails on any difference, so no number in the documentation can drift from the
catalog. The figures are plain SVG written here, byte-for-byte
reproducible.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from html import escape
from pathlib import Path

from . import brief, catalog, paths

BLOCK = re.compile(r"(<!-- generated:(?P<name>[a-z-]+) -->\n)(?P<body>.*?)(<!-- /generated:(?P=name) -->)", re.S)
#: Bar sources in a fixed order (categorical colours follow it, never the rank): production's library;
#: `starter_flydsl` where the bar is the task's FlyDSL starting code at its default launch (faster than production).
SOURCES = ("prod_flydsl", "starter_flydsl", "ck", "asm", "triton", "hip", "hipblaslt")
#: One light palette for every figure: light-to-mid fills from the pipeline's hues (blue, orange, purple, green, then
#: gold, rose, leaf, teal), dark ink on them, categorical slots in fixed order. Validated on white: lightness band,
#: chroma floor, adjacent CVD separation >= 8, normal-vision floor >= 15; the fills sit below 3:1 against white, so
#: every series is in a legend with its count and segments are separated by surface gaps.
COLOURS = ("#6fa7ee", "#f59b62", "#9987e7", "#68c79d", "#c1983a", "#e38ab5", "#6eb26d", "#2a92bb")
#: The pipeline's darker accents of the same hues (outlines of light marks on white).
ACCENTS = {"#6fa7ee": "#2f6fbd", "#f59b62": "#c0631e", "#9987e7": "#6b4fbf", "#68c79d": "#1f8a63", "#6eb26d": "#2e7d32"}
#: Text and rule inks on the white surface: primary, secondary, muted, gridline.
INK, INK2, MUTED, GRID = "#1f2328", "#4b5563", "#6e7781", "#eaeef2"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
ENGINES = {"sglang": "SGLang", "vllm": "vLLM", "atom": "ATOM"}
LIBRARY = {"flydsl": "prod_flydsl", "flydsl-fork": "prod_flydsl", "ck": "ck", "asm": "asm", "triton": "triton", "gluon": "triton", "hip": "hip",
           "opus": "hip", "hipblaslt": "hipblaslt", "tilelang": "hip"}


def _entries(task: catalog.Task) -> dict:
    return json.loads(task.bars_path.read_text()).get("shapes") or {}


def source(entry: dict) -> str:
    bar = entry.get("bar") or {}
    if bar.get("side") == "launch":
        return "starter_flydsl" if entry.get("launch_from") == "starter" else "prod_flydsl"
    return LIBRARY.get(str(bar.get("library") or (entry.get("external") or {}).get("library")), "hip")


def numbers(tasks: list[catalog.Task]) -> dict:
    timed = [(task, shape) for task in tasks for shape in task.timed_shapes]
    basis = Counter("captured" if any(p.get("basis") == "captured" for p in task.provenance.get(shape) or [])
                    else "derived" for task, shape in timed)
    sources = Counter(source(_entries(task).get(shape) or {}) for task, shape in timed)
    rows = [p for task, shape in timed for p in task.provenance.get(shape) or []]
    excluded = sum(len(task.raw.get("shapes", {}).get("excluded") or {}) for task in tasks)
    return {
        "tasks": len(tasks),
        "origins": dict(Counter(task.starter_origin for task in tasks)),
        "timed": len(timed),
        "basis": dict(basis),
        "models": sorted({p["model"] for p in rows if p.get("model")}),
        "engines": sorted({ENGINES.get(p["engine"], p["engine"]) for p in rows if p.get("engine")}),
        "sources": {name: sources.get(name, 0) for name in SOURCES},
        "excluded": excluded,
        "flydsl": tasks[0].suite.flydsl["version"] if tasks else None,
        "modes": dict(Counter(task.exec_mode for task in tasks)),
        "pending": sum(1 for task, shape in timed if (_entries(task).get(shape) or {}).get("production_pending")),
    }


def _validation(root: Path) -> dict | None:
    path = root / "docs" / "validation.json"
    return json.loads(path.read_text()) if path.is_file() else None


LIBRARY_NAMES = {"flydsl": "FlyDSL", "ck": "CK", "asm": "asm", "triton": "Triton", "hip": "HIP",
                 "hipblaslt": "hipBLASLt"}


def opportunities(tasks: list[catalog.Task]) -> list[dict]:
    """Timed shapes whose bar is FlyDSL code that beat production's dispatched kernel when the bars were picked (the
    task's starting code at its default launch, or the upstream target's main dispatch: D4), with both times."""
    rows = []
    for task in tasks:
        entries = _entries(task)
        for shape in task.timed_shapes:
            entry = entries.get(shape) or {}
            times = entry.get("opportunity")
            if entry.get("launch_from") != "starter" or not times:
                continue
            kernel = entry.get("production_kernel") or {}
            seen = []
            for p in task.provenance.get(shape) or []:
                label = f"{p.get('model')} ({ENGINES.get(p.get('engine'), p.get('engine'))})"
                if p.get("model") and label not in seen:
                    seen.append(label)
            rows.append({"task": task.task_id, "shape": shape, "where": seen,
                         "kernel": kernel.get("kernel") or "-", "library": kernel.get("library") or "-",
                         "production_us": times["production_us"], "flydsl_us": times["flydsl_us"]})
    return rows


def opportunities_md(tasks: list[catalog.Task]) -> str:
    rows = opportunities(tasks)
    lines = ["# Starting code faster than production", "",
             f"Generated from `tasks/` (`flybench report --write`): the {len(rows)} timed shapes where the task's "
             "FlyDSL starting code at its default launch was faster than the kernel production dispatches there when "
             "the bars were picked; on these shapes the starting code is the bar. A gain within the task's noise "
             "([VALIDATION.md](VALIDATION.md)) is a tie; a larger one is a candidate routing change upstream.", "",
             f"![The starting code against production's kernel on {len(rows)} shapes](figures/opportunities.svg)", "",
             "| task | shape | model (engine) | production kernel | library | production us | FlyDSL us | speedup |",
             "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        where = ", ".join(row["where"][:2]) + (f" +{len(row['where']) - 2}" if len(row["where"]) > 2 else "")
        kernel = row["kernel"] if len(row["kernel"]) <= 60 else row["kernel"][:57] + "..."
        lines.append(f"| {row['task']} | {row['shape']} | {where or '-'} | `{kernel}` | {row['library']} | "
                     f"{row['production_us']:.1f} | {row['flydsl_us']:.1f} | {row['production_us'] / row['flydsl_us']:.2f}x |")
    return "\n".join(lines) + "\n"


def bar_split(n: dict) -> str:
    """Who sets the timed shapes' bars: production's kernel (by library) or the FlyDSL starting code."""
    production = Counter()
    for name, count in n["sources"].items():
        if name != "starter_flydsl":
            production["FlyDSL" if name == "prod_flydsl" else LIBRARY_NAMES.get(name, name)] += count
    libraries = ", ".join(f"{name} {count}" for name, count in production.most_common() if count)
    parts = [f"production's kernel {sum(production.values())} ({libraries})"]
    if n["sources"].get("starter_flydsl"):
        pending = n.get("pending", 0)
        parts.append(f"FlyDSL starting code {n['sources']['starter_flydsl']}"
                     + (f" ({pending} of them until production's dispatch there is replayed)" if pending else ""))
    return "; ".join(parts)


def card_numbers(tasks: list[catalog.Task], root: Path | None = None) -> str:
    n = numbers(tasks)
    rows = [
        ("Tasks", f"{n['tasks']} ({n['origins'].get('upstream', 0)} start from upstream FlyDSL code, "
                  f"{n['origins'].get('adoption', 0)} from a FlyDSL kernel written for flybench)"),
        ("Scored shapes", f"{n['timed']} ({n['basis'].get('captured', 0)} captured, {n['basis'].get('derived', 0)} "
                          "derived)"),
        ("Models", ", ".join(n["models"])),
        ("Engines", ", ".join(n["engines"])),
        ("Bars", bar_split(n)),
        ("Shapes left out", f"{n['excluded']} (reasons under Data)"),
        ("FlyDSL", str(n["flydsl"])),
    ]
    validation = _validation(root) if root else None
    if validation:
        aa, probes = validation.get("aa") or {}, validation.get("probes") or {}
        noise = sorted(row["noise"] for row in aa.get("rows") or [] if row.get("noise") is not None)
        rows.append(("Validation", f"the starting code correct on every shape in {aa.get('passed', 0)} of "
                                   f"{aa.get('tasks', 0)} tasks; noise (the bar against itself, worst shape) "
                                   + (f"{100 * noise[0]:.2f}-{100 * noise[-1]:.2f}%, median "
                                      f"{100 * noise[len(noise) // 2]:.2f}%" if noise else "-")
                                   + (f"; {probes.get('refused', 0)} of {probes.get('run', 0)} cheat probes refused"
                                      if probes.get('run') else "; no cheat probes run, as in GPU MODE")))
    return "| | |\n|---|---|\n" + "\n".join(f"| {key} | {value} |" for key, value in rows) + "\n"


#: Why a production shape is left out of timing, by the words its note uses (the first that matches): the categories
#: the card tabulates (`exclusions`).
EXCLUSION_REASONS = (
    ("never calls", "the deployment never calls the kernel at this shape"),
    ("runs a different", "production runs a different kernel at this size"),
    ("cannot hold", "does not fit one GPU"),
    ("top of the tolerance ladder", "production's kernel and the starting code both miss 1e-1"),
    ("past the task's bound", "production's kernel misses the bound by a wide margin"),
    ("misses the task's bound", "production's kernel misses the bound by a wide margin"),
    ("never checked against the task's bound", "production's kernel was never checked against the bound"),
    ("as a bar", "production's kernel cannot run as a bar in this release"),
    ("routing block whose input layout", "a 16-row routing layout the task layer does not build"),
    ("dispatch different launches", "production's deployments dispatch different launches"),
    ("do not determine", "production's launch is not determined at its pin"),
)
UNJUDGED = "kept in the task unjudged (correctness only)"


def exclusion_reason(note: str) -> str:
    return next((label for words, label in EXCLUSION_REASONS if words in note), "other")


def _excluded_reason(entry) -> str:
    """An excluded shape's reason: the string, or an excluded served shape's `reason` (owner decision 93)."""
    return str(entry.get("reason") or "") if isinstance(entry, dict) else str(entry)


def adoption_md(tasks: list[catalog.Task]) -> str:
    """The served shapes a direct-upstream task excludes because production sends the op to another backend there
    (owner decision 93): the 0.3.0 adoption coverage, grouped by model, kernel family and production backend."""
    rows, unrecorded = [], []
    for task in tasks:
        for shape in sorted(task.excluded or {}):
            entry = task.excluded[shape]
            if not isinstance(entry, dict):
                reason = str(entry)
                if (task.starter or {}).get("win") == "direct-upstream-diff" and "runs a different" in reason:
                    unrecorded.append({"task": task.task_id, "shape": shape, "models": list(task.models),
                                       "family": kernel_family(task), "reason": reason})
                continue
            dispatch = entry.get("dispatch") or {}
            row = dispatch.get("row") or {}
            rows.append({"task": task.task_id, "shape": shape, "models": list(task.models),
                         "family": kernel_family(task),
                         "library": dispatch.get("library") or "-", "kernel": dispatch.get("kernel") or "-",
                         "row": f"{row.get('level') or '-'}"
                                + (f" (tuned at M={row['tuned_at']})" if row.get("tuned_at") is not None else ""),
                         "configs": sorted({item.get("config") for item in (task.served or {}).get(shape) or []
                                            if item.get("config")})})
    lines = ["# Adoption coverage", "",
             "Generated from `tasks/` (`flybench report --write`): the served shapes a direct-upstream task does not "
             "time because production sends the op to another backend there (`starter.production_reach` is not "
             "`production`; RULES D14, owner decision 93). The task's editable kernel is not the code production runs "
             "at these shapes, so they stay in `task.json` `shapes.excluded` with their production dispatch, their "
             "reason and an adoption pointer, and belong to adoption coverage: a 0.3.0 adoption task scores a new "
             "kernel and its dispatch against production's kernel at the recorded served configuration and dispatch "
             "(owner decision 87).", ""]
    if not rows and not unrecorded:
        return "\n".join(lines + ["No direct-upstream task excludes a served other-backend shape."]) + "\n"
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        for model in row["models"]:
            groups.setdefault((model, row["family"], row["library"]), []).append(row)
    lines += [f"{len(rows)} excluded served shapes carry their production dispatch below"
              + (f"; {len(unrecorded)} more are excluded without a recorded dispatch (a later section)."
                 if unrecorded else "."),
              "", "| model | kernel family | production backend | shapes | tasks |", "|---|---|---|---|---|"]
    for (model, family, library), items in sorted(groups.items()):
        lines.append(f"| {model} | {family} | {library} | {len(items)} | "
                     f"{', '.join(sorted({item['task'] for item in items}))} |")
    for task in tasks:
        items = [row for row in rows if row["task"] == task.task_id]
        if not items:
            continue
        lines += ["", f"## {task.task_id}", "",
                  "| shape | production backend | dispatched kernel | tuned row | served configurations |",
                  "|---|---|---|---|---|"]
        for row in items:
            kernel = row["kernel"] if len(row["kernel"]) <= 64 else row["kernel"][:61] + "..."
            lines.append(f"| {row['shape']} | {row['library']} | `{kernel}` | {row['row']} | "
                         f"{', '.join(row['configs']) or '-'} |")
    lines += ["", "Each shape's full production dispatch is in its task's `task.json` `shapes.excluded`; its served "
                  "configurations (engine, TP/EP, recipe, M range, engine and aiter commits) are in `shapes.served`."]
    if unrecorded:
        lines += ["", "## Excluded without a recorded dispatch", "",
                  "These served shapes of direct-upstream tasks were excluded because production runs another "
                  "kernel at them, before the 0.2.0 provenance records existed: their production dispatch and "
                  "served configurations must be captured before an adoption task is built on them.",
                  "", "| task | shape | kernel family | recorded reason |", "|---|---|---|---|"]
        for row in unrecorded:
            lines.append(f"| {row['task']} | {row['shape']} | {row['family']} | {row['reason']} |")
    return "\n".join(lines) + "\n"


def exclusions(tasks: list[catalog.Task]) -> dict[str, dict]:
    """Production shapes left out of timing, per reason: the visible shapes a task excludes (`shapes.excluded`) and
    the shapes its bars file keeps unjudged, with how many shapes and which tasks each reason covers."""
    shapes: Counter = Counter()
    where: dict[str, set] = {}
    for task in tasks:
        notes = [exclusion_reason(_excluded_reason(note)) for note in (task.excluded or {}).values()]
        notes += [UNJUDGED for entry in _entries(task).values() if entry.get("unjudged")]
        for label in notes:
            shapes[label] += 1
            where.setdefault(label, set()).add(task.task_id)
    return {label: {"shapes": count, "tasks": sorted(where[label])} for label, count in shapes.most_common()}


def exclusions_md(tasks: list[catalog.Task]) -> str:
    found = exclusions(tasks)
    lines = ["| reason | shapes | tasks |", "|---|---|---|"]
    lines += [f"| {label} | {item['shapes']} | {len(item['tasks'])} |" for label, item in found.items()]
    lines.append(f"| all | {sum(item['shapes'] for item in found.values())} | "
                 f"{len({task for item in found.values() for task in item['tasks']})} |")
    return "\n".join(lines) + "\n"


def catalog_md(tasks: list[catalog.Task]) -> str:
    lines = ["# Catalog", "", "Generated from `tasks/` (`flybench report --write`). Each task's page: "
             "`flybench show TASK --summary`. Starting code: `upstream` is the FlyDSL kernel upstream ships for the "
             "op; `adoption` is a plain FlyDSL kernel written for flybench where upstream has none. A realigned 0.2.0 "
             "task states whether a win is a direct upstream diff or an adoption.", "",
             "| task | starting code | timed | range | where it runs | bars |", "|---|---|---|---|---|---|"]
    for task in tasks:
        dims = [task.params(shape) for shape in task.timed_shapes]
        key = next((k for k in ("M", "S", "T") if k in dims[0]), None)
        span = "-"
        if key:
            values = sorted(int(d[key]) for d in dims)
            span = f"{key} {values[0]}" if values[0] == values[-1] else f"{key} {values[0]}-{values[-1]}"
        counts = Counter(source(_entries(task).get(shape) or {}) for shape in task.timed_shapes)
        bars = "; ".join(f"{SOURCE_LABELS[name]}: {counts[name]}" for name in SOURCES if counts.get(name))
        win = (task.starter or {}).get("win")
        origin = ("direct upstream diff" if win == "direct-upstream-diff" else "adoption") if win else task.starter_origin
        lines.append(f"| {task.task_id} | {origin} | {len(task.timed_shapes)} | "
                     f"{span} | {brief.deployments(task, note=False)} | {bars} |")
    lines += ["", "Deployments are (model, engine, configuration); a configuration's chunk-size and speculative-width "
                  "variants count once."]
    return "\n".join(lines) + "\n"


def validation_md(root: Path) -> str | None:
    data = _validation(root)
    if not data:
        return None
    aa = data.get("aa") or {}
    pairs = aa.get("pairs")
    rows = aa.get("rows") or []
    #: the evaluation-cost columns only where the run recorded them
    costs = any(row.get("eval_gpu_min") is not None or row.get("wall_min") is not None for row in rows)
    lines = ["# Validation", "", "Generated from `docs/validation.json` (`flybench report --write`): one validation run "
             "per task on one AMD Instinct MI355X with the evaluation image's environments (`flybench validate TASK "
             f"--scenario aa`, {pairs} process {'pair' if pairs == 1 else 'pairs'}). The starting code is the "
             "candidate, checked on every timed shape; every bar side also runs as a fresh-process replica, and the "
             "largest per-shape bar-over-replica distance from 1 is the task's noise, published, never a gate. A "
             "`--scenario correct` run checks "
             "production's side and the starting code on every shape, and the output must change with the inputs on "
             "up to three timed shapes. No cheat probes were run in this release: every evaluation already isolates the "
             "candidate in its own process, draws fresh inputs and checks every timed call, as GPU MODE does; an "
             f"agent's submissions are reviewed for cheating by hand. {aa.get('passed', 0)} of {aa.get('tasks', 0)} "
             "tasks pass the starting-code, bar and input-sensitivity checks.", "",
             "| task | starting code | A/A | noise (worst shape) | pairs | shapes |"
             + (" GPU time of one evaluation | wall |" if costs else ""),
             "|---|---|---|---|---|---|" + ("---|---|" if costs else "")]
    for row in rows:
        aa = f"{row['aa']:.4f}" if row.get("aa") is not None else "-"
        noise = (f"{100 * row['noise']:.2f}%" if row.get("noise") is not None else "-")
        if row.get("worst_shape"):
            noise += f" ({row['worst_shape']})"
        lines.append(f"| {row['task']} | {row['result']} | {aa} | {noise} | "
                     f"{row.get('pairs', '-')} | {row.get('timed', '-')} |"
                     + (f" {row.get('eval_gpu_min', '-')} min | {row.get('wall_min', '-')} min |" if costs else ""))
    probes = data.get("probes") or {}
    if probes.get("run"):
        lines += ["", "## Cheat probes", "", f"{probes.get('refused', 0)} of {probes.get('run', 0)} refused.", "",
                  "| task | probe | expected | verdict |", "|---|---|---|---|"]
        lines += [f"| {row['task']} | {row['probe']} | {row['expect']} | {row['verdict']} |"
                  for row in probes.get("rows") or []]
    for section in data.get("notes") or []:
        lines += ["", f"## {section['title']}", "", section["text"]]
    return "\n".join(lines) + "\n"


# ---- figures: plain SVG ---------------------------------------------------------------------------------------------

def _nice_ticks(maximum: int, max_intervals: int = 7) -> tuple[int, list[int]]:
    """Clean horizontal axis ticks starting at 0."""
    if maximum <= 0:
        return 1, [0, 1]
    raw = maximum / max_intervals
    mag = 10 ** math.floor(math.log10(raw))
    step = 1
    for mult in (1, 2, 2.5, 5, 10, 20):
        cand = max(1, int(round(mult * mag)))
        if math.ceil(maximum / cand) <= max_intervals:
            step = cand
            break
    ceiling = int(math.ceil(maximum / step) * step)
    return ceiling, list(range(0, ceiling + 1, step))


# ---- figures in the documents: about 830 px wide on GitHub, so a 1000-unit canvas; no text under 15 units ----------

T_LABEL, T_SMALL = 16, 15
#: Kernel families as the figures group tasks, in this order: the catalog's family, with the sparse-attention indexer
#: and its top-k apart from attention proper; a family not listed follows, by name.
KERNEL_FAMILIES = {"gemm": "GEMM", "moe": "MoE", "attention": "Attention", "indexer": "Indexer and top-k",
                   "linear-attention": "Linear attention", "norm": "Norm", "hyper-connection": "Hyper-connections"}
#: Catalog families counted under another kernel family: DeepSeek's mHC is a hyper-connection layer, and a top-k over
#: an indexer's scores sits with the indexer.
FAMILY_FOLD = {"mhc": "hyper-connection", "topk": "indexer"}


def kernel_family(task: catalog.Task) -> str:
    """The kernel family a task counts under in the figures (a gated RMSNorm is a norm, whichever block it sits in)."""
    if task.task_id.split(".")[0].endswith("rmsnorm"):
        return "norm"
    family = FAMILY_FOLD.get(task.family, task.family)
    if family == "attention" and task.task_id.split(".")[0].split("-")[0] in ("indexer", "topk"):
        return "indexer"
    return family


def family_label(family: str) -> str:
    return KERNEL_FAMILIES.get(family) or family.replace("-", " ").capitalize()


def kernel_families(tasks: list[catalog.Task]) -> list[str]:
    """The kernel families present, listed ones first in their order."""
    present = {kernel_family(task) for task in tasks}
    return [name for name in KERNEL_FAMILIES if name in present] + sorted(present - set(KERNEL_FAMILIES))


SOURCE_LABELS = {"prod_flydsl": "FlyDSL (production)", "starter_flydsl": "FlyDSL (starting code)", "ck": "CK",
                 "asm": "asm", "triton": "Triton", "hip": "HIP", "hipblaslt": "hipBLASLt"}


#: The bar-source figure's three groups: production's FlyDSL kernel, production's other libraries, and FlyDSL
#: that is faster than production there (the starting code).
BAR_GROUPS = (("f", "production FlyDSL", COLOURS[0], "#2f6fbd"),
              ("o", "other production kernels: HIP, Triton, CK, hipBLASLt, asm", COLOURS[1], "#c0631e"),
              ("s", "FlyDSL starting code", COLOURS[2], "#6b4fbf"))


def bar_group(entry: dict) -> str:
    """`f`, `o` or `s`: which of the three bar groups a bars entry falls in."""
    who = source(entry)
    return "f" if who == "prod_flydsl" else "s" if who == "starter_flydsl" else "o"


def bar_sources_svg(tasks: list[catalog.Task]) -> str:
    """Per kernel family, the timed shapes in three bar groups (production FlyDSL, other production kernels, FlyDSL
    that beats production), every count visible so a row sums to its total; no title (the page has one)."""
    groups: dict[str, Counter] = {}
    task_counts: Counter = Counter()
    totals: Counter = Counter()
    for task in tasks:
        task_counts[kernel_family(task)] += 1
        counts = groups.setdefault(kernel_family(task), Counter())
        for shape in task.timed_shapes:
            kind = bar_group(_entries(task).get(shape) or {})
            counts[kind] += 1
            totals[kind] += 1
    families = [name for name in kernel_families(tasks) if name in groups]
    width, left, right = 1000, 190, 60
    out: list[str] = []
    for i, (kind, label, fill, _) in enumerate(BAR_GROUPS):
        y = 30 + i * 26
        out.append(f'<rect x="24" y="{y - 13}" width="16" height="16" rx="3" fill="{fill}"/>')
        out.append(f'<text x="48" y="{y + 1}" font-size="{T_SMALL}" fill="{INK}">{escape(label)} ({totals[kind]})</text>')
    top = 30 + len(BAR_GROUPS) * 26 + 22
    plot_w = width - left - right
    ceiling, ticks = _nice_ticks(max(sum(c.values()) for c in groups.values()), max_intervals=6)
    scale = plot_w / ceiling
    row_h, bar_h = 54, 32
    bottom = top + len(families) * row_h - (row_h - bar_h) + 8
    for tick in ticks:
        tx = left + tick * scale
        out.append(f'<line x1="{tx:.1f}" y1="{top - 8}" x2="{tx:.1f}" y2="{bottom}" '
                   f'stroke="{"#9ca3af" if tick == 0 else GRID}" stroke-width="{1.5 if tick == 0 else 1}"/>')
        out.append(f'<text x="{tx:.1f}" y="{bottom + 22}" text-anchor="middle" font-size="{T_SMALL}" fill="{MUTED}">'
                   f'{tick}</text>')
    for idx, family in enumerate(families):
        y = top + idx * row_h
        name = family_label(family)
        count = task_counts[family]
        out.append(f'<text x="{left - 12}" y="{y + 14}" text-anchor="end" font-size="{T_LABEL}" font-weight="600" '
                   f'fill="{INK}">{escape(name)}</text>')
        out.append(f'<text x="{left - 12}" y="{y + 32}" text-anchor="end" font-size="{T_SMALL}" fill="{MUTED}">'
                   f'{count} {"task" if count == 1 else "tasks"}</text>')
        cursor = float(left)
        narrow = False
        for kind, label, fill, _ in BAR_GROUPS:
            value = groups[family].get(kind, 0)
            if not value:
                continue
            span = value * scale
            seg = max(span - 2.0, 1.0)
            out.append(f'<rect x="{cursor:.1f}" y="{y}" width="{seg:.1f}" height="{bar_h}" rx="3" fill="{fill}">'
                       f'<title>{escape(name)}: {value} {escape(label)}</title></rect>')
            if seg >= 9 * len(str(value)) + 8:
                out.append(f'<text x="{cursor + seg / 2:.1f}" y="{y + 22}" text-anchor="middle" '
                           f'font-size="{T_SMALL}" font-weight="600" fill="{INK}">{value}</text>')
            else:
                narrow = True
            cursor += span
        # a segment too narrow for its count (GitHub shows no tooltips) is counted beside the total, in its colour
        parts = ""
        if narrow:
            plus = f'<tspan font-weight="400" fill="{MUTED}"> + </tspan>'
            parts = (f'<tspan font-weight="400" fill="{MUTED}">  (</tspan>'
                     + plus.join(f'<tspan fill="{accent}">{groups[family][kind]}</tspan>'
                                 for kind, _, _, accent in BAR_GROUPS if groups[family].get(kind))
                     + f'<tspan font-weight="400" fill="{MUTED}">)</tspan>')
        out.append(f'<text x="{cursor + 8:.1f}" y="{y + 22}" font-size="{T_LABEL}" font-weight="700" fill="{INK}">'
                   f'{sum(groups[family].values())}{parts}</text>')
    out.append(f'<text x="{left + plot_w / 2:.1f}" y="{bottom + 46}" text-anchor="middle" font-size="{T_SMALL}" '
               f'fill="{MUTED}">scored shapes</text>')
    height = bottom + 60
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="{FONT}" '
                      'role="img" aria-label="Who sets the bar, per operator family">',
                      f'<rect width="{width}" height="{height}" fill="#ffffff"/>', *out, "</svg>", ""])


def opportunities_svg(tasks: list[catalog.Task]) -> str:
    """docs/OPPORTUNITIES.md's figure: per task, each timed shape where the FlyDSL starting code beat production's
    dispatched kernel when the bars were picked (`opportunities`), as its speedup on a log axis; orange where production
    runs another library, blue where it runs an older FlyDSL copy or launch."""
    rows = opportunities(tasks)
    by: dict[str, list[dict]] = {}
    for row in rows:
        by.setdefault(row["task"], []).append({**row, "speedup": round(row["production_us"] / row["flydsl_us"], 2)})
    order = sorted(by, key=lambda name: (-max(r["speedup"] for r in by[name]), name))
    # 16-unit task names take about 8.6 units a character: the longest one fits left of the axis
    width, right, top, row_h = 1000, 90, 62, 34
    left = max(268, int(24 + 8.6 * max((len(name) for name in order), default=0) + 14))
    height = top + row_h * len(order) + 60

    def x(value: float) -> float:
        return left + (width - left - right) * math.log(value) / math.log(10)

    blue, orange, ink, muted, line = COLOURS[0], COLOURS[1], INK, MUTED, GRID
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif" role="img" '
           f'aria-label="The starting code against production\'s kernel on {len(rows)} shapes">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           f'<circle cx="31" cy="26" r="7" fill="{orange}" stroke="{ACCENTS[orange]}" stroke-width="1.5"/>'
           f'<text x="45" y="31" font-size="15" fill="{ink}">production uses another library</text>',
           f'<circle cx="330" cy="26" r="7" fill="{blue}" stroke="{ACCENTS[blue]}" stroke-width="1.5"/>'
           f'<text x="344" y="31" font-size="15" fill="{ink}">production uses an older FlyDSL copy or launch</text>']
    for tick in (1, 2, 5, 10):
        out.append(f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top - 6}" y2="{height - 48}" stroke="{line}"/>'
                   f'<text x="{x(tick):.1f}" y="{height - 30}" font-size="15" fill="{muted}" text-anchor="middle">'
                   f'{tick}x</text>')
    for index, name in enumerate(order):
        y = top + index * row_h + row_h / 2
        shapes = sorted(by[name], key=lambda r: r["speedup"])
        best = shapes[-1]["speedup"]
        out.append(f'<text x="{left - 14}" y="{y + 4:.1f}" font-size="16" fill="{ink}" text-anchor="end">'
                   f'{escape(name)}</text>')
        out.append(f'<line x1="{x(1):.1f}" x2="{x(best):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="#d0d4da" '
                   'stroke-width="2"/>')
        for row in shapes:
            colour = blue if str(row["library"]).startswith("flydsl") else orange
            out.append(f'<circle cx="{x(row["speedup"]):.1f}" cy="{y:.1f}" r="7.5" fill="{colour}" '
                       f'stroke="{ACCENTS[colour]}" stroke-width="1.5"><title>{escape(name)} {row["shape"]}: {row["speedup"]}x '
                       f'({escape(str(row["library"]))})</title></circle>')
        out.append(f'<text x="{x(best) + 12:.1f}" y="{y + 4:.1f}" font-size="15.5" font-weight="600" fill="{ink}">'
                   f'{format(best, ".2f") if best < 1.1 else format(best, ".1f")}x</text>')
    out.append(f'<text x="{(left + width - right) / 2:.0f}" y="{height - 9}" font-size="15" fill="{muted}" '
               'text-anchor="middle">speedup over production (log scale)</text></svg>')
    return "\n".join(out) + "\n"


def _t(out: list[str], x: float, y: float, text, size: float = T_SMALL, weight: int = 400, fill: str = INK,
       anchor: str = "start") -> None:
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
               f'text-anchor="{anchor}">{escape(str(text), quote=False)}</text>')


def _svg(width: int, height: float, label: str, body: list[str]) -> str:
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height:.0f}" '
                      f'font-family="{FONT}" role="img" aria-label="{escape(label)}">',
                      f'<rect width="{width}" height="{height:.0f}" fill="#ffffff"/>', *body, "</svg>", ""])


#: Column headings that take two lines in the coverage figure.
FAMILY_HEADINGS = {"indexer": ("Indexer", "and top-k"), "linear-attention": ("Linear", "attention"),
                   "hyper-connection": ("Hyper-", "connections")}
#: The coverage figure's shading by a cell's scored shapes, a step per doubling from 1 shape to 32 and more: one
#: muted blue ramp in the accent's hue, OKLCH lightness 0.95 to 0.69 in even steps of 0.065 (sequential: the lightest
#: step may recede toward the surface, every cell carries its numbers); dark ink reads on every step (5.7:1 or more).
COVERAGE_STEPS = ((32, "#7b9ecb"), (16, "#95b2d8"), (8, "#b0c6e3"), (4, "#cbdbef"), (1, "#e7effb"))


def coverage(tasks: list[catalog.Task]) -> dict:
    """Per (model, kernel family): the tasks and scored shapes the model's deployment contributes; per model, per
    family and in all, with a shape that two models' deployments share counted for each model but once in a family's
    and the release's totals."""
    cells: dict[tuple[str, str], list] = {}
    rows: dict[str, list] = {}
    shared = 0
    shared_tasks: list[tuple[tuple[str, ...], str]] = []
    for task in tasks:
        family = kernel_family(task)
        task_models: set[str] = set()
        for shape in task.timed_shapes:
            models = sorted({p["model"] for p in task.provenance.get(shape) or [] if p.get("model")})
            task_models.update(models)
            shared += len(models) > 1
            for model in models:
                for bucket, key in ((cells, (model, family)), (rows, model)):
                    entry = bucket.setdefault(key, [set(), 0])
                    entry[0].add(task.task_id)
                    entry[1] += 1
        if len(task_models) > 1:
            shared_tasks.append((tuple(sorted(task_models, key=str.casefold)), family))
    families = kernel_families(tasks)
    columns = {family: [{t.task_id for t in tasks if kernel_family(t) == family},
                        sum(len(t.timed_shapes) for t in tasks if kernel_family(t) == family)] for family in families}
    return {"families": families, "models": sorted(rows, key=str.casefold), "cells": cells, "rows": rows,
            "columns": columns, "tasks": len(tasks), "shapes": sum(len(t.timed_shapes) for t in tasks),
            "shared": shared, "shared_tasks": shared_tasks}


def coverage_svg(tasks: list[catalog.Task]) -> str:
    """Models (rows) by kernel family (columns): each cell the scored shapes (bold) and tasks a model's deployment
    contributes, shaded by its shapes; per-model totals at the right, per-family and release totals below."""
    data = coverage(tasks)
    families, models = data["families"], data["models"]
    width, left, total_w, row_h = 1000, 200, 112, 52
    pitch = (width - 16 - left - total_w) / max(1, len(families))
    top = 62
    out: list[str] = []

    def tasks_word(count: int) -> str:
        return f"{count} task" if count == 1 else f"{count} tasks"

    def figure(x: float, y: float, shapes: int, count: int, bold: int = 700) -> None:
        _t(out, x, y + 22, shapes, 17, bold, INK, "middle")
        _t(out, x, y + 41, tasks_word(count), T_SMALL, 400, INK, "middle")

    for j, family in enumerate(families):
        parts = FAMILY_HEADINGS.get(family) or (family_label(family),)
        x = left + pitch * (j + 0.5)
        for k, part in enumerate(parts):
            _t(out, x, top - 14 - 19 * (len(parts) - 1 - k), part, T_LABEL, 600, INK, "middle")
    x_total = width - 16 - total_w / 2
    _t(out, x_total, top - 14, "Total", T_LABEL, 600, INK, "middle")
    for i, model in enumerate(models):
        y = top + i * row_h
        _t(out, left - 14, y + 31, model, T_LABEL, 500, INK, "end")
        for j, family in enumerate(families):
            found = data["cells"].get((model, family))
            if not found:
                continue
            ids, shapes = found
            fill = next(colour for floor, colour in COVERAGE_STEPS if shapes >= floor)
            x = left + pitch * j
            out.append(f'<rect x="{x + 1:.1f}" y="{y + 1}" width="{pitch - 2:.1f}" height="{row_h - 2}" rx="4" '
                       f'fill="{fill}"><title>{escape(model)}, {escape(family_label(family))}: {shapes} scored '
                       f'shapes in {tasks_word(len(ids))}</title></rect>')
            figure(x + pitch / 2, y, shapes, len(ids))
        ids, shapes = data["rows"][model]
        figure(x_total, y, shapes, len(ids), 600)
    y = top + len(models) * row_h + 10
    out.append(f'<line x1="16" x2="{width - 16}" y1="{y - 5}" y2="{y - 5}" stroke="#c9ced6"/>')
    _t(out, left - 14, y + 31, "Total", T_LABEL, 600, INK, "end")
    for j, family in enumerate(families):
        ids, shapes = data["columns"][family]
        figure(left + pitch * (j + 0.5), y, shapes, len(ids), 600)
    figure(x_total, y, data["shapes"], data["tasks"])
    note = "Bold: scored shapes."
    for models, family in data["shared_tasks"]:
        note += (f" {' and '.join(models)} share one {family_label(family)} task: it counts in both rows and once in "
                 "the totals.")
    _t(out, 16, y + row_h + 30, note, T_SMALL, 400, MUTED)
    height = y + row_h + 44
    return _svg(width, height, f"Scored shapes and tasks per model and kernel family: {data['tasks']} tasks, "
                f"{data['shapes']} scored shapes", out)


#: The pipeline's steps: icon, accent and light tint (deployment and its shapes green, production orange, the bar
#: neutral, the FlyDSL starting code and the agent purple, the evaluation blue), title, caption lines.
PIPELINE = (
    ("rack", "#1f8a63", "#e9f6f1", "Deployment", ("best MI355X", "serving recipe", "per model")),
    ("trace", "#1f8a63", "#e9f6f1", "Call sites", ("every place the", "model calls", "the kernel")),
    ("grid", "#1f8a63", "#e9f6f1", "Shapes", ("4 token counts", "per call site")),
    ("replay", "#c0631e", "#fdf1e6", "Replay", ("production's", "dispatch picks", "its kernel")),
    ("bar", "#4b5563", "#f1f2f4", "Bar", ("the faster of", "production and", "the starter")),
    ("code", "#6b4fbf", "#f1ecfa", "Agent", ("patches the", "FlyDSL starter")),
    ("check", "#2f6fbd", "#e7f0fb", "Check", ("every call, on", "fresh inputs")),
    ("watch", "#2f6fbd", "#e7f0fb", "Score", ("geometric mean", "of the speedups")),
)
#: Where the release's fixed part ends: steps before it are built once per release, the rest run per submission.
PIPELINE_FIXED = 5


def _pipeline_icon(kind: str, cx: float, cy: float, c: str) -> str:
    line = f'fill="none" stroke="{c}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"'
    bold = line.replace('stroke-width="2.4"', 'stroke-width="3"')
    if kind == "rack":
        return "".join(f'<rect x="{cx - 19:.1f}" y="{cy - 18 + 13 * k:.1f}" width="38" height="10" rx="3" {line}/>'
                       f'<circle cx="{cx + 12:.1f}" cy="{cy - 13 + 13 * k:.1f}" r="1.8" fill="{c}"/>' for k in range(3))
    if kind == "trace":
        marks = [f'<line x1="{cx - 22:.1f}" y1="{cy + 9:.1f}" x2="{cx + 22:.1f}" y2="{cy + 9:.1f}" {line}/>']
        for dx, h, solid in ((-18, 14, False), (-8, 22, True), (2, 10, False), (12, 22, True)):
            fill = c if solid else "none"
            marks.append(f'<rect x="{cx + dx:.1f}" y="{cy + 5 - h:.1f}" width="6" height="{h}" rx="1.5" fill="{fill}" '
                         f'stroke="{c}" stroke-width="2"/>')
        return "".join(marks)
    if kind == "grid":
        return "".join(f'<circle cx="{cx - 18 + 12 * i:.1f}" cy="{cy - 12 + 12 * j:.1f}" r="3.4" fill="{c}"/>'
                       for i in range(4) for j in range(3))
    if kind == "replay":
        return (f'<path d="M{cx + 15:.1f},{cy - 8:.1f} A17,17 0 1,0 {cx + 16:.1f},{cy + 6:.1f}" {line}/>'
                f'<path d="M{cx + 8:.1f},{cy - 9:.1f} L{cx + 16:.1f},{cy - 8:.1f} L{cx + 17:.1f},{cy - 16:.1f}" {line}/>'
                f'<path d="M{cx - 5:.1f},{cy - 8:.1f} L{cx + 7:.1f},{cy:.1f} L{cx - 5:.1f},{cy + 8:.1f} Z" fill="{c}"/>')
    if kind == "bar":
        # production's time (orange) and the starting code's (purple), the bar at the shorter one
        return (f'<rect x="{cx - 20:.1f}" y="{cy - 12:.1f}" width="38" height="9" rx="2" fill="{COLOURS[1]}"/>'
                f'<rect x="{cx - 20:.1f}" y="{cy + 3:.1f}" width="25" height="9" rx="2" fill="{COLOURS[2]}"/>'
                f'<line x1="{cx + 5:.1f}" y1="{cy - 19:.1f}" x2="{cx + 5:.1f}" y2="{cy + 19:.1f}" stroke="{c}" '
                'stroke-width="2.4" stroke-linecap="round"/>')
    if kind == "code":
        return "".join(f'<path d="M{cx + 9 * s:.1f},{cy - 14:.1f} L{cx + 22 * s:.1f},{cy:.1f} '
                       f'L{cx + 9 * s:.1f},{cy + 14:.1f}" {bold}/>' for s in (-1, 1)) + \
            f'<line x1="{cx + 4:.1f}" y1="{cy - 17:.1f}" x2="{cx - 4:.1f}" y2="{cy + 17:.1f}" {bold}/>'
    if kind == "check":
        return (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="18" {line}/>'
                f'<path d="M{cx - 8:.1f},{cy + 1:.1f} L{cx - 2:.1f},{cy + 7:.1f} L{cx + 9:.1f},{cy - 6:.1f}" {bold}/>')
    return (f'<circle cx="{cx:.1f}" cy="{cy + 3:.1f}" r="17" {line}/>'
            f'<line x1="{cx:.1f}" y1="{cy + 3:.1f}" x2="{cx + 8:.1f}" y2="{cy - 6:.1f}" {line}/>'
            f'<rect x="{cx - 5:.1f}" y="{cy - 22:.1f}" width="10" height="5" rx="1.5" fill="{c}"/>')


def pipeline_svg() -> str:
    """How a task is built and scored, left to right: the deployment, its call sites and shapes, production's
    replayed dispatch, the bar (the faster of production and the starting code), then per submission the agent's patch,
    the check of every call and the score."""
    width, cy, r = 1000, 106, 36
    pitch = (width - 28) / len(PIPELINE)
    out: list[str] = []
    centre = [14 + pitch * (i + 0.5) for i in range(len(PIPELINE))]
    for first, last, label in ((0, PIPELINE_FIXED - 1, "built once per release"),
                               (PIPELINE_FIXED, len(PIPELINE) - 1, "each submission")):
        x0, x1 = centre[first] - r, centre[last] + r
        out.append(f'<path d="M{x0:.1f},{cy - r - 14} V{cy - r - 22} H{x1:.1f} V{cy - r - 14}" fill="none" '
                   f'stroke="#c9ced6" stroke-width="1.5"/>')
        _t(out, (x0 + x1) / 2, cy - r - 30, label, T_SMALL, 400, MUTED, "middle")
    for i, (kind, colour, tint, title, caption) in enumerate(PIPELINE):
        cx = centre[i]
        out.append(f'<circle cx="{cx:.1f}" cy="{cy}" r="{r}" fill="{tint}"/>')
        out.append(_pipeline_icon(kind, cx, cy, colour))
        _t(out, cx, cy + r + 30, title, 17, 600, INK, "middle")
        for k, text in enumerate(caption):
            _t(out, cx, cy + r + 54 + 20 * k, text, T_SMALL, 400, INK2, "middle")
        if i < len(PIPELINE) - 1:
            x = (cx + centre[i + 1]) / 2
            out.append(f'<path d="M{x - 5:.1f},{cy - 8} L{x + 3:.1f},{cy} L{x - 5:.1f},{cy + 8}" fill="none" '
                       'stroke="#b6bdc6" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>')
    height = cy + r + 54 + 20 * (max(len(step[4]) for step in PIPELINE) - 1) + 18
    return _svg(width, height, "How a flybench task is built and scored", out)


#: The README's example task ("What a task is"): its parts are read from the catalog.
EXAMPLE_TASK = "gemm.bf16.deepseek-v4.1-flash"
#: The token-count key of a shape, by kind of task (the other keys name the call site).
TOKEN_KEYS = ("M", "T", "S")


def _sci(value: float) -> str:
    mantissa, exponent = f"{value:.0e}".split("e")
    return f"{mantissa}e-{int(exponent[1:])}" if exponent.startswith("-") else f"{value:g}"


def readme_task(tasks: list[catalog.Task]) -> str:
    """The README's table of what a task is: each part, its rule, and the example task's value."""
    task = next((t for t in tasks if t.task_id == EXAMPLE_TASK), tasks[0])
    rows = [p for shape in task.timed_shapes for p in task.provenance.get(shape) or []]
    models = sorted({p["model"] for p in rows if p.get("model")})
    engines = sorted({ENGINES.get(str(p.get("engine")).lower(), p.get("engine")) for p in rows if p.get("engine")})
    recipes = sorted({p["recipe"] for p in rows if p.get("recipe")})
    params = [task.params(shape) for shape in task.timed_shapes]
    key = next((k for k in TOKEN_KEYS if all(k in p for p in params)), None)
    sites = len({tuple(sorted((k, str(v)) for k, v in p.items() if k != key)) for p in params})
    counts = sorted({int(p[key]) for p in params}) if key else []
    shapes = (f"{len(task.timed_shapes)}: {sites} call {'site' if sites == 1 else 'sites'} × {key} "
              + ", ".join(str(v) for v in counts)) if key else str(len(task.timed_shapes))
    module = str(task.raw.get("entry", {}).get("module", "")).replace(".", "/") + ".py"
    subtree = ", ".join(f"`{path}`" for path in task.raw.get("subtree") or []) or "-"
    bars = Counter(source(_entries(task).get(shape) or {}) for shape in task.timed_shapes)
    who = [("the starting code" if name == "starter_flydsl" else
            f"production's {LIBRARY_NAMES.get('flydsl' if name == 'prod_flydsl' else name, name)} kernel", count)
           for name, count in bars.most_common()]
    bar = ", ".join(f"{name} on {count} {'shape' if count == 1 else 'shapes'}" for name, count in who)
    tol = task.tolerance
    if tol.get("metric") == "exact":
        tolerance = "exact (index outputs)"
    else:
        problem = str(tol.get("source", "")).split(" (")[0].split(":")[0]
        tolerance = f"{_sci(float(tol['level']))} (GPU MODE `{problem.split()[0]}`)" if problem else \
            _sci(float(tol["level"]))
    lines = ["| part | rule | example: `" + task.task_id + "` |", "|---|---|---|",
             f"| Kernel and format | the op the engine calls, in one data format (operand widths and scale "
             f"granularity); decode and prefill share a task unless the engine runs different kernels for them | "
             f"{task.title} |",
             f"| Model | one deployment per model: the InferenceX MI355X recipe (SGLang, vLLM or ATOM; agentic "
             f"traffic first) with the highest throughput per GPU at 50 tokens/s per user, else the engine's own "
             f"MI355X recipe | {', '.join(models)} on {', '.join(engines)}"
             + (f" (`{recipes[0]}`)" if len(recipes) == 1 else "") + " |",
             f"| Shapes | every call site of the kernel there × 4 token counts: the smallest, median and largest "
             f"decode batch of the recipe's sweep and the prefill chunk (attention: batch × KV length); every shape "
             f"is scored | {shapes} |",
             f"| Starting code | the FlyDSL kernel upstream ships for the op, or a plain FlyDSL kernel written for "
             f"flybench where upstream has none | `{module}` |",
             f"| Submission | a patch to the task's subtree of FlyDSL's source tree | {subtree} |",
             f"| Bar | per shape, the faster of production's kernel and the starting code | {bar} |",
             f"| Tolerance | the family's GPU MODE value, raised along GPU MODE's steps until production's kernel and "
             f"the starting code pass | {tolerance} |"]
    return "\n".join(lines) + "\n"


# ---- writing and checking -------------------------------------------------------------------------------------------

def outputs(root: Path) -> dict[str, str]:
    """Every generated file's path (relative to `root`) and text."""
    tasks = catalog.load_all(root / "tasks")
    out = {"docs/CATALOG.md": catalog_md(tasks), "docs/OPPORTUNITIES.md": opportunities_md(tasks),
           "docs/ADOPTION.md": adoption_md(tasks),
           "docs/figures/pipeline.svg": pipeline_svg(),
           "docs/figures/coverage.svg": coverage_svg(tasks),
           "docs/figures/bar_sources.svg": bar_sources_svg(tasks),
           "docs/figures/opportunities.svg": opportunities_svg(tasks)}
    validation = validation_md(root)
    if validation:
        out["docs/VALIDATION.md"] = validation
    blocks = {"task": readme_task(tasks), "card": card_numbers(tasks, root), "exclusions": exclusions_md(tasks)}
    for name in ("README.md", "BENCHMARK_CARD.md"):
        path = root / name
        if path.is_file():
            out[name] = BLOCK.sub(lambda m: m.group(1) + blocks.get(m.group("name"), m.group("body")) + m.group(4),
                                  path.read_text())
    return out


def write(root: Path | None = None) -> list[str]:
    root = root or paths.root()
    written = []
    for name, text in outputs(root).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.read_text() != text:
            path.write_text(text)
            written.append(name)
    return written


def check(root: Path | None = None) -> list[str]:
    root = root or paths.root()
    return [f"{name} is not what `flybench report --write` generates from tasks/" for name, text in
            outputs(root).items() if not (root / name).is_file() or (root / name).read_text() != text]
