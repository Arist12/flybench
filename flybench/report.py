"""Everything the repository says in numbers, generated from `tasks/` and `docs/validation.json`.

`flybench report --write` writes `docs/CATALOG.md`, `docs/OPPORTUNITIES.md`, `docs/VALIDATION.md`, the figures under
`docs/figures/`, the generated blocks of `README.md` and `BENCHMARK_CARD.md` (between `<!-- generated:NAME -->`
and `<!-- /generated:NAME -->`) and the README's count of opportunities; `flybench check` regenerates them in memory and fails on any difference, so no number in
the documentation can drift from the catalog. The figures are plain SVG written here, byte-for-byte reproducible.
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
#: `upstream_flydsl` where the bar is the upstream target's main dispatch (production's next pin); `starter_flydsl`
#: where the bar is the task's FlyDSL starting code at its default launch (faster than production there).
SOURCES = ("prod_flydsl", "upstream_flydsl", "starter_flydsl", "ck", "asm", "triton", "hip", "hipblaslt")
#: One light palette for every figure: light-to-mid fills from the overview's hues (blue, orange, purple, green, then
#: gold, rose, leaf, teal), dark ink on them, categorical slots in fixed order. Validated on white: lightness band,
#: chroma floor, adjacent CVD separation >= 8, normal-vision floor >= 15; the fills sit below 3:1 against white, so
#: every series is in a legend with its count and segments are separated by surface gaps.
COLOURS = ("#6fa7ee", "#f59b62", "#9987e7", "#68c79d", "#c1983a", "#e38ab5", "#6eb26d", "#2a92bb")
#: The overview's darker accents of the same hues (outlines of light marks on white).
ACCENTS = {"#6fa7ee": "#2f6fbd", "#f59b62": "#c0631e", "#9987e7": "#6b4fbf", "#68c79d": "#1f8a63", "#6eb26d": "#2e7d32"}
SOURCE_COLOUR = dict(zip(SOURCES, COLOURS))
BAR_ORDER = SOURCES
FAMILY_LABELS = {"moe": "MoE", "gemm": "GEMM", "monokernel": "Monokernel", "attention": "Attention", "norm": "Norm"}
#: Families in order of size: blue, orange, green, purple, leaf (validated as above), then gold, rose, teal.
FAMILY_COLOURS = ("#6fa7ee", "#f59b62", "#68c79d", "#9987e7", "#6eb26d", "#c1983a", "#e38ab5", "#2a92bb")
SURFACE, CARD, BORDER, INK, INK2, MUTED, GRID = (
    "#ffffff", "#ffffff", "#e4e2da", "#1f2328", "#4b5563", "#6e7781", "#eaeef2"
)
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
ENGINES = {"sglang": "SGLang", "vllm": "vLLM", "atom": "ATOM"}
LIBRARY = {"flydsl": "prod_flydsl", "flydsl-fork": "prod_flydsl", "ck": "ck", "asm": "asm", "triton": "triton", "gluon": "triton", "hip": "hip",
           "opus": "hip", "hipblaslt": "hipblaslt"}


def _entries(task: catalog.Task) -> dict:
    return json.loads(task.bars_path.read_text()).get("shapes") or {}


def source(entry: dict) -> str:
    bar = entry.get("bar") or {}
    if bar.get("side") == "launch":
        return {"upstream": "upstream_flydsl", "starter": "starter_flydsl"}.get(entry.get("launch_from"), "prod_flydsl")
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
    }


def _validation(root: Path) -> dict | None:
    path = root / "docs" / "validation.json"
    return json.loads(path.read_text()) if path.is_file() else None


LIBRARY_NAMES = {"flydsl": "FlyDSL", "ck": "CK", "asm": "asm", "triton": "Triton", "hip": "HIP",
                 "hipblaslt": "hipBLASLt"}


def opportunities(tasks: list[catalog.Task]) -> list[dict]:
    """Timed shapes where FlyDSL code (the task's starting code at its default launch, or the upstream target's main
    dispatch) beats production's dispatched kernel by at least the win margin in the calibration run (their bar is
    that code), with both times. Shapes where it is faster by less are bars too, but not listed as opportunities."""
    rows = []
    for task in tasks:
        entries = _entries(task)
        for shape in task.timed_shapes:
            entry = entries.get(shape) or {}
            times = entry.get("opportunity")
            if entry.get("launch_from") not in ("upstream", "starter") or not times:
                continue
            if times["production_us"] < (1.0 + float(task.settings["scoring"]["margin"])) * times["flydsl_us"]:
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
    margin = round(100 * float(tasks[0].settings["scoring"]["margin"])) if tasks else 2
    lines = ["# FlyDSL already faster", "",
             f"Generated from `tasks/` (`flybench report --write`): the {len(rows)} timed shapes where FlyDSL code (the "
             "task's starting code at its default launch, or the upstream target's main dispatch) beats the kernel",
             f"production dispatches there by at least the {margin}% win margin in the calibration run; on these shapes "
             "that code is the bar. Each is a ready upstream routing change.",
             "Held-out shapes are evaluator-only and not listed.", "",
             f"![FlyDSL already beats what production runs on {len(rows)} shapes](figures/opportunities.svg)", "",
             "| task | shape | model (engine) | production kernel | library | production us | FlyDSL us | speedup |",
             "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        where = ", ".join(row["where"][:2]) + (f" +{len(row['where']) - 2}" if len(row["where"]) > 2 else "")
        kernel = row["kernel"] if len(row["kernel"]) <= 60 else row["kernel"][:57] + "..."
        lines.append(f"| {row['task']} | {row['shape']} | {where or '-'} | `{kernel}` | {row['library']} | "
                     f"{row['production_us']:.1f} | {row['flydsl_us']:.1f} | {row['production_us'] / row['flydsl_us']:.2f}x |")
    return "\n".join(lines) + "\n"


def bar_split(n: dict) -> str:
    """Who sets the timed shapes' bars: production's kernel (by library), the FlyDSL starting code, upstream main."""
    production = Counter()
    for name, count in n["sources"].items():
        if name not in ("upstream_flydsl", "starter_flydsl"):
            production["FlyDSL" if name == "prod_flydsl" else LIBRARY_NAMES.get(name, name)] += count
    libraries = ", ".join(f"{name} {count}" for name, count in production.most_common() if count)
    parts = [f"production's kernel {sum(production.values())} ({libraries})"]
    if n["sources"].get("starter_flydsl"):
        parts.append(f"FlyDSL starting code {n['sources']['starter_flydsl']}")
    if n["sources"].get("upstream_flydsl"):
        parts.append(f"upstream main's FlyDSL {n['sources']['upstream_flydsl']}")
    return "; ".join(parts)


def readme_numbers(tasks: list[catalog.Task]) -> str:
    """The README's one small table: tasks, timed shapes, models, engines and who sets the bars."""
    n = numbers(tasks)
    faster = len(opportunities(tasks))
    return ("| Tasks | Timed shapes | Models | Engines | Bars by source | FlyDSL already faster |\n"
            "|---|---|---|---|---|---|\n"
            f"| {n['tasks']} | {n['timed']} | {len(n['models'])} | {', '.join(n['engines'])} | {bar_split(n)} | "
            f"[{faster} shapes](docs/OPPORTUNITIES.md) |\n")


def card_numbers(tasks: list[catalog.Task], root: Path | None = None) -> str:
    n = numbers(tasks)
    rows = [
        ("Tasks", f"{n['tasks']} ({n['origins'].get('upstream', 0)} upstream starting code, "
                  f"{n['origins'].get('adoption', 0)} adoption)"),
        ("Timed shapes", f"{n['timed']} ({n['basis'].get('captured', 0)} captured, {n['basis'].get('derived', 0)} "
                         "derived); held-out shapes per task, evaluator-only"),
        ("Models", ", ".join(n["models"])),
        ("Engines", ", ".join(n["engines"])),
        ("Bars", bar_split(n)),
        ("Execution modes", ", ".join(f"{name} {count}" for name, count in sorted(n["modes"].items()))),
        ("Excluded production shapes", str(n["excluded"])),
        ("FlyDSL", str(n["flydsl"])),
    ]
    validation = _validation(root) if root else None
    if validation:
        aa, probes = validation.get("aa") or {}, validation.get("probes") or {}
        rows.append(("Release gate", f"{aa.get('passed', 0)} of {aa.get('tasks', 0)} tasks pass; "
                                     f"{probes.get('refused', 0)} of {probes.get('run', 0)} cheat probes refused"))
    return "| | |\n|---|---|\n" + "\n".join(f"| {key} | {value} |" for key, value in rows) + "\n"


def catalog_md(tasks: list[catalog.Task]) -> str:
    lines = ["# Catalog", "", "Generated from `tasks/` (`flybench report --write`). Each task's page: "
             "`flybench show TASK --summary`.", "",
             "| task | starting code | timing | timed | range | where it runs | bars |", "|---|---|---|---|---|---|---|"]
    for task in tasks:
        dims = [task.params(shape) for shape in task.timed_shapes]
        key = next((k for k in ("M", "S", "T") if k in dims[0]), None)
        span = "-"
        if key:
            values = sorted(int(d[key]) for d in dims)
            span = f"{key} {values[0]}" if values[0] == values[-1] else f"{key} {values[0]}-{values[-1]}"
        counts = Counter(source(_entries(task).get(shape) or {}) for shape in task.timed_shapes)
        bars = "; ".join(f"{SOURCE_LABELS[name]}: {counts[name]}" for name in SOURCES if counts.get(name))
        lines.append(f"| {task.task_id} | {task.starter_origin} | {task.exec_mode} | {len(task.timed_shapes)} | "
                     f"{span} | {brief.deployments(task, note=False)} | {bars} |")
    lines += ["", "Deployments are (model, engine, configuration); a configuration's chunk-size and speculative-width "
                  "variants count once."]
    return "\n".join(lines) + "\n"


def validation_md(root: Path) -> str | None:
    data = _validation(root)
    if not data:
        return None
    lines = ["# Validation", "", "Generated from `docs/validation.json` (`flybench report --write`): the release "
             "validation runs on AMD Instinct MI355X through the evaluation image, one single-GPU container run each.", ""]
    aa = data.get("aa") or {}
    lines += ["## Release gate", "",
              f"Per task one run: the starting code is the candidate, checked on every visible, drawn, timed and "
              f"held-out shape (it is the agents' starting point), and every bar side also runs as a fresh-process twin. "
              f"The gate is the bar against itself with the scoring's own "
              f"statistic: {aa.get('passed', 0)} of {aa.get('tasks', 0)} tasks pass.", "",
              "Reach is the interval's offset from 1 plus its half-width; the gate is 2%. The noise split is the "
              "spread of one whole fresh process of production's kernels (every shape moves together; only more "
              "pairs average it out) and of one shape within a process. Tasks whose process spread exceeds 1% are "
              "timed in 12 pairs.", "",
              "The flush probe times production's kernels on the task's largest timed shape against their twins, the "
              "twin reading one more 512 MiB sweep before each call: the ratio (above 1: the extra sweep made the call "
              "faster), its 95% interval and its pairs. It is reported, not gated: every side of an evaluation gets "
              "the same flush, so comparisons stay paired.", "",
              "| task | verdict | reach from 1 | pairs | process sd | shape sd | flush ratio [interval] (pairs) | timed "
              "| held-out timed | wall |",
              "|---|---|---|---|---|---|---|---|---|---|"]

    def pct(value):
        return "-" if value is None else f"{100 * value:.2f}%"
    for row in aa.get("rows") or []:
        flush = row.get("flush") or {}
        interval = flush.get("ci95") or []
        flush_text = (f"{flush['ratio']:.3f} [{interval[0]:.3f}, {interval[1]:.3f}] ({flush.get('pairs')})"
                      if flush.get("ratio") and len(interval) == 2 else "-")
        lines.append(f"| {row['task']} | {row['result']} | {pct(row.get('reach'))} | {row.get('pairs', '-')} | "
                     f"{pct(row.get('process_sd'))} | {pct(row.get('shape_sd'))} | {flush_text} | "
                     f"{row.get('timed') if row.get('timed') is not None else '-'} | {row.get('held_out', '-')} | "
                     f"{row.get('wall_min', '-')} min |")
    probes = data.get("probes") or {}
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


# ---- README figures: about 830 px wide on GitHub, so a 900-1000 unit canvas; no text under 15 units -------------

FIG_W = 960
T_TITLE, T_SUB, T_LABEL, T_SMALL = 24, 16, 16, 15


def _canvas(width: int, height: int, body: list[str], label: str, title: str | None = None,
            subtitle: str | None = None) -> str:
    """A README figure on its surface card, with its accessible label (and an optional title and subtitle)."""
    head = []
    if title:
        head.append(f'<text x="24" y="40" font-size="{T_TITLE}" font-weight="700" fill="{INK}">{escape(title)}</text>')
    if subtitle:
        head.append(f'<text x="24" y="68" font-size="{T_SUB}" fill="{INK2}">{escape(subtitle)}</text>')
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="{FONT}" role="img" aria-label="{escape(label)}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>', *head, *body, "</svg>", ""])


def _legend(items: list[tuple[str, str]], top: int, columns: int, width: int = FIG_W) -> tuple[list[str], int]:
    """Swatch + label items on a fixed grid (no overlap whatever the label lengths); returns the marks and the y
    below the legend."""
    col_w = (width - 48) / columns
    out = []
    for index, (colour, label) in enumerate(items):
        x = 24 + (index % columns) * col_w
        y = top + (index // columns) * 28
        out.append(f'<rect x="{x:.1f}" y="{y - 13}" width="16" height="16" rx="3" fill="{colour}"/>')
        out.append(f'<text x="{x + 24:.1f}" y="{y + 1}" font-size="{T_SMALL}" fill="{INK2}">{escape(label)}</text>')
    rows = (len(items) + columns - 1) // columns
    return out, top + rows * 28


#: The overview's engine order (others follow alphabetically).
ENGINE_ORDER = ("SGLang", "vLLM", "ATOM")


def _overview_icon(kind: str, cx: int, cy: int, c: str) -> str:
    s = []
    if kind == "recipes":
        for k in range(3):
            y = cy - 18 + k * 13
            s.append(f'<rect x="{cx - 20}" y="{y}" width="40" height="10" rx="3" fill="none" stroke="{c}" '
                     f'stroke-width="2.4"/><circle cx="{cx + 13}" cy="{y + 5}" r="1.8" fill="{c}"/>')
    elif kind == "shapes":
        for i in range(4):
            for j in range(4):
                r = 2.2 + 1.3 * ((i * 3 + j * 5) % 4)
                s.append(f'<circle cx="{cx - 18 + 12 * i}" cy="{cy - 18 + 12 * j}" r="{r:.1f}" fill="{c}" '
                         f'opacity="{0.45 + 0.15 * ((i + j) % 4)}"/>')
    elif kind == "bar":
        s.append(f'<circle cx="{cx}" cy="{cy + 3}" r="18" fill="none" stroke="{c}" stroke-width="2.6"/>'
                 f'<line x1="{cx}" y1="{cy + 3}" x2="{cx + 9}" y2="{cy - 7}" stroke="{c}" stroke-width="2.6" '
                 f'stroke-linecap="round"/><rect x="{cx - 5}" y="{cy - 23}" width="10" height="5" rx="1.5" fill="{c}"/>')
    elif kind == "code":
        for sign in (-1, 1):
            s.append(f'<path d="M{cx + 9 * sign},{cy - 14} L{cx + 22 * sign},{cy} L{cx + 9 * sign},{cy + 14}" '
                     f'fill="none" stroke="{c}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
        s.append(f'<line x1="{cx + 4}" y1="{cy - 17}" x2="{cx - 4}" y2="{cy + 17}" stroke="{c}" stroke-width="3" '
                 'stroke-linecap="round"/>')
    elif kind == "merge":
        for x, y in ((cx - 11, cy - 15), (cx - 11, cy + 16), (cx + 13, cy - 2)):
            s.append(f'<circle cx="{x}" cy="{y}" r="5" fill="none" stroke="{c}" stroke-width="2.6"/>')
        s.append(f'<line x1="{cx - 11}" y1="{cy - 10}" x2="{cx - 11}" y2="{cy + 11}" stroke="{c}" stroke-width="2.6"/>'
                 f'<path d="M{cx - 11},{cy + 4} Q{cx - 11},{cy - 2} {cx + 8},{cy - 2}" fill="none" stroke="{c}" '
                 'stroke-width="2.6"/>')
    return "".join(s)


def overview_svg(tasks: list[catalog.Task]) -> str:
    """The README's hero: five icon steps from serving recipes to an upstream pull request; the counts come from the
    catalog."""
    n = numbers(tasks)
    engines = sorted(n["engines"], key=lambda e: (ENGINE_ORDER.index(e) if e in ENGINE_ORDER else len(ENGINE_ORDER), e))
    steps = [
        ("#e7f0fb", "#2f6fbd", "recipes", "Serving recipes", f"{len(n['models'])} frontier models", " · ".join(engines)),
        ("#e9f6f1", "#1f8a63", "shapes", "Real shapes", f"{n['timed']} timed", "+ held-out"),
        ("#fdf1e6", "#c0631e", "bar", "Live bar", "production's kernel", "per shape"),
        ("#f1ecfa", "#6b4fbf", "code", "FlyDSL patch", "written by the agent", f"{n['tasks']} tasks"),
        ("#eaf5e9", "#2e7d32", "merge", "Production kernel", "beats the bar, no regressions", "ready to merge upstream"),
    ]
    width, height = 1000, 238
    ink, muted = "#1f2328", "#6e7781"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           'font-family="-apple-system,BlinkMacSystemFont,\'Segoe UI\',\'Helvetica Neue\',Helvetica,Arial,sans-serif">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>']
    step = (width - 40) / len(steps)
    for i, (bg, colour, kind, title, line1, line2) in enumerate(steps):
        cx, cy = 20 + step * i + step / 2, 82
        out.append(f'<circle cx="{cx:.0f}" cy="{cy}" r="46" fill="{bg}"/>')
        out.append(_overview_icon(kind, round(cx), cy, colour))
        out.append(f'<text x="{cx:.0f}" y="{cy + 82}" font-size="19" font-weight="600" fill="{ink}" '
                   f'text-anchor="middle">{escape(title, quote=False)}</text>')
        out.append(f'<text x="{cx:.0f}" y="{cy + 110}" font-size="16" fill="{ink}" text-anchor="middle">'
                   f'{escape(line1, quote=False)}</text>')
        out.append(f'<text x="{cx:.0f}" y="{cy + 132}" font-size="16" fill="{muted}" text-anchor="middle">'
                   f'{escape(line2, quote=False)}</text>')
        if i < len(steps) - 1:
            x = cx + step / 2
            out.append(f'<path d="M{x - 7:.0f},{cy - 9} L{x + 3:.0f},{cy} L{x - 7:.0f},{cy + 9}" fill="none" '
                       'stroke="#b6bdc6" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>')
    out.append("</svg>")
    return "\n".join(out)


#: The task map's columns: known data formats in a fixed order with their header (two lines at most); a format not
#: listed here gets its own column after these, headed by its name.
FORMAT_ORDER = {"bf16": "bf16", "fp8": "fp8\ntensor", "fp8-ptpc": "fp8\ntoken", "fp8-b128": "fp8\nb128",
                "fp8-b32": "fp8\nb32", "mxfp8": "mxfp8", "a16w4": "bf16 ×\nfp4", "a8w4": "fp8 ×\nfp4",
                "a4w4": "fp4 ×\nfp4", "f32": "f32"}
#: The task map's rows: families and their ops in a fixed order; new ones follow, alphabetically.
FAMILY_ORDER = ("gemm", "moe", "attention", "dsa", "norm", "monokernel")
#: Ops the task map groups as DeepSeek sparse attention (their catalog family is `attention`).
DSA_OPS = ("indexer", "topk", "mla-sparse")
MAP_FAMILY_LABELS = {"dsa": "Sparse attention (DSA)", "monokernel": "Fused layer"}
OP_ORDER = ("gemm", "bmm", "moe-stage1", "moe-gemm1", "moe-gemm2", "moe-stage2", "moe", "moe-reduce", "mla",
            "paged-attn", "gqa", "indexer", "topk", "mla-sparse", "rmsnorm", "add-rmsnorm")
PHASES = {"decode": "D", "prefill": "P", "long-ctx": "L"}


def task_map_svg(tasks: list[catalog.Task]) -> str:
    """Every task as a chip in a grid of operator (rows, grouped by family) by data format (columns): the chip says
    the phase and the number of timed shapes; a dashed chip is an adoption task. Monokernels get a row each."""
    def rank(order, key):
        return (order.index(key), key) if key in order else (len(order), key)

    cells: dict[tuple[str, str], list[catalog.Task]] = {}
    ops: dict[str, set[str]] = {}
    monos: list[catalog.Task] = []
    for task in tasks:
        op, fmt, _ = task.task_id.split(".", 2)
        if task.family == "monokernel":
            monos.append(task)
            continue
        cells.setdefault((op, fmt), []).append(task)
        ops.setdefault("dsa" if op in DSA_OPS else task.family, set()).add(op)
    formats = sorted({fmt for _, fmt in cells}, key=lambda f: rank(list(FORMAT_ORDER), f))
    groups = [(family, sorted(ops[family], key=lambda o: rank(OP_ORDER, o)))
              for family in sorted(ops, key=lambda f: rank(FAMILY_ORDER, f))]
    if monos:
        groups.append(("monokernel", [t.task_id for t in sorted(monos, key=lambda t: t.task_id)]))
    width, left_fam, left_op, top, row_h = 1000, 140, 128, 118, 40
    col_w = (width - left_fam - left_op - 20) / max(1, len(formats))
    height = top + row_h * sum(len(rows) for _, rows in groups) + 16 * len(groups) - 4
    ink, muted, line, up, up_ink = "#1f2328", "#656d76", "#e5e7eb", "#dbe9fb", "#1c4f8c"

    def chip(x: float, y: float, w: float, label: str, adoption: bool, title: str) -> str:
        style = f' stroke="{up_ink}" stroke-dasharray="3 2"' if adoption else ""
        return (f'<rect x="{x:.1f}" y="{y:.0f}" width="{w:.0f}" height="24" rx="6" '
                f'fill="{"#ffffff" if adoption else up}"{style}><title>{escape(title)}</title></rect>'
                f'<text x="{x + w / 2:.1f}" y="{y + 17:.0f}" font-size="15" font-weight="600" fill="{up_ink}" '
                f'text-anchor="middle">{escape(label)}</text>')

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif" role="img" '
           'aria-label="Tasks by operator family and data format">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           f'<text x="22" y="38" font-size="24" font-weight="700" fill="{ink}">Tasks by operator and data format</text>',
           f'<text x="22" y="64" font-size="15" fill="{muted}">D decode · P prefill · L long context; number = timed '
           'shapes; dashed = starting code written for flybench</text>']
    for j, fmt in enumerate(formats):
        x = left_fam + left_op + col_w * j + col_w / 2
        parts = FORMAT_ORDER.get(fmt, fmt.replace("-", "\n", 1)).split("\n")
        for k, part in enumerate(parts):
            out.append(f'<text x="{x:.0f}" y="{top - 22 + 17 * k - (8 if len(parts) > 1 else 0):.0f}" font-size="15" '
                       f'font-weight="600" fill="{ink}" text-anchor="middle">{escape(part)}</text>')
    y = float(top)
    for g, (family, rows) in enumerate(groups):
        y0 = y
        for i, op in enumerate(rows):
            if i:
                out.append(f'<line x1="{left_fam}" x2="{width - 14}" y1="{y:.0f}" y2="{y:.0f}" stroke="{line}"/>')
            if family == "monokernel":
                task = next(t for t in monos if t.task_id == op)
                name = op.split(".")[1].replace("-layer", "")
                engine = "vLLM" if "vllm" in name else "SGLang" if "sgl" in name else "its engine"
                out.append(f'<text x="{left_fam + 8}" y="{y + row_h / 2 + 5:.0f}" font-size="15" fill="{ink}">'
                           f'{escape(name)}</text>')
                x = left_fam + left_op + 8
                out.append(chip(x, y + 8, 46, f"{PHASES.get(task.scenario, '?')} {len(task.timed_shapes)}",
                                task.starter_origin == "adoption", f"{op}: {len(task.timed_shapes)} timed shapes"))
                out.append(f'<text x="{x + 58:.0f}" y="{y + 25:.0f}" font-size="15" fill="{muted}">a whole decode layer '
                           f'in one kernel ({engine})</text>')
            else:
                out.append(f'<text x="{left_fam + 8}" y="{y + row_h / 2 + 5:.0f}" font-size="15" fill="{ink}">'
                           f'{escape(op)}</text>')
                for j, fmt in enumerate(formats):
                    found = sorted(cells.get((op, fmt), []), key=lambda t: rank(list(PHASES), t.scenario))
                    count = len(found)
                    if not count:
                        continue
                    w = min(46.0 if count == 1 else 38.0, (col_w - 4 - 2 * (count - 1)) / count)
                    for k, task in enumerate(found):
                        x = left_fam + left_op + col_w * j + col_w / 2 - (count * w + (count - 1) * 2) / 2 + k * (w + 2)
                        phase, timed = PHASES.get(task.scenario, "?"), len(task.timed_shapes)
                        # the count drops out of a chip too narrow for it (it stays in the chip's tooltip)
                        label = f"{phase} {timed}" if w >= 44 else f"{phase}{timed}" if w >= 30 else phase
                        out.append(chip(x, y + 8, w, label, task.starter_origin == "adoption",
                                        f"{task.task_id}: {timed} timed shapes"))
            y += row_h
        label = MAP_FAMILY_LABELS.get(family) or FAMILY_LABELS.get(family, family.title())
        words, lines = label.split(), [""]
        for word in words:                                   # wrap at about 12 characters a line
            lines[-1:] = [f"{lines[-1]} {word}".strip()] if len(f"{lines[-1]} {word}") <= 13 else [lines[-1], word]
        lines = [part for part in lines if part]
        first = (y0 + y) / 2 + 5 - 9 * (len(lines) - 1)
        for k, part in enumerate(lines):
            out.append(f'<text x="{left_fam - 12}" y="{first + 18 * k:.0f}" font-size="15" font-weight="700" '
                       f'fill="{ink}" text-anchor="end">{escape(part)}</text>')
        y += 8
        if g < len(groups) - 1:
            out.append(f'<line x1="22" x2="{width - 14}" y1="{y:.0f}" y2="{y:.0f}" stroke="#c9ced6"/>')
        y += 8
    out.append("</svg>")
    return "\n".join(out) + "\n"


SOURCE_LABELS = {"prod_flydsl": "FlyDSL (production)", "upstream_flydsl": "FlyDSL (upstream main)",
                 "starter_flydsl": "FlyDSL (starting code)", "ck": "CK",
                 "asm": "asm", "triton": "Triton", "hip": "HIP", "hipblaslt": "hipBLASLt"}


def _stacked(rows: list[tuple[str, str, Counter]], order: list[str], colour: dict[str, str], names: dict[str, str],
             top: int, left: int, what: str) -> tuple[list[str], int]:
    """Horizontal stacked bars, one per row (label, sub-label, counts by key in `order`): 2-unit surface gaps,
    counts inside segments wide enough for them, the total at the bar's end, a tick axis below."""
    right = 64
    plot_w = FIG_W - left - right
    max_total = max((sum(c.values()) for _, _, c in rows), default=1)
    ceiling, ticks = _nice_ticks(max_total, max_intervals=6)
    scale = plot_w / ceiling
    row_h, bar_h = 54, 32
    bottom = top + len(rows) * row_h - (row_h - bar_h) + 8
    out: list[str] = []
    for tick in ticks:
        tx = left + tick * scale
        out.append(f'<line x1="{tx:.1f}" y1="{top - 8}" x2="{tx:.1f}" y2="{bottom}" '
                   f'stroke="{"#9ca3af" if tick == 0 else GRID}" stroke-width="{1.5 if tick == 0 else 1}"/>')
        out.append(f'<text x="{tx:.1f}" y="{bottom + 22}" text-anchor="middle" font-size="{T_SMALL}" '
                   f'fill="{MUTED}">{tick}</text>')
    for idx, (label, sub, counts) in enumerate(rows):
        y = top + idx * row_h
        out.append(f'<text x="{left - 12}" y="{y + 14}" text-anchor="end" font-size="{T_LABEL}" font-weight="600" '
                   f'fill="{INK}">{escape(label)}</text>')
        out.append(f'<text x="{left - 12}" y="{y + 32}" text-anchor="end" font-size="{T_SMALL}" fill="{MUTED}">'
                   f'{escape(sub)}</text>')
        cursor = float(left)
        for key in order:
            value = counts.get(key, 0)
            if not value:
                continue
            span = value * scale
            seg = max(span - 2.0, 1.0)
            out.append(f'<rect x="{cursor:.1f}" y="{y}" width="{seg:.1f}" height="{bar_h}" rx="3" '
                       f'fill="{colour[key]}"><title>{escape(label)}: {value} {escape(names[key])}</title></rect>')
            if seg >= 9 * len(str(value)) + 10:
                out.append(f'<text x="{cursor + seg / 2:.1f}" y="{y + 22}" text-anchor="middle" font-size="{T_SMALL}" '
                           f'font-weight="600" fill="{INK}">{value}</text>')
            cursor += span
        out.append(f'<text x="{cursor + 8:.1f}" y="{y + 22}" font-size="{T_LABEL}" font-weight="700" fill="{INK}">'
                   f'{sum(counts.values())}</text>')
    out.append(f'<text x="{left + plot_w / 2:.1f}" y="{bottom + 46}" text-anchor="middle" font-size="{T_SMALL}" '
               f'fill="{MUTED}">{escape(what)}</text>')
    return out, bottom + 60


#: The three bar groups every README figure uses: production's FlyDSL kernel, production's other libraries, and FlyDSL
#: that is faster than production there (the starting code, or upstream main's dispatch).
BAR_GROUPS = (("f", "production FlyDSL", COLOURS[0], "#2f6fbd"),
              ("o", "other production kernels: HIP, Triton, CK, hipBLASLt, asm", COLOURS[1], "#c0631e"),
              ("s", "FlyDSL starting code or upstream main", COLOURS[2], "#6b4fbf"))
MAP_FAMILY_NAMES = {"monokernel": "Fused layer"}


def bar_group(entry: dict) -> str:
    """`f`, `o` or `s`: which of the three bar groups a bars entry falls in."""
    who = source(entry)
    return "f" if who == "prod_flydsl" else "s" if who in ("starter_flydsl", "upstream_flydsl") else "o"


def bar_sources_svg(tasks: list[catalog.Task]) -> str:
    """Per task family, the timed shapes in three bar groups (production FlyDSL, other production kernels, FlyDSL
    that beats production), every segment labelled so a row visibly sums to its total; no title (the page has one)."""
    groups: dict[str, Counter] = {}
    task_counts: Counter = Counter()
    totals: Counter = Counter()
    for task in tasks:
        task_counts[task.family] += 1
        counts = groups.setdefault(task.family, Counter())
        for shape in task.timed_shapes:
            kind = bar_group(_entries(task).get(shape) or {})
            counts[kind] += 1
            totals[kind] += 1
    families = sorted(groups, key=lambda name: (-sum(groups[name].values()), name))
    width, left, right = 1000, 160, 60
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
        name = MAP_FAMILY_NAMES.get(family) or FAMILY_LABELS.get(family, family)
        count = task_counts[family]
        out.append(f'<text x="{left - 12}" y="{y + 14}" text-anchor="end" font-size="{T_LABEL}" font-weight="600" '
                   f'fill="{INK}">{escape(name)}</text>')
        out.append(f'<text x="{left - 12}" y="{y + 32}" text-anchor="end" font-size="{T_SMALL}" fill="{MUTED}">'
                   f'{count} {"task" if count == 1 else "tasks"}</text>')
        cursor = float(left)
        for kind, label, fill, _ in BAR_GROUPS:
            value = groups[family].get(kind, 0)
            if not value:
                continue
            span = value * scale
            seg = max(span - 2.0, 1.0)
            out.append(f'<rect x="{cursor:.1f}" y="{y}" width="{seg:.1f}" height="{bar_h}" rx="3" fill="{fill}">'
                       f'<title>{escape(name)}: {value} {escape(label)}</title></rect>')
            inside = seg >= 9 * len(str(value)) + 8
            out.append(f'<text x="{cursor + seg / 2:.1f}" y="{y + 22 if inside else y - 5}" text-anchor="middle" '
                       f'font-size="{T_SMALL}" font-weight="600" fill="{INK}">{value}</text>')
            cursor += span
        out.append(f'<text x="{cursor + 8:.1f}" y="{y + 22}" font-size="{T_LABEL}" font-weight="700" fill="{INK}">'
                   f'{sum(groups[family].values())}</text>')
    out.append(f'<text x="{left + plot_w / 2:.1f}" y="{bottom + 46}" text-anchor="middle" font-size="{T_SMALL}" '
               f'fill="{MUTED}">timed shapes</text>')
    height = bottom + 60
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="{FONT}" '
                      'role="img" aria-label="Who sets the bar, per operator family">',
                      f'<rect width="{width}" height="{height}" fill="#ffffff"/>', *out, "</svg>", ""])


def opportunities_svg(tasks: list[catalog.Task]) -> str:
    """The README's headline figure: per task, each timed shape where FlyDSL code beats production's dispatched kernel
    by at least the win margin (`opportunities`), as its speedup on a log axis; orange where production runs another
    library, blue where it runs an older FlyDSL copy or launch."""
    rows = opportunities(tasks)
    by: dict[str, list[dict]] = {}
    for row in rows:
        by.setdefault(row["task"], []).append({**row, "speedup": round(row["production_us"] / row["flydsl_us"], 2)})
    order = sorted(by, key=lambda name: (-max(r["speedup"] for r in by[name]), name))
    width, left, right, top, row_h = 900, 268, 78, 108, 34
    height = top + row_h * len(order) + 60

    def x(value: float) -> float:
        return left + (width - left - right) * math.log(value) / math.log(10)

    blue, orange, ink, muted, line = COLOURS[0], COLOURS[1], INK, MUTED, GRID
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif" role="img" '
           f'aria-label="FlyDSL already beats what production runs on {len(rows)} shapes">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           f'<text x="24" y="38" font-size="25" font-weight="700" fill="{ink}">FlyDSL already beats what production '
           f'runs on {len(rows)} shapes</text>',
           f'<text x="24" y="66" font-size="16" fill="{muted}">FlyDSL starting code vs the kernel production runs '
           'today, per timed shape</text>',
           f'<circle cx="31" cy="92" r="7" fill="{orange}" stroke="{ACCENTS[orange]}" stroke-width="1.5"/>'
           f'<text x="45" y="97" font-size="15" fill="{ink}">production uses another library</text>',
           f'<circle cx="330" cy="92" r="7" fill="{blue}" stroke="{ACCENTS[blue]}" stroke-width="1.5"/>'
           f'<text x="344" y="97" font-size="15" fill="{ink}">production uses an older FlyDSL copy or launch</text>']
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


OPPORTUNITY_COUNT = re.compile(r"(\[|runs on )\d+( shapes)")


def _opportunity_counts(text: str, count: int) -> str:
    """README prose that names the opportunities' count (`[N shapes](docs/OPPORTUNITIES.md)`, the figure's alt text
    `... runs on N shapes`) kept equal to the generated list."""
    return "\n".join(OPPORTUNITY_COUNT.sub(lambda m: f"{m.group(1)}{count}{m.group(2)}", line)
                     if "OPPORTUNITIES.md" in line or "opportunities.svg" in line else line
                     for line in text.split("\n"))


#: The README's task gallery: four real tasks as small multiples (rows = models, dots = timed shapes by bar group).
GALLERY = (("rmsnorm.bf16.prefill", "RMSNorm · bf16 · prefill"),
           ("gemm.fp8-b128.prefill", "GEMM · fp8 block-scaled · prefill"),
           ("indexer.fp8.prefill", "Sparse attention (DSA) indexer · fp8 · prefill"),
           ("mono.glm53-sgl-layer.decode", "Fused layer: GLM-5.3 decode · SGLang"))
LIGHT_FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Helvetica Neue',Helvetica,Arial,sans-serif"
MONO_FONT = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"


def _text(out: list[str], x: float, y: float, s, size: float = 15, weight: int = 400, colour: str = INK,
          anchor: str = "start", family: str | None = None) -> None:
    face = f' font-family="{family}"' if family else ""
    out.append(f'<text x="{x:.0f}" y="{y:.0f}" font-size="{size}" font-weight="{weight}" fill="{colour}" '
               f'text-anchor="{anchor}"{face}>{escape(str(s), quote=False)}</text>')


def _swarm(xs: list[float], gap: float = 12.0) -> list[float]:
    """Vertical offsets for dots at `xs` on one track so no two centres are closer than `gap` (a beeswarm)."""
    placed: list[tuple[float, float]] = []
    offsets = []
    for x in xs:
        for dy in (0.0, -gap, gap, -2 * gap, 2 * gap, -3 * gap, 3 * gap):
            if all((x - px) ** 2 + (dy - py) ** 2 >= gap * gap - 1e-6 for px, py in placed):
                break
        placed.append((x, dy))
        offsets.append(dy)
    return offsets


def tasks_svg(tasks: list[catalog.Task]) -> str:
    """Four real tasks as small multiples: per task, a row per model serving it, a dot per timed shape at its token
    count (or context length) on a log axis, coloured by bar group; a shape two models serve is a dot in each row."""
    by_id = {task.task_id: task for task in tasks}
    colour = {kind: (fill, stroke) for kind, _, fill, stroke in BAR_GROUPS}
    panels = []
    for task_id, title in GALLERY:
        task = by_id.get(task_id)
        if task is None:
            continue
        entries = _entries(task)
        xkey = "M" if "M" in task.params(task.timed_shapes[0]) else "N"
        counts: Counter = Counter()
        points: dict[str, list[tuple[int, str]]] = {}
        for shape in task.timed_shapes:
            kind = bar_group(entries.get(shape) or {})
            for model in sorted({p["model"] for p in task.provenance.get(shape) or [] if p.get("model")}):
                counts[model] += 1
                points.setdefault(model, []).append((int(task.params(shape)[xkey]), kind))
        models = sorted(points, key=lambda m: (-counts[m], m))
        panels.append((task, title, xkey, models, points))
    x_left, panel_w, gap = (20, 510), 470, 20
    width = 1000
    layouts = []
    for task, title, xkey, models, points in panels:
        values = [v for m in models for v, _ in points[m]]
        lo = 10 ** math.floor(math.log10(min(values)))
        hi = max(10 ** math.ceil(math.log10(max(values))), lo * 10)
        label_w = max(len(m) for m in models) * 8.2
        layouts.append((task, title, xkey, models, points, lo, hi, label_w))
    # track geometry and beeswarm offsets first, so every panel gets the height its busiest rows need
    plans = []
    for n, (task, title, xkey, models, points, lo, hi, label_w) in enumerate(layouts):
        x0 = x_left[n % 2]
        ax0, ax1 = x0 + 18 + label_w + 18, x0 + panel_w - 22

        def x(v: float, lo=lo, hi=hi, ax0=ax0, ax1=ax1) -> float:
            return ax0 + (ax1 - ax0) * (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))

        rows = []
        for model in models:
            dots = sorted((x(v), kind) for v, kind in points[model])
            offsets = _swarm([d[0] for d in dots])
            rows.append((model, dots, offsets, max(-min(offsets), 0), max(max(offsets), 0)))
        tracks = sum(max(30.0, up + down + 22) for _, _, _, up, down in rows)
        plans.append((task, title, xkey, lo, hi, x, ax0, ax1, rows, tracks))
    panel_h = max(130 + tracks for *_, tracks in plans)
    height = 20 + 2 * panel_h + gap + 50
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height:.0f}" font-family="{LIGHT_FONT}" '
           'role="img" aria-label="Four flybench tasks">', f'<rect width="{width}" height="{height:.0f}" fill="#fff"/>']
    for n, (task, title, xkey, lo, hi, x, ax0, ax1, rows, tracks) in enumerate(plans):
        x0, y0 = x_left[n % 2], 20 + (n // 2) * (panel_h + gap)
        out.append(f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h:.0f}" rx="14" fill="#f6f9fd"/>')
        _text(out, x0 + 18, y0 + 32, title, 17, 700)
        _text(out, x0 + 18, y0 + 54, f"{task.task_id} · {len(task.timed_shapes)} timed shapes", 14, 400, MUTED)
        y = y0 + 78
        for model, dots, offsets, up, down in rows:
            y += max(up + 11, 15)
            _text(out, x0 + 18, y + 5, model, 14.5, 500)
            out.append(f'<line x1="{ax0:.1f}" x2="{ax1:.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e9ee" stroke-width="2"/>')
            for (cx, kind), dy in zip(dots, offsets):
                fill, stroke = colour[kind]
                out.append(f'<circle cx="{cx:.1f}" cy="{y + dy:.1f}" r="5.5" fill="{fill}" stroke="{stroke}" '
                           'stroke-width="1.2"/>')
            y += max(30.0, up + down + 22) - max(up + 11, 15)
        axis_y = y0 + panel_h - 40
        tick = lo
        while tick <= hi * 1.0001:
            label = f"{tick / 1e6:g}M" if tick >= 1e6 else f"{tick / 1000:g}k" if tick >= 1000 else f"{tick:g}"
            out.append(f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{y0 + 70}" y2="{axis_y - 16:.1f}" '
                       'stroke="#e5e9ee"/>')
            _text(out, x(tick), axis_y, label, 14, 400, MUTED, "middle")
            tick *= 10
        _text(out, (ax0 + ax1) / 2, axis_y + 20, "tokens per call" if xkey == "M" else "context length (tokens)", 14,
              400, MUTED, "middle")
    legend_y = height - 24
    lx = 20
    for kind, label, fill, stroke in BAR_GROUPS:
        short = label.split(":")[0]
        out.append(f'<circle cx="{lx + 8}" cy="{legend_y - 5:.0f}" r="7" fill="{fill}" stroke="{stroke}" '
                   'stroke-width="1.2"/>')
        _text(out, lx + 22, legend_y, short, 15)
        lx += 22 + int(len(short) * 8.3) + 34
    out.append("</svg>")
    return "\n".join(out) + "\n"


#: The README's agent view: the task and the rows of its brief it shows.
AGENT_VIEW = ("moe-stage1.a8w4.decode", ("t1", "t3", "…", "t7"))


def agent_view_svg(tasks: list[catalog.Task]) -> str:
    """The agent's workspace (/job) beside an excerpt of one task's brief, its rows read from the task (dimensions,
    the bar's release-run time and what sets the bar)."""
    by_id = {task.task_id: task for task in tasks}
    width, height = 1000, 250
    ink, muted, line = INK, MUTED, "#e5e9ee"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
           f'aria-label="The agent workspace and an excerpt of its task brief" font-family="{LIGHT_FONT}">',
           f'<rect width="{width}" height="{height}" fill="#fff"/>']

    def t(x, y, s, size=15, w=400, c=ink, a="start", fam=None):
        ff = f' font-family="{fam}"' if fam else ""
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{c}" text-anchor="{a}"{ff}>'
                   f'{s}</text>')

    out.append(f'<rect x="20" y="20" width="470" height="{height - 40}" rx="16" fill="#f3f7fd"/>')
    t(40, 50, "/job", 17, 700, "#2f6fbd", fam=MONO_FONT)
    items = [("#2f6fbd", "TASK.md", "goal, rules, shapes, bar times"),
             ("#1f8a63", "SUMMARY.md", "where each shape is served"),
             ("#6b4fbf", "repo/", "FlyDSL source to edit"), ("#c0631e", "bench/", "inputs, fp64 reference, tolerance"),
             ("#2e7d32", "evaluate", "check, time, profile")]
    for i, (c, name, desc) in enumerate(items):
        y = 64 + i * 34
        out.append(f'<rect x="40" y="{y}" width="430" height="28" rx="7" fill="#ffffff"/>'
                   f'<rect x="40" y="{y}" width="6" height="28" rx="2" fill="{c}"/>')
        t(56, y + 19, name, 14.5, 700, c, fam=MONO_FONT)
        t(185, y + 19, desc, 14.5)
    task_id, shapes = AGENT_VIEW
    task = by_id.get(task_id) or tasks[0]
    x0 = 510
    out.append(f'<rect x="{x0}" y="20" width="470" height="{height - 40}" rx="16" fill="#f6f8fa"/>')
    t(x0 + 22, 50, "TASK.md (excerpt)", 15, 700, "#2f6fbd", fam=MONO_FONT)
    t(x0 + 22, 76, "MoE stage 1, fp8 × fp4, decode: beat the bar" if task.task_id == AGENT_VIEW[0]
      else escape(f"{task.title}, {task.scenario}: beat the bar"), 14.5, 600)
    cols = [("id", 0), ("M", 46), ("N", 92), ("K", 148), ("bar µs", 212), ("source", 290)]
    head = 108
    for name, dx in cols:
        t(x0 + 30 + dx, head, name, 14, 700, muted)
    refs = brief.reference_times(task)
    entries = _entries(task)
    rows = []
    for shape in shapes:
        if shape == "…" or shape not in task.timed_shapes:
            rows.append(("…", "", "", "", "", "", muted))
            continue
        params, entry = task.params(shape), entries.get(shape) or {}
        who = source(entry)
        label, colour = {"prod_flydsl": ("prod FlyDSL", "#2f6fbd"), "upstream_flydsl": ("upstream FlyDSL", "#6b4fbf"),
                         "starter_flydsl": ("starting code", "#6b4fbf")}.get(
            who, (LIBRARY_NAMES.get(who, who), "#c0631e"))
        rows.append((shape, str(params.get("M", "")), str(params.get("N", "")), str(params.get("K", "")),
                     brief._us((refs.get(shape) or {}).get("bar_us")), label, colour))
    for i, r in enumerate(rows):
        y = head + 26 + i * 24
        out.append(f'<line x1="{x0 + 24}" x2="{x0 + 452}" y1="{y - 17}" y2="{y - 17}" stroke="{line}"/>')
        for (name, dx), v in zip(cols, r[:6]):
            t(x0 + 30 + dx, y, v, 14, 600 if name == "source" else 400, r[6] if name == "source" else ink,
              fam=None if name == "source" else MONO_FONT)
    out.append("</svg>")
    return "\n".join(out)


def model_coverage_svg(tasks: list[catalog.Task]) -> str:
    """Per frontier model, the timed shapes its recipes contribute, by operator family (a shape several models share
    counts for each)."""
    n = numbers(tasks)
    fam_tasks: Counter = Counter()
    fam_totals: Counter = Counter()
    for task in tasks:
        fam_tasks[task.family] += 1
        fam_totals[task.family] += len(task.timed_shapes)
    families = sorted(fam_totals, key=lambda name: (-fam_totals[name], name))
    fam_colour = {fam: FAMILY_COLOURS[i % len(FAMILY_COLOURS)] for i, fam in enumerate(families)}
    rows = []
    for model in n["models"]:
        counts: Counter = Counter()
        touched = 0
        for task in tasks:
            hit = sum(1 for shape in task.timed_shapes
                      if any(p.get("model") == model for p in task.provenance.get(shape) or []))
            if hit:
                touched += 1
                counts[task.family] += hit
        rows.append((model, f"{touched} {'task' if touched == 1 else 'tasks'}", counts))
    rows.sort(key=lambda item: (-sum(item[2].values()), item[0]))
    legend, below = _legend([(fam_colour[f], FAMILY_LABELS.get(f, f)) for f in families], top=100,
                            columns=len(families))
    names = {f: FAMILY_LABELS.get(f, f) for f in families}
    bars, height = _stacked(rows, families, fam_colour, names, top=below + 22, left=232,
                            what="timed shapes from the model's recipes")
    return _canvas(FIG_W, height, legend + bars, "Timed shapes per frontier model, by operator family",
                   title="Timed shapes per model", subtitle=f"{len(rows)} frontier open models on "
                   f"{', '.join(n['engines'])}; a shape several models share counts for each")


# ---- writing and checking -------------------------------------------------------------------------------------------

def outputs(root: Path) -> dict[str, str]:
    """Every generated file's path (relative to `root`) and text."""
    tasks = catalog.load_all(root / "tasks")
    out = {"docs/CATALOG.md": catalog_md(tasks), "docs/OPPORTUNITIES.md": opportunities_md(tasks),
           "docs/figures/overview.svg": overview_svg(tasks),
           "docs/figures/task_map.svg": task_map_svg(tasks),
           "docs/figures/bar_sources.svg": bar_sources_svg(tasks),
           "docs/figures/opportunities.svg": opportunities_svg(tasks),
           "docs/figures/model_coverage.svg": model_coverage_svg(tasks),
           "docs/figures/tasks.svg": tasks_svg(tasks),
           "docs/figures/agent_view.svg": agent_view_svg(tasks)}
    validation = validation_md(root)
    if validation:
        out["docs/VALIDATION.md"] = validation
    blocks = {"numbers": readme_numbers(tasks), "card": card_numbers(tasks, root)}
    for name in ("README.md", "BENCHMARK_CARD.md"):
        path = root / name
        if path.is_file():
            text = path.read_text()
            if name == "README.md":
                text = _opportunity_counts(text, len(opportunities(tasks)))
            out[name] = BLOCK.sub(lambda m: m.group(1) + blocks.get(m.group("name"), m.group("body")) + m.group(4),
                                  text)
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
