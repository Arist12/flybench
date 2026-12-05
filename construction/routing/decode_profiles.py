"""Served decode routing profiles from a serving-shape capture's prefill `moe_load`, without a recorder run.

usage: python3 decode_profiles.py validate OUT.json
       python3 decode_profiles.py decode CAPTURE.json PROFILE.json OUT.json --rows-per-request T --experts E --topk K
           [--shared-fused] [--requests 1-64] [--name NAME]
       python3 decode_profiles.py table OUT.json PROFILE.json ... [--made-by SCRIPT] [--prefill NAME=PROFILE.json]
       python3 decode_profiles.py subset TASK.json OUT.json TABLE.json ...

The captures see no decode MoE load: decode and verify steps run in CUDA graphs (capture_profiles.py). `decode` fills
a capture profile's (capture_profiles.py `profile`) `decode` list with one entry per request count R, in the entry
format of `served-routing.json` (`requests`, `tokens`, `active_mean`, `max_over_mean`, `profile`: the mean
sorted expert-row count of one step by expert rank, busiest first, over the mean expert's), so a decode shape of R
requests of T rows routes as `<name>/decode/<R>`. `table` gathers such profiles, one model per name, into a
served-routing.json (a configuration's profile is named by its capture and rows per request);
`subset` writes a task's served-routing.json: the models its timed shapes name, from the tables
given (the first that holds a name), with the entries they name and no other. `validate` runs the same method on
two validation models (Kimi-K3.1-Pro, Qwen3.6-35B-A3B: a capture of the reference configuration and a recorder run
of the same traffic) and compares it with their measured decode steps; it also fits SIGMA, the one parameter the
captures cannot give.

Method (rarefaction of the captured extends): a decode step of R requests x T rows is R independent requests, each T
tokens of one captured extend call. Per request: an extend call of the phases named (prefill EXTEND, at most
MAX_TOKENS tokens: the calls nearest a decode step's size) is drawn in proportion to its signature's calls; the call
is the signature's typical call (the pooled (call, expert) quantiles by rank, capture_profiles.py's rule, as integer
loads summing to tokens x top-k, the fused shared expert out), its loads given to distinct tokens; the request's
T tokens are T of the call's tokens drawn without replacement, so each expert's rows in them follow the
hypergeometric law of its load in the call. The requests of a step then share the layer's experts by popularity:
per step a log-normal popularity of spread SIGMA over the experts, and per request its experts' ranks (busiest
first) laid onto expert ids in the order of popularity plus Gumbel noise, so the requests' busiest experts tend to be
the same ones, as measured on the validation models (Kimi's 2-4 request steps share their hot experts). A capture holds no evidence of
SIGMA; `validate` fits it on Kimi and Qwen and the profiles here use that value (borrowed). The profile is the mean
over STEPS simulated steps of the sorted per-expert rows.

Limits: tokens of one extend call are taken as exchangeable, so a request's draft tokens, consecutive in the text and
proposed from one state, are treated as no more alike than any tokens of a 64-256-token call (on Kimi and Qwen the
one-request steps then come out 6-13 % more spread than measured: towards uniform); an extend call is taken as one
request; the bins of the capture's histogram quantize a load to a factor of two; SIGMA is borrowed from two other
models; draft layers (a speculative model's own MoE) have no capture and are not described here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_profiles  # noqa: E402  the shared tool: the extend profiles and its quantile rule

def _np():
    """numpy, which only the simulation needs (`table` and `subset` run without it)."""
    import numpy

    return numpy


ROOT = Path(__file__).resolve().parent.parent
SERVING = ROOT.parent
#: The calls a decode step is drawn from: extends of at most this many tokens.
MAX_TOKENS = 256
#: Simulated steps per request count (at least MIN_STEPS, about TARGET_REQUESTS requests in all).
STEPS, MIN_STEPS, TARGET_REQUESTS = 4000, 1000, 32000
SEED = 20261121
#: SIGMA's grid in `validate`.
SIGMAS = [round(0.25 * i, 2) for i in range(13)]
#: The validation's models: their production capture, its experts and top-k, the fused shared expert, rows per
#: request of a decode step, and the measured decode (profiles/*.profiles.json exact-token entries, and the
#: routing JSON's per-step decode buckets whose median holds more requests).
VALIDATION = {
    "Kimi-K3.1-Pro": {"capture": "Kimi-K3.1-Pro.json", "experts": 896, "topk": 16, "shared": False, "rows": 6,
                      "profiles": "profiles/Kimi-K3.1-Pro.profiles.json",
                      "routing": "Kimi-K3.1-Pro.sglang.tp8.routing.json"},
    "Qwen3.6-35B-A3B": {"capture": "Qwen3.6-35B-A3B.sglang.json", "experts": 256, "topk": 8, "shared": True,
                        "rows": 4, "profiles": "profiles/Qwen3.6-35B-A3B.profiles.json",
                        "routing": "Qwen3.6-35B-A3B.sglang.tp1.routing.json"},
}
VALIDATION_FILE = ROOT / "profiles" / "capture-decode.validation.json"
METHOD = ("capture moe_load (no recorder run), decode by rarefaction: a step of R requests x T rows draws per request "
          "T tokens without replacement from a captured extend call of at most 256 tokens (the signature's typical "
          "call by capture_profiles.py's quantile rule, chosen by calls), the requests' experts laid onto expert ids "
          "by a shared log-normal popularity of spread sigma (fitted on Kimi-K3.1-Pro and Qwen3.6-35B-A3B, whose "
          "recorder runs measured decode: tools/decode_profiles.py validate); mean sorted rows over the mean, over "
          "simulated steps (decode_profiles.py)")


def signatures(doc: dict, experts: int, topk: int, shared: bool, phases: list[str], max_tokens: int) -> list[dict]:
    """The extend calls a decode request is drawn from: per moe_load signature of the phases with at most
    `max_tokens` tokens, its tokens, calls and typical call's integer loads by rank (the shared expert out)."""
    out = []
    for item in doc.get("moe_load") or []:
        if item.get("phase") not in phases or int(item["tokens"]) > max_tokens:
            continue
        if int(item["topk"]) != topk + shared or int(item["experts"]) < experts + shared:
            continue
        tokens, calls = int(item["tokens"]), int(item["calls"])
        if tokens * topk < 1 or calls < 1:
            continue
        hist = {int(key): int(value) for key, value in item["tokens_per_expert_hist"].items()}
        if shared:
            top = capture_profiles._pow2(tokens)
            if hist.get(top, 0) < calls:
                raise ValueError(f"T={tokens}: bin {top} holds fewer pairs than its {calls} calls' shared expert")
            hist[top] -= calls
        out.append({"tokens": tokens, "calls": calls, "loads": typical_loads(hist, tokens, calls, experts, topk)})
    if not out:
        raise ValueError("no extend signature of at most %d tokens" % max_tokens)
    return out


def typical_loads(hist: dict, tokens: int, calls: int, experts: int, topk: int) -> np.ndarray:
    """A typical call's integer loads by rank: the pooled quantile r + 1/2 of the (call, expert) pairs from the top
    (each bin's pairs spread evenly over its counts B/2 + 1 .. B, as capture_profiles.signature_profile), capped at
    the call's tokens and rounded systematically to tokens x topk."""
    np = _np()
    runs = []
    for top in sorted(hist, reverse=True):
        n = hist[top]
        if not n:
            continue
        low = top // 2 + 1 if top > 1 else 1
        width = top - low + 1
        for step in range(width):
            runs.append((float(min(top - step, tokens)), n / width))
    values, used, index = [], 0.0, 0
    for rank in range(experts):
        target = (rank + 0.5) * calls
        while index < len(runs) and used + runs[index][1] < target:
            used += runs[index][1]
            index += 1
        values.append(runs[index][0] if index < len(runs) else 0.0)
    expected = np.array(values, dtype=np.float64)
    expected *= tokens * topk / expected.sum()
    for _ in range(experts):  # a token takes an expert once: move the excess over `tokens` down the ranks
        over = expected > tokens
        if not over.any():
            break
        excess = float((expected[over] - tokens).sum())
        expected[over] = tokens
        room = (expected < tokens) & (expected > 0)
        expected[room] += excess * expected[room] / expected[room].sum()
    cumulative = np.floor(np.cumsum(expected) + 0.5).astype(np.int64)
    cumulative[-1] = tokens * topk
    loads = np.diff(np.concatenate([[0], cumulative]))
    for rank in range(experts):  # rounding only
        while loads[rank] > tokens:
            loads[rank] -= 1
            loads[int(np.nonzero(loads < tokens)[0][0])] += 1
    return loads


def _token_table(loads: np.ndarray, tokens: int, topk: int) -> np.ndarray:
    """[tokens, topk] expert ranks: each rank's rows on distinct tokens (rank-major fill of the top-k slots)."""
    np = _np()
    owner = np.repeat(np.arange(loads.size), loads)
    return owner.reshape(topk, tokens).T.copy()


def simulate(sigs: list[dict], experts: int, topk: int, requests: int, rows: int, sigma: float, steps: int,
             rng: np.random.Generator) -> np.ndarray:
    """[steps, experts] rows per expert of `steps` decode steps of `requests` requests x `rows` tokens."""
    np = _np()
    calls = np.array([sig["calls"] for sig in sigs], dtype=np.float64)
    tables = [_token_table(sig["loads"], sig["tokens"], topk) for sig in sigs]
    counts = np.zeros((steps, experts), dtype=np.int64)
    chunk = max(1, 20000 // max(requests, 1))
    for start in range(0, steps, chunk):
        n = min(chunk, steps - start)
        popularity = rng.normal(0.0, sigma, (n, 1, experts)) if sigma > 0 else np.zeros((n, 1, experts))
        keys = popularity + rng.gumbel(size=(n, requests, experts))
        identity = np.argsort(-keys, axis=2)  # [n, R, E]: rank -> expert id
        which = rng.choice(len(sigs), size=(n, requests), p=calls / calls.sum())
        ranks = np.empty((n, requests, rows * topk), dtype=np.int64)
        for j, sig in enumerate(sigs):
            at = np.nonzero(which == j)
            if not at[0].size:
                continue
            if sig["tokens"] < rows:
                raise ValueError(f"a {sig['tokens']}-token call cannot give {rows} rows")
            pick = np.argsort(rng.random((at[0].size, sig["tokens"])), axis=1)[:, :rows]
            ranks[at] = tables[j][pick].reshape(at[0].size, rows * topk)
        ids = np.take_along_axis(identity, ranks, axis=2).reshape(n, -1)
        for i in range(n):
            counts[start + i] = np.bincount(ids[i], minlength=experts)
    return counts


def entry(counts: np.ndarray, requests: int, rows: int, topk: int, experts: int) -> dict:
    """The decode entry of the simulated steps."""
    np = _np()
    mean = requests * rows * topk / experts
    ordered = -np.sort(-counts, axis=1)
    profile = ordered.mean(axis=0) / mean
    profile *= experts / profile.sum()
    values = [float(f"{value:.4g}") for value in profile]
    while values and values[-1] == 0.0:
        values.pop()
    return {"tokens": [requests * rows, requests * rows], "median_tokens": requests * rows, "requests": requests,
            "steps": int(counts.shape[0]), "active_mean": round(float((counts > 0).sum(axis=1).mean()), 3),
            "max_over_mean": round(float(ordered[:, 0].mean() / mean), 4), "profile": values}


def steps_for(requests: int) -> int:
    return max(MIN_STEPS, min(STEPS, TARGET_REQUESTS // max(requests, 1)))


def uniform_active(experts: int, topk: int, tokens: int) -> float:
    """flybench's uniform routing(): the mean count of experts with a token, tokens x top-k distinct per token."""
    return experts * (1.0 - (1.0 - topk / experts) ** tokens)


def _requests(text: str) -> list[int]:
    out = set()
    for part in text.split(","):
        low, _, high = part.partition("-")
        out.update(range(int(low), int(high or low) + 1))
    return sorted(out)


def measured(spec: dict) -> list[dict]:
    """The measured decode of a validation model: exact-token entries, then the per-step buckets whose median
    holds more requests than the largest exact entry (requests: the median over the rows a request)."""
    doc = json.loads((ROOT / spec["profiles"]).read_text())
    out = [{"requests": entry["tokens"][0] // spec["rows"], "tokens": entry["tokens"][0], "steps": entry["passes"],
            "active_mean": entry["active_mean"], "max_over_mean": entry["max_over_mean_mean"],
            "source": spec["profiles"]} for entry in doc["phases"]["decode"]]
    largest = max(item["requests"] for item in out)
    routing = json.loads((ROOT / spec["routing"]).read_text())
    for bucket in routing["modes"]["decode"]["per_step"]["by_tokens"]:
        requests = round(bucket["median_tokens"] / spec["rows"])
        if requests > largest:
            out.append({"requests": requests, "tokens": bucket["median_tokens"], "steps": bucket["passes"],
                        "active_mean": round(bucket["real"]["active_frac"] * routing["experts"], 3),
                        "max_over_mean": bucket["real"]["max_over_mean"],
                        "source": f"{spec['routing']} decode bucket {bucket['tokens']}"})
    return out


def validate(out: Path) -> dict:
    np = _np()
    rng = np.random.default_rng(SEED)
    models, error = {}, {sigma: 0.0 for sigma in SIGMAS}
    for name, spec in VALIDATION.items():
        doc = json.loads((SERVING / spec["capture"]).read_text())
        sigs = signatures(doc, spec["experts"], spec["topk"], spec["shared"], ["target:EXTEND"], MAX_TOKENS)
        truth = measured(spec)
        rows = []
        for item in truth:
            row = dict(item, predicted={}, uniform_active=round(uniform_active(spec["experts"], spec["topk"],
                                                                                 item["requests"] * spec["rows"]), 3))
            for sigma in SIGMAS:
                counts = simulate(sigs, spec["experts"], spec["topk"], item["requests"], spec["rows"], sigma,
                                  min(1500, steps_for(item["requests"])), rng)
                got = entry(counts, item["requests"], spec["rows"], spec["topk"], spec["experts"])
                row["predicted"][str(sigma)] = {"active_mean": got["active_mean"],
                                                "max_over_mean": got["max_over_mean"]}
                if item["requests"] > 1:
                    error[sigma] += math.log(got["active_mean"] / item["active_mean"]) ** 2
            rows.append(row)
        models[name] = {"capture": spec["capture"], "experts": spec["experts"], "topk": spec["topk"],
                        "rows_per_request": spec["rows"], "signatures": len(sigs),
                        "signature_tokens": sorted({sig["tokens"] for sig in sigs}), "decode": rows}
    best = min(SIGMAS, key=lambda sigma: (error[sigma], sigma))
    doc = {"schema": "shapecap.capture-decode-validation/1", "method": METHOD, "max_tokens": MAX_TOKENS, "seed": SEED,
           "sigma": best, "fit": "sigma minimizes the sum over both models' measured steps of 2 or more requests of "
                                 "log(predicted / measured active experts)^2",
           "sum_sq_log_error": {str(sigma): round(value, 5) for sigma, value in error.items()}, "models": models}
    out.write_text(json.dumps(doc, indent=1) + "\n")
    for name, model in models.items():
        for row in model["decode"]:
            got = row["predicted"][str(best)]
            print(f"{name} R={row['requests']}: active {got['active_mean']:.1f} vs {row['active_mean']:.1f} measured "
                  f"({got['active_mean'] / row['active_mean'] - 1:+.1%}; uniform {row['uniform_active']:.1f}), "
                  f"max/mean {got['max_over_mean']:.1f} vs {row['max_over_mean']:.1f}")
    print(f"sigma {best}")
    return doc


def decode(capture: Path, profile: Path, out: Path, *, rows: int, experts: int, topk: int, shared: bool,
           requests: list[int], phases: list[str], name: str | None) -> dict:
    np = _np()
    check = json.loads(VALIDATION_FILE.read_text())
    sigma = float(check["sigma"])
    doc = json.loads(capture.read_text())
    sigs = signatures(doc, experts, topk, shared, phases, MAX_TOKENS)
    base = json.loads(profile.read_text())
    if (base["experts"], base["topk"]) != (experts, topk):
        raise ValueError(f"{profile} is {base['experts']} experts top-{base['topk']}")
    if base["source"]["sha256"] != hashlib.sha256(capture.read_bytes()).hexdigest():
        raise ValueError(f"{profile} was not made from {capture}")
    rng = np.random.default_rng(SEED + rows)
    entries = []
    for count in requests:
        counts = simulate(sigs, experts, topk, count, rows, sigma, steps_for(count), rng)
        item = entry(counts, count, rows, topk, experts)
        item["uniform_active"] = round(uniform_active(experts, topk, count * rows), 3)
        entries.append(item)
    base.pop("decode_note", None)
    result = {**base, **({"name": name} if name else {}), "rows_per_request": rows, "decode": entries,
              "decode_method": {"method": METHOD, "sigma": sigma, "sigma_basis": f"borrowed: fitted on "
                                f"{' and '.join(VALIDATION)} ({VALIDATION_FILE.name})", "max_tokens": MAX_TOKENS,
                                "phases": phases, "seed": SEED + rows,
                                "signatures": len(sigs), "signature_tokens": sorted({sig["tokens"] for sig in sigs})}}
    out.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(json.dumps({item["requests"]: (item["active_mean"], item["uniform_active"], item["max_over_mean"])
                      for item in entries}))
    return result


def table(out: Path, paths: list[Path], made_by: str = "tools/decode_profiles.py",
          prefill: list[str] | None = None) -> None:
    """A served-routing.json of capture profiles: per capture its prefill entries as `<name less .w<rows>>` (they do
    not depend on the rows a request), per profile its decode entries as `<name>`; `made_by` is the script that ran
    the fits (DeepSeek-V4.x's, or GLM's and Qwen3.8's). `prefill` (`NAME=PROFILE.json`) adds a capture whose extends
    give no decode fit (none of at most MAX_TOKENS tokens) with its prefill entries only."""
    models = {}
    for item in prefill or []:
        name, _, path = item.partition("=")
        doc = json.loads(Path(path).read_text())
        if name in models or doc.get("decode"):
            raise ValueError(f"{path}: the name {name} is taken or the profile holds decode entries")
        models[name] = {"experts": doc["experts"], "topk": doc["topk"], "prefill": doc["prefill"], "decode": [],
                        "source": {**doc["source"], "model": doc["model"], "made_by": made_by}}
    for path in paths:
        doc = json.loads(path.read_text())
        name, rows = doc["name"], doc["rows_per_request"]
        if not name.endswith(f".w{rows}") or name in models:
            raise ValueError(f"{path}: the name {name} is taken or does not end in .w{rows}")
        source = {**doc["source"], "model": doc["model"], "made_by": made_by}
        capture = name[: -len(f".w{rows}")]
        held = models.setdefault(capture, {"experts": doc["experts"], "topk": doc["topk"], "prefill": doc["prefill"],
                                           "decode": [], "source": source})
        if held["prefill"] != doc["prefill"] or held["source"]["sha256"] != source["sha256"]:
            raise ValueError(f"{path}: another prefill profile of {capture}")
        models[name] = {"experts": doc["experts"], "topk": doc["topk"], "rows_per_request": rows, "prefill": [],
                        "decode": doc["decode"], "source": source, "decode_method": doc["decode_method"]}
    out.write_text(json.dumps({"schema": "shapecap.served-routing/1",
                               "source": f"routing/{made_by}: prefill by "
                                         "tools/capture_profiles.py, decode by tools/decode_profiles.py, on the "
                                         "serving-shape captures' moe_load",
                               "method": {"prefill": capture_profiles.METHOD, "decode": METHOD},
                               "models": models}, separators=(",", ":")) + "\n")


def subset(task: Path | list[Path], out: Path, tables: list[Path]) -> None:
    """A task's served-routing.json: the models its timed shapes name (`shapes.routing`), each from
    the first table that holds it, with only the entries named (a decode entry by its requests, a prefill entry by
    its index). Several task files: the tasks that share the kernel's folder (the phase tasks), whose file is
    the union of what each names."""
    tasks = [task] if isinstance(task, Path) else list(task)
    loaded = [json.loads(path.read_text()) for path in tables]
    named: dict[str, set] = {}
    for path in tasks:
        routing = json.loads(path.read_text())["suites"]["flybench"]["shapes"].get("routing") or {}
        for spec in routing.values():
            name, phase, *rest = spec.split("/")
            named.setdefault(name, set()).add((phase, rest[0] if rest else None))
    models, sources = {}, []
    for name, wanted in sorted(named.items()):
        holder = next((item for item in loaded if name in item["models"]), None)
        if holder is None:
            raise ValueError(f"no table holds {name}")
        model = dict(holder["models"][name])  # the entries named only, as the table holds them
        model["prefill"] = [entry for index, entry in enumerate(model["prefill"])
                            if ("prefill", str(index)) in wanted or ("prefill", None) in wanted]
        model["decode"] = [entry for entry in model["decode"] if ("decode", str(entry["requests"])) in wanted]
        models[name] = model
        if holder["source"] not in sources:
            sources.append(holder["source"])
    records = " and ".join(f"{path.parent.name}'s" for path in tasks)
    out.write_text(json.dumps({"schema": "shapecap.served-routing/1", "source": "; ".join(sources) +
                               f"; the models and entries {records} timed shapes name",
                               "models": models}, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate")
    check.add_argument("out", type=Path)
    one = commands.add_parser("decode")
    one.add_argument("capture", type=Path)
    one.add_argument("profile", type=Path, help="capture_profiles.py `profile`'s output for the capture")
    one.add_argument("out", type=Path)
    one.add_argument("--rows-per-request", type=int, required=True)
    one.add_argument("--experts", type=int, required=True)
    one.add_argument("--topk", type=int, required=True)
    one.add_argument("--shared-fused", action="store_true")
    one.add_argument("--requests", default="1-64")
    one.add_argument("--phases", default="target:EXTEND")
    one.add_argument("--name", required=True)
    many = commands.add_parser("table")
    many.add_argument("out", type=Path)
    many.add_argument("profiles", type=Path, nargs="+")
    many.add_argument("--made-by", default="tools/decode_profiles.py", help="the script that ran the fits")
    many.add_argument("--prefill", action="append", default=[], metavar="NAME=PROFILE.json",
                      help="a capture with prefill profiles only (no extend small enough for the decode fit)")
    part = commands.add_parser("subset")
    part.add_argument("task", type=Path, help="the task's task.json")
    part.add_argument("out", type=Path)
    part.add_argument("tables", type=Path, nargs="+")
    part.add_argument("--also", type=Path, action="append", default=[],
                      help="another task's task.json whose task layer is the same folder (a phase task)")
    args = parser.parse_args()
    if args.command == "validate":
        validate(args.out)
    elif args.command == "table":
        table(args.out, args.profiles, args.made_by, args.prefill)
    elif args.command == "subset":
        subset([args.task, *args.also], args.out, args.tables)
    else:
        decode(args.capture, args.profile, args.out, rows=args.rows_per_request, experts=args.experts,
               topk=args.topk, shared=args.shared_fused, requests=_requests(args.requests),
               phases=args.phases.split(","), name=args.name)


if __name__ == "__main__":
    main()
