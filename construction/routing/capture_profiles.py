"""Served routing profiles from a serving-shape capture's `moe_load`, without a recorder run.

usage: python3 capture_profiles.py profile CAPTURE.json OUT.json --model NAME --experts E --topk K
           [--shared-fused] [--phases target:EXTEND,...] [--configuration KEY]
       python3 capture_profiles.py table OUT.json NAME=PROFILE.json[:BORROWED_FROM] ...
       python3 capture_profiles.py subset FULL.json TASK.json OUT.json

`profile` writes one capture's profiles in the entry format of `served-routing.json` (`profiles.py`): per
token bucket of the prefill phase, the mean expert-row count of one MoE call by expert rank, busiest first, over the
mean expert's (tokens x top-k / experts). `table` gathers profiles into a task's `served-routing.json` (`models`, one
per name: a configuration key, the shape's `routing` naming `<name>/prefill/<index>`; a name borrowing a profile an
earlier name holds is `same_as` that name).

What a capture holds (`shapecap_core.py` `_moe_load_ids`): per eager MoE call signature (tokens
T, top-k, experts on the rank) and site, the calls C, the mean count of experts with a token, the largest expert's
tokens and a histogram over (call, expert) pairs of the expert's tokens in power-of-two bins (bin B holds the counts
B/2 < c <= B). Decode and verify steps run in CUDA graphs, which the capture does not see into (see the capture
README, "What these files do not show"): every profile here is a prefill (extend) profile, and `decode` stays empty.

Method, per call signature of the named phases: with --shared-fused, the fused shared expert (one expert per call
with all T tokens) is C pairs out of bin nextpow2(T); the pairs of experts no token chose are C x E less the pairs
counted; the rank-r value is the pooled distribution's quantile r + 1/2 experts from the top of a call (each call
holds E pairs), a bin's pairs spread evenly over its counts B/2 + 1 .. B; the profile is then scaled to T x K rows
(the routed rows of a call) and divided by the mean. A bucket's profile is the calls-weighted mean of its signatures'
profiles, its active_mean the calls-weighted mean count of routed experts with a token.

Limits: the bins quantize a load to a factor of two (within a bin the spread is assumed even); the rank profile comes
from (call, expert) pairs pooled over a signature's calls and layers, so it equals the mean sorted per-call profile
when the calls' loads are exchangeable, and a skew that differs from call to call averages in (profiles.py sorts each
pass before averaging); calls of one signature from different traffic phases pool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

#: Prefill token buckets (profiles.py), widened to the 32,768-token chunks of the captures.
PREFILL = [(1, 256), (257, 1024), (1025, 4096), (4097, 8192), (8193, 16384), (16385, 131072)]
METHOD = ("capture moe_load (no recorder run): per call signature the (call, expert) token histogram's quantiles by "
          "rank, power-of-two bins spread evenly, the fused shared expert taken out, scaled to tokens x top-k and "
          "divided by the mean; buckets weight signatures by calls (capture_profiles.py)")


def _pow2(value: int) -> int:
    return 1 << (int(value) - 1).bit_length()


def signature_profile(item: dict, experts: int, topk: int, shared: bool) -> tuple[list[float], float] | None:
    """(profile over the mean, routed experts with a token per call) of one moe_load signature, or None."""
    tokens, calls = int(item["tokens"]), int(item["calls"])
    hist = {int(key): int(value) for key, value in item["tokens_per_expert_hist"].items()}
    active = float(item["mean_active_experts"])
    if shared:
        top = _pow2(tokens)
        if hist.get(top, 0) < calls:
            raise ValueError(f"T={tokens}: bin {top} holds {hist.get(top, 0)} pairs, fewer than its {calls} calls' "
                             "shared expert")
        hist[top] -= calls
        active -= 1
    pairs = calls * experts
    counted = sum(hist.values())
    if counted > pairs:
        raise ValueError(f"T={tokens}: {counted} counted pairs exceed {calls} calls x {experts} experts")
    # the pooled counts from the top, as (count, pairs) runs: each bin's pairs spread evenly over its counts
    runs = []
    for top in sorted(hist, reverse=True):
        n = hist[top]
        if not n:
            continue
        low = top // 2 + 1 if top > 1 else 1
        width = top - low + 1
        for step in range(width):  # count top - step holds n / width pairs
            runs.append((float(top - step), n / width))
    profile, position, index, used = [], 0.0, 0, 0.0
    for rank in range(experts):
        target = (rank + 0.5) * calls  # the pair r + 1/2 experts from the top of every call
        while index < len(runs) and used + runs[index][1] < target:
            used += runs[index][1]
            index += 1
        profile.append(runs[index][0] if index < len(runs) else 0.0)
    total = sum(profile)
    if total <= 0:
        return None
    rows = tokens * topk
    mean = rows / experts
    scaled = [value * rows / total / mean for value in profile]
    while scaled and scaled[-1] == 0.0:
        scaled.pop()
    return scaled, active


def profile(capture: Path, model: str, experts: int, topk: int, shared: bool, phases: list[str],
            configuration: str | None) -> dict:
    doc = json.loads(capture.read_text())
    entries, skipped = [], 0
    for low, high in PREFILL:
        acc: list[float] = []
        calls = active = 0.0
        tokens = []
        for item in doc.get("moe_load") or []:
            if item.get("phase") not in phases or not low <= int(item["tokens"]) <= high:
                continue
            if int(item["topk"]) != topk + shared or int(item["experts"]) < experts + shared:
                skipped += 1  # another layer's signature (a draft's, a narrower expert table)
                continue
            found = signature_profile(item, experts, topk, shared)
            if found is None:
                continue
            values, routed_active = found
            weight = float(item["calls"])
            if len(acc) < len(values):
                acc += [0.0] * (len(values) - len(acc))
            for rank, value in enumerate(values):
                acc[rank] += weight * value
            calls += weight
            active += weight * routed_active
            tokens.append((int(item["tokens"]), weight))
        if not calls:
            continue
        values = [round(value / calls, 3) for value in acc]
        while values and values[-1] == 0.0:
            values.pop()
        tokens.sort()
        half, run, median = calls / 2, 0.0, tokens[-1][0]
        for count, weight in tokens:
            run += weight
            if run >= half:
                median = count
                break
        entries.append({"tokens": [low, high], "median_tokens": median, "passes": int(calls),
                        "signatures": len(tokens), "active_mean": round(active / calls, 3),
                        "max_over_mean": values[0] if values else 0.0, "profile": values})
    return {"schema": "shapecap.capture-routing/1", "model": model, **({"configuration": configuration} if configuration
                                                                  else {}),
            "source": {"file": capture.name, "sha256": hashlib.sha256(capture.read_bytes()).hexdigest(),
                       "image": (doc.get("image") or {}).get("ref") if isinstance(doc.get("image"), dict) else None,
                       "phases": phases, "shared_fused": shared, "signatures_skipped": skipped},
            "method": METHOD, "experts": experts, "topk": topk, "prefill": entries, "decode": [],
            "decode_note": "decode and verify steps run in CUDA graphs, whose MoE load the capture does not record"}


def table(out: Path, items: list[str]) -> None:
    """A record's served-routing.json; a name whose profile file an earlier name holds is `same_as` it."""
    models, first = {}, {}
    for item in items:
        name, _, rest = item.partition("=")
        path, _, borrowed = rest.partition(":")
        if path in first:
            models[name] = {"same_as": first[path], **({"borrowed_from": borrowed} if borrowed else {})}
            continue
        first[path] = name
        doc = json.loads(Path(path).read_text())
        models[name] = {"experts": doc["experts"], "topk": doc["topk"], "prefill": doc["prefill"],
                        "decode": doc["decode"], "source": {**doc["source"], "profile": Path(path).name,
                                                            "model": doc["model"]},
                        **({"borrowed_from": borrowed} if borrowed else {})}
    out.write_text(json.dumps({"schema": "shapecap.served-routing/1",
                               "source": "profiles/*.capture.json (tools/capture_profiles.py "
                                         "on the serving-shape captures' moe_load): prefill profiles only",
                               "method": METHOD, "models": models}, separators=(",", ":")) + "\n")


def subset(full: Path, task: Path, out: Path) -> None:
    """A record's served-routing.json for its task layer: the models its timed shapes name (`routing`) and
    the ones they are `same_as`, out of the full table."""
    doc = json.loads(full.read_text())
    routing = json.loads(task.read_text())["suites"]["flybench"]["shapes"].get("routing") or {}
    names = {spec.split("/")[0] for spec in routing.values()}
    names |= {doc["models"][name]["same_as"] for name in names if "same_as" in doc["models"][name]}
    out.write_text(json.dumps({**doc, "source": doc["source"] + f"; the models {task.parent.name}'s timed shapes name",
                               "models": {name: doc["models"][name] for name in sorted(names)}},
                              separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("profile")
    one.add_argument("capture", type=Path)
    one.add_argument("out", type=Path)
    one.add_argument("--model", required=True)
    one.add_argument("--configuration")
    one.add_argument("--experts", type=int, required=True, help="routed experts (the model's, not the rank's)")
    one.add_argument("--topk", type=int, required=True, help="routed experts per token")
    one.add_argument("--shared-fused", action="store_true", help="the capture's top-k holds a fused shared expert")
    one.add_argument("--phases", default="target:EXTEND")
    many = commands.add_parser("table")
    many.add_argument("out", type=Path)
    many.add_argument("items", nargs="+")
    part = commands.add_parser("subset")
    part.add_argument("full", type=Path)
    part.add_argument("task", type=Path, help="the record's task.json")
    part.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "profile":
        doc = profile(args.capture, args.model, args.experts, args.topk, args.shared_fused, args.phases.split(","),
                      args.configuration)
        args.out.write_text(json.dumps(doc, indent=1) + "\n")
        print(json.dumps({entry["tokens"][0]: (entry["passes"], entry["active_mean"], entry["max_over_mean"],
                                               len(entry["profile"])) for entry in doc["prefill"]}))
    elif args.command == "subset":
        subset(args.full, args.task, args.out)
    else:
        table(args.out, args.items)


if __name__ == "__main__":
    main()
