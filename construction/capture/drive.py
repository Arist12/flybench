#!/usr/bin/env python3
"""Traffic for a shape capture: phases of requests at fixed concurrency.

Each phase writes its label to <out>/epoch first, so the shim files every record
under the phase it happened in, and touches <out>/flush when it ends. Prompts are
cut from local text (Python sources by default) so speculative drafts see
natural tokens. Session phases replay multi-turn conversations: every turn sends
the previous prompt plus the previous answer plus new text, the way an agent
loop grows a prefix the radix cache holds.

With --tokenizer, prompts are token ids cut from the tokenized corpus and every
turn sends exactly the previous prompt ids, the previous output ids and the new
ids, so a prefix cache matches the whole previous turn (hybrid linear-attention
models keep their recurrent state only at cached boundaries). Agent phases
(`kind: agent`) replay recorded agent sessions: the first turn sends the
session's whole prompt to a cold cache, each later turn the session's new
tokens, with its output lengths.

--engine sglang uses /generate; --engine vllm uses /v1/completions with
ignore_eos and return_token_ids.

Stdlib only, plus `tokenizers` for --tokenizer; runs beside the server.
"""

import argparse
import array
import glob
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

CHARS_PER_TOKEN = 3.6


def corpus(paths, limit_bytes=60_000_000):
    files = []
    for p in paths:
        files += glob.glob(os.path.join(p, "**", "*.py"), recursive=True)
    random.Random(7).shuffle(files)
    out, n = [], 0
    for f in files:
        try:
            with open(f, errors="replace") as fh:
                s = fh.read()
        except OSError:
            continue
        if len(s) < 2000:
            continue
        out.append(s)
        n += len(s)
        if n > limit_bytes:
            break
    text = "\n\n".join(out)
    if len(text) < 1_000_000:
        sys.exit("corpus too small")
    return text


def corpus_ids(text, tokenizer, cache):
    """The corpus as token ids (int32), cached in `cache`."""
    ids = array.array("i")
    if cache and os.path.isfile(cache):
        with open(cache, "rb") as f:
            ids.frombytes(f.read())
        return ids
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer)
    step = 200_000
    chunks = [text[i : i + step] for i in range(0, len(text), step)]
    for enc in tok.encode_batch(chunks, add_special_tokens=False):
        ids.extend(enc.ids)
    if cache:
        with open(cache + ".tmp", "wb") as f:
            f.write(ids.tobytes())
        os.replace(cache + ".tmp", cache)
    return ids


class Gen:
    def __init__(self, url, text, seed, engine="sglang", ids=None, model=None):
        self.url = url.rstrip("/")
        self.text = text
        self.ids = ids
        self.engine = engine
        self.model = model
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.log = []

    def snippet(self, tokens):
        if self.ids is not None:
            n = max(1, int(tokens))
            with self.lock:
                start = self.rng.randrange(0, len(self.ids) - n - 1)
            return self.ids[start : start + n].tolist()
        n = max(16, int(tokens * CHARS_PER_TOKEN))
        with self.lock:
            start = self.rng.randrange(0, len(self.text) - n - 1)
        return self.text[start : start + n]

    def post(self, path, body, timeout=3600):
        req = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def generate(self, prompt, out_tokens, phase, temperature=0.7):
        """One request; returns the answer (text, or output ids when the prompt is ids) and its log record."""
        t0 = time.time()
        ids_mode = isinstance(prompt, list)
        try:
            if self.engine == "vllm":
                body = {"model": self.model, "prompt": prompt, "max_tokens": int(out_tokens), "min_tokens": int(out_tokens),
                        "ignore_eos": True, "temperature": temperature, "top_p": 0.95, "return_token_ids": True}
                r = self.post("/v1/completions", body)
                ch = (r.get("choices") or [{}])[0]
                u = r.get("usage") or {}
                det = u.get("prompt_tokens_details") or {}
                rec = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                       "cached_tokens": det.get("cached_tokens")}
                ans = ch.get("token_ids") if ids_mode else ch.get("text", "")
                if ids_mode and ans is None:
                    raise RuntimeError("no token_ids in the response")
            else:
                body = {"sampling_params": {"max_new_tokens": int(out_tokens), "ignore_eos": True,
                                            "temperature": temperature, "top_p": 0.95}}
                body["input_ids" if ids_mode else "text"] = prompt
                r = self.post("/generate", body)
                meta = r.get("meta_info", {}) if isinstance(r, dict) else {}
                rec = {k: meta.get(k) for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "spec_verify_ct")}
                ans = r.get("output_ids") if ids_mode else r.get("text", "")
                if ids_mode and ans is None:
                    raise RuntimeError("no output_ids in the response")
            rec = {"phase": phase, "ok": True, "s": round(time.time() - t0, 3), **rec}
        except Exception as exc:
            rec = {"phase": phase, "ok": False, "s": round(time.time() - t0, 3), "err": f"{type(exc).__name__}: {exc}"[:300]}
            ans = [] if ids_mode else ""
        with self.lock:
            self.log.append(rec)
        return ans, rec


def draw(rng, spec):
    """spec: [[weight, lo, hi], ...] tokens, log-uniform inside each band."""
    tot = sum(w for w, _, _ in spec)
    x = rng.random() * tot
    for w, lo, hi in spec:
        if x < w:
            return int(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        x -= w
    return spec[-1][2]


def set_epoch(out, label):
    with open(os.path.join(out, "epoch"), "w") as f:
        f.write(label + "\n")
    time.sleep(1.5)


def touch_flush(out):
    with open(os.path.join(out, "flush"), "w") as f:
        f.write(str(time.time()))


def server_busy(gen):
    """Running plus waiting requests, or None when the server does not say."""
    if gen.engine == "vllm":
        try:
            with urllib.request.urlopen(urllib.request.Request(gen.url + "/metrics"), timeout=10) as r:
                body = r.read().decode(errors="replace")
        except Exception:
            return None
        busy = 0.0
        for m in re.finditer(r"^vllm:num_requests_(?:running|waiting)\{[^}]*\}\s+([0-9.eE+-]+)$", body, re.M):
            busy += float(m.group(1))
        return int(busy)
    for path in ("/v1/loads", "/get_load"):
        try:
            with urllib.request.urlopen(urllib.request.Request(gen.url + path), timeout=10) as r:
                d = json.loads(r.read())
        except Exception:
            continue
        rows = d.get("loads", [d]) if isinstance(d, dict) else d
        busy = 0
        for x in rows:
            if isinstance(x, dict):
                busy += int(x.get("num_running_reqs", x.get("num_reqs", 0)) or 0)
                busy += int(x.get("num_waiting_reqs", 0) or 0)
        return busy
    return None


def wait_idle(gen, max_s=600):
    t0 = time.time()
    while time.time() - t0 < max_s:
        busy = server_busy(gen)
        if not busy:
            return
        time.sleep(2)


def join(prompt, ans, more):
    if isinstance(prompt, list):
        return prompt + list(ans) + more
    return prompt + ans + "\n\n" + more


def run_phase(gen, out, ph):
    label = ph["label"]
    set_epoch(out, label)
    rng = random.Random(zlib.crc32(label.encode()) & 0xFFFF)
    c = ph["concurrency"]
    t0 = time.time()
    if ph.get("kind") == "agent":
        def window(w):
            turns = w["turns"]
            prompt = gen.snippet(turns[0][0])
            for i, (new, outn) in enumerate(turns):
                if i:
                    prompt = join(prompt, ans, gen.snippet(new))
                ans, rec = gen.generate(prompt, outn, label)
                if not rec["ok"]:
                    break

        with ThreadPoolExecutor(c) as ex:
            list(ex.map(window, ph["windows"]))
    elif ph.get("kind") == "sessions":
        def session(i):
            r = random.Random(1000 + i + (zlib.crc32(label.encode()) & 0xFFF))
            prompt = gen.snippet(draw(r, ph["base"]))
            for turn in range(ph["turns"]):
                outn = draw(r, ph["out"])
                ans, _ = gen.generate(prompt, outn, label)
                prompt = join(prompt, ans, gen.snippet(draw(r, ph["append"])))

        with ThreadPoolExecutor(c) as ex:
            list(ex.map(session, range(ph["sessions"])))
    else:
        shared = gen.snippet(ph["shared_prefix"]) if ph.get("shared_prefix") else ([] if gen.ids is not None else "")
        jobs = []
        for i in range(ph["n"]):
            p = draw(rng, ph["prompt"])
            o = draw(rng, ph["out"])
            jobs.append((shared + gen.snippet(p), o))

        with ThreadPoolExecutor(c) as ex:
            list(ex.map(lambda j: gen.generate(j[0], j[1], label), jobs))
    wait_idle(gen)
    touch_flush(out)
    dt = time.time() - t0
    done = [r for r in gen.log if r["phase"] == label]
    ok = sum(1 for r in done if r["ok"])
    print(f"[drive] {label}: {ok}/{len(done)} ok in {dt:.0f}s", flush=True)
    return {"label": label, "requests": len(done), "ok": ok, "seconds": round(dt, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True, help="the shim's SHAPECAP_DIR as seen on this host")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--corpus", nargs="+", default=["/usr/lib/python3"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--engine", choices=("sglang", "vllm"), default="sglang")
    ap.add_argument("--model", default=None, help="served model name (vllm)")
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json: send token ids instead of text")
    ap.add_argument("--token-cache", default=None, help="file caching the tokenized corpus")
    ap.add_argument("--phases", default=None, help="comma-separated labels: run only these phases of the plan")
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    paths = []
    for p in a.corpus:
        paths += glob.glob(p + "*")
    text = corpus(paths)
    ids = corpus_ids(text, a.tokenizer, a.token_cache) if a.tokenizer else None
    gen = Gen(a.url, text, a.seed, engine=a.engine, ids=ids, model=a.model)
    phases = plan["phases"]
    if a.phases:
        want = a.phases.split(",")
        phases = [ph for ph in phases if ph["label"] in want]
    summary = {"plan": plan, "phases": [], "started": time.time(), "engine": a.engine,
               "prompts": "token ids" if ids is not None else "text"}
    for ph in phases:
        summary["phases"].append(run_phase(gen, a.out, ph))
    set_epoch(a.out, "idle-after")
    touch_flush(a.out)
    summary["finished"] = time.time()
    summary["requests"] = gen.log
    name = "traffic.json" if not a.phases else f"traffic-{int(time.time())}.json"
    with open(os.path.join(a.out, name), "w") as f:
        json.dump(summary, f, indent=1)
    bad = sum(1 for r in gen.log if not r["ok"])
    print(f"[drive] done: {len(gen.log)} requests, {bad} failed", flush=True)


if __name__ == "__main__":
    main()
