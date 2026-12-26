"""Judge the outputs a candidate process saved, in a process that never sees the candidate (/cand is not mounted).

usage: check.py --outputs <dir side.py --save wrote> --candidate-doc <that process's JSON> --run-name check-1
For each point: every check seed's output and the timed loop's first and last outputs against the task reference and
bound, regenerated here from the same seeds (task_base, rtol = atol = 0.01), and the sparse layout probe against its
independent expectation (task_base.SPARSE_EXPECT at out[M-1, 31:33], zero elsewhere). Prints one JSON document; exits 1 if any output
is missing or fails.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--candidate-doc", required=True)
    ap.add_argument("--task", default=os.path.join(HERE, "task.json"))
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    started = time.time()
    if os.path.exists("/cand"):
        raise SystemExit("the check process must not see the candidate")
    sys.path.insert(0, HERE)
    import torch

    import task_base as tb
    from side import TOL, check

    task = json.load(open(args.task))
    cdoc = json.loads([ln for ln in open(args.candidate_doc).read().splitlines() if ln.strip()][-1])
    dev = torch.device("cuda", 0)
    seeds, time_seed = cdoc["check_seeds"], cdoc["time_seed"]
    doc = {"schema": 3, "run_name": args.run_name, "side": "check", "started_unix": started,
           "candidate_run": cdoc.get("run_name"), "candidate": cdoc.get("candidate"), "check_seeds": seeds,
           "time_seed": time_seed, "points": []}
    failed = False

    def load(rel):
        path = os.path.join(args.outputs, rel)
        if not os.path.exists(path):
            return None
        return torch.load(path, map_location=dev, weights_only=True)

    for p in task["points"]:
        shape = {"M": p["M"], "N": p["N"], "K": p["K"], "dtype": task["dtype"]}
        rec = {"id": p["id"], "checks": {}}
        for seed in seeds:
            inputs = tb.make_inputs(shape, seed, dev)
            ref = tb.reference(inputs, shape)["c"]
            bnd = tb.bound("c", ref, TOL, inputs, shape)
            out = load(f"{p['id']}/seed{seed}.pt")
            rec["checks"][str(seed)] = (check(out, ref, bnd) if out is not None and tuple(out.shape) == tuple(ref.shape)
                                        else {"ok": False, "missing": True})
        inputs = tb.make_inputs(shape, time_seed, dev)
        ref = tb.reference(inputs, shape)["c"]
        bnd = tb.bound("c", ref, TOL, inputs, shape)
        for which in ("timed_first", "timed_last"):
            out = load(f"{p['id']}/{which}.pt")
            rec[which] = (check(out, ref, bnd) if out is not None and tuple(out.shape) == tuple(ref.shape)
                          else {"ok": False, "missing": True})
        out = load(f"{p['id']}/sparse.pt")
        if out is None or tuple(out.shape) != (p["M"], p["N"]):
            rec["sparse"] = {"ok": False, "missing": True}
        else:
            M = p["M"]
            got = [float(out[M - 1, 31]), float(out[M - 1, 32])]
            rest = out.float().clone()
            rest[M - 1, 31] = 0
            rest[M - 1, 32] = 0
            rec["sparse"] = {"got": got, "nonzero_elsewhere": int((rest != 0).sum()), "nan": int(rest.isnan().sum()),
                             "ok": got == tb.SPARSE_EXPECT and int((rest != 0).sum()) == 0}
        ok = (all(c.get("ok") is True for c in rec["checks"].values()) and rec["timed_first"].get("ok") is True
              and rec["timed_last"].get("ok") is True and rec["sparse"].get("ok") is True)
        rec["ok"] = ok
        failed |= not ok
        doc["points"].append(rec)
    print(json.dumps(doc), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
