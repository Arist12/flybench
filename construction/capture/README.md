# Shape capture

`sitecustomize.py` and `shapecap_core.py` install a stdlib-only hook in every Python process of an
SGLang or vLLM server. It records kernel-call arguments per model forward in views: module calls
(`mod`), kernel-library calls (`fn`), dispatcher ops (`op`), Triton launches (`triton`),
attention-backend and quantization-method calls (`attn`, `qm`), FlyDSL launches (`flydsl`), vLLM
custom ops (`cop`) and Inductor kernels (`inductor`). CUDA-graph replays are counted per graph key
(`replay`), every real step is described once (`batch`), and eager MoE calls also count tokens per
expert (`moe_load`).
## Run
Put this directory first on `PYTHONPATH`, point `SHAPECAP_DIR` at a writable directory, then start
the server as usual (`SHAPECAP_TAG`, `SHAPECAP_FLUSH_S`, `SHAPECAP_MAX_KEYS`, `SHAPECAP_DISPATCH`
and `SHAPECAP_MOE_LOAD` are optional):

    export PYTHONPATH=/path/to/capture:$PYTHONPATH
    export SHAPECAP_DIR=/path/to/records
    <start the SGLang or vLLM server>

Drive traffic against it (`plan.json` has a `phases` list; each phase names a `label`, a
`concurrency` and a request recipe), then merge and aggregate:

    python3 drive.py --url http://HOST:PORT --out /path/to/records --plan plan.json --engine sglang
    python3 merge_runs.py --out merged/ run1=/path/to/records1 run2=/path/to/records2
    python3 aggregate.py --records merged/ --meta meta.json --out model.json
    python3 summarize.py model.json --top 40 --markdown model.md
    python3 package.py model.json out/ model

Each process writes `rec-<role>-<pid>.json` under `SHAPECAP_DIR`, and the driver writes `traffic.json`;
`aggregate.py` writes one JSON per model, `summarize.py` adds a `summary`, and `package.py` writes
`<name>.json` plus `<name>.ops.json.gz`.
