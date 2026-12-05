# MoE routing capture
`sitecustomize.py` extends SGLang's built-in expert-distribution recorder in `per_pass` mode. It
tags each pass with forward mode, batch size, real token count and time, drops rows added by
CUDA-graph padding, keeps full `[layers, experts]` counts on rank 0 while other ranks keep
per-layer sums and checksums, and gives `select_experts` the layer when the recorder has none.
`extract.py` turns recorder dumps into one npz; `merge.py`, `profiles.py`, `analyze.py`,
`served_table.py`, `capture_profiles.py` and `decode_profiles.py` build the routing tables.

## Run

Put this directory first on `PYTHONPATH` for every serving process and start SGLang with its
expert-distribution recorder in `per_pass` mode (`ROUTE_NO_PADMASK=1`, `ROUTE_TRITON_COUNT=1` and
`ROUTE_ALL_RANKS_FULL=1` are optional):

    export PYTHONPATH=/path/to/routing:$PYTHONPATH
    <start the SGLang server with the per_pass recorder enabled>

The recorder writes `expert_distribution_recorder_*.pt`; convert and combine them (`merge.py`
keeps the forward modes you name from each npz, and `epochs.tsv` holds `<unix time><TAB><label>`):

    python3 extract.py out.npz TOPK /path/to/dumps epochs.tsv
    python3 profiles.py out.npz profiles.json 200
    python3 analyze.py out.npz routing.json spec.json

Capture-only profiles need no recorder run (`decode_profiles.py validate` fits the one parameter):

    python3 capture_profiles.py profile CAPTURE.json prefill.json --model NAME --experts E --topk K
    python3 decode_profiles.py decode CAPTURE.json prefill.json decode.json --rows-per-request T --experts E --topk K --name NAME

Outputs are npz pass arrays, profile and routing JSONs and served-routing tables; `served_table.py` writes the table, `finalize.py` adds recorder checks and `tables.py` renders the markdown.
