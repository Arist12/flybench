# Converting one task to the clean 0.1.0 rules (stage B)

One task = one directory under `tasks/`. Convert it in one commit; never edit another task in the same commit.
The harness has already been changed (commit `clean harness`): it calls
`make_inputs(shape, seed, device)` and refuses `distributions`, `determinism`, `timing`, `persistent_state`,
`oracle_dtype` and `notes` in `task.json` (allowlists in `flybench/catalog.py`). A task that has not been converted
fails at `make_inputs`; that is expected until its stage-B commit.

## 1. `task.json`: delete the legacy fields

Delete `distributions`, `determinism`, `timing`, `persistent_state`, `oracle_dtype`, `notes`, and
`shapes.family` / `shapes.edges` (F1, F2, F12, F13, F21). Keep `shapes.visible`, `shapes.timed`,
`shapes.phase` (when the task holds both phases), `shapes.provenance`, and `shapes.excluded` only as data for
the report. Provenance `basis` is `captured` or `derived`; put a short provenance description in `source` (F22).
- Delete `served-routing.json` beside `task.json` and every `routing` / `value_transform` key from the task's
  shapes: routing is the top-k of randn router logits (F2).
- Provenance `engine: agentx` becomes the real engine (`SGLang`, `vLLM` or `ATOM`); AgentX belongs in `recipe`.
- Remove internal names and process notes from `task.json` (`notes`, `calibration`), `task.py` comments and
  `bars.json` notes: reviewer names, internal paths, capture runs, hosts and job ids; state a one-line public
  reason instead.

Tolerance block (F11):
- numeric output: `metric` is `allclose` (element-wise `atol + rtol |ref|`) or `task` (the task layer's own
  `bound`/`check` form); `family`, `base`, `level`, `ladder`, `source` come from `flybench/tolerance.py`;
- index output (top-k, sampling): `metric: "exact"`, `family: "exact"`, `base`/`level` null, values
  `{"__all__": {}}`; the task layer's `check` keeps the tie handling.

## 2. `task.py`: one generator, one reference, the family bound

### Generator
Replace every `distribution` branch with one GPU MODE-style draw. The signature is exactly:

```python
def make_inputs(shape, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    ...
```

Use `torch.randn` for activations, weights and logits; build the task's real structure from the shape:
- **dense GEMM / BMM**: `a = randn(M, K)`, `b = randn(N, K)`, cast to the operand dtype. No uniform(-1,1).
- **MoE**: `randn` activations and router logits; routes are the top-k of the router logits (with the shape's
  `topk`), quantize with the task's scales, sort in the task's route layout. No served-routing profile draws.
- **attention / MLA**: `randn` q and KV (then the format's quantization with its scales); contexts and page
  tables/index lists come from the shape, drawn on the host if a draw would launch a kernel outside the call
  window. No structured/planted distributions.
- **norm / GDN / KDA / mHC / indexer**: `randn` x, weight/gates; no outlier channels, no `heavy_tail`.
- **top-k / sampling**: `randn` logits; no near-tie/sparse/local distributions; the reference and `check` keep
  the tie handling.

Each call draws its own fresh inputs: no module-level cache keyed by a draw (or hold the object and compare
with `is`, never `id()`).

### Reference and bound
- Reference: PyTorch fp32 on the exact operands (quantized operands dequantized to fp32), cast to the output
  dtype. Delete `torch.float64` references and `oracle_dtype` (F4).
- Numeric bound: use `|out - ref| <= atol + rtol |ref|` at the family value, or keep the task's bound form with
  only the structural terms allowed (F6/F9/F10): the form's magnitude scale `S = sum |terms|`, at most 0.5 ulp of
  the output dtype for final rounding, and one output-quantization step `q = 1` for fp8/fp4 outputs. Delete
  `TAU`, `TAU_RMS`, `ATOL_L2`, `t_gates`, `T_CONV`, `SCALE_WEIGHT`, `QUANT_REL`, `QUANT_ABS`, `ROW_CAP`,
  `ELEM_CAP`, `f_res`, fixed per-dtype `t`s and every other constant. A bound that adds `out.tiny * out.eps`
  (or any other `tiny`/`eps` term) loses it: only `S`, 0.5 ulp and `q = 1` are allowed. Index outputs keep the
  exact-set check (F5/F7/F8/F11).
- Delete input-affecting caps (`MAX_LOGIT_BYTES`, `WEIGHT_BYTES_MAX`, `MAX_BATCHED_TOKENS`, `CONTEXT_CAP`, ...):
  run the declared shape, or drop the shape with a reason (F15, F23).

### Phase
A task id may carry `decode`/`prefill` only when the engine calls different kernels in the two phases. A kernel
that serves both: drop the phase from the id and keep decode shapes graph-replayed and prefill shapes eager.
For a real split (indexer, top-k, paged attention), move each shape to the task of its call site's phase or
drop it, and record the move in the commit (F14). A shape whose `shapes.phase` contradicts the task's scenario
is a defect.

## 3. Bars and times
`bars.json` keeps per shape the faster side under D4: for each shape re-time (below) and set the bar to the
faster side's point estimate; starter only where production/starter > 1.00 for that shape (F17). Never scale a
bar; record a production side that cannot run or misses tolerance as `excluded` with its reason (keep the
starting code as that shape's bar). Remove `subpairs` from every entry (F21).

## 4. Validation on GPU (the definition of done)
Run on one held MI355X card, from a clean checkout of the converted tree (the release job script in
`tools/bundle.py` is the reference path):

1. **D11 ladder**: put the tolerance at the family base (`flybench/tolerance.py`) and run
   `flybench validate TASK --scenario correct`. The starting code and every production side must pass on every
   timed shape. If either misses, move up the ladder (`2e-2 -> 5e-2 -> 1e-1`). Beyond `1e-1`: a failing
   production side is not that shape's bar (exclude it, starter stands); a failing starter is a task-layer bug
   or the shape is dropped with its reason. Record the chosen level in `task.json` (`level`, `source`).
2. **Release timing + A/A + D17**: `flybench validate TASK --scenario aa --out OUT`. The starting code is the
   candidate; every bar side also runs as a fresh-process replica. It must be `scored`, the D17 check must
   report the output changing with the input on the three sampled shapes, and the receipt must hold the A/A
   reading.
3. **Bars**: from a calibration run (`flybench validate TASK --scenario calibrate`), re-pick each shape's bar
   (D4, starter iff production/starter > 1.00). Repeat step 2 after any bar change.
4. **Freeze**: `flybench freeze TASK OUT/aa/receipt.json --write` writes `times.json` (bar and starter times per
   shape plus the A/A reading; its published noise is the worst per-shape distance from 1, so a shape inside the
   rerun spread is not called a win or a regression).
5. **Visible tests**: `python -m flybench selftest TASK` on the GPU: the task's own visible test, installed beside
   its `task.py` as the evaluator installs it, must pass and match the task's declared `tests.expect` count. A static
   API check is part of `flybench check` (`flybench/cli.py::visible_test_problems`).
6. **CPU checks**: `python -m pytest -q` green; `python -m flybench check` has no complaint about this task
   (the generated-document complaints are regenerated once at the end with `flybench report --write`).

Commit the converted `task.json`, `task.py`, `bars.json` and `times.json` together. Do not commit GPU receipts
or scratch.
