MLA prefill attention in its MHA form, one varlen call of vLLM's chunked-context prefill: bf16, QK head dim 192, V
head dim 128, packed requests, causal or not, returning the log-sum-exp, for MI355X (gfx950).

`mla_prefill_varlen(output, q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=True,
softmax_scale=None, lse=None, stream=None)` (`kernels/attention/mla_prefill.py`) writes `output` and, when `lse` is
given, `lse`:

- `q`: `[Tq, H, 192]` bf16, contiguous: the B requests' query rows packed, request b's rows
  `cu_seqlens_q[b] .. cu_seqlens_q[b + 1] - 1` (Kimi-K3 on a TP8 rank: H 12).
- `k`: `[Tk, H, 192]` bf16, contiguous: the requests' keys packed, request b's `cu_seqlens_k[b] .. cu_seqlens_k[b + 1] - 1`;
  each head's 128 up-projected dims followed by the 64 rope dims (which every head shares).
- `v`: `[Tk, H, 128]` bf16, the same keys' values; a strided view (vLLM slices it out of the key-value
  up-projection's `[Tk, H, 256]` output: strides `(256 H, 256, 1)`); a head's 128 dims are contiguous.
- `cu_seqlens_q`, `cu_seqlens_k`: int32 `[B + 1]` on the device; `max_seqlen_q`, `max_seqlen_k`: host ints bounding
  the requests' lengths. Nothing in the call may read a device value on the host (vLLM captures the step).
- `output`: `[Tq, H, 128]` bf16, contiguous. For a request of m queries and n keys, query row i of head h:
  `softmax(q k^T * softmax_scale) v` over keys `0 .. n - m + i` with `causal` (FlashAttention's bottom-right
  alignment), over all n keys without it. In the shape tables `causal` 2 means bottom-right causal and 1 unmasked;
  the bench passes `causal=True` or `False` accordingly.
- `lse`: `[H, Tq]` fp32, contiguous: each row's natural-log log-sum-exp of its scaled logits over the keys it attends
  (`merge_attn_states` weighs a step's partial outputs by it).
- A prefill step of vLLM's chunked-context MLA prefill is one causal call over the new tokens plus one unmasked call
  per prefix chunk of at most 65,536 tokens (each returning its LSE); the timed shapes are those calls at the served
  contexts. The bench passes `softmax_scale = 192^-1/2`.
- Error bound per element of `output`: `t (|ref| + rms / 2)`, `rms` the RMS of the element's request's and head's
  values over its keys, `t` in `task.json` (twice production's worst error); of `lse`: `1e-3 (1 + |ref|)`.
- GPU work must be FlyDSL kernels; allocation is allowed.

The single-request entry `mla_prefill(output, q, k, v, softmax_scale)` stays in the file; no timed shape runs it.
