# kda.bf16.decode

One call verifies N requests x T draft tokens of one Kimi-delta-attention layer (SGLang's target verify), H heads of
128, D = 3 H 128 channels, rows request-major (row n T + t).

`kernels.aiter.kda_attention.kda_verify(x, conv_weight, conv_state, a, b, A_log, dt_bias, pool, idx, window, snap,
rows_of, gate, norm_weight, out, *, lower_bound=-5.0, eps=1e-5)`

| operand | shape, dtype | meaning |
|---|---|---|
| x | [N T, D] bf16, rows strided (a view of a wider projection row) | q, k, v before the convolution |
| conv_weight | [D, 4] f32 | depthwise taps, oldest first |
| conv_state | [slots, 3, D] bf16 | each slot's last three inputs, oldest first (read; may be overwritten) |
| a | [N T, H 128] bf16 | gate input, per channel |
| b | [N T, H] bf16, rows strided | beta input |
| A_log, dt_bias | [H] f32, [H 128] f32 | gate parameters |
| pool | [slots, H, 128 (V), 128 (K)] f32 | recurrent states (read only) |
| idx | [N] int32 | each request's conv and state slot |
| rows_of | [N] int32 | each request's row in `window` and `snap` |
| gate, norm_weight | [N T, H 128] bf16, [128] bf16 | gated RMSNorm |

Per request n and token t: w = (last 4 of history then x), y = SiLU(sum w * conv_weight) rounded to bf16, split into
q | k | v (head-major); q, k l2-normalized (eps 1e-6), q *= 128^-1/2; g = lower_bound * sigmoid(exp(A_log) (a + dt_bias))
per channel; beta = sigmoid(b); S <- exp(g) S (per K channel), S += beta (v - S k) k^T, o = S q, starting from
pool[idx[n]]; o rounded to bf16, then out = o / sqrt(mean(o^2) + eps) * norm_weight * sigmoid(gate) per head.

Outputs: `out` [N T, H, 128] bf16; `window` [N, T, 3, D] bf16: row rows_of[n], step t holds token t's last three
inputs (oldest first), bit for bit; `snap` [N, T, H, 128, 128] f32: row rows_of[n], step t holds the state after token
t. The timed call is the whole verify (convolution, recurrence, norm); inputs are one standard-normal draw per call
(GPU MODE style, D11). Bound per element against the fp32 reference: `|out - ref| <= atol + rtol |ref|` with
atol = rtol = 1e-2 (`task.json` tolerance, the family value; D11); `window` is the moved input, bit for bit.
