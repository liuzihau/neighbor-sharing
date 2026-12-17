# Stage-0 results on server 4 (RTX 3090)

These were run before the H200 runs, and are kept for reference.

## `q_estimate_old_checkpoints.jsonl`

The old 5k checkpoints (A0, T0, ENP, BNP, T0+ENP) were converted with `nbs.convert` and evaluated with EMA weights on 1,024 rows of the record's validation set (no EOS separators):

| Model | NELBO | NLL_128 | NLL_16 | NLL_128, cold carry |
|---|---|---|---|---|
| A0 | 4.0192 (record 4.0255) | 4.0221 | 4.1844 | |
| T0 | 3.9477 same-input (record 3.9458) | 3.9682 | 4.1395 | 4.0188 |
| ENP | 3.9959 | 4.0013 | 4.1637 | |
| BNP | 4.0046 | 4.0063 | 4.1688 | |
| T0+ENP | 3.9644 | 4.0171 | 4.1642 | 4.0604 |

What the table shows:
- **q.** Along the recursion, T0 leads A0 by 0.054 nats at K=128. That puts q at about 5.7k on A0's curve, inside the 8k retention window.
- **NP inside the carry.** T0+ENP is worse than T0 by 0.049 nats along the recursion; by same-input NELBO the gap is only 0.020. This is one seed.

## `bnp_current_code_readouts.json`

These readouts are from the current-code BNP at 5k, which is not hollow:
- **Attention:** 9 to 10 of the 12 heads of the private block put 0.95–0.99 of their attention on the target j. The mean target mass is 0.71–0.81.
- **Gradient landing:** 64–67% of the gradient lands on h_j and 29–31% on the source.

So BNP is mostly a copy path.

## `benchmark_rtx3090.json`

Hours per 5k updates on one RTX 3090 at micro-batch 8 (batch 512):

| Arm | Hours |
|---|---|
| A0 | 16.8 |
| S3 | 17.6 |
| T0 | 22.0 |
| ENP | 23.8 |
| SNP | 23.9 |
| hollow BNP | 26.1 |

The heaviest arm (hollow BNP with attribution) peaks at 15.5 GiB.

## `smoke_rtx3090_owt_sample.json`

A 20-update smoke run of all 13 arms on one OWT shard. Validation NELBOs agree to 1e-5 across arms, which confirms the shared rows, times and masks.
