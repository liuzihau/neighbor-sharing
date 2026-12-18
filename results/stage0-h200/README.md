# Stage-0 results on the H200

`benchmark_unpadded.json` and `smoke_unpadded.json` come from the first Stage-0 run (Dec 18), before the vocabulary head was padded for its matmul.

## Smoke run

All 13 Stage-1a arms ran 200 updates at micro-batch 64; losses fell and none were NaN.
- The peak memory was 55 GiB (hollow BNP with attribution).
- A0 starts at 10.84 (the zero-initialized head).
- T0 equals A0 at the start and is still within 2e-4 at update 200.
- Arms within each family start from the same loss, so the shared noise works.

`bnp` and `hollow_bnp` end with identical losses at update 200. This is expected. The private block's gates are zero at initialization and the learning rate is still in warm-up, so hiding one key of 1,024 moves the loss below its printed precision. The hollow mask was checked separately on CUDA at full size: under `hollow_bnp`, query i is exactly unaffected by a change at i + d.

## Cost before padding (H200-h per 5k updates)

| Arm | Hours |
|---|---|
| A0 | 3.68 |
| S3 | 3.70 |
| T0 | 4.47 |
| ENP, SNP | 5.72 |
| Hollow BNP | 6.02 |

The shadow-moment attribution adds about 25%.

## The vocabulary matmul

With 50,259 classes, cuBLAS uses unaligned kernels. A one-chunk check on this H200 (8,192 rows):

| Vocabulary | GEMM | Cross-entropy, forward and backward |
|---|---|---|
| 50,259, as before | 15.1 ms (42 TFLOP/s) | 49.6 ms |
| 50,304, padded | 2.45 ms (258 TFLOP/s) | 22.6 ms |

These were measured while an A0 run shared the GPU.

`nbs.diffusion.vocab_logits` now pads every vocabulary head to a multiple of 64 for the matmul only. The padded classes get -inf logits, so losses and gradients are mathematically unchanged.

On server 4, scoring the old A0@5k checkpoint changes the mean NLL by 2e-6. After 30 updates, the parameter distance between a padded and an unpadded run is 1.0, about twice the distance between two unpadded runs of the same seed (0.54); the parameter norm is 254. That is rounding-level noise, but Stage 1a should still use a single code version.

## Cost after padding (commit face613, Stage 1a runs on this code)

`benchmark_padded.json`, H200-h per 5k updates:

| Arm | Before | After |
|---|---|---|
| A0 | 3.68 | 3.16 |
| S3 | 3.70 | 2.90 |
| T0 | 4.47 | 3.68 |
| ENP | 5.72 | 3.92 |
| SNP | 5.73 | 3.85 |
| Hollow BNP | 6.02 | 4.17 |

A0 was timed first, over 3 updates, and came out slower than S3, which does the same work plus the reweighting. Its true cost is probably nearer 2.9.

With these costs Stage 1a needs about 180 H200-h (proposal: 137):

| Part | H200-h |
|---|---|
| Calibration | 23 |
| Spatial arms at 5k | 129 |
| Attribution | 9 |
| Continuing the passing pair to 8k | 20 |
| Validation | 2 |

## Compiled (Stage 1a runs on this code)

Per-block `torch.compile`, measured on the H200 with Stage 1a paused (seconds per update, micro-batch 64):

| Arm | Eager | Compiled | Speed-up |
|---|---|---|---|
| A0 | 2.14 | 1.45 | 1.48× |
| ENP | 2.80 | 2.14 | 1.31× |
| Hollow BNP | 3.00 | 2.25 | 1.33× |

On server 4, all 13 arms train and validate compiled and match eager to 5 decimals over 2 updates. The attribution's second backward pass needs `donated_buffer = False`.

Estimated Stage 1a cost at these speeds, about 135 H200-h (proposal: 137):

| Part | H200-h |
|---|---|
| Calibration | 14.5 |
| Spatial arms at 5k | 97 |
| Attribution | 6.5 |
| Continuing the passing pair to 8k | 15 |
| Validation | 2 |

The arm costs behind it, in H200-h per 5k updates:
- A0 and S3: about 2.0;
- the pair arms: about 2.95;
- the block arms: about 3.1.

`benchmark_compiled.json` (commit 914d6b6, the code Stage 1a runs on) confirms the estimate:

| Arm | H200-h per 5k |
|---|---|
| A0 | 2.13 (timed first; S3 2.00) |
| T0 | 2.38 |
| ENP / SNP | 2.99 / 2.93 |
| Hollow BNP | 3.10 |

The heaviest arm (hollow BNP with attribution) peaks at 41 GiB, down from 55. Stage 1a comes to about 135 H200-h.
