# neighbor-sharing

Code for the neighbor-sharing study on masked diffusion language models (proposal v5): Stage 0 (re-implementation, equivalence, tooling) and Stage 1a (calibration and the spatial label-swap arms) on OpenWebText, on one GPU.

The model and objective are a clean re-implementation of the BD3/MDLM small DiT, with no flash-attn and no Lightning:
- 12 blocks, width 768, 12 heads;
- MDLM NELBO, log-linear schedule, no time conditioning;
- AdamW at 3e-4 with 2.5k warm-up, batch 512, EMA 0.9999.

On converted checkpoints from the old code (A0, ENP, T0) it gives the same log-probabilities as the vendored BD3 DIT: to 3e-5 nats in fp32, and within BD3's own bf16 noise in bf16 (`tools/equivalence_bd3.py`).

## Layout

| Path | What it is |
|---|---|
| `src/nbs/model.py` | DiT trunk, optional Loopholing final-state carry (T0) |
| `src/nbs/diffusion.py` | masking, antithetic t, chunked/checkpointed cross-entropy |
| `src/nbs/aux.py` | the auxiliaries (below) |
| `src/nbs/train.py` | single-GPU trainer: gradient accumulation, EMA, checkpoints, exact resume, T0 self-conditioning |
| `src/nbs/attribution.py` | Prop. 3 shadow-moment attribution |
| `src/nbs/evaluate.py` | NELBO (per-t-bin and per-neighbor-count profiles), NLL_K along the recursion (with carry) |
| `src/nbs/probes.py` | G: usable-information probes (rho, nu) and the attention cut |
| `src/nbs/readouts.py` | hollow-block readouts: attention, gradient landing, block-11 relay |
| `src/nbs/decide.py` | pre-registered decisions: calibration, S(a) Holm/three-way, T's pair |
| `src/nbs/stage.py` | self-checking stage queue (skip finished runs, resume interrupted ones, write decisions, stop at human decisions) |
| `src/nbs/data.py` | OWT / LM1B builders, deterministic training stream |
| `src/nbs/convert.py` | old Lightning checkpoint → new format (server 4 only) |
| `configs/` | `base.yaml` (A0 recipe), `data/*.yaml`, `arms/*.yaml` |
| `scripts/` | `install.sh`, `prepare_data.sh`, `stage0.sh`, `stage1a.sh` |
| `tests/` | unit tests (CPU and GPU) |

The auxiliaries in `src/nbs/aux.py`:
- ENP, ENP-src, ENP-copy, S2-sg, SNP, S5, Far NP (pair heads);
- hollow BNP, hollow-S and BNP (a private block);
- S3 (reweighting).

## Arms

Every auxiliary reads h^11 (the input of the last block), scores pairs (i, j = i ± 1) with both positions masked and no EOS between them, uses weight 0.25 per offset, and is dropped at inference.

| Arm | Auxiliary | Label | Role |
|---|---|---|---|
| `a0` | none | n/a | control |
| `enp` | h_i + W LN(h_j) → MLP → head | x_j | explicit NP |
| `enp_src` / `s2_sg` | h_i + W LN(sg h_j) | x_j / x_i | label-swap pair 1 |
| `snp` / `s5` | h_i only | x_j / x_i | label-swap pair 2 (S-src) |
| `hollow_bnp` / `hollow_s` | a private DiT block over h^11 in which query i cannot attend to key j | x_j / x_i | label-swap pair 3 |
| `s3` | main loss weighted by 1 + 0.25·n_j | n/a | objective-reweighting control |
| `far_np` | ENP at d = ±16 | x_j | specificity |
| `enp_copy` | sg(h_i) + W LN(h_j) | x_j | copy path (descriptive) |
| `bnp` | private block, no mask | x_j | Tier 2 |
| `t0`, `t0_snp`, `t0_s5` | Loopholing carry (+ SNP / S5) | n/a | Stage 1b |

Within each label-swap pair the two configs differ only in `aux.label`; `tests/test_aux.py` checks this.

## Install (H200, CUDA 13.0 driver)

```bash
git clone git@github.com:<you>/neighbor-sharing.git && cd neighbor-sharing
bash scripts/install.sh            # conda env "nbs": python 3.11, torch (cu130 wheel, cu128 fallback)
conda activate nbs
```

No flash-attn is needed; attention is PyTorch SDPA.

## Data

```bash
bash scripts/prepare_data.sh owt 16    # Skylion007/openwebtext @ 79d93d7, GPT-2 tokens -> data/owt/{train,valid,valid-noeos}.bin
```

The build takes about 13 GB of download and about 18 GB of tokens. It follows BD3: EOS after every document, documents concatenated, 1024-token rows, and the last 100k documents as validation.

Two deviations from the old code, both documented in `src/nbs/data.py`:
- Rows are cut by a global concatenation. BD3 cut them per 1000-document batch, which depends on `num_proc`.
- The record's validation set had no EOS separators (`valid-noeos.bin`). The default validation file keeps them (`valid.bin`).

Tokenization was checked token by token against the record's validation set.

LM1B is a fallback (`bash scripts/prepare_data.sh lm1b`). It is for engineering smoke tests only, never for decisions: its numbers are not comparable with the OWT record.

## Stage 0

```bash
bash scripts/stage0.sh owt
```

This runs three things:
1. **Unit tests.**
2. **A micro-batch benchmark.** It writes `runs/owt/stage0/benchmark.json` with the one micro-batch size that every arm will use, plus the measured hours per 5k updates.
3. **A 200-update smoke run of every arm.** It writes `runs/owt/stage0/smoke.json`.

Send both JSON files back before starting Stage 1a, so the budget can be re-checked.

## Stage 1a

```bash
bash scripts/stage1a.sh                 # calibration -> spatial arms -> S(a) decision
python -m nbs.stage status --data owt   # progress and decisions at any time
```

**Order of runs:**
- **Calibration.** A0 at the default cell (seeds 2 then 1), a same-seed rerun, and three LR/warm-up cells. A cell replaces the default only if it wins by more than 0.01 nats in two seeds. The two A0 runs of the chosen cell continue to 8k.
- **Spatial arms**, run seed-major:
  - ×4: SNP, S5, ENP-src, S2-sg, hollow BNP, hollow-S, Far NP;
  - ×2: ENP, S3;
  - ×1: ENP-copy.
  
  Seed 1 of each arm (except ENP-copy) also logs the shadow-moment attribution.
- **S(a) decision** (`runs/owt/stage1a/decisions/spatial.json`). The queue then stops. After a human has checked the decision:

  ```bash
  bash scripts/stage1a.sh --phase continue --confirm-continue
  ```

  This continues the chosen pair to 8k. If only the hollow swap passes, or none does, the script stops for a decision instead.

**Re-running is always safe:** finished runs are skipped, and interrupted runs resume from `last.pt` with the full training state (weights, optimizer, EMA, attribution moments). Data, times, masks and self-conditioning coins are keyed by (seed, update), so arms are paired whatever their micro-batch size. Only dropout is keyed per micro-batch, which is why a stage uses one size.

**One code version per stage.** Training is compiled (`train.compile: true`, per block), which is 1.3–1.5× faster on the H200. The vocabulary heads are padded to a multiple of 64 for the matmul. Each run appends its commit, library versions, device and compile flag to `code.jsonl` at every (re)start. Don't `git pull` while a stage is running; a change to `src/` or `configs/` mid-stage means restarting the stage.

**Retention:**
- A0: checkpoints at 250–2000 for G, then every 500 to 8k.
- The swap pairs: every 500 from 2.5k.
- Full checkpoints (for continuation) at 5k and 8k for these arms.
- Nothing is deleted automatically.

## Analysis commands

```bash
python -m nbs.evaluate RUN/checkpoints/step-0005000.pt --metrics nelbo,nll128,nll16 --out eval.jsonl
python -m nbs.probes   RUN/checkpoints/step-0002000.pt --layers 9,11,12 --out g.jsonl
python -m nbs.probes   RUN/checkpoints/step-0005000.pt --cuts --out cuts.jsonl
python -m nbs.readouts HOLLOW_RUN/checkpoints/step-0005000.pt --out hollow.jsonl
```

## Server-4 checks (old code available)

```bash
PYTHONPATH=src:$DC/src:$DC/third_party/bd3 python tools/equivalence_bd3.py OLD.ckpt --arm a0 --valid $DC/.cache/huggingface/openwebtext-valid_validation_bs1024_wrapped_specialFalse.dat
PYTHONPATH=src:$DC/src:$DC/third_party/bd3 python -m nbs.convert OLD.ckpt runs/legacy/a0-5k.pt --arm a0
```
