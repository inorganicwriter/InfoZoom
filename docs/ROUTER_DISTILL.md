# Information-Density Router, Uncertainty Gate and Inverse Distillation

Step 3 of the information-gain plan, on **Qwen4-35B-A3B** (`--model-key
qwen4`). It builds on step 1 ([INFO_GAIN.md](INFO_GAIN.md), Delta-SI) and
step 2 ([ZOOM_TRAINING.md](ZOOM_TRAINING.md), zoom GRPO). Code:

| Module | Role |
| --- | --- |
| `infozoom/router.py` | Token grid, Delta-SI pseudo-labels, merge plan, router network |
| `infozoom/compress.py` | Token merging inside the model forward, KV-cached decoding |
| `infozoom/gate.py` | Uncertainty gate and threshold sweep |
| `infozoom/distill.py` | Router training (inverse distillation) and token-budget evaluation |

## 1. Visual token merging

**Where.** Qwen4 has no DeepStack: the vision features enter the language
model once, at the image placeholders. `VisualCompressor` reproduces the
model's own multimodal forward:

1. embed the prompt;
2. run the vision tower and scatter its features into the placeholders;
3. compute the 3-D M-RoPE positions on the full sequence.

Before the language model runs, it merges tokens of the **full photo only**.
Zoom crops always keep full detail.

**How.**

- **Scoring.** The router scores every photo token. A `w x w` window
  (default 2) scores as its best token.
- **Budget.** Windows are restored to full detail in score order while the
  token count stays within `ceil(keep_ratio * n)`. Every other window becomes
  one token: the mean of its features.
- **Positions.**
  - A kept token keeps its original M-RoPE position.
  - A merged token sits at its window's top-left position.
  - PLE ids follow the kept tokens.
  - The plain position row is `0..L'-1`, so the causal mask and the
    sparse-attention indexer see the shorter sequence.
- **Floor.** The smallest budget is one token per window (`1/w^2` of the
  photo). At `keep_ratio <= 1/w^2` every window is merged.

**No change to the weights.** With `keep_ratio = 1` the merged path is the
model's own forward. On a random tiny `qwen4_exp` checkpoint (sparse
attention active, PLE on) the log-likelihoods are identical, and greedy
generation gives the same tokens. Generation runs a KV-cached decode loop on
the merged sequence. Each of its tokens equals the argmax of the uncached
merged forward (unit test).

**Sparse-attention prior (`qsa`, `--prior-weight`).** Qwen4's QSA indexer
already scores, for every query, blocks of `indexer_compress_ratio` keys,
and attention reads only the top blocks. A photo token's prior is:

1. the indexer score of its block, at one sparse-attention layer
   (`--qsa-layer`; default: the first);
2. normalised per query;
3. averaged over the question tokens.

The pass stops at that layer and scores the blocks itself, without running
the indexer's mask. Its vectorised scores pick exactly the blocks the indexer itself selects, for
every query (unit test on a tiny checkpoint).

- **`--merge-mode qsa`** ranks windows by the prior alone (training-free).
- **`--merge-mode router --prior-weight w`** ranks by
  `logit(router density) + w * log(n * prior)`. The learned density is
  combined with where the model's own sparse attention reads; `n * prior`
  is 1 for a uniform prior.
- **`router-eval --prior-weight w`** applies it to the `router` configurations.

**Where it applies.** The compressor sits on the adapter
(`adapter.visual_compressor`), so every forward uses the merged sequence:
policy generation, policy and reference log-probabilities in GRPO, and
evaluation.

- **Delta-SI scorer.** Always uses the full encoding (`compressor.disabled()`
  together with the frozen base), so the reward measures information in the
  photo, not in its merged form.
- **Token accounting.** Episodes count the language-model input after
  merging.

## 2. Pseudo-labels (inverse distillation)

A token's target is the largest `clip(gain, 0, tau) / tau` over the regions
that cover at least half of its cell. Tokens that no region covers are
unlabelled (masked out of the loss).

| Source | Regions | Coverage |
| --- | --- | --- |
| step-1 `info_gain.jsonl` | every candidate crop (clue, grid, random) with Delta-SI given the photo | the 3x3 grid labels every token |
| GRPO `rollouts.jsonl` (`grpo` with the Delta-SI reward) | every executed zoom with its marginal Delta-SI | only the zoomed boxes |

**Router.** `LayerNorm -> Linear -> GELU -> Linear` on the frozen merged
visual features plus the token's cell centre. The loss is masked soft binary
cross-entropy. Training runs only the vision tower; features can be cached on
disk.

**Validation reports:**

- the loss;
- the token-level rank AUC (label at least 0.5 vs below);
- `kept_mass`: the share of the label mass on tokens the merge plan keeps at
  full detail, per keep ratio, next to the same share for random scores.

## 3. Uncertainty gate

The gate forces the first reply to start with `<answer>` and greedily decodes
the answer. It then takes the entropy (nats) of the predictive distribution
at each answer token, up to `</answer>`. The statistic is the largest of
these entropies. At or below the threshold, the episode ends with that answer
and no zoom.

- **Confident but wrong.** "Visual laziness" (confident and wrong) passes any
  gate. `eval --gate-record` therefore runs the gate and the full episode for
  every image and reports a threshold sweep. For each threshold:
  - the pass rate;
  - the accuracy of passed answers;
  - the share of all images that pass with a wrong answer
    (`confident_wrong_rate`);
  - the accuracy if gated;
  - the prompt and generated tokens if gated: the gate pass on every image
    plus the zoom episode on the images that fail it.

  With `--gate-record` the gate is only recorded, so the summary's token
  totals and latency leave it out. With `--gate-entropy` it is part of the
  method, and the totals and latency include it.

  Pick the threshold on the validation split, then apply it on test with
  `--gate-entropy`.
- **Inference only.** The forced prefix is not a sampled action, so GRPO
  never gates.

## 4. Commands

```bash
COMMON="--gt data/imageo/ground_truth.csv --image-dir data/imageo/images --manifest data/imageo/sample_manifest.csv"
MODEL="--model $QWEN4_PATH --model-key qwen4 --max-memory-gpu 40GiB"
OUT=data/experiments/imageo/zoom

# 1. Router from step-1 Delta-SI (train/val ids from `zoom split`)
python -m infozoom router-distill $COMMON $MODEL \
  --info-gain data/experiments/imageo/info_gain/qwen4/info_gain.jsonl \
  --train-ids $OUT/split/train_ids.csv --val-ids $OUT/split/val_ids.csv \
  --feature-cache $OUT/router_features --output $OUT/router_r0

# 2. Front-end compression only, at matched budgets:
#    full / router merging / random merging / uniform downscaling
python -m infozoom router-eval $COMMON $MODEL --ids $OUT/split/val_ids.csv \
  --router $OUT/router_r0/router.pt --keep-ratios 0.25 0.5 0.75 --output $OUT/router_eval_r0

# 3. Zoom GRPO on merged photo tokens (the scorer keeps the full encoding)
python -m infozoom grpo $COMMON $MODEL --train-ids $OUT/split/train_ids.csv \
  --init-lora $OUT/sft/final --merge-mode router --router $OUT/router_r0/router.pt \
  --keep-ratio 0.5 --output $OUT/grpo_merged

# 4. Inverse distillation round: add the GRPO zooms and their marginal gains
python -m infozoom router-distill $COMMON $MODEL \
  --info-gain data/experiments/imageo/info_gain/qwen4/info_gain.jsonl \
  --rollouts $OUT/grpo_merged/rollouts.jsonl \
  --train-ids $OUT/split/train_ids.csv --val-ids $OUT/split/val_ids.csv \
  --feature-cache $OUT/router_features --output $OUT/router_r1

# 5. Gate calibration on val, then the full method on test
python -m infozoom eval $COMMON $MODEL --ids $OUT/split/val_ids.csv --lora $OUT/grpo_merged/final \
  --merge-mode router --router $OUT/router_r1/router.pt --keep-ratio 0.5 \
  --gate-record --score-gains --output $OUT/eval_val_gate
python -m infozoom eval $COMMON $MODEL --ids <test ids> --lora $OUT/grpo_merged/final \
  --merge-mode router --router $OUT/router_r1/router.pt --keep-ratio 0.5 \
  --gate-entropy <threshold from the sweep> --score-gains --output $OUT/eval_test_full
```

Steps 3 and 4 can alternate: GRPO with the newer router produces new zooms
for the next distillation round. Each round's router, rollouts and manifest
stay in their own directory.

## 5. The four comparison configurations

| Configuration | How to run it |
| --- | --- |
| Uniform full encoding | `eval` on the base model with `--max-zooms 0` (or `router-eval --modes full`) |
| Front-end compression only | `router-eval` (router / random / low-resolution at each keep ratio), or `eval --max-zooms 0 --merge-mode router` |
| Conventional GRPO zoom | `grpo --no-info-reward` |
| Full method | SFT, `grpo --merge-mode router`, distillation rounds, `eval --gate-entropy` |

`fastv`, `visionzip` and `qsa` rank the same windows by attention instead
of the router (training-free, [BASELINES.md](BASELINES.md)).
`random` merging at the same budget is the control that shows whether the
router's choice of tokens matters. `lowres` (the whole photo downscaled to
the same token count) is the uniform-compression baseline.

## 6. Outputs

| File | Content |
| --- | --- |
| `router.pt` | Router weights and configuration (epoch with the lowest validation loss) |
| `router_log.jsonl` | Per epoch: training loss; validation loss, token AUC, kept mass |
| `router_summary.json` | Best epoch, random baseline, data counts, configuration |
| `router-eval/summary.json` | Per configuration: accuracy, gold log-likelihood (and the paired change vs full), image and prompt tokens, latency |
| `router-eval/encoding_rows.jsonl` | One row per image and configuration |
| `eval/summary.json` | Adds `latency_mean_s`, `zoom_*_tokens_mean` and `gate` (pass rate, threshold sweep) |
| `router_features/cache_meta.json` | Model, revision and image budget of the cached float32 features; another model or budget is refused |
| `run_manifest.json` | Includes `visual_merging` (keep ratio, window, mode, router configuration) |

## 7. Status and limits

- **Validation so far.**
  - Unit tests cover labels, merge plans, router training on synthetic
    features, the gate and the sweep.
  - Merged-versus-native equivalence is tested on a random tiny `qwen4_exp`
    checkpoint.
  - The whole loop ran on that checkpoint through the CLI: `info-gain`,
    `router-distill`, `router-eval`, `eval` with merging and the gate,
    `grpo` with merging and the Delta-SI scorer, and a second distillation
    round from its rollouts.
  - Nothing has been trained on the real Qwen4-35B-A3B.
- **Mean merging.** A merged token is the plain mean of its window. No
  attention re-weighting by group size is applied (that would need a
  modified attention kernel).
- **Model support.** Qwen4 (`qwen4_exp`) only, with batch size 1. It is the
  architecture on which the merged forward was checked against the native
  one. The merged path bypasses the model's own forward, so on another model
  anything else that forward does (for example DeepStack injection) would be
  skipped silently. `--merge-mode`, `router-distill` and the `router`, `random`,
  `fastv` and `visionzip` modes of `router-eval` refuse other model keys before loading
  weights. `router-eval` also refuses the `router` mode without `--router`.
- **Decoding.** The merged decode loop applies only temperature and top-p.
  Native comparisons (`eval`, `grpo`, `router-eval`'s `full` and `lowres`
  modes) do the same, so a checkpoint's `top_k` or repetition penalty cannot
  separate the configurations.
- **Serving.** Merging runs in the HF forward. vLLM cannot serve the merged
  model without a custom model runner, so throughput numbers come from the
  HF path; report FLOPs and latency next to token counts.
- **Gate statistic.** The gate uses the model's own token entropies, not a
  calibrated probability. Report its sweep, not only the chosen threshold.
