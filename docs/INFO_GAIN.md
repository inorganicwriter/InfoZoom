# Crop Information Gain (Delta-SI)

Step 1 of the information-gain plan: measure Delta-SI offline on the existing
datasets and check that it means something before it is used as a training
signal. Nothing here trains a model.

The target model is **Qwen4-35B-A3B** (`--model-key qwen4`). Run the
architecture probe (§5) before the first Qwen4 run.

## 1. Definition

For an image `v`, its gold country `y*`, a fixed question `q` and crops `C`
already shown, the gain of a crop `c` is

```
dSI(c | C) = mean_t log P(y*_t | y*_<t, [v, C, c], q) - mean_t log P(y*_t | y*_<t, [v, C], q)
```

- **Teacher forcing.** One forward pass per condition scores the gold answer
  tokens (`ModelAdapter.answer_logprobs`); only the answer logits are kept.
- **Same text in every condition.** The question text is identical with or
  without crops (`INFO_GAIN_PROMPT`), so only the images change. The answer
  tokens are identical too, so the length normalisation is a constant per
  image.
- **Crops.** A crop is cut from the original-resolution image and encoded
  with the same image budget as the full image. It enters as an extra image
  after the full image (multi-image input, images before the question).
- **Gold answer.** The canonical country name. A short closed answer is used
  instead of coordinates, because the likelihood of a coordinate string does
  not track distance error. On benchmark tasks (`--samples`) the target is the
  gold option letter or the first accepted answer, the question is the task's
  own, and dH runs over all option letters
  ([BENCHMARKS.md](BENCHMARKS.md)).
- **Marginal gain.** With `--steps > 1` the greedy loop adds the best crop and
  rescores the rest given it, so a second crop of content already shown gains
  nothing.
- **Closed-set entropy (`--entropy-candidates K`).** The entropy of the
  distribution over the gold country plus the K most frequent gold countries,
  normalised within that set, for the base image and the top crop. This costs
  K + 1 forward passes per condition.

## 2. Candidate crops

| Source | Boxes | Role |
| --- | --- | --- |
| `clue` | The model's own clue boxes, padded by 10% with a 0.15 minimum side; boxes covering ≥ 90% of the image are skipped | Self-reported regions |
| `random` | `--random-per-clue` boxes with the size of each clue box at uniform positions | Null for the clue boxes ("any extra image helps") |
| `grid` | An `--grid` × `--grid` partition | Unbiased coverage; compared with attention maps |
| `attention` (`--attention-boxes`, Qwen4) | For each `--attention-sides` fraction (default 1/3 and 1/2 of each side), the window of the photo's token grid with the most sparse-attention mass for the question; each also gets `--random-per-clue` size-matched random boxes | White-box candidates: where the model itself reads the photo |

`clue`, `grid` and `attention` crops can be chosen by the greedy steps and by
the generation check. So with `--attention-boxes` the SFT cold start
(`build-sft --info-gain`) zooms on an attention box whenever it has the
largest Delta-SI.

**Attention boxes.** The attention mass is the QSA prior of
[ROUTER_DISTILL.md](ROUTER_DISTILL.md) §1:
- It is read on the full encoding, at the first sparse-attention layer
  (`--qsa-layer`).
- It is computed from the question tokens' indexer scores, which decide
  which key blocks Qwen4's sparse attention reads.

The analysis reports `attention_vs_random`: the Delta-SI of attention boxes
minus their size-matched random boxes, per image. This is the white-box
counterpart of `clue_vs_random`.

Every condition records `n_image_tokens`. A row is marked invalid when a crop
adds no image tokens, for example when a processor drops the second image.

## 3. Running

```bash
# Grid crops only (no clue boxes needed)
python -m infozoom info-gain \
  --gt data/imageo/ground_truth.csv \
  --image-dir data/imageo/images --manifest data/imageo/sample_manifest.csv \
  --model "$QWEN4_PATH" --model-key qwen4 --max-memory-gpu 40GiB \
  --ids data/experiments/imageo/manifests/imageo_core.csv \
  --output data/experiments/imageo/info_gain/qwen4 \
  --generate --steps 2 --limit 200

# With Qwen4's own clue boxes (from a behavioral run that asked for them)
python -m infozoom info-gain \
  --clues data/experiments/imageo/clue_boxes_qwen4.jsonl \
  --gt data/imageo/ground_truth.csv --image-dir data/imageo/images \
  --model "$QWEN4_PATH" --model-key qwen4 --max-memory-gpu 40GiB \
  --output data/experiments/imageo/info_gain/qwen4_clues --generate --steps 2 --limit 200

# With white-box attention boxes (Qwen4's sparse attention; the cold start may pick them)
python -m infozoom info-gain --samples data/train/viscot.jsonl \
  --model "$QWEN4_PATH" --model-key qwen4 --max-memory-gpu 40GiB \
  --attention-boxes --output data/experiments/info_gain/viscot_attn --generate --steps 2
```

- **Clue boxes are optional.** Without `--clues` only grid crops are scored.
  That is enough for the zoom-gain and marginal-step gates and for the
  step-2 cold start. The clue-vs-random gate and the self-report analysis need
  `--clues` with the model's own reported regions: a JSONL file with one row
  per image, `{"image_id": ..., "clues": [{"clue_id": ..., "bbox": [x1, y1, x2, y2], "si": ...}]}`,
  boxes in normalised coordinates and `si` the self-reported importance.
- **Memory.** Qwen4-35B-A3B in bf16 is about 70 GB of weights. Spread it over
  the visible GPUs with `--max-memory-gpu`.

- **Resumable.** `info_gain.jsonl` gets one row per image, and images already
  in it are skipped.
- **Inputs.** `--ids` takes a manifest CSV with an `image_id` column (for
  example the white-box manifest) or a plain list of ids.
- **Cost.** Defaults: 3×3 grid, 2 random boxes per clue, 4–6 clues. That is
  about 25 teacher-forced passes per image, 15 more per extra greedy step, and
  5 short generations with `--generate`. Each crop pass encodes two images.
  `--attention-boxes` adds one prefix pass to the first sparse-attention
  layer, plus up to 2 boxes with their random matches: 6 more crop passes.
- **Gemma 4.** It is served through the same adapter. `INFOZOOM_GEMMA4_IMAGE_TOKEN_BUDGET`
  applies to every image.

Summarise:

```bash
python scripts/analyze_info_gain.py \
  --results data/experiments/imageo/info_gain/qwen4/info_gain.jsonl \
  --output data/experiments/imageo/info_gain/qwen4/summary.json
```

Image-level statistics are averaged within geographic clusters (the
`cluster_id` stored with each row) before cluster bootstrap CIs and
cluster sign-flip tests.

| Key | Question | Statistic |
| --- | --- | --- |
| `clue_vs_random` | Do clue boxes carry more gain than random boxes of the same size? | Mean over images of clue gain minus matched random gain |
| `self_report` | Does the self-reported SI rank clue boxes like their gain? | Within-image Spearman(SI, dSI), images with ≥ 3 clue boxes |
| `attention` | Does white-box attention rank grid cells like their gain? | Within-image Spearman(attention mass, dSI) over grid cells |
| `zoom_gain` | Does the top-gain crop fix answers? | Accuracy of base, top, bottom, highest-SI clue and random crops; paired differences; AUC of the top gain for fixes among base-wrong images |
| `marginal_steps` | Do greedy gains shrink? | Mean chosen gain per step |
| `entropy` | Do dSI and dH agree? | Spearman over images |

A short answer is correct only when its first line names exactly the gold
country (aliases such as "USA" resolve). Lists ("France or Belgium"),
negations and longer names ("South Sudan" for Sudan) do not count.

## 4. Gates before training on Delta-SI

Delta-SI is a usable reward only if all three hold, per model:

1. **Clue boxes beat random boxes.** `clue_vs_random` has a CI above 0. If it
   does not, the gain mostly reflects adding a second image.
2. **The gain predicts answer changes.** `zoom_gain.comparisons.top_minus_random`
   has a CI above 0, and `fix_prediction.auc_top_delta_si` is above 0.5. If
   not, the likelihood signal does not translate into answers.
3. **Gains shrink across steps.** `marginal_steps` decreases from step 1 to
   step 2. If it does not, the marginal definition is not removing repeated
   content.

`self_report`, `attention` and `attention_vs_random` are not gates and are
not results of this project. They are attribution-faithfulness diagnostics:
the GLARE audit reports them, together with the blurring interventions
(necessity) on the same clue boxes, from this `info_gain.jsonl`
(GLARE `scripts/analyze_crop_sufficiency.py`). Here they are a sanity check
only. The InfoZoom paper uses the three gates.

## 5. Qwen4 architecture probe

Qwen4 has not been probed on a real checkpoint yet. Before any Qwen4
run:

```bash
python scripts/probe_model_architecture.py --model-key qwen4 --instantiate \
  --output data/experiments/probes/qwen4_architecture.json
```

- **What it reads.** The checkpoint config, the processor, and, with
  `--instantiate`, the module tree on the meta device. It reads no weights and
  uses no GPU memory.
- **What it reports:**
  - which layers have an attention matrix and which are linear attention;
  - the sparse-attention indexer budget;
  - MoE sizes and an estimate of active parameters;
  - per-layer embedding (PLE) layers;
  - processor options;
  - prompt and image token counts for one and for two images;
  - the attention module the white-box hook would capture.

What the installed transformers (5.16) source shows for the `qwen4_exp`
family. These are checks to run against the real checkpoint config, not
facts about it:

- **Layer mix.** Layers are `linear_attention` (Gated DeltaNet, no attention
  matrix) or `qwen_sparse_attention`. The default config has 30 linear and 10
  sparse layers. The white-box hook can only capture sparse layers, so the
  "last text-attention layer" is the last sparse layer.
- **Sparse attention (QSA).** An indexer selects
  `indexer_budget / indexer_compress_ratio` key blocks per query, plus the
  incomplete tail block. Sequences shorter than `indexer_budget +
  indexer_compress_ratio` keep every block, so attention is dense there.
  Longer ones give block-sparse attention maps with zero attention outside the
  selected blocks. The transformers indexer loops over queries in Python, so
  long prefills are slow. InfoZoom replaces its forward with a batched one
  (`infozoom/qsa_fast.py`), which is on by default and records itself as
  `qsa_indexer` in run manifests:
  - it pools the key blocks once and scores all queries together;
  - its key-block selection, and therefore the attention mask, is that of
    the loop. Queries whose k-th and (k+1)-th block scores are within 1e-4
    are re-scored exactly as the loop does, so batched rounding cannot
    swap blocks;
  - padded or non-causal masks and single-token decoding use the loop;
  - it installs only when the indexer source hash matches the checked
    transformers 5.16.1 source; otherwise the original runs (`qsa_indexer:
    original`);
  - `--exact-indexer` (all model commands, and `info-gain`) keeps the
    original;
  - on the tiny checkpoint a 2,000-token prefill took 7.3 s with the loop
    and 0.17 s batched, with identical outputs.
    `scripts/bench_qsa_indexer.py` times both on the real checkpoint.
- **PLE.** `ple_layer_ids` (1-based, linear-attention layers only) adds hashed
  n-gram embedding lookups (`ngram_vocab_size_base` rows per part) with a
  short convolution. These lookup tables are frozen (never LoRA targets).
  `--ple-offload` (all model commands, and `info-gain`) keeps them in CPU
  memory:
  - the lookups run there, and the rest of the model is placed on the GPUs;
  - on a tiny checkpoint the outputs are identical, and LoRA gradients still
    flow.

  The default config has none; the checkpoint decides. Each table has about
  `ngram_vocab_size_base x ple_embed_dim` entries (4e10 with the defaults),
  so check the probe's PLE report first.
- **MoE.** The default config has 512 experts and 10 active per token.
- **Loader.** `AutoModelForImageTextToText` maps `qwen4_exp` to
  `Qwen4ExpForConditionalGeneration`, which matches the adapter spec, provided
  the checkpoint's `model_type` is `qwen4_exp`.
- **Processor.** transformers has no `qwen4_exp` processor class; the
  checkpoint's processor config decides. The model takes the same inputs as
  Qwen3-VL (`pixel_values`, `image_grid_thw`, `mm_token_type_ids`), and
  InfoZoom sends the Qwen pixel budget (`min_pixels`/`max_pixels`) with thinking
  disabled.

A random tiny `qwen4_exp` checkpoint (2 linear + 2 sparse-attention layers,
MoE, one PLE layer, a 64-token indexer budget so the sparse path runs) went
through the `qwen4` adapter end to end:

- `info-gain` with clue, grid and random crops, greedy marginal steps,
  generation and dH, all valid;
- the white-box hook on the last sparse-attention layer;
- the step-2 pipeline (rollout, LoRA, SFT, GRPO update with KL, frozen
  Delta-SI scorer).
