# Training Data Beyond Geolocation

The zoom policy is evaluated on V*Bench, HR-Bench and InfographicVQA
([BENCHMARKS.md](BENCHMARKS.md)), which are evaluation-only. `train-convert`
writes training sets in the same task JSONL, so `info-gain`, `split`,
`build-sft`, `sft` and `grpo` run on them unchanged, alone or mixed with
geolocation.

## Sources

| `train-convert` | Source | Answer type | Per row |
| --- | --- | --- | --- |
| `viscot` | Visual-CoT (`deepcs233/Visual-CoT`), `metadata/<dataset>_cot_train.jsonl` | `open` | question, short answer and its accepted variants, evidence boxes |
| `geo` | a geolocation GT CSV and its images | `country` | gold country, coordinates |

**Visual-CoT** covers several skills: text and documents (`textvqa`,
`textcap`, `docvqa`, `dude`, `sroie`, `infographicsvqa`), fine-grained
recognition (`cub`, `flickr30k`), general VQA (`gqa`, `v7w`, `openimages`)
and spatial relations (`vsr`). `--datasets` selects among these names, which
are the `dataset` field of the metadata. Images come from the extracted
`cot_images_tar_split` archives, in `cot/<dataset>/<image>`. TextCaps reuses
the TextVQA images. `--image-dir` is that `cot` folder.

What a row becomes:

- **Task.** Every row is an `open` task. The gold is `answer`, and the
  accepted answers are `possible_answers` plus `answer`.
- **Evidence boxes.** The pixel boxes `bboxs` are normalised and stored as
  `target_boxes`. `eval` then reports whether the policy's zooms land on
  the annotated evidence, as it does for V*Bench.
- **Grouping.** Every question about one image shares one `cluster_id`.

**DeepEyes data was not used.** Its training parquet
(`ChenShawn/DeepEyes-Datasets-47k`) has full-sentence answers meant for an
LLM judge. Its fine-grained part uses COCO images. So it is not converted.

## Filters

Every drop is counted in the printed summary.

| Filter | Default | Why |
| --- | --- | --- |
| `split == train` | always | Visual-CoT keeps the source datasets' splits. |
| `--max-answer-words` | 8 | Captions and long answers cannot be scored by exact match or ANLS (0 keeps all). |
| `--max-box-area A` | off | Keeps rows whose evidence (the box enclosing all `bboxs`) covers at most `A` of the image. A small region is where a zoom can help. |
| `--per-dataset N` | off | About `N` rows per dataset. Whole images are drawn, so the questions about one image stay together. Use it to balance the datasets. |
| `--min-scale S` | off | Keeps images with at least `S` times the pixels of the model's image budget (`--model-key`, default `qwen4`: 560 tokens of 32×32 px = 573,440 px). Below 1 the photo is not downscaled at all, so zooming adds no detail. Every row that reaches this check is counted by scale (`scale_0-1`, `scale_1-2`, …, `scale_16+`), with or without the option, so the distribution is visible before choosing `S`. |
| `--exclude F...` | off | Benchmark task JSONL files. A training image with the same bytes as a benchmark image is dropped: file sizes are compared first, then SHA-1. Pass every benchmark you report. |
| `--near-duplicate` | off | With `--exclude`: also drops resized or recompressed copies of a benchmark image (64-bit difference hash within `--max-hash-distance` bits, default 4, and the same aspect ratio within 2%). Counted as `benchmark_near_duplicate`. Crops of a benchmark image are not caught. |
| missing image | always | Counted as `no_image`. |

On the real metadata of eight subsets (35k rows), 3% of rows were longer than
8 words. With `--max-box-area 0.05`, 44% of the remaining rows were dropped. Nearly all CUB
and most VSR rows were among them, because their evidence is the whole bird
or object pair.

## Splits and mixing

- **Split.** `split` groups samples that have coordinates by geographic
  cell, as before. It groups the other samples by `cluster_id`, so the
  questions about one image never fall on both sides. The report gives
  per-source train and validation counts and `sample_cluster_overlap`, which
  must be 0.
- **Mixing.** `--samples` takes several JSONL files, and an `image_id` must be
  unique across them. A source is the row's `source`, or `geo` for a
  geolocation row without one.
- **Source weights.** By default GRPO draws images uniformly, so the largest
  source dominates. `grpo --source-weights geo=1 viscot_textvqa=0.5 ...`
  first draws a source with these weights, then the next image of that
  source; every image of a source is used once per pass. Every source in the
  training set must have a weight, and a weight of 0 leaves a source out.
  Each step's `train_log.jsonl` line records the sources drawn, and every
  rollout records its source.
- **Held-out guard.** A mix that contains geolocation rows again needs the
  im2gps3k held-out file. A set without geolocation rows does not.

## Commands

```bash
# Training sets
python -m infozoom train-convert viscot --root data/viscot/metadata \
  --image-dir data/viscot/cot --output data/train/viscot.jsonl \
  --datasets textvqa docvqa infographicsvqa dude sroie gqa v7w \
  --max-box-area 0.1 --per-dataset 5000 --near-duplicate \
  --exclude data/tasks/vstar.jsonl data/tasks/hrbench_4k.jsonl \
            data/tasks/hrbench_8k.jsonl data/tasks/infovqa_val.jsonl
python -m infozoom train-convert geo --root data/imageo/ground_truth.csv \
  --image-dir data/imageo/images --manifest data/imageo/sample_manifest.csv \
  --output data/train/imageo.jsonl

# Split the mix, then Delta-SI rows, cold start and GRPO as in ZOOM_TRAINING.md
python -m infozoom split --samples data/train/imageo.jsonl data/train/viscot.jsonl \
  --output-dir data/experiments/zoom/mix_split
python -m infozoom info-gain --samples data/train/imageo.jsonl data/train/viscot.jsonl \
  --ids data/experiments/zoom/mix_split/train_ids.csv --generate --steps 2 ...
python -m infozoom build-sft --samples data/train/imageo.jsonl data/train/viscot.jsonl \
  --info-gain .../info_gain.jsonl --train-ids data/experiments/zoom/mix_split/train_ids.csv \
  --output data/experiments/zoom/sft_rows.jsonl
python -m infozoom grpo --samples data/train/imageo.jsonl data/train/viscot.jsonl \
  --train-ids data/experiments/zoom/mix_split/train_ids.csv \
  --source-weights geo=1 viscot_textvqa=1 viscot_docvqa=1 viscot_infographicsvqa=1 \
                   viscot_dude=0.5 viscot_sroie=0.5 viscot_gqa=1 viscot_v7w=1 \
  --model "$QWEN4_PATH" --model-key qwen4 --init-lora .../sft/final --output ...
```

## Difficulty selection

A GRPO group teaches only when its episodes earn different rewards. `select`
reads `info-gain` rows made with `--generate` and keeps the images worth
rollouts. The output is an ids CSV for `grpo --train-ids`, plus a
`.report.json` with counts per kind and source.

| Kind | Rule (defaults) | Kept |
| --- | --- | --- |
| `zoom` | a crop raises the gold log-likelihood by at least `--gain-min 0.05`, and the photo alone is not confidently right | all |
| `easy` | right with the photo alone and `p_gold >= --p-easy 0.9` | `--keep-easy 0.25` of them; with the cost term they teach not to zoom |
| `hopeless` | wrong with the photo, wrong with the top crop, and no crop reaches the gain threshold | none |
| `uncertain` | everything else | all |

- **`p_gold`.** The probability of the whole gold answer with the photo
  alone, `exp(base.logp_sum)`.
- **Unusable rows.** Rows that are invalid or lack the generation check are
  dropped and counted.
- **A proxy.** The greedy answers stand in for GRPO's sampled ones, so this
  filters out wasted rollouts; it does not predict flat groups exactly.

```bash
python -m infozoom select --info-gain .../info_gain.jsonl \
  --train-ids data/experiments/zoom/mix_split/train_ids.csv \
  --output data/experiments/zoom/grpo_ids.csv
```

## Not covered

- **Image resolution.** Visual-CoT images are mostly at most about 1000 px on
  the long side. Documents and infographics are the exception. Two steps
  follow from this:
  - `--min-scale` keeps the large-image part of the mix, where zooming adds
    detail (for example `--min-scale 2` for documents and infographics).
    Read the `scale_*` counts of a run without it first.
  - V*Bench and HR-Bench 4K/8K are reported as out-of-distribution tests:
    their images are far larger than any training image. The paper says so.
    No separate high-resolution training set is used.
- **Untested folders.** Only the metadata format was checked against the
  real files. The image folders follow the Visual-CoT README. The
  `flickr30k`, `gqa`, `v7w`, `openimages` and `textcap` metadata and the
  `cot/v7w` folder have not been checked against the real files. A wrong
  folder shows up as `no_image` in the summary.
