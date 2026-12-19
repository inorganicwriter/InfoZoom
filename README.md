# InfoZoom

Information-gain guided zoom-in post-training for multimodal LLMs, on
**Qwen4-35B-A3B**.

A policy learns when and where to zoom into a high-resolution image before it
answers. The training signal is the crop information gain Delta-SI: the
change in the teacher-forced log-likelihood of the gold answer when a crop is
added to the context. A router merges low-information visual tokens, and an
uncertainty gate lets confident samples answer in one pass.

## Components

| Step | What | Doc |
| --- | --- | --- |
| 1 | Delta-SI (and closed-set dH) of clue, grid and random crops; validation gates | [docs/INFO_GAIN.md](docs/INFO_GAIN.md) |
| 2 | Zoom/answer protocol, SFT cold start, budget-aware GRPO with a marginal Delta-SI reward | [docs/ZOOM_TRAINING.md](docs/ZOOM_TRAINING.md) |
| 3 | Information-density router, visual token merging, uncertainty gate, inverse distillation | [docs/ROUTER_DISTILL.md](docs/ROUTER_DISTILL.md) |
| - | Answer types (country, multiple choice, open) and benchmarks (V*Bench, HR-Bench 4K/8K, InfographicVQA) | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| - | Training sets beyond geolocation (Visual-CoT), mixing and source weights | [docs/TRAINING_DATA.md](docs/TRAINING_DATA.md) |

## Install

```bash
pip install -e ".[analysis,dev]"
```

Qwen4 (`qwen4_exp`) needs transformers 5.14 or later.

## Commands

```bash
python -m infozoom bench-convert ...   # benchmark -> task JSONL
python -m infozoom train-convert ...   # training set (Visual-CoT, geolocation) -> task JSONL
python -m infozoom info-gain ...       # Delta-SI rows (info_gain.jsonl)
python scripts/analyze_info_gain.py ...  # validation gates
python -m infozoom split ...           # cluster-level train/val split
python -m infozoom build-sft ...       # cold-start trajectories
python -m infozoom sft ...
python -m infozoom grpo ...
python -m infozoom eval ...
python -m infozoom router-distill ...
python -m infozoom router-eval ...
python scripts/probe_model_architecture.py --model-key qwen4 --instantiate
```

## Data

A geolocation dataset is a GT CSV (`image_id`, `latitude`, `longitude`,
`country`, optional `landmark_id`) and an image directory (`--gt`,
`--image-dir`), optionally with a manifest (`file_name` / `relative_path`).
A benchmark is a task JSONL from `bench-convert` (`--samples`), with a
question, options or accepted answers and the gold answer per sample (see
[docs/BENCHMARKS.md](docs/BENCHMARKS.md)). `train-convert` writes training sets
in the same format (Visual-CoT, or a geolocation GT CSV); `--samples` takes
several files to mix them (see [docs/TRAINING_DATA.md](docs/TRAINING_DATA.md)). Clue boxes for `info-gain --clues` are a
JSONL file with one row per image (see [docs/INFO_GAIN.md](docs/INFO_GAIN.md)).

The held-out test set (im2gps3k) is never trained on: training commands
refuse any image of `--holdout-gt` (default
`$INFOZOOM_DATA_ROOT/im2gps3k/ground_truth.csv`, or `$INFOZOOM_HOLDOUT_GT`),
and a missing file is an error. Benchmark samples are evaluation-only:
training commands refuse them too.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `INFOZOOM_DATA_ROOT` | Data root (default `./data`) |
| `INFOZOOM_HOLDOUT_GT` | Held-out GT CSV |
| `INFOZOOM_<KEY>_IMAGE_TOKEN_BUDGET` | Image token budget override per model key |
| `INFOZOOM_<KEY>_REVISION` | Pinned model revision recorded in run manifests |

## Status

All components are unit-tested and have run end to end on random tiny
`qwen4_exp` checkpoints. Nothing has been trained on the real
Qwen4-35B-A3B yet. The benchmark converters are tested on fixtures and the
V*Bench question file; they have not been run on the full HR-Bench and
InfographicVQA downloads. The Visual-CoT converter is tested on fixtures
and on the real metadata files; it has not been run on the extracted images.
Not implemented: a ZoomBench converter, a high-resolution training set, the
token-accuracy Pareto summary across the four configurations, a
sparse-attention prior for the router, white-box attention in the cold start,
hard-example selection for GRPO, and PLE offloading.

## Tests

```bash
pytest -q
```
