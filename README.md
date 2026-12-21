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
| 1 | Delta-SI (and closed-set dH) of clue, grid, white-box attention and random crops; validation gates | [docs/INFO_GAIN.md](docs/INFO_GAIN.md) |
| 2 | Zoom/answer protocol, SFT cold start, budget-aware GRPO with a marginal Delta-SI reward | [docs/ZOOM_TRAINING.md](docs/ZOOM_TRAINING.md) |
| 3 | Information-density router with Qwen4's sparse-attention prior, visual token merging, uncertainty gate, inverse distillation | [docs/ROUTER_DISTILL.md](docs/ROUTER_DISTILL.md) |
| - | Answer types (country, multiple choice, open) and benchmarks (V*Bench, HR-Bench 4K/8K, InfographicVQA) | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| - | Training sets beyond geolocation (Visual-CoT), mixing and source weights | [docs/TRAINING_DATA.md](docs/TRAINING_DATA.md) |
| - | Two-machine training (L20 trainer + 4090 vLLM sampler), `vllm-probe` | [docs/SERVER.md](docs/SERVER.md) |
| - | Server pilot run of the whole pipeline (Chinese) | [docs/PILOT_RUNBOOK.md](docs/PILOT_RUNBOOK.md) |
| - | Same-base baselines: random / searched zooms, DeepEyes-style reward, box-supervised SFT, FastV- and VisionZip-style and QSA token ranking | [docs/BASELINES.md](docs/BASELINES.md) |

## Install

```bash
pip install -e ".[analysis,dev,qwen4]"
```

Qwen4-35B-A3B (`qwen4_moe`) needs Python 3.11 and transformers 5.27.1 or
later. The `qwen4` extra installs what the checkpoint's own processor code
imports. Set `USE_HUB_KERNELS=0`, or transformers may download unpinned kernel
code from the Hub at run time.

## Commands

```bash
python -m infozoom bench-convert ...   # benchmark -> task JSONL
python -m infozoom train-convert ...   # training set (Visual-CoT, geolocation) -> task JSONL
python -m infozoom info-gain ...       # Delta-SI rows (info_gain.jsonl)
python scripts/analyze_info_gain.py ...  # validation gates
python -m infozoom split ...           # cluster-level train/val split
python -m infozoom build-sft ...       # cold-start trajectories
python -m infozoom sft ...
python -m infozoom select ...          # GRPO training ids by difficulty
python -m infozoom grpo ...
python -m infozoom eval ...
python -m infozoom router-distill ...
python -m infozoom router-eval ...
python -m infozoom pareto ...          # token-accuracy front across eval / router-eval runs
python -m infozoom judge ...           # LLM fallback for multiple-choice replies (evaluation only)
python -m infozoom vllm-probe ...      # check a vLLM server before --rollout-engine vllm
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
`qwen4_moe` checkpoints. The real checkpoint's configuration has been probed
([docs/INFO_GAIN.md](docs/INFO_GAIN.md) §5), but its weights have not been run
and nothing has been trained on it.

- **Benchmark converters.** Tested on fixtures, the V*Bench question file
  and the first rows of the real `hr_bench_4k.tsv`. They have not been run
  on the full HR-Bench and InfographicVQA downloads.
- **Visual-CoT converter.** Tested on fixtures and on the real metadata
  files; it has not been run on the extracted images.
- **vLLM rollouts and LoRA hot-loading.** Tested against a fake of the vLLM
  API only; run `vllm-probe` on the server first. vLLM 0.35.0 does not
  register `qwen4_moe` and needs a config override
  ([docs/SERVER.md](docs/SERVER.md) §1).
- **PLE offloading, the QSA prior and attention boxes.** Tested on tiny
  checkpoints. The real checkpoint needs `--ple-offload`.

The self-report and attention analyses of Delta-SI are reported by the GLARE
audit, which reads this project's `info_gain.jsonl`; this project uses the
three gates ([docs/INFO_GAIN.md](docs/INFO_GAIN.md) §4).

Not implemented: a ZoomBench converter (no public release to convert) and a
separate high-resolution training set: high-resolution benchmarks are
out-of-distribution tests ([docs/TRAINING_DATA.md](docs/TRAINING_DATA.md)).

## Tests

```bash
pytest -q
```
