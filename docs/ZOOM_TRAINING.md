# Zoom-in Post-training with a Delta-SI Reward

Step 2 of the information-gain plan. A policy learns when and where to zoom
before naming the country. The reward pays for correct answers and for crops
that add information, and charges for the image tokens the crops use. Step 1
([INFO_GAIN.md](INFO_GAIN.md)) must pass its gates first: the reward relies
on Delta-SI meaning something.

Everything runs through `python -m infozoom` on a local Hugging Face model
with LoRA (`pip install -e .`). The target model is
**Qwen4-35B-A3B** (`--model-key qwen4`). The code is model-agnostic, so other
adapters work too.

Qwen4-specific points (see [INFO_GAIN.md](INFO_GAIN.md) §5 and run the probe
first):

- **Trained layers.** LoRA trains the Gated DeltaNet (`linear_attn`) and
  sparse-attention (`self_attn`) projections. The PLE n-gram lookups, the
  sparse-attention indexer, the 3-D MoE expert tensors and the vision tower
  stay frozen.
- **Attention backend.** The sparse attention supports only `eager` and
  `sdpa`. Training uses `sdpa`; white-box extraction uses `eager`.
- **Memory.** About 70 GB of bf16 weights plus activations. Use
  `--max-memory-gpu` to spread the model over all visible GPUs. Gradient
  checkpointing is on.
- **Use Qwen4's own step-1 rows.** The cold-start rows must come from Qwen4's
  own `info-gain` run. "The photo alone is answered correctly" and "the top
  crop fixes it" are facts about the model being trained.

## 1. Episode protocol

- **First turn.** The policy sees the full photo and the prompt
  (`infozoom.protocol.AGENT_PROMPT`).
- **Replies.** Each reply holds one action:
  - `<zoom>[x1, y1, x2, y2]</zoom>`: fractions of the original photo, so
    every crop is comparable with the Delta-SI crops;
  - `<answer>country</answer>`; for benchmark tasks an option letter or a short answer (see [BENCHMARKS.md](BENCHMARKS.md)).
- **Zoom results.** A zoom returns the crop as a new user turn: the image
  first, then the remaining budget. A crop is cut from the original-resolution
  image (minimum side 0.1) and encoded with the model's usual image budget.
- **Budget.** At most `--max-zooms` zooms (default 3), so an episode has at
  most `max_zooms + 1` turns.
- **Bad replies.**
  - An invalid reply costs a turn and gets a correction message.
  - A zoom after the budget is spent counts as invalid.
  - No answer by the last turn is a truncation, scored as wrong.
- **Placeholder tokens.** Image and video placeholder tokens are suppressed
  during generation and masked out of the training log-probabilities. A
  generated placeholder would break the replayed forward pass.

## 2. Reward

```
R = 1[correct]
  + lambda_info * sum_k clip(dSI(c_k | c_<k), 0, tau)
  - lambda_cost * (image tokens of the crops / image tokens of the photo)
  - invalid_penalty * (invalid replies + truncation)
```

- **Accuracy term.** The answer counts as correct only when it names
  exactly the gold country (aliases such as "USA" resolve). A substring match
  would pay for listing several countries ("France or Belgium") or for a
  longer name ("South Sudan" for Sudan). On benchmark tasks it is 0/1 for
  the option letter and ANLS for open answers ([BENCHMARKS.md](BENCHMARKS.md)).
- **Delta-SI term.** It is the step-1 quantity, computed from the gold
  country and the fixed info-gain question. It is a training-only,
  privileged signal.
- **Frozen scorer.** The scorer is the base model with LoRA disabled, so the
  policy cannot raise the term by changing its own likelihoods.
- **Marginal gains.** Each zoom is scored given the crops before it. A second
  look at content already shown earns nothing but still costs tokens.
- **Cost from real token counts.** The cost uses the scorer's image token
  counts, so a small crop that the processor encodes with fewer tokens costs
  less.
- **Ablation.** `--no-info-reward` keeps only accuracy, cost and the invalid
  penalty. This is the "conventional GRPO zoom" configuration.

## 3. Algorithm

- **Groups.** Each step takes `--images-per-step` images and samples
  `--group-size` episodes per image. Advantages are the reward minus the
  group mean, divided by the group std (`--advantage-scale none` for
  Dr. GRPO). Groups with equal rewards carry no signal and are skipped.
- **Per-turn training samples.** Each assistant turn is one training sample.
  Its context is rebuilt from the stored messages and crops of that turn with
  the same chat template, so templates that rewrite history (reasoning
  blocks) cannot shift the context. All tokens of an episode share its
  advantage.
- **Loss.** The clipped surrogate with an asymmetric clip
  (`--clip-low 0.2 --clip-high 0.28`) plus an optional k3 KL penalty to the
  frozen base (`--beta`). It is averaged over all generated tokens of the
  step. With one update per batch of on-policy rollouts the ratio is 1. With
  vLLM rollouts (`--rollout-engine vllm`, [SERVER.md](SERVER.md)) each token
  is also weighted by the truncated importance ratio
  `min(pi_train / pi_vllm, --tis-cap)`.
- **What trains.** LoRA on the language model's attention projections only.
  - Trained: full and sparse attention `q/k/v/o_proj`, and linear-attention
    `in_proj_qkv`, `in_proj_z`, `out_proj`.
  - Frozen: the vision tower, sparse-attention indexers, PLE lookups and MoE
    expert tensors.
  - Override with `--lora-targets` (a regex over module names).
- **Sampling.** Rollouts sample from the policy's own distribution, with
  only `--temperature` and `--top-p` applied. The checkpoint's
  generation_config (Qwen ships `top_k=20`, some checkpoints a repetition
  penalty) is not applied, because the loss treats the tokens as samples of
  the policy. The behavioral audit keeps the checkpoint defaults.
- **Memory and attention.** Gradient checkpointing is on by default. Use
  `--max-memory-gpu` to spread a large model over GPUs. Attention defaults to
  `sdpa`.

## 4. Data and splits

Training needs only an image and its task: a gold country, or a question
with its answer for the training sets of [TRAINING_DATA.md](TRAINING_DATA.md)
(Visual-CoT, mixable with geolocation through several `--samples` files and
`grpo --source-weights`). The guards below keep the evaluation clean:

- **Held-out guard.** `split`, `build-sft`, `sft` and `grpo` refuse any image
  of the im2gps3k held-out set (`--holdout-gt`, default
  `$INFOZOOM_DATA_ROOT/im2gps3k/ground_truth.csv`) and every
  evaluation-only benchmark sample unless `--allow-holdout` is passed for a deliberate ablation. A missing
  held-out file is an error, not an empty set.
- **Cluster split.** `split` assigns whole 0.5° geographic cells to train or
  validation and reports exact, cluster and 5 km overlap. Samples without
  coordinates are grouped by `cluster_id` (one image with all its questions).
- **Train ids for SFT.** `build-sft` uses only `--train-ids`, so no
  validation image reaches the cold start.
- **Evidence for SFT.** `build-sft` needs info-gain rows made with
  `--generate`. It refuses rows without the base and top-crop answers.

IMAGEO and GLDv2 are also used as evaluation sets elsewhere. Training on a
split of them changes their role for that model, so report it.

## 5. Commands

```bash
# 0. Split (example: IMAGEO)
python -m infozoom split --gt data/imageo/ground_truth.csv \
  --image-dir data/imageo/images --manifest data/imageo/sample_manifest.csv \
  --output-dir data/experiments/zoom/imageo_split

# 1. Cold start from step-1 rows ("glance -> zoom -> answer")
python -m infozoom build-sft --gt data/imageo/ground_truth.csv \
  --image-dir data/imageo/images --manifest data/imageo/sample_manifest.csv \
  --info-gain data/experiments/imageo/info_gain/qwen4/info_gain.jsonl \
  --train-ids data/experiments/zoom/imageo_split/train_ids.csv \
  --output data/experiments/zoom/sft_rows.jsonl \
  --export-dir data/experiments/zoom/sft_export      # optional: messages+images for ms-swift / LLaMA-Factory

python -m infozoom sft --gt ... --image-dir ... --manifest ... \
  --model "$QWEN4_PATH" --model-key qwen4 --max-memory-gpu 40GiB \
  --data data/experiments/zoom/sft_rows.jsonl --output data/experiments/zoom/sft --epochs 1

# 2. GRPO
python -m infozoom grpo --gt ... --image-dir ... --manifest ... \
  --model "$QWEN4_PATH" --model-key qwen4 --max-memory-gpu 40GiB \
  --train-ids data/experiments/zoom/imageo_split/train_ids.csv \
  --init-lora data/experiments/zoom/sft/final \
  --output data/experiments/zoom/grpo --steps 200 --group-size 8

# 3. Evaluate (base model: omit --lora)
python -m infozoom eval --gt ... --image-dir ... --manifest ... \
  --model "$QWEN4_PATH" --model-key qwen4 --max-memory-gpu 40GiB \
  --ids data/experiments/zoom/imageo_split/val_ids.csv \
  --lora data/experiments/zoom/grpo/final --score-gains --output data/experiments/zoom/eval_grpo
```

The cold-start rules (`infozoom.sft_data.plan_actions`), with gain
threshold 0.05:

- **Direct answer.** The photo alone is answered correctly and the best crop
  gains less than the threshold.
- **Zoom, then answer.** Zoom on the greedy crops whose marginal gain reaches
  the threshold, then give the gold answer. This needs evidence that zooming
  helps: the top crop was answered correctly, or the photo already was.
- **Skip.** Images with no informative crop and a wrong answer are skipped,
  so the cold start does not teach guessing.

## 6. Outputs

| File | Content |
| --- | --- |
| `train_log.jsonl` | Per step: sources drawn, mean reward, accuracy, mean accuracy reward (`score_mean`; ANLS for open answers), zoom rate, mean zooms, effective zoom rate (share of zooms with positive marginal gain), mean gain and cost, invalid rate, flat groups, loss, KL, gradient norm; with `--rollout-engine vllm` also `tis_mean`, `rollout_logp_gap`, `prompt_mismatch` ([SERVER.md](SERVER.md)) |
| `rollouts.jsonl` | Every episode: source, turns, actions, boxes, answer, reward breakdown |
| `checkpoint-N/`, `final/` | LoRA adapters |
| `eval/episodes.jsonl` | Every episode, with its source, score and token cost (`prompt_tokens`, `generated_tokens`; an applied gate pass included) |
| `eval/summary.json` | Accuracy, zoom rate, effective zoom rate, cost, invalid rate, generated and prompt tokens (with an applied gate, its pass included; `zoom_*_tokens_mean` without it), latency, gate |
| `run_manifest.json` | Arguments, model fingerprint, configs |

The four comparison configurations of the plan map onto these commands
(the same-base baselines are in [BASELINES.md](BASELINES.md)):

| Configuration | How to run it |
| --- | --- |
| Uniform full encoding | `eval` on the base model with `--max-zooms 0` |
| Front-end compression only | `router-eval`, step 3 ([ROUTER_DISTILL.md](ROUTER_DISTILL.md)) |
| Conventional GRPO zoom | `grpo --no-info-reward` |
| Full method | SFT, `grpo --merge-mode router`, router distillation, `eval --gate-entropy` ([ROUTER_DISTILL.md](ROUTER_DISTILL.md)) |

`pareto` puts these runs on one token-accuracy plane, per benchmark:

```bash
python -m infozoom pareto --output data/experiments/zoom/pareto \
  --run full=data/experiments/zoom/eval_base0 merge=data/experiments/zoom/router_eval \
        grpo=data/experiments/zoom/eval_grpo_acc ours=data/experiments/zoom/eval_ours
```

- **Points.** Each `eval` directory gives one point. A run made with
  `--gate-record` also gives one point per gate threshold (`ours@gate<=t`):
  the gate answer where the gate passes, else the zoom episode, with the
  gate pass paid on every image. Each `router-eval` directory gives one
  point per encoding (`merge/router@0.5`, ...).
- **Axes.** The x-axis is the mean input tokens per image over all turns
  (`--tokens total` adds generated tokens; `router-eval` has no generated
  count). The y-axis is the mean `score` (ANLS for open answers, HR-Bench
  cycle-averaged), or `correct` with `--metric correct`.
- **Intervals and front.** Intervals are 95% bootstrap intervals over
  images. `on_front` marks the points no other point beats on both axes.
- **Comparability.** Points of one benchmark must cover the same images;
  `same_images` and a printed warning show when they do not.
- **Output.** `pareto.json` and `pareto.csv`. No plot is drawn; the CSV is
  meant for the paper's own figure.

## 7. Status and limits

- **Validation so far.** Unit tests use scripted and toy policies; a GRPO run
  on the toy policy learns to zoom only when Delta-SI pays for it. The full
  pipeline (rollout, SFT, GRPO update with KL, frozen Delta-SI scorer) also ran
  on random tiny Qwen3-VL and Qwen4 (`qwen4_exp`) checkpoints. The Qwen4 run
  exercised the sparse-attention path, the PLE layer and the LoRA target set.
  Nothing has been trained on the real Qwen4-35B-A3B.
- **Throughput.**
  - By default rollouts use HF `generate`, one episode at a time.
  - The transformers `qwen4_exp` sparse-attention indexer loops over queries
    in Python. InfoZoom replaces it with a batched indexer by default (same
    masks; [INFO_GAIN.md](INFO_GAIN.md) §5), so this loop no longer dominates
    long prefills. Its speed on the real checkpoint is not measured yet.
  - `--rollout-engine vllm` samples all episodes of a step concurrently on a
    vLLM server and hot-loads the LoRA ([SERVER.md](SERVER.md)). It is tested
    against a fake server only, and it cannot be combined with
    `--merge-mode`.
- **Single trainer process.** No data parallelism: one bf16 copy of
  Qwen4-35B-A3B needs all four 48 GB GPUs. The model is split over the
  visible GPUs with `device_map="auto"`.
