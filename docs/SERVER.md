# Training on the Two Servers (4×L20 + 4×RTX 4090)

Qwen4-35B-A3B is a mixture-of-experts model: about 3B parameters are active
per token, but all 35B must be resident.

| Weights | Size | Fits on |
| --- | --- | --- |
| bf16 | ~70 GB | 4×L20 (4×48 GB); 4×4090 (4×24 GB) with little KV cache left |
| FP8 | ~35 GB | 4×4090 with room for KV cache |

One copy of the weights spans all four GPUs of either machine. Replicating
the model per GPU (data parallelism) is therefore not possible. The work is
split by machine instead:

| Machine | Role | What runs |
| --- | --- | --- |
| 4×L20 | trainer | `python -m infozoom grpo`: LoRA policy, gradient step, frozen Delta-SI scorer (the same weights with LoRA disabled). The model is split over the 4 GPUs (`device_map="auto"`, layer by layer). |
| 4×4090 | sampler | `vllm serve`, tensor parallel over 4 GPUs. It samples every episode of a step concurrently and hot-loads the LoRA after each update. |

Without the second machine everything also runs on the L20 machine with
`--rollout-engine hf` (the default). That is slow: HF `generate`, one
episode at a time.

## 0. First-run checklist

Run these in order before any training; [PILOT_RUNBOOK.md](PILOT_RUNBOOK.md) runs them as part of a small end-to-end pilot. Each step settles something that
local tests on tiny checkpoints cannot. Keep the JSON outputs under
`data/experiments/probes/`; they decide the flags of later runs.

1. **Architecture probe** (L20 machine; meta device, no GPU):

   ```bash
   python scripts/probe_model_architecture.py --model-key qwen4 --instantiate \
     --output data/experiments/probes/qwen4_architecture.json
   ```

   - Check `sparse_attention` (indexer budget and compress ratio) and the
     layer mix ([INFO_GAIN.md](INFO_GAIN.md) §5).
   - Check `per_layer_embedding`: `ple_layer_ids`, `ngram_vocab_size_base`
     and `ple_embed_dim`.
2. **PLE offload decision.** The tables hold about
   `ngram_vocab_size_base x ple_embed_dim` entries per PLE part.
   - If they are larger than a few GB, add `--ple-offload` to every HF
     command (`info-gain`, `sft`, `grpo`, `eval`, `router-distill`).
   - The manifest of the first run records `ple_offloaded_bytes`; compare it
     with the estimate.
3. **QSA indexer timing and spot check** (one photo, any short question):

   ```bash
   python scripts/bench_qsa_indexer.py --model "$QWEN4_PATH" --image photo.jpg \
     --max-memory-gpu 40GiB
   ```

   - It times one prefill with the transformers loop and with the batched
     indexer, and exits 0 only when the log-probabilities are identical.
   - If the indexer source does not match the checked version, it exits 1
     with `unchecked transformers indexer source`. The batched indexer then
     stays off (`qsa_indexer: original` in manifests), which is correct but
     slow. Check that transformers is 5.16.1, or compare the new source
     with `infozoom/qsa_fast.py` before raising `CHECKED_SOURCE_SHA1`.
   - Use `--exact-indexer` on later runs only if this check fails.
4. **vLLM probe** (section 1 below). It must pass before
   `--rollout-engine vllm`. If it cannot pass, train with
   `--rollout-engine hf`.
5. **Full benchmark conversions** ([BENCHMARKS.md](BENCHMARKS.md)). Record
   `samples` and the drop counts that each converter prints. Expected sizes:

   | Task file | Rows | Note |
   | --- | --- | --- |
   | `vstar.jsonl` | 191 | 115 + 76 |
   | `hrbench_4k.jsonl`, `hrbench_8k.jsonl` | 800 each | images are written once per distinct image |
   | `infovqa_val.jsonl` | about 2,801 (on 500 images) | the published validation size |

   A different count is either a different release or a converter problem.
   Find out which before evaluating.
6. **Visual-CoT images.**
   - Run `train-convert viscot` with every dataset you plan to use, once
     without `--min-scale`.
   - `no_image` must be 0, or the folders differ from the README
     ([TRAINING_DATA.md](TRAINING_DATA.md), "Untested folders").
   - The `scale_*` counts show how many images are larger than the image
     budget; choose `--min-scale` from them.
   - Then convert with `--exclude` (all four task files) and
     `--near-duplicate`. Record `benchmark_image` and
     `benchmark_near_duplicate`.
7. **Gates** ([INFO_GAIN.md](INFO_GAIN.md) §4). Run `info-gain --clues` on
   200 images and check the three gates before step-2 training.

## 1. Check the server once

On the 4090 machine (vLLM installed; the model at `$QWEN4_PATH`):

```bash
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
vllm serve "$QWEN4_PATH" --served-model-name qwen4 \
  --tensor-parallel-size 4 --dtype bfloat16 \
  --enable-lora --max-lora-rank 16 --max-loras 2 \
  --limit-mm-per-prompt '{"image": 4}' --max-model-len 16384 \
  --generation-config vllm --gpu-memory-utilization 0.92 \
  --host 0.0.0.0 --port 8000
```

- **`--max-loras 2`** keeps the newest adapter and the one before it
  loaded.
- **`--max-lora-rank`** must be at least `grpo --lora-rank`.
- **`--limit-mm-per-prompt`** covers the photo plus `--max-zooms` crops.
- **`--generation-config vllm`** keeps the checkpoint's sampling defaults
  out. The client also sets every sampling parameter explicitly.
- **If bf16 leaves too little KV cache**, try `--quantization fp8`. FP8
  widens the gap between the trainer's and the sampler's probabilities.
  The importance weight below corrects for that gap; watch
  `rollout_logp_gap`.
- **4090s have no NVLink or P2P**, so tensor parallelism communicates over
  PCIe. If NCCL hangs at start, set `NCCL_P2P_DISABLE=1`.

Then, from the L20 machine (only the processor is loaded, unless
`--compare-logprobs` is given):

```bash
python -m infozoom vllm-probe --vllm-url http://gpu4090:8000 \
  --model "$QWEN4_PATH" --model-key qwen4 \
  --lora /shared/infozoom/sft/final --compare-logprobs
```

It prints a JSON report and exits 0 only when every check passes:

| Check | Meaning |
| --- | --- |
| `model_served` | the server answers and serves the model |
| `prompt_tokens_match`, `prompt_ids_match` | for a one-image turn and a two-image (crop) turn, the server's prompt is token for token the one the trainer replays: same chat template, image budget and image tokens |
| `eos_kept_on_stop` | a reply that stopped at EOS includes the EOS token, so the policy learns to stop |
| `logprobs_returned` | sampled token ids and log-probs come back (`return_tokens_as_token_ids`) |
| `lora_hot_load` | the SFT LoRA (all target modules, including linear attention) loads at run time |
| `logprob_gap` (with `--compare-logprobs`) | mean and max absolute log-prob difference between the HF model and the server on the server's samples |

Unknowns the probe settles:

- whether the installed vLLM supports `qwen4_exp`;
- whether it accepts LoRA on the linear-attention projections;
- whether it honours `mm_processor_kwargs` for the image budget. If it does
  not, `prompt_tokens_match` fails; start the server with
  `--mm-processor-kwargs '{"min_pixels": 1, "max_pixels": 573440}'`
  (560 tokens × 32²).

If LoRA fails only on linear attention, train with
`--lora-targets '.*language_model.*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)'`,
and run the probe again with an adapter trained on that target set.

## 2. GRPO with vLLM rollouts

```bash
python -m infozoom grpo --samples data/train/geo.jsonl data/train/viscot.jsonl \
  --train-ids splits/train_ids.csv --model "$QWEN4_PATH" --model-key qwen4 \
  --init-lora runs/sft/final --output runs/grpo \
  --rollout-engine vllm --vllm-url http://gpu4090:8000 \
  --vllm-sync-dir /shared/infozoom/lora_sync \
  --images-per-step 16 --group-size 8 --steps 300
```

What one step does:

1. **Sync.** At the start of every `--sync-every` steps (default 1) the
   LoRA is saved and hot-loaded on the server under a fresh name.
2. **Sampling.** All `images-per-step × group-size` episodes run
   concurrently on the server (`--rollout-workers`; by default all of them).
3. **Delta-SI rewards** are computed on the L20 machine with the frozen
   base.
4. **Update.** Each turn is replayed on the trainer, and the loss weights
   each token by `min(pi_train / pi_vllm, --tis-cap)` (truncated importance
   sampling, Yao et al. 2025). The trainer and sampler differ in kernels and
   precision, and with `--sync-every > 1` the sampler also lags.

Moving the LoRA between machines:

- **Shared file system.** `--vllm-sync-dir` on a mount both machines see,
  for example NFS. If the server mounts it at another path, pass
  `--vllm-remote-dir`.
- **No shared file system.** Copy each snapshot with
  `--vllm-sync-command 'rsync -a {local}/ gpu4090:{remote}/'`, and pass
  `--vllm-remote-dir` with the server-side directory.

Each step's `train_log.jsonl` line adds:

| Field | Healthy value |
| --- | --- |
| `tis_mean` | close to 1; far below 1 means many tokens hit the cap or the engines disagree |
| `rollout_logp_gap` | mean absolute log-prob gap; it should stay roughly constant over training |
| `prompt_mismatch` | 0. A non-zero count means the server built a different prompt than the trainer replays: stop and re-run the probe |

## 3. What does not use vLLM

- **`grpo --merge-mode router`**, the full method with token merging.
  - vLLM cannot run the merged forward, so `--rollout-engine vllm` refuses
    `--merge-mode`.
  - These runs use HF rollouts on the L20 machine. Merging shortens the
    prompts, which partly offsets the slower sampler.
  - Running the router inside vLLM would need a custom vLLM model
    implementation. That is not done.
- **Delta-SI scoring, SFT, `info-gain`, `router-distill` and `eval`** run on
  HF models. With `CUDA_VISIBLE_DEVICES`, independent jobs (for example
  `info-gain` shards and `eval` runs) can use the 4090 machine whenever the
  vLLM server is not running. In bf16 a single job needs all four 4090s
  (`--max-memory-gpu 22GiB`).
- **PLE tables.** If the probe reports large PLE n-gram tables, add
  `--ple-offload` to the HF commands. The tables then stay in CPU memory
  and do not count against the GPU budget above.

## 4. Status

- **Tested without vLLM.** The client, LoRA sync, concurrent rollouts,
  importance weighting and probe are tested against a fake of the vLLM HTTP
  API in `tests/test_vllm_rollout.py`. A toy GRPO run through it learns as
  the HF path does: importance weight 1 when the sampler matches.
- **Image transfer.** Images go as lossless PNG data URLs, encoded once per
  image and step. High-resolution photos make large requests; that is the
  price of identical pixels on both sides.
- **Not yet run against a real server.** Run the probe before the first
  run.
- **First run.** Follow section 0 in order.
