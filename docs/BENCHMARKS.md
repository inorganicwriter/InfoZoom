# Benchmarks and answer types

InfoZoom runs every command on two kinds of samples:

- **Geolocation**: a GT CSV with gold countries (`--gt`, `--image-dir`).
- **Tasks**: a task JSONL written by `bench-convert` (`--samples`). It holds multiple-choice and open questions.

The zoom protocol, Delta-SI, the reward, the gate and the evaluation are the same for both. Only the question, the answer format and the judge differ.

## Answer types

| Type | Gold answer | Correct | Accuracy reward | Delta-SI target | dH set |
| --- | --- | --- | --- | --- | --- |
| `country` | canonical country | exactly that country (aliases resolve) | 0/1 | country name | `--entropy-candidates` |
| `choice` | option letter | the letter, the letter with its own option text, or the option text alone | 0/1 | gold letter | all option letters |
| `open` | first accepted answer | exact match with any accepted answer after normalisation | ANLS (threshold 0.5) | first accepted answer | none |

For `choice`, these replies are wrong:

- several options ("A or B");
- a letter outside the options;
- a letter with another option's text ("B. rubber" when B is cotton).

**Delta-SI question for non-country tasks.** The task's own text is used: the shared preamble, the question, the lettered options and the standard instruction. The preamble tells the model that later images are crops of the first image. `--prompt-file` only overrides the geolocation question.

**Episode prompt.** The question and options replace "Identify the country". Every correction and last-zoom message names the expected answer format.

## Task JSONL

There is one sample per line. These keys are required:

| Key | Meaning |
| --- | --- |
| `image_id` | unique within the file |
| `image_path` | absolute, or relative to the JSONL file |
| `answer_type` | `country`, `choice` or `open` |
| `gold` | the gold answer |
| `question` | required for `choice` and `open` |
| `choices` | required for `choice` |

These keys are optional:

| Key | Meaning |
| --- | --- |
| `answers` | accepted answers for `open`; defaults to `[gold]` |
| `source` | benchmark name |
| `category` | category within the benchmark |
| `group` | evaluation cycle |
| `target_boxes` | annotated evidence, normalised `[x1, y1, x2, y2]` |
| `cluster_id` | defaults to `image:<image_id>` |
| `eval_only` | marks an evaluation-only sample |

Images that cannot be found are skipped and counted. A duplicate `image_id` or an invalid task stops loading.

**Evaluation-only samples are never trained on.** The converters set `eval_only`, and every training command refuses such samples unless `--allow-holdout` is given. The im2gps3k GT check runs only when geolocation samples are present.

## Converters

```bash
python -m infozoom bench-convert vstar   --root data/vstar_bench --output data/tasks/vstar.jsonl
python -m infozoom bench-convert hrbench --root data/hr_bench/hr_bench_4k.tsv \
    --image-dir data/tasks/hrbench_4k_images --output data/tasks/hrbench_4k.jsonl
python -m infozoom bench-convert hrbench --root data/hr_bench/hr_bench_8k.tsv \
    --image-dir data/tasks/hrbench_8k_images --output data/tasks/hrbench_8k.jsonl
python -m infozoom bench-convert infovqa --root data/infovqa/infographicsVQA_val_v1.0_withQT.json \
    --image-dir data/infovqa/images --output data/tasks/infovqa_val.jsonl
```

### V\*Bench

- **Source:** Hugging Face `craigwu/vstar_bench`, the whole folder.
- **Size:** 191 questions: 115 `direct_attributes` with 4 options and 76 `relative_position` with 2 options.
- **Options and gold letter:** taken from `test_questions.jsonl`. The annotation JSON lists the options in another order, so it is not used for them.
- **Target boxes:** the annotated object boxes (`bbox`, in pixels `x, y, w, h`) become `target_boxes`, normalised by the image size.
- **Not converted:** the `GPT4V-hard` and `OCR` folders are not in `test_questions.jsonl`.

### HR-Bench 4K / 8K

- **Source:** Hugging Face `DreamMr/HR-Bench`, the VLMEvalKit TSV files. They are 1.9 GB and 4.6 GB.
- **Size:** 800 rows each: single-instance (`category` `single`) and cross-instance (`cross`) questions in several cycles (`cycle_category`), each cycle with the options in a different order. Fields are quoted; `csv` reads them as is.
- **Accuracy:** the mean over cycles of the per-cycle accuracy (`group`), as in the official evaluation.
- **Images:** decoded once per distinct image. The released TSV embeds the image again in every cycle, so images are deduplicated by content (SHA-1); a short `image` value (a reference to another row, as in other VLMEvalKit TSVs) is also resolved. All cycles of one image share `cluster_id`. Checked on the first rows of the real `hr_bench_4k.tsv`: 4032x4032 JPEGs, one file per question.
- **Naming:** `source` is `hrbench_4k` or `hrbench_8k`, taken from the file name; `--source` overrides it.

### InfographicVQA

- **Source:** the official question JSON (`data` rows with `questionId`, `question`, `image_local_name`, `answers`) and the image folder.
- **Skipped rows:** rows without answers (the test split).
- **Category:** the question types.
- **Metric:** ANLS, which is `score`.

## Evaluation output

`eval` and `router-eval` take `--samples`; `--sources vstar hrbench_4k` restricts a run to those benchmarks. With `--samples`, `--ids` is optional: benchmarks are evaluation-only and may be used whole. A geolocation run still needs `--ids`.

**Fields `eval` adds to `summary.json`:**

- **`score_mean`:** the mean accuracy reward, which is ANLS for open answers.
- **`benchmarks`:** per benchmark, `n`, `accuracy`, `score` and `groups`, plus the same values per category. The figures are averaged over cycles where the benchmark has them.
- **`target_hit_rate`:** for samples with `target_boxes`, the share of zooms whose box covers at least half of an annotated target box.
- **`target_found_rate`:** the share of those samples where at least one zoom does.

Together these two show whether zooms land on the evidence, beyond answer accuracy.

**`episodes.jsonl` rows** also carry `source`, `category`, `group`, `score` and, where available, `target_hits`.

**`router-eval`** adds `score`, `source`, `category` and `group` to each encoding row, and a `benchmarks` block to each configuration.

## LLM judge fallback

The rule judge reads a letter, a letter with its own option text, or the
option text alone. VLMEvalKit also asks an LLM to map free-form replies to an
option. `judge` does the same after evaluation, so the numbers can be
reported both ways:

```bash
python -m infozoom judge --rows runs/eval_ours --samples data/benchmarks/vstar.jsonl \
  --output runs/eval_ours_judged --api-base http://localhost:8000/v1 --model <judge-model>
```

- **What is sent.** Only multiple-choice rows whose answer the rules cannot
  map to a letter. A letter the rules already read is never overridden.
- **Rows without an answer.** Invalid or truncated episodes stay wrong:
  following the protocol is part of the method.
- **Judge output.** The judge returns one option letter, or `Z` when the
  reply matches no option or several.
- **Output directory.** The rows are copied into `--output` with `score` and
  `correct` re-judged, and `rule_score` and `rule_correct` kept. So `pareto`
  can read either directory.
- **Summary.** `judge_summary.json` gives counts (sent, cached, changed,
  unreadable) and the benchmark metrics under both judges.
- **Endpoint.** Any OpenAI-compatible endpoint works, for example a local
  `vllm serve`. The key is read from the variable named by `--api-key-env`.
  Answers are cached in `judge_cache.jsonl`.
- **Not in training.** Training rewards never use the judge.

## Not covered

- **ZoomBench:** has no converter yet.
- **Training sets:** see [TRAINING_DATA.md](TRAINING_DATA.md). `train-convert viscot --exclude` drops training images that are byte-identical to the benchmark images.
- **Other VLMEvalKit multiple-choice TSVs:** they use the same layout as HR-Bench, but they are untested. Use `bench-convert hrbench --source <name>`.
- **Open answers:** the judge covers multiple choice only. Open answers keep exact match and ANLS, the standard InfographicVQA metric.
