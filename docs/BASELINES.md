# Comparison Baselines on the Same Base Model

Every baseline runs on Qwen4-35B-A3B, the base model of the method. Each one
keeps one part of the method and swaps another, so a gap between them can be
attributed to that part. Published numbers of other methods use other base
models and are not compared directly.

## Zoom policy

| Baseline | What changes | How to run it |
| --- | --- | --- |
| No zoom | the photo alone | `eval --max-zooms 0` |
| Random zoom | random square crops (`--random-side`, default 0.5) with the same zoom budget, then the model answers | `eval --baseline random` |
| Confidence search (ZoomEye-style) | training-free quadtree search; each level picks the child with the lowest answer entropy | `eval --baseline search --search-threshold 0.3` |
| Accuracy-only GRPO | the reward drops Delta-SI (accuracy, format, and a per-zoom cost) | `grpo --no-info-reward` |
| DeepEyes-style reward | accuracy + format + a bonus when the answer is right and at least one zoom was made | `grpo --no-info-reward --lambda-cost 0 --tool-bonus 0.5` |
| Box-supervised cold start | SFT zooms on the annotated evidence box, instead of on crops chosen by Delta-SI | `build-sft --from-boxes`, then `sft` and `grpo` as usual |

Details:

- **Random and search** show the crops in the same conversation format as a
  learned policy (`<zoom>` turns, then observations). The last observation
  says no zoom is left, also when the search stops early. The model then
  gets two turns to answer; a zoom reply there is invalid.
- **Search cost.** Each level of the search scores up to four children with
  one forced-answer pass each. These passes count towards the episode's
  tokens (`extra_prompt_tokens`, `extra_generated_tokens`), so `pareto`
  compares the search at its real cost.
- **Search confidence.** ZoomEye's own confidence prompts ask whether a
  named object is visible. They need a target object per question and are
  not reproduced. The confidence here is the gate statistic: the largest
  entropy over the answer tokens.
- **DeepEyes reward.** It follows DeepEyes (arXiv 2505.14362, Eq. 2): the
  tool reward is paid only when the answer is right and a tool was used. The
  paper gives no values for the terms. `--tool-bonus` sets the bonus. The
  main run uses 0.5, half of a correct answer's reward. Sensitivity runs use
  0.2 and 1.0, with everything else the same:

  ```bash
  for bonus in 0.2 0.5 1.0; do
    python -m infozoom grpo ... --no-info-reward --lambda-cost 0 \
      --tool-bonus $bonus --output runs/deepeyes_bonus$bonus
  done
  ```

  Report all three. If the bonus changes the ranking against InfoZoom, say
  so. DeepEyes allows up to 6 tool calls. Here every method shares
  `--max-zooms`.
- **Box-supervised SFT** needs `target_boxes`: Visual-CoT training rows
  have them, geolocation rows do not. Each row zooms once on the box that
  encloses all evidence boxes, padded by `--box-pad` (default 10% of its
  size), then gives the gold answer.

## Visual token compression

All modes share one merged forward ([ROUTER_DISTILL.md](ROUTER_DISTILL.md)):
the photo's merged tokens are ranked, the best windows stay at full detail
within the keep ratio, and the others are averaged. Only the ranking differs.

| `--merge-mode` / `router-eval --modes` | Ranking |
| --- | --- |
| `router` | the distilled information-density router (the method) |
| `random` | random scores (control) |
| `fastv` | FastV-style: attention each photo token receives from the tokens after the photo, averaged over heads. It is read at one full-attention decoder layer (`--fastv-layer`; default: the first full-attention layer from index 2) with eager attention. |
| `visionzip` | VisionZip-style: attention each token receives in the last vision-encoder layer, averaged over heads and queries |
| `qsa` | Qwen4's own sparse-attention indexer scores from the question tokens (the prior of the method's router, used alone; [ROUTER_DISTILL.md](ROUTER_DISTILL.md) §1) |
| `lowres` (`router-eval` only) | the photo downscaled to the same token count |

How these differ from the original methods:

- **FastV** prunes tokens inside the language model, after layer K. Here the
  same attention signal decides which windows stay at full detail before the
  language model. The ranking pass runs the decoder up to that layer once
  per prompt and stops. Eager attention at that layer needs memory quadratic
  in the prompt length.
- **VisionZip** keeps dominant tokens and merges the rest by key similarity.
  Here the rest are merged by spatial window. Qwen's vision encoder has no
  `[CLS]` token, so dominance is the mean attention received from all
  patches of the photo.
- **Testing.** Both rankings are tested on a random tiny Qwen4 checkpoint.
  At keep ratio 1 the logits equal the native forward. The VisionZip scores
  are checked against a recomputation of the last vision block's own
  attention output.

```bash
python -m infozoom router-eval --samples data/tasks/vstar.jsonl \
  --model "$QWEN4_PATH" --model-key qwen4 --router $OUT/router_r1/router.pt \
  --modes full router random fastv visionzip qsa lowres --keep-ratios 0.25 0.5 0.75 \
  --output runs/router_eval_vstar
python -m infozoom pareto --run merge=runs/router_eval_vstar ours=runs/eval_ours \
  --output runs/pareto_vstar
```
