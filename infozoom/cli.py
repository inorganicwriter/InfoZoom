# -*- coding: utf-8 -*-
"""``python -m infozoom``: bench-convert, train-convert, info-gain, split, build-sft, sft,
grpo, eval, router-distill, router-eval."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, List, Optional

from infozoom.adapter import MODEL_SPECS, resolve_model_key
from infozoom.provenance import write_run_manifest
from infozoom import data as zdata
from infozoom import grpo, sft_data
from infozoom.rewards import ContextScorer, RewardConfig
from infozoom.tasks import as_task

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _samples(args, ids_path: Optional[str], *, need_ids: bool = False) -> List[zdata.Sample]:
    """Samples from --samples (task JSONL files) or --gt/--image-dir (geolocation).

    ``need_ids``: a geolocation run must name its split (``--ids``); a
    benchmark JSONL is evaluation-only and may be used whole.
    """
    ids = zdata.read_ids(ids_path)
    if getattr(args, "samples", None):
        if args.gt:
            raise ValueError("pass either --samples or --gt, not both")
        samples, skipped = zdata.load_task_samples(args.samples, ids=ids, sources=args.sources)
    else:
        if not args.gt or not args.image_dir:
            raise ValueError("pass --samples (task JSONL) or --gt and --image-dir")
        if need_ids and ids is None:
            raise ValueError("pass --ids (the evaluation split) with --gt")
        samples, skipped = zdata.load_samples(args.gt, args.image_dir, manifest=args.manifest, ids=ids)
    logger.info("%d samples (%s)", len(samples), skipped)
    if not samples:
        raise ValueError(f"no samples ({skipped})")
    return samples


def _guard(samples, args) -> None:
    zdata.assert_trainable(
        samples, holdout_gt=getattr(args, "holdout_gt", None),
        allow_holdout=getattr(args, "allow_holdout", False),
    )


def _policy(args, *, train: bool) -> Any:
    from infozoom.adapter import ModelAdapter
    from infozoom.policy import HFPolicy

    from infozoom.gpu import visible_gpu_max_memory as _visible_gpu_max_memory

    key = args.model_key or resolve_model_key(args.model)
    if not key:
        raise SystemExit(f"Could not resolve model key for {args.model}")
    if getattr(args, "merge_mode", "none") not in (None, "none"):
        from infozoom.compress import check_supported

        check_supported(key)  # before any weights load
    adapter = ModelAdapter(key, model_path=args.model)
    if args.max_memory_gpu:
        adapter.max_memory = _visible_gpu_max_memory(args.max_memory_gpu)
    policy = HFPolicy(
        adapter,
        attn_implementation=args.attn_implementation,
        gradient_checkpointing=train and not args.no_gradient_checkpointing,
    )
    init = getattr(args, "init_lora", None) or getattr(args, "lora", None)
    if train or init:
        policy.apply_lora(
            rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout,
            targets=args.lora_targets, init_from=init,
        )
    _attach_compressor(policy.adapter, args)
    return policy


def _attach_compressor(adapter: Any, args) -> None:
    """Visual token merging from --router / --merge-mode (none by default)."""
    mode = getattr(args, "merge_mode", None)
    if not mode or mode == "none":
        return
    from infozoom.compress import VisualCompressor
    from infozoom.router import TokenRouter

    router = TokenRouter.load(args.router) if getattr(args, "router", None) else None
    adapter.visual_compressor = VisualCompressor(
        adapter, router=router, keep_ratio=args.keep_ratio, window=args.merge_window, mode=mode,
    )


def _scorer_factory(policy: Any, reward: RewardConfig):
    @contextlib.contextmanager
    def frozen_full():
        # Delta-SI is measured by the frozen base on the full encoding, also
        # when the policy sees merged visual tokens.
        with policy.reference():
            full = getattr(policy, "full_encoding", None)
            with (full() if full else contextlib.nullcontext()):
                yield

    def make(sample: zdata.Sample) -> ContextScorer:
        return ContextScorer.for_adapter(
            policy.adapter, as_task(sample), prompt=reward.scorer_prompt,
            reference_context=frozen_full,
        )
    return make


def _source_weights(items: Optional[List[str]]) -> Optional[dict]:
    """``["geo=1", "viscot_textvqa=0.5"]`` -> ``{"geo": 1.0, ...}``."""
    if not items:
        return None
    weights = {}
    for item in items:
        name, sep, value = item.partition("=")
        try:
            weight = float(value)
        except ValueError:
            weight = -1.0
        if not sep or not name.strip() or weight < 0:
            raise ValueError(f"--source-weights: expected SOURCE=WEIGHT (weight >= 0), got {item!r}")
        weights[name.strip()] = weight
    if not any(weights.values()):
        raise ValueError("--source-weights: every weight is zero")
    return weights


def _reward(args) -> RewardConfig:
    return RewardConfig(
        lambda_info=args.lambda_info, tau=args.tau,
        lambda_cost=args.lambda_cost, invalid_penalty=args.invalid_penalty,
    )


def _manifest(args, output: Path, command: str, policy: Any = None, **extra: Any) -> None:
    compressor = getattr(getattr(policy, "adapter", None), "visual_compressor", None)
    if compressor is not None:
        extra = {**extra, "visual_merging": compressor.config()}
    write_run_manifest(
        output,
        command=f"zoom {command}",
        args=args,
        model=getattr(args, "model", None),
        model_revision=getattr(getattr(policy, "adapter", None), "model_revision", None),
        extra=extra,
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_split(args) -> int:
    samples = _samples(args, args.ids)
    _guard(samples, args)
    train, val, report = zdata.cluster_split(
        samples, val_fraction=args.val_fraction, seed=args.seed, cell_degrees=args.cell_degrees,
    )
    output = Path(args.output_dir)
    zdata.write_ids(output / "train_ids.csv", train)
    zdata.write_ids(output / "val_ids.csv", val)
    (output / "split_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def cmd_build_sft(args) -> int:
    samples = _samples(args, args.train_ids)
    _guard(samples, args)
    paths = {s.image_id: s.image_path for s in samples}
    rows = [row for path in args.info_gain for row in sft_data.read_jsonl(path)]
    out, counts = sft_data.build_sft_rows(
        rows, paths, gain_threshold=args.gain_threshold, max_zooms=args.max_zooms,
    )
    sft_data.write_jsonl(args.output, out)
    if args.export_dir:
        export_dir = Path(args.export_dir)
        exported = [
            sft_data.export_messages(row, export_dir / "crops") for row in out
        ]
        sft_data.write_jsonl(export_dir / "sft_messages.jsonl", exported)
    print(json.dumps({"rows": len(out), "counts": counts}, indent=2))
    return 0 if out else 1


def cmd_sft(args) -> int:
    rows = sft_data.read_jsonl(args.data)
    ids = {r["image_id"] for r in rows}
    if args.samples:
        samples, _ = zdata.load_task_samples(args.samples, ids=ids)
    else:
        samples, _ = zdata.load_samples(args.gt, args.image_dir, manifest=args.manifest, ids=ids)
    _guard(samples, args)
    policy = _policy(args, train=True)
    config = grpo.SFTConfig(
        epochs=args.epochs, learning_rate=args.learning_rate,
        grad_accum=args.grad_accum, seed=args.seed,
    )
    output = Path(args.output)
    _manifest(args, output, "sft", policy, config=config.to_dict(), rows=len(rows))
    grpo.train_sft(policy, rows, config=config, output_dir=output)
    return 0


def cmd_grpo(args) -> int:
    samples = _samples(args, args.train_ids)
    _guard(samples, args)
    policy = _policy(args, train=True)
    reward = _reward(args)
    config = grpo.GRPOConfig(
        steps=args.steps, images_per_step=args.images_per_step, group_size=args.group_size,
        max_zooms=args.max_zooms, temperature=args.temperature, top_p=args.top_p,
        max_new_tokens=args.max_new_tokens, learning_rate=args.learning_rate,
        clip_low=args.clip_low, clip_high=args.clip_high, beta=args.beta,
        advantage_scale=args.advantage_scale, save_every=args.save_every, seed=args.seed,
        source_weights=_source_weights(args.source_weights),
    )
    output = Path(args.output)
    _manifest(args, output, "grpo", policy, config=config.to_dict(), reward=reward.to_dict(),
              train_images=len(samples))
    trainer = grpo.GRPOTrainer(
        policy, samples, config=config, reward=reward, output_dir=output,
        scorer_factory=None if args.no_info_reward else _scorer_factory(policy, reward),
    )
    trainer.train()
    return 0


def cmd_eval(args) -> int:
    samples = _samples(args, args.ids, need_ids=True)
    if args.limit:
        samples = samples[: args.limit]
    policy = _policy(args, train=False)
    reward = _reward(args)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = grpo.evaluate(
        policy, samples, max_zooms=args.max_zooms, max_new_tokens=args.max_new_tokens,
        scorer_factory=_scorer_factory(policy, reward) if args.score_gains else None,
        reward=reward, output_path=output / "episodes.jsonl",
        gate_threshold=args.gate_entropy, record_gate=args.gate_record,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _manifest(args, output, "eval", policy, summary=summary)
    print(json.dumps(summary, indent=2))
    return 0


def _read_rows(paths: Optional[List[str]]) -> List[dict]:
    return [row for path in (paths or []) for row in sft_data.read_jsonl(path)]


def _frozen_adapter(args) -> Any:
    from infozoom.adapter import ModelAdapter

    from infozoom.gpu import visible_gpu_max_memory as _visible_gpu_max_memory

    key = args.model_key or resolve_model_key(args.model)
    if not key:
        raise SystemExit(f"Could not resolve model key for {args.model}")
    adapter = ModelAdapter(key, model_path=args.model)
    adapter.attn_implementation = args.attn_implementation
    if args.max_memory_gpu:
        adapter.max_memory = _visible_gpu_max_memory(args.max_memory_gpu)
    return adapter


def cmd_router_distill(args) -> int:
    from infozoom import distill
    from infozoom.compress import check_supported
    from infozoom.router import collect_regions

    check_supported(args.model_key or resolve_model_key(args.model))
    train = _samples(args, args.train_ids)
    val = _samples(args, args.val_ids) if args.val_ids else []
    _guard(train + val, args)
    if {s.image_id for s in train} & {s.image_id for s in val}:
        raise ValueError("train and validation ids overlap")
    regions = collect_regions(
        _read_rows(args.info_gain), _read_rows(args.rollouts), tau=args.tau,
    )
    train_items = distill.make_items(train, regions)
    val_items = distill.make_items(val, regions)
    logger.info("labelled images: %d train, %d val", len(train_items), len(val_items))
    config = distill.RouterConfig(
        epochs=args.epochs, learning_rate=args.learning_rate, hidden=args.hidden,
        use_coords=not args.no_coords, tau=args.tau, window=args.merge_window,
        keep_ratios=tuple(args.keep_ratios), seed=args.seed,
    )
    adapter = _frozen_adapter(args)
    features = distill.FeatureSource(adapter, cache_dir=args.feature_cache)
    output = Path(args.output)
    _manifest(args, output, "router-distill", None, config=config.to_dict(),
              n_train=len(train_items), n_val=len(val_items))
    summary = distill.train_router(train_items, val_items, features, config, output)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_router_eval(args) -> int:
    from infozoom import distill
    from infozoom.compress import check_supported
    from infozoom.router import TokenRouter

    if "router" in args.modes and not args.router:
        raise ValueError("--modes includes router: pass --router (or drop router from --modes)")
    if {"router", "random"} & set(args.modes):
        check_supported(args.model_key or resolve_model_key(args.model))
    samples = _samples(args, args.ids, need_ids=True)
    if args.limit:
        samples = samples[: args.limit]
    adapter = _frozen_adapter(args)
    adapter.load_processor()
    adapter.load_model()
    router = TokenRouter.load(args.router) if "router" in args.modes else None
    configs = distill.encoding_configs(args.modes, args.keep_ratios)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = distill.encoding_eval(
        adapter, samples, configs, router=router, window=args.merge_window,
        max_new_tokens=args.max_new_tokens, output_path=output / "encoding_rows.jsonl",
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _manifest(args, output, "router-eval", None, summary=summary)
    print(json.dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def _data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--samples", nargs="+", default=None,
                   help="Task JSONL file(s) (bench-convert / train-convert) instead of --gt/--image-dir")
    p.add_argument("--sources", nargs="+", default=None,
                   help="With --samples: keep only these sources (e.g. vstar hrbench_4k viscot_textvqa)")
    p.add_argument("--gt", default=None, help="Ground-truth CSV (image_id, country, latitude, longitude)")
    p.add_argument("--image-dir", default=None)
    p.add_argument("--manifest", default=None, help="Image manifest CSV (image_id, file_name / relative_path)")
    p.add_argument("--holdout-gt", default=None, help="Held-out GT CSV (default: im2gps3k)")
    p.add_argument("--allow-holdout", action="store_true", help="Allow held-out images (deliberate ablation only)")


def _model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="Local model path")
    p.add_argument("--model-key", default=None, choices=sorted(MODEL_SPECS))
    p.add_argument("--max-memory-gpu", default=None, help="Per-visible-GPU memory budget, e.g. 40GiB")
    p.add_argument("--attn-implementation", default="sdpa", choices=["sdpa", "eager"])
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    from infozoom.policy import DEFAULT_LORA_TARGETS

    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--lora-targets", default=DEFAULT_LORA_TARGETS, help="Regex over module names")


def _merge_args(p: argparse.ArgumentParser, *, with_mode: bool = True) -> None:
    p.add_argument("--router", default=None, help="router.pt from router-distill")
    if with_mode:
        p.add_argument("--merge-mode", default="none", choices=["none", "router", "random"],
                       help="Merge the photo's visual tokens before the language model")
        p.add_argument("--keep-ratio", type=float, default=0.5, help="Token budget of the photo")
    p.add_argument("--merge-window", type=int, default=2, help="Merge window side (tokens)")


def _reward_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--lambda-info", type=float, default=1.0)
    p.add_argument("--tau", type=float, default=1.0, help="Clip of each marginal Delta-SI")
    p.add_argument("--lambda-cost", type=float, default=0.1, help="Weight of crop image tokens / photo image tokens")
    p.add_argument("--invalid-penalty", type=float, default=0.2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m infozoom", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    from infozoom import benchmarks, info_gain_cli, train_data

    benchmarks.add_parser(sub)
    train_data.add_parser(sub)
    info_gain_cli.add_parser(sub)

    p = sub.add_parser("split", help="Cluster-level train/val split of a GT file")
    _data_args(p)
    p.add_argument("--ids", default=None, help="Restrict to these ids first")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--cell-degrees", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("build-sft", help="Cold-start trajectories from info-gain rows")
    _data_args(p)
    p.add_argument("--info-gain", nargs="+", required=True, help="info_gain.jsonl file(s)")
    p.add_argument("--train-ids", required=True, help="Only these images (training split)")
    p.add_argument("--gain-threshold", type=float, default=0.05)
    p.add_argument("--max-zooms", type=int, default=3)
    p.add_argument("--output", required=True, help="SFT rows JSONL")
    p.add_argument("--export-dir", default=None, help="Also write messages+images JSONL and crops")
    p.set_defaults(func=cmd_build_sft)

    p = sub.add_parser("sft", help="LoRA cold start on build-sft rows")
    _data_args(p)
    _model_args(p)
    p.add_argument("--data", required=True, help="build-sft output")
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_sft)

    p = sub.add_parser("grpo", help="GRPO with the Delta-SI reward")
    _data_args(p)
    _model_args(p)
    _reward_args(p)
    p.add_argument("--train-ids", required=True)
    p.add_argument("--init-lora", default=None, help="LoRA from the SFT cold start")
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--images-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--max-zooms", type=int, default=3)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--clip-low", type=float, default=0.2)
    p.add_argument("--clip-high", type=float, default=0.28)
    p.add_argument("--beta", type=float, default=0.0, help="KL weight to the frozen base")
    p.add_argument("--advantage-scale", default="std", choices=["std", "none"])
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--no-info-reward", action="store_true", help="Ablation: accuracy and cost only")
    p.add_argument("--source-weights", nargs="+", default=None, metavar="SOURCE=WEIGHT",
                   help="Draw images by source with these weights (e.g. geo=1 viscot_textvqa=0.5); "
                        "every source in the training set needs a weight")
    p.add_argument("--seed", type=int, default=0)
    _merge_args(p)
    p.set_defaults(func=cmd_grpo)

    p = sub.add_parser("eval", help="Greedy zoom episodes and summary metrics")
    _data_args(p)
    _model_args(p)
    _reward_args(p)
    p.add_argument("--ids", default=None, help="Evaluation ids (required with --gt)")
    p.add_argument("--lora", default=None, help="LoRA directory (omit for the base model)")
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-zooms", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--score-gains", action="store_true", help="Score marginal Delta-SI of each zoom")
    p.add_argument("--gate-entropy", type=float, default=None,
                   help="Answer directly when the max answer-token entropy (nats) is at most this")
    p.add_argument("--gate-record", action="store_true",
                   help="Record the gate for every image without applying it (threshold sweep)")
    _merge_args(p)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("router-distill", help="Fit the token router to Delta-SI pseudo-labels")
    _data_args(p)
    _model_args(p)
    p.add_argument("--info-gain", nargs="*", default=[], help="info_gain.jsonl file(s)")
    p.add_argument("--rollouts", nargs="*", default=[], help="GRPO rollouts.jsonl file(s) with gains")
    p.add_argument("--train-ids", required=True)
    p.add_argument("--val-ids", default=None)
    p.add_argument("--tau", type=float, default=1.0, help="Gain clip; label = clip(gain, 0, tau) / tau")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--no-coords", action="store_true", help="Do not feed token positions to the router")
    p.add_argument("--keep-ratios", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    p.add_argument("--feature-cache", default=None, help="Directory for cached visual features")
    p.add_argument("--merge-window", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_router_distill)

    p = sub.add_parser("router-eval", help="Accuracy and tokens per encoding at matched budgets")
    _data_args(p)
    _model_args(p)
    _merge_args(p, with_mode=False)
    p.add_argument("--ids", default=None, help="Evaluation ids (required with --gt)")
    p.add_argument("--modes", nargs="+", default=["full", "router", "random", "lowres"],
                   choices=["full", "router", "random", "lowres"])
    p.add_argument("--keep-ratios", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_router_eval)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
