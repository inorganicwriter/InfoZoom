# -*- coding: utf-8 -*-
"""Router inverse distillation and token-budget evaluation (step 3).

``train_router`` fits the information-density router to Delta-SI
pseudo-labels (``infozoom.router``) on the frozen model's visual features:
only the vision tower runs, never the language model.  Validation reports the
loss, a token-level rank AUC and the share of the positive label mass that the
merge plan keeps at full detail, next to a random-score baseline.

``encoding_eval`` compares, at matched token budgets, full encoding, router
merging, random merging and uniform downscaling of the whole photo: gold
answer log-likelihood, direct-answer accuracy, image tokens and latency.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from infozoom.info_gain import INFO_GAIN_PROMPT
from infozoom.tasks import as_task
from infozoom.router import (
    Region,
    TokenRouter,
    kept_mass,
    plan_merge,
    rank_auc,
    region_targets,
    soft_bce,
)

logger = logging.getLogger(__name__)

Features = Tuple[Any, int, int]  # (n, d) tensor on CPU, rows, cols


# ---------------------------------------------------------------------------
# Visual features
# ---------------------------------------------------------------------------

def _load_image(path: str) -> Any:
    from PIL import Image

    with Image.open(path) as handle:
        return handle.convert("RGB")


class FeatureSource:
    """Photo features from the frozen vision tower, optionally cached on disk.

    The cache stores float32 features (what a fresh extraction returns) and a
    ``cache_meta.json`` naming the model and image budget that produced them;
    a cache made by another model or budget is refused, not reused.
    """

    META_FILE = "cache_meta.json"

    def __init__(self, adapter: Any, *, prompt: str = INFO_GAIN_PROMPT,
                 cache_dir: Optional[str | Path] = None) -> None:
        self.adapter = adapter
        self.prompt = prompt
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._check_meta()

    def identity(self) -> Dict[str, Any]:
        adapter = self.adapter
        spec = getattr(adapter, "spec", None) or {}
        return {
            "format": 2,
            "dtype": "float32",
            "model_key": getattr(adapter, "key", None),
            "model_path": str(getattr(adapter, "model_path", "") or ""),
            "model_revision": str(getattr(adapter, "model_revision", "") or ""),
            "image_token_budget": spec.get("image_token_budget"),
        }

    def _check_meta(self) -> None:
        path = self.cache_dir / self.META_FILE
        identity = self.identity()
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf-8"))
            if stored != identity:
                raise ValueError(
                    f"feature cache {self.cache_dir} was made with {stored}, not {identity}; "
                    "use another --feature-cache directory"
                )
        else:
            if any(self.cache_dir.glob("*.npz")):
                raise ValueError(
                    f"feature cache {self.cache_dir} has features but no {self.META_FILE}; "
                    "use another --feature-cache directory"
                )
            path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")

    def _cache_path(self, image_id: str) -> Optional[Path]:
        if not self.cache_dir:
            return None
        return self.cache_dir / (re.sub(r"[^A-Za-z0-9._-]", "_", image_id) + ".npz")

    def __call__(self, sample: Any) -> Features:
        import torch

        path = self._cache_path(sample.image_id)
        if path is not None and path.exists():
            with np.load(path) as data:
                feats = np.asarray(data["features"], dtype=np.float32)
                return torch.from_numpy(feats), int(data["rows"]), int(data["cols"])
        from infozoom.compress import VisualCompressor

        adapter = self.adapter
        adapter.load_processor()
        adapter.load_model()
        inputs = adapter.build_inputs([_load_image(sample.image_path)], self.prompt)
        moved = adapter._to_device(dict(inputs), torch)
        extractor = VisualCompressor(adapter, mode="random", keep_ratio=1.0)
        with torch.inference_mode():
            feats, rows, cols = extractor.photo_features(moved)
            feats = feats.float().cpu()
        # A normal tensor: the router trains on it.
        feats = feats.clone()
        if path is not None:
            np.savez(path, features=feats.numpy(), rows=rows, cols=cols)
        return feats, rows, cols


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class RouterConfig:
    epochs: int = 3
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    hidden: int = 256
    use_coords: bool = True
    tau: float = 1.0
    window: int = 2
    keep_ratios: Tuple[float, ...] = (0.25, 0.5, 0.75)
    positive_threshold: float = 0.5
    seed: int = 0
    random_baseline_draws: int = 5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Item:
    sample: Any
    regions: List[Region] = field(default_factory=list)


def make_items(samples: Sequence[Any], regions: Dict[str, List[Region]]) -> List[Item]:
    return [Item(s, regions[s.image_id]) for s in samples if regions.get(s.image_id)]


def _targets(item: Item, rows: int, cols: int) -> Tuple[np.ndarray, np.ndarray]:
    return region_targets(rows, cols, item.regions)


def evaluate_router(
    router: Optional[TokenRouter],
    items: Sequence[Item],
    features: Callable[[Any], Features],
    config: RouterConfig,
) -> Dict[str, Any]:
    """Validation metrics; with ``router=None`` only the random baseline."""
    import torch

    rng = np.random.default_rng(config.seed + 1)
    losses: List[float] = []
    scores_all: List[float] = []
    labels_all: List[bool] = []
    kept = {r: [] for r in config.keep_ratios}
    kept_random = {r: [] for r in config.keep_ratios}
    for item in items:
        feats, rows, cols = features(item.sample)
        target, mask = _targets(item, rows, cols)
        if not mask.any():
            continue
        if router is not None:
            with torch.no_grad():
                logits = router.logits(feats, rows, cols)
                loss = soft_bce(logits, torch.as_tensor(target, dtype=torch.float32, device=logits.device),
                                torch.as_tensor(mask, device=logits.device))
            losses.append(float(loss))
            scores = torch.sigmoid(logits).float().cpu().numpy()
            scores_all.extend(scores[mask].tolist())
            labels_all.extend((target[mask] >= config.positive_threshold).tolist())
        for ratio in config.keep_ratios:
            if router is not None:
                share = kept_mass(plan_merge(scores, rows, cols, keep_ratio=ratio, window=config.window),
                                  target, mask)
                if share is not None:
                    kept[ratio].append(share)
            draws = []
            for _ in range(int(config.random_baseline_draws)):
                plan = plan_merge(rng.random(rows * cols), rows, cols, keep_ratio=ratio, window=config.window)
                share = kept_mass(plan, target, mask)
                if share is not None:
                    draws.append(share)
            if draws:
                kept_random[ratio].append(float(np.mean(draws)))
    return {
        "n_images": len(items),
        "loss": float(np.mean(losses)) if losses else None,
        "token_auc": rank_auc(scores_all, labels_all) if scores_all else None,
        "kept_mass": {str(r): (float(np.mean(v)) if v else None) for r, v in kept.items()},
        "kept_mass_random": {str(r): (float(np.mean(v)) if v else None) for r, v in kept_random.items()},
    }


def train_router(
    train_items: Sequence[Item],
    val_items: Sequence[Item],
    features: Callable[[Any], Features],
    config: RouterConfig,
    output_dir: str | Path,
) -> Dict[str, Any]:
    """Fit the router; keeps the epoch with the lowest validation loss."""
    import torch

    if not train_items:
        raise ValueError("no training images with labels")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    first, _, _ = features(train_items[0].sample)
    router = TokenRouter(int(first.shape[-1]), hidden=config.hidden, use_coords=config.use_coords)
    optimizer = torch.optim.AdamW(router.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    log_path = output / "router_log.jsonl"
    log_path.write_text("", encoding="utf-8")
    best: Optional[Dict[str, Any]] = None
    baseline = evaluate_router(None, val_items, features, config) if val_items else None
    for epoch in range(int(config.epochs)):
        router.train()
        order = list(train_items)
        random.shuffle(order)
        total, count = 0.0, 0
        for item in order:
            feats, rows, cols = features(item.sample)
            target, mask = _targets(item, rows, cols)
            if not mask.any():
                continue
            logits = router.logits(feats, rows, cols)
            loss = soft_bce(logits, torch.as_tensor(target, dtype=torch.float32),
                            torch.as_tensor(mask))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            count += 1
        router.eval()
        record: Dict[str, Any] = {"epoch": epoch + 1, "train_loss": total / max(count, 1)}
        if val_items:
            record["val"] = evaluate_router(router, val_items, features, config)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        logger.info("router epoch %d: %s", epoch + 1, record)
        val_loss = (record.get("val") or {}).get("loss")
        key = val_loss if val_loss is not None else record["train_loss"]
        if best is None or key < best["key"]:
            best = {"key": key, "epoch": epoch + 1, "record": record}
            router.save(output / "router.pt")
    summary = {
        "best_epoch": best["epoch"],
        "best": best["record"],
        "random_baseline": baseline,
        "n_train": len(train_items),
        "n_val": len(val_items),
        "config": config.to_dict(),
    }
    (output / "router_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Token-budget evaluation
# ---------------------------------------------------------------------------

@dataclass
class EncodingConfig:
    name: str
    mode: str                 # full | router | random | lowres
    keep_ratio: float = 1.0


def encoding_configs(modes: Sequence[str], keep_ratios: Sequence[float]) -> List[EncodingConfig]:
    configs: List[EncodingConfig] = []
    if "full" in modes:
        configs.append(EncodingConfig("full", "full", 1.0))
    for ratio in keep_ratios:
        for mode in ("router", "random", "fastv", "visionzip", "qsa", "lowres"):
            if mode in modes:
                configs.append(EncodingConfig(f"{mode}@{ratio:g}", mode, float(ratio)))
    return configs


def downscale_to_tokens(adapter: Any, image: Any, prompt: str, target_tokens: int) -> Tuple[Any, int]:
    """The photo resized so that it encodes to about ``target_tokens`` tokens."""
    inputs = adapter.build_inputs([image], prompt)
    rows, cols = adapter.patch_grid(inputs)[0]
    vision = getattr(adapter.model.config, "vision_config", None)
    factor = int(getattr(vision, "patch_size", 16)) * int(getattr(vision, "spatial_merge_size", 2))
    scale = math.sqrt(max(float(target_tokens), 1.0) / float(rows * cols))
    width = max(int(round(cols * factor * scale)), factor)
    height = max(int(round(rows * factor * scale)), factor)
    resized = image.resize((width, height))
    n = int(adapter.image_token_indices(adapter.build_inputs([resized], prompt)).size)
    return resized, n


def encoding_eval(
    adapter: Any,
    samples: Sequence[Any],
    configs: Sequence[EncodingConfig],
    *,
    router: Optional[TokenRouter] = None,
    window: int = 2,
    prompt: str = INFO_GAIN_PROMPT,
    max_new_tokens: int = 16,
    output_path: Optional[str | Path] = None,
    fastv_layer: Optional[int] = None,
    qsa_layer: Optional[int] = None,
    prior_weight: float = 0.0,
) -> Dict[str, Any]:
    """Gold log-likelihood, accuracy and tokens per encoding configuration.

    Each sample is asked its own task question (geolocation: ``prompt``).
    """
    from infozoom.compress import VisualCompressor

    handle = Path(output_path).open("w", encoding="utf-8") if output_path else None
    rows_out: List[Dict[str, Any]] = []
    try:
        for sample in samples:
            task = as_task(sample)
            sample_prompt = task.scorer_prompt(prompt)
            image = _load_image(sample.image_path)
            adapter.visual_compressor = None
            full_inputs = adapter.build_inputs([image], sample_prompt)
            n_full = int(adapter.image_token_indices(full_inputs).size)
            for config in configs:
                adapter.visual_compressor = None
                inputs = full_inputs
                if config.mode in ("router", "random", "fastv", "visionzip", "qsa"):
                    if config.mode == "router" and router is None:
                        continue
                    adapter.visual_compressor = VisualCompressor(
                        adapter, router=router, keep_ratio=config.keep_ratio,
                        window=window, mode=config.mode, fastv_layer=fastv_layer,
                        qsa_layer=qsa_layer,
                        prior_weight=prior_weight if config.mode == "router" else 0.0,
                    )
                elif config.mode == "lowres":
                    small, _ = downscale_to_tokens(adapter, image, sample_prompt,
                                                   int(round(config.keep_ratio * n_full)))
                    inputs = adapter.build_inputs([small], sample_prompt)
                logp = np.asarray(adapter.answer_logprobs(inputs, task.target()), dtype=np.float64)
                started = time.perf_counter()
                text = adapter.generate(inputs, max_new_tokens=max_new_tokens, unmodified=True)
                latency = time.perf_counter() - started
                compressor = adapter.visual_compressor
                if compressor is not None:
                    image_tokens = int(compressor.last_stats["image_tokens_after"])
                    prompt_tokens = int(compressor.last_stats["prompt_tokens_after"])
                else:
                    image_tokens = int(adapter.image_token_indices(inputs).size)
                    prompt_tokens = int(np.asarray(inputs["input_ids"]).shape[-1])
                row = {
                    "image_id": sample.image_id, "config": config.name, "mode": config.mode,
                    "keep_ratio": config.keep_ratio, "gold": sample.gold,
                    "logp_mean": float(logp.mean()), "answer": text,
                    "correct": bool(task.is_correct(text)),
                    "score": float(task.score(text)),
                    "source": getattr(sample, "source", None),
                    "category": getattr(sample, "category", None),
                    "group": getattr(sample, "group", None),
                    "image_tokens": image_tokens, "image_tokens_full": n_full,
                    "prompt_tokens": prompt_tokens, "latency_s": latency,
                }
                rows_out.append(row)
                if handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        adapter.visual_compressor = None
        if handle:
            handle.close()
    return {"configs": summarize_encoding(rows_out)}


def summarize_encoding(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per configuration means, with the paired log-likelihood change vs full."""
    from infozoom.benchmarks import benchmark_metrics

    by_config: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_config.setdefault(row["config"], []).append(row)
    full = {r["image_id"]: r for r in by_config.get("full", [])}
    out: List[Dict[str, Any]] = []
    for name, items in by_config.items():
        paired = [r["logp_mean"] - full[r["image_id"]]["logp_mean"] for r in items if r["image_id"] in full]
        out.append({
            "config": name,
            "mode": items[0]["mode"],
            "keep_ratio": items[0]["keep_ratio"],
            "n": len(items),
            "accuracy": float(np.mean([r["correct"] for r in items])),
            "logp_mean": float(np.mean([r["logp_mean"] for r in items])),
            "delta_logp_vs_full": float(np.mean(paired)) if paired else None,
            "image_tokens_mean": float(np.mean([r["image_tokens"] for r in items])),
            "image_token_share": float(np.mean([r["image_tokens"] / max(r["image_tokens_full"], 1) for r in items])),
            "prompt_tokens_mean": float(np.mean([r["prompt_tokens"] for r in items])),
            "latency_mean_s": float(np.mean([r["latency_s"] for r in items])),
            "benchmarks": benchmark_metrics(items) if any(r.get("source") for r in items) else None,
        })
    return sorted(out, key=lambda r: (r["mode"] != "full", r["keep_ratio"], r["mode"]))
