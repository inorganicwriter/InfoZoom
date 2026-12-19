# -*- coding: utf-8 -*-
"""GRPO for zoom episodes, plus the SFT cold start.

Per training step, for each image: ``group_size`` sampled episodes, one reward
each (``rewards.episode_reward``), advantages normalised within the group.
Every assistant turn of an episode is one training sample whose context is
rebuilt exactly as the policy saw it; all its tokens share the episode
advantage.  The loss is the clipped surrogate (asymmetric clip as in DAPO)
with an optional k3 KL penalty to the frozen base, averaged over all
generated tokens of the step.  Groups whose rewards are all equal carry no
signal and are skipped.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from infozoom import protocol
from infozoom.env import SamplingConfig, Trajectory, rollout
from infozoom.gate import gate_sweep
from infozoom.rewards import ContextScorer, RewardConfig, episode_reward
from infozoom.tasks import as_task

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure math
# ---------------------------------------------------------------------------

def group_advantages(
    rewards: Sequence[float], groups: Sequence[Any], *, scale: str = "std", eps: float = 1e-6
) -> np.ndarray:
    """Reward minus its group mean, divided by the group std (``scale='std'``)
    or not (``scale='none'``, Dr. GRPO)."""
    values = np.asarray(rewards, dtype=float)
    out = np.zeros_like(values)
    keys = list(groups)
    for key in dict.fromkeys(keys):
        idx = np.asarray([i for i, k in enumerate(keys) if k == key])
        centred = values[idx] - values[idx].mean()
        if scale == "std":
            std = values[idx].std()
            centred = centred / (std + eps) if std > eps else np.zeros_like(centred)
        elif scale != "none":
            raise ValueError(f"unknown advantage scale: {scale}")
        out[idx] = centred
    return out


def grpo_token_loss(
    logp: Any,
    old_logp: Any,
    advantage: float,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    ref_logp: Any = None,
    beta: float = 0.0,
    behavior_logp: Any = None,
    tis_cap: float = 2.0,
) -> Dict[str, Any]:
    """Per-token clipped surrogate (+ k3 KL); returns tensors and stats.

    ``behavior_logp`` are the sampled tokens' log-probs under the engine that
    sampled them (vLLM).  The surrogate is then weighted per token by the
    truncated importance ratio ``min(exp(old_logp - behavior_logp), tis_cap)``.
    """
    import torch

    ratio = torch.exp(logp - old_logp)
    adv = torch.as_tensor(float(advantage), dtype=logp.dtype, device=logp.device)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv
    loss = -torch.minimum(unclipped, clipped)
    tis = None
    if behavior_logp is not None:
        behavior = torch.as_tensor(behavior_logp, dtype=old_logp.dtype, device=old_logp.device)
        tis = torch.exp(old_logp.detach() - behavior).clamp(max=float(tis_cap))
        loss = loss * tis
    kl = None
    if ref_logp is not None and beta > 0:
        delta = ref_logp - logp
        kl = torch.exp(delta) - delta - 1.0
        loss = loss + beta * kl
    clipped_mask = (unclipped != clipped).float()
    return {"loss": loss, "kl": kl, "clip_fraction": clipped_mask.mean(), "tis": tis}


# ---------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------

@dataclass
class GRPOConfig:
    steps: int = 100
    images_per_step: int = 4
    group_size: int = 8
    max_zooms: int = 3
    temperature: float = 1.0
    top_p: float = 1.0
    max_new_tokens: int = 64
    learning_rate: float = 1e-5
    clip_low: float = 0.2
    clip_high: float = 0.28
    beta: float = 0.0
    advantage_scale: str = "std"
    max_grad_norm: float = 1.0
    save_every: int = 25
    crop_min_side: float = 0.1
    seed: int = 0
    # Episodes run concurrently (needs a thread-safe rollout policy: vLLM).
    rollout_workers: int = 1
    # Truncated importance weight cap for engine mismatch (vLLM rollouts).
    tis_cap: float = 2.0
    # Push the LoRA to the rollout server every this many steps.
    sync_every: int = 1
    # Draw each image's source with these weights (``data.sample_source``);
    # ``None`` draws uniformly over images.
    source_weights: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _source_of(sample: Any) -> str:
    from infozoom.data import sample_source

    return sample_source(sample)


def _load_image(path: str) -> Any:
    from PIL import Image

    with Image.open(path) as source:
        return source.convert("RGB")


def _turn_inputs(policy: Any, traj: Trajectory, turn_index: int, image: Any) -> Dict[str, Any]:
    turn = traj.turns[turn_index]
    return policy.build_chat_inputs(turn.messages, traj.images(image, turn.n_images))


class GRPOTrainer:
    def __init__(
        self,
        policy: Any,
        samples: Sequence[Any],
        *,
        config: GRPOConfig,
        reward: RewardConfig,
        output_dir: str | Path,
        scorer_factory: Optional[Callable[[Any], ContextScorer]] = None,
        optimizer: Any = None,
        rollout_policy: Any = None,
        lora_sync: Any = None,
    ) -> None:
        """``rollout_policy`` samples the episodes instead of ``policy``
        (e.g. ``vllm_rollout.VLLMRolloutPolicy``); ``lora_sync`` pushes the
        trained LoRA to it every ``config.sync_every`` steps."""
        if config.rollout_workers > 1 and not getattr(rollout_policy or policy, "thread_safe", False):
            raise ValueError("rollout_workers > 1 needs a thread-safe rollout policy (vLLM)")
        self.policy = policy
        self.rollout_policy = rollout_policy
        self.lora_sync = lora_sync
        self.samples = list(samples)
        self.config = config
        self.reward = reward
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scorer_factory = scorer_factory
        self.optimizer = optimizer
        self.rng = random.Random(config.seed)
        self._order: List[int] = []
        self._pools = self._source_pools(config.source_weights)

    # -- data ---------------------------------------------------------------
    def _source_pools(self, weights: Optional[Dict[str, float]]) -> Optional[Dict[str, Any]]:
        """Per-source sample indices for weighted drawing (``None``: uniform)."""
        if not weights:
            return None
        from infozoom.data import sample_source

        pools: Dict[str, List[int]] = {}
        for index, sample in enumerate(self.samples):
            pools.setdefault(sample_source(sample), []).append(index)
        missing = sorted(set(pools) - set(weights))
        unknown = sorted(set(weights) - set(pools))
        if missing or unknown:
            raise ValueError(
                f"source weights must name exactly the training sources {sorted(pools)}; "
                f"missing {missing}, unknown {unknown}"
            )
        names = [name for name in sorted(pools) if weights[name] > 0]
        if not names:
            raise ValueError("every training source has weight zero")
        return {"names": names, "weights": [float(weights[n]) for n in names],
                "indices": pools, "orders": {n: [] for n in names}}

    def _next_batch(self) -> List[Any]:
        batch = []
        while len(batch) < self.config.images_per_step:
            if self._pools is not None:
                pools = self._pools
                name = self.rng.choices(pools["names"], weights=pools["weights"])[0]
                order = pools["orders"][name]
                if not order:
                    order.extend(pools["indices"][name])
                    self.rng.shuffle(order)
                batch.append(self.samples[order.pop()])
                continue
            if not self._order:
                self._order = list(range(len(self.samples)))
                self.rng.shuffle(self._order)
            batch.append(self.samples[self._order.pop()])
        return batch

    # -- one step -----------------------------------------------------------
    def collect(self, batch: Sequence[Any]) -> List[Dict[str, Any]]:
        """Rollouts and rewards for a batch: ``[{sample, image, trajectories}]``."""
        cfg = self.config
        sampling = SamplingConfig(cfg.max_new_tokens, cfg.temperature, cfg.top_p)
        if hasattr(self.policy, "eval_mode"):
            self.policy.eval_mode()
        sampler = self.rollout_policy or self.policy
        images = [_load_image(sample.image_path) for sample in batch]
        jobs = [(g, k) for g in range(len(batch)) for k in range(cfg.group_size)]

        def run(job: Any) -> Trajectory:
            g, _ = job
            traj = rollout(
                sampler, images[g], as_task(batch[g]), image_id=batch[g].image_id,
                max_zooms=cfg.max_zooms, sampling=sampling, crop_min_side=cfg.crop_min_side,
            )
            traj.group = g
            return traj

        if cfg.rollout_workers > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=cfg.rollout_workers) as pool:
                trajs = list(pool.map(run, jobs))
        else:
            trajs = [run(job) for job in jobs]
        groups = []
        for g, sample in enumerate(batch):
            # Rewards on the trainer's model, one image at a time.
            scorer = self.scorer_factory(sample) if self.scorer_factory else None
            trajectories = [t for t, (j, _) in zip(trajs, jobs) if j == g]
            for traj in trajectories:
                episode_reward(traj, images[g], scorer, self.reward)
            groups.append({"sample": sample, "image": images[g], "trajectories": trajectories})
        return groups

    def update(self, groups: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """One policy-gradient step on collected groups."""
        import torch

        cfg = self.config
        trajs = [t for g in groups for t in g["trajectories"]]
        advantages = group_advantages(
            [t.reward["total"] for t in trajs], [t.group for t in trajs],
            scale=cfg.advantage_scale,
        )
        images = [g["image"] for g in groups for _ in g["trajectories"]]
        work = [
            (image, traj, float(adv))
            for image, traj, adv in zip(images, trajs, advantages)
            if abs(adv) > 0
        ]
        total_tokens = sum(t.n_generated_tokens for _, t, _ in work)
        stats: Dict[str, Any] = {"trained_episodes": len(work), "trained_tokens": total_tokens}
        if not work or total_tokens == 0:
            return stats
        if hasattr(self.policy, "train_mode"):
            self.policy.train_mode()
        self.optimizer.zero_grad(set_to_none=True)
        loss_sum = kl_sum = clip_sum = 0.0
        tis_sum = gap_sum = 0.0
        tis_tokens = prompt_mismatch = 0
        for image, traj, adv in work:
            for index, turn in enumerate(traj.turns):
                if not turn.generated_ids:
                    continue
                inputs = _turn_inputs(self.policy, traj, index, image)
                if turn.behavior_logprobs is not None:
                    replayed = int(getattr(inputs.get("input_ids"), "shape", [0])[-1])
                    if turn.prompt_tokens and replayed != turn.prompt_tokens:
                        prompt_mismatch += 1
                logp = self.policy.logprobs(inputs, turn.generated_ids, grad=True)
                ref = None
                if cfg.beta > 0:
                    with self.policy.reference():
                        ref = self.policy.logprobs(inputs, turn.generated_ids, grad=False).detach()
                # One update per batch of on-policy rollouts: the old policy
                # is the current one, so the ratio is 1 and clipping is
                # inactive.  The clip terms matter once old log-probs come
                # from another engine (e.g. vLLM rollouts) or several epochs.
                out = grpo_token_loss(
                    logp, logp.detach(), adv,
                    clip_low=cfg.clip_low, clip_high=cfg.clip_high,
                    ref_logp=ref, beta=cfg.beta,
                    behavior_logp=turn.behavior_logprobs, tis_cap=cfg.tis_cap,
                )
                if out["tis"] is not None:
                    tis_sum += float(out["tis"].sum())
                    gap_sum += float((logp.detach() - out["tis"].new_tensor(turn.behavior_logprobs))
                                     .abs().sum())
                    tis_tokens += len(turn.generated_ids)
                loss = out["loss"].sum() / total_tokens
                loss.backward()
                loss_sum += float(loss.detach())
                n = len(turn.generated_ids)
                clip_sum += float(out["clip_fraction"]) * n
                if out["kl"] is not None:
                    kl_sum += float(out["kl"].detach().sum())
        params = self.policy.trainable_parameters()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        self.optimizer.step()
        stats.update({
            "loss": loss_sum,
            "kl": kl_sum / total_tokens,
            "clip_fraction": clip_sum / total_tokens,
            "grad_norm": float(grad_norm),
        })
        if tis_tokens:
            # Trainer vs sampler: mean importance weight, mean |log-prob gap|,
            # and turns whose replayed prompt length differs from the server's.
            stats.update({"tis_mean": tis_sum / tis_tokens, "rollout_logp_gap": gap_sum / tis_tokens,
                          "prompt_mismatch": prompt_mismatch})
            if prompt_mismatch:
                logger.warning("%d replayed turns differ in prompt length from the rollout server",
                               prompt_mismatch)
        return stats

    def step_metrics(self, groups: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        trajs = [t for g in groups for t in g["trajectories"]]
        gains = [x for t in trajs for x in t.reward.get("gains", [])]
        rewards = [t.reward["total"] for t in trajs]
        flat_groups = sum(
            1 for g in groups
            if len({round(t.reward["total"], 9) for t in g["trajectories"]}) == 1
        )
        return {
            "reward_mean": float(np.mean(rewards)),
            "accuracy": float(np.mean([t.correct for t in trajs])),
            "score_mean": float(np.mean([float(getattr(t, "score", 0.0) or 0.0) for t in trajs])),
            "sources": dict(Counter(_source_of(g["sample"]) for g in groups)),
            "zooms_mean": float(np.mean([t.n_zooms for t in trajs])),
            "zoom_rate": float(np.mean([t.n_zooms > 0 for t in trajs])),
            "effective_zoom_rate": float(np.mean([g > 0.0 for g in gains])) if gains else None,
            "gain_mean": float(np.mean(gains)) if gains else None,
            "cost_mean": float(np.mean([t.reward["cost"] for t in trajs])),
            "invalid_rate": float(np.mean([t.reward["invalid"] > 0 for t in trajs])),
            "generated_tokens_mean": float(np.mean([t.n_generated_tokens for t in trajs])),
            "flat_groups": flat_groups,
        }

    def train(self) -> List[Dict[str, Any]]:
        import torch

        if self.optimizer is None:
            self.optimizer = torch.optim.AdamW(
                self.policy.trainable_parameters(), lr=self.config.learning_rate, weight_decay=0.0,
            )
        log_path = self.output_dir / "train_log.jsonl"
        rollouts_path = self.output_dir / "rollouts.jsonl"
        history = []
        for step in range(1, self.config.steps + 1):
            started = time.time()
            if self.lora_sync is not None and (step - 1) % max(self.config.sync_every, 1) == 0:
                self.lora_sync.push(self.policy, step)
            groups = self.collect(self._next_batch())
            metrics = {"step": step, **self.step_metrics(groups), **self.update(groups)}
            metrics["seconds"] = round(time.time() - started, 2)
            history.append(metrics)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics) + "\n")
            with rollouts_path.open("a", encoding="utf-8") as handle:
                for group in groups:
                    source = _source_of(group["sample"])
                    for traj in group["trajectories"]:
                        record = {"step": step, "source": source, **traj.to_dict()}
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.info(
                "step %d reward %.3f acc %.3f zooms %.2f (%.0fs)",
                step, metrics["reward_mean"], metrics["accuracy"], metrics["zooms_mean"], metrics["seconds"],
            )
            if self.config.save_every and step % self.config.save_every == 0 and hasattr(self.policy, "save"):
                self.policy.save(self.output_dir / f"checkpoint-{step}")
        if hasattr(self.policy, "save"):
            self.policy.save(self.output_dir / "final")
        return history


# ---------------------------------------------------------------------------
# SFT cold start
# ---------------------------------------------------------------------------

@dataclass
class SFTConfig:
    epochs: int = 1
    learning_rate: float = 1e-4
    grad_accum: int = 8
    max_grad_norm: float = 1.0
    crop_min_side: float = 0.1
    seed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def sft_turns(row: Dict[str, Any], *, crop_min_side: float = 0.1) -> List[Dict[str, Any]]:
    """Training turns of one cold-start row: context messages, crop boxes, reply."""
    from infozoom.info_gain import expand_box

    from infozoom.sft_data import row_actions, row_task

    task = row_task(row)
    max_zooms = int(row.get("max_zooms", 3))
    actions = []
    for kind, box, answer in row_actions(row):
        if kind == "zoom":
            box = expand_box(box, pad=0.0, min_side=crop_min_side)
        actions.append((kind, box, answer))
    boxes = [box for kind, box, _ in actions if kind == "zoom"]
    turns = protocol.build_conversation(
        actions, max_zooms=max_zooms, prompt=task.agent_prompt(max_zooms), hint=task.answer_hint(),
    )
    return [
        {"messages": messages, "text": text, "boxes": boxes[: n_images - 1]}
        for messages, text, n_images in turns
    ]


def train_sft(
    policy: Any,
    rows: Sequence[Dict[str, Any]],
    *,
    config: SFTConfig,
    output_dir: str | Path,
) -> List[Dict[str, Any]]:
    """Token-level cross entropy on the assistant turns of cold-start rows."""
    import torch

    from infozoom.info_gain import crop_image

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(policy.trainable_parameters(), lr=config.learning_rate, weight_decay=0.0)
    rng = random.Random(config.seed)
    history: List[Dict[str, Any]] = []
    step = 0
    for epoch in range(config.epochs):
        order = list(rows)
        rng.shuffle(order)
        if hasattr(policy, "train_mode"):
            policy.train_mode()
        optimizer.zero_grad(set_to_none=True)
        acc_loss = acc_tokens = 0.0
        for index, row in enumerate(order, start=1):
            image = _load_image(row["image_path"])
            for turn in sft_turns(row, crop_min_side=config.crop_min_side):
                images = [image, *[crop_image(image, b) for b in turn["boxes"]]]
                inputs = policy.build_chat_inputs(turn["messages"], images)
                target = policy.assistant_target_ids(turn["messages"], turn["text"])
                logp = policy.logprobs(inputs, target, grad=True)
                loss = -logp.mean() / config.grad_accum
                loss.backward()
                acc_loss += float(-logp.detach().sum())
                acc_tokens += len(target)
            if index % config.grad_accum == 0 or index == len(order):
                torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(), config.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                record = {
                    "epoch": epoch + 1, "step": step, "rows": index,
                    "token_nll": acc_loss / max(acc_tokens, 1),
                }
                history.append(record)
                with (output / "sft_log.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
                acc_loss = acc_tokens = 0.0
    if hasattr(policy, "save"):
        policy.save(output / "final")
    return history


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    policy: Any,
    samples: Sequence[Any],
    *,
    max_zooms: int = 3,
    max_new_tokens: int = 64,
    scorer_factory: Optional[Callable[[Any], ContextScorer]] = None,
    reward: Optional[RewardConfig] = None,
    output_path: Optional[str | Path] = None,
    effective_gain: float = 0.0,
    gate_threshold: Optional[float] = None,
    record_gate: bool = False,
    gate_thresholds: Sequence[float] = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0),
    target_coverage: float = 0.5,
    runner: Optional[Callable[..., Trajectory]] = None,
) -> Dict[str, Any]:
    """Greedy episodes: accuracy, zoom use and cost (and gains with a scorer).

    ``runner`` replaces the policy's own episode (``baselines``: scripted
    random or searched zooms, then the model's answer); its extra scoring
    passes count in the token totals.

    ``prompt_tokens_mean`` sums the language-model input length of every
    turn (after visual token merging, if any) and ``generated_tokens_mean``
    the decoded tokens; with an applied gate (``gate_threshold``) both, and
    ``latency_mean_s`` (wall time without Delta-SI scoring), include the
    gate pass of every image.  ``zoom_*_tokens_mean`` count the zoom turns
    only.  ``record_gate`` runs the gate without applying it: it is left out
    of the totals and latency, and ``gate.sweep`` reports every threshold in
    ``gate_thresholds`` from the recorded entropies (the sweep needs the zoom
    episode of every image).

    ``benchmarks`` reports accuracy per benchmark and category (HR-Bench:
    averaged over cycles; open answers: ANLS in ``score``).  For samples
    with annotated ``target_boxes`` (V*Bench), ``target_hit_rate`` is the
    share of zooms covering at least ``target_coverage`` of a target box and
    ``target_found_rate`` the share of those images where some zoom does.
    """
    reward = reward or RewardConfig()
    sampling = SamplingConfig(max_new_tokens=max_new_tokens, temperature=0.0)
    if runner is not None and (gate_threshold is not None or record_gate):
        raise ValueError("the uncertainty gate is not combined with a baseline runner")
    if hasattr(policy, "eval_mode"):
        policy.eval_mode()
    from infozoom.benchmarks import benchmark_metrics, box_coverage

    def zoom_prompt(t: Trajectory) -> int:
        return sum(turn.prompt_tokens for turn in t.turns) + int(t.extra_prompt_tokens)

    def zoom_generated(t: Trajectory) -> int:
        return t.n_generated_tokens + int(t.extra_generated_tokens)

    def gate_cost(t: Trajectory, key: str) -> int:
        applied = t.gate is not None and gate_threshold is not None
        return int(t.gate.get(key) or 0) if applied else 0

    trajs: List[Trajectory] = []
    records: List[Dict[str, Any]] = []
    handle = Path(output_path).open("w", encoding="utf-8") if output_path else None
    try:
        for sample in samples:
            image = _load_image(sample.image_path)
            started = time.perf_counter()
            if runner is not None:
                traj = runner(policy, image, as_task(sample), image_id=sample.image_id,
                              max_zooms=max_zooms, sampling=sampling)
            else:
                traj = rollout(policy, image, as_task(sample), image_id=sample.image_id,
                               max_zooms=max_zooms, sampling=sampling,
                               gate_threshold=gate_threshold, record_gate=record_gate)
            traj.latency_s = time.perf_counter() - started
            if traj.gate and gate_threshold is None:
                # Recorded only: the method being measured has no gate.
                traj.latency_s -= float(traj.gate.get("latency_s") or 0.0)
            scorer = scorer_factory(sample) if scorer_factory else None
            episode_reward(traj, image, scorer, reward)
            trajs.append(traj)
            record = {
                "source": getattr(sample, "source", None),
                "category": getattr(sample, "category", None),
                "group": getattr(sample, "group", None),
                "score": traj.score if traj.answer is not None else 0.0,
                "correct": traj.correct,
                # Episode cost, an applied gate pass included (as in the summary).
                "prompt_tokens": zoom_prompt(traj) + gate_cost(traj, "prompt_tokens"),
                "generated_tokens": zoom_generated(traj) + gate_cost(traj, "generated_tokens"),
                "gate_applied": gate_threshold is not None,
            }
            targets = getattr(sample, "target_boxes", None)
            if targets:
                record["target_hits"] = [
                    any(box_coverage(box, t) >= target_coverage for t in targets) for box in traj.boxes
                ]
            records.append(record)
            if handle:
                handle.write(json.dumps({**traj.to_dict(), **record}, ensure_ascii=False) + "\n")
    finally:
        if handle:
            handle.close()
    gains = [g for t in trajs for g in t.reward.get("gains", [])]
    n = max(len(trajs), 1)
    gated = [t for t in trajs if t.gate]
    gate_summary = None
    if gated:
        gate_records = [
            {"gate": t.gate, "correct": t.correct,
             "prompt_tokens": zoom_prompt(t), "generated_tokens": zoom_generated(t)}
            for t in gated
        ]
        gate_summary = {
            "threshold": gate_threshold,
            "pass_rate": sum(bool(t.gate.get("passed")) for t in gated) / len(gated),
            "prompt_tokens_mean": sum(int(t.gate.get("prompt_tokens") or 0) for t in gated) / len(gated),
            "sweep": gate_sweep(gate_records, gate_thresholds) if gate_threshold is None else None,
        }
    hits = [h for r in records for h in r.get("target_hits", [])]
    with_targets = [r for r in records if "target_hits" in r]
    return {
        "n_images": len(trajs),
        "accuracy": sum(t.correct for t in trajs) / n,
        "score_mean": sum(r["score"] for r in records) / n,
        "benchmarks": benchmark_metrics(records) if any(r["source"] for r in records) else None,
        "target_hit_rate": sum(hits) / len(hits) if hits else None,
        "target_found_rate": (
            sum(any(r["target_hits"]) for r in with_targets) / len(with_targets)
            if with_targets else None
        ),
        "zoom_rate": sum(t.n_zooms > 0 for t in trajs) / n,
        "zooms_mean": sum(t.n_zooms for t in trajs) / n,
        "effective_zoom_rate": (
            sum(g > effective_gain for g in gains) / len(gains) if gains else None
        ),
        "cost_mean": sum(t.reward["cost"] for t in trajs) / n,
        "invalid_rate": sum(t.reward["invalid"] > 0 for t in trajs) / n,
        "generated_tokens_mean": (
            sum(zoom_generated(t) + gate_cost(t, "generated_tokens") for t in trajs) / n
        ),
        "prompt_tokens_mean": (
            sum(zoom_prompt(t) + gate_cost(t, "prompt_tokens") for t in trajs) / n
        ),
        "zoom_generated_tokens_mean": sum(zoom_generated(t) for t in trajs) / n,
        "zoom_prompt_tokens_mean": sum(zoom_prompt(t) for t in trajs) / n,
        "latency_mean_s": (
            sum(t.latency_s or 0.0 for t in trajs) / n
        ),
        "gate": gate_summary,
    }
