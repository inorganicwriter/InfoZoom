# -*- coding: utf-8 -*-
"""Episode reward: accuracy + clipped marginal Delta-SI - visual-token cost.

    R = accuracy
        + lambda_info * sum_k clip(dSI(c_k | c_<k), 0, tau)
        - lambda_cost * (image tokens of all crops / image tokens of the photo)
        - invalid_penalty * (invalid replies + truncation)
        + tool_bonus * [accuracy > 0 and at least one zoom]

* The last term is the conditional tool reward of DeepEyes (Zheng et al.,
  2025, Eq. 2), off by default; with ``lambda_info = lambda_cost = 0`` the
  reward is the DeepEyes baseline (accuracy, format, conditional bonus).

* accuracy is 1/0 for countries and option letters and ANLS for open
  answers (``tasks.TaskSpec.score``).
* The Delta-SI terms use the gold answer and the fixed question of
  ``info-gain`` (``TaskSpec.scorer_prompt``); they are a training-only
  (privileged) signal.
* They are scored by a frozen scorer (the base model with LoRA disabled), so
  the policy cannot raise its reward by changing its own likelihoods.
* Each zoom is scored given the crops before it, so re-zooming on content
  already shown earns nothing while still paying the token cost.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from infozoom.info_gain import INFO_GAIN_PROMPT, AnswerScore, score_answer


@dataclass
class RewardConfig:
    lambda_info: float = 1.0
    tau: float = 1.0
    lambda_cost: float = 0.1
    invalid_penalty: float = 0.2
    tool_bonus: float = 0.0                 # DeepEyes-style: paid only when right and zoomed
    scorer_prompt: str = INFO_GAIN_PROMPT   # geolocation; other tasks use their own question

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


BoxKey = Tuple[Tuple[float, ...], ...]


class ContextScorer:
    """Gold-answer likelihood of ``[photo, *crops]`` with a per-image cache.

    ``score_fn(images) -> AnswerScore``; by default it is
    ``score_answer(adapter, images, prompt, gold)`` run inside
    ``reference_context`` (LoRA disabled).
    """

    def __init__(
        self,
        score_fn: Callable[[List[Any]], AnswerScore],
    ) -> None:
        self.score_fn = score_fn
        self.cache: Dict[BoxKey, AnswerScore] = {}
        self.calls = 0

    @classmethod
    def for_adapter(
        cls,
        adapter: Any,
        gold: Any,
        *,
        prompt: str = INFO_GAIN_PROMPT,
        reference_context: Optional[Callable[[], Any]] = None,
    ) -> "ContextScorer":
        """``gold``: a gold country (scored with ``prompt``) or a ``TaskSpec``."""
        import contextlib

        from infozoom.tasks import as_task

        task = as_task(gold)
        prompt = task.scorer_prompt(prompt)
        gold = task.target()

        def score(images: List[Any]) -> AnswerScore:
            ctx = reference_context() if reference_context else contextlib.nullcontext()
            with ctx:
                return score_answer(adapter, images, prompt, gold)

        return cls(score)

    def score(self, image: Any, crops: Sequence[Any], boxes: Sequence[Sequence[float]]) -> AnswerScore:
        key: BoxKey = tuple(tuple(round(float(v), 4) for v in box) for box in boxes)
        if key not in self.cache:
            self.calls += 1
            self.cache[key] = self.score_fn([image, *crops])
        return self.cache[key]


def marginal_gains(scorer: ContextScorer, image: Any, crops: Sequence[Any], boxes: Sequence[Any]) -> Tuple[List[float], List[AnswerScore]]:
    """dSI of each crop given the crops before it, and every context score."""
    scores = [scorer.score(image, crops[:k], boxes[:k]) for k in range(len(boxes) + 1)]
    gains = [scores[k + 1].logp_mean - scores[k].logp_mean for k in range(len(boxes))]
    return gains, scores


def episode_reward(
    trajectory: Any,
    image: Any,
    scorer: Optional[ContextScorer],
    config: RewardConfig,
) -> Dict[str, Any]:
    """Reward breakdown for one trajectory (also stored on it)."""
    # An exact answer scores 1; ``score`` adds partial credit (ANLS).
    accuracy = max(float(getattr(trajectory, "score", 0.0) or 0.0), 1.0 if trajectory.correct else 0.0)
    gains: List[float] = []
    cost = 0.0
    if trajectory.boxes and scorer is not None:
        gains, scores = marginal_gains(scorer, image, trajectory.crops, trajectory.boxes)
        base_tokens = max(scores[0].n_image_tokens, 1)
        cost = (scores[-1].n_image_tokens - scores[0].n_image_tokens) / base_tokens
    elif trajectory.boxes:
        cost = float(len(trajectory.boxes))
    info = sum(min(max(g, 0.0), config.tau) for g in gains)
    invalid = trajectory.n_invalid + (1 if trajectory.truncated else 0)
    tool = 1.0 if accuracy > 0 and trajectory.boxes else 0.0
    total = (
        accuracy
        + config.lambda_info * info
        - config.lambda_cost * cost
        - config.invalid_penalty * invalid
        + config.tool_bonus * tool
    )
    breakdown = {
        "total": float(total),
        "accuracy": accuracy,
        "info": float(info),
        "gains": [float(g) for g in gains],
        "cost": float(cost),
        "invalid": int(invalid),
        "tool": tool,
    }
    trajectory.reward = breakdown
    return breakdown
