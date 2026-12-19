# -*- coding: utf-8 -*-
"""Multi-turn zoom episodes.

A policy is any object with

* ``build_chat_inputs(messages, images) -> inputs``
* ``generate_ids(inputs, max_new_tokens=..., temperature=..., top_p=...) -> ids``
* ``decode(ids) -> str``

(``infozoom.policy.HFPolicy`` wraps ``ModelAdapter``.)  Every turn stores
the exact message list and number of images the policy saw, so training
rebuilds the same context with the same chat template instead of relying on
templates being prefix-stable across turns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from infozoom.info_gain import Box, crop_image, expand_box
from infozoom import protocol
from infozoom.tasks import as_task


@dataclass
class SamplingConfig:
    max_new_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 1.0


@dataclass
class Turn:
    messages: List[Dict[str, Any]]   # context before this assistant turn
    n_images: int                    # images in that context (full photo + crops)
    generated_ids: List[int]
    text: str
    action: Dict[str, Any]
    prompt_tokens: int = 0
    # Log-probs of ``generated_ids`` under the sampling engine, when it is
    # not the trainer's model (vLLM rollouts); not serialised.
    behavior_logprobs: Optional[List[float]] = None


@dataclass
class Trajectory:
    image_id: str
    gold: str
    turns: List[Turn] = field(default_factory=list)
    boxes: List[Box] = field(default_factory=list)       # executed zooms (crop boxes)
    crops: List[Any] = field(default_factory=list)       # PIL crops, not serialised
    answer: Optional[str] = None
    correct: bool = False
    score: float = 0.0                   # accuracy reward: 0/1, ANLS for open answers
    # Model passes outside the turns (a test-time search), paid by the episode.
    extra_prompt_tokens: int = 0
    extra_generated_tokens: int = 0
    n_invalid: int = 0
    truncated: bool = False
    reward: Dict[str, Any] = field(default_factory=dict)
    group: int = 0
    gate: Optional[Dict[str, Any]] = None    # uncertainty-gate record (eval only)
    latency_s: Optional[float] = None

    @property
    def n_zooms(self) -> int:
        return len(self.boxes)

    @property
    def n_generated_tokens(self) -> int:
        return sum(len(turn.generated_ids) for turn in self.turns)

    def images(self, image: Any, n_images: int) -> List[Any]:
        """The images a turn with ``n_images`` saw: full photo, then crops."""
        return [image, *self.crops[: max(n_images - 1, 0)]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "gold": self.gold,
            "group": self.group,
            "answer": self.answer,
            "correct": self.correct,
            "score": self.score,
            "n_zooms": self.n_zooms,
            "n_invalid": self.n_invalid,
            "truncated": self.truncated,
            "boxes": [list(b) for b in self.boxes],
            "turns": [
                {"text": t.text, "action": t.action, "n_images": t.n_images,
                 "n_generated_tokens": len(t.generated_ids), "prompt_tokens": t.prompt_tokens}
                for t in self.turns
            ],
            "reward": self.reward,
            "gate": self.gate,
            "latency_s": self.latency_s,
            "extra_prompt_tokens": self.extra_prompt_tokens,
            "extra_generated_tokens": self.extra_generated_tokens,
        }


def rollout(
    policy: Any,
    image: Any,
    gold: Any,
    *,
    image_id: str = "",
    max_zooms: int = 3,
    sampling: Optional[SamplingConfig] = None,
    prompt: Optional[str] = None,
    crop_pad: float = 0.0,
    crop_min_side: float = 0.1,
    gate_threshold: Optional[float] = None,
    record_gate: bool = False,
) -> Trajectory:
    """Run one episode: at most ``max_zooms`` zooms, then an answer.

    ``gold`` is a gold country or a ``tasks.TaskSpec``; the task gives the
    first prompt (unless ``prompt`` is set) and judges the answer.

    The episode ends at the first answer, or after ``max_zooms + 1`` turns
    (truncated, scored as wrong).  An invalid reply costs a turn and gets a
    correction message; a zoom after the budget is spent counts as invalid.

    With ``gate_threshold`` (or ``record_gate``) the uncertainty gate runs
    first (``infozoom.gate``); a confident answer ends the episode with no
    zoom when a threshold is given.  ``record_gate`` only records it.
    """
    sampling = sampling or SamplingConfig()
    task = as_task(gold)
    prompt = prompt or task.agent_prompt(max_zooms)
    hint = task.answer_hint()
    traj = Trajectory(image_id=image_id, gold=task.gold)
    if gate_threshold is not None or record_gate:
        import time

        from infozoom import gate as gate_mod

        started = time.perf_counter()
        result = gate_mod.score_gate(
            gate_mod.answer_gate(policy, image, max_zooms=max_zooms, prompt=prompt), task,
        )
        result.latency_s = time.perf_counter() - started
        result.passed = gate_mod.passes(result, gate_threshold)
        traj.gate = result.to_dict()
        if result.passed:
            traj.answer = result.answer
            traj.correct = bool(result.correct)
            traj.score = float(result.score or 0.0)
            return traj
    messages = [protocol.first_user_message(prompt)]
    images = [image]
    for _ in range(int(max_zooms) + 1):
        inputs = policy.build_chat_inputs(messages, images)
        ids = list(policy.generate_ids(
            inputs,
            max_new_tokens=sampling.max_new_tokens,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
        ))
        text = policy.decode(ids)
        action = protocol.parse_action(text)
        zooms_left = int(max_zooms) - traj.n_zooms
        if action.kind == "zoom" and zooms_left <= 0:
            action = protocol.Action("invalid", reason="zoom budget spent")
        behavior = getattr(policy, "last_logprobs", None)
        input_ids = inputs.get("input_ids")
        # The language-model input length (after any visual token merging).
        prompt_tokens = int(getattr(policy, "last_prompt_tokens", 0) or 0)
        if prompt_tokens <= 0 and input_ids is not None:
            prompt_tokens = int(getattr(input_ids, "shape", [0])[-1])
        traj.turns.append(Turn(
            messages=protocol.snapshot(messages),
            n_images=len(images),
            generated_ids=ids,
            text=text,
            action=action.to_dict(),
            prompt_tokens=prompt_tokens,
            behavior_logprobs=None if behavior is None else list(behavior),
        ))
        messages.append(protocol.text_message("assistant", text))
        if action.kind == "answer":
            traj.answer = action.answer
            traj.correct = task.is_correct(action.answer)
            traj.score = task.score(action.answer)
            return traj
        if action.kind == "zoom":
            box = expand_box(action.box, pad=crop_pad, min_side=crop_min_side)
            traj.boxes.append(box)
            crop = crop_image(image, box)
            traj.crops.append(crop)
            images.append(crop)
            messages.append(protocol.observation_message(box, zooms_left - 1, hint))
        else:
            traj.n_invalid += 1
            messages.append(protocol.text_message("user", protocol.correction_text(zooms_left, hint)))
    traj.truncated = True
    return traj
