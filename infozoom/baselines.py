# -*- coding: utf-8 -*-
"""Training-free zoom baselines on the policy's own base model.

Both are episode runners for ``grpo.evaluate`` (``eval --baseline``).  They
choose the zoom boxes themselves, show the crops to the model in the same
conversation format as a learned policy (``<zoom>`` turns followed by
observations), and then let the model answer:

* ``random``: ``max_zooms`` square boxes of side ``side`` at random
  positions (seeded by the image id), the matched-budget control for "does
  *where* the policy zooms matter";
* ``search``: confidence-guided hierarchical search in the spirit of
  ZoomEye (Shen et al., 2024).  The image is a quadtree.  At each level the
  model answers once per child region, with its reply forced to open with
  ``<answer>``, and the child with the lowest answer entropy (the gate
  statistic, ``gate.forced_answer``) is chosen.  The search stops at
  ``max_zooms`` levels, when the entropy reaches ``threshold``, or when no
  child lowers it.  ZoomEye's own confidence prompts ("is the object
  visible?") need a named target object and are not reproduced.

The search pays for every scoring pass: their input and generated tokens
are added to the episode (``Trajectory.extra_*``), so ``eval`` and
``pareto`` count them.
"""

from __future__ import annotations

import math
import random
import zlib
from typing import Any, List, Optional, Sequence, Tuple

from infozoom import protocol
from infozoom.env import SamplingConfig, Trajectory, Turn
from infozoom.info_gain import crop_image, expand_box
from infozoom.tasks import TaskSpec

Box = Tuple[float, float, float, float]


def _conversation(task: TaskSpec, image: Any, boxes: Sequence[Box], max_zooms: int,
                  crop_min_side: float) -> Tuple[List[Any], List[Any], List[Box], List[Any]]:
    """Messages and images after scripted zooms on ``boxes``.

    The last observation says no zoom is left: the runner has chosen all its
    zooms, and the model is asked to answer (a zoom reply is invalid).
    """
    hint = task.answer_hint()
    messages = [protocol.first_user_message(task.agent_prompt(max_zooms))]
    images = [image]
    shown: List[Box] = []
    crops: List[Any] = []
    for k, raw in enumerate(boxes):
        box = expand_box(tuple(raw), pad=0.0, min_side=crop_min_side)
        messages.append(protocol.text_message("assistant", protocol.zoom_text(tuple(round(v, 2) for v in raw))))
        crop = crop_image(image, box)
        images.append(crop)
        crops.append(crop)
        shown.append(box)
        left = 0 if k == len(boxes) - 1 else max(int(max_zooms) - k - 1, 0)
        messages.append(protocol.observation_message(box, left, hint))
    return messages, images, shown, crops


def scripted_rollout(
    policy: Any,
    image: Any,
    task: TaskSpec,
    boxes: Sequence[Box],
    *,
    image_id: str = "",
    max_zooms: int = 3,
    sampling: Optional[SamplingConfig] = None,
    crop_min_side: float = 0.1,
    answer_turns: int = 2,
) -> Trajectory:
    """Zoom on ``boxes`` (scripted), then let the model answer.

    The model gets ``answer_turns`` turns; a zoom or an unreadable reply in
    them is invalid and answered with a correction.
    """
    sampling = sampling or SamplingConfig(temperature=0.0)
    messages, images, shown, crops = _conversation(task, image, boxes, max_zooms, crop_min_side)
    hint = task.answer_hint()
    traj = Trajectory(image_id=image_id, gold=task.gold)
    traj.boxes.extend(shown)
    traj.crops.extend(crops)
    for k, box in enumerate(shown):
        traj.turns.append(Turn(
            messages=[], n_images=k + 1, generated_ids=[], text=protocol.zoom_text(box),
            action={"kind": "zoom", "box": list(box), "scripted": True}, prompt_tokens=0,
        ))
    for _ in range(max(int(answer_turns), 1)):
        inputs = policy.build_chat_inputs(messages, images)
        ids = list(policy.generate_ids(inputs, max_new_tokens=sampling.max_new_tokens,
                                       temperature=sampling.temperature, top_p=sampling.top_p))
        text = policy.decode(ids)
        action = protocol.parse_action(text)
        prompt_tokens = int(getattr(policy, "last_prompt_tokens", 0) or 0)
        if prompt_tokens <= 0 and inputs.get("input_ids") is not None:
            prompt_tokens = int(getattr(inputs["input_ids"], "shape", [0])[-1])
        traj.turns.append(Turn(messages=protocol.snapshot(messages), n_images=len(images),
                               generated_ids=ids, text=text, action=action.to_dict(),
                               prompt_tokens=prompt_tokens))
        messages.append(protocol.text_message("assistant", text))
        if action.kind == "answer":
            traj.answer = action.answer
            traj.correct = task.is_correct(action.answer)
            traj.score = task.score(action.answer)
            return traj
        traj.n_invalid += 1
        messages.append(protocol.text_message("user", protocol.correction_text(0, hint)))
    traj.truncated = True
    return traj


def _rng(image_id: str, seed: int) -> random.Random:
    return random.Random(zlib.crc32(f"{seed}:{image_id}".encode("utf-8")))


def random_boxes(rng: random.Random, n: int, side: float) -> List[Box]:
    side = min(max(float(side), 0.0), 1.0)
    out = []
    for _ in range(int(n)):
        x, y = rng.uniform(0.0, 1.0 - side), rng.uniform(0.0, 1.0 - side)
        out.append((x, y, x + side, y + side))
    return out


class RandomZoomRunner:
    """``max_zooms`` random square crops, then the model's answer."""

    name = "random"

    def __init__(self, *, side: float = 0.5, seed: int = 0, crop_min_side: float = 0.1) -> None:
        self.side = float(side)
        self.seed = int(seed)
        self.crop_min_side = crop_min_side

    def __call__(self, policy: Any, image: Any, task: TaskSpec, *, image_id: str, max_zooms: int,
                 sampling: SamplingConfig) -> Trajectory:
        boxes = random_boxes(_rng(image_id, self.seed), max_zooms, self.side)
        return scripted_rollout(policy, image, task, boxes, image_id=image_id, max_zooms=max_zooms,
                                sampling=sampling, crop_min_side=self.crop_min_side)


def quadrants(box: Box) -> List[Box]:
    x1, y1, x2, y2 = box
    mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return [(x1, y1, mx, my), (mx, y1, x2, my), (x1, my, mx, y2), (mx, my, x2, y2)]


class SearchRunner:
    """Confidence-guided quadtree search (ZoomEye-style), then the answer."""

    name = "search"

    def __init__(self, *, threshold: float = 0.3, crop_min_side: float = 0.1,
                 max_new_tokens: int = 24) -> None:
        self.threshold = float(threshold)
        self.crop_min_side = crop_min_side
        self.max_new_tokens = int(max_new_tokens)

    def _entropy(self, policy: Any, image: Any, task: TaskSpec, boxes: Sequence[Box], max_zooms: int,
                 cost: List[int]) -> float:
        from infozoom.gate import forced_answer

        messages, images, _, _ = _conversation(task, image, boxes, max_zooms, self.crop_min_side)
        result = forced_answer(policy, messages, images, max_new_tokens=self.max_new_tokens)
        cost[0] += int(result.prompt_tokens or 0)
        cost[1] += int(result.generated_tokens or 0)
        return math.inf if result.entropy_max is None else float(result.entropy_max)

    def search(self, policy: Any, image: Any, task: TaskSpec, max_zooms: int) -> Tuple[List[Box], List[int]]:
        cost = [0, 0]
        chosen: List[Box] = []
        region: Box = (0.0, 0.0, 1.0, 1.0)
        current = self._entropy(policy, image, task, chosen, max_zooms, cost)
        for _ in range(int(max_zooms)):
            if current <= self.threshold:
                break
            scored = [(self._entropy(policy, image, task, [*chosen, child], max_zooms, cost), child)
                      for child in quadrants(region)]
            best, child = min(scored, key=lambda item: item[0])
            if not best < current:
                break
            chosen.append(child)
            region, current = child, best
        return chosen, cost

    def __call__(self, policy: Any, image: Any, task: TaskSpec, *, image_id: str, max_zooms: int,
                 sampling: SamplingConfig) -> Trajectory:
        boxes, cost = self.search(policy, image, task, max_zooms)
        traj = scripted_rollout(policy, image, task, boxes, image_id=image_id, max_zooms=max_zooms,
                                sampling=sampling, crop_min_side=self.crop_min_side)
        traj.extra_prompt_tokens, traj.extra_generated_tokens = cost
        return traj


def make_runner(name: str, *, side: float = 0.5, threshold: float = 0.3, seed: int = 0) -> Optional[Any]:
    if name in (None, "", "none"):
        return None
    if name == "random":
        return RandomZoomRunner(side=side, seed=seed)
    if name == "search":
        return SearchRunner(threshold=threshold)
    raise ValueError(f"unknown baseline {name!r}")
