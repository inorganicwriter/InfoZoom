# -*- coding: utf-8 -*-
"""Action protocol for zoom-in episodes.

The policy sees the full photo and replies with exactly one action:

* ``<zoom>[x1, y1, x2, y2]</zoom>`` -- coordinates are fractions of the
  ORIGINAL photo (not of the last crop), so every zoom is comparable with
  the Delta-SI crops of ``info-gain``;
* ``<answer>...</answer>``: a country name, an option letter or a short
  answer, depending on the task (``tasks.TaskSpec``).

Each zoom returns the crop as a new user turn (image first, then a short
text with the remaining budget).  The first action tag in a reply counts.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from infozoom.info_gain import Box, normalize_box

AGENT_PROMPT = (
    "Identify the country where this photo was taken.\n"
    "Before answering you may look at a region of the photo at higher "
    "resolution. To zoom, reply with <zoom>[x1, y1, x2, y2]</zoom>, where the "
    "numbers are fractions (0 to 1) of the original photo's width and height. "
    "To answer, reply with <answer>country name</answer>.\n"
    "Reply with exactly one action. You can zoom at most {max_zooms} times."
)
DEFAULT_HINT = "country name"
OBSERVATION_TEXT = "Zoomed view of [{box}]. Zooms left: {left}. Reply with exactly one action."
FINAL_OBSERVATION_TEXT = (
    "Zoomed view of [{box}]. No zooms left: answer now with <answer>{hint}</answer>."
)
INVALID_TEXT = (
    "Invalid action. Reply with <zoom>[x1, y1, x2, y2]</zoom> or "
    "<answer>{hint}</answer>. Zooms left: {left}."
)
NO_ZOOM_LEFT_TEXT = "No zooms left: answer now with <answer>{hint}</answer>."

_ACTION = re.compile(
    r"<(?P<tag>zoom|answer)>\s*(?P<body>.*?)\s*</(?P=tag)>",
    re.IGNORECASE | re.DOTALL,
)
_NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


@dataclass
class Action:
    kind: str                      # zoom | answer | invalid
    box: Optional[Box] = None
    answer: str = ""
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "box": list(self.box) if self.box is not None else None,
            "answer": self.answer,
            "reason": self.reason,
        }


def format_box(box: Sequence[float]) -> str:
    return ", ".join(f"{float(v):.2f}" for v in box)


def zoom_text(box: Sequence[float]) -> str:
    return f"<zoom>[{format_box(box)}]</zoom>"


def answer_text(answer: str) -> str:
    return f"<answer>{answer}</answer>"


def parse_action(text: str, *, min_side: float = 0.02) -> Action:
    """Parse the first action tag of a reply."""
    match = _ACTION.search(text or "")
    if match is None:
        return Action("invalid", reason="no action tag")
    tag, body = match.group("tag").lower(), match.group("body").strip()
    if tag == "answer":
        answer = body.strip().strip(" .\"'*`").strip()
        if not answer:
            return Action("invalid", reason="empty answer")
        return Action("answer", answer=answer)
    numbers = [float(v) for v in _NUMBER.findall(body)]
    if len(numbers) != 4:
        return Action("invalid", reason=f"zoom needs 4 numbers, got {len(numbers)}")
    if any(v < -0.01 or v > 1.01 for v in numbers):
        return Action("invalid", reason="zoom coordinates outside [0, 1]")
    box = normalize_box(numbers)
    if box is None or min(box[2] - box[0], box[3] - box[1]) < min_side:
        return Action("invalid", reason="degenerate zoom box")
    return Action("zoom", box=box)


def first_user_message(prompt: str) -> Dict[str, Any]:
    return {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}


def observation_message(box: Box, zooms_left: int, hint: str = DEFAULT_HINT) -> Dict[str, Any]:
    template = OBSERVATION_TEXT if zooms_left > 0 else FINAL_OBSERVATION_TEXT
    text = template.format(box=format_box(box), left=zooms_left, hint=hint)
    return {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}


def text_message(role: str, text: str) -> Dict[str, Any]:
    return {"role": role, "content": [{"type": "text", "text": text}]}


def agent_prompt(max_zooms: int) -> str:
    return AGENT_PROMPT.format(max_zooms=int(max_zooms))


def snapshot(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deep copy of a message list (safe to store with a turn)."""
    return copy.deepcopy(messages)


def count_image_slots(messages: Sequence[Dict[str, Any]]) -> int:
    return sum(
        1
        for message in messages
        for part in (message.get("content") if isinstance(message.get("content"), list) else [])
        if isinstance(part, dict) and part.get("type") == "image"
    )


def correction_text(zooms_left: int, hint: str = DEFAULT_HINT) -> str:
    if zooms_left > 0:
        return INVALID_TEXT.format(left=zooms_left, hint=hint)
    return NO_ZOOM_LEFT_TEXT.format(hint=hint)


def build_conversation(
    actions: Sequence[Tuple[str, Optional[Box], str]],
    *,
    max_zooms: int,
    prompt: Optional[str] = None,
    hint: str = DEFAULT_HINT,
) -> List[Tuple[List[Dict[str, Any]], str, int]]:
    """Turn-by-turn contexts for a scripted trajectory (SFT).

    ``actions`` is a list of ``(kind, box, answer)``.  Returns, per
    assistant turn, ``(messages_before_turn, assistant_text, n_images)``,
    exactly as ``env.rollout`` would have shown them.
    """
    messages = [first_user_message(prompt or agent_prompt(max_zooms))]
    turns = []
    zooms = 0
    for kind, box, answer in actions:
        text = zoom_text(box) if kind == "zoom" else answer_text(answer)
        turns.append((snapshot(messages), text, count_image_slots(messages)))
        messages.append(text_message("assistant", text))
        if kind == "zoom":
            zooms += 1
            messages.append(observation_message(box, max_zooms - zooms, hint))
    return turns
