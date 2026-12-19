# -*- coding: utf-8 -*-
"""Cold-start trajectories ("glance -> zoom -> answer") from Delta-SI rows.

Each ``info-gain`` row (run with ``--generate`` and ``--steps`` >= 1)
gives the greedy crop sequence with its marginal gains and whether the model
answered correctly with the photo alone and with the top crop.  Rules:

* ``direct``: the photo alone is answered correctly and the best crop gains
  less than ``gain_threshold`` -> answer at once (teaches not to zoom).
* ``zoom``: the greedy crops whose marginal gain reaches ``gain_threshold``
  (at most ``max_zooms``), then the gold answer, kept only when there is
  evidence the zoom leads to the answer (the top crop was answered correctly,
  or the photo alone already was).
* otherwise the image is skipped: no informative region and a wrong answer
  would teach guessing.

Boxes are the padded crop boxes that were scored, rounded to two decimals,
exactly as the policy would write them.  A row of a non-country task keeps
its ``task`` (``tasks.TaskSpec.to_dict()``), which gives the prompt and the
answer format of the trajectory.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from infozoom import protocol
from infozoom.tasks import TaskSpec


def row_task(row: Dict[str, Any]) -> TaskSpec:
    """Task of an info-gain or SFT row (geolocation when it has none)."""
    return TaskSpec.from_dict(row.get("task"), gold=str(row.get("gold") or row.get("gold_answer") or ""))


def plan_actions(
    row: Dict[str, Any],
    *,
    gain_threshold: float = 0.05,
    max_zooms: int = 3,
) -> Tuple[Optional[List[Tuple[str, Optional[Tuple[float, ...]], str]]], str]:
    """``(actions, kind)`` for one info-gain row; ``actions`` is ``None`` to skip."""
    if not row.get("valid", True):
        return None, "invalid_row"
    gold = str(row.get("gold_answer") or "")
    if not gold:
        return None, "no_gold"
    generation = row.get("generation") or {}
    if "base" not in generation or "top" not in generation:
        # Without the greedy answers there is no evidence for either rule.
        return None, "no_generation"
    base_correct = bool((generation.get("base") or {}).get("correct"))
    top_correct = (generation.get("top") or {}).get("correct")
    boxes = {c["candidate_id"]: c["box"] for c in row.get("candidates", [])}
    steps = sorted(row.get("steps", []), key=lambda s: int(s["step"]))

    zooms: List[Tuple[float, ...]] = []
    for step in steps[: max(int(max_zooms), 0)]:
        if float(step.get("chosen_delta_si", 0.0)) < gain_threshold:
            break
        box = boxes.get(step.get("chosen"))
        if box is None:
            break
        zooms.append(tuple(round(float(v), 2) for v in box))

    answer = [("answer", None, gold)]
    if not zooms:
        return (answer, "direct") if base_correct else (None, "skip_uninformative")
    if top_correct is False and not base_correct:
        return None, "skip_zoom_not_helpful"
    return [("zoom", box, "") for box in zooms] + answer, f"zoom{len(zooms)}"


def build_sft_rows(
    rows: Iterable[Dict[str, Any]],
    image_paths: Dict[str, str],
    *,
    gain_threshold: float = 0.05,
    max_zooms: int = 3,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """SFT rows plus a count of why images were kept or skipped."""
    out: List[Dict[str, Any]] = []
    counts: Counter = Counter()
    for row in rows:
        image_id = str(row.get("image_id"))
        if image_id not in image_paths:
            counts["skip_no_image"] += 1
            continue
        actions, kind = plan_actions(row, gain_threshold=gain_threshold, max_zooms=max_zooms)
        counts[kind] += 1
        if actions is None:
            continue
        out.append({
            "image_id": image_id,
            "image_path": image_paths[image_id],
            "gold": row["gold_answer"],
            "task": row.get("task"),
            "kind": kind,
            "max_zooms": int(max_zooms),
            "actions": [
                {"type": k, "box": list(b) if b is not None else None, "answer": a}
                for k, b, a in actions
            ],
        })
    if counts["no_generation"]:
        raise ValueError(
            f"{counts['no_generation']} info-gain rows have no generation check "
            "(base/top answers); rerun info-gain with --generate"
        )
    return out, dict(counts)


def box_sft_rows(
    samples: Iterable[Any],
    *,
    max_zooms: int = 3,
    pad: float = 0.1,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Baseline cold start from annotated evidence boxes (no Delta-SI).

    One zoom on the box enclosing a sample's ``target_boxes``, padded by
    ``pad`` of its size on each side, then the gold answer: the supervised
    "look here" signal of Visual-CoT-style training.  Samples without boxes
    are skipped.
    """
    from infozoom.tasks import as_task

    out: List[Dict[str, Any]] = []
    counts: Counter = Counter()
    for sample in samples:
        boxes = getattr(sample, "target_boxes", None) or []
        if not boxes:
            counts["skip_no_box"] += 1
            continue
        x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
        box = [round(min(max(v, 0.0), 1.0), 2) for v in (x1 - dx, y1 - dy, x2 + dx, y2 + dy)]
        if box[2] <= box[0] or box[3] <= box[1]:
            counts["skip_degenerate_box"] += 1
            continue
        task = as_task(sample)
        counts["box"] += 1
        out.append({
            "image_id": sample.image_id,
            "image_path": sample.image_path,
            "gold": sample.gold,
            "task": task.to_dict() if task.answer_type != "country" else None,
            "kind": "box",
            "max_zooms": int(max_zooms),
            "actions": [{"type": "zoom", "box": box, "answer": ""},
                        {"type": "answer", "box": None, "answer": task.gold}],
        })
    return out, dict(counts)


def row_actions(row: Dict[str, Any]) -> List[Tuple[str, Optional[Tuple[float, ...]], str]]:
    return [
        (a["type"], tuple(a["box"]) if a.get("box") else None, a.get("answer", ""))
        for a in row["actions"]
    ]


def export_messages(
    row: Dict[str, Any],
    crop_dir: Path,
    *,
    crop_min_side: float = 0.1,
) -> Dict[str, Any]:
    """One row in the common ``messages`` + ``images`` format (ms-swift,
    LLaMA-Factory): ``<image>`` placeholders in order, crops saved to disk."""
    from PIL import Image

    from infozoom.info_gain import crop_image, expand_box

    actions = row_actions(row)
    max_zooms = int(row.get("max_zooms", 3))
    task = row_task(row)
    images = [row["image_path"]]
    messages: List[Dict[str, str]] = [
        {"role": "user", "content": "<image>" + task.agent_prompt(max_zooms)}
    ]
    zooms = 0
    with Image.open(row["image_path"]) as source:
        photo = source.convert("RGB")
    for kind, box, answer in actions:
        text = protocol.zoom_text(box) if kind == "zoom" else protocol.answer_text(answer)
        messages.append({"role": "assistant", "content": text})
        if kind != "zoom":
            continue
        zooms += 1
        crop_box = expand_box(box, pad=0.0, min_side=crop_min_side)
        path = crop_dir / f"{row['image_id']}_z{zooms}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        crop_image(photo, crop_box).save(path, quality=95)
        images.append(str(path))
        observation = protocol.observation_message(crop_box, max_zooms - zooms, task.answer_hint())
        messages.append({"role": "user", "content": "<image>" + observation["content"][1]["text"]})
    return {"messages": messages, "images": images}


def write_jsonl(path: str | Path, rows: Sequence[Dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
