# -*- coding: utf-8 -*-
"""Crop information gain (Delta-SI) for open-weight MLLMs.

For one image and its gold country ``y*`` the information gain of a crop
``c`` given the crops already shown ``C`` is

    dSI(c | C) = mean_t log P(y*_t | y*_<t, [v, C, c], q)
               - mean_t log P(y*_t | y*_<t, [v, C],    q)

where ``v`` is the full image, every crop is cut from the original-resolution
image and encoded with the same image budget as ``v``, and ``q`` is one fixed
question text shared by all conditions, so only the images change.  The answer
tokens are identical in both terms, so the length normalisation is a constant
per image.  With ``C`` empty this is the single-crop gain; later greedy steps
give the marginal gain, which is zero for a repeated crop of known content.

Optional closed-set variant (``dH``): the entropy drop of the model's
distribution over a candidate country set, normalised within that set.

Candidate crops come from the model's own clue boxes (self-reported regions),
a uniform grid, and size-matched random boxes (null for the clue boxes).
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from infozoom.geography import normalize_country

logger = logging.getLogger(__name__)

INFO_GAIN_PROMPT = (
    "The first image is a photo. Any further images are enlarged crops of "
    "regions of that same photo.\n"
    "In which country was the photo taken? Answer with the English name of "
    "the country only."
)

Box = Tuple[float, float, float, float]

# Sources whose crops may be chosen by the greedy marginal steps.  Random
# boxes are a null distribution only.
SELECTABLE_SOURCES = ("clue", "grid", "attention")


# ---------------------------------------------------------------------------
# Boxes
# ---------------------------------------------------------------------------

def normalize_box(box: Sequence[float]) -> Optional[Box]:
    """Clip a normalised ``[x1, y1, x2, y2]`` box to the unit square.

    Returns ``None`` for malformed or zero-area boxes.
    """
    try:
        values = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        return None
    x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in values)
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return (x1, y1, x2, y2)


def expand_box(box: Box, *, pad: float = 0.1, min_side: float = 0.15) -> Box:
    """Pad a box by ``pad`` of its size and enforce a minimum side.

    The box is shifted (never shrunk) to stay inside the unit square, so a
    tiny clue box still yields a crop with some context.
    """
    def _axis(lo: float, hi: float) -> Tuple[float, float]:
        size = hi - lo
        size = min(max(size * (1.0 + 2.0 * pad), min_side), 1.0)
        center = (lo + hi) / 2.0
        start = min(max(center - size / 2.0, 0.0), 1.0 - size)
        return start, start + size

    x1, x2 = _axis(box[0], box[2])
    y1, y2 = _axis(box[1], box[3])
    return (x1, y1, x2, y2)


def grid_boxes(n: int) -> List[Box]:
    """Non-overlapping ``n x n`` cells in row-major order."""
    if n < 1:
        return []
    step = 1.0 / n
    return [
        (col * step, row * step, (col + 1) * step, (row + 1) * step)
        for row in range(n)
        for col in range(n)
    ]


def attention_boxes(prior: Sequence[float], rows: int, cols: int,
                    sides: Sequence[float] = (1 / 3, 1 / 2)) -> List[Box]:
    """White-box candidates: for each side fraction, the window of the
    token grid with the most attention mass (``prior``, row-major)."""
    grid = np.asarray(prior, dtype=float).reshape(int(rows), int(cols))
    integral = np.pad(grid.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    boxes: List[Box] = []
    for side in sides:
        h = min(max(int(round(float(side) * rows)), 1), rows)
        w = min(max(int(round(float(side) * cols)), 1), cols)
        sums = integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]
        r, c = np.unravel_index(int(np.argmax(sums)), sums.shape)
        box = (c / cols, r / rows, (c + w) / cols, (r + h) / rows)
        box = tuple(round(float(v), 4) for v in box)
        if box not in boxes:
            boxes.append(box)
    return boxes


def random_matched_boxes(box: Box, n: int, rng: np.random.Generator) -> List[Box]:
    """``n`` boxes with the size of ``box`` at uniform random positions."""
    width, height = box[2] - box[0], box[3] - box[1]
    boxes: List[Box] = []
    for _ in range(max(int(n), 0)):
        x1 = float(rng.uniform(0.0, 1.0 - width)) if width < 1 else 0.0
        y1 = float(rng.uniform(0.0, 1.0 - height)) if height < 1 else 0.0
        boxes.append((x1, y1, x1 + width, y1 + height))
    return boxes


def box_iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def crop_image(image: Any, box: Box) -> Any:
    """Cut ``box`` from a PIL image at its original resolution."""
    width, height = image.size
    left = int(math.floor(box[0] * width))
    top = int(math.floor(box[1] * height))
    right = max(int(math.ceil(box[2] * width)), left + 1)
    bottom = max(int(math.ceil(box[3] * height)), top + 1)
    return image.crop((left, top, min(right, width), min(bottom, height)))


@dataclass
class CropCandidate:
    """One candidate region in normalised image coordinates."""
    candidate_id: str
    source: str                      # clue | grid | random
    box: Box
    clue_id: Optional[str] = None
    si: Optional[float] = None
    matched_to: Optional[str] = None  # for random: the clue candidate it mirrors
    raw_box: Optional[Box] = None     # clue box before padding

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["box"] = [round(v, 6) for v in self.box]
        if self.raw_box is not None:
            data["raw_box"] = [round(v, 6) for v in self.raw_box]
        return data


def build_candidates(
    clues: Sequence[Any],
    *,
    grid: int = 3,
    random_per_clue: int = 2,
    pad: float = 0.1,
    min_side: float = 0.15,
    full_image_threshold: float = 0.9,
    seed: int = 0,
    attention: Sequence[Box] = (),
) -> List[CropCandidate]:
    """Clue, grid, attention and size-matched random candidates for one image.

    Clue boxes covering at least ``full_image_threshold`` of the image are
    skipped: a crop of the whole image adds no new pixels.  ``attention``
    boxes (:func:`attention_boxes`) are white-box candidates from the
    model's own sparse attention; each also gets size-matched random boxes.
    """
    rng = np.random.default_rng(seed)
    candidates: List[CropCandidate] = []
    for index, clue in enumerate(clues):
        raw = normalize_box(getattr(clue, "bbox", None) or ())
        if raw is None:
            continue
        if (raw[2] - raw[0]) * (raw[3] - raw[1]) >= full_image_threshold:
            continue
        box = expand_box(raw, pad=pad, min_side=min_side)
        clue_id = str(getattr(clue, "clue_id", "") or f"clue_{index + 1}")
        cid = f"clue{index + 1}"
        si = getattr(clue, "si", None)
        candidates.append(CropCandidate(
            candidate_id=cid, source="clue", box=box, clue_id=clue_id,
            si=float(si) if si is not None else None, raw_box=raw,
        ))
        for k, rbox in enumerate(random_matched_boxes(box, random_per_clue, rng)):
            candidates.append(CropCandidate(
                candidate_id=f"{cid}_rand{k + 1}", source="random",
                box=rbox, matched_to=cid,
            ))
    for index, box in enumerate(grid_boxes(grid)):
        candidates.append(CropCandidate(
            candidate_id=f"grid{index}", source="grid", box=box,
        ))
    for index, raw in enumerate(attention):
        box = expand_box(raw, pad=0.0, min_side=min_side)
        cid = f"attn{index + 1}"
        candidates.append(CropCandidate(candidate_id=cid, source="attention", box=box, raw_box=raw))
        for k, rbox in enumerate(random_matched_boxes(box, random_per_clue, rng)):
            candidates.append(CropCandidate(
                candidate_id=f"{cid}_rand{k + 1}", source="random", box=rbox, matched_to=cid,
            ))
    return candidates


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

@dataclass
class AnswerScore:
    logp_sum: float
    logp_mean: float
    n_answer_tokens: int
    prompt_tokens: int
    n_image_tokens: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def score_answer(adapter: Any, images: Sequence[Any], prompt: str, answer: str) -> AnswerScore:
    """Teacher-forced likelihood of ``answer`` given ``images`` and ``prompt``."""
    inputs = adapter.build_inputs(list(images), prompt)
    logprobs = np.asarray(adapter.answer_logprobs(inputs, answer), dtype=np.float64)
    return AnswerScore(
        logp_sum=float(logprobs.sum()),
        logp_mean=float(logprobs.mean()),
        n_answer_tokens=int(logprobs.size),
        prompt_tokens=int(np.asarray(inputs["input_ids"]).shape[-1]),
        n_image_tokens=int(adapter.image_token_indices(inputs).size),
    )


def candidate_entropy(
    adapter: Any, images: Sequence[Any], prompt: str, answers: Sequence[str]
) -> Tuple[float, List[float]]:
    """Entropy (nats) of the model's distribution over ``answers``.

    Each answer is scored by its full-sequence log-likelihood; the
    distribution is normalised within the candidate set.
    """
    inputs = adapter.build_inputs(list(images), prompt)
    totals = np.asarray(
        [float(np.sum(adapter.answer_logprobs(inputs, answer))) for answer in answers],
        dtype=np.float64,
    )
    probs = np.exp(totals - totals.max())
    probs /= probs.sum()
    nonzero = probs[probs > 0]
    return float(-(nonzero * np.log(nonzero)).sum()), probs.tolist()


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------

def clean_country_answer(text: str) -> str:
    """First line of a short answer, without punctuation or a leading phrase."""
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    line = re.sub(r"^(answer|country)\s*:\s*", "", line, flags=re.IGNORECASE)
    return line.strip().strip(" .\"'*`").strip()


def _country_key(name: str) -> str:
    key = normalize_country(name).casefold()
    return key[4:] if key.startswith("the ") else key


def country_matches(answer: str, gold: str) -> bool:
    """Whether a short answer is the gold country.

    The cleaned answer must name exactly the gold country (aliases such as
    "USA" resolve).  A substring match is not enough: "France or Belgium",
    "Not France" or "South Sudan" would otherwise count for France, Belgium
    or Sudan, and a policy trained on this reward could list countries.
    """
    gold_key = _country_key(gold)
    if not gold_key:
        return False
    cleaned = clean_country_answer(answer)
    return bool(cleaned) and _country_key(cleaned) == gold_key


# ---------------------------------------------------------------------------
# Per-image analysis
# ---------------------------------------------------------------------------

@dataclass
class InfoGainResult:
    image_id: str
    gold_answer: str
    base: Dict[str, Any]
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    generation: Dict[str, Any] = field(default_factory=dict)
    entropy: Dict[str, Any] = field(default_factory=dict)
    valid: bool = True
    errors: List[str] = field(default_factory=list)
    task: Optional[Dict[str, Any]] = None    # non-country tasks: tasks.TaskSpec.to_dict()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _crop_scores(
    adapter: Any,
    image: Any,
    context: List[Any],
    context_score: AnswerScore,
    candidates: Sequence[CropCandidate],
    crops: Dict[str, Any],
    prompt: str,
    answer: str,
    errors: List[str],
) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    for cand in candidates:
        score = score_answer(adapter, [image, *context, crops[cand.candidate_id]], prompt, answer)
        if score.n_image_tokens <= context_score.n_image_tokens:
            errors.append(
                f"{cand.candidate_id}: crop added no image tokens "
                f"({score.n_image_tokens} <= {context_score.n_image_tokens})"
            )
        rows[cand.candidate_id] = {
            "delta_si": score.logp_mean - context_score.logp_mean,
            "delta_logp_sum": score.logp_sum - context_score.logp_sum,
            "score": score.to_dict(),
        }
    return rows


def analyze_image(
    adapter: Any,
    image: Any,
    answer: Any,
    candidates: Sequence[CropCandidate],
    *,
    image_id: str = "",
    prompt: str = INFO_GAIN_PROMPT,
    steps: int = 1,
    generate: bool = False,
    max_new_tokens: int = 16,
    entropy_answers: Optional[Sequence[str]] = None,
    seed: int = 0,
) -> InfoGainResult:
    """Delta-SI of every candidate crop, plus optional checks.

    * ``steps > 1``: greedy marginal gains.  Each step adds the selectable
      candidate with the largest gain and rescores the rest given it.
    * ``generate``: greedy short answers for the base image and for the
      top-gain, bottom-gain, highest-SI clue and a random box of the top
      crop's size, to test whether the gain predicts a better answer.
    * ``entropy_answers``: closed-set entropy drop for the top crop.  A
      multiple-choice task always uses its option letters.

    ``answer`` is a gold country or a ``tasks.TaskSpec``; a non-country task
    scores its own question (``TaskSpec.scorer_prompt``) instead of
    ``prompt``.
    """
    from infozoom.tasks import as_task

    task = as_task(answer)
    prompt = task.scorer_prompt(prompt)
    answer = task.target()
    if task.closed_set():
        entropy_answers = task.closed_set()
    image = image.convert("RGB") if getattr(image, "mode", "RGB") != "RGB" else image
    crops = {cand.candidate_id: crop_image(image, cand.box) for cand in candidates}
    errors: List[str] = []
    base = score_answer(adapter, [image], prompt, answer)
    result = InfoGainResult(
        image_id=image_id, gold_answer=answer, base=base.to_dict(),
        task=task.to_dict() if task.answer_type != "country" else None,
    )

    step_one = _crop_scores(adapter, image, [], base, candidates, crops, prompt, answer, errors)
    for cand in candidates:
        row = cand.to_dict()
        row.update(step_one[cand.candidate_id])
        result.candidates.append(row)

    selectable = [c for c in candidates if c.source in SELECTABLE_SOURCES]
    chosen: List[CropCandidate] = []
    context: List[Any] = []
    context_score = base
    gains = {cid: step_one[cid] for cid in step_one}
    for step in range(1, max(int(steps), 1) + 1):
        remaining = [c for c in selectable if c not in chosen]
        if not remaining:
            break
        if step > 1:
            gains = _crop_scores(
                adapter, image, context, context_score, remaining, crops, prompt, answer, errors,
            )
        best = max(remaining, key=lambda c: gains[c.candidate_id]["delta_si"])
        result.steps.append({
            "step": step,
            "context": [c.candidate_id for c in chosen],
            "chosen": best.candidate_id,
            "chosen_delta_si": gains[best.candidate_id]["delta_si"],
            "gains": {c.candidate_id: gains[c.candidate_id]["delta_si"] for c in remaining},
        })
        chosen.append(best)
        context.append(crops[best.candidate_id])
        context_score = AnswerScore(**gains[best.candidate_id]["score"])

    if generate and selectable:
        result.generation = _generation_check(
            adapter, image, task, selectable, step_one, crops, prompt,
            max_new_tokens=max_new_tokens, seed=seed,
        )

    if entropy_answers and selectable:
        answers = list(dict.fromkeys([answer, *entropy_answers]))
        top = max(selectable, key=lambda c: step_one[c.candidate_id]["delta_si"])
        h_base, _ = candidate_entropy(adapter, [image], prompt, answers)
        h_top, _ = candidate_entropy(adapter, [image, crops[top.candidate_id]], prompt, answers)
        result.entropy = {
            "candidate_set_size": len(answers),
            "top_candidate": top.candidate_id,
            "entropy_base": h_base,
            "entropy_top": h_top,
            "delta_h": h_base - h_top,
        }

    result.errors = errors
    result.valid = not errors
    return result


def _generation_check(
    adapter: Any,
    image: Any,
    task: Any,
    selectable: Sequence[CropCandidate],
    step_one: Dict[str, Dict[str, Any]],
    crops: Dict[str, Any],
    prompt: str,
    *,
    max_new_tokens: int,
    seed: int,
) -> Dict[str, Any]:
    ranked = sorted(selectable, key=lambda c: step_one[c.candidate_id]["delta_si"])
    top, bottom = ranked[-1], ranked[0]
    conditions: Dict[str, Tuple[Optional[str], List[Any]]] = {
        "base": (None, [image]),
        "top": (top.candidate_id, [image, crops[top.candidate_id]]),
        "bottom": (bottom.candidate_id, [image, crops[bottom.candidate_id]]),
    }
    clues = [c for c in selectable if c.source == "clue" and c.si is not None]
    if clues:
        self_top = max(clues, key=lambda c: c.si)
        conditions["self_reported"] = (
            self_top.candidate_id, [image, crops[self_top.candidate_id]],
        )
    rng = np.random.default_rng(seed + 7919)
    random_box = random_matched_boxes(top.box, 1, rng)[0]
    conditions["random"] = (None, [image, crop_image(image, random_box)])

    output: Dict[str, Any] = {"random_box": [round(v, 6) for v in random_box]}
    for name, (cid, images) in conditions.items():
        text = adapter.generate(
            adapter.build_inputs(images, prompt),
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        output[name] = {
            "candidate_id": cid,
            "answer": text,
            "correct": task.is_correct(text),
        }
    return output
