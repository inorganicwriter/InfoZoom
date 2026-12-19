# -*- coding: utf-8 -*-
"""Answer types: what is asked, what is scored and what counts as correct.

Three answer types share the zoom protocol, Delta-SI and the reward:

* ``country``: geolocation; the gold answer is a canonical country name and
  an answer is correct only when it names exactly that country.
* ``choice``: multiple choice (V*Bench, HR-Bench); options are lettered
  ``A, B, ...`` and the gold answer is a letter.  An answer is the letter,
  the letter followed by its own option text, or the option text alone.
  Anything else ("A or B", an unlisted letter) is wrong.  Delta-SI scores the
  gold letter, and dH runs over the option letters.
* ``open``: free-form short answers (InfoVQA style) with several accepted
  answers; exact match after normalisation is "correct", and the reward uses
  ANLS (average normalised Levenshtein similarity, threshold 0.5).

``TaskSpec`` carries one sample's task; ``TaskSpec.from_sample`` reads it
from a ``data.Sample``.
"""

from __future__ import annotations

import re
import string
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from infozoom.info_gain import INFO_GAIN_PROMPT, clean_country_answer, country_matches

ANSWER_TYPES = ("country", "choice", "open")
LETTERS = string.ascii_uppercase

CONTEXT_PREFIX = (
    "The first image is a photo. Any further images are enlarged crops of "
    "regions of that same photo.\n"
)
CHOICE_INSTRUCTION = "Answer with the option's letter from the given choices directly."
OPEN_INSTRUCTION = "Answer the question using a single word or phrase."

GENERIC_AGENT_PROMPT = (
    "{question}\n"
    "Before answering you may look at a region of the image at higher "
    "resolution. To zoom, reply with <zoom>[x1, y1, x2, y2]</zoom>, where the "
    "numbers are fractions (0 to 1) of the original image's width and height. "
    "To answer, reply with <answer>{hint}</answer>.\n"
    "Reply with exactly one action. You can zoom at most {max_zooms} times."
)

ANLS_THRESHOLD = 0.5

_LEADING = re.compile(
    r"^(?:the\s+)?(?:correct\s+)?(?:answer|option|choice)(?:\s+is)?\s*[:\-]?\s*",
    re.IGNORECASE,
)
_LETTER = re.compile(r"^\(?([A-Za-z])\)?(?:\s*[.):,\-]\s*|\s+|$)(.*)$", re.DOTALL)


def _first_line(text: str) -> str:
    text = (text or "").strip()
    return text.splitlines()[0].strip() if text else ""


def normalize_text(text: str) -> str:
    """Lower case, no punctuation, single spaces."""
    text = (text or "").casefold()
    text = "".join(" " if ch in string.punctuation else ch for ch in text)
    return " ".join(text.split())


def choice_letter(answer: str, choices: Sequence[str]) -> Optional[str]:
    """The option letter an answer names, or ``None`` if it names none or several."""
    text = _LEADING.sub("", _first_line(answer)).strip().strip("\"'*`").strip()
    if not text:
        return None
    n = len(choices)
    match = _LETTER.match(text)
    if match:
        letter, rest = match.group(1).upper(), match.group(2).strip().strip(" .")
        index = LETTERS.find(letter)
        if 0 <= index < n and (not rest or normalize_text(rest) == normalize_text(choices[index])):
            return letter
        if len(text) == 1 or not rest:
            return None
    hits = [i for i, choice in enumerate(choices) if normalize_text(choice) == normalize_text(text)]
    return LETTERS[hits[0]] if len(hits) == 1 else None


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def anls(answer: str, golds: Sequence[str], threshold: float = ANLS_THRESHOLD) -> float:
    """Best normalised Levenshtein similarity to any gold answer (0 below threshold)."""
    pred = " ".join((_first_line(answer) or "").casefold().split())
    best = 0.0
    for gold in golds:
        ref = " ".join(str(gold).casefold().split())
        if not ref and not pred:
            return 1.0
        distance = levenshtein(pred, ref) / max(len(pred), len(ref), 1)
        best = max(best, 1.0 - distance if distance < threshold else 0.0)
    return best


@dataclass(frozen=True)
class TaskSpec:
    """The task of one sample."""
    answer_type: str = "country"
    gold: str = ""                        # country name | option letter | first answer
    question: Optional[str] = None
    choices: Tuple[str, ...] = ()
    answers: Tuple[str, ...] = ()         # accepted answers (open)

    def __post_init__(self) -> None:
        if self.answer_type not in ANSWER_TYPES:
            raise ValueError(f"answer_type must be one of {ANSWER_TYPES}, not {self.answer_type!r}")
        if self.answer_type == "choice":
            if len(self.choices) < 2:
                raise ValueError("a choice task needs at least two options")
            if self.gold not in LETTERS[: len(self.choices)]:
                raise ValueError(f"gold {self.gold!r} is not an option letter")
        if self.answer_type != "country" and not self.question:
            raise ValueError(f"a {self.answer_type} task needs a question")

    # -- construction --------------------------------------------------------
    @classmethod
    def country(cls, gold: str) -> "TaskSpec":
        return cls("country", gold)

    @classmethod
    def from_sample(cls, sample: Any) -> "TaskSpec":
        answer_type = getattr(sample, "answer_type", None) or "country"
        answers = tuple(getattr(sample, "answers", None) or ())
        gold = str(sample.gold)
        if answer_type == "open" and not answers:
            answers = (gold,)
        return cls(
            answer_type=answer_type, gold=gold,
            question=getattr(sample, "question", None),
            choices=tuple(getattr(sample, "choices", None) or ()),
            answers=answers,
        )

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], gold: str = "") -> "TaskSpec":
        if not data:
            return cls.country(gold)
        return cls(
            answer_type=data.get("answer_type", "country"),
            gold=str(data.get("gold", gold)),
            question=data.get("question"),
            choices=tuple(data.get("choices") or ()),
            answers=tuple(data.get("answers") or ()),
        )

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["choices"] = list(self.choices)
        data["answers"] = list(self.answers)
        return data

    # -- text ----------------------------------------------------------------
    @property
    def letters(self) -> List[str]:
        return list(LETTERS[: len(self.choices)])

    def question_block(self) -> str:
        if self.answer_type != "choice":
            return str(self.question or "")
        options = "\n".join(f"({letter}) {choice}" for letter, choice in zip(LETTERS, self.choices))
        return f"{self.question}\n{options}"

    def answer_hint(self) -> str:
        return {"country": "country name", "choice": "option letter", "open": "short answer"}[self.answer_type]

    def scorer_prompt(self, country_prompt: str = INFO_GAIN_PROMPT) -> str:
        """The fixed question of Delta-SI: the same text with or without crops."""
        if self.answer_type == "country":
            return country_prompt
        instruction = CHOICE_INSTRUCTION if self.answer_type == "choice" else OPEN_INSTRUCTION
        return f"{CONTEXT_PREFIX}{self.question_block()}\n{instruction}"

    def agent_prompt(self, max_zooms: int) -> str:
        if self.answer_type == "country":
            from infozoom.protocol import agent_prompt

            return agent_prompt(max_zooms)
        return GENERIC_AGENT_PROMPT.format(
            question=self.question_block(), hint=self.answer_hint(), max_zooms=int(max_zooms),
        )

    def target(self) -> str:
        """Teacher-forced answer string of Delta-SI."""
        return self.gold

    def closed_set(self) -> Optional[List[str]]:
        """Candidate answers for the closed-set entropy dH (choice: the letters)."""
        return self.letters if self.answer_type == "choice" else None

    # -- judging -------------------------------------------------------------
    def score(self, answer: Optional[str]) -> float:
        """Accuracy reward in [0, 1]: exact for country and choice, ANLS for open."""
        if answer is None:
            return 0.0
        if self.answer_type == "country":
            return 1.0 if country_matches(answer, self.gold) else 0.0
        if self.answer_type == "choice":
            return 1.0 if choice_letter(answer, self.choices) == self.gold else 0.0
        return anls(answer, self.answers)

    def is_correct(self, answer: Optional[str]) -> bool:
        if answer is None:
            return False
        if self.answer_type == "open":
            pred = normalize_text(clean_country_answer(answer))
            return any(pred == normalize_text(a) for a in self.answers)
        return self.score(answer) >= 1.0


def as_task(value: Any) -> TaskSpec:
    """A ``TaskSpec`` from a spec, a sample or a bare gold country."""
    if isinstance(value, TaskSpec):
        return value
    if isinstance(value, str):
        return TaskSpec.country(value)
    return TaskSpec.from_sample(value)
