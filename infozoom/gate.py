# -*- coding: utf-8 -*-
"""Uncertainty gate: answer in one pass when the model is confident.

The gate forces the reply to start with ``<answer>`` in the first turn of the
zoom protocol, greedily decodes the answer, and measures the entropy (nats) of
the predictive distribution at every answer token (the tokens before
``</answer>``).  The largest of those entropies is the gate statistic: a
country name is uncertain if any of its tokens is.  At or below the threshold
the episode ends with that answer and no zoom.  For a multiple-choice task the
answer is a single letter, so the statistic is the entropy over the next token
at the letter.

Calibration matters: confident-but-wrong answers ("visual laziness") pass the
gate.  ``gate_sweep`` therefore reports, for every threshold, the pass rate,
the accuracy of passed answers and the share of all images that pass with a
wrong answer.  Choose the threshold on a validation split.  The gate is an
inference-time mechanism; GRPO rollouts do not use it (its forced prefix is
not a sampled action).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

from infozoom.adapter import append_input_tokens
from infozoom import protocol

ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"


@dataclass
class GateResult:
    answer: Optional[str]
    text: str
    entropy_max: Optional[float]
    entropy_mean: Optional[float]
    n_answer_tokens: int
    prompt_tokens: int
    correct: Optional[bool] = None
    score: Optional[float] = None      # accuracy reward of the gate answer
    passed: bool = False
    generated_tokens: int = 0          # decoded tokens (prefix excluded)
    latency_s: Optional[float] = None  # wall time of the gate pass

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def answer_token_count(tokenizer: Any, ids: Sequence[int]) -> int:
    """Number of leading generated tokens that belong to the answer text."""
    for k in range(1, len(ids) + 1):
        text = tokenizer.decode(list(ids[:k]), skip_special_tokens=True)
        if "<" in text:
            # The token that starts the closing tag is not part of the answer.
            return k - 1
    return len(ids)


def answer_gate(
    policy: Any,
    image: Any,
    *,
    max_zooms: int,
    prompt: Optional[str] = None,
    max_new_tokens: int = 24,
) -> GateResult:
    """Greedy forced-prefix answer and its token entropies."""
    messages = [protocol.first_user_message(prompt or protocol.agent_prompt(max_zooms))]
    return forced_answer(policy, messages, [image], max_new_tokens=max_new_tokens)


def forced_answer(
    policy: Any,
    messages: List[Dict[str, Any]],
    images: Sequence[Any],
    *,
    max_new_tokens: int = 24,
) -> GateResult:
    """Greedy answer after ``messages`` with the reply forced to open with
    ``<answer>``, and the entropies of its answer tokens."""
    adapter = policy.adapter
    inputs = policy.build_chat_inputs(messages, list(images))
    prefix = [int(v) for v in adapter.tokenizer(ANSWER_OPEN, add_special_tokens=False)["input_ids"]]
    forced = append_input_tokens(inputs, prefix)
    ids = list(policy.generate_ids(forced, max_new_tokens=max_new_tokens, temperature=0.0, top_p=1.0))
    prompt_tokens = int(getattr(adapter, "last_prompt_tokens", 0) or 0)
    text = ANSWER_OPEN + policy.decode(ids)
    action = protocol.parse_action(text)
    k = answer_token_count(adapter.tokenizer, ids)
    if action.kind != "answer" or k == 0:
        return GateResult(None, text, None, None, k, prompt_tokens, generated_tokens=len(ids))
    _, entropy = policy.logprobs(forced, ids[:k], grad=False, return_entropy=True)
    values = [float(v) for v in entropy.detach().float().cpu().tolist()]
    return GateResult(
        answer=action.answer, text=text,
        entropy_max=max(values), entropy_mean=sum(values) / len(values),
        n_answer_tokens=k, prompt_tokens=prompt_tokens, generated_tokens=len(ids),
    )


def passes(result: GateResult, threshold: Optional[float]) -> bool:
    return (
        threshold is not None
        and result.answer is not None
        and result.entropy_max is not None
        and result.entropy_max <= float(threshold)
    )


def gate_sweep(
    records: Sequence[Dict[str, Any]], thresholds: Sequence[float]
) -> List[Dict[str, Any]]:
    """Offline threshold sweep over episodes that recorded the gate.

    Each record needs ``gate`` (a ``GateResult`` dict with ``correct``) and
    the episode's own ``correct``.  ``accuracy_if_gated`` combines the gate
    answer on passed images with the zoom episode on the rest.  With the
    episode's ``prompt_tokens`` and ``generated_tokens`` (zoom turns only),
    ``*_tokens_if_gated_mean`` is the cost of that combination: the gate
    pass on every image plus the zoom episode on the images that fail it.
    """
    rows: List[Dict[str, Any]] = []
    usable = [r for r in records if r.get("gate")]
    n = len(usable)
    for threshold in thresholds:
        passed = [r for r in usable if passes(GateResult(**r["gate"]), threshold)]
        passed_ids = {id(r) for r in passed}
        n_pass = len(passed)
        correct_pass = sum(bool(r["gate"]["correct"]) for r in passed)
        combined = correct_pass + sum(
            bool(r["correct"]) for r in usable if id(r) not in passed_ids
        )
        tokens: Dict[str, Optional[float]] = {}
        for key in ("prompt_tokens", "generated_tokens"):
            if n and all(key in r for r in usable):
                total = sum(
                    int(r["gate"].get(key) or 0) + (0 if id(r) in passed_ids else int(r[key]))
                    for r in usable
                )
                tokens[f"{key}_if_gated_mean"] = total / n
        rows.append({
            "threshold": float(threshold),
            "n": n,
            "pass_rate": n_pass / n if n else None,
            "accuracy_passed": correct_pass / n_pass if n_pass else None,
            "confident_wrong_rate": (n_pass - correct_pass) / n if n else None,
            "accuracy_if_gated": combined / n if n else None,
            **tokens,
        })
    return rows


def score_gate(result: GateResult, gold: Any) -> GateResult:
    """Judge the gate answer (``gold``: a country or a ``tasks.TaskSpec``)."""
    from infozoom.tasks import as_task

    task = as_task(gold)
    result.correct = bool(result.answer is not None and task.is_correct(result.answer))
    result.score = task.score(result.answer)
    return result
