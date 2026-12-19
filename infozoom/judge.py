# -*- coding: utf-8 -*-
"""LLM judge fallback for multiple-choice answers (``python -m infozoom judge``).

The rule judge (``tasks.choice_letter``) accepts the letter, the letter with
its own option text, or the option text alone.  VLMEvalKit additionally asks
an LLM to map a free-form reply onto an option.  ``judge`` does the same,
after evaluation and only for evaluation:

* only multiple-choice rows whose answer the rule judge could not map to a
  letter are sent; a reply the rules already read is never overridden;
* a row without an answer (an invalid or truncated episode) stays wrong:
  following the protocol is part of the method;
* the judge returns one option letter, or ``Z`` when the reply matches no
  option or several.

Training rewards never use the judge.  It runs post hoc on ``eval``
(``episodes.jsonl``) or ``router-eval`` (``encoding_rows.jsonl``) rows and
writes a copy of the rows, with ``score`` and ``correct`` re-judged and
``rule_score`` / ``rule_correct`` kept, into another directory, so
``pareto`` can read either.  Answers are cached by prompt.

The judge is any OpenAI-compatible chat endpoint (``--api-base``), such as
a local ``vllm serve``.  The key, if any, is read from the environment
variable named by ``--api-key-env``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from infozoom.tasks import LETTERS, TaskSpec, choice_letter

ROW_FILES = ("episodes.jsonl", "encoding_rows.jsonl")
NO_MATCH = "Z"

JUDGE_PROMPT = (
    "You match a reply to a multiple-choice question with one of its options.\n"
    "Read the question, the options and the reply. Output the letter of the "
    "option the reply chooses. If the reply chooses none of the options, or "
    "more than one, output {none}.\n"
    "Output only the letter.\n\n"
    "Question: {question}\n"
    "Options:\n{options}\n"
    "Reply: {reply}\n"
    "Letter:"
)


def judge_prompt(task: TaskSpec, reply: str) -> str:
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, task.choices))
    return JUDGE_PROMPT.format(question=task.question, options=options, reply=reply.strip(), none=NO_MATCH)


def parse_letter(text: str, letters: Sequence[str]) -> Optional[str]:
    """The judge's letter, ``Z`` for no match, ``None`` if unreadable."""
    allowed = set(letters) | {NO_MATCH}
    for match in re.finditer(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", text or ""):
        if match.group(1) in allowed:
            return match.group(1)
    return None


class OpenAIJudge:
    """Chat completions on an OpenAI-compatible endpoint, temperature 0."""

    def __init__(self, api_base: str, model: str, *, api_key: Optional[str] = None,
                 timeout: float = 60.0, retries: int = 3) -> None:
        self.url = api_base.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries

    def __call__(self, prompt: str) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 8,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        error: Optional[Exception] = None
        for attempt in range(self.retries):
            try:
                request = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                return str(data["choices"][0]["message"]["content"] or "")
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
                error = exc
                time.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f"judge request failed after {self.retries} attempts: {error}")


class JudgeCache:
    """Judge answers by prompt hash, appended to a JSONL file."""

    def __init__(self, path: Optional[Path]) -> None:
        self.path = path
        self.answers: Dict[str, str] = {}
        if path is not None and path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    self.answers[item["key"]] = item["answer"]

    def get(self, prompt: str, judge: Callable[[str], str]) -> Tuple[str, bool]:
        key = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
        if key in self.answers:
            return self.answers[key], True
        answer = judge(prompt)
        self.answers[key] = answer
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "answer": answer}, ensure_ascii=False) + "\n")
        return answer, False


def rejudge(
    rows: Sequence[Dict[str, Any]],
    tasks: Dict[str, TaskSpec],
    judge: Callable[[str], str],
    *,
    cache: Optional[JudgeCache] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Rows with ``score`` / ``correct`` re-judged where the rules found no letter."""
    cache = cache or JudgeCache(None)
    counts: Counter = Counter()
    out: List[Dict[str, Any]] = []
    for row in rows:
        row = {**row, "rule_score": row.get("score"), "rule_correct": row.get("correct")}
        task = tasks.get(str(row.get("image_id")))
        if task is None:
            raise ValueError(f"no task for image {row.get('image_id')!r}; pass the --samples it was evaluated on")
        answer = row.get("answer")
        if task.answer_type != "choice":
            counts["not_choice"] += 1
        elif answer is None:
            counts["no_answer"] += 1
        elif choice_letter(answer, task.choices) is not None:
            counts["rule"] += 1
        else:
            text, cached = cache.get(judge_prompt(task, answer), judge)
            counts["cached" if cached else "judged"] += 1
            letter = parse_letter(text, task.letters)
            if letter is None:
                counts["unreadable"] += 1
            correct = letter == task.gold
            counts["changed"] += int(correct != bool(row.get("correct")))
            row.update(correct=correct, score=float(correct), judge={"letter": letter, "raw": text})
        out.append(row)
    return out, dict(counts)


def _summaries(rows: Sequence[Dict[str, Any]], *, rule: bool) -> Dict[str, Any]:
    from infozoom.benchmarks import benchmark_metrics

    def view(row: Dict[str, Any]) -> Dict[str, Any]:
        if not rule:
            return row
        return {**row, "score": row["rule_score"], "correct": row["rule_correct"]}

    by_config: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_config.setdefault(str(row.get("config") or "eval"), []).append(view(row))
    return {name: benchmark_metrics(items) for name, items in by_config.items()}


def cmd_judge(args) -> int:
    from infozoom.data import load_task_samples
    from infozoom.sft_data import read_jsonl, write_jsonl
    from infozoom.tasks import as_task

    source = Path(args.rows)
    folder = source if source.is_dir() else source.parent
    files = [folder / name for name in ROW_FILES if (folder / name).is_file()]
    if not files:
        raise ValueError(f"no {' or '.join(ROW_FILES)} in {folder}")
    output = Path(args.output)
    if output.resolve() == folder.resolve():
        raise ValueError("--output must differ from the run directory (the rule-judged rows are kept)")
    output.mkdir(parents=True, exist_ok=True)
    samples, _ = load_task_samples(args.samples)
    tasks = {s.image_id: as_task(s) for s in samples}
    judge = OpenAIJudge(args.api_base, args.model, api_key=os.environ.get(args.api_key_env) or None,
                        timeout=args.timeout)
    cache = JudgeCache(output / "judge_cache.jsonl")
    report: Dict[str, Any] = {"judge": {"api_base": args.api_base, "model": args.model}}
    for path in files:
        rows, counts = rejudge(read_jsonl(path), tasks, judge, cache=cache)
        write_jsonl(output / path.name, rows)
        report[path.name] = {"counts": counts, "rule": _summaries(rows, rule=True),
                             "judged": _summaries(rows, rule=False)}
    (output / "judge_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["counts"] for k, v in report.items() if k != "judge"}, indent=2))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("judge", help="LLM fallback for multiple-choice answers the rules cannot read")
    p.add_argument("--rows", required=True, help="eval or router-eval output directory")
    p.add_argument("--samples", nargs="+", required=True, help="The task JSONL file(s) the run used")
    p.add_argument("--output", required=True, help="New directory for the re-judged rows")
    p.add_argument("--api-base", required=True, help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    p.add_argument("--model", required=True, help="Judge model name at that endpoint")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Environment variable with the key (if any)")
    p.add_argument("--timeout", type=float, default=60.0)
    p.set_defaults(func=cmd_judge)
