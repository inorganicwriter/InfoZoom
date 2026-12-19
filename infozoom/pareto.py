# -*- coding: utf-8 -*-
"""Token-accuracy trade-off across runs (``python -m infozoom pareto``).

Every run is an output directory of ``eval`` (``episodes.jsonl``) or
``router-eval`` (``encoding_rows.jsonl``), with a label:

* an ``eval`` run is one point; a run with ``--gate-record`` also gives one
  point per gate threshold (``label@gate<=t``): the gate answer where it
  passes, else the zoom episode, and the gate pass is paid on every image;
* a ``router-eval`` run gives one point per encoding (``label/config``).

Points are computed per benchmark (``source``; ``default`` for rows without
one) from the per-image rows, so tokens and accuracy are measured on the
same images.  Accuracy is the mean of ``score`` (ANLS for open answers, 0/1
otherwise) or of ``correct``; with HR-Bench cycles it is the mean of the
cycle means, as in ``benchmarks.benchmark_metrics``.  Tokens are the mean
language-model input tokens per image (``prompt``: visual and text tokens
of every turn, after any merging) or input plus generated tokens
(``total``; ``router-eval`` rows have no generated count).  95% intervals
come from a bootstrap over images.  A point is on the front when no other
point of the benchmark has at most its tokens and at least its accuracy,
one of them strictly.  Points of one benchmark should cover the same
images; ``same_images`` says whether they do.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from infozoom.benchmarks import _grouped_mean

EVAL_ROWS = "episodes.jsonl"
ENCODING_ROWS = "encoding_rows.jsonl"
DEFAULT_GATE_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _row(base: Dict[str, Any], *, score: float, correct: bool, tokens: float) -> Dict[str, Any]:
    return {
        "image_id": str(base.get("image_id")),
        "source": base.get("source") or "default",
        "group": base.get("group"),
        "score": float(score),
        "correct": float(bool(correct)),
        "tokens": float(tokens),
    }


def _episode_tokens(row: Dict[str, Any], tokens: str) -> float:
    prompt = row.get("prompt_tokens")
    if prompt is None:   # rows written before the per-episode counts
        prompt = sum(int(t.get("prompt_tokens") or 0) for t in row.get("turns") or [])
    if tokens == "prompt":
        return float(prompt)
    generated = row.get("generated_tokens")
    if generated is None:
        generated = sum(int(t.get("n_generated_tokens") or 0) for t in row.get("turns") or [])
    return float(prompt) + float(generated)


def _gate_passes(gate: Dict[str, Any], threshold: float) -> bool:
    return (
        gate.get("answer") is not None
        and gate.get("entropy_max") is not None
        and float(gate["entropy_max"]) <= float(threshold)
    )


def eval_points(
    label: str,
    rows: Sequence[Dict[str, Any]],
    *,
    tokens: str = "prompt",
    gate_thresholds: Sequence[float] = DEFAULT_GATE_THRESHOLDS,
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    points = [(label, [
        _row(r, score=r.get("score") or 0.0, correct=r.get("correct"), tokens=_episode_tokens(r, tokens))
        for r in rows
    ])]
    recorded = [r for r in rows if r.get("gate") and not r.get("gate_applied")]
    if not rows or len(recorded) != len(rows):
        return points   # the sweep needs the gate and the episode of every image
    for threshold in gate_thresholds:
        out = []
        for r in rows:
            gate = r["gate"]
            gate_cost = float(gate.get("prompt_tokens") or 0)
            if tokens == "total":
                gate_cost += float(gate.get("generated_tokens") or 0)
            if _gate_passes(gate, threshold):
                score = gate.get("score")
                score = float(bool(gate.get("correct"))) if score is None else float(score)
                out.append(_row(r, score=score, correct=gate.get("correct"), tokens=gate_cost))
            else:
                out.append(_row(r, score=r.get("score") or 0.0, correct=r.get("correct"),
                                tokens=gate_cost + _episode_tokens(r, tokens)))
        points.append((f"{label}@gate<={threshold:g}", out))
    return points


def encoding_points(
    label: str, rows: Sequence[Dict[str, Any]], *, tokens: str = "prompt",
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    if tokens != "prompt":
        raise ValueError(f"{label}: router-eval rows have no generated-token counts; use --tokens prompt")
    by_config: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_config[str(r["config"])].append(
            _row(r, score=r.get("score", float(bool(r.get("correct")))), correct=r.get("correct"),
                 tokens=r["prompt_tokens"])
        )
    return [(f"{label}/{name}", items) for name, items in by_config.items()]


def load_run(label: str, path: str | Path, *, tokens: str = "prompt",
             gate_thresholds: Sequence[float] = DEFAULT_GATE_THRESHOLDS) -> List[Tuple[str, List[Dict[str, Any]]]]:
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    if (folder / EVAL_ROWS).is_file():
        return eval_points(label, _read_jsonl(folder / EVAL_ROWS), tokens=tokens,
                           gate_thresholds=gate_thresholds)
    if (folder / ENCODING_ROWS).is_file():
        return encoding_points(label, _read_jsonl(folder / ENCODING_ROWS), tokens=tokens)
    raise ValueError(f"{label}: no {EVAL_ROWS} or {ENCODING_ROWS} in {folder}")


def _measure(rows: Sequence[Dict[str, Any]], metric: str) -> Tuple[float, float]:
    tokens = sum(r["tokens"] for r in rows) / len(rows)
    return tokens, float(_grouped_mean(rows, metric))


def _bootstrap(rows: Sequence[Dict[str, Any]], metric: str, n_boot: int, seed: int) -> Dict[str, List[float]]:
    if n_boot <= 0 or len(rows) < 2:
        return {}
    rng = random.Random(seed)
    tokens, values = [], []
    for _ in range(n_boot):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        t, v = _measure(sample, metric)
        tokens.append(t)
        values.append(v)

    def interval(xs: List[float]) -> List[float]:
        xs = sorted(xs)
        return [xs[int(0.025 * (len(xs) - 1))], xs[int(round(0.975 * (len(xs) - 1)))]]

    return {"tokens_ci": interval(tokens), "metric_ci": interval(values)}


def pareto_front(points: Sequence[Dict[str, Any]]) -> None:
    """Mark ``on_front`` (fewer tokens and higher accuracy are better)."""
    for p in points:
        p["on_front"] = not any(
            q is not p and q["tokens_mean"] <= p["tokens_mean"] and q["metric"] >= p["metric"]
            and (q["tokens_mean"] < p["tokens_mean"] or q["metric"] > p["metric"])
            for q in points
        )


def summarize(
    runs: Sequence[Tuple[str, List[Dict[str, Any]]]],
    *,
    metric: str = "score",
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    if metric not in ("score", "correct"):
        raise ValueError("metric must be score or correct")
    labels = [label for label, _ in runs]
    duplicates = sorted({x for x in labels if labels.count(x) > 1})
    if duplicates:
        raise ValueError(f"duplicate labels: {duplicates}")
    sources: Dict[str, Any] = {}
    names = sorted({r["source"] for _, rows in runs for r in rows})
    for source in names:
        points = []
        image_sets = []
        for label, rows in runs:
            items = [r for r in rows if r["source"] == source]
            if not items:
                continue
            tokens, value = _measure(items, metric)
            image_sets.append(frozenset(r["image_id"] for r in items))
            points.append({"label": label, "n": len(items), "tokens_mean": tokens, "metric": value,
                           **_bootstrap(items, metric, n_boot, seed)})
        pareto_front(points)
        sources[source] = {
            "same_images": len(set(image_sets)) <= 1,
            "points": sorted(points, key=lambda p: (p["tokens_mean"], -p["metric"])),
        }
    return {"metric": metric, "bootstrap": n_boot, "sources": sources}


def write_csv(summary: Dict[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "label", "n", "tokens_mean", "tokens_lo", "tokens_hi",
                         "metric", "metric_lo", "metric_hi", "on_front", "same_images"])
        for source, entry in summary["sources"].items():
            for p in entry["points"]:
                t_ci = p.get("tokens_ci") or [None, None]
                m_ci = p.get("metric_ci") or [None, None]
                writer.writerow([source, p["label"], p["n"], p["tokens_mean"], *t_ci,
                                 p["metric"], *m_ci, p["on_front"], entry["same_images"]])


def _parse_run(text: str) -> Tuple[str, str]:
    label, sep, path = text.partition("=")
    if not sep or not label.strip() or not path.strip():
        raise ValueError(f"--run: expected LABEL=PATH, got {text!r}")
    return label.strip(), path.strip()


def cmd_pareto(args) -> int:
    runs: List[Tuple[str, List[Dict[str, Any]]]] = []
    for item in args.run:
        label, path = _parse_run(item)
        runs.extend(load_run(label, path, tokens=args.tokens, gate_thresholds=args.gate_thresholds))
    summary = summarize(runs, metric=args.metric, n_boot=args.bootstrap, seed=args.seed)
    summary["tokens"] = args.tokens
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "pareto.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(summary, output / "pareto.csv")
    for source, entry in summary["sources"].items():
        if not entry["same_images"]:
            print(f"warning: {source}: the runs cover different images")
        front = [p["label"] for p in entry["points"] if p["on_front"]]
        print(f"{source}: {len(entry['points'])} points, front: {', '.join(front)}")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("pareto", help="Token-accuracy trade-off across eval / router-eval runs")
    p.add_argument("--run", nargs="+", required=True, metavar="LABEL=DIR",
                   help="eval or router-eval output directories, e.g. base=runs/eval_base")
    p.add_argument("--output", required=True, help="Directory for pareto.json and pareto.csv")
    p.add_argument("--tokens", choices=("prompt", "total"), default="prompt",
                   help="prompt: input tokens of every turn; total: plus generated tokens")
    p.add_argument("--metric", choices=("score", "correct"), default="score",
                   help="score: ANLS for open answers, 0/1 otherwise; correct: exact")
    p.add_argument("--gate-thresholds", type=float, nargs="+",
                   default=list(DEFAULT_GATE_THRESHOLDS),
                   help="Gate thresholds for runs made with --gate-record")
    p.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples (0: no intervals)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_pareto)
