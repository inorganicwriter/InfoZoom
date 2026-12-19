# -*- coding: utf-8 -*-
"""Pick GRPO training images by difficulty from ``info-gain`` rows.

A GRPO group gives a learning signal only when its episodes earn different
rewards.  Images the model always answers, or never can, waste rollouts.
``info-gain`` (with ``--generate``) already measured, per image, what this
needs:

* ``p_gold``: the probability of the whole gold answer with the photo alone
  (``exp(base.logp_sum)``, teacher-forced);
* ``base_correct``: whether the greedy answer with the photo alone is right;
* ``best_gain``: the largest step-one Delta-SI of a selectable crop;
* ``top_correct``: whether the greedy answer with that crop is right.

Kinds, in this order:

* ``zoom``: a crop raises the gold likelihood by at least ``gain_min`` and
  the photo alone is not already confidently right.  These teach where to
  zoom; all are kept.
* ``easy``: answered right with ``p_gold >= p_easy`` and no useful crop.
  With the cost term these still teach not to zoom, so a share
  ``keep_easy`` is kept.
* ``hopeless``: wrong with the photo, wrong with the top crop, and no crop
  reaches ``gain_min``.  Dropped: nothing in reach of the policy helps.
* ``uncertain``: the rest (right but unsure, or wrong with a crop that
  helps the answer but not the likelihood).  Kept.

The greedy answers stand in for GRPO's sampled ones, so this is a filter for
wasted rollouts, not an exact prediction of flat groups.  Rows that are
invalid or lack the generation check are dropped and counted.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

KINDS = ("zoom", "uncertain", "easy", "hopeless")


def row_stats(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Difficulty statistics of one info-gain row (``None``: unusable)."""
    generation = row.get("generation") or {}
    if not row.get("valid", True) or "base" not in generation or not row.get("steps"):
        return None
    logp_sum = (row.get("base") or {}).get("logp_sum")
    if logp_sum is None:
        return None
    steps = sorted(row["steps"], key=lambda s: int(s["step"]))
    return {
        "p_gold": math.exp(min(float(logp_sum), 0.0)),
        "base_correct": bool((generation.get("base") or {}).get("correct")),
        "top_correct": bool((generation.get("top") or {}).get("correct")),
        "best_gain": float(steps[0].get("chosen_delta_si", 0.0)),
    }


def classify(stats: Dict[str, Any], *, gain_min: float = 0.05, p_easy: float = 0.9) -> str:
    confident = stats["base_correct"] and stats["p_gold"] >= p_easy
    if stats["best_gain"] >= gain_min and not confident:
        return "zoom"
    if confident:
        return "easy"
    if not stats["base_correct"] and not stats["top_correct"]:
        return "hopeless"
    return "uncertain"


def select(
    rows: Sequence[Dict[str, Any]],
    *,
    ids: Optional[Set[str]] = None,
    gain_min: float = 0.05,
    p_easy: float = 0.9,
    keep_easy: float = 0.25,
    seed: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Chosen rows (``image_id``, ``kind``, statistics) and a report."""
    if not 0.0 <= keep_easy <= 1.0:
        raise ValueError("keep_easy must be in [0, 1]")
    counts: Counter = Counter()
    by_source: Dict[str, Counter] = {}
    labelled: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for row in rows:
        image_id = str(row.get("image_id"))
        if ids is not None and image_id not in ids:
            counts["not_selected"] += 1
            continue
        if image_id in seen:
            raise ValueError(f"image {image_id!r} appears in more than one info-gain row")
        seen.add(image_id)
        stats = row_stats(row)
        if stats is None:
            counts["unusable"] += 1
            continue
        kind = classify(stats, gain_min=gain_min, p_easy=p_easy)
        counts[kind] += 1
        source = str(row.get("source") or "default")
        by_source.setdefault(source, Counter())[kind] += 1
        labelled.append({"image_id": image_id, "kind": kind, "source": source, **stats})
    easy = sorted(r["image_id"] for r in labelled if r["kind"] == "easy")
    rng = random.Random(seed)
    rng.shuffle(easy)
    kept_easy = set(easy[: int(round(len(easy) * keep_easy))])
    chosen = [r for r in labelled
              if r["kind"] in ("zoom", "uncertain") or r["image_id"] in kept_easy]
    report = {
        "kinds": {k: counts[k] for k in KINDS},
        "kept": len(chosen),
        "kept_easy": len(kept_easy),
        "unusable": counts["unusable"],
        "not_selected": counts["not_selected"],
        "by_source": {s: {k: c[k] for k in KINDS} for s, c in sorted(by_source.items())},
        "params": {"gain_min": gain_min, "p_easy": p_easy, "keep_easy": keep_easy, "seed": seed},
    }
    return chosen, report


def write_selection(path: str | Path, chosen: Sequence[Dict[str, Any]]) -> None:
    """An ids CSV (``image_id`` first, as ``data.read_ids`` reads it)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image_id", "kind", "source", "p_gold", "base_correct", "top_correct", "best_gain"]
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(chosen)


def cmd_select(args) -> int:
    from infozoom.data import read_ids
    from infozoom.sft_data import read_jsonl

    rows = [row for path in args.info_gain for row in read_jsonl(path)]
    chosen, report = select(
        rows, ids=read_ids(args.train_ids), gain_min=args.gain_min, p_easy=args.p_easy,
        keep_easy=args.keep_easy, seed=args.seed,
    )
    write_selection(args.output, chosen)
    report_path = Path(args.output).with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if chosen else 1


def add_parser(sub) -> None:
    p = sub.add_parser("select", help="GRPO training ids by difficulty, from info-gain rows")
    p.add_argument("--info-gain", nargs="+", required=True, help="info_gain.jsonl file(s) made with --generate")
    p.add_argument("--train-ids", required=True, help="Only these images (the training split)")
    p.add_argument("--output", required=True, help="Selected ids CSV (pass it to grpo --train-ids)")
    p.add_argument("--gain-min", type=float, default=0.05, help="Delta-SI of a useful crop")
    p.add_argument("--p-easy", type=float, default=0.9, help="Gold probability of a confident answer")
    p.add_argument("--keep-easy", type=float, default=0.25, help="Share of easy images kept")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_select)
