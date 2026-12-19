#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarise ``info-gain`` output (Delta-SI validation).

Example:
    python scripts/analyze_info_gain.py \
        --results data/experiments/imageo/info_gain/qwen4/info_gain.jsonl \
        --output data/experiments/imageo/info_gain/qwen4/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infozoom.info_gain_analysis import analyze, load_rows  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", required=True, help="info_gain.jsonl")
    parser.add_argument("--whitebox-dir", default=None, help="Grounding .npz directory (optional)")
    parser.add_argument("--output", default=None, help="Write the summary JSON here")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    all_rows = load_rows(args.results, include_invalid=True)
    rows = [r for r in all_rows if r.get("valid", True)]
    if not rows:
        print("No valid rows", file=sys.stderr)
        return 1
    report = analyze(
        rows,
        whitebox_dir=args.whitebox_dir,
        n_invalid=len(all_rows) - len(rows),
        seed=args.seed,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
