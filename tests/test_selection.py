# -*- coding: utf-8 -*-
"""Tests for difficulty-based selection of GRPO training images."""

from __future__ import annotations

import json
import math

import pytest

from infozoom import cli, selection
from infozoom.data import read_ids


def _row(image_id, *, p_gold, base, top, gain, source="viscot_textvqa", valid=True, generate=True):
    row = {"image_id": image_id, "valid": valid, "source": source,
           "base": {"logp_sum": math.log(p_gold), "logp_mean": math.log(p_gold)},
           "steps": [{"step": 1, "chosen": "grid0", "chosen_delta_si": gain}]}
    if generate:
        row["generation"] = {"base": {"correct": base}, "top": {"correct": top}}
    return row


ROWS = [
    _row("zoom", p_gold=0.3, base=False, top=True, gain=0.4),
    _row("zoom_right_unsure", p_gold=0.5, base=True, top=True, gain=0.2),
    _row("easy1", p_gold=0.95, base=True, top=True, gain=0.01, source="geo"),
    _row("easy2", p_gold=0.99, base=True, top=True, gain=0.3, source="geo"),   # confident: not zoom
    _row("hopeless", p_gold=0.01, base=False, top=False, gain=0.0),
    _row("uncertain", p_gold=0.4, base=True, top=True, gain=0.0),
    _row("top_only", p_gold=0.05, base=False, top=True, gain=0.01),
    _row("bad", p_gold=0.5, base=True, top=True, gain=0.5, valid=False),
    _row("nogen", p_gold=0.5, base=True, top=True, gain=0.5, generate=False),
]


def test_classify_kinds():
    kinds = {r["image_id"]: selection.classify(selection.row_stats(r)) for r in ROWS[:7]}
    assert kinds == {"zoom": "zoom", "zoom_right_unsure": "zoom", "easy1": "easy", "easy2": "easy",
                     "hopeless": "hopeless", "uncertain": "uncertain", "top_only": "uncertain"}
    assert selection.row_stats(ROWS[7]) is None and selection.row_stats(ROWS[8]) is None


def test_select_keeps_share_of_easy_and_reports():
    chosen, report = selection.select(ROWS, keep_easy=0.5)
    ids = {r["image_id"] for r in chosen}
    assert {"zoom", "zoom_right_unsure", "uncertain", "top_only"} <= ids and "hopeless" not in ids
    assert len(ids & {"easy1", "easy2"}) == 1 and report["kept_easy"] == 1
    assert report["kinds"] == {"zoom": 2, "uncertain": 2, "easy": 2, "hopeless": 1}
    assert report["unusable"] == 2 and report["by_source"]["geo"]["easy"] == 2
    none, _ = selection.select(ROWS, keep_easy=0.0, ids={"easy1", "zoom"})
    assert [r["image_id"] for r in none] == ["zoom"]
    with pytest.raises(ValueError, match="more than one"):
        selection.select([ROWS[0], ROWS[0]])
    with pytest.raises(ValueError):
        selection.select(ROWS, keep_easy=1.5)


def test_select_cli_writes_ids(tmp_path, capsys):
    gains = tmp_path / "info_gain.jsonl"
    gains.write_text("".join(json.dumps(r) + "\n" for r in ROWS), encoding="utf-8")
    train = tmp_path / "train_ids.csv"
    train.write_text("image_id\n" + "\n".join(r["image_id"] for r in ROWS) + "\n", encoding="utf-8")
    out = tmp_path / "sel" / "grpo_ids.csv"
    assert cli.main(["select", "--info-gain", str(gains), "--train-ids", str(train),
                     "--output", str(out), "--keep-easy", "0"]) == 0
    assert read_ids(out) == {"zoom", "zoom_right_unsure", "uncertain", "top_only"}
    report = json.loads(out.with_suffix(".report.json").read_text(encoding="utf-8"))
    assert report["kept"] == 4
