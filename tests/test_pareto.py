# -*- coding: utf-8 -*-
"""Tests for the token-accuracy summary."""

from __future__ import annotations

import csv
import json

import pytest

from infozoom import cli, pareto


def _episode(image_id, correct, prompt, *, gate=None, source="vstar", group=None, score=None, generated=5):
    row = {"image_id": image_id, "source": source, "group": group, "correct": correct,
           "score": float(correct) if score is None else score, "prompt_tokens": prompt,
           "generated_tokens": generated, "gate_applied": False, "turns": []}
    if gate is not None:
        row["gate"] = gate
    return row


def _gate(entropy, correct, prompt=100):
    return {"answer": "B", "entropy_max": entropy, "correct": correct, "score": float(correct),
            "prompt_tokens": prompt, "generated_tokens": 2}


def _write(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return folder


def test_eval_points_with_gate_sweep():
    rows = [_episode("a", True, 300, gate=_gate(0.1, True)), _episode("b", True, 500, gate=_gate(1.0, False))]
    points = dict(pareto.eval_points("zoom", rows, gate_thresholds=[0.5]))
    assert [r["tokens"] for r in points["zoom"]] == [300, 500]
    gated = points["zoom@gate<=0.5"]
    # a passes the gate (gate tokens only); b fails (gate pass + episode).
    assert [r["tokens"] for r in gated] == [100, 600]
    assert [r["correct"] for r in gated] == [1.0, 1.0]
    total = dict(pareto.eval_points("zoom", rows, tokens="total", gate_thresholds=[2.0]))
    assert [r["tokens"] for r in total["zoom@gate<=2"]] == [102, 102]
    assert [r["correct"] for r in total["zoom@gate<=2"]] == [1.0, 0.0]
    # An applied gate (or a missing one) gives no sweep.
    applied = [{**r, "gate_applied": True} for r in rows]
    assert [label for label, _ in pareto.eval_points("zoom", applied)] == ["zoom"]


def test_summary_front_cycles_and_same_images():
    def rows(correct, tokens, ids=("a", "b")):
        return [pareto._row({"image_id": i, "source": "hrbench_4k", "group": g}, score=c, correct=c, tokens=t)
                for i, g, c, t in zip(ids, ("c1", "c2"), correct, tokens)]

    runs = [("cheap", rows([1, 0], [100, 100])),       # 0.5 @ 100
            ("dear", rows([1, 1], [400, 400])),        # 1.0 @ 400
            ("worse", rows([0, 0], [500, 500]))]       # dominated
    summary = pareto.summarize(runs, n_boot=50)
    entry = summary["sources"]["hrbench_4k"]
    front = {p["label"]: p["on_front"] for p in entry["points"]}
    assert front == {"cheap": True, "dear": True, "worse": False}
    assert entry["same_images"] and [p["label"] for p in entry["points"]] == ["cheap", "dear", "worse"]
    cheap = entry["points"][0]
    assert cheap["metric"] == pytest.approx(0.5) and len(cheap["metric_ci"]) == 2
    other = pareto.summarize([("x", rows([1, 1], [1, 1])), ("y", rows([1, 1], [1, 1], ids=("a", "z")))],
                             n_boot=0)
    assert not other["sources"]["hrbench_4k"]["same_images"]
    with pytest.raises(ValueError, match="duplicate"):
        pareto.summarize([("x", rows([1, 1], [1, 1])), ("x", rows([1, 1], [1, 1]))])


def test_pareto_cli_reads_eval_and_router_eval(tmp_path, capsys):
    base = _write(tmp_path / "base", "episodes.jsonl",
                  [_episode("a", True, 900), _episode("b", False, 900, source=None)])
    enc = _write(tmp_path / "enc", "encoding_rows.jsonl", [
        {"image_id": "a", "config": "router@0.5", "correct": True, "score": 1.0, "source": "vstar",
         "group": None, "prompt_tokens": 400},
        {"image_id": "a", "config": "full", "correct": True, "score": 1.0, "source": "vstar",
         "group": None, "prompt_tokens": 900},
    ])
    out = tmp_path / "pareto"
    assert cli.main(["pareto", "--run", f"base={base}", f"merge={enc}", "--output", str(out),
                     "--bootstrap", "0"]) == 0
    summary = json.loads((out / "pareto.json").read_text(encoding="utf-8"))
    vstar = {p["label"]: p for p in summary["sources"]["vstar"]["points"]}
    assert set(vstar) == {"base", "merge/router@0.5", "merge/full"}
    assert vstar["merge/router@0.5"]["on_front"] and not vstar["base"]["on_front"]
    assert set(summary["sources"]) == {"vstar", "default"}
    with (out / "pareto.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 4
    assert "front: merge/router@0.5" in capsys.readouterr().out
    # router-eval has no generated-token counts; a missing directory is an error.
    assert cli.main(["pareto", "--run", f"merge={enc}", "--output", str(out), "--tokens", "total"]) == 2
    assert cli.main(["pareto", "--run", f"x={tmp_path / 'none'}", "--output", str(out)]) == 2
    assert cli.main(["pareto", "--run", "noequals", "--output", str(out)]) == 2
