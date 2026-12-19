# -*- coding: utf-8 -*-
"""Tests for the LLM judge fallback (no network: a local fake endpoint)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from PIL import Image

from infozoom import cli, judge
from infozoom.tasks import TaskSpec

TASK = TaskSpec("choice", "B", question="What colour is the glove?", choices=("red", "blue", "green"))


def test_parse_letter():
    letters = TASK.letters
    assert judge.parse_letter("B", letters) == "B"
    assert judge.parse_letter("Letter: C.", letters) == "C"
    assert judge.parse_letter("I think A", letters) == "A"
    assert judge.parse_letter("Z", letters) == "Z"
    assert judge.parse_letter("D", letters) is None and judge.parse_letter("none", letters) is None


def test_rejudge_only_unreadable_choice_answers(tmp_path):
    rows = [
        {"image_id": "rule", "answer": "B", "correct": True, "score": 1.0},
        {"image_id": "free", "answer": "It is a blue one, I believe", "correct": False, "score": 0.0},
        {"image_id": "none", "answer": None, "correct": False, "score": 0.0},
        {"image_id": "open", "answer": "x", "correct": False, "score": 0.2},
        {"image_id": "again", "answer": "It is a blue one, I believe", "correct": False, "score": 0.0},
    ]
    tasks = {"rule": TASK, "free": TASK, "none": TASK, "again": TASK,
             "open": TaskSpec("open", "y", question="q?", answers=("y",))}
    calls = []

    def fake(prompt):
        calls.append(prompt)
        assert "B. blue" in prompt and "It is a blue one" in prompt
        return "B"

    cache = judge.JudgeCache(tmp_path / "cache.jsonl")
    out, counts = judge.rejudge(rows, tasks, fake, cache=cache)
    assert counts == {"rule": 1, "judged": 1, "no_answer": 1, "not_choice": 1, "cached": 1, "changed": 2}
    assert len(calls) == 1
    by_id = {r["image_id"]: r for r in out}
    assert by_id["free"]["correct"] and by_id["free"]["rule_correct"] is False
    assert by_id["free"]["judge"]["letter"] == "B"
    assert by_id["rule"]["correct"] and "judge" not in by_id["rule"]
    assert by_id["open"]["score"] == 0.2 and not by_id["none"]["correct"]
    # The cache survives a restart.
    _, again = judge.rejudge(rows[1:2], tasks, lambda p: "A", cache=judge.JudgeCache(tmp_path / "cache.jsonl"))
    assert again["cached"] == 1


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((self.path, self.headers.get("Authorization"), body))
        reply = json.dumps({"choices": [{"message": {"content": "B"}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


def test_judge_cli_against_local_endpoint(tmp_path, monkeypatch):
    _Handler.seen = []
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
        samples = tmp_path / "bench.jsonl"
        samples.write_text(json.dumps({
            "image_id": "q1", "image_path": "a.png", "answer_type": "choice", "question": TASK.question,
            "choices": list(TASK.choices), "gold": "B", "source": "vstar", "eval_only": True}) + "\n",
            encoding="utf-8")
        run = tmp_path / "eval"
        run.mkdir()
        (run / "episodes.jsonl").write_text(json.dumps({
            "image_id": "q1", "answer": "the second one", "correct": False, "score": 0.0,
            "source": "vstar", "group": None}) + "\n", encoding="utf-8")
        monkeypatch.setenv("JUDGE_KEY", "secret")
        out = tmp_path / "judged"
        assert cli.main(["judge", "--rows", str(run), "--samples", str(samples), "--output", str(out),
                         "--api-base", f"http://127.0.0.1:{server.server_port}/v1", "--model", "j",
                         "--api-key-env", "JUDGE_KEY"]) == 0
        path, auth, body = _Handler.seen[0]
        assert path == "/v1/chat/completions" and auth == "Bearer secret" and body["temperature"] == 0.0
        row = json.loads((out / "episodes.jsonl").read_text(encoding="utf-8"))
        assert row["correct"] is True and row["rule_correct"] is False
        summary = json.loads((out / "judge_summary.json").read_text(encoding="utf-8"))
        assert summary["episodes.jsonl"]["judged"]["eval"]["vstar"]["accuracy"] == 1.0
        assert summary["episodes.jsonl"]["rule"]["eval"]["vstar"]["accuracy"] == 0.0
        # The run directory itself is refused as output.
        assert cli.main(["judge", "--rows", str(run), "--samples", str(samples), "--output", str(run),
                         "--api-base", "http://127.0.0.1:1/v1", "--model", "j"]) == 2
    finally:
        server.shutdown()
