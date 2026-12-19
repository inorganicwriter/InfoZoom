# -*- coding: utf-8 -*-
"""Tests for the comparison baselines: random and searched zooms, the DeepEyes
reward and the box-supervised cold start."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from infozoom import baselines, cli, grpo, sft_data
from infozoom import data as zdata
from infozoom.rewards import RewardConfig, episode_reward
from infozoom.tasks import TaskSpec

torch = pytest.importorskip("torch")

TASK = TaskSpec("choice", "B", question="What colour is the sign?", choices=("blue", "red"))


def _photo():
    image = Image.new("RGB", (64, 64), (90, 90, 90))
    image.paste((255, 0, 0), (0, 0, 32, 32))     # the evidence: top-left quadrant
    return image


class _Tok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


class ColourPolicy:
    """Sure of the answer only once the red region fills a crop."""

    def __init__(self, reply="<answer>B</answer>"):
        self.adapter = SimpleNamespace(tokenizer=_Tok(), last_prompt_tokens=0)
        self.reply = reply
        self.contexts = []

    def build_chat_inputs(self, messages, images):
        self.images = list(images)
        self.contexts.append((len(messages), len(images)))
        return {"input_ids": torch.zeros((1, 7), dtype=torch.long),
                "attention_mask": torch.ones((1, 7), dtype=torch.long)}

    def generate_ids(self, inputs, **kwargs):
        ids = inputs["input_ids"][0].tolist()
        self.adapter.last_prompt_tokens = len(ids)
        if ids[-len("<answer>"):] == [ord(c) for c in "<answer>"]:
            return [ord(c) for c in "B</answer>"]
        return [ord(c) for c in self.reply]

    @property
    def last_prompt_tokens(self):
        return self.adapter.last_prompt_tokens

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def _red_share(self):
        last = np.asarray(self.images[-1], dtype=float)
        return float(((last[..., 0] > 200) & (last[..., 1] < 50)).mean())

    def logprobs(self, inputs, ids, *, grad, return_entropy=False):
        entropy = 2.0 * (1.0 - self._red_share()) + 0.05
        values = torch.zeros(len(ids))
        entropies = torch.full((len(ids),), entropy)
        return (values, entropies) if return_entropy else values


def test_scripted_and_random_runner():
    policy = ColourPolicy()
    runner = baselines.RandomZoomRunner(side=0.25, seed=3)
    traj = runner(policy, _photo(), TASK, image_id="img1", max_zooms=2, sampling=grpo.SamplingConfig())
    again = runner(ColourPolicy(), _photo(), TASK, image_id="img1", max_zooms=2, sampling=grpo.SamplingConfig())
    assert traj.correct and traj.n_zooms == 2 and traj.boxes == again.boxes
    assert all(abs((b[2] - b[0]) - 0.25) < 1e-9 for b in traj.boxes)
    # Two scripted zoom turns (no model call), then one answer turn seeing three images.
    assert [t.action.get("scripted") for t in traj.turns] == [True, True, None]
    assert traj.turns[-1].n_images == 3 and traj.n_generated_tokens == len("<answer>B</answer>")
    bad = baselines.scripted_rollout(ColourPolicy(reply="<zoom>[0, 0, 0.5, 0.5]</zoom>"), _photo(), TASK, [],
                                     max_zooms=1)
    assert bad.truncated and bad.n_invalid == 2 and not bad.correct


def test_search_runner_finds_the_red_quadrant_and_pays_for_it():
    runner = baselines.SearchRunner(threshold=0.3)
    traj = runner(ColourPolicy(), _photo(), TASK, image_id="x", max_zooms=3, sampling=grpo.SamplingConfig())
    assert traj.boxes == [(0.0, 0.0, 0.5, 0.5)] and traj.correct
    # The full photo, then four children: five forced passes.
    assert traj.extra_prompt_tokens == 5 * (7 + len("<answer>"))
    assert traj.extra_generated_tokens == 5 * len("B</answer>")
    assert traj.to_dict()["extra_prompt_tokens"] == traj.extra_prompt_tokens
    # One zoom of three: the model is still told that no zoom is left.
    last = traj.turns[-1].messages[-1]["content"][-1]["text"]
    assert "No zooms left" in last


def test_evaluate_with_runner_counts_search_tokens(tmp_path):
    _photo().save(tmp_path / "a.png")
    row = {"image_id": "q1", "image_path": "a.png", "answer_type": "choice", "question": TASK.question,
           "choices": list(TASK.choices), "gold": "B", "source": "vstar", "eval_only": True,
           "target_boxes": [[0.0, 0.0, 0.5, 0.5]]}
    (tmp_path / "t.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    samples, _ = zdata.load_task_samples(tmp_path / "t.jsonl")
    summary = grpo.evaluate(ColourPolicy(), samples, max_zooms=2, output_path=tmp_path / "ep.jsonl",
                            runner=baselines.SearchRunner(threshold=0.3))
    episode = json.loads((tmp_path / "ep.jsonl").read_text(encoding="utf-8"))
    assert summary["accuracy"] == 1.0 and summary["target_hit_rate"] == 1.0
    assert episode["prompt_tokens"] == 7 + 5 * 15 and summary["prompt_tokens_mean"] == episode["prompt_tokens"]
    with pytest.raises(ValueError, match="gate"):
        grpo.evaluate(ColourPolicy(), samples, runner=baselines.RandomZoomRunner(), record_gate=True)
    parsed = cli.build_parser().parse_args(["eval", "--samples", "t.jsonl", "--model", "m", "--output", "o",
                                            "--baseline", "search", "--search-threshold", "0.2"])
    assert isinstance(cli._runner(parsed), baselines.SearchRunner)
    assert cli._runner(cli.build_parser().parse_args(
        ["eval", "--samples", "t.jsonl", "--model", "m", "--output", "o"])) is None


def test_deepeyes_conditional_tool_bonus():
    config = RewardConfig(lambda_info=0.0, lambda_cost=0.0, tool_bonus=0.5)

    def traj(correct, boxes):
        return SimpleNamespace(correct=correct, score=float(correct), boxes=boxes, crops=[], n_invalid=0,
                               truncated=False)

    assert episode_reward(traj(True, [(0, 0, 1, 1)]), None, None, config)["total"] == 1.5
    assert episode_reward(traj(True, []), None, None, config)["total"] == 1.0
    assert episode_reward(traj(False, [(0, 0, 1, 1)]), None, None, config)["total"] == 0.0
    assert episode_reward(traj(True, [(0, 0, 1, 1)]), None, None, RewardConfig(lambda_cost=0.0))["tool"] == 1.0
    assert cli._reward(cli.build_parser().parse_args(
        ["grpo", "--samples", "a", "--model", "m", "--train-ids", "t", "--output", "o", "--tool-bonus", "0.3"]
    )).tool_bonus == 0.3


def test_box_supervised_cold_start(tmp_path):
    _photo().save(tmp_path / "a.png")
    rows = [{"image_id": "v1", "image_path": "a.png", "answer_type": "open", "question": "what word?",
             "gold": "stop", "answers": ["stop"], "source": "viscot_textvqa",
             "target_boxes": [[0.1, 0.1, 0.3, 0.3], [0.2, 0.2, 0.5, 0.4]]},
            {"image_id": "v2", "image_path": "a.png", "answer_type": "open", "question": "q?", "gold": "x"}]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    samples, _ = zdata.load_task_samples(tmp_path / "train.jsonl")
    out, counts = sft_data.box_sft_rows(samples, max_zooms=2, pad=0.1)
    assert counts == {"box": 1, "skip_no_box": 1}
    assert out[0]["actions"][0]["box"] == [0.06, 0.07, 0.54, 0.43]
    assert out[0]["actions"][1]["answer"] == "stop" and out[0]["task"]["answer_type"] == "open"
    exported = sft_data.export_messages(out[0], tmp_path / "crops")
    assert len(exported["images"]) == 2 and exported["messages"][-1]["content"] == "<answer>stop</answer>"
    ids = tmp_path / "ids.csv"
    ids.write_text("image_id\nv1\nv2\n", encoding="utf-8")
    sft = tmp_path / "sft.jsonl"
    assert cli.main(["build-sft", "--samples", str(tmp_path / "train.jsonl"), "--from-boxes",
                     "--train-ids", str(ids), "--output", str(sft)]) == 0
    assert [json.loads(line)["kind"] for line in sft.read_text().splitlines()] == ["box"]
    assert cli.main(["build-sft", "--samples", str(tmp_path / "train.jsonl"),
                     "--train-ids", str(ids), "--output", str(sft)]) == 2
