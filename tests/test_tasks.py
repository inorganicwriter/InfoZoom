# -*- coding: utf-8 -*-
"""Tests for answer types, benchmark converters and task-aware episodes."""

from __future__ import annotations

import base64
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from infozoom import benchmarks, cli, protocol, sft_data
from infozoom import data as zdata
from infozoom import info_gain as ig
from infozoom.env import rollout
from infozoom.tasks import TaskSpec, anls, as_task, choice_letter

CHOICES = ("rubber", "cotton", "kevlar", "leather")


def _choice(gold="B", choices=CHOICES):
    return TaskSpec("choice", gold, question="What is the material of the glove?", choices=choices)


def _photo():
    image = Image.new("RGB", (90, 90), (100, 100, 100))
    image.paste((255, 0, 0), (0, 0, 30, 30))
    return image


def _is_red(image) -> bool:
    return np.asarray(image, dtype=float)[..., 0].mean() > 200


# ---------------------------------------------------------------------------
# Answer types
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reply, letter", [
    ("B", "B"), ("(B)", "B"), ("b", "B"), ("B.", "B"), ("B. cotton", "B"), ("(B) cotton", "B"),
    ("The answer is B", "B"), ("Answer: C", "C"), ("cotton", "B"), ("Cotton.", "B"),
    ("B\nbecause it looks soft", "B"),
    ("A or B", None), ("E", None), ("B. rubber", None), ("blue", None), ("", None),
    ("a cat", None),
])
def test_choice_letter(reply, letter):
    assert choice_letter(reply, CHOICES) == letter


def test_choice_letter_duplicate_option_text_is_ambiguous():
    assert choice_letter("left", ("left", "left")) is None
    assert choice_letter("A", ("left", "left")) == "A"


def test_task_spec_validation_prompts_and_score():
    task = _choice()
    assert task.closed_set() == ["A", "B", "C", "D"] and task.target() == "B"
    prompt = task.scorer_prompt()
    assert "(B) cotton" in prompt and "option's letter" in prompt
    assert prompt.startswith("The first image is a photo.")
    agent = task.agent_prompt(2)
    assert "(D) leather" in agent and "<answer>option letter</answer>" in agent
    assert "at most 2 times" in agent
    assert task.score("B. cotton") == 1.0 and task.score("A") == 0.0 and task.score(None) == 0.0
    assert task.is_correct("(B)") and not task.is_correct("A or B")
    assert TaskSpec.from_dict(task.to_dict()) == task

    for bad in (
        dict(answer_type="choice", gold="E", question="q", choices=("a", "b")),
        dict(answer_type="choice", gold="A", question="q", choices=("a",)),
        dict(answer_type="open", gold="x"),
        dict(answer_type="yesno", gold="x"),
    ):
        with pytest.raises(ValueError):
            TaskSpec(**bad)

    country = as_task("France")
    assert country.answer_type == "country" and country.closed_set() is None
    assert country.scorer_prompt() == ig.INFO_GAIN_PROMPT
    assert country.agent_prompt(3) == protocol.agent_prompt(3)
    assert country.is_correct("france") and not country.is_correct("France or Spain")


def test_open_answers_anls_and_exact():
    task = TaskSpec("open", "42%", question="Share?", answers=("42%", "42 percent"))
    assert task.score("42%") == 1.0 and task.is_correct("42 Percent.")
    assert task.score("43%") == pytest.approx(1 - 1 / 3)
    assert task.score("something else") == 0.0 and not task.is_correct("43%")
    assert anls("Lisbon", ["lisbon"]) == 1.0
    assert as_task(SimpleNamespace(answer_type="open", gold="x", question="q")).answers == ("x",)


# ---------------------------------------------------------------------------
# Task JSONL and guards
# ---------------------------------------------------------------------------

def _task_jsonl(tmp_path, rows, name="tasks.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _row(image_id, image="a.png", **extra):
    row = {"image_id": image_id, "image_path": image, "answer_type": "choice", "question": "q?",
           "choices": ["x", "y"], "gold": "A", "source": "vstar", "eval_only": True}
    row.update(extra)
    return row


def test_load_task_samples_paths_filters_and_errors(tmp_path):
    _photo().save(tmp_path / "a.png")
    path = _task_jsonl(tmp_path, [
        _row("q1"), _row("q2", image="missing.png"), _row("q3", source="hrbench_4k", group="c1"),
    ])
    samples, skipped = zdata.load_task_samples(path)
    assert [s.image_id for s in samples] == ["q1", "q3"] and skipped["no_image"] == 1
    assert samples[0].image_path == str(tmp_path / "a.png")
    assert samples[0].cluster_id == "image:q1" and samples[1].group == "c1"
    assert as_task(samples[0]) == TaskSpec("choice", "A", question="q?", choices=("x", "y"))

    only, _ = zdata.load_task_samples(path, sources=["hrbench_4k"])
    assert [s.image_id for s in only] == ["q3"]
    picked, _ = zdata.load_task_samples(path, ids={"q1"})
    assert [s.image_id for s in picked] == ["q1"]

    with pytest.raises(ValueError, match="duplicate"):
        zdata.load_task_samples(_task_jsonl(tmp_path, [_row("q1"), _row("q1")], "dup.jsonl"))
    with pytest.raises(ValueError, match="not an option letter"):
        zdata.load_task_samples(_task_jsonl(tmp_path, [_row("q1", gold="C")], "bad.jsonl"))


def test_assert_trainable_refuses_benchmark_items(tmp_path):
    _photo().save(tmp_path / "a.png")
    samples, _ = zdata.load_task_samples(_task_jsonl(tmp_path, [_row("q1")]))
    with pytest.raises(ValueError, match="evaluation-only"):
        zdata.assert_trainable(samples, holdout_gt=tmp_path / "none.csv")
    zdata.assert_trainable(samples, allow_holdout=True)
    # Non-geolocation training data does not need the im2gps3k file.
    train, _ = zdata.load_task_samples(_task_jsonl(tmp_path, [_row("t1", eval_only=False)], "t.jsonl"))
    zdata.assert_trainable(train, holdout_gt=tmp_path / "none.csv")


def test_cli_samples_source_rules(tmp_path):
    _photo().save(tmp_path / "a.png")
    path = _task_jsonl(tmp_path, [_row("q1")])
    args = SimpleNamespace(samples=str(path), sources=None, gt=None, image_dir=None, manifest=None)
    assert [s.image_id for s in cli._samples(args, None, need_ids=True)] == ["q1"]
    with pytest.raises(ValueError, match="either"):
        cli._samples(SimpleNamespace(**{**vars(args), "gt": "gt.csv"}), None)
    with pytest.raises(ValueError, match="--ids"):
        cli._samples(SimpleNamespace(samples=None, sources=None, gt="gt.csv", image_dir=".",
                                     manifest=None), None, need_ids=True)
    parsed = cli.build_parser().parse_args(
        ["eval", "--samples", str(path), "--model", "m", "--output", "o"])
    assert parsed.ids is None and parsed.samples == [str(path)]


# ---------------------------------------------------------------------------
# Converters
# ---------------------------------------------------------------------------

def test_vstar_conversion(tmp_path):
    root = tmp_path / "vstar"
    (root / "direct_attributes").mkdir(parents=True)
    Image.new("RGB", (200, 100)).save(root / "direct_attributes" / "sa_1.jpg")
    (root / "direct_attributes" / "sa_1.json").write_text(json.dumps({
        "target_object": ["glove"], "bbox": [[20, 10, 50, 40]],
        # The annotation lists options in another order: the text is authoritative.
        "options": ["leather", "rubber"],
    }), encoding="utf-8")
    text = ("What is the material of the glove?\n(A) rubber\n(B) cotton\n(C) kevlar\n(D) leather\n"
            "Answer with the option's letter from the given choices directly.")
    (root / "test_questions.jsonl").write_text(json.dumps({
        "image": "direct_attributes/sa_1.jpg", "text": text, "category": "direct_attributes",
        "question_id": "0", "label": "A",
    }) + "\n", encoding="utf-8")
    output = tmp_path / "out" / "vstar.jsonl"
    assert cli.main(["bench-convert", "vstar", "--root", str(root), "--output", str(output)]) == 0
    samples, _ = zdata.load_task_samples(output)
    (s,) = samples
    assert s.image_id == "vstar_0" and s.gold == "A" and s.eval_only and s.source == "vstar"
    assert s.question == "What is the material of the glove?"
    assert s.choices == list(CHOICES)
    assert s.target_boxes == [pytest.approx([0.1, 0.1, 0.35, 0.5])]
    assert s.cluster_id == "vstar:sa_1"
    assert benchmarks.parse_choice_text("Q?\n(A) left\n(B) right") == ("Q?", ["left", "right"])
    with pytest.raises(ValueError):
        benchmarks.parse_choice_text("Q?\n(A) left\n(C) right")


def _b64_png(color):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_hrbench_conversion_shares_images(tmp_path):
    # Column order and quoting as in the released hr_bench_4k.tsv.
    def line(*values):
        return "\t".join(f'"{v}"' for v in values)

    header = line("index", "answer", "question", "A", "B", "C", "D", "category", "cycle_category", "image") + "\n"
    lines = [
        line(0, "A", "Colour of the sign?", "red", "blue", "green", "black", "single", "cycle1",
             _b64_png((255, 0, 0))),
        line(1, "D", "Colour of the sign?", "blue", "green", "black", "red", "single", "cycle2", 0),
        # The released files repeat the image bytes in every cycle.
        line(2, "B", "Colour of the sign?", "black", "red", "blue", "green", "single", "cycle3",
             _b64_png((255, 0, 0))),
        line(3, "A", "Colour of the box?", "green", "red", "blue", "black", "cross", "cycle1",
             _b64_png((0, 255, 0))),
    ]
    tsv = tmp_path / "hr_bench_4k.tsv"
    tsv.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    output = tmp_path / "hr4k.jsonl"
    code = cli.main(["bench-convert", "hrbench", "--root", str(tsv), "--image-dir",
                     str(tmp_path / "img"), "--output", str(output)])
    assert code == 0
    samples, _ = zdata.load_task_samples(output)
    by_id = {s.image_id: s for s in samples}
    assert set(by_id) == {f"hrbench_4k_{i}" for i in range(4)}
    first, ref, repeat, other = (by_id[f"hrbench_4k_{i}"] for i in range(4))
    assert first.image_path == ref.image_path == repeat.image_path and first.image_path.endswith(".png")
    assert first.cluster_id == ref.cluster_id == repeat.cluster_id == "hrbench_4k:image0"
    assert other.image_path != first.image_path and other.cluster_id == "hrbench_4k:image3"
    assert len(list((tmp_path / "img").iterdir())) == 2
    assert [by_id[f"hrbench_4k_{i}"].group for i in range(3)] == ["cycle1", "cycle2", "cycle3"]
    samples = [first, ref]
    assert samples[1].choices == ["blue", "green", "black", "red"] and samples[1].gold == "D"
    with Image.open(samples[0].image_path) as image:
        assert image.getpixel((0, 0)) == (255, 0, 0)


def test_infovqa_conversion(tmp_path):
    (tmp_path / "img").mkdir()
    _photo().save(tmp_path / "img" / "10.jpeg")
    questions = tmp_path / "val.json"
    questions.write_text(json.dumps({"data": [
        {"questionId": 1, "question": "Year?", "image_local_name": "10.jpeg",
         "answers": ["2019", "2019."], "question_types": ["Table/List"]},
        {"questionId": 2, "question": "Test row", "image_local_name": "10.jpeg"},
    ]}), encoding="utf-8")
    output = tmp_path / "infovqa.jsonl"
    assert cli.main(["bench-convert", "infovqa", "--root", str(questions), "--image-dir",
                     str(tmp_path / "img"), "--output", str(output)]) == 0
    (s,), _ = zdata.load_task_samples(output)
    assert s.answer_type == "open" and s.answers == ["2019", "2019."] and s.category == "Table/List"


def test_benchmark_metrics_average_cycles():
    rows = [
        {"source": "hrbench_4k", "category": "single", "group": "c1", "score": 1.0, "correct": True},
        {"source": "hrbench_4k", "category": "single", "group": "c1", "score": 1.0, "correct": True},
        {"source": "hrbench_4k", "category": "cross", "group": "c1", "score": 1.0, "correct": True},
        {"source": "hrbench_4k", "category": "single", "group": "c2", "score": 0.0, "correct": False},
        {"source": "vstar", "category": "relative_position", "score": 0.0, "correct": False},
        {"source": "vstar", "category": "direct_attributes", "score": 1.0, "correct": True},
    ]
    out = benchmarks.benchmark_metrics(rows)
    assert out["hrbench_4k"]["accuracy"] == pytest.approx(0.5)      # mean of 1.0 and 0.0
    assert out["hrbench_4k"]["groups"] == 2
    assert out["hrbench_4k"]["categories"]["single"]["accuracy"] == pytest.approx(0.5)
    assert out["vstar"]["accuracy"] == pytest.approx(0.5) and out["vstar"]["groups"] is None
    assert benchmarks.box_coverage([0, 0, 0.5, 0.5], [0.25, 0.25, 0.75, 0.75]) == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Episodes and Delta-SI on a choice task
# ---------------------------------------------------------------------------

class ZoomThenAnswer:
    """Zooms on the top-left cell, then answers ``letter`` (or ``first`` first)."""

    def __init__(self, letter="B", first=None):
        self.letter, self.first = letter, first
        self.prompts = []

    def build_chat_inputs(self, messages, images):
        self.prompts.append(messages[0]["content"][1]["text"])
        return {"input_ids": np.zeros((1, 5)), "n": len(images), "last": messages[-1]}

    def generate_ids(self, inputs, **kwargs):
        return [inputs["n"]]

    def decode(self, ids):
        if ids[0] == 1:
            return self.first or "<zoom>[0, 0, 0.33, 0.33]</zoom>"
        return f"<answer>{self.letter}</answer>"


def test_rollout_choice_task_prompt_and_judging():
    policy = ZoomThenAnswer("(B) cotton")
    traj = rollout(policy, _photo(), _choice(), max_zooms=1)
    assert traj.correct and traj.score == 1.0 and traj.gold == "B" and traj.n_zooms == 1
    assert "(A) rubber" in policy.prompts[0] and "option letter" in policy.prompts[0]
    assert "option letter" in traj.turns[1].messages[-1]["content"][1]["text"]

    traj = rollout(ZoomThenAnswer("A", first="hmm"), _photo(), _choice(), max_zooms=1)
    assert "<answer>option letter</answer>" in traj.turns[1].messages[-1]["content"][0]["text"]
    assert not traj.correct and traj.score == 0.0


class ChoiceAdapter:
    """Letter likelihoods: B becomes likely once the red region is shown."""

    def build_inputs(self, images, prompt):
        self.prompt = prompt
        return {"input_ids": np.zeros((1, 10 + 4 * len(images))), "images": list(images)}

    def answer_logprobs(self, inputs, answer):
        informed = any(_is_red(img) for img in inputs["images"][1:])
        return np.array([-0.1 if (answer == "B") == informed else -2.0])

    def image_token_indices(self, inputs):
        return np.arange(4 * len(inputs["images"]))

    def generate(self, inputs, max_new_tokens=16, temperature=0.0):
        return "B" if any(_is_red(img) for img in inputs["images"][1:]) else "A"


def test_analyze_image_choice_task_scores_letter_and_letter_entropy():
    adapter = ChoiceAdapter()
    cands = ig.build_candidates([], grid=3, random_per_clue=0, pad=0.0, min_side=0.1)
    result = ig.analyze_image(adapter, _photo(), _choice(), cands, generate=True,
                              prompt="IGNORED country prompt")
    assert "(B) cotton" in adapter.prompt and "IGNORED" not in adapter.prompt
    assert result.gold_answer == "B" and result.task["choices"] == list(CHOICES)
    by_id = {c["candidate_id"]: c for c in result.candidates}
    assert by_id["grid0"]["delta_si"] == pytest.approx(1.9)
    assert result.generation["top"]["correct"] and not result.generation["base"]["correct"]
    assert result.entropy["candidate_set_size"] == 4 and result.entropy["delta_h"] > 0

    # The SFT row keeps the task: prompts and answers are the choice format.
    row = result.to_dict()
    row.update(image_id="img", steps=[{"step": 1, "chosen": "grid0", "chosen_delta_si": 1.9}])
    out, counts = sft_data.build_sft_rows([row], {"img": "x.png"})
    assert counts == {"zoom1": 1} and out[0]["task"]["answer_type"] == "choice"
    from infozoom.grpo import sft_turns

    turns = sft_turns(out[0])
    assert turns[-1]["text"] == "<answer>B</answer>"
    assert "(C) kevlar" in turns[0]["messages"][0]["content"][1]["text"]


def test_evaluate_reports_benchmarks_and_target_hits(tmp_path):
    from infozoom import grpo

    rows = []
    for k, (box, group) in enumerate([([0.0, 0.0, 0.3, 0.3], "c1"), ([0.6, 0.6, 0.9, 0.9], "c2")]):
        _photo().save(tmp_path / f"{k}.png")
        rows.append(_row(f"q{k}", image=f"{k}.png", choices=list(CHOICES), gold="B",
                         target_boxes=[box], group=group, category="single"))
    samples, _ = zdata.load_task_samples(_task_jsonl(tmp_path, rows))
    summary = grpo.evaluate(ZoomThenAnswer("B"), samples, max_zooms=1,
                            output_path=tmp_path / "episodes.jsonl")
    assert summary["accuracy"] == 1.0 and summary["score_mean"] == 1.0
    assert summary["benchmarks"]["vstar"]["accuracy"] == 1.0
    assert summary["target_hit_rate"] == pytest.approx(0.5)
    assert summary["target_found_rate"] == pytest.approx(0.5)
    first = json.loads((tmp_path / "episodes.jsonl").read_text().splitlines()[0])
    assert first["target_hits"] == [True] and first["source"] == "vstar"
    turns_prompt = sum(t["prompt_tokens"] for t in first["turns"])
    assert first["prompt_tokens"] == turns_prompt and first["gate_applied"] is False
    assert first["generated_tokens"] == sum(t["n_generated_tokens"] for t in first["turns"])
