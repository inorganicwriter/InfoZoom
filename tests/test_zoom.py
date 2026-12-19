# -*- coding: utf-8 -*-
"""Tests for zoom-in post-training (step 2): protocol, env, rewards, data, GRPO."""

from __future__ import annotations

import contextlib
import json
import re

import numpy as np
import pytest
from PIL import Image

from infozoom.info_gain import AnswerScore
from infozoom import data as zdata
from infozoom import grpo, protocol, sft_data
from infozoom.env import SamplingConfig, Trajectory, rollout
from infozoom.rewards import ContextScorer, RewardConfig, episode_reward, marginal_gains

torch = pytest.importorskip("torch")


def _photo():
    image = Image.new("RGB", (90, 90), (100, 100, 100))
    image.paste((255, 0, 0), (0, 0, 30, 30))
    return image


def _is_red(image) -> bool:
    return np.asarray(image, dtype=float)[..., 0].mean() > 200


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

def test_parse_action():
    a = protocol.parse_action("Look closer. <zoom>[0.1, 0.2, 0.5, 0.6]</zoom>")
    assert a.kind == "zoom" and a.box == pytest.approx((0.1, 0.2, 0.5, 0.6))
    assert protocol.parse_action("<answer> France. </answer>").answer == "France"
    # The first tag counts.
    assert protocol.parse_action("<answer>Spain</answer><zoom>[0,0,1,1]</zoom>").kind == "answer"
    assert protocol.parse_action("<ZOOM>0 0 .5 .5</ZOOM>").kind == "zoom"
    for bad in ("France", "<zoom>[0.1, 0.2, 0.5]</zoom>", "<zoom>[0, 0, 2, 2]</zoom>",
                "<zoom>[0.3, 0.3, 0.31, 0.6]</zoom>", "<answer> </answer>"):
        assert protocol.parse_action(bad).kind == "invalid", bad


def test_build_conversation_matches_rollout_layout():
    turns = protocol.build_conversation(
        [("zoom", (0.0, 0.0, 0.5, 0.5), ""), ("answer", None, "France")], max_zooms=2,
    )
    (m0, t0, n0), (m1, t1, n1) = turns
    assert t0 == "<zoom>[0.00, 0.00, 0.50, 0.50]</zoom>" and n0 == 1 and len(m0) == 1
    assert t1 == "<answer>France</answer>" and n1 == 2
    assert [m["role"] for m in m1] == ["user", "assistant", "user"]
    assert "Zooms left: 1" in m1[-1]["content"][1]["text"]
    assert "at most 2 times" in m0[0]["content"][1]["text"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _gt(tmp_path, rows, header="image_id,source_id,latitude,longitude,country", name="gt.csv"):
    path = tmp_path / name
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_load_samples_manifest_source_id_and_skips(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for name in ("src-a.jpeg", "b.jpg", "srcc.png"):
        Image.new("RGB", (4, 4)).save(images / name)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("image_id,file_name,relative_path\na,src-a.jpeg,images/src-a.jpeg\n", encoding="utf-8")
    gt = _gt(tmp_path, [
        "a,src-a,48.1,2.1,France", "b,,40,-3,Spain", "c,srcc,10,10,USA",
        "d,,1,1,", "e,,1,1,Italy",
    ])
    samples, skipped = zdata.load_samples(gt, images, manifest=manifest)
    assert [s.image_id for s in samples] == ["a", "b", "c"]
    assert samples[2].gold == "United States"
    assert skipped == {"not_selected": 0, "no_country": 1, "no_image": 1}
    only, _ = zdata.load_samples(gt, images, ids={"b"})
    assert [s.image_id for s in only] == ["b"]


def test_cluster_split_and_holdout_guard(tmp_path):
    samples = [
        zdata.Sample(f"i{k}", "x.jpg", "France", f"c{k}", latitude=float(k), longitude=float(k))
        for k in range(40)
    ]
    samples.append(zdata.Sample("near", "x.jpg", "France", "c0", latitude=0.01, longitude=0.01))
    train, val, report = zdata.cluster_split(samples, val_fraction=0.25, seed=1)
    assert len(train) + len(val) == 41 and val
    assert report["cluster_overlap"] == 0 and report["exact_id_overlap"] == 0
    side = {s.image_id: s in val for s in samples}
    assert side["near"] == side["i0"]

    holdout = _gt(tmp_path, ["i3,,0,0,France"])
    with pytest.raises(ValueError, match="held-out"):
        zdata.assert_trainable(samples, holdout_gt=holdout)
    zdata.assert_trainable(samples, holdout_gt=holdout, allow_holdout=True)
    zdata.assert_trainable(samples[:2], holdout_gt=holdout)
    # A missing held-out file must not let every image through.
    with pytest.raises(ValueError, match="not found"):
        zdata.assert_trainable(samples, holdout_gt=tmp_path / "missing.csv")


# ---------------------------------------------------------------------------
# Env
# ---------------------------------------------------------------------------

class ScriptedPolicy:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def build_chat_inputs(self, messages, images):
        assert protocol.count_image_slots(messages) == len(images)
        self.seen.append((protocol.snapshot(messages), list(images)))
        return {"input_ids": np.zeros((1, 7 + len(images)))}

    def generate_ids(self, inputs, **kwargs):
        return [len(self.seen)]

    def decode(self, ids):
        return self.replies[ids[0] - 1]


def test_rollout_zoom_then_answer():
    policy = ScriptedPolicy([
        "<zoom>[0, 0, 0.33, 0.33]</zoom>", "<zoom>[0.6, 0.6, 0.62, 0.62]</zoom>",
        "<answer>France</answer>",
    ])
    traj = rollout(policy, _photo(), "France", image_id="x", max_zooms=2)
    assert traj.correct and traj.answer == "France" and not traj.truncated
    assert traj.n_zooms == 2
    # The tiny second box is expanded to the minimum crop side.
    assert traj.boxes[1][2] - traj.boxes[1][0] == pytest.approx(0.1)
    assert [t.n_images for t in traj.turns] == [1, 2, 3]
    assert _is_red(traj.crops[0])
    assert traj.turns[2].prompt_tokens == 10
    last_obs = traj.turns[2].messages[-1]["content"][1]["text"]
    assert "No zooms left" in last_obs
    assert json.loads(json.dumps(traj.to_dict()))["n_zooms"] == 2


def test_rollout_invalid_budget_and_truncation():
    policy = ScriptedPolicy(["blah", "<zoom>[0,0,.5,.5]</zoom>", "<zoom>[0,0,.5,.5]</zoom>"])
    traj = rollout(policy, _photo(), "France", max_zooms=2)
    assert traj.truncated and not traj.correct and traj.n_invalid == 1 and traj.n_zooms == 2

    policy = ScriptedPolicy(["<zoom>[0,0,.5,.5]</zoom>", "<zoom>[0,0,.5,.5]</zoom>"])
    traj = rollout(policy, _photo(), "France", max_zooms=1)
    assert traj.turns[1].action["reason"] == "zoom budget spent" and traj.truncated
    assert "No zooms left" in traj.turns[1].messages[-1]["content"][1]["text"]


# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------

def _fake_scorer():
    def score(images):
        informed = any(_is_red(img) for img in images[1:])
        return AnswerScore(
            logp_sum=0.0, logp_mean=-0.4 if informed else -1.0,
            n_answer_tokens=1, prompt_tokens=0, n_image_tokens=100 + 50 * (len(images) - 1),
        )
    return ContextScorer(score)


def test_marginal_gains_reward_and_cache():
    image = _photo()
    traj = Trajectory(image_id="x", gold="France", correct=True)
    traj.boxes = [(0, 0, 1 / 3, 1 / 3), (0, 0, 0.3, 0.3), (0.6, 0.6, 0.9, 0.9)]
    from infozoom.info_gain import crop_image

    traj.crops = [crop_image(image, b) for b in traj.boxes]
    scorer = _fake_scorer()
    gains, scores = marginal_gains(scorer, image, traj.crops, traj.boxes)
    assert gains == pytest.approx([0.6, 0.0, 0.0])   # second red crop is redundant
    config = RewardConfig(lambda_info=1.0, tau=0.5, lambda_cost=0.1, invalid_penalty=0.2)
    traj.n_invalid = 1
    reward = episode_reward(traj, image, scorer, config)
    assert reward["info"] == pytest.approx(0.5)               # clipped at tau
    assert reward["cost"] == pytest.approx(1.5)               # 150 extra / 100 base tokens
    assert reward["total"] == pytest.approx(1 + 0.5 - 0.15 - 0.2)
    calls = scorer.calls
    marginal_gains(scorer, image, traj.crops, traj.boxes)
    assert scorer.calls == calls                              # cached per box prefix

    direct = Trajectory(image_id="x", gold="France", correct=False, truncated=True)
    assert episode_reward(direct, image, scorer, config)["total"] == pytest.approx(-0.2)


# ---------------------------------------------------------------------------
# SFT data
# ---------------------------------------------------------------------------

def _ig_row(image_id, base_correct, top_correct, step_gains, valid=True):
    cands = [{"candidate_id": f"grid{k}", "source": "grid", "box": [0.1 * k, 0.0, 0.1 * k + 0.333, 0.333]}
             for k in range(3)]
    steps = [{"step": i + 1, "chosen": f"grid{i}", "chosen_delta_si": g} for i, g in enumerate(step_gains)]
    return {"image_id": image_id, "gold_answer": "France", "valid": valid, "candidates": cands,
            "steps": steps, "generation": {"base": {"correct": base_correct}, "top": {"correct": top_correct}}}


def test_plan_actions_rules():
    kinds = {
        "direct": _ig_row("a", True, True, [0.01, 0.0]),
        "zoom2": _ig_row("b", False, True, [0.4, 0.2, 0.01]),
        "zoom1": _ig_row("c", True, False, [0.3, 0.02]),
        "skip_uninformative": _ig_row("d", False, False, [0.01]),
        "skip_zoom_not_helpful": _ig_row("e", False, False, [0.3]),
        "invalid_row": _ig_row("f", True, True, [0.3], valid=False),
    }
    for expected, row in kinds.items():
        actions, kind = sft_data.plan_actions(row, gain_threshold=0.05, max_zooms=3)
        assert kind == expected
    actions, _ = sft_data.plan_actions(kinds["zoom2"], gain_threshold=0.05)
    assert [a[0] for a in actions] == ["zoom", "zoom", "answer"]
    assert actions[1][1] == (0.1, 0.0, 0.43, 0.33)
    actions, kind = sft_data.plan_actions(kinds["zoom2"], max_zooms=1)
    assert kind == "zoom1"

    # Rows from info-gain without --generate carry no evidence: refused.
    bare = _ig_row("c", False, True, [0.4])
    bare.pop("generation")
    assert sft_data.plan_actions(bare) == (None, "no_generation")
    with pytest.raises(ValueError, match="--generate"):
        sft_data.build_sft_rows([bare], {"c": "c.png"})


def test_build_and_export_sft_rows(tmp_path):
    path = tmp_path / "a.jpg"
    _photo().save(path)
    rows, counts = sft_data.build_sft_rows(
        [_ig_row("a", False, True, [0.4, 0.2]), _ig_row("zz", True, True, [0.0])],
        {"a": str(path)},
    )
    assert counts == {"zoom2": 1, "skip_no_image": 1} and len(rows) == 1
    exported = sft_data.export_messages(rows[0], tmp_path / "crops")
    text = "".join(m["content"] for m in exported["messages"])
    assert text.count("<image>") == len(exported["images"]) == 3
    assert [m["role"] for m in exported["messages"]] == ["user", "assistant", "user", "assistant", "user", "assistant"]
    assert all((tmp_path / "crops").joinpath(p.split("\\")[-1].split("/")[-1]).exists()
               for p in exported["images"][1:])
    turns = grpo.sft_turns(rows[0])
    assert [len(t["boxes"]) for t in turns] == [0, 1, 2]
    assert turns[-1]["text"] == "<answer>France</answer>"


# ---------------------------------------------------------------------------
# GRPO math
# ---------------------------------------------------------------------------

def test_group_advantages():
    adv = grpo.group_advantages([1, 0, 1, 0, 2, 2], [0, 0, 0, 0, 1, 1])
    assert adv[:4] == pytest.approx([1, -1, 1, -1], abs=1e-5)
    assert adv[4:] == pytest.approx([0, 0])
    raw = grpo.group_advantages([1, 0, 0, 0], [0] * 4, scale="none")
    assert raw == pytest.approx([0.75, -0.25, -0.25, -0.25])
    with pytest.raises(ValueError):
        grpo.group_advantages([1], [0], scale="bad")


def test_grpo_token_loss_clip_and_kl():
    logp = torch.log(torch.tensor([0.5, 0.5, 0.5]))
    old = torch.log(torch.tensor([0.5, 0.25, 0.8]))   # ratios 1, 2, 0.625
    out = grpo.grpo_token_loss(logp, old, 1.0, clip_low=0.2, clip_high=0.28)
    assert out["loss"].tolist() == pytest.approx([-1.0, -1.28, -0.625])
    out = grpo.grpo_token_loss(logp, old, -1.0, clip_low=0.2, clip_high=0.28)
    assert out["loss"].tolist() == pytest.approx([1.0, 2.0, 0.8])
    out = grpo.grpo_token_loss(logp, logp, 1.0, ref_logp=logp, beta=0.5)
    assert out["kl"].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert grpo.grpo_token_loss(logp, logp, 1.0, ref_logp=logp - 1, beta=1.0)["kl"][0] > 0


# ---------------------------------------------------------------------------
# Training loops with a tiny learnable policy
# ---------------------------------------------------------------------------

REPLIES = ["<answer>France</answer>", "<answer>Spain</answer>", "<zoom>[0.00, 0.00, 0.33, 0.33]</zoom>"]


class TinyPolicy:
    """A categorical over three replies, one distribution per image count."""

    def __init__(self, seed=0):
        self.logits = torch.nn.Parameter(torch.zeros(2, 3))
        self.generator = torch.Generator().manual_seed(seed)
        self.saved = []

    def build_chat_inputs(self, messages, images):
        return {"input_ids": np.zeros((1, 4)), "ctx": min(len(images) - 1, 1)}

    def generate_ids(self, inputs, max_new_tokens=8, temperature=1.0, top_p=1.0):
        probs = torch.softmax(self.logits[inputs["ctx"]].detach(), -1)
        if temperature <= 0:
            return [int(probs.argmax())]
        return [int(torch.multinomial(probs, 1, generator=self.generator))]

    def decode(self, ids):
        return REPLIES[ids[0]]

    def logprobs(self, inputs, ids, *, grad):
        values = torch.log_softmax(self.logits[inputs["ctx"]], -1)[list(ids)]
        return values if grad else values.detach()

    def assistant_target_ids(self, messages, text):
        return [REPLIES.index(text)]

    def reference(self):
        return contextlib.nullcontext()

    def trainable_parameters(self):
        return [self.logits]

    def train_mode(self):
        pass

    def eval_mode(self):
        pass

    def save(self, directory):
        self.saved.append(str(directory))


def _samples(tmp_path, n=4):
    out = []
    for k in range(n):
        path = tmp_path / f"s{k}.png"
        _photo().save(path)
        out.append(zdata.Sample(f"s{k}", str(path), "France", f"c{k}"))
    return out


def test_grpo_trainer_learns_rewarded_reply(tmp_path):
    policy = TinyPolicy()
    config = grpo.GRPOConfig(steps=40, images_per_step=2, group_size=6, max_zooms=1,
                             learning_rate=0.3, save_every=20, seed=0)
    trainer = grpo.GRPOTrainer(
        policy, _samples(tmp_path), config=config, reward=RewardConfig(lambda_cost=0.1),
        output_dir=tmp_path / "out", scorer_factory=lambda s: _fake_scorer(),
        optimizer=torch.optim.Adam([policy.logits], lr=0.3),
    )
    before = torch.softmax(policy.logits.detach(), -1).clone()
    history = trainer.train()
    after = torch.softmax(policy.logits.detach(), -1)
    # The wrong answer is suppressed in both contexts.
    assert after[0, 1] < before[0, 1] / 4
    assert after[1, 1] < before[1, 1] / 4
    assert history[-1]["accuracy"] > history[0]["accuracy"] or history[-1]["accuracy"] >= 0.9
    log = [json.loads(line) for line in (tmp_path / "out" / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 40 and {"reward_mean", "zoom_rate", "trained_tokens"} <= set(log[0])
    assert (tmp_path / "out" / "rollouts.jsonl").exists()
    assert policy.saved[-1].endswith("final") and any(p.endswith("checkpoint-20") for p in policy.saved)


def test_grpo_info_reward_prefers_informative_zoom(tmp_path):
    """With accuracy fixed, the Delta-SI term alone should favour zooming
    on the informative (red) region over answering at once."""
    policy = TinyPolicy(seed=3)
    with torch.no_grad():
        policy.logits[:, 1] = -20.0            # never the wrong answer
    config = grpo.GRPOConfig(steps=30, images_per_step=2, group_size=6, max_zooms=1, seed=1)
    trainer = grpo.GRPOTrainer(
        policy, _samples(tmp_path), config=config,
        reward=RewardConfig(lambda_info=1.0, lambda_cost=0.1),
        output_dir=tmp_path / "out", scorer_factory=lambda s: _fake_scorer(),
        optimizer=torch.optim.Adam([policy.logits], lr=0.3),
    )
    trainer.train()
    probs = torch.softmax(policy.logits.detach()[0], -1)
    assert probs[2] > 0.8

    # Ablation without the info reward: the zoom only costs tokens.
    policy = TinyPolicy(seed=3)
    with torch.no_grad():
        policy.logits[:, 1] = -20.0
    trainer = grpo.GRPOTrainer(
        policy, _samples(tmp_path), config=config,
        reward=RewardConfig(lambda_info=1.0, lambda_cost=0.1),
        output_dir=tmp_path / "out2", scorer_factory=None,
        optimizer=torch.optim.Adam([policy.logits], lr=0.3),
    )
    trainer.train()
    assert torch.softmax(policy.logits.detach()[0], -1)[2] < 0.2


def test_train_sft_and_evaluate(tmp_path):
    path = tmp_path / "a.png"
    _photo().save(path)
    row = {"image_id": "a", "image_path": str(path), "gold": "France", "max_zooms": 1,
           "actions": [{"type": "zoom", "box": [0.0, 0.0, 0.33, 0.33], "answer": ""},
                       {"type": "answer", "box": None, "answer": "France"}]}
    policy = TinyPolicy()
    history = grpo.train_sft(policy, [row] * 8, config=grpo.SFTConfig(
        epochs=5, learning_rate=0.5, grad_accum=2), output_dir=tmp_path / "sft")
    assert history[-1]["token_nll"] < history[0]["token_nll"]
    probs = torch.softmax(policy.logits.detach(), -1)
    assert probs[0, 2] > 0.8 and probs[1, 0] > 0.8

    summary = grpo.evaluate(policy, _samples(tmp_path, 3), max_zooms=1,
                            scorer_factory=lambda s: _fake_scorer(),
                            output_path=tmp_path / "episodes.jsonl")
    assert summary["accuracy"] == 1.0 and summary["zoom_rate"] == 1.0
    assert summary["effective_zoom_rate"] == 1.0
    assert len((tmp_path / "episodes.jsonl").read_text().splitlines()) == 3


# ---------------------------------------------------------------------------
# HF policy pieces that need no checkpoint
# ---------------------------------------------------------------------------

def test_default_lora_targets():
    from infozoom.policy import DEFAULT_LORA_TARGETS

    pattern = re.compile(DEFAULT_LORA_TARGETS)
    yes = [
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.out_proj",
        "language_model.model.layers.1.self_attn.o_proj",
    ]
    no = [
        "model.visual.blocks.0.attn.qkv",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
        "model.language_model.layers.2.ple.key_proj",
        "model.language_model.layers.0.mlp.experts",
        "model.language_model.layers.0.linear_attn.in_proj_b",
        "lm_head",
    ]
    assert all(pattern.fullmatch(name) for name in yes)
    assert not any(pattern.fullmatch(name) for name in no)


def test_apply_lora_and_reference_on_tiny_model(tmp_path):
    pytest.importorskip("peft")
    from infozoom.policy import HFPolicy

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

    class LM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer()])

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = LM()
            self.visual = torch.nn.Linear(4, 4)

        def forward(self, x):
            return self.language_model.layers[0].self_attn.q_proj(self.visual(x))

    class Adapter:
        key = "qwen3vl"

        def __init__(self):
            self.model = Model()

        def load_processor(self):
            return None

        def load_model(self):
            return self.model

    adapter = Adapter()
    policy = HFPolicy(adapter, gradient_checkpointing=False)
    trainable = policy.apply_lora(rank=2, alpha=4)
    assert trainable == 2 * 4 * 2
    x = torch.randn(3, 4)
    base = adapter.model(x).detach()
    for p in policy.trainable_parameters():
        torch.nn.init.normal_(p)
    assert not torch.allclose(adapter.model(x), base)
    with policy.reference():
        assert torch.allclose(adapter.model(x), base)
    policy.save(tmp_path / "lora")
    assert (tmp_path / "lora" / "adapter_config.json").exists()


def test_assistant_target_ids_suffix_and_fallback():
    from infozoom.policy import HFPolicy

    class Tok:
        eos_token_id = 99

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

    class Proc:
        def __init__(self, stable=True):
            self.stable = stable

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
            body = "".join(
                f"<{m['role']}>" + "".join(p.get("text", "") for p in m["content"]) + "|"
                for m in messages
            )
            if not self.stable:
                body = "#" + body
            return body + ("<assistant>" if add_generation_prompt else "") + "\n"

    class Adapter:
        key = "qwen3vl"
        tokenizer = Tok()

        def __init__(self, stable):
            self.processor = Proc(stable)

        def load_processor(self):
            return self.processor

    messages = [protocol.text_message("user", "hi")]

    class Proc2(Proc):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
            text = ""
            for m in messages:
                content = "".join(p.get("text", "") for p in m["content"])
                text += f"<{m['role']}>" + (content + "|" if m["role"] == "user" or content else "")
            return text + ("<assistant>" if add_generation_prompt else "")

    adapter = Adapter(True)
    adapter.processor = Proc2()
    ids = HFPolicy(adapter).assistant_target_ids(messages, "ok")
    assert "".join(map(chr, ids)) == "ok|"
    unstable = Adapter(False)
    ids = HFPolicy(unstable).assistant_target_ids(messages, "ok")
    assert ids == [ord("o"), ord("k"), 99]


# ---------------------------------------------------------------------------
# CLI without a model
# ---------------------------------------------------------------------------

def test_cli_split_build_sft_and_holdout_refusal(tmp_path):
    from infozoom.cli import main

    images = tmp_path / "images"
    images.mkdir()
    rows = []
    for k in range(12):
        _photo().save(images / f"i{k}.png")
        rows.append(f"i{k},,{k * 2.0},{k * 2.0},France")
    gt = _gt(tmp_path, rows)
    holdout = _gt(tmp_path, ["zz,,0,0,France"], name="holdout.csv")
    out = tmp_path / "split"
    assert main(["split", "--gt", str(gt), "--image-dir", str(images), "--holdout-gt", str(holdout),
                 "--val-fraction", "0.25", "--output-dir", str(out)]) == 0
    train_ids = zdata.read_ids(out / "train_ids.csv")
    val_ids = zdata.read_ids(out / "val_ids.csv")
    assert train_ids and val_ids and not train_ids & val_ids

    ig_path = tmp_path / "info_gain.jsonl"
    ig_path.write_text("\n".join(
        json.dumps(_ig_row(f"i{k}", False, True, [0.4, 0.0])) for k in range(12)
    ) + "\n", encoding="utf-8")
    sft_path = tmp_path / "sft.jsonl"
    assert main(["build-sft", "--gt", str(gt), "--image-dir", str(images), "--holdout-gt", str(holdout),
                 "--info-gain", str(ig_path), "--train-ids", str(out / "train_ids.csv"),
                 "--output", str(sft_path), "--export-dir", str(tmp_path / "export")]) == 0
    built = sft_data.read_jsonl(sft_path)
    assert {r["image_id"] for r in built} == train_ids
    assert (tmp_path / "export" / "sft_messages.jsonl").exists()

    # Training refuses images of the held-out set before any model is loaded.
    first_train = sorted(train_ids)[0]
    bad_holdout = _gt(tmp_path, [f"{first_train},,0,0,France"], name="bad_holdout.csv")
    assert main(["grpo", "--gt", str(gt), "--image-dir", str(images), "--holdout-gt", str(bad_holdout),
                 "--train-ids", str(out / "train_ids.csv"),
                 "--model", "qwen3vl", "--output", str(tmp_path / "g")]) == 2

    # Visual token merging is refused on an unvalidated architecture, and
    # router-eval refuses a router mode without a router, before any load.
    assert main(["grpo", "--gt", str(gt), "--image-dir", str(images), "--holdout-gt", str(holdout),
                 "--train-ids", str(out / "train_ids.csv"), "--merge-mode", "random",
                 "--model", "m", "--model-key", "qwen3vl", "--output", str(tmp_path / "g2")]) == 2
    assert main(["router-eval", "--gt", str(gt), "--image-dir", str(images),
                 "--ids", str(out / "val_ids.csv"), "--model", "m", "--model-key", "qwen4",
                 "--output", str(tmp_path / "re")]) == 2
    assert main(["router-eval", "--gt", str(gt), "--image-dir", str(images),
                 "--ids", str(out / "val_ids.csv"), "--model", "m", "--model-key", "qwen3vl", "--modes", "full", "random",
                 "--output", str(tmp_path / "re")]) == 2


def test_placeholder_tokens_are_suppressed_and_masked():
    from types import SimpleNamespace

    from infozoom.adapter import ModelAdapter

    vocab = 6
    table = torch.randn(32, vocab, generator=torch.Generator().manual_seed(1))

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(image_token_id=4, vocab_size=vocab)
            self.generate_kwargs = None

        def forward(self, input_ids, attention_mask=None, return_dict=True, use_cache=False, **kw):
            return SimpleNamespace(logits=table[: input_ids.shape[-1]][None])

        def generate(self, input_ids, **kwargs):
            self.generate_kwargs = kwargs
            return torch.cat([input_ids, torch.tensor([[1, 2]])], dim=-1)

    class Tok:
        pad_token_id = 0
        eos_token_id = 5

    adapter = ModelAdapter("qwen3vl")
    adapter.model, adapter.tokenizer, adapter.device = FakeModel(), Tok(), "cpu"
    assert adapter.multimodal_placeholder_ids() == [4]
    inputs = {"input_ids": torch.tensor([[1, 1, 1]])}
    assert adapter.generate_ids(inputs, max_new_tokens=2) == [1, 2]
    assert adapter.model.generate_kwargs["suppress_tokens"] == [4]
    # The audit keeps the checkpoint's generation defaults; the zoom policy
    # samples from the model's own distribution.
    assert "top_k" not in adapter.model.generate_kwargs
    adapter.generate_ids(inputs, max_new_tokens=2, temperature=1.0, unmodified=True)
    sampled = adapter.model.generate_kwargs
    assert sampled["top_k"] == 0 and sampled["repetition_penalty"] == 1.0 and sampled["do_sample"]
    adapter.generate_ids(inputs, max_new_tokens=2, unmodified=True)
    greedy = adapter.model.generate_kwargs
    assert greedy["repetition_penalty"] == 1.0 and "top_k" not in greedy

    got = adapter.sequence_logprobs(inputs, [2, 3])
    rows = table[2:4].clone()
    rows[:, 4] = float("-inf")
    expected = torch.log_softmax(rows, -1)[[0, 1], [2, 3]]
    assert got.tolist() == pytest.approx(expected.tolist(), rel=1e-5)
    with pytest.raises(ValueError, match="placeholder"):
        adapter.sequence_logprobs(inputs, [4])


def test_hf_policy_eval_mode_loads_base_model():
    """A base-model eval (no --lora) must load the weights before eval()."""
    from infozoom.policy import HFPolicy

    class _Adapter:
        model = None

        def load_processor(self):
            pass

        def load_model(self):
            self.model = torch.nn.Linear(2, 2)
            return self.model

    adapter = _Adapter()
    policy = HFPolicy(adapter, gradient_checkpointing=False)
    policy.eval_mode()
    assert adapter.model is not None and not adapter.model.training
