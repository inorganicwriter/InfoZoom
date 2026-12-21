# -*- coding: utf-8 -*-
"""Tests for step 3: token router, merging, inverse distillation and the gate."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from infozoom import gate, router
from infozoom.env import rollout

torch = pytest.importorskip("torch")


# ---------------------------------------------------------------------------
# Pseudo-labels
# ---------------------------------------------------------------------------

def test_region_targets_cover_and_mask():
    target, mask = router.region_targets(2, 2, [((0.0, 0.0, 0.5, 1.0), 0.5)])
    assert target.tolist() == [0.5, 0.0, 0.5, 0.0]
    assert mask.tolist() == [True, False, True, False]
    # Overlapping regions keep the larger weight; a cell covered by less
    # than half stays unlabelled.
    target, mask = router.region_targets(
        2, 2, [((0.0, 0.0, 1.0, 0.5), 0.2), ((0.0, 0.0, 0.5, 0.5), 0.9), ((0.8, 0.5, 1.0, 1.0), 1.0)],
    )
    assert target.tolist() == [0.9, 0.2, 0.0, 0.0]
    assert mask.tolist() == [True, True, False, False]


def test_regions_from_rows_clip_and_skip():
    ig_row = {"image_id": "a", "valid": True, "candidates": [
        {"box": [0, 0, 0.5, 0.5], "delta_si": 2.0},
        {"box": [0.5, 0.5, 1, 1], "delta_si": -0.3},
        {"box": [0, 0, 1, 1], "delta_si": None},
    ]}
    assert router.regions_from_info_gain(ig_row, tau=1.0) == [
        ((0.0, 0.0, 0.5, 0.5), 1.0), ((0.5, 0.5, 1.0, 1.0), 0.0),
    ]
    assert router.regions_from_info_gain({**ig_row, "valid": False}, tau=1.0) == []
    rollout_row = {"image_id": "a", "boxes": [[0, 0, 0.4, 0.4]], "reward": {"gains": [0.25]}}
    assert router.regions_from_rollout(rollout_row, tau=0.5) == [((0.0, 0.0, 0.4, 0.4), 0.5)]
    regions = router.collect_regions([ig_row], [rollout_row, {"image_id": "b", "boxes": []}], tau=1.0)
    assert set(regions) == {"a"} and len(regions["a"]) == 3
    with pytest.raises(ValueError):
        router.gain_weight(0.1, 0.0)


# ---------------------------------------------------------------------------
# Merge plan
# ---------------------------------------------------------------------------

def test_plan_merge_budget_and_order():
    scores = np.zeros(16)
    scores[5] = 1.0          # window (0, 0) holds tokens 0, 1, 4, 5
    scores[15] = 0.5         # window (1, 1) holds tokens 10, 11, 14, 15
    plan = router.plan_merge(scores, 4, 4, keep_ratio=0.5, window=2)
    assert plan.n_after <= 8
    assert sorted(plan.kept_tokens()) == [0, 1, 4, 5]
    assert plan.kept_windows == 1 and plan.merged_windows == 3
    assert [g[0] for g in plan.groups] == sorted(g[0] for g in plan.groups)
    assert sorted(i for g in plan.groups for i in g) == list(range(16))

    plan = router.plan_merge(scores, 4, 4, keep_ratio=0.7, window=2)
    assert sorted(plan.kept_tokens()) == [0, 1, 4, 5, 10, 11, 14, 15] and plan.n_after == 10

    assert router.plan_merge(scores, 4, 4, keep_ratio=1.0).n_after == 16
    # The floor is one token per window.
    assert router.plan_merge(scores, 4, 4, keep_ratio=0.01).n_after == 4
    # Edge windows on an odd grid are smaller; single-token windows stay as is.
    plan = router.plan_merge(np.zeros(25), 5, 5, keep_ratio=0.1, window=2)
    assert plan.n_after == 9 and sorted(i for g in plan.groups for i in g) == list(range(25))
    with pytest.raises(ValueError):
        router.plan_merge(np.zeros(3), 2, 2, keep_ratio=0.5)


def test_kept_mass_and_rank_auc():
    plan = router.plan_merge(np.array([1.0, 0, 0, 0] + [0] * 12), 4, 4, keep_ratio=0.5)
    target = np.zeros(16)
    target[[0, 15]] = 1.0
    assert router.kept_mass(plan, target) == 0.5
    assert router.kept_mass(plan, np.zeros(16)) is None
    assert router.rank_auc([3, 2, 1], [True, True, False]) == 1.0
    assert router.rank_auc([1, 2, 3], [True, True, False]) == 0.0
    assert router.rank_auc([1, 1], [True, False]) == 0.5
    assert router.rank_auc([1, 2], [True, True]) is None


def test_token_router_save_load(tmp_path):
    torch.manual_seed(0)
    net = router.TokenRouter(dim=8, hidden=4)
    feats = torch.randn(6, 8)
    path = tmp_path / "router.pt"
    net.save(path)
    loaded = router.TokenRouter.load(path)
    assert loaded.config == net.config
    assert torch.allclose(net.logits(feats, 2, 3), loaded.logits(feats, 2, 3))
    assert net.scores(feats, 2, 3).shape == (6,)


# ---------------------------------------------------------------------------
# Distillation on synthetic features
# ---------------------------------------------------------------------------

def test_train_router_learns_informative_tokens(tmp_path):
    from infozoom import distill

    rng = np.random.default_rng(0)
    rows = cols = 4
    feats, items = {}, []
    for k in range(24):
        f = rng.normal(size=(rows * cols, 8)).astype(np.float32)
        r0, c0 = rng.integers(0, 3, size=2)
        box = (c0 / cols, r0 / rows, (c0 + 2) / cols, (r0 + 2) / rows)
        target, _ = router.region_targets(rows, cols, [(box, 1.0)])
        f[:, 0] += 3.0 * target           # informative tokens carry a feature signal
        feats[f"s{k}"] = torch.from_numpy(f)
        # The labelling covers the whole photo: the box positive, the rest negative.
        items.append(distill.Item(_Sample(f"s{k}"), [((0.0, 0.0, 1.0, 1.0), 0.0), (box, 1.0)]))

    def features(sample):
        return feats[sample.image_id], rows, cols

    config = distill.RouterConfig(epochs=30, learning_rate=0.05, hidden=8, keep_ratios=(0.5,), seed=0)
    summary = distill.train_router(items[:18], items[18:], features, config, tmp_path / "router")
    val = summary["best"]["val"]
    assert val["token_auc"] > 0.85
    # One 2x2 window fits the 0.5 budget of a 4x4 grid; boxes may straddle windows.
    assert val["kept_mass"]["0.5"] > summary["random_baseline"]["kept_mass_random"]["0.5"] + 0.2
    assert (tmp_path / "router" / "router.pt").exists()
    assert len((tmp_path / "router" / "router_log.jsonl").read_text().splitlines()) == 30


class _Sample:
    def __init__(self, image_id, gold="France"):
        self.image_id = image_id
        self.gold = gold
        self.image_path = ""


def test_summarize_encoding_pairs_with_full():
    from infozoom import distill

    rows = []
    for image_id, full_lp, router_lp in (("a", -1.0, -1.5), ("b", -2.0, -2.0)):
        base = {"image_id": image_id, "gold": "France", "answer": "France", "correct": True,
                "image_tokens_full": 100, "prompt_tokens": 120, "latency_s": 1.0}
        rows.append({**base, "config": "full", "mode": "full", "keep_ratio": 1.0,
                     "logp_mean": full_lp, "image_tokens": 100})
        rows.append({**base, "config": "router@0.5", "mode": "router", "keep_ratio": 0.5,
                     "logp_mean": router_lp, "image_tokens": 50, "correct": image_id == "a"})
    out = {r["config"]: r for r in distill.summarize_encoding(rows)}
    assert out["full"]["delta_logp_vs_full"] == 0.0
    assert out["router@0.5"]["delta_logp_vs_full"] == pytest.approx(-0.25)
    assert out["router@0.5"]["image_token_share"] == 0.5 and out["router@0.5"]["accuracy"] == 0.5
    names = [c.name for c in distill.encoding_configs(["full", "router", "lowres"], [0.5])]
    assert names == ["full", "router@0.5", "lowres@0.5"]


# ---------------------------------------------------------------------------
# Uncertainty gate
# ---------------------------------------------------------------------------

class _CharTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i != 0)


class _Adapter:
    def __init__(self):
        self.tokenizer = _CharTokenizer()
        self.last_prompt_tokens = 0


class GatePolicy:
    """Answers ``gate_reply`` after the forced prefix; scripted episode replies."""

    def __init__(self, gate_reply, entropy, replies=()):
        self.adapter = _Adapter()
        self.gate_reply = gate_reply
        self.entropy = entropy
        self.replies = list(replies)
        self.forced = []

    def build_chat_inputs(self, messages, images):
        return {"input_ids": torch.zeros((1, 5), dtype=torch.long),
                "attention_mask": torch.ones((1, 5), dtype=torch.long)}

    def generate_ids(self, inputs, **kwargs):
        ids = inputs["input_ids"][0].tolist()
        self.adapter.last_prompt_tokens = len(ids)
        if ids[-len("<answer>"):] == [ord(c) for c in "<answer>"]:
            self.forced.append(inputs)
            return [ord(c) for c in self.gate_reply] + [0]
        return [1000 + len(self.forced) + len(self.replies)]

    def decode(self, ids):
        if ids and ids[0] >= 1000:
            return self.replies.pop(0)
        return self.adapter.tokenizer.decode(ids)

    def logprobs(self, inputs, ids, *, grad, return_entropy=False):
        values = torch.zeros(len(ids))
        entropies = torch.full((len(ids),), float(self.entropy))
        entropies[0] = self.entropy / 2
        return (values, entropies) if return_entropy else values


def test_answer_gate_entropy_and_pass():
    policy = GatePolicy("France</answer>", entropy=0.4)
    result = gate.score_gate(gate.answer_gate(policy, Image.new("RGB", (8, 8)), max_zooms=2), "France")
    assert result.answer == "France" and result.correct
    assert result.n_answer_tokens == len("France")
    assert result.entropy_max == pytest.approx(0.4) and result.entropy_mean < 0.4
    assert result.prompt_tokens == 5 + len("<answer>")
    forced = policy.forced[0]
    assert forced["attention_mask"].shape == forced["input_ids"].shape
    assert gate.passes(result, 0.5) and not gate.passes(result, 0.3) and not gate.passes(result, None)

    bad = gate.answer_gate(GatePolicy("???", entropy=0.1), Image.new("RGB", (8, 8)), max_zooms=2)
    assert bad.answer is None and bad.entropy_max is None and not gate.passes(bad, 10.0)


def test_rollout_gate_answers_directly_or_records():
    image = Image.new("RGB", (8, 8))
    gated = rollout(GatePolicy("Japan</answer>", entropy=0.2), image, "France",
                    max_zooms=1, gate_threshold=0.5)
    assert gated.answer == "Japan" and not gated.correct and gated.turns == []
    assert gated.gate["passed"] and gated.gate["correct"] is False

    recorded = rollout(GatePolicy("Japan</answer>", entropy=0.2, replies=["<answer>France</answer>"]),
                       image, "France", max_zooms=1, record_gate=True)
    assert recorded.correct and len(recorded.turns) == 1
    assert recorded.gate["passed"] is False and recorded.gate["entropy_max"] == pytest.approx(0.2)
    assert recorded.turns[0].prompt_tokens == 5


def test_gate_sweep():
    def rec(entropy, gate_correct, episode_correct):
        g = gate.GateResult("X", "", entropy, entropy, 1, 5, gate_correct).to_dict()
        return {"gate": g, "correct": episode_correct}

    records = [rec(0.1, True, True), rec(0.2, False, True), rec(1.0, True, False), rec(2.0, False, False)]
    sweep = {r["threshold"]: r for r in gate.gate_sweep(records, [0.05, 0.15, 0.5])}
    assert sweep[0.05]["pass_rate"] == 0 and sweep[0.05]["accuracy_if_gated"] == 0.5
    assert sweep[0.15]["accuracy_passed"] == 1.0 and sweep[0.15]["confident_wrong_rate"] == 0
    assert sweep[0.5]["pass_rate"] == 0.5 and sweep[0.5]["confident_wrong_rate"] == 0.25
    assert sweep[0.5]["accuracy_if_gated"] == 0.25


def test_evaluate_reports_gate_sweep_and_latency(tmp_path):
    from infozoom import data as zdata
    from infozoom import grpo

    path = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(path)
    samples = [zdata.Sample("a", str(path), "France", "c")]
    policy = GatePolicy("France</answer>", entropy=0.3, replies=["<answer>Spain</answer>"])
    summary = grpo.evaluate(policy, samples, max_zooms=1, record_gate=True,
                            gate_thresholds=(0.1, 0.5), output_path=tmp_path / "ep.jsonl")
    assert summary["accuracy"] == 0.0 and summary["latency_mean_s"] >= 0
    assert summary["gate"]["pass_rate"] == 0.0
    by = {r["threshold"]: r for r in summary["gate"]["sweep"]}
    assert by[0.1]["accuracy_if_gated"] == 0.0 and by[0.5]["accuracy_if_gated"] == 1.0
    episode = json.loads((tmp_path / "ep.jsonl").read_text().splitlines()[0])
    assert episode["gate"]["entropy_max"] == pytest.approx(0.3) and episode["latency_s"] >= 0

    # Recorded only: the totals are the zoom episode's (5 prompt, 1 decoded
    # token); the sweep adds the gate pass (13 prompt, 16 decoded tokens).
    assert summary["prompt_tokens_mean"] == 5 and summary["generated_tokens_mean"] == 1
    assert by[0.5]["prompt_tokens_if_gated_mean"] == 13
    assert by[0.1]["prompt_tokens_if_gated_mean"] == 18
    assert by[0.1]["generated_tokens_if_gated_mean"] == 17

    # Applied (and failed): the gate pass is part of the method's cost.
    policy = GatePolicy("France</answer>", entropy=0.3, replies=["<answer>Spain</answer>"])
    applied = grpo.evaluate(policy, samples, max_zooms=1, gate_threshold=0.1)
    assert applied["prompt_tokens_mean"] == 18 and applied["generated_tokens_mean"] == 17
    assert applied["zoom_prompt_tokens_mean"] == 5 and applied["gate"]["sweep"] is None


# ---------------------------------------------------------------------------
# Merged forward on a random tiny Qwen4 checkpoint
# ---------------------------------------------------------------------------

def _tiny_qwen4(root):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("transformers.models.qwen4_moe")
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import decoders, models, pre_tokenizers, trainers

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>",
                "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    tok = tokenizers.Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["<answer>France</answer> In which country was the photo taken?"] * 20,
                            trainers.BpeTrainer(vocab_size=300, special_tokens=specials,
                                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>",
                                                pad_token="<|endoftext|>")
    template = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{% for c in m.content %}"
                "{% if c.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
                "{% else %}{{ c.text }}{% endif %}{% endfor %}<|im_end|>\n{% endfor %}"
                "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    fast.chat_template = template
    image_processor = transformers.Qwen2VLImageProcessor(
        patch_size=16, merge_size=2, temporal_patch_size=2, min_pixels=32 * 32, max_pixels=128 * 128)
    video_processor = transformers.Qwen3VLVideoProcessor(patch_size=16, merge_size=2, temporal_patch_size=2)
    transformers.Qwen3VLProcessor(image_processor=image_processor, tokenizer=fast,
                                  video_processor=video_processor, chat_template=template).save_pretrained(root)
    ids = {t: fast.convert_tokens_to_ids(t) for t in specials}
    cfg = transformers.AutoConfig.for_model("qwen4_moe")
    cfg.image_token_id, cfg.video_token_id = ids["<|image_pad|>"], ids["<|video_pad|>"]
    cfg.vision_start_token_id, cfg.vision_end_token_id = ids["<|vision_start|>"], ids["<|vision_end|>"]
    text = cfg.text_config
    for key, value in dict(
        num_hidden_layers=4, hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
        vocab_size=len(fast), linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
        linear_value_head_dim=16, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16,
        indexer_budget=32, indexer_compress_ratio=4, ple_layer_ids=[3], ple_embed_dim=16,
        ngram_vocab_size_base=500, split_ngram_parts=4, heads_per_ngram=2, number_of_conv_states=3,
        eos_token_id=ids["<|im_end|>"], pad_token_id=ids["<|endoftext|>"],
    ).items():
        setattr(text, key, value)
    text.layer_types = ["linear_attention", "indexed_attention"] * 2
    if isinstance(getattr(text, "rope_parameters", None), dict) and "mrope_section" in text.rope_parameters:
        text.rope_parameters["mrope_section"] = [2, 3, 3]
    vision = cfg.vision_config
    for key, value in dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                           out_hidden_size=64, deepstack_visual_indexes=[0], num_position_embeddings=64).items():
        if hasattr(vision, key):
            setattr(vision, key, value)
    torch.manual_seed(0)
    model = transformers.AutoModelForImageTextToText.from_config(cfg)
    model.generation_config.eos_token_id = ids["<|im_end|>"]
    # Checkpoint defaults that unmodified generation must ignore.
    model.generation_config.repetition_penalty = 1.5
    model.generation_config.do_sample = True
    model.generation_config.top_k = 20
    model.save_pretrained(root)
    return root


def test_compressor_refuses_unvalidated_models():
    from infozoom.adapter import ModelAdapter
    from infozoom.compress import VisualCompressor

    with pytest.raises(ValueError, match="qwen4"):
        VisualCompressor(ModelAdapter("qwen3vl"), mode="random")


def test_merged_forward_matches_native_on_tiny_qwen4(tmp_path):
    from infozoom.adapter import ModelAdapter
    from infozoom.compress import VisualCompressor

    root = _tiny_qwen4(tmp_path / "tiny")
    adapter = ModelAdapter("qwen4", model_path=root)
    adapter.attn_implementation = "eager"
    image = Image.fromarray((np.random.default_rng(0).random((96, 128, 3)) * 255).astype("uint8"))
    inputs = adapter.build_inputs([image], "In which country was the photo taken?")
    target = adapter.tokenizer("<answer>France</answer>", add_special_tokens=False)["input_ids"]
    native = adapter.sequence_logprobs(inputs, target).float()
    native_ids = adapter.generate_ids(inputs, max_new_tokens=6, unmodified=True)

    net = router.TokenRouter(dim=64, hidden=8)
    adapter.visual_compressor = VisualCompressor(adapter, router=net, keep_ratio=1.0)
    assert torch.allclose(adapter.sequence_logprobs(inputs, target).float(), native, atol=1e-5)
    assert adapter.generate_ids(inputs, max_new_tokens=6) == native_ids

    adapter.visual_compressor = VisualCompressor(adapter, router=net, keep_ratio=0.5)
    merged, entropy = adapter.sequence_logprobs(inputs, target, return_entropy=True)
    stats = adapter.visual_compressor.last_stats
    assert stats["image_tokens_after"] < stats["image_tokens_before"]
    assert stats["prompt_tokens_after"] == stats["prompt_tokens_before"] - (
        stats["image_tokens_before"] - stats["image_tokens_after"])
    assert torch.isfinite(merged).all() and (entropy > 0).all()
    ids = adapter.generate_ids(inputs, max_new_tokens=6)
    assert adapter.last_prompt_tokens == stats["prompt_tokens_after"]
    # The KV-cached decode agrees with the uncached merged forward.
    logits = adapter.visual_compressor.target_logits(
        adapter._to_device(dict(inputs), torch), ids, grad=False).clone()
    logits[:, adapter.multimodal_placeholder_ids()] = float("-inf")
    assert logits.argmax(-1).tolist() == ids
    with adapter.visual_compressor.disabled():
        assert torch.allclose(adapter.sequence_logprobs(inputs, target).float(), native, atol=1e-5)


def test_feature_cache_is_float32_and_tied_to_the_model(tmp_path):
    from types import SimpleNamespace

    from infozoom import distill

    def adapter(path):
        return SimpleNamespace(key="qwen4", model_path=path, model_revision="",
                               spec={"image_token_budget": 560})

    cache = tmp_path / "cache"
    source = distill.FeatureSource(adapter("/m/a"), cache_dir=cache)
    feats = np.full((4, 3), 1e-4 + 1 / 3, dtype=np.float32)
    np.savez(cache / "img.npz", features=feats, rows=2, cols=2)
    got, rows, cols = source(SimpleNamespace(image_id="img"))
    assert got.dtype == torch.float32 and (rows, cols) == (2, 2)
    assert np.array_equal(got.numpy(), feats)
    # The same model reuses the cache; another model or budget is refused.
    distill.FeatureSource(adapter("/m/a"), cache_dir=cache)
    with pytest.raises(ValueError, match="feature cache"):
        distill.FeatureSource(adapter("/m/b"), cache_dir=cache)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    np.savez(legacy / "img.npz", features=feats.astype(np.float16), rows=2, cols=2)
    with pytest.raises(ValueError, match="no cache_meta.json"):
        distill.FeatureSource(adapter("/m/a"), cache_dir=legacy)


def test_fastv_and_visionzip_rankings_on_tiny_qwen4(tmp_path):
    import sys

    from infozoom.adapter import ModelAdapter
    from infozoom.compress import VisualCompressor

    root = _tiny_qwen4(tmp_path / "tiny")
    adapter = ModelAdapter("qwen4", model_path=root)
    image = Image.fromarray((np.random.default_rng(1).random((96, 128, 3)) * 255).astype("uint8"))
    inputs = adapter.build_inputs([image], "In which country was the photo taken?")
    target = adapter.tokenizer("<answer>France</answer>", add_special_tokens=False)["input_ids"]
    native = adapter.sequence_logprobs(inputs, target).float()
    config = adapter.model.model.language_model.config
    before = config._attn_implementation

    for mode in ("fastv", "visionzip"):
        adapter.visual_compressor = VisualCompressor(adapter, mode=mode, keep_ratio=1.0)
        assert torch.allclose(adapter.sequence_logprobs(inputs, target).float(), native, atol=1e-5)
        adapter.visual_compressor = VisualCompressor(adapter, mode=mode, keep_ratio=0.5)
        merged = adapter.sequence_logprobs(inputs, target)
        stats = adapter.visual_compressor.last_stats
        assert stats["image_tokens_after"] < stats["image_tokens_before"] and torch.isfinite(merged).all()
        assert len(adapter.generate_ids(inputs, max_new_tokens=3)) >= 1
        assert config._attn_implementation == before
    model = adapter.model.model
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())

    # FastV reads the first full-attention layer from index 2 (layer types: linear, sparse, ...).
    fastv = VisualCompressor(adapter, mode="fastv", keep_ratio=0.5)
    assert fastv.fastv_layer_index() == 3
    with pytest.raises(ValueError, match="not a full-attention layer"):
        VisualCompressor(adapter, mode="fastv", keep_ratio=0.5, fastv_layer=0).fastv_layer_index()
    prepared = adapter._to_device(dict(inputs), torch)
    fastv.prepare(prepared)
    rows, cols = fastv.grids(prepared)[0]
    assert fastv.last_stats["photo"]["n_before"] == rows * cols

    # The VisionZip scores replicate the last vision block's own attention.
    visual = model.visual
    attn = visual.blocks[-1].attn
    rotary = sys.modules[type(attn).__module__].apply_rotary_pos_emb_vision
    seen = {}
    pre = attn.register_forward_pre_hook(lambda m, a, k: seen.update(args=a, kwargs=k), with_kwargs=True)
    post = attn.register_forward_hook(lambda m, a, o: seen.update(out=o))
    zip_ = VisualCompressor(adapter, mode="visionzip", keep_ratio=0.5)
    zip_.prepare(prepared)
    pre.remove()
    post.remove()
    hidden, kwargs = seen["args"][0], seen["kwargs"]
    n = hidden.shape[0]
    with torch.no_grad():
        q, k, v = attn.qkv(hidden).reshape(n, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        q, k = rotary(q, k, *kwargs["position_embeddings"])
        weights = (torch.einsum("qhd,khd->hqk", q.float(), k.float()) * attn.scaling).softmax(-1)
        out = attn.proj(torch.einsum("hqk,khd->qhd", weights, v.float()).reshape(n, -1).to(v.dtype))
    # The model may run in bfloat16: compare at that precision.
    assert torch.allclose(out.float(), seen["out"].float(), atol=5e-2, rtol=5e-2)
    received = weights.sum(dim=(0, 1)) / (n * attn.num_heads)
    expected = received.view(-1, int(visual.spatial_merge_unit)).mean(1).cpu().numpy()
    assert np.allclose(zip_._vision_scores, expected, atol=1e-5)


def test_ple_offload_keeps_tables_on_cpu_on_tiny_qwen4(tmp_path):
    from infozoom.adapter import PLE_TABLE_SUFFIX, ModelAdapter
    from infozoom.policy import HFPolicy

    root = _tiny_qwen4(tmp_path / "tiny")
    image = Image.fromarray((np.random.default_rng(2).random((96, 128, 3)) * 255).astype("uint8"))
    prompt = "In which country was the photo taken?"
    native = ModelAdapter("qwen4", model_path=root)
    inputs = native.build_inputs([image], prompt)
    target = native.tokenizer("<answer>France</answer>", add_special_tokens=False)["input_ids"]
    expected = native.sequence_logprobs(inputs, target).float()
    expected_ids = native.generate_ids(inputs, max_new_tokens=5, unmodified=True)

    adapter = ModelAdapter("qwen4", model_path=root)
    adapter.ple_offload = True
    adapter.load_processor()
    got = adapter.sequence_logprobs(inputs, target).float()
    tables = [m for n, m in adapter.model.named_modules() if n.endswith(PLE_TABLE_SUFFIX)]
    assert tables and all(t.weight.device.type == "cpu" for t in tables)
    assert adapter.ple_offloaded_bytes == sum(t.weight.numel() * t.weight.element_size() for t in tables)
    assert any(p.device.type == "cuda" for p in adapter.model.parameters()) or not torch.cuda.is_available()
    assert torch.allclose(got.cpu(), expected.cpu(), atol=1e-4)
    assert adapter.generate_ids(inputs, max_new_tokens=5, unmodified=True) == expected_ids

    # LoRA training on top: gradients reach the adapters, the tables stay put.
    policy = HFPolicy(adapter, attn_implementation="eager")
    policy.apply_lora(rank=2, alpha=4)
    policy.logprobs(inputs, target, grad=True).sum().backward()
    assert any(p.grad is not None for p in policy.trainable_parameters())
    assert all(t.weight.device.type == "cpu" for t in tables)

    with pytest.raises(ValueError, match="Qwen4"):
        other = ModelAdapter("qwen3vl", model_path=root)
        other.ple_offload = True
        other.load_model()


def test_qsa_prior_replicates_the_indexer_on_tiny_qwen4(tmp_path):
    from infozoom.adapter import ModelAdapter
    from infozoom.compress import VisualCompressor, qsa_block_scores

    root = _tiny_qwen4(tmp_path / "tiny")
    adapter = ModelAdapter("qwen4", model_path=root)
    image = Image.fromarray((np.random.default_rng(3).random((96, 128, 3)) * 255).astype("uint8"))
    inputs = adapter.build_inputs([image], "In which country was the photo taken? Look closely at the signs.")
    target = adapter.tokenizer("<answer>France</answer>", add_special_tokens=False)["input_ids"]
    native = adapter.sequence_logprobs(inputs, target).float()

    # The block scores give the indexer's own top-k blocks for every query.
    indexer = adapter.model.model.language_model.layers[1].self_attn.indexer
    seen = {}
    pre = indexer.register_forward_pre_hook(
        lambda m, a, k: seen.update(hidden=k["hidden_states"], rope=k["position_embeddings"]),
        with_kwargs=True)
    post = indexer.register_forward_hook(lambda m, a, o: seen.update(indices=o))
    with torch.no_grad():
        adapter.model(**adapter._to_device(dict(inputs), torch))
    pre.remove()
    post.remove()
    with torch.no_grad():
        scores = qsa_block_scores(indexer, seen["hidden"], seen["rope"])
    # Selected key positions per query, padded with -1.
    selected = [set(row) for row in seen["indices"][0].tolist()]
    ratio = int(indexer.compress_ratio)
    top = int(indexer.token_budget) // ratio
    n_blocks = scores.shape[1]
    assert n_blocks > top
    checked = 0
    for query in range(scores.shape[0]):
        visible = int(torch.isfinite(scores[query]).sum())
        if visible <= top:
            continue
        ours = set(scores[query].topk(top).indices.tolist())
        theirs = {b for b in range(visible) if b * ratio in selected[query]}
        assert ours == theirs, query
        checked += 1
    assert checked > 5

    for prior_weight in (0.0, 1.0):
        mode = "router" if prior_weight else "qsa"
        net = router.TokenRouter(dim=64, hidden=8)
        full = VisualCompressor(adapter, router=net, mode=mode, keep_ratio=1.0, prior_weight=prior_weight)
        adapter.visual_compressor = full
        assert torch.allclose(adapter.sequence_logprobs(inputs, target).float(), native, atol=1e-5)
        adapter.visual_compressor = VisualCompressor(adapter, router=net, mode=mode, keep_ratio=0.5,
                                                     prior_weight=prior_weight)
        assert torch.isfinite(adapter.sequence_logprobs(inputs, target)).all()
        assert adapter.visual_compressor.last_stats["image_tokens_after"] < \
            adapter.visual_compressor.last_stats["image_tokens_before"]
    compressor = adapter.visual_compressor
    assert compressor.qsa_layer_index() == 1
    prepared = adapter._to_device(dict(inputs), torch)
    with pytest.raises(ValueError, match="not a sparse-attention layer"):
        VisualCompressor(adapter, mode="qsa", qsa_layer=0).qsa_layer_index()
    with pytest.raises(ValueError, match="prior_weight"):
        VisualCompressor(adapter, mode="random", prior_weight=1.0)
    rows, cols = compressor.grids(prepared)[0]
    assert compressor.last_stats["photo"]["n_before"] == rows * cols


def test_attention_boxes_on_tiny_qwen4(tmp_path):
    from infozoom.adapter import ModelAdapter
    from infozoom.compress import VisualCompressor
    from infozoom.info_gain_cli import _attention_boxes

    root = _tiny_qwen4(tmp_path / "tiny")
    adapter = ModelAdapter("qwen4", model_path=root)
    image = Image.fromarray((np.random.default_rng(4).random((128, 128, 3)) * 255).astype("uint8"))
    prompt = "In which country was the photo taken?"
    ranker = VisualCompressor(adapter, mode="qsa", keep_ratio=1.0)
    boxes = _attention_boxes(adapter, ranker, image, prompt, (1 / 3, 1 / 2))
    assert 1 <= len(boxes) <= 2
    assert all(0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1 for b in boxes)
    inputs = adapter._to_device(dict(adapter.build_inputs([image], prompt)), torch)
    prior, rows, cols = ranker.attention_map(inputs)
    assert prior.shape == (rows * cols,) and prior.sum() == pytest.approx(1.0) and (prior >= 0).all()
