# -*- coding: utf-8 -*-
"""Tests for crop information gain (Delta-SI), its analysis and the probe."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from infozoom import info_gain as ig
from infozoom import info_gain_analysis as iga
from infozoom.adapter import ModelAdapter, answer_token_logprobs

GOLD = "France"


def _image():
    """90x90 grey image with a red top-left cell (the informative region)."""
    image = Image.new("RGB", (90, 90), (100, 100, 100))
    image.paste((255, 0, 0), (0, 0, 30, 30))
    return image


def _is_red(image) -> bool:
    return np.asarray(image, dtype=float)[..., 0].mean() > 200


class FakeAdapter:
    """Answer likelihood rises once any red crop is shown (set semantics)."""

    def __init__(self, drop_crops: bool = False):
        self.drop_crops = drop_crops
        self.calls = 0

    def build_inputs(self, images, prompt):
        images = list(images)
        assert all(hasattr(img, "size") for img in images)
        return {"input_ids": np.zeros((1, 10 + 4 * len(images)), dtype=np.int64), "images": images}

    def _informed(self, inputs):
        return any(_is_red(img) for img in inputs["images"][1:])

    def answer_logprobs(self, inputs, answer):
        self.calls += 1
        n = len(answer.split())
        if answer != GOLD:
            return np.full(n, -3.0)
        return np.full(n, -0.5 if self._informed(inputs) else -1.0)

    def image_token_indices(self, inputs):
        n_images = 1 if self.drop_crops else len(inputs["images"])
        return np.arange(4 * n_images)

    def generate(self, inputs, max_new_tokens=16, temperature=0.0):
        return "France." if self._informed(inputs) else "Spain"


def _clues():
    return [
        SimpleNamespace(clue_id="Clue 1", si=8, bbox=[0.0, 0.0, 0.3, 0.3]),
        SimpleNamespace(clue_id="Clue 2", si=3, bbox=[0.6, 0.6, 0.9, 0.9]),
        SimpleNamespace(clue_id="Clue 3", si=5, bbox=[0.0, 0.0, 1.0, 1.0]),
        SimpleNamespace(clue_id="Clue 4", si=5, bbox=None),
    ]


# ---------------------------------------------------------------------------
# Boxes and candidates
# ---------------------------------------------------------------------------

def test_normalize_and_expand_box():
    assert ig.normalize_box([0.5, 0.6, 0.1, 1.4]) == (0.1, 0.6, 0.5, 1.0)
    assert ig.normalize_box([0.2, 0.2, 0.2, 0.5]) is None
    assert ig.normalize_box(["a", 0, 1, 1]) is None
    tiny = ig.expand_box((0.95, 0.95, 0.97, 0.97), pad=0.1, min_side=0.2)
    assert tiny[2] == pytest.approx(1.0) and tiny[2] - tiny[0] == pytest.approx(0.2)
    assert tiny[0] >= 0.0


def test_grid_and_random_boxes():
    cells = ig.grid_boxes(3)
    assert len(cells) == 9 and cells[4] == pytest.approx((1 / 3, 1 / 3, 2 / 3, 2 / 3))
    rng = np.random.default_rng(0)
    for box in ig.random_matched_boxes((0.1, 0.2, 0.4, 0.6), 20, rng):
        assert box[2] - box[0] == pytest.approx(0.3) and box[3] - box[1] == pytest.approx(0.4)
        assert 0.0 <= box[0] and box[2] <= 1.0 and 0.0 <= box[1] and box[3] <= 1.0


def test_crop_uses_original_resolution():
    crop = ig.crop_image(Image.new("RGB", (1000, 500)), (0.1, 0.2, 0.3, 0.6))
    assert crop.size == (200, 200)


def test_build_candidates_skips_full_and_missing_boxes():
    cands = ig.build_candidates(_clues(), grid=2, random_per_clue=2, seed=1)
    sources = [c.source for c in cands]
    assert sources.count("clue") == 2
    assert sources.count("random") == 4
    assert sources.count("grid") == 4
    clue1 = next(c for c in cands if c.candidate_id == "clue1")
    for rand in (c for c in cands if c.matched_to == "clue1"):
        assert rand.box[2] - rand.box[0] == pytest.approx(clue1.box[2] - clue1.box[0])
    assert clue1.raw_box == (0.0, 0.0, 0.3, 0.3) and clue1.si == 8.0
    again = ig.build_candidates(_clues(), grid=2, random_per_clue=2, seed=1)
    assert [c.box for c in again] == [c.box for c in cands]


def test_country_matches():
    assert ig.country_matches("France.", "France")
    assert ig.country_matches("Answer: france", "France")
    assert ig.country_matches("USA", "United States")
    assert not ig.country_matches("Nigeria", "Niger")
    assert not ig.country_matches("", "France")
    assert ig.country_matches("the Netherlands", "Netherlands")
    # Listing, negating or naming a longer country is not the gold answer.
    assert not ig.country_matches("France, Germany, Italy or Belgium", "Belgium")
    assert not ig.country_matches("Not France", "France")
    assert not ig.country_matches("South Sudan", "Sudan")
    assert not ig.country_matches("Papua New Guinea", "Guinea")


# ---------------------------------------------------------------------------
# Per-image analysis with a fake adapter
# ---------------------------------------------------------------------------

def test_analyze_image_gain_marginal_generation_entropy():
    adapter = FakeAdapter()
    cands = ig.build_candidates(_clues(), grid=3, random_per_clue=1, pad=0.0, min_side=0.1, seed=0)
    result = ig.analyze_image(
        adapter, _image(), GOLD, cands, image_id="img", steps=2,
        generate=True, entropy_answers=["Spain", "Italy"], seed=0,
    )
    assert result.valid and not result.errors
    by_id = {c["candidate_id"]: c for c in result.candidates}
    assert by_id["clue1"]["delta_si"] == pytest.approx(0.5)
    assert by_id["clue2"]["delta_si"] == pytest.approx(0.0)
    assert by_id["grid0"]["delta_si"] == pytest.approx(0.5)
    assert result.base["n_image_tokens"] == 4
    assert by_id["clue1"]["score"]["n_image_tokens"] == 8

    # Greedy marginal step: once the red region is shown, a second red crop
    # adds nothing, and random boxes are never selected.
    first, second = result.steps
    assert first["chosen"] in {"clue1", "grid0"}
    assert not any(k.endswith("rand1") for k in first["gains"])
    assert second["context"] == [first["chosen"]]
    assert max(second["gains"].values()) == pytest.approx(0.0)

    gen = result.generation
    assert gen["base"]["correct"] is False
    assert gen["top"]["correct"] is True
    assert gen["self_reported"]["candidate_id"] == "clue1"
    assert gen["self_reported"]["correct"] is True
    assert gen["bottom"]["correct"] is False

    assert result.entropy["candidate_set_size"] == 3
    assert result.entropy["delta_h"] > 0


def test_analyze_image_flags_dropped_crops():
    cands = ig.build_candidates(_clues(), grid=0, random_per_clue=0)
    result = ig.analyze_image(FakeAdapter(drop_crops=True), _image(), GOLD, cands)
    assert not result.valid
    assert "added no image tokens" in result.errors[0]


# ---------------------------------------------------------------------------
# Adapter: teacher-forced answer log-probabilities
# ---------------------------------------------------------------------------

def test_answer_token_logprobs_matches_log_softmax():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(3, 7))
    ids = [2, 5, 0]
    expected = [
        logits[t, ids[t]] - np.log(np.exp(logits[t]).sum()) for t in range(3)
    ]
    assert answer_token_logprobs(logits, ids) == pytest.approx(expected)
    with pytest.raises(ValueError):
        answer_token_logprobs(logits, [1, 2])


@pytest.mark.parametrize("supports_keep", [True, False])
def test_adapter_answer_logprobs_slices_answer_positions(supports_keep):
    torch = pytest.importorskip("torch")
    vocab = 11
    table = torch.randn(64, vocab, generator=torch.Generator().manual_seed(0))

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.seen = None

        def forward(self, input_ids, attention_mask=None, mm_token_type_ids=None,
                    return_dict=True, use_cache=False, **kwargs):
            if "logits_to_keep" in kwargs and not supports_keep:
                raise TypeError("forward() got an unexpected keyword argument 'logits_to_keep'")
            self.seen = {"mask": attention_mask, "mm": mm_token_type_ids}
            # Logit row p depends on position and token so slicing errors show.
            logits = table[torch.arange(input_ids.shape[-1])] + input_ids[0, :, None].float()
            keep = kwargs.get("logits_to_keep")
            if keep:
                logits = logits[-keep:]
            return SimpleNamespace(logits=logits[None])

    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
            return {"input_ids": torch.tensor([[3, 4, 5]])}

    adapter = ModelAdapter("qwen3vl")
    adapter.model = FakeModel()
    adapter.tokenizer = FakeTokenizer()
    adapter.device = "cpu"
    prompt_ids = torch.tensor([[1, 2, 7, 8, 9]])
    inputs = {
        "input_ids": prompt_ids,
        "attention_mask": torch.ones_like(prompt_ids),
        "mm_token_type_ids": torch.tensor([[0, 1, 1, 0, 0]]),
    }
    got = adapter.answer_logprobs(inputs, "answer")
    full = torch.cat([prompt_ids, torch.tensor([[3, 4, 5]])], dim=-1)
    logits = (table[torch.arange(8)] + full[0, :, None].float()).numpy()
    expected = answer_token_logprobs(logits[4:7], [3, 4, 5])
    assert got == pytest.approx(expected, rel=1e-5)
    assert adapter.model.seen["mask"].shape[-1] == 8
    assert adapter.model.seen["mm"][0, -3:].tolist() == [0, 0, 0]


# ---------------------------------------------------------------------------
# CLI end to end with a fake adapter
# ---------------------------------------------------------------------------

def _write_fixture(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    clues = [
        {"clue_id": "Clue 1", "si": 8, "bbox": [0.0, 0.0, 0.3, 0.3]},
        {"clue_id": "Clue 2", "si": 3, "bbox": [0.6, 0.6, 0.9, 0.9]},
    ]
    results = []
    gt_lines = ["image_id,latitude,longitude,country"]
    for index in range(3):
        name = f"a{index}.jpg"
        _image().save(images / name)
        results.append({"image_id": f"a{index}", "clues": clues})
        gt_lines.append(f"a{index},{48 + index},{2 + index},France")
    pred = tmp_path / "clues.jsonl"
    pred.write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    gt = tmp_path / "gt.csv"
    gt.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
    return pred, gt, images


def _cli_args(pred, gt, images, output, **overrides):
    values = dict(
        clues=str(pred) if pred else None, gt=str(gt), image_dir=str(images), model="qwen3vl",
        model_key="qwen3vl", output=str(output), ids=None, limit=None,
        prompt_file=None, grid=2, random_per_clue=1, pad=0.0, min_side=0.1,
        steps=1, generate=True, max_new_tokens=8, entropy_candidates=0,
        seed=0, max_memory_gpu=None, manifest=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_info_gain_cli_writes_resumable_rows(tmp_path, monkeypatch):
    from infozoom import info_gain_cli as cli

    class CliAdapter(FakeAdapter):
        model_revision = "test"

        def __init__(self, key, model_path=None):
            super().__init__()
            self.key = key

    monkeypatch.setattr(cli, "ModelAdapter", CliAdapter)
    pred, gt, images = _write_fixture(tmp_path)
    output = tmp_path / "out"
    assert cli.cmd_info_gain(_cli_args(pred, gt, images, output, limit=2)) == 0
    rows = iga.load_rows(output / cli.RESULTS_FILE)
    assert [r["image_id"] for r in rows] == ["a0", "a1"]
    assert rows[0]["model_key"] == "qwen3vl" and rows[0]["cluster_id"]
    assert rows[0]["gold_answer"] == "France"

    # Resume: only the new image is computed.
    assert cli.cmd_info_gain(_cli_args(pred, gt, images, output)) == 0
    rows = iga.load_rows(output / cli.RESULTS_FILE)
    assert [r["image_id"] for r in rows] == ["a0", "a1", "a2"]

    ids_file = tmp_path / "ids.csv"
    ids_file.write_text("image_id,subset\na1,x\n", encoding="utf-8")
    assert cli.read_ids(str(ids_file)) == {"a1"}

    report = iga.analyze(rows)
    assert report["n_images"] == 3
    assert report["zoom_gain"]["accuracy"]["base"]["accuracy"] == 0.0
    assert report["zoom_gain"]["accuracy"]["top"]["accuracy"] == 1.0
    assert report["clue_vs_random"]["n_images"] == 3


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _row(image_id, cluster, clue_gains, rand_gains, sis, grid_gains=None, gen=None):
    cands = []
    for i, (gain, rand, si) in enumerate(zip(clue_gains, rand_gains, sis), start=1):
        cands.append({"candidate_id": f"clue{i}", "source": "clue", "delta_si": gain, "si": si,
                      "box": [0, 0, 0.5, 0.5]})
        cands.append({"candidate_id": f"clue{i}_rand1", "source": "random", "delta_si": rand,
                      "matched_to": f"clue{i}", "box": [0.5, 0.5, 1, 1]})
    for i, gain in enumerate(grid_gains or []):
        col, row = i % 2, i // 2
        cands.append({"candidate_id": f"grid{i}", "source": "grid", "delta_si": gain,
                      "box": [col / 2, row / 2, (col + 1) / 2, (row + 1) / 2]})
    return {"image_id": image_id, "cluster_id": cluster, "valid": True,
            "base": {"logp_mean": -1.0}, "candidates": cands, "generation": gen or {},
            "steps": [{"step": 1, "chosen_delta_si": max(clue_gains)}]}


def test_analysis_clue_vs_random_and_self_report():
    rows = [
        _row(f"i{k}", f"c{k}", [0.6, 0.3, 0.1], [0.05, 0.0, 0.02], [9, 5, 2])
        for k in range(6)
    ]
    report = iga.analyze(rows)
    cvr = report["clue_vs_random"]
    assert cvr["n_images"] == 6 and cvr["mean"] > 0.25 and cvr["p_value"] < 0.05
    sr = report["self_report"]
    assert sr["mean"] == pytest.approx(1.0) and sr["n_clusters"] == 6
    assert report["source_means"]["clue"]["n_crops"] == 18


def test_box_mass_and_attention_agreement(tmp_path):
    heatmap = np.zeros((4, 4))
    heatmap[:2, :2] = 1.0
    assert iga.box_mass(heatmap, (0, 0, 0.5, 0.5)) == pytest.approx(1.0)
    assert iga.box_mass(heatmap, (0.25, 0, 0.75, 0.5)) == pytest.approx(0.5)
    assert iga.box_mass(np.ones((3, 3)), (0, 0, 0.5, 0.5)) == pytest.approx(0.25)

    rows = []
    for k in range(4):
        np.savez_compressed(tmp_path / f"i{k}.npz", aggregated_heatmap=np.array(
            [[0.6, 0.2], [0.15, 0.05]], dtype=np.float32))
        rows.append(_row(f"i{k}", f"c{k}", [0.1], [0.0], [5], grid_gains=[0.9, 0.4, 0.3, 0.0]))
    rows.append(_row("missing", "c9", [0.1], [0.0], [5], grid_gains=[0.1, 0.2, 0.3, 0.4]))
    att = iga.attention_agreement(rows, tmp_path)
    assert att["n_images"] == 4 and att["mean"] == pytest.approx(1.0)
    assert att["n_without_artifact"] == 1


def test_rank_auc_and_zoom_gain_fix_prediction():
    assert iga.rank_auc([3, 2, 1], [True, False, False]) == pytest.approx(1.0)
    assert iga.rank_auc([1, 1], [True, False]) == pytest.approx(0.5)
    assert iga.rank_auc([1], [True]) is None

    def gen(base, top, rand):
        return {"base": {"correct": base}, "top": {"correct": top, "candidate_id": "clue1"},
                "bottom": {"correct": False}, "random": {"correct": rand}}

    rows = [
        _row("a", "c1", [0.9], [0.0], [5], gen=gen(False, True, False)),
        _row("b", "c2", [0.8], [0.0], [5], gen=gen(False, True, False)),
        _row("c", "c3", [0.1], [0.0], [5], gen=gen(False, False, False)),
        _row("d", "c4", [0.5], [0.0], [5], gen=gen(True, True, True)),
    ]
    zg = iga.zoom_gain(rows)
    assert zg["accuracy"]["top"]["accuracy"] == 0.75
    assert zg["comparisons"]["top_minus_random"]["mean"] == pytest.approx(0.5)
    assert zg["fix_prediction"] == {"n_base_wrong": 3, "n_fixed_by_top": 2, "auc_top_delta_si": 1.0}


def test_load_rows_excludes_invalid(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        json.dumps({"image_id": "a", "valid": True}) + "\n\n"
        + json.dumps({"image_id": "b", "valid": False}) + "\n",
        encoding="utf-8",
    )
    assert [r["image_id"] for r in iga.load_rows(path)] == ["a"]
    assert len(iga.load_rows(path, include_invalid=True)) == 2


# ---------------------------------------------------------------------------
# Architecture probe
# ---------------------------------------------------------------------------

def test_probe_summarize_config_hybrid_moe():
    from scripts.probe_model_architecture import summarize_config

    config = {
        "architectures": ["FakeHybridForConditionalGeneration"],
        "model_type": "fake_vl",
        "image_token_id": 99,
        "vision_config": {"model_type": "fake_vision"},
        "text_config": {
            "model_type": "fake_text",
            "num_hidden_layers": 8,
            "full_attention_interval": 4,
            "num_experts": 64,
            "num_experts_per_tok": 4,
            "linear_num_key_heads": 8,
        },
    }
    summary = summarize_config(config)
    assert summary["layer_types"]["counts"] == {"linear_attention": 6, "full_attention": 2}
    assert summary["layer_types"]["attention_layers"] == [3, 7]
    assert summary["layer_types"]["sparse_attention_layers"] == []
    assert summary["moe"] == {"num_experts": 64, "num_experts_per_tok": 4}
    assert summary["has_per_layer_embeddings_in_config"] is False
    assert "sparse_attention" not in summary

    # Gemma-3n style per-layer inputs.
    config["text_config"]["hidden_size_per_layer_input"] = 256
    config["text_config"]["layer_types"] = ["sliding_attention", "full_attention"]
    summary = summarize_config(config)
    assert summary["has_per_layer_embeddings_in_config"] is True
    assert summary["layer_types"]["attention_layers"] == [0, 1]


def test_probe_summarize_config_sparse_attention_and_ple_ids():
    from scripts.probe_model_architecture import summarize_config

    text = {
        "layer_types": ["linear_attention", "linear_attention", "indexed_attention"] * 2,
        "indexer_budget": 2048, "indexer_compress_ratio": 4,
        "ple_layer_ids": [], "ple_embed_dim": 2048,
    }
    summary = summarize_config({"text_config": text})
    layers = summary["layer_types"]
    assert layers["attention_layers"] == [2, 5]
    assert layers["sparse_attention_layers"] == [2, 5]
    assert layers["last_attention_layer_type"] == "indexed_attention"
    assert summary["sparse_attention"]["effectively_dense_below_tokens"] == 2052
    # PLE fields with no PLE layers configured: not reported as present.
    assert summary["has_per_layer_embeddings_in_config"] is False
    text["ple_layer_ids"] = [8, 16]
    assert summarize_config({"text_config": text})["has_per_layer_embeddings_in_config"] is True


def test_probe_summarize_modules_and_active_params():
    torch = pytest.importorskip("torch")
    from scripts.probe_model_architecture import active_parameter_estimate, summarize_modules

    class GatedDeltaNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4, bias=False)

    class SelfAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q = torch.nn.Linear(4, 4, bias=False)

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([GatedDeltaNet(), SelfAttention()])
    model.experts = torch.nn.ModuleList([torch.nn.Linear(4, 4, bias=False) for _ in range(4)])
    model.embed_tokens_per_layer = torch.nn.Embedding(10, 2)
    info = summarize_modules(model.named_modules(), model.named_parameters())
    assert info["parameters_total"] == 16 + 16 + 64 + 20
    assert info["parameters_experts"] == 64
    assert info["attention_module_types"] == {"SelfAttention": 1}
    assert info["linear_attention_module_types"] == {"GatedDeltaNet": 1}
    assert info["has_per_layer_embedding_modules"] is True
    assert active_parameter_estimate(info, {"num_experts": 4, "num_experts_per_tok": 1}) == 52 + 16


def test_probe_reports_ple_tables_separately():
    torch = pytest.importorskip("torch")
    from scripts.probe_model_architecture import active_parameter_estimate, summarize_modules

    model = torch.nn.Module()
    model.dense = torch.nn.Linear(4, 4, bias=False)
    model.experts = torch.nn.ModuleList([torch.nn.Linear(4, 4, bias=False) for _ in range(4)])
    model.ple_embedding = torch.nn.Module()
    model.ple_embedding.ngram_embedding = torch.nn.Embedding(100, 4)
    root = torch.nn.Module()
    root.ple = model
    info = summarize_modules(root.named_modules(), root.named_parameters())
    assert info["parameters_total"] == 16 + 64 + 400
    assert info["parameters_ple_tables"] == 400
    # Table rows are looked up, not computed with: 16 dense + a quarter of the experts.
    assert active_parameter_estimate(info, {"num_experts": 4, "num_experts_per_tok": 1}) == 16 + 16


def test_info_gain_cli_without_predictions_scores_grid_only(tmp_path, monkeypatch):
    from infozoom import info_gain_cli as cli

    class CliAdapter(FakeAdapter):
        model_revision = "test"

        def __init__(self, key, model_path=None):
            super().__init__()
            self.key = key

    monkeypatch.setattr(cli, "ModelAdapter", CliAdapter)
    _, gt, images = _write_fixture(tmp_path)
    output = tmp_path / "out"
    args = _cli_args(None, gt, images, output, model_key="qwen4", model="qwen4", grid=3)
    assert cli.cmd_info_gain(args) == 0
    rows = iga.load_rows(output / cli.RESULTS_FILE)
    assert [r["image_id"] for r in rows] == ["a0", "a1", "a2"]
    assert {c["source"] for c in rows[0]["candidates"]} == {"grid"}
    assert rows[0]["gold_answer"] == "France" and rows[0]["cluster_id"].startswith("geo_")
    report = iga.analyze(rows)
    assert report["clue_vs_random"]["n_images"] == 0
    assert report["zoom_gain"]["accuracy"]["top"]["accuracy"] == 1.0
    assert "self_reported" not in rows[0]["generation"]


def test_attention_boxes_cover_the_attention_peak():
    from infozoom.info_gain import attention_boxes, build_candidates

    prior = np.full((6, 6), 0.01)
    prior[4, 1] = prior[5, 0] = 1.0
    prior = prior / prior.sum()
    boxes = attention_boxes(prior.ravel(), 6, 6, sides=(1 / 3, 1 / 2))
    assert boxes[0] == (0.0, pytest.approx(0.6667, abs=1e-4), pytest.approx(0.3333, abs=1e-4), 1.0)
    assert boxes[1] == (0.0, 0.5, 0.5, 1.0)
    # Equal sides give one box only.
    assert len(attention_boxes(prior.ravel(), 6, 6, sides=(0.5, 0.5))) == 1
    candidates = build_candidates([], grid=0, random_per_clue=1, attention=boxes, seed=0)
    assert [c.source for c in candidates] == ["attention", "random", "attention", "random"]
    assert candidates[1].matched_to == "attn1" and candidates[0].raw_box == boxes[0]
