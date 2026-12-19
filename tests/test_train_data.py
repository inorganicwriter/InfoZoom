# -*- coding: utf-8 -*-
"""Tests for the non-geolocation training sets, mixing and splits."""

from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import pytest
from PIL import Image

from infozoom import cli, grpo, train_data
from infozoom import data as zdata
from infozoom.rewards import RewardConfig
from infozoom.tasks import as_task


def _viscot(root, name, items):
    path = root / f"{name}_cot_train.jsonl"
    path.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    return path


def _item(question, answer, image, dataset, *, box=(10, 10, 20, 20), split="train", size=(100, 50), **extra):
    item = {"question": question, "answer": answer, "image": image, "width": size[0], "height": size[1],
            "bboxs": [list(box)], "dataset": dataset, "split": split}
    item.update(extra)
    return item


@pytest.fixture
def viscot(tmp_path):
    meta = tmp_path / "metadata"
    meta.mkdir()
    cot = tmp_path / "cot"
    for folder, name, color in [("textvqa", "t1.jpg", (255, 0, 0)), ("textvqa", "t2.jpg", (0, 255, 0)),
                                ("docvqa", "d1.png", (0, 0, 255)), ("cub", "001.Bird/b1.jpg", (9, 9, 9))]:
        (cot / folder / name).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (100, 50), color).save(cot / folder / name)
    _viscot(meta, "textvqa", [
        _item("what brand?", "nokia", "t1.jpg", "textvqa"),
        _item("what plane?", "lape", "t1.jpg", "textvqa"),
        _item("what word?", "stop", "t2.jpg", "textvqa", box=(0, 0, 100, 50)),
        _item("val question", "x", "t2.jpg", "textvqa", split="val"),
        _item("gone", "x", "missing.jpg", "textvqa"),
    ])
    _viscot(meta, "textcap", [
        _item("Describe the image.", "a phone on a table next to a cup of coffee and a pen", "t1.jpg", "textcap"),
        _item("Name the text.", "nokia", "t1.jpg", "textcap"),
    ])
    _viscot(meta, "docvqa", [
        _item("who signed?", "P. Carter", "d1.png", "docvqa", possible_answers=["P. Carter", "p. carter"]),
    ])
    _viscot(meta, "cub", [_item("grey throat?", "Yes", "001.Bird/b1.jpg", "cub")])
    return SimpleNamespace(root=tmp_path, meta=meta, cot=cot)


def _convert(viscot, out_name="train.jsonl", *extra):
    output = viscot.root / "out" / out_name
    code = cli.main(["train-convert", "viscot", "--root", str(viscot.meta), "--image-dir", str(viscot.cot),
                     "--output", str(output), *extra])
    assert code == 0
    samples, _ = zdata.load_task_samples(output)
    return output, {s.image_id: s for s in samples}


def test_viscot_conversion_rows_and_filters(viscot, capsys):
    _, samples = _convert(viscot)
    summary = json.loads(capsys.readouterr().out)
    counts = summary["counts"]
    assert counts["other_split"] == 1 and counts["no_image"] == 1 and counts["long_answer"] == 1
    assert set(samples) == {"viscot_textvqa_0", "viscot_textvqa_1", "viscot_textvqa_2",
                            "viscot_textcap_1", "viscot_docvqa_0", "viscot_cub_0"}
    doc = samples["viscot_docvqa_0"]
    assert as_task(doc).answers == ("P. Carter", "p. carter") and not doc.eval_only
    assert doc.source == "viscot_docvqa" and doc.category == "docvqa"
    # TextCaps uses the TextVQA images; one image is one cluster.
    cap = samples["viscot_textcap_1"]
    assert cap.image_path == samples["viscot_textvqa_0"].image_path
    assert cap.cluster_id == samples["viscot_textvqa_1"].cluster_id == "viscot:textvqa/t1.jpg"
    assert samples["viscot_textvqa_0"].target_boxes == [[0.1, 0.2, 0.2, 0.4]]
    assert samples["viscot_cub_0"].image_path.endswith("b1.jpg")
    zdata.assert_trainable(list(samples.values()), holdout_gt=viscot.root / "none.csv")


def test_viscot_box_area_dataset_filter_and_cap(viscot):
    _, small = _convert(viscot, "small.jsonl", "--max-box-area", "0.5", "--datasets", "textvqa")
    assert set(small) == {"viscot_textvqa_0", "viscot_textvqa_1"}
    # The cap draws whole images: both questions of t1 or neither.
    _, capped = _convert(viscot, "capped.jsonl", "--datasets", "textvqa", "--per-dataset", "1")
    ids = set(capped)
    assert ids in ({"viscot_textvqa_0", "viscot_textvqa_1"}, {"viscot_textvqa_2"})


def test_viscot_excludes_benchmark_images(viscot, capsys):
    bench = viscot.root / "bench"
    bench.mkdir()
    # The same bytes under another name, as a benchmark image.
    (bench / "x.png").write_bytes((viscot.cot / "docvqa" / "d1.png").read_bytes())
    Image.new("RGB", (100, 50), (1, 2, 3)).save(bench / "other.png")
    rows = [{"image_id": "b1", "image_path": "x.png", "answer_type": "open", "question": "q", "gold": "a"},
            {"image_id": "b2", "image_path": "other.png", "answer_type": "open", "question": "q", "gold": "a"}]
    (bench / "bench.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    _, samples = _convert(viscot, "ex.jsonl", "--exclude", str(bench / "bench.jsonl"))
    assert "viscot_docvqa_0" not in samples and "viscot_textvqa_0" in samples
    assert json.loads(capsys.readouterr().out)["counts"]["benchmark_image"] == 1
    assert cli.main(["train-convert", "viscot", "--root", str(viscot.meta), "--image-dir", str(viscot.cot),
                     "--output", str(viscot.root / "x.jsonl"), "--exclude", str(viscot.root / "none.jsonl")]) == 2


def test_geo_conversion_mixes_with_viscot(viscot, tmp_path):
    images = tmp_path / "geo"
    images.mkdir()
    Image.new("RGB", (64, 64)).save(images / "g1.jpg")
    gt = tmp_path / "gt.csv"
    gt.write_text("image_id,country,latitude,longitude\ng1,France,48.85,2.35\n", encoding="utf-8")
    geo_out = tmp_path / "out" / "geo.jsonl"
    assert cli.main(["train-convert", "geo", "--root", str(gt), "--image-dir", str(images),
                     "--output", str(geo_out)]) == 0
    viscot_out, _ = _convert(viscot)
    samples, _ = zdata.load_task_samples([geo_out, viscot_out])
    geo = samples[0]
    assert geo.answer_type == "country" and geo.gold == "France" and geo.latitude == pytest.approx(48.85)
    assert zdata.sample_source(geo) == "geo"
    with pytest.raises(ValueError, match="duplicate"):
        zdata.load_task_samples([geo_out, geo_out])
    # Geolocation in the mix needs the held-out file again.
    with pytest.raises(ValueError, match="held-out GT"):
        zdata.assert_trainable(samples, holdout_gt=tmp_path / "none.csv")


def test_cluster_split_keeps_an_image_together(viscot):
    _, samples = _convert(viscot)
    items = list(samples.values())
    for seed in range(5):
        train, val, report = zdata.cluster_split(items, val_fraction=0.5, seed=seed)
        assert report["sample_cluster_overlap"] == 0
        assert len(train) + len(val) == len(items)
        assert sum(v["train"] + v["val"] for v in report["sources"].values()) == len(items)
        sides = {s.cluster_id: (s in train) for s in items}
        assert all((s in train) == sides[s.cluster_id] for s in items)


def _trainer(samples, weights, tmp_path, images_per_step=200):
    config = grpo.GRPOConfig(images_per_step=images_per_step, source_weights=weights, seed=1)
    return grpo.GRPOTrainer(None, samples, config=config, reward=RewardConfig(), output_dir=tmp_path / "run")


def test_source_weighted_batches(tmp_path):
    samples = ([SimpleNamespace(image_id=f"g{i}", source=None, answer_type="country") for i in range(50)]
               + [SimpleNamespace(image_id=f"v{i}", source="viscot_textvqa", answer_type="open") for i in range(3)])
    uniform = Counter(zdata.sample_source(s) for s in _trainer(samples, None, tmp_path)._next_batch())
    assert uniform["geo"] > uniform["viscot_textvqa"]
    batch = _trainer(samples, {"geo": 1, "viscot_textvqa": 1}, tmp_path)._next_batch()
    counts = Counter(zdata.sample_source(s) for s in batch)
    assert 70 < counts["viscot_textvqa"] < 130
    only = _trainer(samples, {"geo": 0, "viscot_textvqa": 1}, tmp_path, images_per_step=6)._next_batch()
    assert {s.image_id for s in only} == {"v0", "v1", "v2"}   # each image once per pass
    with pytest.raises(ValueError, match="missing"):
        _trainer(samples, {"geo": 1}, tmp_path)
    with pytest.raises(ValueError, match="unknown"):
        _trainer(samples, {"geo": 1, "viscot_textvqa": 1, "infovqa": 1}, tmp_path)


def test_source_weights_parsing():
    assert cli._source_weights(["geo=1", "viscot_docvqa=0.5"]) == {"geo": 1.0, "viscot_docvqa": 0.5}
    assert cli._source_weights(None) is None
    for bad in (["geo"], ["geo=x"], ["=1"], ["geo=-1"], ["geo=0"]):
        with pytest.raises(ValueError):
            cli._source_weights(bad)
    parsed = cli.build_parser().parse_args(
        ["grpo", "--samples", "a.jsonl", "b.jsonl", "--model", "m", "--train-ids", "t.csv", "--output", "o",
         "--source-weights", "geo=1", "viscot_textvqa=2"])
    assert parsed.samples == ["a.jsonl", "b.jsonl"] and parsed.source_weights == ["geo=1", "viscot_textvqa=2"]


def _textured(seed, size=(320, 240)):
    import numpy as np

    rng = np.random.default_rng(seed)
    small = (rng.random((12, 16, 3)) * 255).astype("uint8")
    return Image.fromarray(small).resize(size, Image.BICUBIC)


def test_near_duplicate_exclusion_catches_resized_copies(tmp_path):
    bench = tmp_path / "bench"
    bench.mkdir()
    _textured(1).save(bench / "b.png")
    (bench / "tasks.jsonl").write_text(json.dumps({"image_path": "b.png"}) + "\n", encoding="utf-8")
    train = tmp_path / "train"
    train.mkdir()
    _textured(1).save(train / "same.png")
    _textured(1).resize((160, 120)).save(train / "small.jpg", quality=70)
    _textured(2).save(train / "other.png")
    _textured(1).resize((320, 120)).save(train / "stretched.png")
    exact_only = train_data.ImageExclusion([bench / "tasks.jsonl"])
    near = train_data.ImageExclusion([bench / "tasks.jsonl"], near_duplicate=True)
    assert exact_only.match(train / "same.png") == "exact" and exact_only.match(train / "small.jpg") is None
    assert near.match(train / "same.png") == "exact" and near.match(train / "small.jpg") == "near"
    assert near.match(train / "other.png") is None
    # Same thumbnail hash but another aspect ratio: not a copy.
    assert near.match(train / "stretched.png") is None


def test_viscot_min_scale_keeps_large_images(viscot, capsys):
    # The fixture images are 100x50 pixels; the Qwen4 budget is 573,440 pixels.
    meta = viscot.meta
    big = viscot.cot / "textvqa" / "big.jpg"
    Image.new("RGB", (2000, 1500), (5, 5, 5)).save(big)
    _viscot(meta, "textvqa", [
        _item("what brand?", "nokia", "t1.jpg", "textvqa"),
        _item("tiny text?", "ok", "big.jpg", "textvqa", size=(2000, 1500), box=(0, 0, 50, 50)),
    ])
    _, samples = _convert(viscot, "scale.jsonl", "--datasets", "textvqa", "--min-scale", "4")
    counts = json.loads(capsys.readouterr().out)["counts"]
    assert set(samples) == {"viscot_textvqa_1"}
    assert counts["small_image"] == 1 and counts["scale_0-1"] == 1 and counts["scale_4-8"] == 1
