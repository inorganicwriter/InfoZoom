# -*- coding: utf-8 -*-
"""Qwen4 processor loading and M-RoPE inputs (no model needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from infozoom.adapter import MODEL_SPECS, ModelAdapter

IMAGE_ID = 390


def test_only_the_qwen4_processor_runs_checkpoint_code(monkeypatch):
    transformers = pytest.importorskip("transformers")
    seen = {}

    def _load(target, **kwargs):
        seen[str(target)] = kwargs
        return SimpleNamespace(tokenizer="tok")

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", _load)
    for key in ("qwen4", "qwen38"):
        ModelAdapter(key, model_path=f"ckpt-{key}").load_processor()
    assert seen["ckpt-qwen4"] == {"trust_remote_code": True}
    assert seen["ckpt-qwen38"] == {}
    assert MODEL_SPECS["qwen4"]["trust_remote_code"] is False   # model class: transformers


def test_missing_mm_token_types_are_added():
    grid = np.array([[1, 4, 4]])
    ids = np.array([[5, IMAGE_ID, IMAGE_ID, 7]])

    def adapter(**attributes):
        out = ModelAdapter("qwen4", model_path="x")
        out.processor = SimpleNamespace(**attributes)
        out.tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: IMAGE_ID)
        return out

    for attributes in ({"image_token_id": IMAGE_ID}, {}):
        out = adapter(**attributes)._with_mm_token_types({"input_ids": ids, "image_grid_thw": grid})
        assert out["mm_token_type_ids"].tolist() == [[0, 1, 1, 0]]
    # The processor's own value and text-only prompts are left alone.
    own = {"input_ids": ids, "image_grid_thw": grid, "mm_token_type_ids": np.array([[9]])}
    assert adapter()._with_mm_token_types(own)["mm_token_type_ids"].tolist() == [[9]]
    assert "mm_token_type_ids" not in adapter()._with_mm_token_types({"input_ids": ids})
    with pytest.raises(ValueError, match="no image token"):
        adapter()._with_mm_token_types({"input_ids": np.array([[1, 2]]), "image_grid_thw": grid})
