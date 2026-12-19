# -*- coding: utf-8 -*-
"""The vectorised QSA indexer gives the original masks (tiny random Qwen4)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from test_router import _tiny_qwen4

pytest.importorskip("transformers.models.qwen4_exp")

from infozoom import qsa_fast  # noqa: E402
from infozoom.adapter import ModelAdapter  # noqa: E402

PROMPT = ("In which country was the photo taken? Look at the signs, the road markings, the plants, "
          "the cars and the architecture, then answer with the country name only.")


@pytest.fixture
def tiny(tmp_path):
    qsa_fast.uninstall()
    root = _tiny_qwen4(tmp_path / "tiny")
    adapter = ModelAdapter("qwen4", model_path=root)
    adapter.exact_indexer = True
    adapter.load_processor()
    adapter.load_model()
    assert adapter.qsa_indexer == "original" and not qsa_fast.installed()
    yield adapter
    qsa_fast.uninstall()


def _inputs(adapter, seed=0):
    image = Image.fromarray((np.random.default_rng(seed).random((128, 160, 3)) * 255).astype("uint8"))
    return adapter._to_device(dict(adapter.build_inputs([image], PROMPT)), torch)


def _indexer_calls(adapter, inputs):
    """(indexer, hidden, rope, mask) of every sparse layer in one forward."""
    calls = []
    hooks = []
    for layer in adapter.model.model.language_model.layers:
        indexer = getattr(getattr(layer, "self_attn", None), "indexer", None)
        if indexer is not None:
            hooks.append(indexer.register_forward_pre_hook(
                lambda m, a: calls.append((m, a[0].detach(), tuple(t.detach() for t in a[1]), a[2].detach()))))
    with torch.no_grad():
        adapter.model(**inputs)
    for hook in hooks:
        hook.remove()
    return calls


def test_masks_equal_the_original(tiny, monkeypatch):
    original = qsa_fast._module().Qwen4ExpTextQSAIndexer.forward
    calls = _indexer_calls(tiny, _inputs(tiny))
    assert len(calls) == 2
    exact = []
    real = qsa_fast._query_blocks
    monkeypatch.setattr(qsa_fast, "_query_blocks", lambda *a: exact.append(1) or real(*a))
    with torch.no_grad():
        for indexer, hidden, rope, mask in calls:
            n_blocks = hidden.shape[1] // indexer.compress_ratio
            assert n_blocks > indexer.block_topk          # the selection is sparse
            float_mask = torch.where(mask, 0.0, torch.finfo(torch.float32).min) if mask.dtype == torch.bool \
                else mask
            bool_mask = mask if mask.dtype == torch.bool else mask == 0
            loops = []
            real_loop = qsa_fast._loop_mask
            monkeypatch.setattr(qsa_fast, "_loop_mask", lambda *a: loops.append(1) or real_loop(*a))
            for m in (bool_mask, float_mask):
                assert torch.equal(qsa_fast.indexer_forward(indexer, hidden, rope, m, None),
                                   original(indexer, hidden, rope, m, None))
            assert not loops                                # the batched path ran
            monkeypatch.setattr(qsa_fast, "_loop_mask", real_loop)
            # All-zero queries tie every block at score 0: the exact recomputation decides.
            exact.clear()
            zeros = torch.zeros_like(hidden)
            assert torch.equal(qsa_fast.indexer_forward(indexer, zeros, rope, bool_mask, None),
                               original(indexer, zeros, rope, bool_mask, None))
            assert exact
            # A padded key (not a causal prefix) takes the per-query loop.
            padded = bool_mask.clone()
            padded[..., 0] = False
            assert torch.equal(qsa_fast.indexer_forward(indexer, hidden, rope, padded, None),
                               original(indexer, hidden, rope, padded, None))


def test_model_outputs_equal_with_cache_and_generation(tiny):
    inputs = _inputs(tiny, seed=1)
    target = tiny.tokenizer("<answer>France</answer>", add_special_tokens=False)["input_ids"]
    lm = tiny.model.model.language_model
    ids = torch.randint(10, 250, (1, 90), device=tiny.device)

    def chunked():
        with torch.no_grad():
            first = lm(input_ids=ids[:, :50], use_cache=True)
            second = lm(input_ids=ids[:, 50:], past_key_values=first.past_key_values, use_cache=True)
        return second.last_hidden_state

    want_logp = tiny.sequence_logprobs(inputs, target).float()
    want_ids = tiny.generate_ids(inputs, max_new_tokens=6, unmodified=True)
    want_chunked = chunked()
    assert qsa_fast.install()
    try:
        assert torch.equal(tiny.sequence_logprobs(inputs, target).float(), want_logp)
        assert tiny.generate_ids(inputs, max_new_tokens=6, unmodified=True) == want_ids
        assert torch.equal(chunked(), want_chunked)
    finally:
        qsa_fast.uninstall()


def test_install_refuses_an_unchecked_source(monkeypatch):
    qsa_fast.uninstall()
    monkeypatch.setattr(qsa_fast, "CHECKED_SOURCE_SHA1", "0" * 40)
    assert not qsa_fast.install() and not qsa_fast.installed()
    assert qsa_fast.install(force=True)
    qsa_fast.uninstall()
    assert not qsa_fast.installed()


def test_adapter_uses_the_vectorised_indexer_by_default(tmp_path):
    qsa_fast.uninstall()
    adapter = ModelAdapter("qwen4", model_path=_tiny_qwen4(tmp_path / "tiny"))
    adapter.load_model()
    try:
        assert adapter.qsa_indexer == "vectorized" and qsa_fast.installed()
    finally:
        qsa_fast.uninstall()
