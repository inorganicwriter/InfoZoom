# -*- coding: utf-8 -*-
"""Router-guided visual token merging inside a Qwen-VL-style forward pass.

The model's own multimodal forward embeds the prompt, runs the vision tower
and scatters the image features into the placeholder positions.
``VisualCompressor`` performs the same steps and then, for the full photo
(the first image), merges low-score token windows before the language model
runs:

* every kept token keeps its original 3-D M-RoPE position;
* a merged window becomes one token (mean of its features) at the position of
  its top-left token;
* per-layer-embedding (PLE) ids follow the kept tokens;
* the plain (text) position row is ``0..L'-1``, so the causal mask is built on
  the shortened sequence.

Windows are ranked by one of four scores (``mode``):

* ``router``: the distilled information-density router (the method);
* ``random``: random scores (control);
* ``fastv``: FastV-style (Chen et al., 2024) prompt-aware attention.  The
  full sequence runs up to the ``fastv_layer``-th decoder layer, which must
  be a full-attention layer, with eager attention; a photo token's score is
  the attention it receives from the tokens after the photo (the question),
  averaged over heads.  FastV prunes inside the language model after that
  layer; here the ranking decides which windows stay at full detail before
  it, so all variants share one merged forward.
* ``qsa``: Qwen4's own sparse-attention prior.  The QSA indexer of a
  sparse-attention layer (``qsa_layer``; default: the first) scores blocks
  of ``indexer_compress_ratio`` keys for every query and attends only to the
  top-scoring blocks.  A photo token's prior is the indexer score of its
  block, normalised per query and averaged over the question tokens.  The
  ranking pass stops at that layer, before the indexer's per-query loop.
  With ``mode="router"`` and ``prior_weight > 0`` the router's logit is
  shifted by ``prior_weight * log(n * prior)``: the learned density is
  combined with where the model's sparse attention would read.
* ``visionzip``: VisionZip-style (Yang et al., 2025) dominant tokens.  A
  token's score is the attention it receives in the last vision-encoder
  layer, averaged over heads and queries of the photo (Qwen's encoder has no
  [CLS] token).  VisionZip merges the remaining tokens by key similarity;
  here they are merged by window, like every other mode.

The weights are untouched: with ``keep_ratio = 1`` the logits equal those of
the unmodified forward pass.  Generation runs a KV-cached decode loop on the
shortened sequence.

Supported: Qwen4 (``qwen4_exp``) only, the architecture on which this path
was checked against the model's own forward.  It bypasses that forward, so on
another model anything else the forward does (DeepStack injection into later
layers, other position handling) would be skipped silently.
"""

from __future__ import annotations

import contextlib
import math
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np

from infozoom.router import MergePlan, TokenRouter, plan_merge

MODES = ("router", "random", "fastv", "visionzip", "qsa")

# Model keys / HF model types on which the merged forward equals the native
# one at keep_ratio 1 (tests/test_router.py).
SUPPORTED_MODEL_KEYS = ("qwen4",)
SUPPORTED_MODEL_TYPES = ("qwen4_exp",)


def check_supported(model_key: Optional[str]) -> None:
    """Refuse visual token merging on an unvalidated architecture."""
    if model_key not in SUPPORTED_MODEL_KEYS:
        raise ValueError(
            f"visual token merging supports {', '.join(SUPPORTED_MODEL_KEYS)} only "
            f"(model key {model_key!r})"
        )


@dataclass
class Prepared:
    """Shortened language-model input for one prompt."""
    inputs_embeds: Any        # (1, L', d)
    position_ids: Any         # (3, 1, L') M-RoPE rows
    ple_input_ids: Any        # (1, L')
    next_position: int        # first M-RoPE position after the prompt
    stats: Dict[str, Any] = field(default_factory=dict)


class VisualCompressor:
    """Merges the photo's visual tokens before the language model.

    ``mode="router"`` ranks windows by the router's scores; ``"random"`` by
    random scores (seeded by the image features, so a context compresses the
    same way every time it is replayed).
    """

    def __init__(
        self,
        adapter: Any,
        *,
        router: Optional[TokenRouter] = None,
        keep_ratio: float = 0.5,
        window: int = 2,
        mode: str = "router",
        seed: int = 0,
        fastv_layer: Optional[int] = None,
        qsa_layer: Optional[int] = None,
        prior_weight: float = 0.0,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "router" and router is None:
            raise ValueError("mode 'router' needs a router")
        if not 0.0 < float(keep_ratio) <= 1.0:
            raise ValueError("keep_ratio must be in (0, 1]")
        check_supported(getattr(adapter, "key", None))
        self.adapter = adapter
        self.router = router
        self.keep_ratio = float(keep_ratio)
        self.window = int(window)
        self.mode = mode
        self.seed = int(seed)
        self.fastv_layer = fastv_layer
        self.qsa_layer = qsa_layer
        self.prior_weight = float(prior_weight)
        if self.prior_weight and mode != "router":
            raise ValueError("prior_weight applies to mode 'router'")
        self.active = True
        self.last_stats: Dict[str, Any] = {}

    def config(self) -> Dict[str, Any]:
        return {"keep_ratio": self.keep_ratio, "window": self.window, "mode": self.mode,
                "seed": self.seed, "fastv_layer": self.fastv_layer,
                "qsa_layer": self.qsa_layer, "prior_weight": self.prior_weight,
                "router": None if self.router is None else self.router.config}

    @contextlib.contextmanager
    def disabled(self) -> Iterator[None]:
        """Full encoding inside the block (the Delta-SI scorer uses it)."""
        previous, self.active = self.active, False
        try:
            yield
        finally:
            self.active = previous

    # -- model parts ---------------------------------------------------------
    def _parts(self):
        model = self.adapter.model
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        core = getattr(base, "model", None)
        needed = ("get_image_features", "compute_3d_position_ids", "language_model")
        model_type = getattr(getattr(base, "config", None), "model_type", None)
        if model_type not in SUPPORTED_MODEL_TYPES:
            raise ValueError(f"visual token merging is not validated for model type {model_type!r}")
        if core is None or not all(hasattr(core, name) for name in needed) or not hasattr(base, "lm_head"):
            raise NotImplementedError(
                f"visual token merging is not supported for {type(base).__name__}"
            )
        return base, core

    def image_token_id(self) -> int:
        base, _ = self._parts()
        value = getattr(base.config, "image_token_id", None)
        if value is None:
            raise NotImplementedError("model config has no image_token_id")
        return int(value)

    def grids(self, inputs: Dict[str, Any]) -> List[List[int]]:
        """``[rows, cols]`` of merged tokens for every image, in order."""
        grid = inputs.get("image_grid_thw")
        host = {"image_grid_thw": grid.detach().cpu() if hasattr(grid, "detach") else grid}
        return [list(map(int, g)) for g in self.adapter.patch_grid(host)]

    def image_features(self, inputs: Dict[str, Any]) -> Any:
        """Merged visual features of every image, concatenated: ``(n, d)``."""
        import torch

        _, core = self._parts()
        out = core.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"], return_dict=True)
        if getattr(out, "deepstack_features", None):
            raise NotImplementedError("DeepStack visual features cannot be merged")
        pooled = out.pooler_output
        if isinstance(pooled, (list, tuple)):
            pooled = torch.cat(list(pooled), dim=0)
        return pooled

    def photo_features(self, inputs: Dict[str, Any]) -> tuple:
        """Features of the first image and its ``(rows, cols)`` grid."""
        rows, cols = self.grids(inputs)[0]
        feats = self.image_features(inputs)
        return feats[: rows * cols], rows, cols

    # -- planning ------------------------------------------------------------
    def _scores(self, feats: Any, rows: int, cols: int) -> np.ndarray:
        if self.mode == "router":
            return self.router.scores(feats, rows, cols)
        sample = feats[: min(16, feats.shape[0])].float().detach().cpu().numpy()
        digest = zlib.crc32(np.round(sample, 3).tobytes())
        return np.random.default_rng([self.seed, digest]).random(rows * cols)

    def plan(self, feats: Any, rows: int, cols: int) -> MergePlan:
        scores = self._scores(feats, rows, cols)
        return plan_merge(scores, rows, cols, keep_ratio=self.keep_ratio, window=self.window)

    # -- forward -------------------------------------------------------------
    def _embed(self, inputs: Dict[str, Any]) -> tuple:
        """Embeddings with image features scattered in, and 3-D positions."""
        import torch

        _, core = self._parts()
        ids = inputs["input_ids"]
        if ids.shape[0] != 1:
            raise ValueError("visual token merging supports batch size 1")
        embeds = core.get_input_embeddings()(ids)
        image_id = self.image_token_id()
        is_image = (ids[0] == image_id)
        positions = torch.nonzero(is_image, as_tuple=False).flatten()
        grids = self.grids(inputs)
        counts = [r * c for r, c in grids]
        if self.mode == "visionzip":
            with self._capture_vision_attention():
                feats = self.image_features(inputs)
            feats = feats.to(embeds.device, embeds.dtype)
        else:
            feats = self.image_features(inputs).to(embeds.device, embeds.dtype)
        if int(positions.numel()) != sum(counts) or int(feats.shape[0]) != sum(counts):
            raise ValueError(
                f"{positions.numel()} image placeholders, {feats.shape[0]} features, grids {grids}"
            )
        embeds = embeds.clone()
        embeds[0, positions] = feats
        pos = core.compute_3d_position_ids(
            input_ids=ids, inputs_embeds=embeds, image_grid_thw=inputs.get("image_grid_thw"),
            attention_mask=inputs.get("attention_mask"), past_key_values=None,
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
        )
        if pos is None:
            raise NotImplementedError("model did not return 3-D position ids")
        if pos.shape[0] == 4:
            pos = pos[1:]
        return ids, embeds, pos, positions, grids, counts, feats

    def attention_map(self, inputs: Dict[str, Any]) -> tuple:
        """The photo's sparse-attention prior on the full encoding: ``(prior, rows, cols)``.

        ``prior`` has one value per merged token, row-major, summing to 1.
        """
        ids, embeds, pos, positions, grids, counts, _ = self._embed(inputs)
        rows, cols = grids[0]
        return self.qsa_prior(embeds, pos, ids, positions[: counts[0]]), rows, cols

    def prepare(self, inputs: Dict[str, Any]) -> Prepared:
        """Embed, scatter image features and merge the photo's tokens."""
        import torch

        ids, embeds, pos, positions, grids, counts, feats = self._embed(inputs)
        rows, cols = grids[0]
        photo_positions = positions[: counts[0]]
        if self.mode == "fastv":
            scores = self._fastv_scores(embeds, pos, ids, photo_positions)
            plan = plan_merge(scores, rows, cols, keep_ratio=self.keep_ratio, window=self.window)
        elif self.mode == "visionzip":
            plan = plan_merge(self._vision_scores, rows, cols, keep_ratio=self.keep_ratio, window=self.window)
        elif self.mode == "qsa":
            scores = self.qsa_prior(embeds, pos, ids, photo_positions)
            plan = plan_merge(scores, rows, cols, keep_ratio=self.keep_ratio, window=self.window)
        elif self.mode == "router" and self.prior_weight > 0:
            density = np.clip(self._scores(feats[: counts[0]].detach(), rows, cols), 1e-6, 1 - 1e-6)
            prior = self.qsa_prior(embeds, pos, ids, photo_positions)
            scores = (np.log(density) - np.log1p(-density)
                      + self.prior_weight * np.log(np.maximum(prior * prior.size, 1e-12)))
            plan = plan_merge(scores, rows, cols, keep_ratio=self.keep_ratio, window=self.window)
        else:
            plan = self.plan(feats[: counts[0]].detach(), rows, cols)
        keep = torch.ones(ids.shape[-1], dtype=torch.bool, device=ids.device)
        for group in plan.groups:
            if len(group) == 1:
                continue
            members = photo_positions[torch.as_tensor(group, device=ids.device)]
            embeds[0, members[0]] = embeds[0, members].mean(dim=0)
            keep[members[1:]] = False
        index = torch.nonzero(keep, as_tuple=False).flatten()
        n_image_after = int(sum(counts) - (plan.n_before - plan.n_after))
        stats = {
            "prompt_tokens_before": int(ids.shape[-1]),
            "prompt_tokens_after": int(index.numel()),
            "image_tokens_before": int(sum(counts)),
            "image_tokens_after": n_image_after,
            "photo": plan.to_dict(),
        }
        self.last_stats = stats
        return Prepared(
            inputs_embeds=embeds[:, index],
            position_ids=pos[:, :, index],
            ple_input_ids=ids[:, index],
            next_position=int(pos.max().item()) + 1,
            stats=stats,
        )

    # -- attention-based rankings (baselines) ---------------------------------
    def fastv_layer_index(self) -> int:
        """The decoder layer FastV reads: ``fastv_layer``, else the first
        full-attention layer after the first two layers (FastV's K = 2)."""
        _, core = self._parts()
        types = list(getattr(core.language_model.config, "layer_types", None) or [])
        full = [i for i, t in enumerate(types) if t != "linear_attention"]
        if not full:
            raise NotImplementedError("the language model has no full-attention layer")
        if self.fastv_layer is not None:
            if self.fastv_layer not in full:
                raise ValueError(f"fastv_layer {self.fastv_layer} is not a full-attention layer {full}")
            return int(self.fastv_layer)
        later = [i for i in full if i >= 2]
        return later[0] if later else full[0]

    def _fastv_scores(self, embeds: Any, pos: Any, ids: Any, photo_positions: Any) -> np.ndarray:
        import torch

        _, core = self._parts()
        layer = core.language_model.layers[self.fastv_layer_index()].self_attn
        captured: Dict[str, Any] = {}

        class _Stop(Exception):
            pass

        def hook(module, args, output):
            captured["weights"] = output[1]
            raise _Stop

        config = core.language_model.config
        previous = config._attn_implementation
        handle = layer.register_forward_hook(hook)
        try:
            config._attn_implementation = "eager"
            with torch.no_grad():
                try:
                    self._run(embeds.detach(), pos, ids, start=0)
                except _Stop:
                    pass
        finally:
            handle.remove()
            config._attn_implementation = previous
        weights = captured.get("weights")
        if weights is None:
            raise RuntimeError("FastV ranking: the attention layer returned no weights")
        last_photo = int(photo_positions[-1].item())
        queries = weights[0, :, last_photo + 1:, :]
        if queries.shape[1] == 0:
            queries = weights[0]
        received = queries[:, :, photo_positions].float().mean(dim=(0, 1))
        return received.detach().cpu().numpy()

    def qsa_layer_index(self) -> int:
        """The sparse-attention layer whose indexer gives the prior."""
        _, core = self._parts()
        types = list(getattr(core.language_model.config, "layer_types", None) or [])
        sparse = [i for i, t in enumerate(types) if t == "qwen_sparse_attention"]
        if not sparse:
            raise NotImplementedError("the language model has no sparse-attention (QSA) layer")
        if self.qsa_layer is None:
            return sparse[0]
        if self.qsa_layer not in sparse:
            raise ValueError(f"qsa_layer {self.qsa_layer} is not a sparse-attention layer {sparse}")
        return int(self.qsa_layer)

    def qsa_prior(self, embeds: Any, pos: Any, ids: Any, photo_positions: Any) -> np.ndarray:
        """Normalised indexer scores of the photo's tokens (sums to 1)."""
        import torch

        _, core = self._parts()
        indexer = core.language_model.layers[self.qsa_layer_index()].self_attn.indexer
        captured: Dict[str, Any] = {}

        class _Stop(Exception):
            pass

        def pre_hook(module, args):
            captured["hidden"], captured["rope"] = args[0], args[1]
            raise _Stop

        handle = indexer.register_forward_pre_hook(pre_hook)
        try:
            with torch.no_grad():
                try:
                    self._run(embeds.detach(), pos, ids, start=0)
                except _Stop:
                    pass
        finally:
            handle.remove()
        if "hidden" not in captured:
            raise RuntimeError("QSA prior: the indexer did not run")
        with torch.no_grad():
            scores = qsa_block_scores(indexer, captured["hidden"], captured["rope"])
        ratio = int(indexer.compress_ratio)
        last_photo = int(photo_positions[-1].item())
        n_blocks = scores.shape[1]
        # Question queries whose complete blocks cover the whole photo.
        queries = [p for p in range(last_photo + 1, scores.shape[0]) if ((p + 1) // ratio) * ratio > last_photo]
        if not queries:
            queries = [scores.shape[0] - 1]
        rows = scores[queries].clamp_min(0)
        rows = rows / rows.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        block_prior = rows.mean(dim=0)
        blocks = (photo_positions // ratio).clamp_max(n_blocks - 1)
        prior = block_prior[blocks].float().cpu().numpy()
        return prior / max(float(prior.sum()), 1e-12)

    @contextlib.contextmanager
    def _capture_vision_attention(self) -> Iterator[None]:
        """Score the photo's tokens by attention received in the last vision layer."""
        import sys

        import torch

        _, core = self._parts()
        visual = core.visual
        attn = visual.blocks[-1].attn
        merge_unit = int(getattr(visual, "spatial_merge_unit", 4))
        rotary = sys.modules[type(attn).__module__].apply_rotary_pos_emb_vision
        state: Dict[str, Any] = {}

        def pre_hook(module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            cu = kwargs["cu_seqlens"]
            cos, sin = kwargs["position_embeddings"]
            start, end = int(cu[0]), int(cu[1])
            n = hidden.shape[0]
            with torch.no_grad():
                qkv = module.qkv(hidden).reshape(n, 3, module.num_heads, -1).permute(1, 0, 2, 3)
                q, k, _ = qkv.unbind(0)
                q, k = rotary(q, k, cos, sin)
                q, k = q[start:end].float(), k[start:end].float()
                received = torch.zeros(end - start, device=q.device)
                for lo in range(0, end - start, 1024):
                    logits = torch.einsum("qhd,khd->hqk", q[lo:lo + 1024], k) * module.scaling
                    received += logits.softmax(dim=-1).sum(dim=(0, 1))
                received /= float((end - start) * module.num_heads)
            state["scores"] = received.view(-1, merge_unit).mean(dim=1).cpu().numpy()

        handle = attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            yield
        finally:
            handle.remove()
        if "scores" not in state:
            raise RuntimeError("VisionZip ranking: the last vision block did not run")
        self._vision_scores = state["scores"]

    def _run(self, embeds: Any, pos3: Any, ple: Any, *, start: int, cache: Any = None,
             use_cache: bool = False) -> Any:
        import torch

        base, core = self._parts()
        length = int(embeds.shape[1])
        text = torch.arange(start, start + length, device=embeds.device).view(1, 1, -1)
        position_ids = torch.cat([text, pos3.to(embeds.device)], dim=0)
        mask = torch.ones((1, start + length), dtype=torch.long, device=embeds.device)
        return core.language_model(
            input_ids=None, inputs_embeds=embeds, position_ids=position_ids,
            attention_mask=mask, past_key_values=cache, use_cache=use_cache,
            ple_input_ids=ple.to(embeds.device),
        )

    def target_logits(self, inputs: Dict[str, Any], target_ids: Sequence[int], *, grad: bool) -> Any:
        """Logits predicting each target token after the (merged) prompt."""
        import torch

        base, core = self._parts()
        context = torch.enable_grad() if grad else torch.inference_mode()
        with context:
            prep = self.prepare(inputs)
            target = torch.as_tensor(list(target_ids), dtype=torch.long,
                                     device=prep.ple_input_ids.device).view(1, -1)
            n_target = int(target.shape[-1])
            t_embeds = core.get_input_embeddings()(target).to(prep.inputs_embeds.dtype)
            embeds = torch.cat([prep.inputs_embeds, t_embeds], dim=1)
            steps = torch.arange(n_target, device=target.device) + prep.next_position
            pos3 = torch.cat([prep.position_ids, steps.view(1, 1, -1).expand(3, 1, -1)], dim=-1)
            ple = torch.cat([prep.ple_input_ids, target], dim=-1)
            hidden = self._run(embeds, pos3, ple, start=0).last_hidden_state
            # Positions L'-1 .. L'+T-2 predict the T target tokens.
            prompt_len = int(prep.inputs_embeds.shape[1])
            return base.lm_head(hidden[0, prompt_len - 1: prompt_len - 1 + n_target]).float()

    def generate_ids(
        self,
        inputs: Dict[str, Any],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        suppress: Sequence[int] = (),
        eos_ids: Sequence[int] = (),
        generator: Any = None,
    ) -> List[int]:
        """KV-cached decode on the merged prompt; stops after an EOS id."""
        import torch

        base, core = self._parts()
        eos = {int(v) for v in eos_ids}
        out: List[int] = []
        with torch.inference_mode():
            prep = self.prepare(inputs)
            result = self._run(prep.inputs_embeds, prep.position_ids, prep.ple_input_ids,
                               start=0, use_cache=True)
            cache = result.past_key_values
            length = int(prep.inputs_embeds.shape[1])
            hidden = result.last_hidden_state[:, -1]
            position = prep.next_position
            for _ in range(int(max_new_tokens)):
                logits = base.lm_head(hidden).float()[0]
                if suppress:
                    logits[torch.as_tensor(list(suppress), device=logits.device)] = float("-inf")
                token = _sample(logits, temperature, top_p, generator)
                out.append(token)
                if token in eos:
                    break
                tok = torch.as_tensor([[token]], device=prep.ple_input_ids.device)
                embeds = core.get_input_embeddings()(tok).to(prep.inputs_embeds.dtype)
                pos3 = torch.full((3, 1, 1), position, dtype=torch.long, device=tok.device)
                result = self._run(embeds, pos3, tok, start=length, cache=cache, use_cache=True)
                cache = result.past_key_values
                hidden = result.last_hidden_state[:, -1]
                length += 1
                position += 1
        return out



def qsa_block_scores(indexer: Any, hidden: Any, rope: Any) -> Any:
    """Every query's score for every key block, as Qwen4's QSA indexer computes it.

    ``(seq, n_blocks)``; blocks a query cannot fully see are ``-inf``.
    Vectorises the indexer's per-query loop for one unpadded sequence
    (batch size 1): blocks are consecutive positions, as the causal mask
    makes them.  The indexer then attends to each query's top
    ``indexer_budget / compress_ratio`` blocks.
    """
    import sys

    import torch

    rotary = sys.modules[type(indexer).__module__].apply_rotary_pos_emb
    if hidden.shape[0] != 1:
        raise ValueError("qsa_block_scores supports batch size 1")
    if int(indexer.index_kv_heads) != 1:
        raise NotImplementedError("the QSA indexer has more than one key head")
    seq = int(hidden.shape[1])
    dim = int(indexer.index_head_dim)
    cos, sin = rope
    qk = indexer.index_qk_proj(hidden)
    q, k = torch.split(qk, [indexer.index_n_heads * dim, dim], dim=-1)
    q = indexer.q_layernorm(q.reshape(1, seq, -1, dim))
    q = rotary(q, cos=cos[:, -seq:, :], sin=sin[:, -seq:, :], unsqueeze_dim=2)[0]
    ratio = int(indexer.compress_ratio)
    n_blocks = seq // ratio
    keys = k.reshape(seq, dim)[: n_blocks * ratio].view(n_blocks, ratio, dim)
    pooled = indexer.k_layernorm(keys.float().mean(dim=1).to(keys.dtype))
    starts = torch.arange(n_blocks, device=hidden.device) * ratio
    pooled = rotary(pooled.unsqueeze(1), cos=cos[0].index_select(0, starts),
                    sin=sin[0].index_select(0, starts)).squeeze(1)
    scores = torch.einsum("shd,bd->sbh", q.float(), pooled.float()).relu().sum(dim=-1) / math.sqrt(dim)
    complete = (torch.arange(seq, device=hidden.device) + 1) // ratio
    visible = torch.arange(n_blocks, device=hidden.device).view(1, -1) < complete.view(-1, 1)
    return scores.masked_fill(~visible, float("-inf"))

def _sample(logits: Any, temperature: float, top_p: float, generator: Any = None) -> int:
    import torch

    if float(temperature) <= 0:
        return int(torch.argmax(logits).item())
    probs = torch.softmax(logits / max(float(temperature), 1e-5), dim=-1)
    if float(top_p) < 1.0:
        sorted_probs, order = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        cut = cumulative - sorted_probs > float(top_p)
        sorted_probs = sorted_probs.masked_fill(cut, 0.0)
        probs = torch.zeros_like(probs).scatter(0, order, sorted_probs)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=generator).item())
