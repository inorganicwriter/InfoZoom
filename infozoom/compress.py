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
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np

from infozoom.router import MergePlan, TokenRouter, plan_merge

MODES = ("router", "random")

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
        self.active = True
        self.last_stats: Dict[str, Any] = {}

    def config(self) -> Dict[str, Any]:
        return {"keep_ratio": self.keep_ratio, "window": self.window, "mode": self.mode,
                "seed": self.seed, "router": None if self.router is None else self.router.config}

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
    def prepare(self, inputs: Dict[str, Any]) -> Prepared:
        """Embed, scatter image features and merge the photo's tokens."""
        import torch

        base, core = self._parts()
        ids = inputs["input_ids"]
        if ids.shape[0] != 1:
            raise ValueError("visual token merging supports batch size 1")
        embeds = core.get_input_embeddings()(ids)
        image_id = self.image_token_id()
        is_image = (ids[0] == image_id)
        positions = torch.nonzero(is_image, as_tuple=False).flatten()
        grids = self.grids(inputs)
        counts = [r * c for r, c in grids]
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

        rows, cols = grids[0]
        photo_positions = positions[: counts[0]]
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
