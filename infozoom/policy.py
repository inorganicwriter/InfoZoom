# -*- coding: utf-8 -*-
"""Hugging Face policy for zoom episodes: ``ModelAdapter`` + LoRA.

Only LoRA weights train.  The default targets are the language model's
attention projections (full/sparse attention ``q/k/v/o_proj`` and
linear-attention ``in_proj_qkv``, ``in_proj_z``, ``out_proj``); the vision
tower, sparse-attention indexers, per-layer-embedding (PLE) lookups and MoE
expert tensors stay frozen.  The frozen base (``reference()``, LoRA disabled)
serves as the KL reference and as the Delta-SI scorer.
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

logger = logging.getLogger(__name__)

DEFAULT_LORA_TARGETS = (
    r".*language_model.*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))"
)


class HFPolicy:
    """Policy interface of ``infozoom.env`` on a local HF model."""

    def __init__(
        self,
        adapter: Any,
        *,
        attn_implementation: str = "sdpa",
        gradient_checkpointing: bool = True,
    ) -> None:
        self.adapter = adapter
        adapter.attn_implementation = attn_implementation
        self.gradient_checkpointing = gradient_checkpointing
        self.has_lora = False

    # -- model ---------------------------------------------------------------
    @property
    def model(self) -> Any:
        self.adapter.load_processor()
        return self.adapter.load_model()

    def apply_lora(
        self,
        *,
        rank: int = 16,
        alpha: int = 32,
        dropout: float = 0.0,
        targets: str = DEFAULT_LORA_TARGETS,
        init_from: Optional[str] = None,
    ) -> int:
        """Wrap the model with LoRA (new, or loaded from ``init_from``)."""
        from peft import LoraConfig, PeftModel, get_peft_model

        base = self.model
        for param in base.parameters():
            param.requires_grad_(False)
        if init_from:
            wrapped = PeftModel.from_pretrained(base, init_from, is_trainable=True)
        else:
            config = LoraConfig(
                r=int(rank), lora_alpha=int(alpha), lora_dropout=float(dropout),
                target_modules=targets, bias="none",
            )
            wrapped = get_peft_model(base, config)
        if self.gradient_checkpointing:
            if hasattr(wrapped, "enable_input_require_grads"):
                wrapped.enable_input_require_grads()
            inner = wrapped.get_base_model() if hasattr(wrapped, "get_base_model") else wrapped
            if hasattr(inner, "gradient_checkpointing_enable"):
                inner.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
        self.adapter.model = wrapped
        self.has_lora = True
        trainable = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
        if trainable == 0:
            raise ValueError(f"LoRA targets matched no trainable module: {targets}")
        logger.info("LoRA trainable parameters: %d", trainable)
        return trainable

    def trainable_parameters(self) -> List[Any]:
        return [p for p in self.adapter.model.parameters() if p.requires_grad]

    def save(self, directory: str | Path) -> None:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        self.adapter.model.save_pretrained(str(target))

    @contextlib.contextmanager
    def reference(self) -> Iterator[None]:
        """Frozen base model: LoRA disabled inside the block."""
        model = self.adapter.model
        if self.has_lora and hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                yield
        else:
            yield

    def train_mode(self) -> None:
        self.model.train()

    def eval_mode(self) -> None:
        # ``self.model`` loads the weights: a base-model eval has no LoRA step.
        self.model.eval()

    # -- env interface -------------------------------------------------------
    def build_chat_inputs(self, messages: List[Dict[str, Any]], images: Sequence[Any]) -> Dict[str, Any]:
        return self.adapter.build_chat_inputs(messages, images)

    def generate_ids(self, inputs: Dict[str, Any], **kwargs: Any) -> List[int]:
        self.model  # noqa: B018 - make sure weights are loaded
        if self.gradient_checkpointing and self.has_lora:
            # Gradient checkpointing disables the KV cache in train mode.
            self.eval_mode()
        # Sample from the policy itself, not the checkpoint's top_k/penalties:
        # the loss treats these tokens as samples of the policy distribution.
        kwargs.setdefault("unmodified", True)
        return self.adapter.generate_ids(inputs, **kwargs)

    def decode(self, ids: Sequence[int]) -> str:
        return self.adapter.tokenizer.decode(list(ids), skip_special_tokens=True).strip()

    def logprobs(
        self, inputs: Dict[str, Any], ids: Sequence[int], *, grad: bool, return_entropy: bool = False
    ) -> Any:
        if return_entropy:
            return self.adapter.sequence_logprobs(inputs, ids, grad=grad, return_entropy=True)
        return self.adapter.sequence_logprobs(inputs, ids, grad=grad)

    @property
    def last_prompt_tokens(self) -> int:
        """Language-model input length of the last generation (after merging)."""
        return int(getattr(self.adapter, "last_prompt_tokens", 0) or 0)

    @contextlib.contextmanager
    def full_encoding(self) -> Iterator[None]:
        """No visual token merging inside the block."""
        compressor = getattr(self.adapter, "visual_compressor", None)
        if compressor is None:
            yield
        else:
            with compressor.disabled():
                yield

    def assistant_target_ids(self, messages: List[Dict[str, Any]], text: str) -> List[int]:
        """Token ids of an assistant reply as the chat template closes it.

        Renders the context with and without the reply and takes the suffix,
        so the end-of-turn marker the model must learn is included.  Falls
        back to the reply plus the EOS token when the template rewrites the
        prefix (for example by moving reasoning blocks).
        """
        from infozoom.input_spec import chat_template_kwargs

        self.adapter.load_processor()
        owner = (
            self.adapter.processor
            if callable(getattr(self.adapter.processor, "apply_chat_template", None))
            else self.adapter.tokenizer
        )
        kwargs = chat_template_kwargs(self.adapter.key)
        prefix = owner.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs,
        )
        full = owner.apply_chat_template(
            [*messages, {"role": "assistant", "content": [{"type": "text", "text": text}]}],
            tokenize=False, add_generation_prompt=False, **kwargs,
        )
        tokenizer = self.adapter.tokenizer
        if full.startswith(prefix):
            suffix = full[len(prefix):].rstrip("\n")
            ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
            if ids:
                return [int(v) for v in ids]
        ids = [int(v) for v in tokenizer(text, add_special_tokens=False)["input_ids"]]
        eos = tokenizer.eos_token_id
        if eos is not None:
            ids.append(int(eos))
        return ids
