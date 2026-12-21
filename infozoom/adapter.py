# -*- coding: utf-8 -*-
"""Architecture adapters for open-weight multimodal models.

The adapter layer centralizes image-token spans, grid metadata, model loading,
and attention-module discovery. Attribution backends consume these adapters
rather than embedding model-specific assumptions in the CLI.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

HF_ROOT = Path("/home/nas/lsr/huggingface")

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "gemma4": {
        "model_id": "google/gemma-4-31B-it",
        "path": HF_ROOT / "Gemma/gemma-4-31B-it",
        "legacy_paths": [
            HF_ROOT / "Gemma/models/google--gemma-4-31B-it/snapshots/master",
        ],
        "family": "Gemma",
        "architecture": "hybrid_local_global",
        "loader": "AutoModelForMultimodalLM",
        "trust_remote_code": False,
        "image_token_budget": 560,
    },
    "qwen3vl": {
        "model_id": "Qwen/Qwen3-VL-30B-A3B-Instruct",
        "path": HF_ROOT / "Qwen/Qwen3-VL-30B-A3B-Instruct",
        "family": "Qwen",
        "architecture": "moe_explicit_visual_tokens",
        "loader": "AutoModelForImageTextToText",
        "trust_remote_code": False,
        "image_token_budget": 560,
    },
    "qwen38": {
        "model_id": "Qwen/Qwen3.8-27B",
        "path": HF_ROOT / "Qwen/Qwen3.8-27B",
        "family": "Qwen",
        "architecture": "linear_full_hybrid",
        "loader": "AutoModelForImageTextToText",
        "trust_remote_code": False,
        "image_token_budget": 560,
    },
    "qwen4": {
        "model_id": "Qwen/Qwen4-35B-A3B",
        "path": HF_ROOT / "Qwen/Qwen4-35B-A3B",
        "family": "Qwen",
        "architecture": "linear_sparse_moe_hybrid",
        "loader": "AutoModelForImageTextToText",
        # The model class (qwen4_moe) is in transformers; only the processor
        # and tokenizer classes ship with the checkpoint.
        "trust_remote_code": False,
        "processor_trust_remote_code": True,
        "image_token_budget": 560,
    },
    "muse": {
        "model_id": "meta-models/Muse-Glimmer-30B",
        "path": HF_ROOT / "Muse/Muse-Glimmer-30B",
        "family": "Muse",
        "architecture": "independent_perception_encoder",
        "loader": "AutoModelForImageTextToText",
        "trust_remote_code": False,
        "image_token_budget": 560,
    },
    "internvl": {
        "model_id": "OpenGVLab/InternVL3_5-30B-A3B",
        "path": HF_ROOT / "InternVL/InternVL3_5-30B-A3B",
        "family": "InternVL",
        "architecture": "dynamic_high_resolution",
        "loader": "AutoModel",
        "trust_remote_code": True,
        "image_token_budget": 256,
    },
}


def answer_token_logprobs(logits: np.ndarray, answer_ids: Sequence[int]) -> np.ndarray:
    """Log-probability of each answer token from its predicting logits.

    ``logits`` has shape ``(T, V)``: row ``t`` is the distribution that
    predicts ``answer_ids[t]``.  Computed in float64 with a stable
    log-softmax.
    """
    values = np.asarray(logits, dtype=np.float64)
    ids = np.asarray(answer_ids, dtype=np.int64).reshape(-1)
    if values.ndim != 2 or values.shape[0] != ids.size:
        raise ValueError(
            f"logits shape {values.shape} does not match {ids.size} answer tokens"
        )
    peak = values.max(axis=1, keepdims=True)
    log_norm = peak[:, 0] + np.log(np.exp(values - peak).sum(axis=1))
    return values[np.arange(ids.size), ids] - log_norm


def resolve_model_key(model_path: str) -> Optional[str]:
    """Resolve a local model path to a configured adapter key.

    Only model-specific directory names identify a model.  Generic snapshot
    directory names from ``legacy_paths`` (for example ``master``) must not,
    otherwise any local checkpoint called ``master`` would load the Gemma
    adapter.
    """
    value = str(model_path).replace("\\", "/").rstrip("/")
    value_name = Path(value).name
    for key, spec in MODEL_SPECS.items():
        targets = [spec["path"], *spec.get("legacy_paths", [])]
        for target in targets:
            target_value = str(target).replace("\\", "/").rstrip("/")
            if value == target_value or value.endswith(target_value.split("huggingface/", 1)[-1]):
                return key
        if value_name == Path(str(spec["path"])).name:
            return key
        hub_dir = "models--" + str(spec["model_id"]).replace("/", "--")
        if hub_dir in str(value).split("/"):
            return key
    return None


# Generation options that leave the model's own distribution unchanged.  HF
# ``generate`` otherwise fills unset options from the checkpoint's
# generation_config (Qwen ships top_k=20, some checkpoints a repetition
# penalty), so sampled tokens would not come from the policy that the
# training loss and the merged decode loop use.
UNMODIFIED_PROCESSING = {
    "repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0,
    "min_length": 0,
    "min_new_tokens": None,
    "num_beams": 1,
}
# Applied only when sampling (greedy decoding uses no warpers).
UNMODIFIED_WARPERS = {
    "top_k": 0,
    "top_h": None,
    "min_p": None,
    "typical_p": 1.0,
    "epsilon_cutoff": 0.0,
    "eta_cutoff": 0.0,
}


def append_input_tokens(inputs: Dict[str, Any], token_ids: Sequence[int]) -> Dict[str, Any]:
    """Processor inputs with ``token_ids`` appended to the text sequence.

    Text-aligned tensors (attention mask, multimodal token types) are
    extended to the same length; image tensors are unchanged.
    """
    import torch

    extra = torch.as_tensor(list(token_ids), dtype=torch.long).reshape(1, -1)
    full = dict(inputs)
    prompt_ids = torch.as_tensor(full["input_ids"])
    full["input_ids"] = torch.cat([prompt_ids, extra.to(prompt_ids.device)], dim=-1)
    for key in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
        if key in full and torch.is_tensor(full[key]):
            pad = torch.ones_like(extra) if key == "attention_mask" else torch.zeros_like(extra)
            full[key] = torch.cat([full[key], pad.to(full[key].device, full[key].dtype)], dim=-1)
    return full


@dataclass
class ModelAdapter:
    """Load and inspect one model without assuming a shared attention layout."""

    key: str
    model_path: Optional[str | Path] = None
    spec: Dict[str, Any] = field(init=False)
    processor: Any = field(init=False, default=None)
    model: Any = field(init=False, default=None)
    tokenizer: Any = field(init=False, default=None)
    device: Any = field(init=False, default=None)
    _dtype: Any = field(init=False, default=None)
    attention_module_name: str = field(init=False, default="")
    # Token budget and block size of a sparse-attention indexer on the hooked
    # layer (Qwen4 QSA); -1 for an ordinary dense attention layer.
    attention_token_budget: int = field(init=False, default=-1)
    attention_compress_ratio: int = field(init=False, default=-1)
    # Optional infozoom.compress.VisualCompressor: when set and active,
    # generate_ids and sequence_logprobs run on the merged token sequence.
    visual_compressor: Any = field(init=False, default=None)
    # Language-model input length of the last generate_ids call (after any
    # visual token merging).
    last_prompt_tokens: int = field(init=False, default=0)
    _model_path_raw: str = field(init=False, default="")
    image_token_budget_source: str = field(init=False, default="not_applied")
    # Qwen4: keep the PLE n-gram embedding tables in CPU memory (lookups run
    # there); see :func:`ple_offload_device_map`.
    ple_offload: bool = field(init=False, default=False)
    ple_offloaded_bytes: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if self.key not in MODEL_SPECS:
            raise KeyError(f"Unknown model key: {self.key}")
        self.spec = MODEL_SPECS[self.key]
        if self.model_path is not None:
            raw = str(self.model_path).strip()
            if raw and raw not in {self.key, str(self.spec["model_id"])}:
                self.model_path = Path(raw)
                # Keep the caller's spelling for from_pretrained: Path() would
                # turn a hub id "org/name" into "org\\name" on Windows.
                self._model_path_raw = raw
            else:
                self.model_path = None

    @property
    def path(self) -> Path:
        if self.model_path is not None:
            return Path(self.model_path)
        return Path(self.spec["path"])

    @property
    def load_target(self) -> str:
        """String passed to ``from_pretrained`` (local path or hub id)."""
        if self.model_path is not None:
            return self._model_path_raw or str(self.model_path)
        return str(self.spec["path"])

    @property
    def model_id(self) -> str:
        return str(self.spec["model_id"])

    @property
    def architecture(self) -> str:
        return str(self.spec["architecture"])

    @property
    def model_revision(self) -> str:
        """Pinned model revision (explicit config or environment override)."""
        import os

        configured = self.spec.get("revision")
        if configured:
            return str(configured)
        return os.environ.get(f"INFOZOOM_{self.key.upper()}_REVISION", "").strip()

    def load_processor(self) -> Any:
        if self.processor is not None:
            return self.processor
        from transformers import (
            AutoImageProcessor,
            AutoProcessor,
            AutoTokenizer,
            AutoVideoProcessor,
            InternVLProcessor,
        )

        if self.key == "internvl":
            tokenizer = AutoTokenizer.from_pretrained(
                self.load_target, trust_remote_code=True
            )
            tokens = {
                "start_image_token": "<img>",
                "end_image_token": "</img>",
                "context_image_token": "<IMG_CONTEXT>",
                "video_token": "<video>",
            }
            for name, value in tokens.items():
                setattr(tokenizer, name, value)
                setattr(
                    tokenizer,
                    name.replace("_token", "_token_id"),
                    tokenizer.convert_tokens_to_ids(value),
                )
            image_processor = AutoImageProcessor.from_pretrained(
                self.load_target, trust_remote_code=True
            )
            image_processor.max_patches = min(
                int(getattr(image_processor, "max_patches", 6)), 6
            )
            video_processor = AutoVideoProcessor.from_pretrained(
                self.load_target, trust_remote_code=True
            )
            self.processor = InternVLProcessor(
                image_processor=image_processor,
                tokenizer=tokenizer,
                video_processor=video_processor,
                image_seq_length=int(self.spec["image_token_budget"]),
            )
            self.tokenizer = tokenizer
            self.image_token_budget_source = "processor.image_seq_length"
        else:
            extra = (
                {"trust_remote_code": True}
                if self.spec.get("processor_trust_remote_code") else {}
            )
            self.processor = AutoProcessor.from_pretrained(self.load_target, **extra)
            self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        return self.processor

    def load_model(
        self,
        *,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        max_memory: Optional[Dict[Any, str]] = None,
        attn_implementation: Optional[str] = None,
    ) -> Any:
        if self.model is not None:
            return self.model
        if attn_implementation is None:
            attn_implementation = getattr(self, "attn_implementation", None) or "eager"
        if max_memory is None:
            max_memory = getattr(self, "max_memory", None)
        import torch
        from transformers import AutoModel, AutoModelForImageTextToText, AutoModelForMultimodalLM
        from transformers.modeling_utils import PreTrainedModel

        loaders = {
            "AutoModelForImageTextToText": AutoModelForImageTextToText,
            "AutoModelForMultimodalLM": AutoModelForMultimodalLM,
            "AutoModel": AutoModel,
        }
        loader = loaders[self.spec["loader"]]
        dtype_value = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
        }.get(dtype, torch.bfloat16)
        if self.key == "internvl":
            PreTrainedModel.all_tied_weights_keys = {}
        kwargs: Dict[str, Any] = {
            "dtype": dtype_value,
            "device_map": device_map,
            "low_cpu_mem_usage": True,
            "attn_implementation": attn_implementation,
            "trust_remote_code": bool(self.spec["trust_remote_code"]),
        }
        if max_memory:
            kwargs["max_memory"] = max_memory
        tables: List[str] = []
        if self.ple_offload:
            if self.key != "qwen4":
                raise ValueError("--ple-offload applies to Qwen4 only")
            kwargs["device_map"], tables = ple_offload_device_map(
                loader, self.load_target, dtype=dtype_value, max_memory=max_memory,
                trust_remote_code=bool(self.spec["trust_remote_code"]),
            )
        self.model = loader.from_pretrained(self.load_target, **kwargs)
        if tables:
            self.ple_offloaded_bytes = keep_on_cpu(self.model, tables)
            logger.info("PLE tables kept in CPU memory: %d modules, %.1f GB",
                        len(tables), self.ple_offloaded_bytes / 1e9)
        self.model.eval()
        if self.key == "internvl":
            self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids(
                "<IMG_CONTEXT>"
            )
        self._dtype = dtype_value
        self.device = next(self.model.parameters()).device
        return self.model

    def _pixel_dtype(self, torch_mod: Any) -> Any:
        """Infer floating-point dtype for pixel_values matching the loaded model."""
        dtype = getattr(self, "_dtype", None)
        if dtype is not None:
            return dtype
        model_dtype = getattr(self.model, "dtype", None)
        if model_dtype is not None and getattr(model_dtype, "is_floating_point", False):
            return model_dtype
        if self.model is not None and hasattr(self.model, "parameters"):
            try:
                param = next(self.model.parameters())
                if getattr(param.dtype, "is_floating_point", False):
                    return param.dtype
            except StopIteration:
                pass
        return torch_mod.bfloat16

    def _image_budget_attempts(self) -> List[tuple[str, Dict[str, Any]]]:
        """Processor keyword variants for the configured image-token budget.

        Values come from :func:`infozoom.input_spec.image_budget_kwargs`,
        the same source behavioural inference sends to vLLM.  Gemma: soft
        tokens; Qwen3-VL family: min/max pixels (max_pixels alone is silently
        ignored); Muse: max_image_tokens.  InternVL applies its budget through
        the processor constructed in :meth:`load_processor`.
        """
        from infozoom.input_spec import image_budget_kwargs

        if self.key == "internvl":
            return []
        image_processor = getattr(self.processor, "image_processor", None)
        patch = int(getattr(image_processor, "patch_size", 16) or 16)
        merge = int(getattr(image_processor, "merge_size", 2) or 2)
        kwargs = image_budget_kwargs(self.key, patch_size=patch, merge_size=merge)
        if not kwargs:
            return []
        label = ",".join(sorted(kwargs))
        return [
            (f"images_kwargs.{label}", {"images_kwargs": dict(kwargs)}),
            (label, dict(kwargs)),
        ]

    def applied_budget_kwargs(self) -> Dict[str, Any]:
        """Image-budget processor kwargs this adapter applies (for provenance)."""
        self.load_processor()
        if self.key == "internvl":
            image_processor = getattr(self.processor, "image_processor", None)
            return {
                "max_patches": int(getattr(image_processor, "max_patches", 0) or 0),
                "image_seq_length": int(self.spec["image_token_budget"]),
            }
        attempts = self._image_budget_attempts()
        return dict(attempts[-1][1]) if attempts else {}

    def build_inputs(self, image: Any, prompt: str) -> Dict[str, Any]:
        """Processor inputs in the shared layout of ``infozoom.input_spec``.

        ``image`` is one PIL image or a list of them (all placed before the
        prompt, in order); each image gets the configured image budget.
        """
        from infozoom.input_spec import hf_messages

        images = list(image) if isinstance(image, (list, tuple)) else [image]
        if not images:
            raise ValueError("build_inputs needs at least one image")
        return self.build_chat_inputs(hf_messages(prompt, n_images=len(images)), images)

    def build_chat_inputs(
        self, messages: List[Dict[str, Any]], images: Sequence[Any]
    ) -> Dict[str, Any]:
        """Processor inputs for a (multi-turn) conversation.

        ``messages`` use HF chat content parts; every ``{"type": "image"}``
        slot takes the next image of ``images`` in order.  The template ends
        with the generation prompt for the next assistant turn.
        """
        from infozoom.input_spec import call_processor, chat_template_kwargs

        self.load_processor()
        images = list(images)
        n_slots = sum(
            1
            for message in messages
            for part in (message.get("content") if isinstance(message.get("content"), list) else [])
            if isinstance(part, dict) and part.get("type") == "image"
        )
        if n_slots != len(images):
            raise ValueError(f"{n_slots} image slots but {len(images)} images")
        image = images if len(images) > 1 else (images[0] if images else None)
        template_kwargs = chat_template_kwargs(self.key)
        if self.key == "internvl":
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                **template_kwargs,
            ).replace("<image>", "<IMG_CONTEXT>")
            inputs = call_processor(
                self.processor, templated=True,
                text=text, images=image, return_tensors="pt",
            )
            inputs["image_flags"] = np.ones(
                (inputs["pixel_values"].shape[0], 1), dtype=np.int64
            )
            return dict(inputs)

        template_owner = (
            self.processor
            if callable(getattr(self.processor, "apply_chat_template", None))
            else self.tokenizer
        )
        text = template_owner.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            **template_kwargs,
        )
        base = {"text": text, "images": image, "return_tensors": "pt"}
        self.image_token_budget_source = "processor_default"
        for label, extra in self._image_budget_attempts():
            try:
                inputs = dict(call_processor(
                    self.processor, templated=True, **base, **extra,
                ))
            except (TypeError, ValueError) as exc:
                logger.debug(
                    "Processor rejected image budget option %s: %s", label, exc
                )
                continue
            self.image_token_budget_source = label
            return self._with_mm_token_types(inputs)
        return self._with_mm_token_types(
            dict(call_processor(self.processor, templated=True, **base))
        )

    def _with_mm_token_types(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Add ``mm_token_type_ids`` (1 = image token) when Qwen4's processor omits it.

        transformers' Qwen4 needs it to compute M-RoPE positions and refuses
        image inputs without it; a processor shipped with the checkpoint need
        not return it.
        """
        if (
            self.key != "qwen4"
            or inputs.get("image_grid_thw") is None
            or inputs.get("mm_token_type_ids") is not None
        ):
            return inputs
        token_id = getattr(self.processor, "image_token_id", None)
        if token_id is None:
            token_id = getattr(self.tokenizer, "image_token_id", None)
        if token_id is None:
            token_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        mask = inputs["input_ids"] == int(token_id)
        if not bool(mask.any()):
            raise ValueError(f"no image token (id {token_id}) in the Qwen4 prompt")
        inputs["mm_token_type_ids"] = mask.long() if hasattr(mask, "long") else mask.astype(np.int64)
        return inputs

    def image_token_indices(self, inputs: Dict[str, Any]) -> np.ndarray:
        """Return exact 1D indices of all image tokens in ``inputs['input_ids']``."""
        input_ids = np.asarray(inputs["input_ids"]).reshape(-1)
        mm_types = inputs.get("mm_token_type_ids")
        if mm_types is not None:
            mask = np.asarray(mm_types).reshape(-1) == 1
            indices = np.flatnonzero(mask)
            if indices.size:
                return indices.astype(np.int64)

        token_ids: List[int] = []
        for name in ("context_image_token_id", "image_token_id"):
            value = getattr(self.tokenizer, name, None)
            if value is not None:
                token_ids.append(int(value))
        config = getattr(self.model, "config", None)
        for name in ("image_token_id", "context_image_token_id"):
            value = getattr(config, name, None)
            if value is not None:
                token_ids.append(int(value))
        for value in dict.fromkeys(token_ids):
            indices = np.flatnonzero(input_ids == value)
            if indices.size:
                return indices.astype(np.int64)
        return np.asarray([], dtype=np.int64)

    def image_token_span(self, inputs: Dict[str, Any]) -> Tuple[int, int, int]:
        indices = self.image_token_indices(inputs)
        if indices.size:
            return int(indices[0]), int(indices[-1] + 1), int(indices.size)
        return 0, 0, 0

    def patch_grid(
        self,
        inputs: Dict[str, Any],
        n_image_tokens: Optional[int] = None,
    ) -> List[List[int]]:
        grid = inputs.get("image_grid_thw")
        if grid is not None:
            merge = 1
            config = getattr(self.model, "config", None)
            vision = getattr(config, "vision_config", None)
            merge = int(
                getattr(vision, "spatial_merge_size", None)
                or getattr(vision, "merge_size", merge)
                or merge
            )
            rows = np.asarray(grid).reshape(-1, 3)
            return [
                [max(int(row[1]) // merge, 1), max(int(row[2]) // merge, 1)]
                for row in rows
            ]
        pixel_values = inputs.get("pixel_values")
        if pixel_values is not None:
            patches = max(int(np.asarray(pixel_values).shape[0]), 1)
            if n_image_tokens and n_image_tokens > 0:
                if n_image_tokens % patches == 0:
                    per_tile = n_image_tokens // patches
                    side = math.isqrt(per_tile)
                    if side * side == per_tile:
                        return [[side, side] for _ in range(patches)]
                side = math.isqrt(n_image_tokens)
                if side * side == n_image_tokens:
                    return [[side, side]]
                for height in range(side, 0, -1):
                    if n_image_tokens % height == 0:
                        return [[height, n_image_tokens // height]]
            side = 32
            if self.key == "internvl":
                side = int(round(int(self.spec["image_token_budget"]) ** 0.5))
            return [[side, side] for _ in range(patches)]
        return []

    def tile_boxes(
        self, inputs: Dict[str, Any], image_size: Tuple[int, int]
    ) -> Optional[List[List[float]]]:
        """Return normalized tile boxes in the order used by the processor."""
        if self.key != "internvl":
            return None
        processor = getattr(self.processor, "image_processor", None)
        if processor is None:
            return None
        from transformers.models.got_ocr2.image_processing_got_ocr2 import (
            get_optimal_tiled_canvas,
        )

        size = processor.size
        width, height = image_size
        columns, rows = get_optimal_tiled_canvas(
            (height, width),
            (size.height, size.width),
            int(getattr(processor, "min_patches", 1)),
            int(getattr(processor, "max_patches", 12)),
        )
        blocks = int(columns) * int(rows)
        boxes: List[List[float]] = []
        for row in range(int(rows)):
            for column in range(int(columns)):
                boxes.append([
                    column / int(columns),
                    row / int(rows),
                    (column + 1) / int(columns),
                    (row + 1) / int(rows),
                ])
        pixel_values = inputs.get("pixel_values")
        if pixel_values is not None:
            patches = int(np.asarray(pixel_values).shape[0])
            if patches > blocks:
                boxes.extend([[0.0, 0.0, 1.0, 1.0]] * (patches - blocks))
        return boxes

    def attention_modules(self) -> List[Dict[str, Any]]:
        self.load_model()
        modules = []
        for name, module in self.model.named_modules():
            class_name = type(module).__name__
            if "Attention" not in class_name:
                continue
            lower = name.lower()
            if "vision" in lower or "visual" in lower:
                continue
            modules.append({"name": name, "class": class_name})
        return modules

    def generate(
        self,
        inputs: Dict[str, Any],
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        *,
        unmodified: bool = False,
    ) -> str:
        ids = self.generate_ids(
            inputs, max_new_tokens=max_new_tokens, temperature=temperature, unmodified=unmodified,
        )
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

    def generate_ids(
        self,
        inputs: Dict[str, Any],
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
        *,
        unmodified: bool = False,
    ) -> List[int]:
        """Generated token ids, including the end-of-turn token when emitted.

        By default the checkpoint's generation_config supplies the options
        not given here (as in the behavioral audit).  With ``unmodified``
        tokens come from the model's distribution with only ``temperature``
        and ``top_p`` applied (zoom policy, encoding comparisons); the merged
        decode loop of a visual compressor always does this.
        """
        import torch

        self.load_model()
        moved = self._to_device(dict(inputs), torch)
        placeholders = self.multimodal_placeholder_ids()
        compressor = self._active_compressor()
        if compressor is not None:
            ids = compressor.generate_ids(
                moved, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
                suppress=placeholders, eos_ids=self._eos_ids(),
            )
            self.last_prompt_tokens = int(compressor.last_stats.get("prompt_tokens_after", 0))
            return ids
        self.last_prompt_tokens = int(moved["input_ids"].shape[-1])
        sampling: Dict[str, Any] = {}
        if float(temperature) > 0:
            sampling["do_sample"] = True
            sampling["temperature"] = max(float(temperature), 1e-5)
            sampling["top_p"] = float(top_p)
        else:
            sampling["do_sample"] = False
        if unmodified:
            neutral = dict(UNMODIFIED_PROCESSING)
            if sampling["do_sample"]:
                neutral.update(UNMODIFIED_WARPERS)
            sampling = {**neutral, **sampling}
        if placeholders:
            # A generated image placeholder would break the replayed forward
            # pass (placeholder count != image features).
            sampling["suppress_tokens"] = placeholders
        with torch.inference_mode():
            output = self.model.generate(
                **moved,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                **sampling,
            )
        input_len = moved["input_ids"].shape[-1]
        # Batch size 1: no padding; the end-of-turn token stays so that
        # training also learns to stop.
        return [int(v) for v in output[0][input_len:].tolist()]

    # Module-name fragments that identify non-text towers.  The final text
    # attention layer must never be taken from these.
    _NON_TEXT_MODULE_MARKERS = ("vision", "visual", "audio", "perception", "vit.")

    def _text_attention_modules(self) -> List[Tuple[str, Any]]:
        """Attention modules of the language model, in forward order.

        The language model is located through ``get_decoder()`` or a
        ``language_model`` attribute, so towers registered after it (audio,
        perception encoders, projectors) cannot supply the "last" layer.  Only
        when no language model is found does the search fall back to the
        whole model, still excluding non-text towers by name.
        """
        def _collect(root: Any, prefix: str) -> List[Tuple[str, Any]]:
            found = []
            for name, module in root.named_modules():
                full = f"{prefix}.{name}" if prefix and name else (prefix or name)
                lower = full.lower()
                if "Attention" not in type(module).__name__:
                    continue
                if any(marker in lower for marker in self._NON_TEXT_MODULE_MARKERS):
                    continue
                found.append((full, module))
            return found

        # An explicit language_model attribute is the narrowest root; prefer it
        # over get_decoder(), which on some multimodal classes returns the
        # whole backbone (decoder plus vision/audio towers and connectors).
        roots: List[Tuple[str, Any]] = []
        inner = getattr(self.model, "model", None)
        for owner, prefix in ((self.model, "language_model"), (inner, "model.language_model")):
            language_model = getattr(owner, "language_model", None) if owner is not None else None
            if language_model is not None and hasattr(language_model, "named_modules"):
                roots.append((prefix, language_model))
        get_decoder = getattr(self.model, "get_decoder", None)
        if callable(get_decoder):
            try:
                decoder = get_decoder()
            except Exception:  # noqa: BLE001 - remote-code models vary
                decoder = None
            if decoder is not None and decoder is not self.model and hasattr(decoder, "named_modules"):
                roots.append(("decoder", decoder))
        for prefix, root in roots:
            found = _collect(root, prefix)
            if found:
                return found
        return _collect(self.model, "")

    def forward_with_response(
        self, inputs: Dict[str, Any], response: str, last_layer_only: bool = True
    ) -> Any:
        """Run a forward pass over the prompt plus the stored response.

        With ``last_layer_only`` the adapter captures the final text-attention
        layer through a hook and releases the remaining attention stacks. This
        keeps long-response attribution within GPU memory.
        """
        import torch

        self.load_model()
        response_ids = self.tokenizer(
            response, add_special_tokens=False, return_tensors="pt"
        )["input_ids"]
        full = dict(inputs)
        full["input_ids"] = torch.cat(
            [full["input_ids"], response_ids.to(full["input_ids"].device)], dim=-1
        )
        if "attention_mask" in full:
            full["attention_mask"] = torch.cat(
                [full["attention_mask"], torch.ones_like(response_ids).to(full["attention_mask"].device)],
                dim=-1,
            )
        if "mm_token_type_ids" in full:
            full["mm_token_type_ids"] = torch.cat(
                [full["mm_token_type_ids"], torch.zeros_like(response_ids).to(full["mm_token_type_ids"].device)],
                dim=-1,
            )
        pixel_dtype = self._pixel_dtype(torch)
        moved = {}
        for key, value in full.items():
            if not torch.is_tensor(value):
                moved[key] = torch.as_tensor(value)
                continue
            if key == "pixel_values":
                moved[key] = value.to(self.device, dtype=pixel_dtype)
            else:
                moved[key] = value.to(self.device)
        if self.key == "internvl":
            self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids(
                "<IMG_CONTEXT>"
            )
        if self.key == "internvl" and "image_flags" in moved:
            moved["image_flags"] = moved["image_flags"].cpu()

        forward_target = self.model
        if self.key == "internvl":
            # Bypass accelerate's top-level input hook: it moves image_flags
            # to the language device, while the connector output lives on a
            # different device. Submodule hooks still handle their own inputs.
            forward_target = getattr(self.model, "_old_forward", self.model)

        captured: Dict[str, Any] = {}
        hook = None
        if last_layer_only:
            candidates = self._text_attention_modules()
            if candidates:
                def _capture(_module, _inputs, output):
                    for item in output if isinstance(output, tuple) else ():
                        if torch.is_tensor(item) and item.dim() >= 4:
                            captured["attention"] = item
                            return
                module_name, module = candidates[-1]
                self.attention_module_name = module_name
                indexer = getattr(module, "indexer", None)
                self.attention_token_budget = int(getattr(indexer, "token_budget", -1) or -1)
                self.attention_compress_ratio = int(getattr(indexer, "compress_ratio", -1) or -1)
                hook = module.register_forward_hook(_capture)

        try:
            with torch.inference_mode():
                output = forward_target(
                    **moved,
                    output_attentions=not last_layer_only,
                    return_dict=True,
                    use_cache=False,
                )
        finally:
            if hook is not None:
                hook.remove()
        if last_layer_only:
            if "attention" not in captured:
                # Some model implementations omit attention weights when
                # output_attentions=False; retry with output_attentions=True
                # and keep only the final valid 4D attention tensor.
                logger.warning(
                    "%s: hook did not capture attention with output_attentions=False; "
                    "retrying with output_attentions=True",
                    self.key,
                )
                with torch.inference_mode():
                    output = forward_target(
                        **moved,
                        output_attentions=True,
                        return_dict=True,
                        use_cache=False,
                    )
                raw_attns = getattr(output, "attentions", None) or ()
                valid_attns = [
                    item for item in raw_attns
                    if torch.is_tensor(item) and item.dim() >= 4
                ]
                if not valid_attns:
                    raise ValueError("Final attention layer did not expose weights")
                captured["attention"] = valid_attns[-1]
            output.attentions = (captured["attention"],)
        return output

    def answer_logprobs(self, inputs: Dict[str, Any], answer: str) -> np.ndarray:
        """Teacher-forced log-probabilities of ``answer`` after the prompt.

        One forward pass over prompt + answer tokens without attention
        outputs; returns ``log P(y_t | y_<t, prompt)`` for every answer token.
        """
        self.load_model()
        answer_ids = self.tokenizer(
            answer, add_special_tokens=False, return_tensors="pt"
        )["input_ids"][0].tolist()
        if not answer_ids:
            raise ValueError("answer has no tokens")
        values = self.sequence_logprobs(inputs, answer_ids, grad=False)
        return values.detach().double().cpu().numpy()

    def _active_compressor(self) -> Any:
        compressor = self.visual_compressor
        return compressor if compressor is not None and compressor.active else None

    def _eos_ids(self) -> List[int]:
        ids: List[int] = []
        config = getattr(self.model, "generation_config", None)
        for source in (getattr(config, "eos_token_id", None), getattr(self.tokenizer, "eos_token_id", None)):
            if isinstance(source, int):
                ids.append(source)
            elif isinstance(source, (list, tuple)):
                ids.extend(int(v) for v in source)
        return sorted(set(ids))

    def sequence_logprobs(
        self,
        inputs: Dict[str, Any],
        target_ids: Sequence[int],
        *,
        grad: bool = False,
        return_entropy: bool = False,
    ) -> Any:
        """``log P(target_t | target_<t, prompt)`` as a float32 tensor.

        With ``grad`` the forward pass keeps the graph (policy-gradient
        training); otherwise it runs under ``inference_mode``.  Only the
        logits that predict target tokens are materialised.  With
        ``return_entropy`` also returns the entropy (nats) of each predictive
        distribution, as ``(logprobs, entropies)``.
        """
        import torch

        self.load_model()
        target = torch.as_tensor(list(target_ids), dtype=torch.long).reshape(1, -1)
        n_target = int(target.shape[-1])
        if n_target == 0:
            raise ValueError("target has no tokens")
        compressor = self._active_compressor()
        if compressor is not None:
            moved = self._to_device(dict(inputs), torch)
            context = torch.enable_grad() if grad else torch.inference_mode()
            with context:
                predicting = compressor.target_logits(moved, target[0].tolist(), grad=grad)
                return self._target_logprobs(predicting, target, return_entropy)
        full = append_input_tokens(inputs, target[0].tolist())
        prompt_len = int(torch.as_tensor(inputs["input_ids"]).shape[-1])
        moved = self._to_device(full, torch)
        forward_target = self.model
        if self.key == "internvl":
            forward_target = getattr(self.model, "_old_forward", self.model)
        kwargs = dict(return_dict=True, use_cache=False)
        context = torch.enable_grad() if grad else torch.inference_mode()
        with context:
            try:
                output = forward_target(**moved, logits_to_keep=n_target + 1, **kwargs)
            except TypeError as exc:
                if "logits_to_keep" not in str(exc):
                    raise
                output = forward_target(**moved, **kwargs)
            logits = output.logits[0]
            # The logit at position p predicts token p + 1; the last
            # n_target + 1 positions end with the final target token, whose
            # logit is unused.
            start = logits.shape[0] - (n_target + 1)
            if logits.shape[0] == prompt_len + n_target:
                start = prompt_len - 1
            predicting = logits[start: start + n_target].float()
            return self._target_logprobs(predicting, target, return_entropy)

    def _target_logprobs(self, predicting: Any, target: Any, return_entropy: bool) -> Any:
        import torch

        placeholders = self.multimodal_placeholder_ids()
        if placeholders:
            if set(placeholders) & set(int(v) for v in target[0].tolist()):
                raise ValueError("target contains an image/video placeholder token")
            # Same support as generation, which suppresses placeholders.
            index = torch.as_tensor(placeholders, device=predicting.device)
            predicting = predicting.index_fill(-1, index, float("-inf"))
        log_probs = torch.log_softmax(predicting, dim=-1)
        values = log_probs.gather(-1, target[0].to(log_probs.device)[:, None])[:, 0]
        if not return_entropy:
            return values
        probs = log_probs.exp()
        entropy = -(probs * torch.where(probs > 0, log_probs, torch.zeros_like(log_probs))).sum(-1)
        return values, entropy

    def multimodal_placeholder_ids(self) -> List[int]:
        """Token ids that stand for image/video features (never generated)."""
        ids: List[int] = []
        sources = [self.tokenizer, getattr(self.model, "config", None)]
        names = (
            "image_token_id", "video_token_id", "image_token_index",
            "video_token_index", "context_image_token_id", "audio_token_id",
        )
        for source in sources:
            if source is None:
                continue
            for name in names:
                value = getattr(source, name, None)
                if isinstance(value, int) and value >= 0:
                    ids.append(int(value))
        vocab = getattr(getattr(self.model, "config", None), "vocab_size", None)
        text_vocab = getattr(getattr(getattr(self.model, "config", None), "text_config", None), "vocab_size", None)
        limit = text_vocab or vocab
        return sorted({v for v in ids if limit is None or v < int(limit)})

    def _to_device(self, inputs: Dict[str, Any], torch_mod: Any) -> Dict[str, Any]:
        """Move processor outputs to the model device (pixel values in its dtype)."""
        pixel_dtype = self._pixel_dtype(torch_mod)
        moved: Dict[str, Any] = {}
        for key, value in inputs.items():
            if not torch_mod.is_tensor(value):
                moved[key] = torch_mod.as_tensor(value)
            elif key == "pixel_values":
                moved[key] = value.to(self.device, dtype=pixel_dtype)
            else:
                moved[key] = value.to(self.device)
        if self.key == "internvl":
            self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids(
                "<IMG_CONTEXT>"
            )
            if "image_flags" in moved:
                moved["image_flags"] = moved["image_flags"].cpu()
        return moved

    def forward_with_attentions(self, inputs: Dict[str, Any]) -> Any:
        import torch

        self.load_model()
        pixel_dtype = self._pixel_dtype(torch)
        moved = {}
        for key, value in inputs.items():
            if not torch.is_tensor(value):
                moved[key] = torch.as_tensor(value)
                continue
            if key == "pixel_values":
                moved[key] = value.to(self.device, dtype=pixel_dtype)
            else:
                moved[key] = value.to(self.device)
        if self.key == "internvl" and "image_flags" in moved:
            moved["image_flags"] = moved["image_flags"].cpu()
        forward_target = self.model
        if self.key == "internvl":
            forward_target = getattr(self.model, "_old_forward", self.model)
        with torch.inference_mode():
            return forward_target(
                **moved,
                output_attentions=True,
                return_dict=True,
                use_cache=False,
            )


# ---------------------------------------------------------------------------
# PLE offloading (Qwen4)
# ---------------------------------------------------------------------------

PLE_TABLE_SUFFIX = "ple_embedding.ngram_embedding"


def ple_offload_device_map(
    loader: Any, target: str, *, dtype: Any, max_memory: Optional[Dict[Any, str]] = None,
    trust_remote_code: bool = False,
) -> tuple[Dict[str, Any], List[str]]:
    """A GPU device map with Qwen4's PLE n-gram embedding tables on the CPU.

    The tables are hashed n-gram lookups: few rows are read per token, so a
    lookup in CPU memory is cheap, while the table of Qwen4-35B-A3B is about
    41 GB in bf16, against 71 GB for the rest of the model.  The other modules
    are placed over the GPUs without counting the tables.
    """
    import torch
    from accelerate import infer_auto_device_map
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(target, trust_remote_code=trust_remote_code)
    # Not accelerate's init_empty_weights: it allocates each tensor in RAM first.
    with torch.device("meta"):
        meta = loader.from_config(config, trust_remote_code=trust_remote_code)
    tables = [name for name, _ in meta.named_modules() if name.endswith(PLE_TABLE_SUFFIX)]
    if not tables:
        raise ValueError("--ple-offload: the model has no PLE n-gram embedding tables")
    for name in tables:
        parent, _, child = name.rpartition(".")
        with torch.device("meta"):
            setattr(meta.get_submodule(parent), child, torch.nn.Embedding(1, 1))
    device_map = dict(infer_auto_device_map(
        meta, max_memory=max_memory, dtype=dtype,
        no_split_module_classes=list(getattr(meta, "_no_split_modules", None) or []),
    ))
    if any(v in ("cpu", "disk") for v in device_map.values()):
        raise ValueError("--ple-offload: the model does not fit on the GPUs even without the PLE tables")
    device_map.update({name: "cpu" for name in tables})
    return device_map, tables


def keep_on_cpu(model: Any, names: Sequence[str]) -> int:
    """Make CPU-mapped modules run on the CPU instead of being copied to a GPU
    at every forward (accelerate's offload); returns their size in bytes.

    Qwen4's n-gram embedding moves its ids to the table's device and the
    result back, so the table can stay in CPU memory.
    """
    import torch
    from accelerate.hooks import AlignDevicesHook, SequentialHook, remove_hook_from_module

    total = 0
    for name in names:
        module = model.get_submodule(name)
        hook = getattr(module, "_hf_hook", None)
        hooks = hook.hooks if isinstance(hook, SequentialHook) else [hook]
        weight = None
        for item in hooks:
            if isinstance(item, AlignDevicesHook) and item.offload and item.weights_map is not None:
                weight = item.weights_map["weight"]
        if weight is None:
            weight = module.weight
        remove_hook_from_module(module)
        module.weight = torch.nn.Parameter(weight.detach().to("cpu"), requires_grad=False)
        total += module.weight.numel() * module.weight.element_size()
    return total
