#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Probe a model's architecture before InfoZoom uses it (meant for Qwen4).

Answers, from the checkpoint itself, the questions the info-gain and
post-training plans depend on:

* layer types: which decoder layers have an attention matrix (full, sliding
  or sparse attention; the white-box hook needs one) and which are linear
  attention (no attention map); for sparse attention, the indexer budget
  below which it is effectively dense;
* mixture of experts: number of experts, active experts per token;
* per-layer embeddings (PLE / AltUp style lookups): present or not;
* processor: image-processor class, pixel/patch options, whether the chat
  template takes ``enable_thinking``, and the image tokens for one and for two
  images (two are needed by ``info-gain``);
* optional (``--instantiate``): the module tree on the meta device (no
  weights, no GPU memory): parameter counts, expert share, and the attention
  module the white-box hook would capture.

Example:
    python scripts/probe_model_architecture.py --model-key qwen4 --instantiate \
        --output data/experiments/probes/qwen4_architecture.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infozoom.adapter import (  # noqa: E402
    MODEL_SPECS,
    PLE_TABLE_SUFFIX,
    ModelAdapter,
)

PLE_PATTERN = re.compile(r"per_layer|(^|_)ple(_|$)|altup|laurel", re.IGNORECASE)
EXPERT_PATTERN = re.compile(r"(^|\.)experts(\.|$)")
MOE_KEYS = (
    "num_experts", "num_local_experts", "n_routed_experts", "num_experts_per_tok",
    "moe_intermediate_size", "shared_expert_intermediate_size", "n_shared_experts",
    "decoder_sparse_step", "mlp_only_layers",
)
ATTENTION_KEYS = (
    "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
    "hidden_size", "full_attention_interval", "sliding_window", "max_position_embeddings",
    "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
    "linear_value_head_dim", "linear_conv_kernel_dim", "rope_scaling",
)
SPARSE_ATTENTION_KEYS = (
    "indexer_budget", "indexer_compress_ratio", "indexer_n_heads",
    "indexer_kv_heads", "indexer_head_dim",
)
PLE_KEYS = (
    "ple_layer_ids", "ple_embed_dim", "ple_conv_kernel_size", "ngram_size",
    "heads_per_ngram", "ngram_vocab_size_base", "hidden_size_per_layer_input",
    "vocab_size_per_layer_input",
)
# Layer kinds without an attention matrix (recurrent / linear mixers).
LINEAR_LAYER_PATTERN = re.compile(r"linear|mamba|delta|recurrent|ssm", re.IGNORECASE)


def flatten(data: Any, prefix: str = "") -> Dict[str, Any]:
    """Flatten nested config dicts to dotted keys."""
    out: Dict[str, Any] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                out.update(flatten(value, name))
            else:
                out[name] = value
    return out


def _text_section(config: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    for key in ("text_config", "language_config", "llm_config"):
        if isinstance(config.get(key), dict):
            return key, config[key]
    return "", config


def layer_types(text: Dict[str, Any]) -> Optional[List[str]]:
    """Per-layer attention kinds from ``layer_types`` or a full-attention interval."""
    explicit = text.get("layer_types")
    if isinstance(explicit, list) and explicit:
        return [str(v) for v in explicit]
    n_layers = text.get("num_hidden_layers")
    interval = text.get("full_attention_interval")
    if isinstance(n_layers, int) and isinstance(interval, int) and interval > 0:
        return [
            "full_attention" if (index + 1) % interval == 0 else "linear_attention"
            for index in range(n_layers)
        ]
    return None


def summarize_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Architecture facts from a config dict (``PretrainedConfig.to_dict()``)."""
    section, text = _text_section(config)
    flat = flatten(config)
    types = layer_types(text)
    summary: Dict[str, Any] = {
        "architectures": config.get("architectures"),
        "model_type": config.get("model_type"),
        "text_section": section or "(top level)",
        "text_model_type": text.get("model_type"),
        "vision_model_type": (config.get("vision_config") or {}).get("model_type")
        if isinstance(config.get("vision_config"), dict) else None,
        "image_token_id": config.get("image_token_id", text.get("image_token_id")),
        "attention": {k: text[k] for k in ATTENTION_KEYS if k in text},
        "moe": {k: text[k] for k in MOE_KEYS if k in text},
    }
    if types is not None:
        counts = Counter(types)
        # Every non-linear kind (full, sliding, sparse) has an attention matrix.
        attention = [i for i, t in enumerate(types) if not LINEAR_LAYER_PATTERN.search(t)]
        # transformers 5.18 renamed qwen_sparse_attention to indexed_attention.
        sparse = [i for i in attention if re.search(r"sparse|indexed", types[i], re.IGNORECASE)]
        summary["layer_types"] = {
            "counts": dict(counts),
            "attention_layers": attention,
            "sparse_attention_layers": sparse,
            "last_attention_layer": attention[-1] if attention else None,
            "last_attention_layer_type": types[attention[-1]] if attention else None,
        }
    sparse_cfg = {k: text[k] for k in SPARSE_ATTENTION_KEYS if k in text}
    if sparse_cfg:
        # The indexer keeps every complete block that fits its budget plus the
        # incomplete tail, so sequences shorter than budget + ratio are dense.
        budget = sparse_cfg.get("indexer_budget")
        ratio = sparse_cfg.get("indexer_compress_ratio")
        sparse_cfg["effectively_dense_below_tokens"] = (
            budget + ratio if isinstance(budget, int) and isinstance(ratio, int) else budget
        )
        summary["sparse_attention"] = sparse_cfg
    ple_cfg = {k: text[k] for k in PLE_KEYS if k in text}
    summary["per_layer_embedding"] = ple_cfg
    ple_keys = sorted(k for k in flat if PLE_PATTERN.search(k.split(".")[-1]))
    summary["per_layer_embedding_config_keys"] = ple_keys
    if "ple_layer_ids" in text:
        has_ple = bool(text.get("ple_layer_ids"))
    else:
        has_ple = bool(ple_keys)
    summary["has_per_layer_embeddings_in_config"] = has_ple
    return summary


def summarize_modules(named_modules: Iterable[Tuple[str, Any]], named_parameters: Iterable[Tuple[str, Any]]) -> Dict[str, Any]:
    """Module tree facts from a (meta-device) model."""
    type_counts: Counter = Counter()
    ple_modules: List[str] = []
    for name, module in named_modules:
        type_counts[type(module).__name__] += 1
        if name and PLE_PATTERN.search(name.split(".")[-1]):
            ple_modules.append(name)
    total = expert = vision = table = 0
    for name, param in named_parameters:
        count = int(param.numel())
        total += count
        lower = name.lower()
        if EXPERT_PATTERN.search(lower):
            expert += count
        if "visual" in lower or "vision" in lower:
            vision += count
        if f"{PLE_TABLE_SUFFIX}." in lower:
            table += count
    attention_types = {k: v for k, v in type_counts.items() if "Attention" in k}
    linear_like = {
        k: v for k, v in type_counts.items()
        if re.search(r"DeltaNet|Linear.*Attn|Mamba|GatedDelta|LinearAttention", k)
    }
    return {
        "parameters_total": total,
        "parameters_experts": expert,
        "parameters_vision": vision,
        "parameters_ple_tables": table,
        # --ple-offload keeps the PLE lookup tables in CPU memory.
        "bf16_gb_on_gpu": round((total - table) * 2 / 1e9, 1),
        "bf16_gb_ple_tables_in_ram": round(table * 2 / 1e9, 1),
        "attention_module_types": attention_types,
        "linear_attention_module_types": linear_like,
        "per_layer_embedding_modules": ple_modules[:20],
        "has_per_layer_embedding_modules": bool(ple_modules),
    }


def active_parameter_estimate(modules: Dict[str, Any], moe: Dict[str, Any]) -> Optional[int]:
    """Parameters used per token: non-expert params + routed share of experts.

    PLE tables are lookups (a few rows per token) and are not counted.
    """
    n_experts = moe.get("num_experts") or moe.get("num_local_experts") or moe.get("n_routed_experts")
    top_k = moe.get("num_experts_per_tok")
    if not n_experts or not top_k or not modules.get("parameters_experts"):
        return None
    dense = (
        modules["parameters_total"] - modules["parameters_experts"]
        - modules.get("parameters_ple_tables", 0)
    )
    return int(dense + modules["parameters_experts"] * float(top_k) / float(n_experts))


def probe_processor(adapter: ModelAdapter, image_token_id: Optional[int]) -> Dict[str, Any]:
    from PIL import Image

    adapter.load_processor()
    processor = adapter.processor
    image_processor = getattr(processor, "image_processor", None)
    template = getattr(processor, "chat_template", None) or getattr(adapter.tokenizer, "chat_template", None) or ""
    info: Dict[str, Any] = {
        "processor_class": type(processor).__name__,
        "image_processor_class": type(image_processor).__name__ if image_processor else None,
        "image_processor_options": {
            name: getattr(image_processor, name)
            for name in ("min_pixels", "max_pixels", "size", "patch_size", "merge_size", "temporal_patch_size")
            if image_processor is not None and hasattr(image_processor, name)
        },
        "chat_template_mentions_enable_thinking": "enable_thinking" in str(template),
    }
    token_id = image_token_id
    if token_id is None:
        token_id = getattr(adapter.tokenizer, "image_token_id", None)
    image = Image.new("RGB", (1024, 768), (120, 130, 140))
    crop = Image.new("RGB", (400, 300), (60, 70, 80))
    for label, images in (("one_image", [image]), ("two_images", [image, crop])):
        try:
            inputs = adapter.build_inputs(images, "Where was this photo taken?")
        except Exception as exc:  # noqa: BLE001 - report, do not stop the probe
            info[label] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        ids = inputs["input_ids"]
        flat = [int(v) for v in (ids.reshape(-1).tolist() if hasattr(ids, "reshape") else ids)]
        info[label] = {
            "prompt_tokens": len(flat),
            "image_tokens": flat.count(int(token_id)) if token_id is not None else None,
            "budget_source": adapter.image_token_budget_source,
            "has_mm_token_type_ids": inputs.get("mm_token_type_ids") is not None,
        }
        # 1024x768 exceeds the study budget at native size, so more image
        # tokens than budgeted means the processor ignored the pixel limits.
        n_image = info[label]["image_tokens"]
        budget = int(adapter.spec["image_token_budget"]) * len(images)
        if n_image is not None and adapter.key.startswith("qwen"):
            info[label]["within_image_budget"] = 0 < n_image <= budget
    return info


def instantiate_meta(adapter: ModelAdapter) -> Dict[str, Any]:
    """Build the model on the meta device and inspect it (no weights read)."""
    import transformers
    import torch
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(adapter.load_target, trust_remote_code=adapter.spec["trust_remote_code"])
    loader = getattr(transformers, adapter.spec["loader"])
    # Not accelerate's init_empty_weights: it allocates each tensor in RAM
    # first, and Qwen4's PLE table alone is tens of GB.
    with torch.device("meta"):
        model = loader.from_config(config, trust_remote_code=adapter.spec["trust_remote_code"])
    adapter.model = model
    attention = adapter._text_attention_modules()
    adapter.model = None
    info = summarize_modules(model.named_modules(), model.named_parameters())
    info["hooked_text_attention_modules"] = len(attention)
    info["hooked_last_module"] = attention[-1][0] if attention else None
    info["hooked_last_module_type"] = type(attention[-1][1]).__name__ if attention else None
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-key", default="qwen4", choices=sorted(MODEL_SPECS))
    parser.add_argument("--model", default=None, help="Checkpoint path (default: the adapter spec path)")
    parser.add_argument("--instantiate", action="store_true", help="Also build the module tree on the meta device")
    parser.add_argument("--skip-processor", action="store_true")
    parser.add_argument("--output", default=None, help="Write the report JSON here")
    args = parser.parse_args()

    from transformers import AutoConfig

    adapter = ModelAdapter(args.model_key, model_path=args.model)
    config = AutoConfig.from_pretrained(adapter.load_target, trust_remote_code=adapter.spec["trust_remote_code"])
    report: Dict[str, Any] = {
        "model_key": args.model_key,
        "load_target": adapter.load_target,
        "spec_architecture": adapter.architecture,
        "config": summarize_config(config.to_dict()),
    }
    if not args.skip_processor:
        report["processor"] = probe_processor(adapter, report["config"].get("image_token_id"))
    if args.instantiate:
        modules = instantiate_meta(adapter)
        modules["parameters_active_estimate"] = active_parameter_estimate(modules, report["config"]["moe"])
        report["modules"] = modules

    text = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
