# -*- coding: utf-8 -*-
"""Single source of truth for how an (image, prompt) pair becomes model input.

White-box grounding replays a stored response through a local HF model and is
only meaningful if the replay sees the same context the response was generated
from.  Behavioural inference (vLLM through the OpenAI-compatible API, or the
local HF provider) and white-box replay therefore all build their input here:

* message layout: one user turn, **image first, then the prompt text**;
* chat-template switches (thinking off for Qwen3.8 / Qwen4, low reasoning
  strength for Muse);
* the image-token budget from ``MODEL_SPECS`` (sent to vLLM as
  ``mm_processor_kwargs``, passed to the HF processor during replay).

Behavioural results record the prompt token count reported by the server and,
when the server returns them (vLLM ``return_token_ids``), a SHA-256 digest of
the prompt token IDs.  Replay compares both with its own prompt (see
:func:`prompt_token_check`), so any remaining difference is detected instead of
silently changing the attention context.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

# Bump when the layout, template switches or budget handling change.  It is
# stored in run_metadata and in white-box artifacts; resuming a result file
# written with another format reprocesses every image.
INPUT_FORMAT = "image_first_v1"

# Gemma 4's image processor (HF and vLLM) only accepts these soft-token
# budgets; any other value fails every request.
GEMMA4_IMAGE_TOKEN_BUDGETS = (70, 140, 280, 560, 1120)


def model_key_for(model: Optional[str]) -> Optional[str]:
    """Adapter key for a key, local path, hub id or served model name."""
    if not model:
        return None
    from infozoom.adapter import MODEL_SPECS, resolve_model_key

    value = str(model).strip()
    if value in MODEL_SPECS:
        return value
    key = resolve_model_key(value)
    if key:
        return key
    for candidate, spec in MODEL_SPECS.items():
        if value == str(spec["model_id"]):
            return candidate
    return None


def hf_messages(prompt: str, n_images: int = 1) -> List[Dict[str, Any]]:
    """Chat messages for HF processors; the PIL images are passed separately.

    ``n_images`` image slots come first (in the order the images are passed),
    then the prompt text.  Behavioural inference always uses one image.
    """
    if int(n_images) < 1:
        raise ValueError("n_images must be at least 1")
    content: List[Dict[str, Any]] = [{"type": "image"} for _ in range(int(n_images))]
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def openai_messages(prompt: str, image_url: str) -> List[Dict[str, Any]]:
    """Chat messages for OpenAI-compatible servers, in the same order."""
    return [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": prompt},
        ],
    }]


def chat_template_kwargs(model: Optional[str]) -> Dict[str, Any]:
    """Model-specific chat-template switches shared by generation and replay.

    Only models that resolve to a configured adapter key get switches.  A
    substring match on arbitrary names would also send these vLLM-specific
    fields to hosted APIs, which may reject the request.
    """
    key = model_key_for(model)
    if key == "muse":
        return {"reasoning_strength": "low"}
    if key in {"qwen38", "qwen4"}:
        return {"enable_thinking": False}
    return {}


def image_budget_env_var(key: str) -> str:
    """Environment variable that overrides one model's image-token budget."""
    return f"INFOZOOM_{key.upper()}_IMAGE_TOKEN_BUDGET"


def image_token_budget(model: Optional[str]) -> int:
    """Image-token budget for ``model`` (0 when unknown).

    ``MODEL_SPECS`` gives the default.  ``INFOZOOM_<KEY>_IMAGE_TOKEN_BUDGET``
    (e.g. ``INFOZOOM_GEMMA4_IMAGE_TOKEN_BUDGET=280`` on 24 GB GPUs) overrides it
    for generation and replay alike, so the two always see the same image
    tokens.  Set it in the environment of both runs.
    """
    import os

    key = model_key_for(model)
    if key is None:
        return 0
    from infozoom.adapter import MODEL_SPECS

    override = os.environ.get(image_budget_env_var(key), "").strip()
    if override:
        try:
            value = int(override)
        except ValueError:
            raise ValueError(
                f"{image_budget_env_var(key)} must be an integer, got {override!r}"
            ) from None
        if value <= 0:
            raise ValueError(f"{image_budget_env_var(key)} must be positive, got {override!r}")
        return validate_image_token_budget(key, value, source=image_budget_env_var(key))
    value = int(MODEL_SPECS[key].get("image_token_budget", 0) or 0)
    return validate_image_token_budget(key, value, source=f"MODEL_SPECS[{key!r}]")


def validate_image_token_budget(
    model: Optional[str], value: int, *, source: str = "image token budget"
) -> int:
    """Reject budgets the model's image processor does not support.

    Gemma 4 only accepts :data:`GEMMA4_IMAGE_TOKEN_BUDGETS`; HF raises during
    replay and vLLM rejects every request, so fail before the run starts.
    """
    value = int(value)
    if model_key_for(model) == "gemma4" and value not in GEMMA4_IMAGE_TOKEN_BUDGETS:
        allowed = ", ".join(str(v) for v in GEMMA4_IMAGE_TOKEN_BUDGETS)
        raise ValueError(
            f"{source}={value} is not supported by Gemma 4; use one of {allowed}"
        )
    return value


def image_budget_kwargs(
    model: Optional[str],
    *,
    patch_size: int = 16,
    merge_size: int = 2,
) -> Dict[str, Any]:
    """Processor kwargs that apply the configured image-token budget.

    The same values are passed to the HF processor during replay (wrapped in
    ``images_kwargs`` where the processor expects that) and sent to vLLM as
    ``mm_processor_kwargs`` during behavioural inference.
    """
    key = model_key_for(model)
    budget = image_token_budget(model)
    if key is None or budget <= 0:
        return {}
    if key == "gemma4":
        return {"max_soft_tokens": budget}
    if key in {"qwen3vl", "qwen38", "qwen4"}:
        # Qwen3-VL only honours max_pixels together with min_pixels.
        return {
            "min_pixels": 1,
            "max_pixels": budget * (int(patch_size) * int(merge_size)) ** 2,
        }
    if key == "muse":
        return {"max_image_tokens": budget}
    if key == "internvl":
        # Six dynamic tiles plus the thumbnail, 256 tokens per tile.
        return {"max_dynamic_patch": 6}
    return {"max_soft_tokens": budget}


def call_processor(processor: Any, *, templated: bool, **kwargs: Any) -> Any:
    """Call an HF processor on prompt text, as vLLM tokenizes chat prompts.

    A rendered chat template already contains the special tokens (Gemma's
    ``<bos>``); tokenizing it again with ``add_special_tokens=True`` prepends a
    second BOS that the vLLM-generated context never had.  ``templated=True``
    therefore passes ``add_special_tokens=False``.  Processors that reject the
    keyword are called without it.  Other ``TypeError``s propagate so callers
    can try the next image-budget spelling.
    """
    if not templated:
        return processor(**kwargs)
    try:
        return processor(**kwargs, add_special_tokens=False)
    except TypeError as exc:
        if "add_special_tokens" not in str(exc):
            raise
        return processor(**kwargs)


def prompt_ids_sha256(token_ids: Any) -> Optional[str]:
    """SHA-256 of a prompt's token IDs (comma-joined decimal), or ``None``.

    Accepts a list, a NumPy array or a torch tensor; a ``(1, L)`` batch is
    flattened.  vLLM's ``prompt_token_ids`` and the replay ``input_ids`` both
    hold the expanded prompt (text plus every image token), so equal digests
    mean the two contexts are token-for-token identical.
    """
    if token_ids is None:
        return None
    if hasattr(token_ids, "detach"):
        token_ids = token_ids.detach().cpu()
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    flat: List[int] = []

    def _walk(value: Any) -> None:
        if isinstance(value, (list, tuple)):
            for item in value:
                _walk(item)
        else:
            flat.append(int(value))

    _walk(token_ids)
    if not flat:
        return None
    payload = ",".join(str(v) for v in flat).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def prompt_token_check(
    expected: Optional[int],
    replay: int,
    *,
    expected_ids_sha256: Optional[str] = None,
    replay_ids_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare the generation prompt with the replay prompt.

    The length check needs the server-reported ``prompt_tokens``; the exact
    check also needs the digest of the server's prompt token IDs (recorded
    when vLLM honours ``return_token_ids``).  A match field is ``None`` when
    the generation side did not record it.  ``prompt_context_match`` is False
    if any recorded check fails, True if at least one passed and none failed.
    """
    tokens_match: Optional[bool] = None
    if expected is not None:
        tokens_match = int(expected) == int(replay)
    expected_digest = str(expected_ids_sha256 or "")
    replay_digest = str(replay_ids_sha256 or "")
    ids_match: Optional[bool] = None
    if expected_digest and replay_digest:
        ids_match = expected_digest == replay_digest
    recorded = [m for m in (tokens_match, ids_match) if m is not None]
    return {
        "prompt_tokens_expected": int(expected) if expected is not None else -1,
        "prompt_tokens_replay": int(replay),
        "prompt_tokens_match": tokens_match,
        "prompt_ids_sha256_expected": expected_digest,
        "prompt_ids_sha256_replay": replay_digest,
        "prompt_ids_match": ids_match,
        "prompt_context_match": all(recorded) if recorded else None,
    }
