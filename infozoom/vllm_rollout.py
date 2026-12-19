"""Zoom rollouts on a vLLM server, for GRPO on two machines.

The trainer (HF model and LoRA, ``infozoom.policy.HFPolicy``) keeps the
gradient step and the Delta-SI scoring.  Sampling, the bulk of a GRPO step,
moves to a ``vllm serve`` instance of the same base model:

* :class:`VLLMRolloutPolicy` implements the environment's policy interface
  (``build_chat_inputs`` / ``generate_ids`` / ``decode``) over the
  OpenAI-compatible chat API.  Images go as lossless PNG data URLs with the
  same image budget as the trainer (``mm_processor_kwargs``).  It returns the
  sampled token ids and their log-probabilities under the server's model, so
  the trainer can replay exactly those tokens.  It is thread-safe: all
  episodes of a step run concurrently and the server batches them.
* :class:`LoRASync` saves the trainer's LoRA, optionally copies it to the
  server's file system, and hot-loads it under a new name
  (``/v1/load_lora_adapter``; the server needs
  ``VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`` and ``--enable-lora``).

Two engines never give identical probabilities (kernels, batch order,
quantisation), and with ``sync_every > 1`` the sampler also lags the
trainer.  ``grpo.grpo_token_loss`` therefore weights each token by the
truncated importance ratio ``min(pi_train / pi_vllm, tis_cap)`` (Yao et al.,
2025, "Your efficient RL framework secretly brings you off-policy RL
training").

:func:`probe` checks a server before a run: prompt-token agreement with the
trainer's processor on one- and two-image turns, returned ids and
log-probs, EOS handling, LoRA hot-loading, and optionally the log-prob gap
to the HF model.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------

class VLLMClient:
    """Minimal client for the endpoints a rollout needs."""

    def __init__(self, base_url: str, *, timeout: float = 600.0, retries: int = 3,
                 api_key: Optional[str] = None) -> None:
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.timeout = float(timeout)
        self.retries = max(int(retries), 1)
        self.api_key = api_key

    def _request(self, path: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        error: Optional[Exception] = None
        for attempt in range(self.retries):
            request = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers,
                                             method="GET" if payload is None else "POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = response.read().decode("utf-8")
                try:
                    return json.loads(body)
                except ValueError:
                    return body
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                # A rejected request (4xx) is not retried: it would fail again.
                if 400 <= exc.code < 500:
                    raise RuntimeError(f"vLLM {path}: HTTP {exc.code}: {detail}") from exc
                error = RuntimeError(f"HTTP {exc.code}: {detail}")
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                error = exc
            time.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f"vLLM {path} failed after {self.retries} attempts: {error}")

    def models(self) -> List[str]:
        return [str(m["id"]) for m in self._request("/models").get("data", [])]

    def chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("/chat/completions", payload)

    def load_lora(self, name: str, path: str) -> None:
        self._request("/load_lora_adapter", {"lora_name": name, "lora_path": path})

    def unload_lora(self, name: str) -> None:
        self._request("/unload_lora_adapter", {"lora_name": name})


_URLS: Dict[int, tuple] = {}     # id(image) -> (weak reference, data URL)
_URLS_LOCK = threading.Lock()


def image_data_url(image: Any) -> str:
    """Lossless PNG data URL: the server decodes exactly the trainer's pixels.

    Cached per image object (until it is garbage-collected), so a photo is
    encoded once per step, not once per turn of every episode.
    """
    key = id(image)
    with _URLS_LOCK:
        entry = _URLS.get(key)
    if entry is not None and entry[0]() is image:
        return entry[1]
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    with _URLS_LOCK:
        _URLS[key] = (weakref.ref(image), url)
    weakref.finalize(image, _URLS.pop, key, None)
    return url


def openai_messages(messages: Sequence[Dict[str, Any]], images: Sequence[Any]) -> List[Dict[str, Any]]:
    """HF chat messages with image slots -> OpenAI messages with image URLs."""
    queue = list(images)
    out: List[Dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            out.append({"role": message["role"], "content": content})
            continue
        parts = []
        for part in content:
            if part.get("type") == "image":
                if not queue:
                    raise ValueError("more image slots than images")
                parts.append({"type": "image_url", "image_url": {"url": image_data_url(queue.pop(0))}})
            else:
                parts.append({"type": "text", "text": part.get("text", "")})
        out.append({"role": message["role"], "content": parts})
    if queue:
        raise ValueError(f"{len(queue)} images left over after filling the image slots")
    return out


def _token_id(token: str) -> int:
    if not token.startswith("token_id:"):
        raise ValueError(f"expected 'token_id:N' tokens (return_tokens_as_token_ids), got {token!r}")
    return int(token.split(":", 1)[1])


def parse_choice(choice: Dict[str, Any]) -> Dict[str, Any]:
    """Token ids and their log-probs from one chat completion choice."""
    content = (choice.get("logprobs") or {}).get("content") or []
    logprobs = [float(entry["logprob"]) for entry in content]
    ids = choice.get("token_ids")
    if ids is None:
        ids = [_token_id(entry["token"]) for entry in content]
    ids = [int(v) for v in ids]
    if len(ids) != len(logprobs):
        raise ValueError(f"{len(ids)} token ids but {len(logprobs)} log-probs")
    return {"ids": ids, "logprobs": logprobs, "finish_reason": choice.get("finish_reason")}


# ---------------------------------------------------------------------------
# Policy interface
# ---------------------------------------------------------------------------

class VLLMRolloutPolicy:
    """Environment policy that samples on a vLLM server.

    ``tokenizer`` (the trainer's) decodes replies.  ``eos_ids`` stop
    generation and ``suppress_ids`` (image placeholders) are banned, as in the
    HF policy.  Sampling uses only temperature and top-p: every other
    sampling parameter is set to neutral explicitly, so the checkpoint's
    generation defaults never apply.
    """

    thread_safe = True

    def __init__(
        self,
        client: VLLMClient,
        *,
        model: str,
        tokenizer: Any,
        eos_ids: Sequence[int],
        suppress_ids: Sequence[int] = (),
        mm_processor_kwargs: Optional[Dict[str, Any]] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.client = client
        self.base_model = model
        self.model_name = model          # the base, or the last synced LoRA
        self.tokenizer = tokenizer
        self.eos_ids = sorted({int(v) for v in eos_ids})
        self.suppress_ids = sorted({int(v) for v in suppress_ids})
        self.mm_processor_kwargs = dict(mm_processor_kwargs or {})
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self._local = threading.local()

    @classmethod
    def for_policy(cls, policy: Any, client: VLLMClient, *, model: Optional[str] = None) -> "VLLMRolloutPolicy":
        """Settings taken from the trainer's HF policy (model loaded)."""
        from infozoom.input_spec import chat_template_kwargs, image_budget_kwargs

        adapter = policy.adapter
        adapter.load_processor()
        image_processor = getattr(adapter.processor, "image_processor", None)
        patch = int(getattr(image_processor, "patch_size", 16) or 16)
        merge = int(getattr(image_processor, "merge_size", 2) or 2)
        if model is None:
            served = client.models()
            if not served:
                raise RuntimeError("the vLLM server serves no model")
            model = served[0]
        return cls(
            client, model=model, tokenizer=adapter.tokenizer, eos_ids=adapter._eos_ids(),
            suppress_ids=adapter.multimodal_placeholder_ids(),
            mm_processor_kwargs=image_budget_kwargs(adapter.key, patch_size=patch, merge_size=merge),
            chat_template_kwargs=chat_template_kwargs(adapter.key),
        )

    # -- env interface -------------------------------------------------------
    def build_chat_inputs(self, messages: List[Dict[str, Any]], images: Sequence[Any]) -> Dict[str, Any]:
        return {"messages": openai_messages(messages, images)}

    def request(self, inputs: Dict[str, Any], *, max_new_tokens: int, temperature: float = 0.0,
                top_p: float = 1.0) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": inputs["messages"],
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p) if float(temperature) > 0 else 1.0,
            "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0,
            "presence_penalty": 0.0, "frequency_penalty": 0.0, "n": 1,
            "logprobs": True, "top_logprobs": 0,
            "return_tokens_as_token_ids": True, "return_token_ids": True,
            "skip_special_tokens": False,
            "stop_token_ids": self.eos_ids,
            "add_generation_prompt": True,
        }
        if self.suppress_ids:
            payload["logit_bias"] = {str(i): -100 for i in self.suppress_ids}
        if self.mm_processor_kwargs:
            payload["mm_processor_kwargs"] = self.mm_processor_kwargs
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs
        data = self.client.chat(payload)
        out = parse_choice(data["choices"][0])
        out["prompt_tokens"] = int((data.get("usage") or {}).get("prompt_tokens") or 0)
        out["prompt_token_ids"] = data.get("prompt_token_ids")
        return out

    def generate_ids(self, inputs: Dict[str, Any], *, max_new_tokens: int, temperature: float = 0.0,
                     top_p: float = 1.0, **_: Any) -> List[int]:
        out = self.request(inputs, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        self._local.logprobs = out["logprobs"]
        self._local.prompt_tokens = out["prompt_tokens"]
        return out["ids"]

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True).strip()

    @property
    def last_prompt_tokens(self) -> int:
        return int(getattr(self._local, "prompt_tokens", 0) or 0)

    @property
    def last_logprobs(self) -> Optional[List[float]]:
        """Server log-probs of this thread's last sampled tokens."""
        return getattr(self._local, "logprobs", None)

    def eval_mode(self) -> None:  # the trainer's interface; nothing to do here
        return None


# ---------------------------------------------------------------------------
# LoRA hot-loading
# ---------------------------------------------------------------------------

class LoRASync:
    """Push the trainer's LoRA to the vLLM server under a fresh name.

    The adapter is saved under ``local_dir``.  ``remote_dir`` is where the
    server sees that directory (a shared file system; default: the same
    path).  ``command`` copies it there when there is no shared file system,
    e.g. ``rsync -a {local}/ gpu4090:{remote}/``.  Only the ``keep`` newest
    adapters stay on disk and loaded on the server.
    """

    def __init__(self, client: VLLMClient, rollout: VLLMRolloutPolicy, *, local_dir: str | Path,
                 remote_dir: Optional[str] = None, command: Optional[str] = None, keep: int = 2) -> None:
        self.client = client
        self.rollout = rollout
        # The server resolves the path itself: a relative one would be read
        # against the server's working directory.
        self.local_dir = Path(local_dir).resolve()
        self.remote_dir = (remote_dir or str(self.local_dir)).rstrip("/\\")
        self.command = command
        self.keep = max(int(keep), 1)
        self.pushed: List[tuple[str, Path]] = []

    def push(self, policy: Any, step: int) -> str:
        name = f"infozoom-step{int(step):06d}"
        local = self.local_dir / name
        policy.save(local)
        remote = f"{self.remote_dir}/{name}"
        if self.command:
            subprocess.run(self.command.format(local=local.as_posix(), remote=remote),
                           shell=True, check=True)
        self.client.load_lora(name, remote)
        self.rollout.model_name = name
        self.pushed.append((name, local))
        while len(self.pushed) > self.keep:
            old_name, old_local = self.pushed.pop(0)
            try:
                self.client.unload_lora(old_name)
            except RuntimeError as exc:
                logger.warning("could not unload LoRA %s: %s", old_name, exc)
            shutil.rmtree(old_local, ignore_errors=True)
        return name


# ---------------------------------------------------------------------------
# Server check
# ---------------------------------------------------------------------------

def _test_image(seed: int = 0) -> Any:
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    pixels = (rng.random((48, 64, 3)) * 255).astype("uint8")
    return Image.fromarray(pixels).resize((1024, 768), Image.NEAREST)


def probe(
    adapter: Any,
    client: VLLMClient,
    *,
    model: Optional[str] = None,
    lora_path: Optional[str] = None,
    image: Any = None,
    compare_logprobs: bool = False,
    max_new_tokens: int = 32,
) -> Dict[str, Any]:
    """Check that a server can stand in for the trainer's sampler.

    ``adapter`` needs only its processor, unless ``compare_logprobs`` (then
    the HF model is loaded and scores the server's samples).
    """
    from infozoom import protocol
    from infozoom.input_spec import chat_template_kwargs, image_budget_kwargs

    report: Dict[str, Any] = {"checks": {}}
    checks = report["checks"]
    served = client.models()
    report["served_models"] = served
    model = model or (served[0] if served else None)
    checks["model_served"] = model in served
    if not checks["model_served"]:
        report["ok"] = False
        return report

    adapter.load_processor()
    tokenizer = adapter.tokenizer
    image_processor = getattr(adapter.processor, "image_processor", None)
    patch = int(getattr(image_processor, "patch_size", 16) or 16)
    merge = int(getattr(image_processor, "merge_size", 2) or 2)
    eos = _eos_from_files(adapter)
    rollout = VLLMRolloutPolicy(
        client, model=model, tokenizer=tokenizer, eos_ids=eos,
        suppress_ids=_placeholder_ids(adapter),
        mm_processor_kwargs=image_budget_kwargs(adapter.key, patch_size=patch, merge_size=merge),
        chat_template_kwargs=chat_template_kwargs(adapter.key),
    )
    image = image if image is not None else _test_image()
    crop = image.crop((0, 0, image.width // 2, image.height // 2))
    first = [protocol.first_user_message(protocol.agent_prompt(3) + "\nIn which country was the photo taken?")]
    second = first + [
        protocol.text_message("assistant", "<zoom>[0.0, 0.0, 0.5, 0.5]</zoom>"),
        protocol.observation_message((0.0, 0.0, 0.5, 0.5), 2),
    ]
    turns = report["turns"] = []
    samples = []
    for messages, images in ((first, [image]), (second, [image, crop])):
        hf_inputs = adapter.build_chat_inputs(messages, images)
        hf_ids = [int(v) for v in hf_inputs["input_ids"][0].tolist()]
        out = rollout.request(rollout.build_chat_inputs(messages, images),
                              max_new_tokens=max_new_tokens, temperature=1.0)
        server_ids = out.get("prompt_token_ids")
        row = {
            "images": len(images),
            "hf_prompt_tokens": len(hf_ids),
            "server_prompt_tokens": out["prompt_tokens"],
            "prompt_ids_equal": None if server_ids is None else list(map(int, server_ids)) == hf_ids,
            "generated": len(out["ids"]),
            "finish_reason": out["finish_reason"],
            "ends_with_eos": bool(out["ids"]) and out["ids"][-1] in eos,
            "text": rollout.decode(out["ids"])[:200],
        }
        turns.append(row)
        samples.append((hf_inputs, out))
    checks["prompt_tokens_match"] = all(t["hf_prompt_tokens"] == t["server_prompt_tokens"] for t in turns)
    checks["prompt_ids_match"] = all(t["prompt_ids_equal"] is not False for t in turns)
    checks["eos_kept_on_stop"] = all(t["ends_with_eos"] for t in turns if t["finish_reason"] == "stop")
    checks["logprobs_returned"] = all(len(o["ids"]) > 0 for _, o in samples)

    if lora_path and not Path(lora_path).is_absolute() and Path(lora_path).exists():
        lora_path = str(Path(lora_path).resolve())   # the server resolves paths itself
    if lora_path:
        name = "infozoom-probe"
        try:
            client.load_lora(name, lora_path)
            rollout.model_name = name
            out = rollout.request(rollout.build_chat_inputs(first, [image]), max_new_tokens=8)
            checks["lora_hot_load"] = len(out["ids"]) > 0
            client.unload_lora(name)
        except RuntimeError as exc:
            checks["lora_hot_load"] = False
            report["lora_error"] = str(exc)
        rollout.model_name = model

    if compare_logprobs:
        import numpy as np

        gaps = []
        for hf_inputs, out in samples:
            hf = adapter.sequence_logprobs(hf_inputs, out["ids"]).float().cpu().numpy()
            gaps.append(np.abs(hf - np.asarray(out["logprobs"])))
        gap = np.concatenate(gaps)
        report["logprob_gap"] = {"mean_abs": float(gap.mean()), "max_abs": float(gap.max()),
                                 "tokens": int(gap.size)}
    report["ok"] = all(bool(v) for v in checks.values())
    return report


def _eos_from_files(adapter: Any) -> List[int]:
    """EOS ids from the tokenizer and generation_config.json (no weights)."""
    ids = set()
    if getattr(adapter.tokenizer, "eos_token_id", None) is not None:
        ids.add(int(adapter.tokenizer.eos_token_id))
    try:
        from transformers import GenerationConfig

        eos = GenerationConfig.from_pretrained(adapter.load_target).eos_token_id
        ids.update([int(eos)] if isinstance(eos, int) else [int(v) for v in eos or []])
    except (OSError, ValueError):
        pass
    return sorted(ids)


def _placeholder_ids(adapter: Any) -> List[int]:
    """Image/video placeholder ids from the tokenizer and config (no weights)."""
    from transformers import AutoConfig

    try:
        config = AutoConfig.from_pretrained(adapter.load_target)
    except (OSError, ValueError):
        config = None
    ids = set()
    for source in (adapter.tokenizer, config):
        for name in ("image_token_id", "video_token_id"):
            value = getattr(source, name, None)
            if isinstance(value, int) and value >= 0:
                ids.add(value)
    return sorted(ids)


def cmd_vllm_probe(args) -> int:
    from infozoom.adapter import ModelAdapter
    from infozoom.adapter import resolve_model_key

    key = args.model_key or resolve_model_key(args.model)
    if not key:
        raise SystemExit(f"Could not resolve model key for {args.model}")
    adapter = ModelAdapter(key, model_path=args.model)
    image = None
    if args.image:
        from PIL import Image

        with Image.open(args.image) as source:
            image = source.convert("RGB")
    client = VLLMClient(args.vllm_url, timeout=args.vllm_timeout)
    report = probe(adapter, client, model=args.vllm_model, lora_path=args.lora, image=image,
                   compare_logprobs=args.compare_logprobs)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


def add_parser(sub: Any) -> None:
    p = sub.add_parser("vllm-probe", help="Check a vLLM server before vLLM rollouts")
    p.add_argument("--vllm-url", required=True, help="e.g. http://gpu4090:8000")
    p.add_argument("--vllm-model", default=None, help="Served base-model name (default: the first served)")
    p.add_argument("--model", required=True, help="Local model path (processor; HF model with --compare-logprobs)")
    p.add_argument("--model-key", default=None)
    p.add_argument("--lora", default=None, help="A LoRA directory as the server sees it, to test hot-loading")
    p.add_argument("--image", default=None, help="Test photo (default: a synthetic 1024x768 image)")
    p.add_argument("--compare-logprobs", action="store_true",
                   help="Load the HF model and report its log-prob gap to the server's samples")
    p.add_argument("--vllm-timeout", type=float, default=600.0)
    p.set_defaults(func=cmd_vllm_probe)
