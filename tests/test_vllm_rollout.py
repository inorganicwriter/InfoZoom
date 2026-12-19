# -*- coding: utf-8 -*-
"""vLLM rollouts against a local fake of the vLLM OpenAI server (no GPU)."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch

from infozoom import grpo, protocol, vllm_rollout
from infozoom.env import rollout
from infozoom.rewards import RewardConfig
from test_zoom import REPLIES, TinyPolicy, _fake_scorer, _photo, _samples


class FakeServer:
    """Samples from per-adapter logits (a TinyPolicy snapshot) like vLLM would."""

    def __init__(self):
        self.adapters = {"base": torch.zeros(2, 3)}
        self.requests = []
        self.unloaded = []
        self.generator = torch.Generator().manual_seed(1)
        self.lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, data):
                body = json.dumps(data).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                self._send(200, {"data": [{"id": "base"}]})

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                code, data = server.handle(self.path, body)
                self._send(code, data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def handle(self, path, body):
        if path.endswith("/load_lora_adapter"):
            if body["lora_name"] in self.adapters:
                return 400, {"error": "already loaded"}
            self.adapters[body["lora_name"]] = torch.load(f"{body['lora_path']}/logits.pt")
            return 200, {}
        if path.endswith("/unload_lora_adapter"):
            self.unloaded.append(body["lora_name"])
            self.adapters.pop(body["lora_name"])
            return 200, {}
        with self.lock:
            self.requests.append(body)
            n_images = sum(1 for m in body["messages"] if isinstance(m["content"], list)
                           for p in m["content"] if p["type"] == "image_url")
            logits = self.adapters[body["model"]][min(n_images - 1, 1)]
            logp = torch.log_softmax(logits, -1)
            token = int(torch.multinomial(logp.exp(), 1, generator=self.generator))
        return 200, {
            "choices": [{"finish_reason": "stop", "logprobs": {"content": [
                {"token": f"token_id:{token}", "logprob": float(logp[token])}]}}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 1},
        }

    def close(self):
        self.httpd.shutdown()


class Tok:
    def decode(self, ids, skip_special_tokens=True):
        return REPLIES[ids[0]]


class SavingPolicy(TinyPolicy):
    def save(self, directory):
        super().save(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.logits.detach().clone(), directory / "logits.pt")


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.close()


def _rollout_policy(server):
    client = vllm_rollout.VLLMClient(server.url, retries=1)
    return client, vllm_rollout.VLLMRolloutPolicy(
        client, model="base", tokenizer=Tok(), eos_ids=[7], suppress_ids=[5, 6],
        mm_processor_kwargs={"min_pixels": 1, "max_pixels": 100}, chat_template_kwargs={"enable_thinking": False},
    )


def test_request_payload_and_rollout_records_server_logprobs(server):
    _, policy = _rollout_policy(server)
    traj = rollout(policy, _photo(), "France", image_id="x", max_zooms=1)
    assert traj.turns and all(t.behavior_logprobs is not None for t in traj.turns)
    first = traj.turns[0]
    assert first.behavior_logprobs == [pytest.approx(math.log(1 / 3))] and first.prompt_tokens == 4
    payload = server.requests[0]
    assert payload["model"] == "base" and payload["temperature"] == 1.0
    # Neutral sampling apart from temperature / top-p; placeholders banned.
    assert (payload["top_k"], payload["min_p"], payload["repetition_penalty"]) == (-1, 0.0, 1.0)
    assert payload["stop_token_ids"] == [7] and payload["logit_bias"] == {"5": -100, "6": -100}
    assert payload["mm_processor_kwargs"]["max_pixels"] == 100
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    image = payload["messages"][0]["content"][0]
    assert image["type"] == "image_url" and image["image_url"]["url"].startswith("data:image/png;base64,")
    if traj.n_zooms:
        parts = [p for m in server.requests[1]["messages"] if isinstance(m["content"], list)
                 for p in m["content"] if p["type"] == "image_url"]
        assert len(parts) == 2


def test_image_encoding_is_cached_per_image():
    photo = _photo()
    url = vllm_rollout.image_data_url(photo)
    assert vllm_rollout.image_data_url(photo) is url
    assert vllm_rollout.image_data_url(photo.copy()) == url


def test_openai_messages_checks_image_slots():
    messages = [protocol.first_user_message("q")]
    with pytest.raises(ValueError, match="more image slots"):
        vllm_rollout.openai_messages(messages, [])
    with pytest.raises(ValueError, match="left over"):
        vllm_rollout.openai_messages(messages, [_photo(), _photo()])
    assert vllm_rollout.parse_choice(
        {"token_ids": [3, 4], "logprobs": {"content": [{"token": "a", "logprob": -1.0},
                                                       {"token": "b", "logprob": -2.0}]}})["ids"] == [3, 4]


def test_tis_weight_corrects_engine_mismatch():
    logp = torch.log(torch.tensor([0.5, 0.5, 0.5]))
    same = grpo.grpo_token_loss(logp, logp, 1.0, behavior_logp=logp.tolist())
    assert same["tis"].tolist() == pytest.approx([1.0, 1.0, 1.0])
    # The sampler gave the tokens prob 0.5, 0.25 and 0.1: weights 1, 2, capped at 2.
    behavior = torch.log(torch.tensor([0.5, 0.25, 0.1])).tolist()
    out = grpo.grpo_token_loss(logp, logp, 1.0, behavior_logp=behavior, tis_cap=2.0)
    assert out["tis"].tolist() == pytest.approx([1.0, 2.0, 2.0])
    assert out["loss"].tolist() == pytest.approx([-1.0, -2.0, -2.0])


def test_lora_sync_loads_new_and_drops_old(server, tmp_path):
    client, rollout_policy = _rollout_policy(server)
    policy = SavingPolicy()
    sync = vllm_rollout.LoRASync(client, rollout_policy, local_dir=tmp_path / "lora", keep=1)
    first = sync.push(policy, 1)
    assert rollout_policy.model_name == first and first in server.adapters
    second = sync.push(policy, 2)
    assert server.unloaded == [first] and not (tmp_path / "lora" / first).exists()
    assert rollout_policy.model_name == second and (tmp_path / "lora" / second / "logits.pt").exists()


def test_grpo_with_vllm_rollouts_learns(server, tmp_path):
    client, rollout_policy = _rollout_policy(server)
    policy = SavingPolicy()
    sync = vllm_rollout.LoRASync(client, rollout_policy, local_dir=tmp_path / "lora")
    config = grpo.GRPOConfig(steps=30, images_per_step=2, group_size=6, max_zooms=1,
                             learning_rate=0.3, save_every=0, seed=0, rollout_workers=8)
    trainer = grpo.GRPOTrainer(
        policy, _samples(tmp_path), config=config, reward=RewardConfig(lambda_cost=0.1),
        output_dir=tmp_path / "out", scorer_factory=lambda s: _fake_scorer(),
        optimizer=torch.optim.Adam([policy.logits], lr=0.3),
        rollout_policy=rollout_policy, lora_sync=sync,
    )
    history = trainer.train()
    after = torch.softmax(policy.logits.detach(), -1)
    assert after[0, 1] < 0.1 and after[1, 1] < 0.1
    trained = [h for h in history if "tis_mean" in h]
    # Synced every step, so the sampler matches the trainer: weights 1, no gap.
    assert trained and all(h["tis_mean"] == pytest.approx(1.0, abs=1e-5) for h in trained)
    assert all(h["rollout_logp_gap"] < 1e-5 and h["prompt_mismatch"] == 0 for h in trained)
    assert len([n for n in server.adapters if n != "base"]) == 2


def test_parallel_rollouts_need_a_thread_safe_policy(tmp_path):
    config = grpo.GRPOConfig(rollout_workers=4)
    with pytest.raises(ValueError, match="thread-safe"):
        grpo.GRPOTrainer(TinyPolicy(), _samples(tmp_path), config=config, reward=RewardConfig(),
                         output_dir=tmp_path / "out")


def test_probe_reports_agreement(server, tmp_path):
    import numpy as np
    from types import SimpleNamespace

    class Adapter:
        key = "qwen4"
        load_target = str(tmp_path / "no-model")
        processor = SimpleNamespace(image_processor=SimpleNamespace(patch_size=16, merge_size=2))
        tokenizer = SimpleNamespace(eos_token_id=None, decode=Tok().decode)

        def load_processor(self):
            pass

        def build_chat_inputs(self, messages, images):
            return {"input_ids": torch.zeros((1, 4), dtype=torch.long)}

    lora = tmp_path / "lora"
    lora.mkdir()
    torch.save(torch.zeros(2, 3), lora / "logits.pt")
    client = vllm_rollout.VLLMClient(server.url, retries=1)
    report = vllm_rollout.probe(Adapter(), client, lora_path=str(lora))
    # The fake stops without returning an EOS token: the probe flags exactly that.
    failed = {k for k, v in report["checks"].items() if not v}
    assert failed == {"eos_kept_on_stop"} and not report["ok"]
    assert [t["images"] for t in report["turns"]] == [1, 2]
    assert report["checks"]["lora_hot_load"] and "infozoom-probe" not in server.adapters

    Adapter.build_chat_inputs = lambda self, m, i: {"input_ids": np.zeros((1, 5), dtype=np.int64)}
    report = vllm_rollout.probe(Adapter(), client)
    assert not report["ok"] and not report["checks"]["prompt_tokens_match"]


def test_lora_sync_sends_absolute_paths(tmp_path, monkeypatch):
    # vLLM resolves the path on its own machine, against its own working directory.
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    sync = vllm_rollout.LoRASync(None, None, local_dir="lora_sync")
    assert Path(sync.remote_dir).is_absolute() and sync.local_dir == (tmp_path / "lora_sync").resolve()
    assert vllm_rollout.LoRASync(None, None, local_dir="x", remote_dir="/srv/x").remote_dir == "/srv/x"
