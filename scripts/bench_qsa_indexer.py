# -*- coding: utf-8 -*-
"""Time Qwen4 prefill with the original and the vectorised QSA indexer.

Run on the server with the real checkpoint:

    python scripts/bench_qsa_indexer.py --model "$QWEN4_PATH" --image photo.jpg --max-memory-gpu 40GiB

It also checks, on this prompt, that both implementations give the same
gold-answer log-probabilities.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infozoom import qsa_fast  # noqa: E402
from infozoom.adapter import ModelAdapter  # noqa: E402
from infozoom.gpu import visible_gpu_max_memory  # noqa: E402


def _timed(adapter, inputs, answer, repeats):
    times = []
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        logp = torch.from_numpy(adapter.answer_logprobs(inputs, answer))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return min(times), logp


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", default="In which country was the photo taken? Answer with the country only.")
    parser.add_argument("--answer", default="<answer>France</answer>")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-memory-gpu", default=None)
    args = parser.parse_args()

    adapter = ModelAdapter("qwen4", model_path=args.model)
    adapter.exact_indexer = True
    if args.max_memory_gpu:
        adapter.max_memory = visible_gpu_max_memory(args.max_memory_gpu)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    inputs = adapter.build_inputs([image], args.prompt)
    adapter.load_model()
    original_s, original = _timed(adapter, inputs, args.answer, args.repeats)
    if not qsa_fast.install():
        print(json.dumps({"error": "unchecked transformers indexer source", "sha1": qsa_fast.source_sha1()}))
        return 1
    fast_s, fast = _timed(adapter, inputs, args.answer, args.repeats)
    report = {
        "prompt_tokens": int(inputs["input_ids"].shape[-1]),
        "original_s": round(original_s, 3),
        "vectorized_s": round(fast_s, 3),
        "speedup": round(original_s / max(fast_s, 1e-9), 1),
        "logprobs_equal": bool(torch.equal(original, fast)),
        "max_abs_diff": float((original - fast).abs().max()),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["logprobs_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
