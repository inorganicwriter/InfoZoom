# -*- coding: utf-8 -*-
"""``python -m infozoom info-gain``: crop information gain (Delta-SI).

Samples come from a geolocation GT CSV (``--gt``, gold countries) or from a
task JSONL (``--samples``, bench-convert output: multiple-choice and open
questions, each scored with its own question).  Self-reported clue boxes are
optional: a JSONL file with one row per image,
``{"image_id": ..., "clues": [{"clue_id": ..., "bbox": [x1, y1, x2, y2], "si": ...}]}``
in normalised coordinates, for example the clue boxes a model reported in a
separate behavioural run.  Without it only grid crops are scored.
"""

from __future__ import annotations

import json
import logging
import zlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

from infozoom.adapter import ModelAdapter, resolve_model_key
from infozoom.data import load_samples, load_task_samples, read_ids
from infozoom.gpu import visible_gpu_max_memory
from infozoom.info_gain import INFO_GAIN_PROMPT, analyze_image, build_candidates
from infozoom.provenance import write_run_manifest
from infozoom.tasks import as_task

logger = logging.getLogger(__name__)

RESULTS_FILE = "info_gain.jsonl"


def read_clues(path: Optional[str]) -> Dict[str, List[SimpleNamespace]]:
    """Clue boxes per image id from a clue-box JSONL file."""
    if not path:
        return {}
    clues: Dict[str, List[SimpleNamespace]] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            clues[str(row["image_id"])] = [
                SimpleNamespace(
                    clue_id=c.get("clue_id"), bbox=c.get("bbox"), si=c.get("si"),
                )
                for c in row.get("clues") or []
            ]
    return clues


def _done_ids(results_path: Path) -> set:
    done: set = set()
    if not results_path.exists():
        return done
    with results_path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                done.add(str(json.loads(line)["image_id"]))
            except (ValueError, KeyError, TypeError):
                continue
    return done


def _image_seed(base_seed: int, image_id: str) -> int:
    return (int(base_seed) * 1_000_003 + zlib.crc32(image_id.encode("utf-8"))) % (2 ** 32)


def cmd_info_gain(args) -> int:
    from PIL import Image

    args.samples = getattr(args, "samples", None)
    args.sources = getattr(args, "sources", None)
    if bool(args.samples) == bool(args.gt):
        logger.error("Pass either --samples (task JSONL) or --gt with --image-dir")
        return 1
    if args.samples:
        all_samples, skipped_load = load_task_samples(args.samples, sources=args.sources)
    else:
        if not args.image_dir:
            logger.error("--gt needs --image-dir")
            return 1
        all_samples, skipped_load = load_samples(args.gt, args.image_dir, manifest=args.manifest)
    clue_map = read_clues(args.clues)
    if args.clues:
        missing = sum(1 for s in all_samples if s.image_id not in clue_map)
        logger.info("Clue boxes for %d images (%d without)", len(all_samples) - missing, missing)
    wanted = read_ids(args.ids)
    samples = [s for s in all_samples if wanted is None or s.image_id in wanted]
    if args.limit:
        samples = samples[: args.limit]
    if not samples:
        logger.error("No images (%s)", skipped_load)
        return 1

    model_key = args.model_key or resolve_model_key(args.model)
    if not model_key:
        logger.error("Could not resolve model key for %s", args.model)
        return 1

    prompt = (
        Path(args.prompt_file).read_text(encoding="utf-8").strip()
        if args.prompt_file else INFO_GAIN_PROMPT
    )
    entropy_answers: List[str] = []
    if args.entropy_candidates:
        # Countries only; a choice task uses its own option letters.
        counts = Counter(s.gold for s in all_samples if s.answer_type == "country")
        entropy_answers = [c for c, _ in counts.most_common(int(args.entropy_candidates))]

    adapter = ModelAdapter(model_key, model_path=args.model)
    adapter.ple_offload = bool(getattr(args, "ple_offload", False))
    adapter.exact_indexer = bool(getattr(args, "exact_indexer", False))
    if args.max_memory_gpu:
        adapter.max_memory = visible_gpu_max_memory(args.max_memory_gpu)
    attention_ranker = None
    if getattr(args, "attention_boxes", False):
        from infozoom.compress import VisualCompressor, check_supported

        check_supported(model_key)
        attention_ranker = VisualCompressor(adapter, mode="qsa", keep_ratio=1.0,
                                            qsa_layer=getattr(args, "qsa_layer", None))
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / RESULTS_FILE
    done_ids = _done_ids(results_path)

    done = skipped = invalid = failed = 0
    with results_path.open("a", encoding="utf-8") as handle:
        for sample in samples:
            if sample.image_id in done_ids:
                skipped += 1
                continue
            clues = clue_map.get(sample.image_id, [])
            seed = _image_seed(args.seed, sample.image_id)
            try:
                with Image.open(sample.image_path) as source:
                    image = source.convert("RGB")
                attention = ()
                if attention_ranker is not None:
                    attention = _attention_boxes(adapter, attention_ranker, image,
                                                 as_task(sample).scorer_prompt(prompt),
                                                 getattr(args, "attention_sides", (1 / 3, 1 / 2)))
                candidates = build_candidates(
                    clues,
                    grid=args.grid,
                    random_per_clue=args.random_per_clue,
                    pad=args.pad,
                    min_side=args.min_side,
                    seed=seed,
                    attention=attention,
                )
                result = analyze_image(
                    adapter, image, as_task(sample), candidates,
                    image_id=sample.image_id,
                    prompt=prompt,
                    steps=args.steps,
                    generate=args.generate,
                    max_new_tokens=args.max_new_tokens,
                    entropy_answers=entropy_answers or None,
                    seed=seed,
                )
            except Exception as exc:  # noqa: BLE001
                failed += 1
                logger.exception("Info gain failed for %s: %s", sample.image_id, exc)
                continue
            row = result.to_dict()
            row.update({
                "model_key": model_key,
                "source": sample.source,
                "category": sample.category,
                "cluster_id": sample.cluster_id,
                "image_size": list(image.size),
                "n_clues": len(clues),
                "attention_boxes": [list(b) for b in attention],
            })
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            done += 1
            if not result.valid:
                invalid += 1
                logger.warning("%s: %s", sample.image_id, "; ".join(result.errors[:3]))
            logger.info("[%d/%d] %s", done + skipped, len(samples), sample.image_id)

    write_run_manifest(
        output_dir,
        command="info-gain",
        args=args,
        model=args.model,
        model_revision=adapter.model_revision,
        dataset={
            "gt": args.gt,
            "samples": args.samples,
            "clues": args.clues,
            "clue_boxes": bool(args.clues),
            "image_ids": [s.image_id for s in samples],
        },
        prompt_path=args.prompt_file,
        extra={
            "prompt": prompt,
            "images_done": done,
            "images_skipped_resume": skipped,
            "images_invalid": invalid,
            "images_failed": failed,
            "images_total": len(samples),
            "entropy_candidates": entropy_answers,
            "qsa_indexer": getattr(adapter, "qsa_indexer", "") or None,
            "ple_offloaded_bytes": getattr(adapter, "ple_offloaded_bytes", 0),
        },
    )
    logger.info(
        "Info gain complete: %d done, %d resumed, %d invalid, %d failed",
        done, skipped, invalid, failed,
    )
    return 0 if (done + skipped) and invalid == 0 and failed == 0 else 1


def _attention_boxes(adapter: Any, ranker: Any, image: Any, prompt: str, sides: Sequence[float]) -> List[Any]:
    """Attention boxes of one photo from the full-encoding sparse-attention prior."""
    import torch

    from infozoom.info_gain import attention_boxes

    adapter.load_model()
    inputs = adapter._to_device(dict(adapter.build_inputs([image], prompt)), torch)
    with torch.no_grad():
        prior, rows, cols = ranker.attention_map(inputs)
    return attention_boxes(prior, rows, cols, sides)


def add_parser(sub) -> None:
    from infozoom.adapter import MODEL_SPECS

    p = sub.add_parser(
        "info-gain", help="Crop information gain (Delta-SI) of clue, grid and random crops",
    )
    p.add_argument("--samples", nargs="+", default=None,
                   help="Task JSONL file(s) (bench-convert / train-convert) instead of --gt")
    p.add_argument("--sources", nargs="+", default=None, help="With --samples: keep only these sources")
    p.add_argument("--gt", default=None, help="Ground Truth CSV (image_id, country, ...)")
    p.add_argument("--image-dir", default=None, help="Image directory (with --gt)")
    p.add_argument("--manifest", default=None, help="Image manifest CSV (file_name / relative_path)")
    p.add_argument("--clues", default=None,
                   help="Clue-box JSONL (self-reported regions); without it only grid crops are scored")
    p.add_argument("--model", required=True, help="Local model path")
    p.add_argument("--model-key", default=None, choices=sorted(MODEL_SPECS),
                   help="Adapter key; inferred from --model when omitted")
    p.add_argument("--ple-offload", action="store_true",
                   help="Qwen4: keep the PLE n-gram embedding tables in CPU memory")
    p.add_argument("--exact-indexer", action="store_true",
                   help="Qwen4: the original per-query sparse-attention indexer loop (default: vectorised)")
    p.add_argument("--output", required=True, help="Output directory (info_gain.jsonl, resumable)")
    p.add_argument("--ids", default=None, help="Manifest CSV with image_id, or one id per line")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--prompt-file", default=None,
                   help="Override the fixed geolocation question (other tasks use their own)")
    p.add_argument("--grid", type=int, default=3, help="Grid candidates per side (0 = none)")
    p.add_argument("--random-per-clue", type=int, default=2, help="Size-matched random boxes per clue box")
    p.add_argument("--pad", type=float, default=0.1, help="Relative padding of clue boxes")
    p.add_argument("--min-side", type=float, default=0.15, help="Minimum crop side (fraction of image)")
    p.add_argument("--attention-boxes", action="store_true",
                   help="Qwen4: add white-box candidates where the model's sparse attention "
                        "(QSA indexer) reads the photo for the question")
    p.add_argument("--attention-sides", type=float, nargs="+", default=[1 / 3, 1 / 2],
                   help="Side fractions of the attention boxes")
    p.add_argument("--qsa-layer", type=int, default=None,
                   help="Sparse-attention layer of the attention boxes (default: the first)")
    p.add_argument("--steps", type=int, default=1, help="Greedy steps; >1 adds marginal gains")
    p.add_argument("--generate", action="store_true",
                   help="Also generate answers for base/top/bottom/self-reported/random crops")
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--entropy-candidates", type=int, default=0,
                   help="Closed-set dH over the K most frequent gold countries (0 = off)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-memory-gpu", default=None,
                   help="Per-visible-GPU memory budget for CPU offload, e.g. 18GiB")
    p.set_defaults(func=cmd_info_gain)
