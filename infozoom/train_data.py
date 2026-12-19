# -*- coding: utf-8 -*-
"""Training sets beyond geolocation, in the task JSONL of ``data.load_task_samples``.

* ``viscot``: Visual-CoT (``deepcs233/Visual-CoT``), the per-dataset
  metadata files ``metadata/<dataset>_cot_train.jsonl``: a question, a short
  answer (with ``possible_answers`` where the source has several), the image
  size and the boxes of the evidence region.  The images are the extracted
  ``cot`` folder (``cot/<dataset>/<image>``; TextCaps uses ``cot/textvqa``).
  Text and documents (TextVQA, DocVQA, InfographicsVQA, DUDE, SROIE),
  fine-grained (CUB, Flickr30k), general VQA (GQA, Visual7W, Open Images) and
  spatial relations (VSR).  Every row becomes an ``open`` task; the evidence
  boxes become ``target_boxes``.
* ``geo``: a geolocation GT CSV with its images, so that geolocation can be
  mixed with the sets above (``--samples a.jsonl b.jsonl``).

Filters, all reported in the summary: only the ``train`` split; answers of at
most ``max_answer_words`` words (captions and long answers cannot be scored
by exact match or ANLS); optionally an evidence region of at most
``max_box_area`` of the image (a small region is where zooming can help);
optionally at most ``per_dataset`` rows per dataset (whole images are drawn,
so the questions of one image stay together).

``exclude``: task JSONL files of the evaluation benchmarks.  A training row
whose image has the same bytes as an evaluation image is dropped (file sizes
first, then SHA-1), so no benchmark image is trained on under another name.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

from infozoom.benchmarks import _path_for, write_task_jsonl

# The ``cot`` folder of a Visual-CoT dataset (TextCaps reuses TextVQA images).
VISCOT_FOLDERS = {"textcap": "textvqa"}
VISCOT_SUFFIX = "_cot_train.jsonl"


# ---------------------------------------------------------------------------
# Image overlap with the evaluation benchmarks
# ---------------------------------------------------------------------------

def _sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def image_dhash(path: Path) -> Tuple[int, float]:
    """64-bit difference hash of the image, and its aspect ratio.

    The hash compares neighbouring pixels of a 9x8 grey thumbnail, so it
    survives resizing and recompression (not crops).
    """
    from PIL import Image

    with Image.open(path) as image:
        width, height = image.size
        image.draft("L", (64, 64))
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int(sum(1 << i for i, bit in enumerate(bits) if bit)), width / max(height, 1)


def _popcount(values: np.ndarray) -> np.ndarray:
    as_bytes = values.astype(">u8").view(np.uint8).reshape(-1, 8)
    return np.unpackbits(as_bytes, axis=1).sum(axis=1)


class ImageExclusion:
    """Images of the evaluation task JSONL files.

    Byte-identical copies always match.  With ``near_duplicate`` a resized or
    recompressed copy also matches: difference hashes within
    ``max_distance`` bits and aspect ratios within 2%.
    """

    def __init__(self, task_files: Sequence[str | Path] = (), *, near_duplicate: bool = False,
                 max_distance: int = 4) -> None:
        self._by_size: Dict[int, List[Path]] = defaultdict(list)
        self._hashes: Dict[int, Set[str]] = {}
        self.near_duplicate = bool(near_duplicate)
        self.max_distance = int(max_distance)
        self._dhash: Optional[np.ndarray] = None
        self._aspect: Optional[np.ndarray] = None
        seen: Set[Path] = set()
        for task_file in task_files:
            root = Path(task_file).parent
            if not Path(task_file).is_file():
                raise ValueError(f"--exclude: no such task JSONL {task_file}")
            with Path(task_file).open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    path = Path(str(json.loads(line).get("image_path") or ""))
                    path = path if path.is_absolute() else root / path
                    if path.is_file() and path.resolve() not in seen:
                        seen.add(path.resolve())
                        self._by_size[path.stat().st_size].append(path)
        self.n_images = len(seen)
        if self.near_duplicate and seen:
            hashed = [image_dhash(p) for paths in self._by_size.values() for p in paths]
            self._dhash = np.asarray([h for h, _ in hashed], dtype=np.uint64)
            self._aspect = np.asarray([a for _, a in hashed], dtype=float)

    def match(self, path: Path) -> Optional[str]:
        """``"exact"``, ``"near"`` or ``None``."""
        size = path.stat().st_size
        if size in self._by_size:
            if size not in self._hashes:
                self._hashes[size] = {_sha1(p) for p in self._by_size[size]}
            if _sha1(path) in self._hashes[size]:
                return "exact"
        if self._dhash is not None:
            value, aspect = image_dhash(path)
            distance = _popcount(self._dhash ^ np.uint64(value))
            close = (distance <= self.max_distance) & (np.abs(self._aspect / aspect - 1.0) <= 0.02)
            if close.any():
                return "near"
        return None

    def __contains__(self, path: Path) -> bool:
        return self.match(path) is not None


# ---------------------------------------------------------------------------
# Visual-CoT
# ---------------------------------------------------------------------------

def viscot_files(root: str | Path) -> List[Path]:
    """The metadata files: ``root`` itself or the ``*_cot_train.jsonl`` in it."""
    root = Path(root)
    if root.is_file():
        return [root]
    files = sorted(root.glob(f"*{VISCOT_SUFFIX}"))
    if not files:
        raise ValueError(f"no *{VISCOT_SUFFIX} files in {root}")
    return files


def _union_area(boxes: Sequence[Sequence[float]]) -> float:
    """Area of the box enclosing all evidence boxes (normalised)."""
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return max(x2 - x1, 0.0) * max(y2 - y1, 0.0)


def _norm_box(box: Sequence[float], width: float, height: float) -> List[float]:
    x1, y1, x2, y2 = (float(v) for v in box)
    out = [x1 / width, y1 / height, x2 / width, y2 / height]
    return [round(min(max(v, 0.0), 1.0), 6) for v in out]


def viscot_rows(
    metadata: Iterable[str | Path],
    image_dir: str | Path,
    output: str | Path,
    *,
    counts: Counter,
    datasets: Optional[Iterable[str]] = None,
    splits: Sequence[str] = ("train",),
    max_answer_words: Optional[int] = 8,
    max_box_area: Optional[float] = None,
    per_dataset: Optional[int] = None,
    exclude: Optional[ImageExclusion] = None,
    seed: int = 0,
    min_scale: Optional[float] = None,
    budget_pixels: int = 0,
) -> Iterator[Dict[str, Any]]:
    """Task rows of Visual-CoT metadata files; ``counts`` records every drop.

    ``min_scale`` keeps images with at least that many times
    ``budget_pixels`` (the model's image budget), where downscaling loses
    detail and zooming can help.  Every row that reaches this check is also
    counted by scale (``scale_<lo>-<hi>``), so the distribution is visible.
    """
    image_dir = Path(image_dir)
    output = Path(output)
    wanted = {d.lower() for d in datasets} if datasets else None
    for path in metadata:
        rows: List[Dict[str, Any]] = []
        with Path(path).open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle):
                if not line.strip():
                    continue
                item = json.loads(line)
                dataset = str(item.get("dataset") or Path(path).name.replace(VISCOT_SUFFIX, "")).lower()
                if wanted is not None and dataset not in wanted:
                    counts["not_selected"] += 1
                    continue
                if str(item.get("split") or "train") not in splits:
                    counts["other_split"] += 1
                    continue
                answers = [str(a).strip() for a in (item.get("possible_answers") or []) if str(a).strip()]
                answer = str(item.get("answer") or "").strip() or (answers[0] if answers else "")
                if not answer or not str(item.get("question") or "").strip():
                    counts["no_answer"] += 1
                    continue
                if answer not in answers:
                    answers.insert(0, answer)
                if max_answer_words is not None and len(answer.split()) > max_answer_words:
                    counts["long_answer"] += 1
                    continue
                width, height = float(item.get("width") or 0), float(item.get("height") or 0)
                boxes = [b for b in item.get("bboxs") or [] if len(b) == 4]
                target = [_norm_box(b, width, height) for b in boxes] if width > 0 and height > 0 else []
                if max_box_area is not None and (not target or _union_area(target) > max_box_area):
                    counts["large_region"] += 1
                    continue
                if budget_pixels > 0 and width > 0 and height > 0:
                    scale = width * height / float(budget_pixels)
                    counts[_scale_bin(scale)] += 1
                    if min_scale is not None and scale < min_scale:
                        counts["small_image"] += 1
                        continue
                elif min_scale is not None:
                    counts["no_size"] += 1
                    continue
                folder = VISCOT_FOLDERS.get(dataset, dataset)
                image = image_dir / folder / str(item["image"])
                if not image.is_file():
                    counts["no_image"] += 1
                    continue
                rows.append({
                    "image_id": f"viscot_{dataset}_{line_no}",
                    "image": image,
                    "cluster_id": f"viscot:{folder}/{item['image']}",
                    "answer_type": "open",
                    "question": str(item["question"]).strip(),
                    "gold": answer,
                    "answers": answers,
                    "source": f"viscot_{dataset}",
                    "category": dataset,
                    "target_boxes": target or None,
                })
        if per_dataset is not None:
            rows = _cap_by_image(rows, per_dataset, seed, counts)
        for row in rows:
            image = row.pop("image")
            matched = exclude.match(image) if exclude is not None else None
            if matched:
                counts["benchmark_image" if matched == "exact" else "benchmark_near_duplicate"] += 1
                continue
            counts[f"kept_{row['source']}"] += 1
            yield {**row, "image_path": _path_for(image, output), "eval_only": False}


SCALE_BINS = (1, 2, 4, 8, 16)


def _scale_bin(scale: float) -> str:
    """Count key of an image's pixels relative to the image budget."""
    lo = 0
    for hi in SCALE_BINS:
        if scale < hi:
            return f"scale_{lo}-{hi}"
        lo = hi
    return f"scale_{SCALE_BINS[-1]}+"


def _cap_by_image(rows: List[Dict[str, Any]], cap: int, seed: int, counts: Counter) -> List[Dict[str, Any]]:
    """At most about ``cap`` rows, drawn by whole images (stable for a seed)."""
    by_image: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_image[row["cluster_id"]].append(row)
    keys = sorted(by_image)
    random.Random(seed).shuffle(keys)
    kept: List[Dict[str, Any]] = []
    for key in keys:
        if len(kept) >= cap:
            break
        kept.extend(by_image[key])
    counts["over_cap"] += len(rows) - len(kept)
    order = {id(r): i for i, r in enumerate(rows)}
    return sorted(kept, key=lambda r: order[id(r)])


# ---------------------------------------------------------------------------
# Geolocation
# ---------------------------------------------------------------------------

def geo_rows(
    gt: str | Path,
    image_dir: str | Path,
    output: str | Path,
    *,
    counts: Counter,
    manifest: Optional[str | Path] = None,
    source: str = "geo",
) -> Iterator[Dict[str, Any]]:
    from infozoom.data import load_samples

    samples, skipped = load_samples(gt, image_dir, manifest=manifest)
    counts.update({k: v for k, v in skipped.items() if v})
    output = Path(output)
    for sample in samples:
        counts[f"kept_{source}"] += 1
        yield {
            "image_id": sample.image_id,
            "image_path": _path_for(Path(sample.image_path), output),
            "cluster_id": sample.cluster_id,
            "answer_type": "country",
            "gold": sample.gold,
            "latitude": sample.latitude,
            "longitude": sample.longitude,
            "source": source,
            "eval_only": False,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_train_convert(args) -> int:
    counts: Counter = Counter()
    max_words = args.max_answer_words if args.max_answer_words and args.max_answer_words > 0 else None
    if args.dataset == "viscot":
        if not args.image_dir:
            raise SystemExit("viscot needs --image-dir (the extracted cot folder)")
        exclude = ImageExclusion(args.exclude or [], near_duplicate=args.near_duplicate,
                                 max_distance=args.max_hash_distance)
        if args.exclude and not exclude.n_images:
            raise ValueError("--exclude: the task JSONL files name no existing images")
        from infozoom.input_spec import image_budget_kwargs

        budget = int(image_budget_kwargs(args.model_key).get("max_pixels", 0) or 0)
        rows = viscot_rows(
            viscot_files(args.root), args.image_dir, args.output, counts=counts,
            datasets=args.datasets, max_answer_words=max_words,
            max_box_area=args.max_box_area, per_dataset=args.per_dataset,
            exclude=exclude if args.exclude else None, seed=args.seed,
            min_scale=args.min_scale, budget_pixels=budget,
        )
    else:
        if not args.image_dir:
            raise SystemExit("geo needs --image-dir")
        rows = geo_rows(args.root, args.image_dir, args.output, counts=counts,
                        manifest=args.manifest, source=args.source or "geo")
    n = write_task_jsonl(rows, args.output)
    print(json.dumps({"samples": n, "output": str(args.output), "counts": dict(sorted(counts.items()))},
                     indent=2))
    return 0 if n else 1


def add_parser(sub) -> None:
    p = sub.add_parser("train-convert", help="Convert a training set into a task JSONL")
    p.add_argument("dataset", choices=("viscot", "geo"))
    p.add_argument("--root", required=True,
                   help="viscot: the metadata folder or one *_cot_train.jsonl; geo: the GT CSV")
    p.add_argument("--image-dir", default=None, help="viscot: the extracted cot folder; geo: image folder")
    p.add_argument("--output", required=True, help="Task JSONL to write")
    p.add_argument("--manifest", default=None, help="geo: image manifest CSV")
    p.add_argument("--source", default=None, help="geo: source name in the rows (default geo)")
    p.add_argument("--datasets", nargs="+", default=None,
                   help="viscot: only these datasets (e.g. textvqa docvqa infographicsvqa)")
    p.add_argument("--max-answer-words", type=int, default=8,
                   help="viscot: drop longer answers (captions); 0 keeps all")
    p.add_argument("--max-box-area", type=float, default=None,
                   help="viscot: keep rows whose evidence region is at most this share of the image")
    p.add_argument("--per-dataset", type=int, default=None,
                   help="viscot: about this many rows per dataset, drawn by whole images")
    p.add_argument("--exclude", nargs="+", default=None,
                   help="Benchmark task JSONL files; byte-identical images are dropped")
    p.add_argument("--near-duplicate", action="store_true",
                   help="With --exclude: also drop resized or recompressed copies (difference hash)")
    p.add_argument("--max-hash-distance", type=int, default=4,
                   help="Near duplicate: at most this many differing hash bits (of 64)")
    p.add_argument("--min-scale", type=float, default=None,
                   help="viscot: keep images with at least this many times the image budget's pixels")
    p.add_argument("--model-key", default="qwen4",
                   help="viscot: model whose image budget --min-scale and the scale counts use")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_train_convert)
