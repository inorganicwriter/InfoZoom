# -*- coding: utf-8 -*-
"""Benchmark converters and benchmark metrics.

Every converter writes a task JSONL that ``data.load_task_samples`` reads
(one sample per line, ``eval_only`` set):

* ``vstar``: V*Bench (``craigwu/vstar_bench``): ``test_questions.jsonl``
  plus one folder per category with the images and their annotation JSON.
  Options and the gold letter come from the question text; the annotated
  object boxes become ``target_boxes``.
* ``hrbench``: HR-Bench 4K / 8K (``DreamMr/HR-Bench``), the VLMEvalKit TSV
  with base64 images.  Every question appears in several cycles with the
  options in a different order; accuracy is averaged over cycles, as in the
  official evaluation.  The released files embed the image again in every
  cycle; images are written once per distinct content (SHA-1), and the
  cycles of one image share a ``cluster_id``.
* ``infovqa``: InfographicVQA, the official question JSON (``data`` rows
  with ``questionId``, ``question``, ``image_local_name``, ``answers``);
  rows without answers (the test split) are skipped.

``benchmark_metrics`` summarises episodes (or any rows with ``source``,
``category``, ``group``, ``score`` and ``correct``) per benchmark.
"""

from __future__ import annotations

import base64
import binascii
import csv
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from infozoom.tasks import LETTERS, TaskSpec

_OPTION = re.compile(r"^\(([A-Z])\)\s*(.*\S)\s*$")
_INSTRUCTION = re.compile(r"^answer with the option'?s letter", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _path_for(image: Path, output: Path) -> str:
    """Image path relative to the JSONL directory when possible."""
    try:
        return Path(os.path.relpath(image.resolve(), output.parent.resolve())).as_posix()
    except ValueError:   # another drive on Windows
        return str(image.resolve())


def write_task_jsonl(rows: Iterable[Dict[str, Any]], output: str | Path) -> int:
    """Validate and write task rows; returns the number written."""
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            TaskSpec.from_dict(row)  # raises on a malformed task
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


# ---------------------------------------------------------------------------
# V*Bench
# ---------------------------------------------------------------------------

def parse_choice_text(text: str) -> Tuple[str, List[str]]:
    """Question and options of a ``(A) ...`` multiple-choice prompt."""
    question_lines: List[str] = []
    options: Dict[str, str] = {}
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or _INSTRUCTION.match(line):
            continue
        match = _OPTION.match(line)
        if match:
            options[match.group(1)] = match.group(2)
        elif not options:
            question_lines.append(line)
    letters = sorted(options)
    if letters != list(LETTERS[: len(letters)]):
        raise ValueError(f"options are not A, B, ... in order: {letters}")
    return " ".join(question_lines), [options[letter] for letter in letters]


def _xywh_to_box(bbox: Sequence[float], width: int, height: int) -> List[float]:
    x, y, w, h = (float(v) for v in bbox)
    box = [x / width, y / height, (x + w) / width, (y + h) / height]
    return [round(min(max(v, 0.0), 1.0), 6) for v in box]


def vstar_rows(root: str | Path, output: str | Path) -> Iterator[Dict[str, Any]]:
    from PIL import Image

    root = Path(root)
    output = Path(output)
    with (root / "test_questions.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            image = root / item["image"]
            question, choices = parse_choice_text(item["text"])
            boxes: Optional[List[List[float]]] = None
            annotation = image.with_suffix(".json")
            if annotation.is_file() and image.is_file():
                with Image.open(image) as photo:
                    width, height = photo.size
                meta = json.loads(annotation.read_text(encoding="utf-8"))
                boxes = [_xywh_to_box(b, width, height) for b in meta.get("bbox") or []]
            yield {
                "image_id": f"vstar_{item['question_id']}",
                "image_path": _path_for(image, output),
                "cluster_id": f"vstar:{Path(item['image']).stem}",
                "answer_type": "choice",
                "question": question,
                "choices": choices,
                "gold": str(item["label"]).strip().upper(),
                "source": "vstar",
                "category": item.get("category"),
                "target_boxes": boxes,
                "eval_only": True,
            }


# ---------------------------------------------------------------------------
# HR-Bench (VLMEvalKit TSV)
# ---------------------------------------------------------------------------

def _image_suffix(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".img"


def hrbench_rows(
    tsv: str | Path,
    image_dir: str | Path,
    output: str | Path,
    *,
    source: str,
) -> Iterator[Dict[str, Any]]:
    """Rows of one HR-Bench TSV; images are decoded into ``image_dir``.

    In VLMEvalKit TSVs a short ``image`` value is the ``index`` of another
    row whose image it shares.
    """
    csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    output = Path(output)
    files: Dict[str, Tuple[Path, str]] = {}      # row index -> (image file, image key)
    by_content: Dict[str, Tuple[Path, str]] = {}  # SHA-1 of the bytes -> (image file, image key)
    pending: List[Tuple[Dict[str, Any], str]] = []
    with Path(tsv).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for item in reader:
            index = str(item["index"]).strip()
            choices = [item[letter] for letter in LETTERS
                       if item.get(letter) not in (None, "", "nan")]
            row = {
                "image_id": f"{source}_{index}",
                "answer_type": "choice",
                "question": str(item["question"]).strip(),
                "choices": choices,
                "gold": str(item["answer"]).strip().upper(),
                "source": source,
                "category": item.get("category"),
                "group": item.get("cycle_category"),
                "eval_only": True,
            }
            value = (item.get("image") or "").strip()
            if len(value) <= 64:
                pending.append((row, value))
                continue
            try:
                data = base64.b64decode(value, validate=False)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"{tsv}: index {index}: image is not base64 ({exc})") from None
            digest = hashlib.sha1(data).hexdigest()
            if digest not in by_content:
                path = image_dir / f"{source}_{index}{_image_suffix(data)}"
                if not path.exists() or path.stat().st_size != len(data):
                    path.write_bytes(data)
                by_content[digest] = (path, index)
            files[index] = by_content[digest]
            yield _with_image(row, *files[index], output, source)
    for row, ref in pending:
        if ref not in files:
            raise ValueError(f"{tsv}: {row['image_id']} refers to image {ref!r}, which has no data")
        yield _with_image(row, *files[ref], output, source)


def _with_image(row: Dict[str, Any], path: Path, image_index: str, output: Path, source: str) -> Dict[str, Any]:
    return {
        **row,
        "image_path": _path_for(path, output),
        "cluster_id": f"{source}:image{image_index}",
    }


# ---------------------------------------------------------------------------
# InfographicVQA
# ---------------------------------------------------------------------------

def infovqa_rows(
    questions: str | Path,
    image_dir: str | Path,
    output: str | Path,
    *,
    source: str = "infovqa",
) -> Iterator[Dict[str, Any]]:
    image_dir = Path(image_dir)
    output = Path(output)
    data = json.loads(Path(questions).read_text(encoding="utf-8"))
    for item in data.get("data", data if isinstance(data, list) else []):
        answers = [str(a) for a in item.get("answers") or [] if str(a).strip()]
        if not answers:
            continue
        name = item.get("image_local_name") or item.get("image")
        yield {
            "image_id": f"{source}_{item['questionId']}",
            "image_path": _path_for(image_dir / name, output),
            "cluster_id": f"{source}:{Path(name).stem}",
            "answer_type": "open",
            "question": str(item["question"]).strip(),
            "gold": answers[0],
            "answers": answers,
            "source": source,
            "category": ",".join(item.get("question_types") or []) or None,
            "eval_only": True,
        }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _grouped_mean(rows: Sequence[Dict[str, Any]], key: str) -> Optional[float]:
    """Mean of ``key``; with groups (HR-Bench cycles) the mean of group means."""
    groups: Dict[Any, List[float]] = defaultdict(list)
    for row in rows:
        groups[row.get("group")].append(float(row[key]))
    if None in groups or len(groups) == 1:
        return _mean([float(r[key]) for r in rows])
    return _mean([_mean(v) for v in groups.values()])


def benchmark_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Per benchmark: accuracy (ANLS for open answers) overall and per category."""
    by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[row.get("source") or "default"].append(row)
    out: Dict[str, Any] = {}
    for source, items in sorted(by_source.items()):
        categories: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in items:
            if row.get("category"):
                categories[str(row["category"])].append(row)
        entry: Dict[str, Any] = {
            "n": len(items),
            "score": _grouped_mean(items, "score"),
            "accuracy": _grouped_mean(items, "correct"),
            "groups": len({r.get("group") for r in items if r.get("group") is not None}) or None,
            "categories": {
                name: {"n": len(v), "score": _grouped_mean(v, "score"),
                       "accuracy": _grouped_mean(v, "correct")}
                for name, v in sorted(categories.items())
            },
        }
        out[source] = entry
    return out


def box_coverage(box: Sequence[float], target: Sequence[float]) -> float:
    """Share of ``target``'s area inside ``box`` (both normalised x1y1x2y2)."""
    ix = max(0.0, min(box[2], target[2]) - max(box[0], target[0]))
    iy = max(0.0, min(box[3], target[3]) - max(box[1], target[1]))
    area = max((target[2] - target[0]) * (target[3] - target[1]), 1e-12)
    return ix * iy / area


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_convert(args) -> int:
    if args.benchmark == "vstar":
        rows = vstar_rows(args.root, args.output)
    elif args.benchmark == "hrbench":
        if not args.image_dir:
            raise SystemExit("hrbench needs --image-dir (where decoded images are written)")
        source = args.source or "hrbench_" + ("8k" if "8k" in Path(args.root).name.lower() else "4k")
        rows = hrbench_rows(args.root, args.image_dir, args.output, source=source)
    else:
        if not args.image_dir:
            raise SystemExit("infovqa needs --image-dir (the infographics folder)")
        rows = infovqa_rows(args.root, args.image_dir, args.output, source=args.source or "infovqa")
    n = write_task_jsonl(rows, args.output)
    print(f"{n} samples -> {args.output}")
    return 0 if n else 1


def add_parser(sub) -> None:
    p = sub.add_parser("bench-convert", help="Convert a benchmark into a task JSONL")
    p.add_argument("benchmark", choices=("vstar", "hrbench", "infovqa"))
    p.add_argument("--root", required=True,
                   help="vstar: dataset folder; hrbench: the TSV; infovqa: the question JSON")
    p.add_argument("--image-dir", default=None,
                   help="hrbench: where to write decoded images; infovqa: image folder")
    p.add_argument("--output", required=True, help="Task JSONL to write")
    p.add_argument("--source", default=None,
                   help="Benchmark name in the rows (default vstar / hrbench_4k|8k / infovqa)")
    p.set_defaults(func=cmd_convert)
