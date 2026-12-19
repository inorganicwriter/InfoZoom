# -*- coding: utf-8 -*-
"""Samples, cluster-level splits and the held-out guards.

Two sources give samples:

* a geolocation GT CSV (``load_samples``): an image and its gold country;
* task JSONL files (``load_task_samples``), written by ``infozoom.benchmarks``
  for V*Bench, HR-Bench and InfoVQA (evaluation-only) and by
  ``infozoom.train_data`` for training sets (Visual-CoT, geolocation):
  question, options or accepted answers and the gold answer of every image
  (see ``tasks``).

Training only needs the image and the task; it does not read model
predictions.  Geolocation splits are made at the level of geographic
clusters, so nearby views of one place never fall on both sides; other
samples are split by ``cluster_id`` (one image with all its questions).  im2gps3k
is the held-out test set, and benchmark samples are evaluation-only: any of
them in a training set stops training unless explicitly allowed.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from infozoom.geography import normalize_country
from infozoom.grouping import (
    audit_split_leakage,
    build_leakage_reference,
    record_cluster_id,
)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".JPG", ".JPEG", ".PNG")


@dataclass
class Sample:
    image_id: str
    image_path: str
    gold: str
    cluster_id: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    # Task (see ``tasks.TaskSpec``); the defaults are geolocation.
    answer_type: str = "country"
    question: Optional[str] = None
    choices: Optional[List[str]] = None
    answers: Optional[List[str]] = None
    # Benchmark metadata.
    source: Optional[str] = None           # e.g. vstar, hrbench_4k, infovqa
    category: Optional[str] = None
    group: Optional[str] = None            # HR-Bench cycle: accuracy is averaged over groups
    target_boxes: Optional[List[List[float]]] = None   # annotated evidence, normalised x1y1x2y2
    eval_only: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _read_csv(path: str | Path) -> List[Dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_ids(path: Optional[str | Path]) -> Optional[Set[str]]:
    """Image ids from a CSV with an ``image_id`` column or one id per line."""
    if not path:
        return None
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = [line for line in text.splitlines() if line.strip()]
    if lines and "image_id" in [c.strip() for c in lines[0].split(",")]:
        return {row["image_id"].strip() for row in csv.DictReader(lines) if row.get("image_id")}
    return {line.strip() for line in lines}


def _manifest_paths(manifest: Optional[str | Path], image_dir: Path) -> Dict[str, List[Path]]:
    if not manifest:
        return {}
    root = Path(manifest).parent
    paths: Dict[str, List[Path]] = {}
    for row in _read_csv(manifest):
        image_id = (row.get("image_id") or "").strip()
        if not image_id:
            continue
        options = []
        if row.get("file_name"):
            options.append(image_dir / row["file_name"])
        if row.get("relative_path"):
            options.append(root / row["relative_path"])
        paths[image_id] = options
    return paths


def resolve_image(
    image_id: str,
    image_dir: Path,
    manifest_paths: Dict[str, List[Path]],
    source_id: str = "",
) -> Optional[Path]:
    for candidate in manifest_paths.get(image_id, []):
        if candidate.exists():
            return candidate
    for stem in (image_id, source_id):
        if not stem:
            continue
        for ext in IMAGE_EXTENSIONS:
            candidate = image_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate
    return None


def _cluster_record(row: Dict[str, str]) -> Any:
    return SimpleNamespace(
        id=row.get("image_id", ""),
        ground_truth=SimpleNamespace(
            latitude=row.get("latitude"),
            longitude=row.get("longitude"),
            landmark_id=row.get("landmark_id"),
            dataset_id=row.get("dataset_id"),
        ),
    )


def load_samples(
    gt_csv: str | Path,
    image_dir: str | Path,
    *,
    manifest: Optional[str | Path] = None,
    ids: Optional[Iterable[str]] = None,
    cell_degrees: float = 0.05,
) -> Tuple[List[Sample], Dict[str, int]]:
    """Samples with a resolvable image and a gold country, in CSV order."""
    image_root = Path(image_dir)
    wanted = set(ids) if ids is not None else None
    manifest_paths = _manifest_paths(manifest, image_root)
    samples: List[Sample] = []
    skipped = {"not_selected": 0, "no_country": 0, "no_image": 0}
    for row in _read_csv(gt_csv):
        image_id = (row.get("image_id") or "").strip()
        if not image_id or (wanted is not None and image_id not in wanted):
            skipped["not_selected"] += 1
            continue
        gold = normalize_country(row.get("country"))
        if not gold:
            skipped["no_country"] += 1
            continue
        path = resolve_image(image_id, image_root, manifest_paths, (row.get("source_id") or "").strip())
        if path is None:
            skipped["no_image"] += 1
            continue
        cluster = record_cluster_id(_cluster_record(row), cell_degrees=cell_degrees)
        samples.append(Sample(
            image_id=image_id,
            image_path=str(path),
            gold=gold,
            cluster_id=cluster or f"image_fallback:{image_id}",
            latitude=_float(row.get("latitude")),
            longitude=_float(row.get("longitude")),
        ))
    return samples, skipped


def load_task_samples(
    path: str | Path | Sequence[str | Path],
    *,
    ids: Optional[Iterable[str]] = None,
    sources: Optional[Iterable[str]] = None,
) -> Tuple[List[Sample], Dict[str, int]]:
    """Samples from one or more task JSONL files (one sample per line, in order).

    Required keys: ``image_id``, ``image_path`` (absolute, or relative to the
    JSONL file), ``answer_type`` and ``gold``; a choice task also needs
    ``question`` and ``choices``, an open task ``question`` (``answers``
    defaults to ``[gold]``).  Other ``Sample`` fields are optional.  Rows
    whose image is missing are skipped.  An ``image_id`` may appear only once
    across all files.
    """
    from infozoom.tasks import TaskSpec

    paths = [path] if isinstance(path, (str, Path)) else list(path)
    wanted = set(ids) if ids is not None else None
    wanted_sources = set(sources) if sources else None
    fields = set(Sample.__dataclass_fields__)
    samples: List[Sample] = []
    skipped = {"not_selected": 0, "no_image": 0}
    seen: Set[str] = set()
    for path in paths:
        _read_task_file(path, wanted, wanted_sources, fields, samples, skipped, seen, TaskSpec)
    return samples, skipped


def _read_task_file(path, wanted, wanted_sources, fields, samples, skipped, seen, TaskSpec) -> None:
    root = Path(path).parent
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            image_id = str(row.get("image_id") or "").strip()
            if not image_id:
                raise ValueError(f"{path}:{line_no}: no image_id")
            if image_id in seen:
                raise ValueError(f"{path}:{line_no}: duplicate image_id {image_id!r}")
            seen.add(image_id)
            if (wanted is not None and image_id not in wanted) or (
                wanted_sources is not None and row.get("source") not in wanted_sources
            ):
                skipped["not_selected"] += 1
                continue
            image_path = Path(str(row.get("image_path") or ""))
            if not image_path.is_absolute():
                image_path = root / image_path
            if not image_path.is_file():
                skipped["no_image"] += 1
                continue
            data = {k: v for k, v in row.items() if k in fields}
            data.update(image_id=image_id, image_path=str(image_path), gold=str(row["gold"]))
            data.setdefault("cluster_id", f"image:{image_id}")
            sample = Sample(**data)
            try:
                TaskSpec.from_sample(sample)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from None
            samples.append(sample)


def sample_source(sample: Any) -> str:
    """Name of a sample's data source: ``source``, else ``geo`` / the answer type."""
    source = getattr(sample, "source", None)
    if source:
        return str(source)
    answer_type = getattr(sample, "answer_type", "country") or "country"
    return "geo" if answer_type == "country" else answer_type


def holdout_overlap(ids: Iterable[str], holdout_gt: Optional[str | Path]) -> List[str]:
    """Ids that also belong to the held-out test set (im2gps3k)."""
    if not holdout_gt or not Path(holdout_gt).exists():
        return []
    holdout = {(row.get("image_id") or "").strip() for row in _read_csv(holdout_gt)}
    return sorted(set(ids) & holdout)


def default_holdout_gt() -> Optional[Path]:
    """``$INFOZOOM_HOLDOUT_GT``, else ``$INFOZOOM_DATA_ROOT/im2gps3k/ground_truth.csv``."""
    import os

    explicit = os.environ.get("INFOZOOM_HOLDOUT_GT", "").strip()
    if explicit:
        return Path(explicit)
    root = Path(os.environ.get("INFOZOOM_DATA_ROOT", "").strip() or "data")
    return root / "im2gps3k" / "ground_truth.csv"


def assert_trainable(
    samples: Sequence[Sample],
    *,
    holdout_gt: Optional[str | Path] = None,
    allow_holdout: bool = False,
) -> None:
    """Refuse to train on held-out test images and benchmark items.

    With geolocation samples the held-out GT file must exist: a missing file
    (a wrong ``--holdout-gt`` or a run from another directory) would
    otherwise pass every image.
    """
    if not samples:
        raise ValueError("no training samples")
    if allow_holdout:
        return
    eval_only = [s.image_id for s in samples if getattr(s, "eval_only", False)]
    if eval_only:
        raise ValueError(
            f"{len(eval_only)} training samples are evaluation-only benchmark items "
            f"(e.g. {eval_only[:3]}); pass allow_holdout only for a deliberate ablation"
        )
    if not any(getattr(s, "answer_type", "country") == "country" for s in samples):
        return
    reference = Path(holdout_gt) if holdout_gt else default_holdout_gt()
    if reference is None or not reference.exists():
        raise ValueError(
            f"held-out GT file not found ({reference}); pass --holdout-gt with the "
            "im2gps3k ground_truth.csv (or set INFOZOOM_DATA_ROOT)"
        )
    overlap = holdout_overlap((s.image_id for s in samples), reference)
    if overlap:
        raise ValueError(
            f"{len(overlap)} training images belong to the held-out im2gps3k set "
            f"(e.g. {overlap[:3]}); pass allow_holdout only for a deliberate ablation"
        )


def cluster_split(
    samples: Sequence[Sample],
    *,
    val_fraction: float = 0.1,
    seed: int = 0,
    cell_degrees: float = 0.5,
) -> Tuple[List[Sample], List[Sample], Dict[str, Any]]:
    """Train/validation split by coarse geographic cell or by ``cluster_id``.

    Samples with coordinates are grouped by coarse cell (default 0.5
    degrees), which keeps near neighbours together; the others by their
    ``cluster_id`` (for a VQA set: every question about one image stays on
    one side).  The report audits exact, cluster and 5 km overlap.
    """
    def unit(sample: Sample) -> str:
        if sample.latitude is None or sample.longitude is None:
            return f"cluster:{sample.cluster_id}" if sample.cluster_id else f"image_fallback:{sample.image_id}"
        record = SimpleNamespace(
            id=sample.image_id,
            ground_truth=SimpleNamespace(latitude=sample.latitude, longitude=sample.longitude),
        )
        return record_cluster_id(record, cell_degrees=cell_degrees) or f"image_fallback:{sample.image_id}"

    units = sorted({unit(s) for s in samples})
    rng = random.Random(seed)
    rng.shuffle(units)
    n_val = max(1, int(round(len(units) * float(val_fraction)))) if len(units) > 1 else 0
    val_units = set(units[:n_val])
    train = [s for s in samples if unit(s) not in val_units]
    val = [s for s in samples if unit(s) in val_units]

    def refs(items: Sequence[Sample]) -> Any:
        records = [
            SimpleNamespace(
                id=s.image_id,
                ground_truth=SimpleNamespace(latitude=s.latitude, longitude=s.longitude),
            )
            for s in items
        ]
        return build_leakage_reference(records, check_images=False)

    report: Dict[str, Any] = {
        "units": len(units),
        "val_units": len(val_units),
        "train_images": len(train),
        "val_images": len(val),
        "cell_degrees": cell_degrees,
        "sources": {
            name: {"train": sum(sample_source(s) == name for s in train),
                   "val": sum(sample_source(s) == name for s in val)}
            for name in sorted({sample_source(s) for s in samples})
        },
        "sample_cluster_overlap": len({s.cluster_id for s in train} & {s.cluster_id for s in val}),
    }
    if train and val:
        audit = audit_split_leakage(refs(train), refs(val))
        report["exact_id_overlap"] = len(audit.exact_id_overlap)
        report["cluster_overlap"] = len(audit.cluster_overlap)
        report["geographic_overlap_5km"] = audit.geographic_overlap_total
    return train, val, report


def write_ids(path: str | Path, samples: Sequence[Sample]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "country", "cluster_id"])
        for sample in samples:
            writer.writerow([sample.image_id, sample.gold, sample.cluster_id])
