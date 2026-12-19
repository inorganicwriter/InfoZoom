# -*- coding: utf-8 -*-
"""Independent-unit grouping and train/test leakage audits.

The project contains datasets where several images may depict the same
landmark or nearly the same geographic location.  Treating those images as
independent, or placing them on both sides of a calibration/test split,
inflates precision and predictive performance.  This module centralises the
grouping contract used by calibration and RQ inference.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


def _clean(value: Any) -> str:
    return str(value or "").strip()


def record_coordinates(record: Any) -> Optional[Tuple[float, float]]:
    """Return finite ground-truth coordinates for *record*, if available."""
    gt = getattr(record, "ground_truth", None)
    if gt is None:
        return None
    try:
        lat = float(getattr(gt, "latitude", None))
        lon = float(getattr(gt, "longitude", None))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(lat) or not math.isfinite(lon):
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


def record_landmark_key(record: Any) -> Optional[str]:
    """Return a dataset-qualified landmark key, if supplied."""
    gt = getattr(record, "ground_truth", None)
    if gt is None:
        return None
    landmark = _clean(getattr(gt, "landmark_id", None))
    if not landmark:
        return None
    dataset = _clean(getattr(gt, "dataset_id", None)).casefold() or "unknown_dataset"
    return f"{dataset}:{landmark.casefold()}"


def geographic_cell(latitude: float, longitude: float, cell_degrees: float = 0.05) -> str:
    """Map coordinates to a deterministic grid cell for clustered inference."""
    if cell_degrees <= 0:
        raise ValueError("cell_degrees must be positive")
    lat_bin = math.floor((float(latitude) + 90.0) / cell_degrees)
    lon_bin = math.floor((float(longitude) + 180.0) / cell_degrees)
    return f"geo_{cell_degrees:g}:{lat_bin}:{lon_bin}"


def record_cluster_id(
    record: Any,
    *,
    cell_degrees: float = 0.05,
    fallback_to_record: bool = True,
) -> Optional[str]:
    """Return the independent-unit cluster for a record.

    Landmark identity takes precedence.  Coordinates are the fallback because
    nearby views can still be non-independent even when a dataset omits a
    landmark identifier.  A unique image fallback keeps descriptive analyses
    runnable, but callers should report how often it was needed.
    """
    landmark = record_landmark_key(record)
    if landmark:
        return f"landmark:{landmark}"
    coordinates = record_coordinates(record)
    if coordinates is not None:
        return geographic_cell(*coordinates, cell_degrees=cell_degrees)
    if fallback_to_record:
        record_id = _clean(getattr(record, "id", None))
        if record_id:
            return f"image_fallback:{record_id}"
    return None


def cluster_id_map(
    records: Iterable[Any], *, cell_degrees: float = 0.05
) -> Tuple[Dict[str, str], int]:
    """Return ``image_id -> cluster_id`` and the image-fallback count."""
    result: Dict[str, str] = {}
    fallback_count = 0
    for record in records:
        record_id = _clean(getattr(record, "id", None))
        if not record_id:
            continue
        cluster = record_cluster_id(
            record, cell_degrees=cell_degrees, fallback_to_record=True
        )
        if cluster is None:
            continue
        if cluster.startswith("image_fallback:"):
            fallback_count += 1
        result[record_id] = cluster
    return result, fallback_count


def haversine_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Great-circle distance between two latitude/longitude pairs."""
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371.0088 * 2 * math.asin(min(1.0, math.sqrt(value)))


def perceptual_hash(image_path: Any) -> Optional[str]:
    """Return a dependency-light 128-bit aHash+dHash signature.

    Missing or unreadable images return ``None`` and are surfaced as unchecked
    records by the leakage report.  This is a screening check, not a substitute
    for dataset-specific duplicate metadata.
    """
    if not image_path:
        return None
    source = Path(str(image_path))
    if not source.is_file():
        return None
    try:
        import numpy as np
        from PIL import Image

        with Image.open(source) as image:
            grey = image.convert("L")
            ahash_array = np.asarray(grey.resize((8, 8), Image.Resampling.LANCZOS), dtype=float)
            dhash_array = np.asarray(grey.resize((9, 8), Image.Resampling.LANCZOS), dtype=float)
        ahash_bits = ahash_array >= float(ahash_array.mean())
        dhash_bits = dhash_array[:, 1:] >= dhash_array[:, :-1]
        bits = list(ahash_bits.ravel()) + list(dhash_bits.ravel())
        value = 0
        for bit in bits:
            value = (value << 1) | int(bool(bit))
        return f"{value:032x}"
    except (ImportError, OSError, ValueError):
        return None


def hash_hamming_distance(first: str, second: str) -> int:
    return (int(first, 16) ^ int(second, 16)).bit_count()


@dataclass
class LeakageReference:
    record_ids: Set[str] = field(default_factory=set)
    cluster_ids: Set[str] = field(default_factory=set)
    landmark_by_record: Dict[str, str] = field(default_factory=dict)
    coordinates_by_record: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    image_hash_by_record: Dict[str, str] = field(default_factory=dict)
    ungrouped_record_ids: Set[str] = field(default_factory=set)
    unchecked_image_ids: Set[str] = field(default_factory=set)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_ids": sorted(self.record_ids),
            "cluster_ids": sorted(self.cluster_ids),
            "landmark_by_record": dict(sorted(self.landmark_by_record.items())),
            "coordinates_by_record": {
                key: list(value) for key, value in sorted(self.coordinates_by_record.items())
            },
            "image_hash_by_record": dict(sorted(self.image_hash_by_record.items())),
            "ungrouped_record_ids": sorted(self.ungrouped_record_ids),
            "unchecked_image_ids": sorted(self.unchecked_image_ids),
        }


def build_leakage_reference(
    records: Sequence[Any],
    *,
    cell_degrees: float = 0.05,
    check_images: bool = True,
) -> LeakageReference:
    reference = LeakageReference()
    for record in records:
        record_id = _clean(getattr(record, "id", None))
        if not record_id:
            raise ValueError("split leakage audit requires non-empty record IDs")
        if record_id in reference.record_ids:
            raise ValueError(f"duplicate record ID in split: {record_id}")
        reference.record_ids.add(record_id)
        cluster = record_cluster_id(record, cell_degrees=cell_degrees, fallback_to_record=False)
        if cluster is None:
            reference.ungrouped_record_ids.add(record_id)
        else:
            reference.cluster_ids.add(cluster)
        landmark = record_landmark_key(record)
        if landmark:
            reference.landmark_by_record[record_id] = landmark
        coordinates = record_coordinates(record)
        if coordinates is not None:
            reference.coordinates_by_record[record_id] = coordinates
        if check_images:
            signature = perceptual_hash(getattr(record, "image_path", None))
            if signature is None:
                reference.unchecked_image_ids.add(record_id)
            else:
                reference.image_hash_by_record[record_id] = signature
    return reference


@dataclass
class SplitLeakageReport:
    calibration_images: int
    test_images: int
    exact_id_overlap: List[str] = field(default_factory=list)
    cluster_overlap: List[str] = field(default_factory=list)
    landmark_overlap: List[str] = field(default_factory=list)
    geographic_overlap_pairs: List[Dict[str, Any]] = field(default_factory=list)
    near_duplicate_pairs: List[Dict[str, Any]] = field(default_factory=list)
    geographic_overlap_total: int = 0
    near_duplicate_total: int = 0
    calibration_ungrouped: List[str] = field(default_factory=list)
    test_ungrouped: List[str] = field(default_factory=list)
    calibration_unchecked_images: int = 0
    test_unchecked_images: int = 0
    geo_radius_km: float = 5.0
    near_duplicate_hamming: int = 6

    @property
    def has_leakage(self) -> bool:
        return bool(
            self.exact_id_overlap
            or self.cluster_overlap
            or self.landmark_overlap
            or self.geographic_overlap_total
            or self.near_duplicate_total
            or self.geographic_overlap_pairs
            or self.near_duplicate_pairs
        )

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["has_leakage"] = self.has_leakage
        return result


def audit_split_leakage(
    calibration: LeakageReference,
    test: LeakageReference,
    *,
    geo_radius_km: float = 5.0,
    near_duplicate_hamming: int = 6,
    max_pairs: int = 50,
) -> SplitLeakageReport:
    """Audit exact, grouped, geographic and perceptual split leakage."""
    if geo_radius_km < 0:
        raise ValueError("geo_radius_km must be non-negative")
    if near_duplicate_hamming < 0:
        raise ValueError("near_duplicate_hamming must be non-negative")

    exact_overlap = sorted(calibration.record_ids & test.record_ids)
    cluster_overlap = sorted(calibration.cluster_ids & test.cluster_ids)
    landmark_overlap = sorted(
        set(calibration.landmark_by_record.values())
        & set(test.landmark_by_record.values())
    )

    geo_pairs: List[Dict[str, Any]] = []
    geo_total = 0
    if geo_radius_km > 0:
        for calibration_id, calibration_coord in calibration.coordinates_by_record.items():
            for test_id, test_coord in test.coordinates_by_record.items():
                distance = haversine_km(calibration_coord, test_coord)
                if distance <= geo_radius_km:
                    geo_total += 1
                    if len(geo_pairs) < max_pairs:
                        geo_pairs.append({
                            "calibration_id": calibration_id,
                            "test_id": test_id,
                            "distance_km": float(distance),
                        })

    duplicate_pairs: List[Dict[str, Any]] = []
    duplicate_total = 0
    for calibration_id, calibration_hash in calibration.image_hash_by_record.items():
        for test_id, test_hash in test.image_hash_by_record.items():
            distance = hash_hamming_distance(calibration_hash, test_hash)
            if distance <= near_duplicate_hamming:
                duplicate_total += 1
                if len(duplicate_pairs) < max_pairs:
                    duplicate_pairs.append({
                        "calibration_id": calibration_id,
                        "test_id": test_id,
                        "hamming_distance": distance,
                    })

    return SplitLeakageReport(
        calibration_images=len(calibration.record_ids),
        test_images=len(test.record_ids),
        exact_id_overlap=exact_overlap,
        cluster_overlap=cluster_overlap,
        landmark_overlap=landmark_overlap,
        geographic_overlap_pairs=geo_pairs,
        near_duplicate_pairs=duplicate_pairs,
        geographic_overlap_total=geo_total,
        near_duplicate_total=duplicate_total,
        calibration_ungrouped=sorted(calibration.ungrouped_record_ids),
        test_ungrouped=sorted(test.ungrouped_record_ids),
        calibration_unchecked_images=len(calibration.unchecked_image_ids),
        test_unchecked_images=len(test.unchecked_image_ids),
        geo_radius_km=float(geo_radius_km),
        near_duplicate_hamming=int(near_duplicate_hamming),
    )
