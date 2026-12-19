# -*- coding: utf-8 -*-
"""Validation analysis for crop information gain (Delta-SI).

Reads the rows written by ``info-gain`` and answers four questions
before Delta-SI is used as a training signal:

1. ``clue_vs_random``: do the model's own clue boxes carry more gain than
   size-matched random boxes?  (Rules out "any extra image helps".)
2. ``self_report``: within an image, does the self-reported SI rank clue
   boxes like their measured gain?  (Attribution faithfulness.)
3. ``attention``: within an image, does white-box attention mass per grid
   cell rank cells like their gain?  (Needs grounding artifacts.)
4. ``zoom_gain``: does the top-gain crop make the greedy answer correct more
   often than the base image, the bottom-gain crop and a random crop of the
   same size?  Does the gain predict which wrong answers get fixed?

Every image-level statistic is averaged within geographic clusters before
bootstrap CIs and sign-flip tests.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from infozoom.stats import (
    cluster_bootstrap_ci,
    paired_sign_flip_test,
    spearman_correlation,
)


def load_rows(path: str | Path, *, include_invalid: bool = False) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if include_invalid or row.get("valid", True):
                rows.append(row)
    return rows


def _cluster(row: Dict[str, Any]) -> str:
    return str(row.get("cluster_id") or f"image_fallback:{row.get('image_id')}")


def summarize(
    values: Sequence[float],
    clusters: Sequence[str],
    *,
    alternative: str = "greater",
    seed: int = 0,
) -> Dict[str, Any]:
    """Mean, cluster bootstrap CI and cluster sign-flip p-value."""
    data = np.asarray(values, dtype=float)
    keep = np.isfinite(data)
    data = data[keep]
    ids = [c for c, k in zip(clusters, keep) if k]
    if data.size == 0:
        return {"n_images": 0, "n_clusters": 0, "mean": None, "ci95": None, "p_value": None}
    if len(set(ids)) >= 2:
        ci = cluster_bootstrap_ci(data, ids, seed=seed)
        ci_out: Optional[List[float]] = [float(ci[0]), float(ci[1])]
    else:
        ci_out = None
    return {
        "n_images": int(data.size),
        "n_clusters": len(set(ids)),
        "mean": float(data.mean()),
        "ci95": ci_out,
        "p_value": float(paired_sign_flip_test(data, ids, alternative=alternative, seed=seed)),
        "alternative": alternative,
    }


def _rank_rho(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Spearman rho, or ``None`` when either side is constant or too short."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xa.size < 3 or np.ptp(xa) == 0 or np.ptp(ya) == 0:
        return None
    rho, _ = spearman_correlation(xa, ya)
    return float(rho)


def source_means(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    per_source: Dict[str, List[float]] = {}
    for row in rows:
        for cand in row.get("candidates", []):
            per_source.setdefault(cand["source"], []).append(float(cand["delta_si"]))
    return {
        source: {"n_crops": len(values), "mean_delta_si": float(np.mean(values))}
        for source, values in sorted(per_source.items())
    }


def clue_vs_random(rows: Sequence[Dict[str, Any]], *, seed: int = 0, source: str = "clue") -> Dict[str, Any]:
    """Delta-SI of ``source`` crops (clue or attention boxes) minus their
    size-matched random boxes, averaged per image."""
    values, clusters = [], []
    for row in rows:
        cands = row.get("candidates", [])
        by_id = {c["candidate_id"]: c for c in cands}
        diffs = []
        for clue in (c for c in cands if c["source"] == source):
            matched = [
                float(c["delta_si"]) for c in cands
                if c["source"] == "random" and c.get("matched_to") == clue["candidate_id"]
            ]
            if matched and clue["candidate_id"] in by_id:
                diffs.append(float(clue["delta_si"]) - float(np.mean(matched)))
        if diffs:
            values.append(float(np.mean(diffs)))
            clusters.append(_cluster(row))
    return summarize(values, clusters, seed=seed)


def self_report(rows: Sequence[Dict[str, Any]], *, seed: int = 0) -> Dict[str, Any]:
    values, clusters = [], []
    for row in rows:
        clues = [
            c for c in row.get("candidates", [])
            if c["source"] == "clue" and c.get("si") is not None
        ]
        rho = _rank_rho([c["si"] for c in clues], [c["delta_si"] for c in clues])
        if rho is not None:
            values.append(rho)
            clusters.append(_cluster(row))
    result = summarize(values, clusters, seed=seed)
    result["statistic"] = "within-image Spearman(SI, delta_si) over clue boxes (>=3, non-constant)"
    return result


def box_mass(heatmap: np.ndarray, box: Sequence[float]) -> float:
    """Fraction of a normalised heatmap's mass inside a normalised box."""
    hm = np.nan_to_num(np.asarray(heatmap, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    hm = np.clip(hm, 0.0, None)
    total = hm.sum()
    if total <= 0:
        return float("nan")
    height, width = hm.shape
    # Fractional cell coverage so boxes that cut through cells are exact.
    xs = np.clip(
        np.minimum(np.arange(1, width + 1) / width, box[2])
        - np.maximum(np.arange(width) / width, box[0]),
        0.0, None,
    ) * width
    ys = np.clip(
        np.minimum(np.arange(1, height + 1) / height, box[3])
        - np.maximum(np.arange(height) / height, box[1]),
        0.0, None,
    ) * height
    return float((ys[:, None] * xs[None, :] * hm).sum() / total)


def load_heatmap(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        for key in ("aggregated_heatmap", "heatmap"):
            if key in data.files:
                return np.asarray(data[key], dtype=float)
    return None


def attention_agreement(
    rows: Sequence[Dict[str, Any]],
    whitebox_dir: str | Path,
    *,
    seed: int = 0,
) -> Dict[str, Any]:
    root = Path(whitebox_dir)
    values, clusters = [], []
    missing = 0
    for row in rows:
        heatmap = load_heatmap(root / f"{row['image_id']}.npz")
        grid = [c for c in row.get("candidates", []) if c["source"] == "grid"]
        if heatmap is None or not grid:
            missing += 1
            continue
        mass = [box_mass(heatmap, c["box"]) for c in grid]
        rho = _rank_rho(mass, [c["delta_si"] for c in grid])
        if rho is not None:
            values.append(rho)
            clusters.append(_cluster(row))
    result = summarize(values, clusters, seed=seed)
    result["statistic"] = "within-image Spearman(attention mass, delta_si) over grid cells"
    result["n_without_artifact"] = missing
    return result


def rank_auc(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    """Probability that a positive scores above a negative (ties count half)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    pos, neg = s[y], s[~y]
    if pos.size == 0 or neg.size == 0:
        return None
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (pos.size * neg.size))


def zoom_gain(rows: Sequence[Dict[str, Any]], *, seed: int = 0) -> Dict[str, Any]:
    gen_rows = [r for r in rows if r.get("generation")]
    if not gen_rows:
        return {"n_images": 0}
    conditions = ["base", "top", "bottom", "self_reported", "random"]
    accuracy: Dict[str, Any] = {}
    for name in conditions:
        flags = [bool(r["generation"][name]["correct"]) for r in gen_rows if name in r["generation"]]
        if flags:
            accuracy[name] = {"n": len(flags), "accuracy": float(np.mean(flags))}

    comparisons: Dict[str, Any] = {}
    for left, right in (("top", "base"), ("top", "random"), ("top", "bottom"),
                        ("self_reported", "base"), ("self_reported", "random")):
        diffs, clusters = [], []
        for row in gen_rows:
            gen = row["generation"]
            if left in gen and right in gen:
                diffs.append(float(gen[left]["correct"]) - float(gen[right]["correct"]))
                clusters.append(_cluster(row))
        comparisons[f"{left}_minus_{right}"] = summarize(diffs, clusters, seed=seed)

    # Among images the base answer gets wrong, does a larger top gain predict
    # that the top crop fixes the answer?
    top_gain, fixed = [], []
    for row in gen_rows:
        gen = row["generation"]
        if gen["base"]["correct"]:
            continue
        top_id = gen["top"]["candidate_id"]
        gains = {c["candidate_id"]: c["delta_si"] for c in row.get("candidates", [])}
        if top_id in gains:
            top_gain.append(float(gains[top_id]))
            fixed.append(bool(gen["top"]["correct"]))
    return {
        "n_images": len(gen_rows),
        "accuracy": accuracy,
        "comparisons": comparisons,
        "fix_prediction": {
            "n_base_wrong": len(fixed),
            "n_fixed_by_top": int(sum(fixed)),
            "auc_top_delta_si": rank_auc(top_gain, fixed),
        },
    }


def marginal_steps(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    per_step: Dict[int, List[float]] = {}
    for row in rows:
        for step in row.get("steps", []):
            per_step.setdefault(int(step["step"]), []).append(float(step["chosen_delta_si"]))
    return {
        str(step): {"n_images": len(values), "mean_chosen_delta_si": float(np.mean(values))}
        for step, values in sorted(per_step.items())
    }


def entropy_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    pairs = []
    for row in rows:
        ent = row.get("entropy") or {}
        if "delta_h" not in ent:
            continue
        gains = {c["candidate_id"]: c["delta_si"] for c in row.get("candidates", [])}
        top = ent.get("top_candidate")
        if top in gains:
            pairs.append((float(gains[top]), float(ent["delta_h"])))
    if not pairs:
        return {"n_images": 0}
    dsi, dh = zip(*pairs)
    rho, p = spearman_correlation(dsi, dh)
    return {
        "n_images": len(pairs),
        "mean_delta_h": float(np.mean(dh)),
        "spearman_delta_si_delta_h": float(rho),
        "p_value": float(p),
    }


def analyze(
    rows: Sequence[Dict[str, Any]],
    *,
    whitebox_dir: Optional[str | Path] = None,
    n_invalid: int = 0,
    seed: int = 0,
) -> Dict[str, Any]:
    base = [float(r["base"]["logp_mean"]) for r in rows]
    report: Dict[str, Any] = {
        "n_images": len(rows),
        "n_invalid_excluded": int(n_invalid),
        "base_mean_logp": float(np.mean(base)) if base else None,
        "base_answer_prob_geomean": float(math.exp(np.mean(base))) if base else None,
        "source_means": source_means(rows),
        "clue_vs_random": clue_vs_random(rows, seed=seed),
        "self_report": self_report(rows, seed=seed),
        "zoom_gain": zoom_gain(rows, seed=seed),
        "marginal_steps": marginal_steps(rows),
        "entropy": entropy_summary(rows),
    }
    if any(c.get("source") == "attention" for r in rows for c in r.get("candidates", [])):
        report["attention_vs_random"] = clue_vs_random(rows, seed=seed, source="attention")
    if whitebox_dir:
        report["attention"] = attention_agreement(rows, whitebox_dir, seed=seed)
    return report
