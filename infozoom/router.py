# -*- coding: utf-8 -*-
"""Information-density router over visual tokens (step 3).

The router scores every visual token of the full photo after the vision
merger, i.e. the features that replace the image placeholders in the language
model input.  A merge plan then keeps the highest-scoring ``window x window``
token windows at full detail and averages every other window into a single
token, down to a token budget (``keep_ratio`` of the original count).

Pseudo-labels come from measured information gain ("inverse distillation"):

* step-1 ``info_gain.jsonl`` rows: every candidate crop (clue, grid, random)
  with its Delta-SI given the photo alone;
* GRPO ``rollouts.jsonl`` rows: every executed zoom with its marginal Delta-SI
  given the earlier crops.

A token's target is the largest clipped gain ``clip(gain, 0, tau) / tau`` of
the regions that cover at least half of its cell.  Tokens covered by no region
carry no label (masked), so a rollout that zoomed once says nothing about the
rest of the photo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Box = Tuple[float, float, float, float]
Region = Tuple[Box, float]


# ---------------------------------------------------------------------------
# Token grid and pseudo-labels
# ---------------------------------------------------------------------------

def cell_boxes(rows: int, cols: int) -> np.ndarray:
    """Normalised ``[x1, y1, x2, y2]`` of every token cell, row-major."""
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    r, c = r.ravel().astype(np.float64), c.ravel().astype(np.float64)
    return np.stack([c / cols, r / rows, (c + 1) / cols, (r + 1) / rows], axis=1)


def cell_centers(rows: int, cols: int) -> np.ndarray:
    boxes = cell_boxes(rows, cols)
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)


def cover_fraction(cells: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """Fraction of each cell's area inside ``box``."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    ix = np.clip(np.minimum(cells[:, 2], x2) - np.maximum(cells[:, 0], x1), 0.0, None)
    iy = np.clip(np.minimum(cells[:, 3], y2) - np.maximum(cells[:, 1], y1), 0.0, None)
    area = (cells[:, 2] - cells[:, 0]) * (cells[:, 3] - cells[:, 1])
    return ix * iy / np.maximum(area, 1e-12)


def gain_weight(gain: float, tau: float) -> float:
    """Clipped Delta-SI scaled to [0, 1] (same clip as the GRPO reward)."""
    if tau <= 0:
        raise ValueError("tau must be positive")
    return float(min(max(float(gain), 0.0), tau) / tau)


def region_targets(
    rows: int, cols: int, regions: Iterable[Region], *, min_cover: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-token target in [0, 1] and label mask from weighted regions."""
    cells = cell_boxes(rows, cols)
    target = np.zeros(len(cells), dtype=np.float64)
    mask = np.zeros(len(cells), dtype=bool)
    for box, weight in regions:
        covered = cover_fraction(cells, box) >= min_cover
        target = np.where(covered, np.maximum(target, float(weight)), target)
        mask |= covered
    return target, mask


def regions_from_info_gain(row: Dict[str, Any], *, tau: float) -> List[Region]:
    """Every scored step-1 candidate with its clipped Delta-SI."""
    if not row.get("valid", True):
        return []
    regions: List[Region] = []
    for cand in row.get("candidates", []):
        box, gain = cand.get("box"), cand.get("delta_si")
        if box is None or gain is None or not np.isfinite(float(gain)):
            continue
        regions.append((tuple(float(v) for v in box), gain_weight(gain, tau)))
    return regions


def regions_from_rollout(row: Dict[str, Any], *, tau: float) -> List[Region]:
    """Executed zooms of one trajectory with their marginal Delta-SI."""
    gains = (row.get("reward") or {}).get("gains") or []
    boxes = row.get("boxes") or []
    return [
        (tuple(float(v) for v in box), gain_weight(gain, tau))
        for box, gain in zip(boxes, gains)
        if gain is not None and np.isfinite(float(gain))
    ]


def collect_regions(
    info_gain_rows: Iterable[Dict[str, Any]] = (),
    rollout_rows: Iterable[Dict[str, Any]] = (),
    *,
    tau: float,
) -> Dict[str, List[Region]]:
    """Regions per image id from both label sources."""
    regions: Dict[str, List[Region]] = {}
    for row in info_gain_rows:
        found = regions_from_info_gain(row, tau=tau)
        if found:
            regions.setdefault(str(row["image_id"]), []).extend(found)
    for row in rollout_rows:
        found = regions_from_rollout(row, tau=tau)
        if found:
            regions.setdefault(str(row["image_id"]), []).extend(found)
    return regions


# ---------------------------------------------------------------------------
# Merge plan
# ---------------------------------------------------------------------------

@dataclass
class MergePlan:
    """Groups of token indices (row-major within one image).

    A group of one token is kept as is; a larger group is averaged into one
    token placed at its first (top-left) token.
    """
    groups: List[List[int]]
    n_before: int
    window: int
    kept_windows: int
    merged_windows: int

    @property
    def n_after(self) -> int:
        return len(self.groups)

    def kept_tokens(self) -> List[int]:
        return [g[0] for g in self.groups if len(g) == 1]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_before": self.n_before, "n_after": self.n_after, "window": self.window,
            "kept_windows": self.kept_windows, "merged_windows": self.merged_windows,
        }


def windows(rows: int, cols: int, window: int) -> List[List[int]]:
    """``window x window`` token windows (edge windows may be smaller)."""
    out: List[List[int]] = []
    for r0 in range(0, rows, window):
        for c0 in range(0, cols, window):
            out.append([
                r * cols + c
                for r in range(r0, min(r0 + window, rows))
                for c in range(c0, min(c0 + window, cols))
            ])
    return out


def plan_merge(
    scores: Sequence[float], rows: int, cols: int, *, keep_ratio: float, window: int = 2
) -> MergePlan:
    """Keep the best windows at full detail within ``keep_ratio`` of the tokens.

    A window's score is the largest token score in it.  Starting from every
    window merged, windows are restored to full detail in score order while
    the token count stays within ``ceil(keep_ratio * n)``.  The smallest
    reachable count is the number of windows.
    """
    n = int(rows) * int(cols)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if scores.size != n:
        raise ValueError(f"{scores.size} scores for a {rows}x{cols} grid")
    if window < 1:
        raise ValueError("window must be >= 1")
    wins = windows(rows, cols, window)
    if keep_ratio >= 1.0 or window == 1:
        groups = [[i] for i in range(n)]
        return MergePlan(groups, n, window, len(wins), 0)
    budget = max(int(math.ceil(float(keep_ratio) * n)), len(wins))
    order = sorted(range(len(wins)), key=lambda w: (-scores[wins[w]].max(), w))
    keep = set()
    count = len(wins)
    for w in order:
        extra = len(wins[w]) - 1
        if count + extra > budget:
            continue
        keep.add(w)
        count += extra
    groups: List[List[int]] = []
    for w, members in enumerate(wins):
        if w in keep or len(members) == 1:
            groups.extend([[i] for i in members])
        else:
            groups.append(list(members))
    groups.sort(key=lambda g: g[0])
    merged = sum(1 for g in groups if len(g) > 1)
    return MergePlan(groups, n, window, len(wins) - merged, merged)


def kept_mass(plan: MergePlan, target: np.ndarray, mask: Optional[np.ndarray] = None) -> Optional[float]:
    """Share of the positive target mass on tokens kept at full detail."""
    target = np.asarray(target, dtype=np.float64)
    if mask is not None:
        target = np.where(mask, target, 0.0)
    total = float(target.sum())
    if total <= 0:
        return None
    return float(target[plan.kept_tokens()].sum() / total)


def rank_auc(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    """Probability that a positive token outranks a negative one (ties 1/2)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    pos, neg = scores[labels], scores[~labels]
    if pos.size == 0 or neg.size == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    values = np.concatenate([pos, neg])[order]
    ranks = np.empty(values.size, dtype=np.float64)
    i = 0
    while i < values.size:
        j = i
        while j + 1 < values.size and values[j + 1] == values[i]:
            j += 1
        ranks[i: j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_of = np.empty_like(ranks)
    rank_of[order] = ranks
    pos_ranks = rank_of[: pos.size].sum()
    return float((pos_ranks - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


# ---------------------------------------------------------------------------
# Router network
# ---------------------------------------------------------------------------

def _torch():
    import torch
    return torch


class TokenRouter:
    """``LayerNorm -> Linear -> GELU -> Linear`` over token features + position.

    Built lazily as a ``torch.nn.Module`` (``self.net``) so that importing this
    module does not need torch.
    """

    def __init__(self, dim: int, hidden: int = 256, use_coords: bool = True) -> None:
        torch = _torch()
        nn = torch.nn
        self.config = {"dim": int(dim), "hidden": int(hidden), "use_coords": bool(use_coords)}
        extra = 2 if use_coords else 0
        self.norm = nn.LayerNorm(int(dim))
        self.net = nn.Sequential(
            nn.Linear(int(dim) + extra, int(hidden)), nn.GELU(), nn.Linear(int(hidden), 1),
        )
        self.module = nn.ModuleDict({"norm": self.norm, "net": self.net})

    def parameters(self):
        return self.module.parameters()

    def to(self, *args: Any, **kwargs: Any) -> "TokenRouter":
        self.module.to(*args, **kwargs)
        return self

    def train(self, mode: bool = True) -> None:
        self.module.train(mode)

    def eval(self) -> None:
        self.module.eval()

    @property
    def device(self) -> Any:
        return next(self.module.parameters()).device

    def logits(self, features: Any, rows: int, cols: int) -> Any:
        """Token logits (``n``) for ``features`` of shape ``(n, dim)``."""
        torch = _torch()
        x = self.norm(features.to(self.device, torch.float32))
        if self.config["use_coords"]:
            coords = torch.as_tensor(cell_centers(rows, cols) - 0.5, dtype=torch.float32, device=x.device)
            x = torch.cat([x, coords], dim=-1)
        return self.net(x).squeeze(-1)

    def scores(self, features: Any, rows: int, cols: int) -> np.ndarray:
        torch = _torch()
        with torch.no_grad():
            return torch.sigmoid(self.logits(features, rows, cols)).float().cpu().numpy()

    def save(self, path: str | Path) -> None:
        torch = _torch()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config, "state": self.module.state_dict()}, str(path))

    @classmethod
    def load(cls, path: str | Path, map_location: Any = "cpu") -> "TokenRouter":
        torch = _torch()
        blob = torch.load(str(path), map_location=map_location, weights_only=True)
        router = cls(**blob["config"])
        router.module.load_state_dict(blob["state"])
        router.eval()
        return router


def soft_bce(logits: Any, target: Any, mask: Any) -> Any:
    """Masked binary cross-entropy against soft targets."""
    torch = _torch()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    weight = mask.float()
    return (loss * weight).sum() / weight.sum().clamp_min(1.0)
