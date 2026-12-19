# -*- coding: utf-8 -*-
"""
Statistical Framework - 统一统计检验框架

为 InfoZoom 的分析结论提供统计严谨性。原则:
- 无 CI/p-value 不下结论
- 多重比较必校正
- 效应量必报告

依赖:仅 numpy + 标准库。scipy/statsmodels 按需 lazy import。
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_ci(
    data: Sequence[float],
    n_resample: int = 10000,
    confidence: float = 0.95,
    statistic: str = "mean",
    seed: Optional[int] = 42,
) -> Tuple[float, float]:
    """
    Bootstrap 置信区间。

    Parameters
    ----------
    data : 样本数据
    n_resample : 重采样次数
    confidence : 置信水平(0-1)
    statistic : "mean" | "median"
    seed : 随机种子(可复现)

    Returns
    -------
    (lower, upper) 置信区间边界
    """
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return (0.0, 0.0)
    rng = np.random.RandomState(seed) if seed is not None else np.random
    stats = []
    for _ in range(n_resample):
        sample = rng.choice(data, size=data.size, replace=True)
        if statistic == "mean":
            stats.append(np.mean(sample))
        elif statistic == "median":
            stats.append(np.median(sample))
        else:
            raise ValueError(f"Unknown statistic: {statistic}")
    alpha = 1 - confidence
    lo = float(np.percentile(stats, alpha / 2 * 100))
    hi = float(np.percentile(stats, (1 - alpha / 2) * 100))
    return (lo, hi)


def aggregate_by_cluster(
    values: Sequence[float],
    cluster_ids: Sequence[Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Average observations within each independent cluster.

    Returning one value per cluster prevents repeated landmark views from
    becoming pseudo-independent replicates in downstream inference.
    """
    values_array = np.asarray(values, dtype=float)
    clusters_array = np.asarray([str(value) for value in cluster_ids], dtype=object)
    if values_array.size != clusters_array.size:
        raise ValueError("values and cluster_ids must have the same length")
    finite = np.isfinite(values_array)
    values_array = values_array[finite]
    clusters_array = clusters_array[finite]
    grouped: Dict[str, list] = {}
    for value, cluster in zip(values_array, clusters_array):
        grouped.setdefault(str(cluster), []).append(float(value))
    labels = np.asarray(sorted(grouped), dtype=object)
    aggregated = np.asarray(
        [float(np.mean(grouped[label])) for label in labels], dtype=float
    )
    return aggregated, labels


def cluster_bootstrap_ci(
    data: Sequence[float],
    cluster_ids: Sequence[Any],
    n_resample: int = 10000,
    confidence: float = 0.95,
    statistic: str = "mean",
    seed: Optional[int] = 42,
) -> Tuple[float, float]:
    """Bootstrap an estimand using independent clusters as ``n``."""
    cluster_values, _ = aggregate_by_cluster(data, cluster_ids)
    return bootstrap_ci(
        cluster_values,
        n_resample=n_resample,
        confidence=confidence,
        statistic=statistic,
        seed=seed,
    )


def paired_sign_flip_test(
    differences: Sequence[float],
    cluster_ids: Optional[Sequence[Any]] = None,
    *,
    alternative: str = "two_sided",
    n_resample: int = 10000,
    seed: Optional[int] = 42,
) -> float:
    """Paired randomisation test with optional cluster-level sign flips.

    Differences are first averaged inside clusters.  Exact enumeration is
    used for at most 16 clusters; larger samples use a deterministic Monte
    Carlo test with the standard plus-one correction.
    """
    if alternative not in {"two_sided", "greater", "less"}:
        raise ValueError(f"Unknown alternative: {alternative}")
    if cluster_ids is None:
        values = np.asarray(differences, dtype=float)
        values = values[np.isfinite(values)]
    else:
        values, _ = aggregate_by_cluster(differences, cluster_ids)
    if values.size < 2 or np.all(np.abs(values) < 1e-12):
        return 1.0
    observed = float(np.mean(values))

    def as_extreme(null_value: float) -> bool:
        if alternative == "greater":
            return null_value >= observed
        if alternative == "less":
            return null_value <= observed
        return abs(null_value) >= abs(observed)

    if values.size <= 16:
        extreme = 0
        total = 1 << values.size
        for mask in range(total):
            signs = np.asarray([
                1.0 if mask & (1 << index) else -1.0
                for index in range(values.size)
            ])
            extreme += int(as_extreme(float(np.mean(values * signs))))
        return float(extreme / total)

    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(max(int(n_resample), 1)):
        signs = rng.choice((-1.0, 1.0), size=values.size)
        extreme += int(as_extreme(float(np.mean(values * signs))))
    return float((extreme + 1) / (max(int(n_resample), 1) + 1))


def cluster_spearman(
    x: Sequence[float],
    y: Sequence[float],
    cluster_ids: Sequence[Any],
    *,
    n_resample: int = 5000,
    confidence: float = 0.95,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Spearman association after averaging both variables per cluster."""
    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    clusters = np.asarray([str(value) for value in cluster_ids], dtype=object)
    if not (x_array.size == y_array.size == clusters.size):
        raise ValueError("x, y, and cluster_ids must have the same length")
    finite = np.isfinite(x_array) & np.isfinite(y_array)
    grouped: Dict[str, list] = {}
    for x_value, y_value, cluster in zip(x_array[finite], y_array[finite], clusters[finite]):
        grouped.setdefault(str(cluster), []).append((float(x_value), float(y_value)))
    labels = sorted(grouped)
    cluster_x = np.asarray([np.mean([pair[0] for pair in grouped[label]]) for label in labels])
    cluster_y = np.asarray([np.mean([pair[1] for pair in grouped[label]]) for label in labels])
    if len(labels) < 3 or cluster_x.std() < 1e-12 or cluster_y.std() < 1e-12:
        return {"n_clusters": len(labels), "rho": 0.0, "p_value": 1.0, "ci_95": [0.0, 0.0]}
    rho, p_value = spearman_correlation(cluster_x, cluster_y)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(max(int(n_resample), 1)):
        indices = rng.integers(0, len(labels), size=len(labels))
        sample_x = cluster_x[indices]
        sample_y = cluster_y[indices]
        if sample_x.std() < 1e-12 or sample_y.std() < 1e-12:
            continue
        sample_rho, _ = spearman_correlation(sample_x, sample_y)
        if np.isfinite(sample_rho):
            boot.append(sample_rho)
    if boot:
        alpha = 1.0 - confidence
        ci = [
            float(np.percentile(boot, alpha / 2 * 100)),
            float(np.percentile(boot, (1 - alpha / 2) * 100)),
        ]
    else:
        ci = [float(rho), float(rho)]
    return {
        "n_clusters": len(labels),
        "rho": float(rho),
        "p_value": float(p_value),
        "ci_95": ci,
    }


def bootstrap_p_value(
    data: Sequence[float],
    null_value: float,
    n_resample: int = 10000,
    seed: Optional[int] = 42,
) -> float:
    """
    Bootstrap p-value:检验 data 的均值是否显著 ≠ null_value。

    通过 bootstrap 生成均值分布,看 null_value 落在分布外的比例。
    """
    data = np.asarray(data, dtype=float)
    if data.size < 2:
        return 1.0
    rng = np.random.RandomState(seed) if seed is not None else np.random
    boot_means = []
    for _ in range(n_resample):
        sample = rng.choice(data, size=data.size, replace=True)
        boot_means.append(np.mean(sample))
    boot_means = np.array(boot_means)
    # 双侧 p-value
    obs_mean = np.mean(data)
    # 把分布中心移到 null_value,看 obs_mean 在这个零分布中的位置。
    # Add-one correction keeps the p-value strictly positive; returning 0.0
    # is not a valid p-value and breaks downstream FDR correction.
    shifted = boot_means - obs_mean + null_value
    extreme = int(np.sum(np.abs(shifted - null_value) >= np.abs(obs_mean - null_value)))
    return float((extreme + 1) / (len(boot_means) + 1))


# ---------------------------------------------------------------------------
# Paired tests
# ---------------------------------------------------------------------------

def paired_test(
    a: Sequence[float],
    b: Sequence[float],
    method: str = "wilcoxon",
    seed: Optional[int] = 42,
) -> Tuple[float, float]:
    """
    配对检验:a 和 b 的均值是否显著不同。

    method:
    - "t_test":   配对 t 检验(scipy)
    - "wilcoxon": Wilcoxon 符号秩检验(scipy)
    - "bootstrap":配对 bootstrap(无 scipy 依赖)

    Returns
    -------
    (statistic, p_value)
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size != b.size or a.size < 2:
        return (0.0, 1.0)

    if method == "t_test":
        try:
            from scipy.stats import ttest_rel
            t, p = ttest_rel(a, b)
            return (float(t), float(p))
        except ImportError:
            logger.warning("scipy not available; falling back to bootstrap")
            method = "bootstrap"

    if method == "wilcoxon":
        try:
            from scipy.stats import wilcoxon
            # zero_method='wilcox' 忽略零差值
            nonzero = a - b
            if np.all(nonzero == 0):
                return (0.0, 1.0)
            w, p = wilcoxon(a, b)
            return (float(w), float(p))
        except ImportError:
            logger.warning("scipy not available; falling back to bootstrap")
            method = "bootstrap"

    if method == "bootstrap":
        diffs = a - b
        # Return an actual bootstrap p-value rather than a binary CI
        # indicator; p=0.0/1.0 is not a valid p-value and makes downstream
        # FDR correction meaningless.
        p_value = bootstrap_p_value(diffs, 0.0, n_resample=10000, seed=seed)
        return (float(np.mean(diffs)), p_value)

    raise ValueError(f"Unknown method: {method}")


# ---------------------------------------------------------------------------
# FDR correction
# ---------------------------------------------------------------------------

def fdr_correction(
    p_values: Sequence[float],
    method: str = "fdr_bh",
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    FDR 校正(Benjamini-Hochberg)。

    Returns
    -------
    (rejected, p_corrected)
    - rejected: bool array,哪些假设被拒绝
    - p_corrected: float array,校正后的 p 值
    """
    p_values = np.asarray(p_values, dtype=float)
    if p_values.size == 0:
        return (np.array([], dtype=bool), np.array([]))

    try:
        from statsmodels.stats.multitest import multipletests
        rejected, p_corrected, _, _ = multipletests(
            p_values, alpha=alpha, method=method
        )
        return (rejected, p_corrected)
    except ImportError:
        logger.warning("statsmodels not available; using manual BH correction")
        return _manual_bh(p_values, alpha)


def _manual_bh(p_values: np.ndarray, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """手动 Benjamini-Hochberg(无 statsmodels 时回退)。"""
    n = len(p_values)
    order = np.argsort(p_values)
    ranked = p_values[order]
    # 校正:p_adj = p * n / rank
    p_adj = ranked * n / (np.arange(1, n + 1))
    # 确保单调性(从大到小累积取 min)
    p_adj = np.minimum.accumulate(p_adj[::-1])[::-1]
    p_adj = np.clip(p_adj, 0, 1)
    # 恢复原顺序
    p_corrected = np.empty(n)
    p_corrected[order] = p_adj
    # Match statsmodels' ``pvals_corrected <= alpha`` decision rule so the
    # fallback and the primary implementation agree at the boundary.
    rejected = p_corrected <= alpha
    return (rejected, p_corrected)


# ---------------------------------------------------------------------------
# Effect size
# ---------------------------------------------------------------------------

def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """
    Cohen's d 效应量。
    >0.2 小,>0.5 中,>0.8 大。
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2:
        return 0.0
    pooled_std = math.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
    if pooled_std < 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / pooled_std)


def cohens_d_paired(a: Sequence[float], b: Sequence[float]) -> float:
    """配对版本的 Cohen's d(用差值的样本标准差, ddof=1)。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size != b.size or a.size < 2:
        return 0.0
    diffs = a - b
    if diffs.std(ddof=1) < 1e-12:
        return 0.0
    return float(diffs.mean() / diffs.std(ddof=1))


# ---------------------------------------------------------------------------
# Permutation test
# ---------------------------------------------------------------------------

def permutation_test(
    observed: float,
    null_distribution: Sequence[float],
    alternative: str = "two_sided",
) -> float:
    """
    置换检验 p 值。

    Parameters
    ----------
    observed : 观察到的统计量
    null_distribution : 零分布(蒙特卡洛模拟结果)
    alternative : "two_sided" | "greater" | "less"
    """
    null = np.asarray(null_distribution, dtype=float)
    if null.size == 0:
        return 1.0
    if alternative == "two_sided":
        return float(np.mean(np.abs(null) >= np.abs(observed)))
    elif alternative == "greater":
        return float(np.mean(null >= observed))
    elif alternative == "less":
        return float(np.mean(null <= observed))
    raise ValueError(f"Unknown alternative: {alternative}")


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

def spearman_correlation(
    x: Sequence[float],
    y: Sequence[float],
) -> Tuple[float, float]:
    """
    Spearman 等级相关,返回 (rho, p_value)。

    无 scipy 依赖时返回 (rho, 1.0)。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size or x.size < 3:
        return (0.0, 1.0)
    try:
        from scipy.stats import spearmanr
        rho, p = spearmanr(x, y)
        if math.isnan(rho):
            return (0.0, 1.0)
        return (float(rho), float(p))
    except ImportError:
        # 手动计算 rho(无 p-value)
        rx = _average_ranks(x)
        ry = _average_ranks(y)
        std_x = rx.std()
        std_y = ry.std()
        if std_x < 1e-12 or std_y < 1e-12:
            return (0.0, 1.0)
        rho = float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / (std_x * std_y))
        return (rho, _correlation_p_value(rho, int(rx.size)))


def pearson_correlation(
    x: Sequence[float],
    y: Sequence[float],
) -> Tuple[float, float]:
    """Pearson 相关,返回 (r, p_value)。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size or x.size < 2:
        return (0.0, 1.0)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return (0.0, 1.0)
    try:
        from scipy.stats import pearsonr
        r, p = pearsonr(x, y)
        if math.isnan(r):
            return (0.0, 1.0)
        return (float(r), float(p))
    except ImportError:
        r = float(np.mean((x - x.mean()) * (y - y.mean())) / (x.std() * y.std()))
        return (r, _correlation_p_value(r, int(x.size)))


# ---------------------------------------------------------------------------
# Power analysis
# ---------------------------------------------------------------------------

def required_sample_size(
    effect_size: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.8,
) -> Optional[int]:
    """
    功效分析:给定效应量、显著性、功效,返回所需样本量。

    需要 statsmodels。无则返回 None。
    """
    try:
        from statsmodels.stats.power import TTestPower
        power_analysis = TTestPower()
        n = power_analysis.solve_power(
            effect_size=effect_size, alpha=alpha, power=power
        )
        return int(math.ceil(n))
    except ImportError:
        logger.warning("statsmodels not available; cannot compute required sample size")
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Compute average ranks for tied values (scipy convention)."""
    n = len(arr)
    if n == 0:
        return np.array([])
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks



# ---------------------------------------------------------------------------
# Correlation p-values without scipy
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (NR 6.4)."""
    max_iter, eps, fpmin = 200, 3.0e-14, 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_p(t_value: float, degrees_of_freedom: float) -> float:
    """Two-sided Student-t p-value without scipy."""
    if degrees_of_freedom <= 0:
        return 1.0
    x = degrees_of_freedom / (degrees_of_freedom + t_value * t_value)
    value = _betai(degrees_of_freedom / 2.0, 0.5, x)
    return min(1.0, max(0.0, float(value)))


def _correlation_p_value(r: float, n: int) -> float:
    """Two-sided p-value for a Pearson/Spearman correlation."""
    if n < 3:
        return 1.0
    if abs(r) >= 1.0:
        return 0.0
    t_value = r * math.sqrt((n - 2) / (1.0 - r * r))
    return _student_t_two_sided_p(t_value, n - 2)


# ---------------------------------------------------------------------------
# Convenience: full report helper
# ---------------------------------------------------------------------------

def summarize_comparison(
    observed: float,
    baseline: float,
    data: Optional[Sequence[float]] = None,
    null_distribution: Optional[Sequence[float]] = None,
    name: str = "metric",
) -> dict:
    """
    生成一个完整的对比报告。

    Parameters
    ----------
    observed : 观察到的指标值
    baseline : baseline 值(如随机或中心偏置)
    data : 用于 bootstrap CI 的样本(可选)
    null_distribution : 用于 permutation test 的零分布(可选)
    name : 指标名称
    """
    result = {
        "name": name,
        "observed": float(observed),
        "baseline": float(baseline),
        "difference": float(observed - baseline),
        "ci_95": None,
        "p_value": None,
        "effect_size": None,
        "significant": False,
    }

    if data is not None and len(data) >= 2:
        ci = bootstrap_ci(data)
        result["ci_95"] = [ci[0], ci[1]]
        result["significant"] = ci[0] > baseline or ci[1] < baseline

    if null_distribution is not None and len(null_distribution) > 0:
        p = permutation_test(observed, null_distribution)
        result["p_value"] = p
        if p < 0.05:
            result["significant"] = True

    if data is not None and len(data) >= 2:
        null_std = (
            np.std(null_distribution)
            if null_distribution is not None and len(null_distribution) > 0
            else np.std(data)
        )
        if null_std > 1e-12:
            result["effect_size"] = float((observed - baseline) / null_std)

    return result
