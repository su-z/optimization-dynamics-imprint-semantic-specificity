"""Per-query NDCG, development splits, and paired test-query bootstrap intervals."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SEED = 20260724

ALPHAS = np.round(np.arange(-2.0, 2.0001, 0.1), 4)


def percentile_ci(values: np.ndarray, level: float = 0.95) -> list[float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return [float("nan"), float("nan")]
    tail = (1.0 - level) / 2.0
    return [
        float(np.quantile(values, tail)),
        float(np.quantile(values, 1.0 - tail)),
    ]


def paired_bootstrap(
    treatment: Sequence[float],
    baseline: Sequence[float],
    n_boot: int = 10000,
    seed: int = SEED,
) -> dict[str, Any]:
    a = np.asarray(treatment, dtype=float)
    b = np.asarray(baseline, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lower_tail = (1 + int(np.sum(means <= 0))) / (n_boot + 1)
    upper_tail = (1 + int(np.sum(means >= 0))) / (n_boot + 1)
    p_two = min(1.0, 2.0 * min(lower_tail, upper_tail))
    return {
        "mean_difference": float(diff.mean()),
        "ci95": percentile_ci(means),
        "p_two_sided_bootstrap": p_two,
        "n_pairs": int(len(diff)),
        "n_boot": n_boot,
    }


def ndcg_at_10(scores: np.ndarray, relevant: set[int]) -> float:
    if not relevant:
        return float("nan")
    k = min(10, len(scores))
    if k == len(scores):
        top = np.argsort(-scores)[:k]
    else:
        top_unsorted = np.argpartition(-scores, k - 1)[:k]
        top = top_unsorted[np.argsort(-scores[top_unsorted])]
    gains = np.fromiter((1.0 if int(i) in relevant else 0.0 for i in top), dtype=float)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gains * discounts))
    ideal_n = min(k, len(relevant))
    idcg = float(np.sum(discounts[:ideal_n]))
    return dcg / idcg if idcg > 0 else 0.0


def stratified_split(
    ids: Sequence[str], strata: Sequence[Any], seed: int = SEED
) -> tuple[list[int], list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for i, stratum in enumerate(strata):
        grouped[str(stratum)].append(i)
    rng = random.Random(seed)
    dev, test = [], []
    for key in sorted(grouped):
        indices = grouped[key][:]
        rng.shuffle(indices)
        cut = max(1, len(indices) // 2)
        dev.extend(indices[:cut])
        test.extend(indices[cut:])
    assert dev and test and not (set(dev) & set(test))
    return sorted(dev), sorted(test)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def query_metric_matrix(
    cosine: np.ndarray,
    norms: np.ndarray,
    qrels: Sequence[set[int]],
    alphas: np.ndarray = ALPHAS,
) -> np.ndarray:
    """Return [n_alpha, n_query] NDCG@10 for document-only norm weighting."""
    cosine = np.asarray(cosine, dtype=np.float32)
    log_norms = np.log(np.asarray(norms, dtype=np.float64).clip(min=1e-12))
    result = np.empty((len(alphas), cosine.shape[0]), dtype=np.float64)
    for ai, alpha in enumerate(alphas):
        weights = np.exp(float(alpha) * log_norms).astype(np.float32)
        scores = cosine * weights[None, :]
        result[ai] = [ndcg_at_10(scores[qi], qrels[qi]) for qi in range(len(qrels))]
    return result


def select_and_evaluate(
    metric_matrix: np.ndarray,
    dev_indices: Sequence[int],
    test_indices: Sequence[int],
    alphas: np.ndarray = ALPHAS,
    seed: int = SEED,
) -> dict[str, Any]:
    dev_mean = metric_matrix[:, dev_indices].mean(axis=1)
    best_value = float(dev_mean.max())
    tied = np.flatnonzero(np.isclose(dev_mean, best_value, rtol=0, atol=1e-12))
    # Deterministic conservative tie break: choose the exponent closest to zero.
    best_idx = int(tied[np.argmin(np.abs(alphas[tied]))])
    zero_idx = int(np.flatnonzero(np.isclose(alphas, 0.0))[0])
    treatment = metric_matrix[best_idx, test_indices]
    baseline = metric_matrix[zero_idx, test_indices]
    paired = paired_bootstrap(treatment, baseline, seed=seed)
    base_mean = float(np.mean(baseline))
    gain_pct = 100.0 * paired["mean_difference"] / base_mean if base_mean else float("nan")
    paired["relative_gain_pct"] = gain_pct
    paired["relative_gain_ci95_pct_denominator_fixed"] = [
        100.0 * x / base_mean for x in paired["ci95"]
    ]
    result = {
        "selected_alpha": float(alphas[best_idx]),
        "dev_ndcg_at_10": float(dev_mean[best_idx]),
        "test_ndcg_at_10": float(np.mean(treatment)),
        "cosine_test_ndcg_at_10": base_mean,
        "paired_vs_cosine": paired,
        "test_per_query": treatment.tolist(),
        "cosine_test_per_query": baseline.tolist(),
        "dev_curve": {f"{float(a):+.1f}": float(v) for a, v in zip(alphas, dev_mean)},
    }
    return result
