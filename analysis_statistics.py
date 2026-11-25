"""Statistics functions extracted verbatim from the original analysis code."""

import random
from typing import List

import numpy as np

def paired_randomization_pvalue(
    baseline_values: List[float],
    target_values: List[float],
    iterations: int = 20000,
    seed: int = 42,
) -> float:
    diffs = [target - baseline for baseline, target in zip(baseline_values, target_values)]
    if not diffs:
        return 1.0

    observed = abs(sum(diffs) / len(diffs))
    if observed == 0:
        return 1.0

    rng = random.Random(seed)
    extreme = 0
    for _ in range(iterations):
        signed_sum = 0.0
        for diff in diffs:
            signed_sum += diff if rng.random() < 0.5 else -diff
        sampled = abs(signed_sum / len(diffs))
        if sampled >= observed:
            extreme += 1

    return (extreme + 1) / (iterations + 1)


def holm_adjust(pvalues):
    values = np.asarray(pvalues, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid p-values")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = previous
    return adjusted.tolist()


def paired_analysis(baseline, target, fold_ids, permutations, bootstraps, seed):
    a, b = np.asarray(baseline, dtype=float), np.asarray(target, dtype=float)
    fold_ids = np.asarray(fold_ids)
    if (a.ndim != 1 or b.shape != a.shape or fold_ids.shape != a.shape or a.size < 2
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or ((a < 0) | (a > 1) | (b < 0) | (b > 1)).any()
            or permutations < 1 or bootstraps < 1):
        raise ValueError("Expected finite, matched query metrics and positive resampling counts")
    groups = [np.flatnonzero(fold_ids == fold) for fold in np.unique(fold_ids)]
    weights = np.empty(a.size)
    for group in groups:
        weights[group] = 1.0 / (len(groups) * group.size)
    differences = b - a
    # The existing routine averages its input. Scale to the table's equal-fold mean.
    scaled = (a.size * weights * differences).tolist()
    pvalue = paired_randomization_pvalue(
        [0.0] * a.size, scaled, iterations=permutations, seed=seed)
    rng = np.random.default_rng(seed)
    samples = np.zeros(bootstraps)
    for group in groups:
        indices = rng.integers(0, group.size, size=(bootstraps, group.size))
        samples += differences[group][indices].mean(axis=1) / len(groups)
    ci = np.quantile(samples, [0.025, 0.975], method="linear").tolist()
    return {
        "query_count": int(a.size),
        "baseline_fold_mean": float(weights @ a),
        "target_fold_mean": float(weights @ b),
        "delta_fold_mean": float(weights @ differences),
        "delta_pooled_query_mean": float(differences.mean()),
        "conditional_ci95": ci,
        "p_raw": pvalue,
        "target_wins": int((differences > 1e-12).sum()),
        "ties": int((np.abs(differences) <= 1e-12).sum()),
        "baseline_wins": int((differences < -1e-12).sum()),
        "fold_differences": [float(differences[group].mean()) for group in groups],
    }
