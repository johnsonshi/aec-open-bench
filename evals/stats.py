"""Statistical uncertainty, cluster bootstrap, repeat metrics, and budget inversion.

Uses strictly Python stdlib + NumPy (no SciPy) so every metric runs identically
on local workstations and inside minimal GPU runner containers.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

_MAX_MATRIX_ELEMS = 4_000_000  # ~32 MB peak int64 index buffer per chunk


def _normalize_weights(
    strata_keys: list[str],
    stratum_weights: Mapping[str, float] | None,
) -> dict[str, float]:
    """Return normalized stratum weights summing to 1.0."""
    if not strata_keys:
        raise ValueError("item_scores_by_stratum must contain at least one stratum")
    if stratum_weights is None:
        w = 1.0 / len(strata_keys)
        return {k: w for k in strata_keys}
    raw: dict[str, float] = {}
    for k in strata_keys:
        if k not in stratum_weights:
            raise KeyError(f"Missing stratum weight for stratum '{k}'")
        val = float(stratum_weights[k])
        if val <= 0.0 or not math.isfinite(val):
            raise ValueError(f"Stratum weight for '{k}' must be finite and > 0, got {val}")
        raw[k] = val
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


def paired_stratified_cluster_bootstrap(
    item_scores_by_stratum: Mapping[str, Sequence[float]],
    stratum_weights: Mapping[str, float] | None = None,
    n_resamples: int = 10000,
    seed: int = 20261129,
) -> tuple[float, float, float, float]:
    """Compute stratified cluster bootstrap mean, 95% percentile CI, and SE.

    Each element in `item_scores_by_stratum[stratum]` is one independent cluster
    (e.g., an item's mean score across repeats or a document-level score).

    Args:
        item_scores_by_stratum: Mapping from stratum name to sequence of cluster scores.
        stratum_weights: Optional mapping `{stratum: N_h}` for Horvitz-Thompson
            eligible-population weighting. If `None`, applies equal macro-balanced
            weight (`1 / H`) to every stratum.
        n_resamples: Number of bootstrap resamples (default 10,000).
        seed: Deterministic NumPy RNG seed.

    Returns:
        `(mean, ci_low, ci_high, se)`.
    """
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    strata_keys = sorted(item_scores_by_stratum.keys())
    weights = _normalize_weights(strata_keys, stratum_weights)

    arrays: dict[str, np.ndarray] = {}
    for k in strata_keys:
        arr = np.asarray(item_scores_by_stratum[k], dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(f"Stratum '{k}' must be a non-empty 1D sequence")
        arrays[k] = arr

    point_mean = float(sum(weights[k] * float(arrays[k].mean()) for k in strata_keys))
    rng = np.random.default_rng(seed)
    boot_means = np.zeros(n_resamples, dtype=np.float64)

    for k in strata_keys:
        arr = arrays[k]
        n_h = int(arr.size)
        w_h = weights[k]
        if n_h == 1:
            boot_means += w_h * arr[0]
            continue
        batch = max(1, min(n_resamples, _MAX_MATRIX_ELEMS // n_h))
        offset = 0
        while offset < n_resamples:
            cur = min(batch, n_resamples - offset)
            idx = rng.integers(0, n_h, size=(cur, n_h))
            boot_means[offset : offset + cur] += w_h * arr[idx].mean(axis=1)
            offset += cur

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    se = float(np.std(boot_means, ddof=1)) if n_resamples > 1 else 0.0
    return point_mean, float(ci_low), float(ci_high), se


def paired_bootstrap_diff(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    strata: Sequence[str],
    n_resamples: int = 10000,
    seed: int = 20261129,
    *,
    stratum_weights: Mapping[str, float] | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Paired stratified cluster bootstrap for difference (`A - B`) and ratio (`A / B`).

    Resamples the EXACT same item indices within each stratum for both `scores_a`
    and `scores_b` so cross-model item correlation is preserved (e.g. BF16 vs FP8
    endpoint parity, JSON vs Image modality gap, or pairwise model rankings).

    Args:
        scores_a: Per-cluster scores for system A (numerator of ratio).
        scores_b: Per-cluster scores for system B (denominator of ratio).
        strata: Stratum label for each cluster (same length as `scores_a`/`scores_b`).
        n_resamples: Number of bootstrap resamples (default 10,000).
        seed: Deterministic NumPy RNG seed.
        stratum_weights: Optional `{stratum: N_h}` for Horvitz-Thompson weighting;
            `None` uses macro-balanced equal stratum weights.

    Returns:
        `(diff, ci_low, ci_high, ratio, ratio_ci_low, ratio_ci_high)`.
    """
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1:
        raise ValueError("scores_a and scores_b must be 1D sequences")
    if not (arr_a.size == arr_b.size == len(strata)):
        raise ValueError(
            f"Length mismatch: scores_a={arr_a.size}, scores_b={arr_b.size}, strata={len(strata)}"
        )
    if arr_a.size == 0:
        raise ValueError("scores_a, scores_b, and strata must be non-empty")

    grouped_idx: dict[str, list[int]] = {}
    for i, s in enumerate(strata):
        grouped_idx.setdefault(str(s), []).append(i)

    strata_keys = sorted(grouped_idx.keys())
    weights = _normalize_weights(strata_keys, stratum_weights)

    mean_a = 0.0
    mean_b = 0.0
    boot_a = np.zeros(n_resamples, dtype=np.float64)
    boot_b = np.zeros(n_resamples, dtype=np.float64)
    rng = np.random.default_rng(seed)

    for k in strata_keys:
        idxs = np.asarray(grouped_idx[k], dtype=np.int64)
        sub_a = arr_a[idxs]
        sub_b = arr_b[idxs]
        n_h = int(idxs.size)
        w_h = weights[k]

        mean_a += w_h * float(sub_a.mean())
        mean_b += w_h * float(sub_b.mean())

        if n_h == 1:
            boot_a += w_h * sub_a[0]
            boot_b += w_h * sub_b[0]
            continue

        batch = max(1, min(n_resamples, _MAX_MATRIX_ELEMS // n_h))
        offset = 0
        while offset < n_resamples:
            cur = min(batch, n_resamples - offset)
            draw = rng.integers(0, n_h, size=(cur, n_h))
            boot_a[offset : offset + cur] += w_h * sub_a[draw].mean(axis=1)
            boot_b[offset : offset + cur] += w_h * sub_b[draw].mean(axis=1)
            offset += cur

    diff = float(mean_a - mean_b)
    boot_diff = boot_a - boot_b
    ci_low, ci_high = np.percentile(boot_diff, [2.5, 97.5])

    if mean_b == 0.0:
        ratio = math.nan
    else:
        ratio = float(mean_a / mean_b)

    nonzero = boot_b != 0.0
    if np.any(nonzero):
        boot_ratio = boot_a[nonzero] / boot_b[nonzero]
        r_low, r_high = np.percentile(boot_ratio, [2.5, 97.5])
        ratio_ci_low, ratio_ci_high = float(r_low), float(r_high)
    else:
        ratio_ci_low, ratio_ci_high = math.nan, math.nan

    return (
        diff,
        float(ci_low),
        float(ci_high),
        ratio,
        ratio_ci_low,
        ratio_ci_high,
    )


def wilson_ci(
    successes: int,
    n: int,
    z: float = 1.959963984540054,
) -> tuple[float, float, float]:
    """Exact Wilson score confidence interval for a binomial proportion.

    Args:
        successes: Number of positive outcomes `k` (`0 <= k <= n`).
        n: Total trials (`n >= 0`).
        z: Standard normal quantile (default 95% two-sided: `1.959963984540054`).

    Returns:
        `(rate, ci_low, ci_high)`.
    """
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"Invalid binomial parameters: successes={successes}, n={n}")
    if n == 0:
        return 0.0, 0.0, 1.0

    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


def compute_repeat_metrics(
    per_item_repeat_passes: Sequence[Sequence[bool | int | float]],
) -> dict[str, Any]:
    """Compute stochastic repeat stability metrics across `k` independent runs.

    Args:
        per_item_repeat_passes: Sequence of length `N` where each entry contains
            `k` binary pass indicators (`0`/`1` or `False`/`True`) for that item.

    Returns:
        Dict with `pass_at_1`, `pass_at_k`, `pass_pow_k`, `repeat_sd`,
        `pass_count_histogram` (`{"0": ..., "1": ..., ..., "<k>": ...}`),
        `instability_gap` (`pass_at_k - pass_pow_k`), `k`, and `n_items`.
    """
    if not per_item_repeat_passes:
        raise ValueError("per_item_repeat_passes must be non-empty")

    item_lists: list[list[int]] = []
    max_k = 0
    for idx, row in enumerate(per_item_repeat_passes):
        if len(row) == 0:
            raise ValueError(f"Item {idx} has empty repeat sequence")
        bits = [1 if bool(v) else 0 for v in row]
        item_lists.append(bits)
        if len(bits) > max_k:
            max_k = len(bits)

    n_items = len(item_lists)
    hist: dict[str, int] = {str(c): 0 for c in range(max_k + 1)}

    pass_at_1_vals: list[float] = []
    pass_at_k_vals: list[float] = []
    pass_pow_k_vals: list[float] = []

    for bits in item_lists:
        c = sum(bits)
        k_i = len(bits)
        hist[str(c)] = hist.get(str(c), 0) + 1
        pass_at_1_vals.append(c / k_i)
        pass_at_k_vals.append(1.0 if c >= 1 else 0.0)
        pass_pow_k_vals.append(1.0 if c == k_i else 0.0)

    pass_at_1 = float(sum(pass_at_1_vals) / n_items)
    pass_at_k = float(sum(pass_at_k_vals) / n_items)
    pass_pow_k = float(sum(pass_pow_k_vals) / n_items)

    # Repeat-to-repeat SD across the k run-level accuracies (when k >= 2).
    run_accs: list[float] = []
    for r in range(max_k):
        vals_r = [bits[r] for bits in item_lists if r < len(bits)]
        if vals_r:
            run_accs.append(sum(vals_r) / len(vals_r))
    if len(run_accs) > 1:
        repeat_sd = float(np.std(np.asarray(run_accs, dtype=np.float64), ddof=1))
    else:
        repeat_sd = 0.0

    return {
        "pass_at_1": pass_at_1,
        "pass_at_k": pass_at_k,
        "pass_pow_k": pass_pow_k,
        "repeat_sd": repeat_sd,
        "instability_gap": float(pass_at_k - pass_pow_k),
        "pass_count_histogram": hist,
        "k": max_k,
        "n_items": n_items,
    }


def budget_inversion_score(
    items: Sequence[Mapping[str, Any]],
    output_tps: float,
    wall_budget_s: float,
) -> dict[str, float | int]:
    """Simulate accuracy under a studio wall-clock latency budget.

    Any item whose generation duration `completion_tokens / output_tps` exceeds
    `wall_budget_s` is scored `0.0`.

    Args:
        items: Sequence of per-item dicts containing `completion_tokens` and one of
            `score`, `correct`, `passed`, or `reward`.
        output_tps: Sustained output tokens/second (> 0).
        wall_budget_s: Wall-clock budget in seconds (> 0), e.g. 60.0 or 300.0.

    Returns:
        Dict with `raw_score`, `budgeted_score`, `drop`, `overrun_count`,
        `overrun_rate`, `n_items`, `output_tps`, and `wall_budget_s`.
    """
    if output_tps <= 0.0 or not math.isfinite(output_tps):
        raise ValueError(f"output_tps must be finite and > 0, got {output_tps}")
    if wall_budget_s <= 0.0 or not math.isfinite(wall_budget_s):
        raise ValueError(f"wall_budget_s must be finite and > 0, got {wall_budget_s}")
    if not items:
        return {
            "raw_score": 0.0,
            "budgeted_score": 0.0,
            "drop": 0.0,
            "overrun_count": 0,
            "overrun_rate": 0.0,
            "n_items": 0,
            "output_tps": float(output_tps),
            "wall_budget_s": float(wall_budget_s),
        }

    raw_sum = 0.0
    budgeted_sum = 0.0
    overruns = 0

    for item in items:
        if "score" in item:
            s = float(item["score"])
        elif "reward" in item:
            s = float(item["reward"])
        elif "correct" in item:
            s = 1.0 if item["correct"] else 0.0
        elif "passed" in item:
            s = 1.0 if item["passed"] else 0.0
        else:
            raise KeyError("Item must contain one of: score, reward, correct, passed")

        tokens = float(item.get("completion_tokens", 0.0))
        est_wall_s = tokens / output_tps
        raw_sum += s
        if est_wall_s > wall_budget_s:
            overruns += 1
        else:
            budgeted_sum += s

    n = len(items)
    raw_score = raw_sum / n
    budgeted_score = budgeted_sum / n
    return {
        "raw_score": float(raw_score),
        "budgeted_score": float(budgeted_score),
        "drop": float(raw_score - budgeted_score),
        "overrun_count": overruns,
        "overrun_rate": float(overruns / n),
        "n_items": n,
        "output_tps": float(output_tps),
        "wall_budget_s": float(wall_budget_s),
    }


def _chi2_survival_function(x: float, df: int) -> float:
    """Exact upper tail P(Chi^2_df >= x) for integer df >= 1 without SciPy."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if x <= 0.0:
        return 1.0
    z = x / 2.0
    if df % 2 == 0:
        # Regularized upper incomplete gamma Q(k, z) = exp(-z) * sum_{j=0}^{k-1} z^j / j!
        k = df // 2
        term = 1.0
        total = 1.0
        for j in range(1, k):
            term *= z / j
            total += term
        return float(max(0.0, min(1.0, math.exp(-z) * total)))
    else:
        # Base Q(1/2, z) = erfc(sqrt(z)), recurrence Q(a+1, z) = Q(a, z) + z^a * exp(-z) / Gamma(a+1)
        q = math.erfc(math.sqrt(z))
        a = 0.5
        steps = (df - 1) // 2
        for _ in range(steps):
            q += math.exp(a * math.log(z) - z - math.lgamma(a + 1.0))
            a += 1.0
        return float(max(0.0, min(1.0, q)))


def chi_square_position_prior(
    pred_counts: Mapping[str, int],
    gt_counts: Mapping[str, int],
) -> dict[str, Any]:
    """GT-conditioned position-prior chi-square goodness-of-fit test.

    Compares the empirical predicted option-letter distribution against the
    expected distribution proportional to the ground-truth answer distribution.
    """
    labels = sorted(k for k, v in gt_counts.items() if v > 0)
    total_gt = sum(gt_counts[k] for k in labels)
    total_pred = sum(pred_counts.get(k, 0) for k in labels)
    if len(labels) < 2 or total_gt == 0 or total_pred == 0:
        return {
            "chi2": 0.0,
            "df": max(0, len(labels) - 1),
            "p_value": 1.0,
            "total_pred": total_pred,
            "observed": {k: int(pred_counts.get(k, 0)) for k in labels},
            "expected": {k: 0.0 for k in labels},
        }

    chi2 = 0.0
    expected: dict[str, float] = {}
    observed: dict[str, int] = {}
    for k in labels:
        obs = int(pred_counts.get(k, 0))
        exp = total_pred * (gt_counts[k] / total_gt)
        observed[k] = obs
        expected[k] = float(exp)
        if exp > 0.0:
            chi2 += ((obs - exp) ** 2) / exp

    df = len(labels) - 1
    p_value = _chi2_survival_function(chi2, df)
    return {
        "chi2": float(chi2),
        "df": df,
        "p_value": float(p_value),
        "total_pred": total_pred,
        "observed": observed,
        "expected": expected,
    }
