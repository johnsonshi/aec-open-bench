"""Canonical data warehouse aggregator and strict numerical reconciliation verifier.

Aggregates raw per-profile evaluation & vLLM performance artifacts under `results/<profile_id>/`
and infeasible logs under `results/infeasible/` together with the timestamped Azure pricing
snapshot into one canonical, unrounded `results/warehouse.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from viz.theme import canonical_lab, get_lab_color, infer_architecture_type

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # Pure-Python deterministic fallback available

Z_95 = 1.959963984540054  # Standard normal 97.5th percentile for 95% Wilson CI
UTILIZATION_LEVELS = (0.25, 0.50, 0.80)
PRICING_TIER_KEYS = ("payg", "sp_1yr", "ri_1yr", "sp_3yr", "ri_3yr", "spot")
DEFAULT_BOOTSTRAP_RESAMPLES = 10000
DEFAULT_BOOTSTRAP_SEED = 20261129

DEFAULT_ARCHSI_DIMENSIONS = (
    "Metric Geometry",
    "Topology & Adjacency",
    "Multi-View & 3D",
    "Symbol & Plan Reading",
    "Layout Synthesis",
)

DEFAULT_STIRRUP_TOOLS = (
    "view_image",
    "crop_zoom",
    "ocr",
    "calc",
    "inspect",
    "answer_write",
    "noop",
)

_NOMIC_TAXONOMY_TO_STIRRUP: dict[str, str] = {
    "view_image": "view_image",
    "crop_zoom_render": "crop_zoom",
    "crop_zoom": "crop_zoom",
    "ocr_text_extract": "ocr",
    "ocr": "ocr",
    "measurement_calc": "calc",
    "calc": "calc",
    "file_inspect": "inspect",
    "inspect": "inspect",
    "answer_write": "answer_write",
    "commentary_noop": "noop",
    "noop": "noop",
}


# ---------------------------------------------------------------------------
# Statistical Primitives (Exact Wilson CI & Stratified Cluster Bootstrap)
# ---------------------------------------------------------------------------

def wilson_ci(successes: int | float, total: int | float, z: float = Z_95) -> tuple[float, float, float]:
    """Return (rate_pct, ci_low_pct, ci_high_pct) using exact Wilson score interval."""
    n = float(total)
    if n <= 0.0:
        return 0.0, 0.0, 0.0
    k = max(0.0, min(float(successes), n))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return p * 100.0, low * 100.0, high * 100.0


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def _filter_archsibench_core_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep strictly core ArchSIBench items (never option-permutation or rotation probes)."""
    out: list[dict[str, Any]] = []
    for row in rows:
        if "track" in row and row["track"] is not None:
            if str(row["track"]).strip().lower() != "core":
                continue
        if row.get("probe_type") or row.get("is_probe"):
            continue
        item_id = str(row.get("item_id") or row.get("id") or "")
        if item_id.endswith(("__perm", "__rot90")):
            continue
        out.append(row)
    return out


def _filter_aecv_core_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep strictly core AECV-Bench items (orig / unperturbed, never robustness probes)."""
    out: list[dict[str, Any]] = []
    for row in rows:
        if "track" in row and row["track"] is not None:
            if str(row["track"]).strip().lower() != "core":
                continue
        if "transform" in row and row["transform"] is not None:
            if str(row["transform"]).strip().lower() not in ("orig", "original", "none", ""):
                continue
        if "perturbation" in row and row["perturbation"] is not None:
            if str(row["perturbation"]).strip().lower() not in ("orig", "original", "none", ""):
                continue
        if row.get("is_probe") or row.get("probe_type"):
            continue
        out.append(row)
    return out


def _filter_floorplanqa_items(
    rows: list[dict[str, Any]],
    condition: str,
) -> list[dict[str, Any]]:
    """Filter FloorplanQA-Fresh items strictly by modality/condition (never mixing modalities)."""
    target = condition.strip().lower()
    has_condition_field = any(
        (r.get("condition") is not None) or (r.get("modality") is not None)
        for r in rows
    )
    if not has_condition_field:
        return list(rows) if target == "image_only" else []
    out: list[dict[str, Any]] = []
    for row in rows:
        val = row.get("condition")
        if val is None:
            val = row.get("modality")
        if val is not None and str(val).strip().lower() == target:
            out.append(row)
    return out


def _extract_cluster_scores(
    rows: list[dict[str, Any]],
    *,
    benchmark: str = "generic",
) -> dict[str, list[float]]:
    """Group item-level JSONL records into {stratum: [cluster_mean_score_0_100, ...]}.

    Deduplicates appended retry rows by `(stratum, cluster_id, repeat_key)` keeping the
    latest valid non-transport-error record so retried failed attempts never corrupt CIs.
    """
    deduped: dict[tuple[str, str, str], tuple[bool, float]] = {}
    for idx, row in enumerate(rows):
        if benchmark == "nomic_aec":
            stratum = str(
                row.get("family_key")
                or row.get("stratum")
                or row.get("family")
                or row.get("subtask")
                or "default"
            )
            cluster_id = str(
                row.get("task_id")
                or row.get("cluster_id")
                or row.get("doc_id")
                or row.get("item_id")
                or row.get("id")
                or f"row_{idx}"
            )
            raw_score = _first_present(
                row, "native_reward", "score", "reward", "binary_pass", "correct", "accuracy"
            )
        elif benchmark == "aecv_bench":
            stratum = str(row.get("stratum") or "all_plans")
            cluster_id = str(
                row.get("plan_id")
                or row.get("cluster_id")
                or row.get("doc_id")
                or row.get("item_id")
                or row.get("id")
                or f"row_{idx}"
            )
            raw_score = _first_present(
                row, "element_accuracy", "score", "accuracy", "correct", "reward"
            )
        elif benchmark == "floorplanqa_fresh":
            stratum = str(
                row.get("task_family")
                or row.get("stratum")
                or row.get("family")
                or row.get("subtask")
                or "default"
            )
            cluster_id = str(
                row.get("item_id")
                or row.get("cluster_id")
                or row.get("layout_id")
                or row.get("id")
                or f"row_{idx}"
            )
            raw_score = _first_present(row, "score", "correct", "accuracy", "reward")
        else:
            stratum = str(
                row.get("stratum")
                or row.get("sub_task_type")
                or row.get("subtask")
                or row.get("family_key")
                or row.get("task_family")
                or row.get("family")
                or "default"
            )
            cluster_id = str(
                row.get("cluster_id")
                or row.get("doc_id")
                or row.get("item_id")
                or row.get("plan_id")
                or row.get("task_id")
                or row.get("id")
                or f"row_{idx}"
            )
            raw_score = _first_present(
                row, "score", "correct", "native_reward", "reward", "element_accuracy", "accuracy"
            )

        if raw_score is None:
            continue
        if isinstance(raw_score, bool):
            val = 100.0 if raw_score else 0.0
        else:
            val = float(raw_score)
            if 0.0 <= val <= 1.0 and not row.get("is_pct", False):
                val *= 100.0

        is_transport_err = bool(
            row.get("transport_error")
            or row.get("api_error")
            or str(row.get("stop_reason") or "").lower() in ("api_error", "request_timeout", "transport_error")
            or str(row.get("error_type") or "").lower() in ("transport", "timeout", "connection")
        )
        rep_val = _first_present(row, "repeat", "repeat_idx", "seed")
        rep_key = str(rep_val) if rep_val is not None else f"seq_{idx}"
        key = (stratum, cluster_id, rep_key)
        prev = deduped.get(key)
        # Prefer any valid non-transport-error attempt over a failed transport attempt;
        # among same validity class, keep the latest appended record.
        if prev is None or (prev[0] and not is_transport_err) or (prev[0] == is_transport_err):
            deduped[key] = (is_transport_err, val)

    strata_clusters: dict[str, dict[str, list[float]]] = {}
    for (stratum, cluster_id, _rep_key), (is_err, val) in deduped.items():
        if is_err:
            continue
        strata_clusters.setdefault(stratum, {}).setdefault(cluster_id, []).append(val)

    out: dict[str, list[float]] = {}
    for stratum in sorted(strata_clusters.keys()):
        cdict = strata_clusters[stratum]
        out[stratum] = [
            sum(vals) / len(vals) for _, vals in sorted(cdict.items()) if vals
        ]
    return out


def stratified_cluster_bootstrap(
    strata_scores: dict[str, list[float]],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    stratum_weights: dict[str, float] | None = None,
) -> tuple[float, float, float, list[float]]:
    """Compute stratified cluster bootstrap mean and 95% percentile CI.

    Returns (point_mean, ci_low, ci_high, bootstrap_distribution).
    Uses NumPy when installed for speed, with an exact deterministic stdlib fallback.
    """
    valid_strata = [(s, vals) for s, vals in sorted(strata_scores.items()) if vals]
    if not valid_strata:
        return 0.0, 0.0, 0.0, []

    raw_weights: list[float] = []
    for s, _ in valid_strata:
        if stratum_weights and s in stratum_weights:
            raw_weights.append(float(stratum_weights[s]))
        else:
            raw_weights.append(1.0)
    w_sum = sum(raw_weights)
    norm_weights = [w / w_sum for w in raw_weights]

    point_mean = sum(
        w * (sum(vals) / len(vals)) for w, (_, vals) in zip(norm_weights, valid_strata)
    )

    if np is not None:
        rng = np.random.default_rng(seed)
        boot = np.zeros(n_resamples, dtype=np.float64)
        for w, (_, vals) in zip(norm_weights, valid_strata):
            arr = np.asarray(vals, dtype=np.float64)
            n = arr.shape[0]
            idx = rng.integers(0, n, size=(n_resamples, n))
            boot += w * arr[idx].mean(axis=1)
        lo = float(np.percentile(boot, 2.5))
        hi = float(np.percentile(boot, 97.5))
        return point_mean, lo, hi, boot.tolist()

    # Pure-Python deterministic fallback
    py_rng = random.Random(seed)
    boot_list = [0.0] * n_resamples
    for w, (_, vals) in zip(norm_weights, valid_strata):
        n = len(vals)
        inv_n = w / n
        for b in range(n_resamples):
            s_val = 0.0
            for _ in range(n):
                s_val += vals[py_rng.randrange(n)]
            boot_list[b] += s_val * inv_n
    sorted_boot = sorted(boot_list)
    lo_idx = max(0, min(n_resamples - 1, int(round(0.025 * (n_resamples - 1)))))
    hi_idx = max(0, min(n_resamples - 1, int(round(0.975 * (n_resamples - 1)))))
    return point_mean, sorted_boot[lo_idx], sorted_boot[hi_idx], boot_list


# ---------------------------------------------------------------------------
# Pricing & Unit Economics Formulas (METHODOLOGY.md §6.3)
# ---------------------------------------------------------------------------

def load_pricing_snapshot(pricing_path: Path) -> dict[str, Any]:
    """Load Azure centralus A100 80GB pricing snapshot with exact unrounded rates."""
    raw = json.loads(pricing_path.read_text(encoding="utf-8"))
    compute = raw.get("compute", {})
    sku_name = "Standard_NC24ads_A100_v4"
    sku = compute.get(sku_name) or next(iter(compute.values()))
    rates = {
        "payg": float(sku["payg_per_hour"]),
        "sp_1yr": float(sku["savings_plan_1yr_per_hour"]),
        "ri_1yr": float(sku["reserved_1yr_effective_per_hour"]),
        "sp_3yr": float(sku["savings_plan_3yr_per_hour"]),
        "ri_3yr": float(sku["reserved_3yr_effective_per_hour"]),
        "spot": float(sku["spot_per_hour"]),
    }
    return {
        "snapshot_utc": raw.get("snapshot_utc", ""),
        "source": raw.get("source", ""),
        "region": raw.get("region", "centralus"),
        "currency": raw.get("currency", "USD"),
        "sku": sku_name,
        "gpu_model": sku.get("gpu_model", "NVIDIA A100 80GB PCIe"),
        "rates_per_hour": rates,
    }


def compute_cost_per_100_tasks(rate_per_hour: float, gpu_sec_per_task: float, utilization: float) -> float:
    """Exact METHODOLOGY §6.3 formula: 100 * (R_GPU / (3600 * u)) * GPU-Sec/Task(c)."""
    return 100.0 * (rate_per_hour / (3600.0 * utilization)) * gpu_sec_per_task


def compute_cost_per_1m_out_tokens(rate_per_hour: float, sustained_agg_out_tps: float, utilization: float) -> float:
    """Exact METHODOLOGY §6.3 formula: (R_GPU / (3600 * AggOutTPS * u)) * 1e6."""
    if sustained_agg_out_tps <= 0.0:
        return 0.0
    return (rate_per_hour / (3600.0 * sustained_agg_out_tps * utilization)) * 1_000_000.0


# ---------------------------------------------------------------------------
# Flexible Raw Artifact Readers
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _first_present(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _to_pct(val: Any, explicit_pct: bool | None = None, default: float | None = None) -> float | None:
    if val is None:
        return default
    fv = float(val)
    if explicit_pct is True:
        return fv
    if explicit_pct is False:
        return fv * 100.0
    # Auto: values in [-1, 1] are treated as fractions unless caller marks explicit_pct=True
    if -1.0 <= fv <= 1.0:
        return fv * 100.0
    return fv


def _pct_from_keys(
    d: dict[str, Any],
    pct_keys: tuple[str, ...] = (),
    frac_keys: tuple[str, ...] = (),
) -> tuple[float | None, bool]:
    """Read a percentage or fraction metric without fabricating defaults.

    Returns (value_in_pct_or_None, came_from_pct_scale).
    """
    for k in pct_keys:
        if k in d and d[k] is not None:
            return float(d[k]), True
    for k in frac_keys:
        if k in d and d[k] is not None:
            raw = float(d[k])
            if -1.0 <= raw <= 1.0:
                return raw * 100.0, False
            return raw, True
    return None, False


def _extract_ci_half(
    summary: dict[str, Any],
    *,
    used_pct: bool = False,
    pair_keys: tuple[str, ...] = (),
    dict_ci_paths: tuple[tuple[str, ...], ...] = (),
    ci_half_keys: tuple[str, ...] = (
        "ci_95_half_pct",
        "ci95_half_pct",
        "ci_half_pct",
        "ci_95_half",
        "ci95_half",
    ),
    ci_low_keys: tuple[str, ...] = (
        "ci_95_low_pct",
        "ci95_low_pct",
        "ci_low_pct",
        "ci_95_low",
        "ci95_low",
    ),
    ci_high_keys: tuple[str, ...] = (
        "ci_95_high_pct",
        "ci95_high_pct",
        "ci_high_pct",
        "ci_95_high",
        "ci95_high",
    ),
) -> float | None:
    """Extract 95% CI half-width in percentage points, or None if unavailable."""
    for path in dict_ci_paths:
        cur: Any = summary
        for seg in path:
            cur = cur.get(seg) if isinstance(cur, dict) else None
        if isinstance(cur, dict) and cur.get("ci_low") is not None and cur.get("ci_high") is not None:
            lo_f = float(cur["ci_low"])
            hi_f = float(cur["ci_high"])
            if not used_pct and -1.0 <= lo_f <= 1.0 and -1.0 <= hi_f <= 1.0:
                lo_f *= 100.0
                hi_f *= 100.0
            return abs(hi_f - lo_f) * 0.5

    for pk in pair_keys:
        pair = summary.get(pk)
        if isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] is not None and pair[1] is not None:
            lo_f, hi_f = float(pair[0]), float(pair[1])
            if not used_pct and -1.0 <= lo_f <= 1.0 and -1.0 <= hi_f <= 1.0:
                lo_f *= 100.0
                hi_f *= 100.0
            return abs(hi_f - lo_f) * 0.5

    for k in ci_half_keys:
        if k in summary and summary[k] is not None:
            raw_h = float(summary[k])
            if k.endswith("_pct") or used_pct:
                return abs(raw_h)
            return abs(raw_h * 100.0 if raw_h <= 1.0 else raw_h)

    lo_v = _first_present(summary, *ci_low_keys)
    hi_v = _first_present(summary, *ci_high_keys)
    if lo_v is not None and hi_v is not None:
        lo_f, hi_f = float(lo_v), float(hi_v)
        if not used_pct and -1.0 <= lo_f <= 1.0 and -1.0 <= hi_f <= 1.0:
            lo_f *= 100.0
            hi_f *= 100.0
        return abs(hi_f - lo_f) * 0.5

    return None


def _extract_score_and_ci(
    summary: dict[str, Any],
    pct_keys: tuple[str, ...],
    frac_keys: tuple[str, ...],
    pair_keys: tuple[str, ...] = (),
    dict_ci_paths: tuple[tuple[str, ...], ...] = (),
    ci_half_keys: tuple[str, ...] = ("ci_95_half_pct", "ci95_half_pct", "ci_half_pct", "ci_95_half", "ci95_half"),
    ci_low_keys: tuple[str, ...] = ("ci_95_low_pct", "ci95_low_pct", "ci_low_pct", "ci_95_low", "ci95_low"),
    ci_high_keys: tuple[str, ...] = ("ci_95_high_pct", "ci95_high_pct", "ci_high_pct", "ci_95_high", "ci95_high"),
) -> tuple[float | None, float | None]:
    """Extract score in [0, 100] and 95% CI half-width in percentage points (None if absent)."""
    score, used_pct = _pct_from_keys(summary, pct_keys=pct_keys, frac_keys=frac_keys)
    if score is None:
        return None, None
    ci_h = _extract_ci_half(
        summary,
        used_pct=used_pct,
        pair_keys=pair_keys,
        dict_ci_paths=dict_ci_paths,
        ci_half_keys=ci_half_keys,
        ci_low_keys=ci_low_keys,
        ci_high_keys=ci_high_keys,
    )
    return score, ci_h


def _normalize_real_histogram(raw: dict[str, Any] | None) -> dict[str, float] | None:
    """Normalize a genuine k=3 repeat histogram to {'3/3','2/3','1/3','0/3'} summing to 100.0.

    Returns None when no real histogram data is present (NEVER fabricates synthetic buckets).
    """
    if not isinstance(raw, dict) or not raw:
        return None
    key_groups = (
        ("3/3", "3", "pass_3_of_3", "all_3"),
        ("2/3", "2", "pass_2_of_3", "two_of_3"),
        ("1/3", "1", "pass_1_of_3", "one_of_3"),
        ("0/3", "0", "pass_0_of_3", "zero_of_3"),
    )
    found_any = False
    raw_vals: list[float] = []
    for kgroup in key_groups:
        val = _first_present(raw, *kgroup)
        if val is not None:
            found_any = True
            raw_vals.append(max(0.0, float(val)))
        else:
            raw_vals.append(0.0)
    if not found_any:
        return None
    s_raw = sum(raw_vals)
    if s_raw <= 0.0:
        return None
    scale = 100.0 / s_raw
    return {
        "3/3": raw_vals[0] * scale,
        "2/3": raw_vals[1] * scale,
        "1/3": raw_vals[2] * scale,
        "0/3": raw_vals[3] * scale,
    }


def _histogram_from_repeat_dict(d: dict[str, Any] | None) -> dict[str, float] | None:
    """Extract normalized k=3 histogram from a `repeat_metrics` block if k == 3."""
    if not isinstance(d, dict) or not d:
        return None
    k_val = d.get("k")
    if k_val is not None and int(k_val) != 3:
        return None
    hist = d.get("pass_count_histogram")
    return _normalize_real_histogram(hist)


def _histogram_from_archsi_items(core_rows: list[dict[str, Any]]) -> dict[str, float] | None:
    by_item: dict[str, list[int]] = {}
    for row in core_rows:
        iid = row.get("item_id") or row.get("id")
        corr = row.get("correct")
        if iid is None or corr is None:
            continue
        by_item.setdefault(str(iid), []).append(1 if bool(corr) else 0)
    counts = {"3": 0, "2": 0, "1": 0, "0": 0}
    n_k3 = 0
    for vals in by_item.values():
        if len(vals) == 3:
            counts[str(sum(vals))] += 1
            n_k3 += 1
    return _normalize_real_histogram(counts) if n_k3 > 0 else None


def _histogram_from_aecv_items(core_rows: list[dict[str, Any]]) -> dict[str, float] | None:
    by_elem: dict[tuple[str, str], list[int]] = {}
    for row in core_rows:
        pid = row.get("plan_id") or row.get("item_id")
        f_exact = row.get("field_exact")
        if pid is None or not isinstance(f_exact, dict):
            continue
        for fname, hit in f_exact.items():
            by_elem.setdefault((str(pid), str(fname)), []).append(1 if bool(hit) else 0)
    counts = {"3": 0, "2": 0, "1": 0, "0": 0}
    n_k3 = 0
    for vals in by_elem.values():
        if len(vals) == 3:
            counts[str(sum(vals))] += 1
            n_k3 += 1
    return _normalize_real_histogram(counts) if n_k3 > 0 else None


def _histogram_from_nomic(
    nomic: dict[str, Any],
    nomic_items: list[dict[str, Any]],
    tool_calling_unsupported: bool,
) -> dict[str, float] | None:
    if tool_calling_unsupported:
        return {"3/3": 0.0, "2/3": 0.0, "1/3": 0.0, "0/3": 100.0}
    explicit = _normalize_real_histogram(nomic.get("repeat_buckets"))
    if explicit is not None:
        return explicit
    from_rm = _histogram_from_repeat_dict(nomic.get("repeat_metrics"))
    if from_rm is not None:
        return from_rm
    if nomic_items:
        by_task: dict[str, list[int]] = {}
        for row in nomic_items:
            tid = row.get("task_id") or row.get("item_id")
            bpass = row.get("binary_pass")
            if tid is None or bpass is None:
                continue
            by_task.setdefault(str(tid), []).append(1 if bool(bpass) else 0)
        counts = {"3": 0, "2": 0, "1": 0, "0": 0}
        n_k3 = 0
        for vals in by_task.values():
            if len(vals) == 3:
                counts[str(sum(vals))] += 1
                n_k3 += 1
        if n_k3 > 0:
            return _normalize_real_histogram(counts)
    per_task = nomic.get("per_task")
    if isinstance(per_task, dict) and per_task:
        counts = {"3": 0, "2": 0, "1": 0, "0": 0}
        n_k3 = 0
        for tmeta in per_task.values():
            if not isinstance(tmeta, dict):
                continue
            if int(tmeta.get("n_repeats") or 0) == 3 and tmeta.get("pass_at_1") is not None:
                p1 = float(tmeta["pass_at_1"])
                if 0.0 <= p1 <= 1.0:
                    c = max(0, min(3, int(round(p1 * 3.0))))
                    counts[str(c)] += 1
                    n_k3 += 1
        if n_k3 > 0:
            return _normalize_real_histogram(counts)
    return None


def _stat_val(val: Any, stat_key: str = "p50") -> float | None:
    """Extract a scalar float from either a percentile dict ({p50, mean, ...}) or scalar."""
    if val is None:
        return None
    if isinstance(val, dict):
        picked = val.get(stat_key)
        if picked is None:
            picked = val.get("mean")
        return float(picked) if picked is not None else None
    return float(val)


def _extract_layer_a(perf: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    """Extract standardized Layer A single-stream multimodal payload metrics.

    Supports both real `perf/run_perf_suite.py` nested `layers.A.shapes.sheet_1|sheet_5|sheet_15`
    (or `layers.layer_a`) and legacy flat `layer_a.1_sheet|5_sheet|15_sheet`.
    """
    layers = perf.get("layers") if isinstance(perf.get("layers"), dict) else {}
    raw_a = (
        layers.get("A")
        or layers.get("layer_a")
        or perf.get("layer_a")
        or perf.get("single_stream")
        or {}
    )
    if not isinstance(raw_a, dict):
        return {}
    shapes_map = raw_a.get("shapes") if isinstance(raw_a.get("shapes"), dict) else raw_a

    shape_aliases = (
        ("1_sheet", ("sheet_1", "1_sheet", "1-sheet")),
        ("5_sheet", ("sheet_5", "5_sheet", "5-sheet")),
        ("15_sheet", ("sheet_15", "15_sheet", "15-sheet")),
    )
    out: dict[str, dict[str, float | None]] = {}
    for canonical_shape, candidates in shape_aliases:
        d = None
        for cand in candidates:
            if isinstance(shapes_map.get(cand), dict) and shapes_map[cand]:
                d = shapes_map[cand]
                break
        if not d:
            continue
        status = str(d.get("status") or "ok").lower()
        if status.startswith("skipped") or status == "failed":
            continue

        ttft_ms = _stat_val(_first_present(d, "ttft_ms", "ttft_median_ms"), "p50")
        if ttft_ms is None and "ttft_s" in d:
            ttft_s = _stat_val(d.get("ttft_s"), "p50")
            if ttft_s is not None:
                ttft_ms = ttft_s * 1000.0
        ttfa_s = _stat_val(_first_present(d, "ttfa_s", "ttfa_median_s"), "p50")
        decode_tps = _stat_val(_first_present(d, "decode_tps", "decode_tps_c1"), "p50")
        output_tps = _stat_val(_first_present(d, "output_tps", "full_duration_output_tps"), "p50")
        e2e_s = _stat_val(_first_present(d, "e2e_s", "e2e_time_s"), "p50")

        out[canonical_shape] = {
            "ttft_ms": ttft_ms,
            "ttfa_s": ttfa_s,
            "decode_tps": decode_tps,
            "output_tps": output_tps,
            "e2e_s": e2e_s,
        }
    return out


def _parse_curve_points(raw_points: Any, payg_rate: float) -> list[dict[str, float | int | None]]:
    """Parse Layer B or Layer C concurrency level records without fabricating defaults."""
    if not isinstance(raw_points, list):
        return []
    pts: list[dict[str, float | int | None]] = []
    for p in raw_points:
        if not isinstance(p, dict):
            continue
        c_raw = _first_present(p, "concurrency", "c")
        if c_raw is None:
            continue
        c = int(c_raw)

        p25 = _stat_val(_first_present(p, "p25_speed_tps", "p25_agent_tps", "p25_tps", "median_per_req_tps"), "p25")
        if p25 is None:
            p25 = _stat_val(
                _first_present(p, "per_request_decode_tps", "per_request_speed_tps", "per_request_output_tps"),
                "p25",
            )
        agg_raw = _first_present(
            p, "aggregate_output_tps", "sustained_aggregate_output_tps", "agg_tps", "aggregate_tps", "system_output_tps"
        )
        agg = float(agg_raw) if agg_raw is not None else None

        p95_ttft = _stat_val(_first_present(p, "p95_ttft_s", "p95_ttft_sec"), "p95")
        if p95_ttft is None and "ttft_s" in p:
            p95_ttft = _stat_val(p.get("ttft_s"), "p95")

        power_raw = _first_present(p, "power_w", "mean_gpu_power_w", "gpu_power_w")
        if power_raw is None and isinstance(p.get("power"), dict):
            power_raw = p["power"].get("mean_power_w")
        power_w = float(power_raw) if (power_raw is not None and float(power_raw) > 0.0) else None

        tps_per_kw = (
            (agg / (power_w / 1000.0))
            if (agg is not None and power_w is not None and power_w > 0.0)
            else None
        )
        tps_per_dollar_hr = (
            (agg / payg_rate)
            if (agg is not None and payg_rate > 0.0)
            else None
        )
        pts.append({
            "concurrency": c,
            "p25_agent_tps": p25,
            "agg_tps": agg,
            "p95_ttft_s": p95_ttft,
            "power_w": power_w,
            "agg_tps_per_kw": tps_per_kw,
            "agg_tps_per_dollar_hr": tps_per_dollar_hr,
        })
    pts.sort(key=lambda item: int(item["concurrency"]))
    return pts


def _extract_layer_b_and_c(
    perf: dict[str, Any],
    power_doc: dict[str, Any],
    layer_a: dict[str, dict[str, float | None]],
    payg_rate: float,
) -> dict[str, Any]:
    """Extract Layer B & Layer C concurrency curves, SLO operating point, and power."""
    layers = perf.get("layers") if isinstance(perf.get("layers"), dict) else {}
    raw_b = layers.get("B") or layers.get("layer_b") or perf.get("layer_b") or {}
    raw_c = layers.get("C") or layers.get("layer_c") or perf.get("layer_c") or {}

    c_mode: dict[str, Any] = {}
    if isinstance(raw_c, dict):
        if isinstance(raw_c.get("modes"), dict):
            c_mode = (
                raw_c["modes"].get("cache_off")
                or next((v for v in raw_c["modes"].values() if isinstance(v, dict)), {})
            )
        else:
            c_mode = raw_c

    raw_b_pts = (
        (raw_b.get("levels") if isinstance(raw_b, dict) else None)
        or (raw_b.get("points") if isinstance(raw_b, dict) else None)
        or perf.get("layer_b_curve")
    )
    raw_c_pts = (
        (c_mode.get("levels") if isinstance(c_mode, dict) else None)
        or (c_mode.get("points") if isinstance(c_mode, dict) else None)
        or perf.get("layer_c_curve")
    )

    layer_b_curve = _parse_curve_points(raw_b_pts, payg_rate=payg_rate)
    layer_c_curve = _parse_curve_points(raw_c_pts, payg_rate=payg_rate)
    legacy_curve = _parse_curve_points(perf.get("concurrency_curve"), payg_rate=payg_rate)
    concurrency_curve = layer_b_curve or layer_c_curve or legacy_curve

    # Locate headline operating level from Layer C (cache_off) if present
    c_levels_raw = c_mode.get("levels") if isinstance(c_mode, dict) and isinstance(c_mode.get("levels"), list) else []
    headline_op = c_mode.get("headline_operating_point") if isinstance(c_mode, dict) else None
    slo_max = c_mode.get("slo_max_concurrent_agents") if isinstance(c_mode, dict) else None

    headline_level: dict[str, Any] | None = None
    if c_levels_raw:
        target_c = headline_op.get("concurrency") if isinstance(headline_op, dict) else None
        if target_c is not None:
            for lv in c_levels_raw:
                if isinstance(lv, dict) and lv.get("concurrency") == target_c:
                    headline_level = lv
                    break
        if headline_level is None:
            inter_ok = [lv for lv in c_levels_raw if isinstance(lv, dict) and lv.get("interactive_slo_passed")]
            batch_ok = [lv for lv in c_levels_raw if isinstance(lv, dict) and lv.get("batch_slo_passed")]
            if inter_ok:
                headline_level = max(inter_ok, key=lambda lv: int(lv.get("concurrency") or 0))
            elif batch_ok:
                headline_level = max(batch_ok, key=lambda lv: int(lv.get("concurrency") or 0))
            else:
                headline_level = c_levels_raw[0] if isinstance(c_levels_raw[0], dict) else None

    c1_level = next(
        (lv for lv in c_levels_raw if isinstance(lv, dict) and int(lv.get("concurrency") or 0) == 1),
        None,
    )

    op_c_raw = _first_present(perf, "operating_concurrency", "interactive_slo_concurrency")
    if op_c_raw is None and headline_level is not None:
        op_c_raw = headline_level.get("concurrency")
    operating_concurrency = int(op_c_raw) if op_c_raw is not None else None

    elapsed_raw = _first_present(perf, "elapsed_paid_wall_gpu_seconds", "steady_state_wall_gpu_seconds")
    completed_raw = _first_present(perf, "completed_tasks", "steady_state_completed_tasks")
    if elapsed_raw is None and headline_level is not None:
        elapsed_raw = headline_level.get("elapsed_paid_gpu_sec")
    if completed_raw is None and headline_level is not None:
        completed_raw = headline_level.get("completed_tasks")

    elapsed_wall_gpu_s_f: float | None = float(elapsed_raw) if elapsed_raw is not None else None
    completed_tasks_f: float | None = float(completed_raw) if completed_raw is not None else None

    gpu_sec_per_task: float | None = None
    if elapsed_wall_gpu_s_f is not None and completed_tasks_f is not None and completed_tasks_f > 0.0:
        gpu_sec_per_task = elapsed_wall_gpu_s_f / completed_tasks_f
    elif headline_level is not None and headline_level.get("gpu_sec_per_task") is not None:
        gpu_sec_per_task = float(headline_level["gpu_sec_per_task"])
    elif isinstance(headline_op, dict) and headline_op.get("gpu_sec_per_task") is not None:
        gpu_sec_per_task = float(headline_op["gpu_sec_per_task"])
    elif perf.get("gpu_sec_per_task") is not None:
        gpu_sec_per_task = float(perf["gpu_sec_per_task"])
    elif isinstance(perf.get("cost"), dict) and perf["cost"].get("gpu_sec_per_task") is not None:
        gpu_sec_per_task = float(perf["cost"]["gpu_sec_per_task"])

    # End-to-end latency per task at c=1
    e2e_raw = _first_present(perf, "e2e_task_sec", "median_e2e_task_sec")
    if e2e_raw is not None:
        e2e_task_sec: float | None = float(e2e_raw)
    elif c1_level is not None and c1_level.get("gpu_sec_per_task") is not None:
        e2e_task_sec = float(c1_level["gpu_sec_per_task"])
    elif layer_a.get("5_sheet", {}).get("e2e_s") is not None:
        e2e_task_sec = float(layer_a["5_sheet"]["e2e_s"])  # type: ignore[arg-type]
    elif layer_a.get("1_sheet", {}).get("e2e_s") is not None:
        e2e_task_sec = float(layer_a["1_sheet"]["e2e_s"])  # type: ignore[arg-type]
    else:
        e2e_task_sec = None

    # Sustained aggregate output TPS
    agg_raw = _first_present(perf, "sustained_agg_out_tps", "operating_agg_tps")
    if agg_raw is not None:
        sustained_agg_out_tps: float | None = float(agg_raw)
    elif headline_level is not None and headline_level.get("sustained_aggregate_output_tps") is not None:
        sustained_agg_out_tps = float(headline_level["sustained_aggregate_output_tps"])
    elif concurrency_curve:
        matching = (
            [pt for pt in concurrency_curve if pt["concurrency"] == operating_concurrency and pt["agg_tps"] is not None]
            if operating_concurrency is not None
            else []
        )
        chosen = matching[0] if matching else next((pt for pt in reversed(concurrency_curve) if pt["agg_tps"] is not None), None)
        sustained_agg_out_tps = float(chosen["agg_tps"]) if chosen and chosen["agg_tps"] is not None else None
    elif isinstance(raw_b, dict) and raw_b.get("peak_aggregate_output_tps") is not None:
        sustained_agg_out_tps = float(raw_b["peak_aggregate_output_tps"])
    elif layer_a.get("1_sheet", {}).get("output_tps") is not None:
        sustained_agg_out_tps = float(layer_a["1_sheet"]["output_tps"])  # type: ignore[arg-type]
    else:
        sustained_agg_out_tps = None

    # Mean GPU Power (W) — NEVER fabricate 0.0 when telemetry is absent
    pw_raw = _first_present(perf, "mean_gpu_power_w", "operating_power_w")
    if pw_raw is None and headline_level is not None and isinstance(headline_level.get("power"), dict):
        pw_raw = headline_level["power"].get("mean_power_w")
    if pw_raw is None and isinstance(perf.get("power_summary"), dict):
        pw_raw = perf["power_summary"].get("mean_power_w")
    if pw_raw is None and isinstance(perf.get("power"), dict):
        pw_raw = _first_present(perf["power"], "mean_power_w", "mean_gpu_power_w", "power_w")
    elif pw_raw is None and isinstance(perf.get("power"), (int, float)):
        pw_raw = perf["power"]
    if pw_raw is None and isinstance(power_doc, dict):
        pw_raw = power_doc.get("mean_power_w")
    if pw_raw is None and concurrency_curve:
        matching = (
            [pt for pt in concurrency_curve if pt["concurrency"] == operating_concurrency and pt["power_w"] is not None]
            if operating_concurrency is not None
            else []
        )
        chosen = matching[0] if matching else next((pt for pt in reversed(concurrency_curve) if pt["power_w"] is not None), None)
        pw_raw = chosen["power_w"] if chosen else None
    mean_power_w: float | None = float(pw_raw) if (pw_raw is not None and float(pw_raw) > 0.0) else None

    return {
        "operating_concurrency": operating_concurrency,
        "elapsed_paid_wall_gpu_seconds": elapsed_wall_gpu_s_f,
        "completed_tasks": completed_tasks_f,
        "gpu_sec_per_task": gpu_sec_per_task,
        "e2e_task_sec": e2e_task_sec,
        "sustained_agg_out_tps": sustained_agg_out_tps,
        "mean_gpu_power_w": mean_power_w,
        "concurrency_curve": concurrency_curve,
        "layer_b_curve": layer_b_curve,
        "layer_c_curve": layer_c_curve,
        "slo_max_concurrent_agents": slo_max if isinstance(slo_max, dict) else None,
        "peak_aggregate_output_tps": (
            float(raw_b["peak_aggregate_output_tps"])
            if isinstance(raw_b, dict) and raw_b.get("peak_aggregate_output_tps") is not None
            else None
        ),
    }


def _extract_archsi_dimensions(
    archsi: dict[str, Any],
    archsi_core_items: list[dict[str, Any]],
) -> dict[str, float]:
    raw_dims = archsi.get("dimensions") or archsi.get("dimension_scores") or {}
    if isinstance(raw_dims, dict) and raw_dims:
        out: dict[str, float] = {}
        for k, v in raw_dims.items():
            if v is None:
                continue
            fv = float(v)
            out[str(k)] = fv * 100.0 if (0.0 <= fv <= 1.0 and not str(k).endswith("_pct")) else fv
        return out

    # Real ArchSIBench items carry high-level `task_type` groupings across core items
    by_tt: dict[str, dict[str, list[float]]] = {}
    for row in archsi_core_items:
        tt = row.get("task_type")
        iid = row.get("item_id") or row.get("id")
        corr = row.get("correct")
        if not tt or iid is None or corr is None:
            continue
        by_tt.setdefault(str(tt), {}).setdefault(str(iid), []).append(100.0 if bool(corr) else 0.0)
    if by_tt:
        out = {}
        for tt in sorted(by_tt.keys()):
            item_means = [sum(vs) / len(vs) for vs in by_tt[tt].values() if vs]
            if item_means:
                out[tt] = sum(item_means) / len(item_means)
        return out

    per_st = archsi.get("per_subtask")
    if isinstance(per_st, dict) and per_st:
        out = {}
        for st, meta in sorted(per_st.items()):
            if isinstance(meta, dict) and meta.get("accuracy") is not None:
                fv = float(meta["accuracy"])
                out[str(st)] = fv * 100.0 if 0.0 <= fv <= 1.0 else fv
        return out

    return {}


def _extract_stirrup_tools(
    nomic: dict[str, Any],
) -> tuple[dict[str, float], float | None, dict[str, Any] | None]:
    """Extract normalized Stirrup tool-call shares, mean calls/task, and raw taxonomy."""
    tax = nomic.get("tool_call_taxonomy") or nomic.get("tool_taxonomy")
    if isinstance(tax, dict) and tax:
        by_cat = tax.get("by_category") if isinstance(tax.get("by_category"), dict) else tax
        vals: dict[str, float] = {t: 0.0 for t in DEFAULT_STIRRUP_TOOLS}
        for raw_k, entry in by_cat.items():
            mapped = _NOMIC_TAXONOMY_TO_STIRRUP.get(str(raw_k).lower())
            if mapped is None:
                continue
            if isinstance(entry, dict):
                v = entry.get("count")
                if v is None:
                    v = entry.get("fraction")
                vals[mapped] += float(v or 0.0)
            elif isinstance(entry, (int, float)):
                vals[mapped] += float(entry)
        total = sum(vals.values())
        norm_tools = {k: (v * 100.0 / total) for k, v in vals.items()} if total > 0.0 else {}
        mean_calls_raw = _first_present(tax, "mean_calls_per_trial", "mean_tool_calls_per_task")
        mean_calls = float(mean_calls_raw) if mean_calls_raw is not None else None
        return norm_tools, mean_calls, tax

    raw = nomic.get("stirrup_tools") or nomic.get("tool_call_anatomy") or {}
    mean_calls_raw = _first_present(nomic, "mean_tool_calls_per_task", "mean_calls_per_trial")
    mean_calls = float(mean_calls_raw) if mean_calls_raw is not None else None
    if not isinstance(raw, dict) or not raw:
        return {}, mean_calls, None
    vals = {tool: float(raw.get(tool, 0.0)) for tool in DEFAULT_STIRRUP_TOOLS}
    total = sum(vals.values())
    if total > 0.0:
        scale = 100.0 / total
        return {k: v * scale for k, v in vals.items()}, mean_calls, None
    return {}, mean_calls, None


# ---------------------------------------------------------------------------
# Qualification Gate & Infeasible Model Helpers (Issue #13)
# ---------------------------------------------------------------------------

def _parse_qualification(qual: dict[str, Any]) -> dict[str, Any]:
    """Normalize `qualification.json` across `perf/qualification.py` and legacy shapes."""
    if not isinstance(qual, dict) or not qual:
        return {
            "present": False,
            "core_passed": False,
            "q5a_passed": None,
            "q5b_passed": None,
            "failed_gates": ["missing_qualification"],
            "reason": "Missing qualification.json",
        }

    probes = (
        qual.get("probes")
        if isinstance(qual.get("probes"), dict)
        else (qual.get("gates") if isinstance(qual.get("gates"), dict) else {})
    )

    def _probe_ok(name: str) -> bool | None:
        if name in probes:
            v = probes[name]
            if isinstance(v, dict):
                return bool(v.get("passed", v.get("ok", False)))
            return bool(v)
        low = name.lower()
        for k in (f"{low}_passed", low):
            if k in qual and qual[k] is not None:
                return bool(qual[k])
        return None

    failed_core: list[str] = []
    probe_errors: list[str] = []
    for g in ("Q1", "Q2", "Q3", "Q4"):
        ok = _probe_ok(g)
        if ok is False:
            failed_core.append(g)
            p_obj = probes.get(g)
            if isinstance(p_obj, dict) and p_obj.get("error"):
                probe_errors.append(f"{g}: {p_obj['error']}")

    status_str = str(qual.get("status") or "").strip().lower()
    if status_str == "infeasible_on_a100_vllm":
        core_passed = False
    elif "core_gate_passed" in qual and qual["core_gate_passed"] is not None:
        core_passed = bool(qual["core_gate_passed"]) and not failed_core
    elif "core_passed" in qual and qual["core_passed"] is not None:
        core_passed = bool(qual["core_passed"]) and not failed_core
    elif "qualified" in qual and qual["qualified"] is not None:
        core_passed = bool(qual["qualified"]) and not failed_core
    elif status_str == "qualified":
        core_passed = not failed_core
    elif any(_probe_ok(g) is not None for g in ("Q1", "Q2", "Q3", "Q4")):
        core_passed = all(_probe_ok(g) is True for g in ("Q1", "Q2", "Q3", "Q4"))
    else:
        core_passed = False

    q5a: bool | None = None
    for k in ("q5a_tool_calling_passed", "q5a_tool_calling", "q5a_passed", "tool_calling_supported"):
        if k in qual and qual[k] is not None:
            q5a = bool(qual[k])
            break
    if q5a is None:
        q5a = _probe_ok("Q5a")
    if q5a is None and qual.get("nomic_policy"):
        q5a = str(qual["nomic_policy"]).strip().lower() != "tool_calling_unsupported"

    q5b: bool | None = None
    for k in ("q5b_ignore_eos_passed", "q5b_ignore_eos", "q5b_passed", "ignore_eos_supported"):
        if k in qual and qual[k] is not None:
            q5b = bool(qual[k])
            break
    if q5b is None:
        q5b = _probe_ok("Q5b")
    if q5b is None and qual.get("output_policy"):
        q5b = str(qual["output_policy"]).strip().lower() == "ignore_eos_exact"

    reason = "; ".join(probe_errors) if probe_errors else (
        str(qual.get("reason") or "") or (
            f"Qualification failed ({', '.join(failed_core)})" if failed_core else "Qualification core gate failed"
        )
    )
    return {
        "present": True,
        "core_passed": core_passed,
        "q5a_passed": q5a,
        "q5b_passed": q5b,
        "failed_gates": failed_core,
        "reason": reason,
    }


def _resolve_aecv_dir(profile_dir: Path) -> Path:
    """Resolve `aecv_bench/` with fallback to legacy `aecv_uc1/`."""
    preferred = profile_dir / "aecv_bench"
    if (preferred / "summary.json").is_file() or (preferred / "items.jsonl").is_file():
        return preferred
    legacy = profile_dir / "aecv_uc1"
    if (legacy / "summary.json").is_file() or (legacy / "items.jsonl").is_file():
        return legacy
    return preferred


def _has_completed_benchmark(profile_dir: Path) -> bool:
    """Return True iff at least one benchmark `summary.json` completed cleanly."""
    candidates = (
        profile_dir / "archsibench" / "summary.json",
        profile_dir / "aecv_bench" / "summary.json",
        profile_dir / "aecv_uc1" / "summary.json",
        profile_dir / "floorplanqa_fresh" / "summary.json",
        profile_dir / "nomic_aec" / "summary.json",
        profile_dir / "nomic_counterfactual" / "summary.json",
        profile_dir / "perf" / "summary.json",
    )
    for fp in candidates:
        if not fp.is_file():
            continue
        data = _read_json(fp)
        if not data:
            continue
        if str(data.get("status") or "").strip().lower() == "infeasible_on_a100_vllm":
            continue
        return True
    return False


def _safe_repr(val: Any) -> str:
    """Safely format arbitrary values for error messages without hitting int_max_str_digits."""
    try:
        s = repr(val)
    except ValueError:
        if isinstance(val, int):
            return f"<int({val.bit_length()} bits)>"
        return f"<{type(val).__name__}>"
    return s if len(s) <= 80 else f"{s[:77]}..."


def _strict_finite_positive(val: Any) -> float | None:
    """Return finite float > 0.0 (rejecting bool, NaN, inf, overflow, non-numeric)."""
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(f) or f <= 0.0:
        return None
    return f


def _strict_finite_nonneg(val: Any) -> float | None:
    """Return finite float >= 0.0 (rejecting bool, NaN, inf, overflow, non-numeric)."""
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def _strict_nonempty_str(val: Any) -> str | None:
    """Return stripped non-empty string, rejecting non-str types."""
    if not isinstance(val, str):
        return None
    s = val.strip()
    return s if s else None


def _load_recipe_metadata_fallback(
    profile_id: str,
    *,
    recipes_dir: Path | None = None,
) -> dict[str, Any]:
    """Load and validate static recipe metadata for infeasible records via PyYAML.

    Raises RuntimeError if PyYAML is unavailable, the recipe file is missing,
    YAML parsing fails, or required metadata fields are missing/invalid.
    """
    base_dir = recipes_dir if recipes_dir is not None else (Path(__file__).resolve().parents[1] / "recipes")
    recipe_path = base_dir / f"{profile_id}.yaml"
    if not recipe_path.is_file():
        raise RuntimeError(f"Missing static recipe file for infeasible profile {profile_id!r}: {recipe_path}")
    text = recipe_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"PyYAML is required to load static recipe metadata for infeasible profile {profile_id!r}"
        ) from exc
    try:
        loaded = yaml.safe_load(text)
    except Exception as exc:
        raise RuntimeError(f"Malformed YAML in recipe {recipe_path}: {exc}") from exc
    if not isinstance(loaded, dict) or not loaded:
        raise RuntimeError(f"Failed to parse static recipe metadata from {recipe_path}")

    total_params = _strict_finite_positive(loaded.get("total_params_b"))
    arch_kind = _strict_nonempty_str(loaded.get("arch_kind"))
    precision = _strict_nonempty_str(loaded.get("precision"))
    if total_params is None or arch_kind is None or precision is None:
        raise RuntimeError(
            f"Invalid static recipe metadata in {recipe_path}: "
            f"total_params_b={_safe_repr(loaded.get('total_params_b'))}, "
            f"arch_kind={_safe_repr(loaded.get('arch_kind'))}, "
            f"precision={_safe_repr(loaded.get('precision'))}"
        )
    if "loaded_vram_gib" in loaded:
        if _strict_finite_nonneg(loaded.get("loaded_vram_gib")) is None:
            raise RuntimeError(
                f"Invalid loaded_vram_gib in {recipe_path}: {_safe_repr(loaded.get('loaded_vram_gib'))}"
            )
    return loaded


def _validate_explicit_infeasible_overrides(source: dict[str, Any], *, profile_id: str) -> None:
    """Reject explicitly supplied invalid override values instead of silently masking them."""
    if "total_params_b" in source and _strict_finite_positive(source["total_params_b"]) is None:
        raise RuntimeError(
            f"Invalid explicit total_params_b for infeasible profile {profile_id!r}: "
            f"{_safe_repr(source['total_params_b'])}"
        )
    if "loaded_vram_gib" in source and _strict_finite_nonneg(source["loaded_vram_gib"]) is None:
        raise RuntimeError(
            f"Invalid explicit loaded_vram_gib for infeasible profile {profile_id!r}: "
            f"{_safe_repr(source['loaded_vram_gib'])}"
        )
    for key in ("quantization", "precision", "arch_kind", "architecture_type"):
        if key in source and _strict_nonempty_str(source[key]) is None:
            raise RuntimeError(
                f"Invalid explicit {key} for infeasible profile {profile_id!r}: {_safe_repr(source[key])}"
            )


def _build_infeasible_record(
    raw: dict[str, Any],
    *,
    fallback_profile_id: str,
    dep: dict[str, Any] | None = None,
    failed_gates: list[str] | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    pid_guess = str(raw.get("profile_id") or (dep or {}).get("profile_id") or fallback_profile_id)
    if dep:
        _validate_explicit_infeasible_overrides(dep, profile_id=pid_guess)
    _validate_explicit_infeasible_overrides(raw, profile_id=pid_guess)

    base_merged = {**(dep or {}), **raw}
    has_inline_meta = (
        _strict_finite_positive(base_merged.get("total_params_b")) is not None
        and (
            _strict_nonempty_str(base_merged.get("arch_kind")) is not None
            or _strict_nonempty_str(base_merged.get("architecture_type")) is not None
        )
        and (
            _strict_nonempty_str(base_merged.get("quantization")) is not None
            or _strict_nonempty_str(base_merged.get("precision")) is not None
        )
    )
    recipe_fallback = {} if has_inline_meta else _load_recipe_metadata_fallback(pid_guess)
    merged = {**recipe_fallback, **(dep or {}), **raw}
    profile_id = str(merged.get("profile_id") or fallback_profile_id)
    model_id = str(merged.get("model_id") or merged.get("hf_repository") or profile_id)
    display_name = str(
        merged.get("display_name") or merged.get("model_name") or model_id.split("/")[-1]
    )
    lab = canonical_lab(merged.get("lab"), model_id=model_id)

    total_params = _strict_finite_positive(merged.get("total_params_b"))
    if total_params is None:
        raise RuntimeError(
            f"Invalid merged total_params_b for infeasible profile {profile_id!r}: "
            f"{_safe_repr(merged.get('total_params_b'))}"
        )
    quantization = (
        _strict_nonempty_str(merged.get("quantization"))
        or _strict_nonempty_str(merged.get("precision"))
    )
    if quantization is None:
        raise RuntimeError(
            f"Invalid merged quantization/precision for infeasible profile {profile_id!r}"
        )
    raw_vram = merged.get("loaded_vram_gib")
    if raw_vram is None:
        loaded_vram_gib = 0.0
    else:
        checked_vram = _strict_finite_nonneg(raw_vram)
        if checked_vram is None:
            raise RuntimeError(
                f"Invalid merged loaded_vram_gib for infeasible profile {profile_id!r}: {_safe_repr(raw_vram)}"
            )
        loaded_vram_gib = checked_vram

    fg_list: list[str] = []
    if failed_gates:
        fg_list = [str(g) for g in failed_gates if g]
    elif isinstance(raw.get("failed_gates"), list) and raw["failed_gates"]:
        fg_list = [str(g) for g in raw["failed_gates"] if g]
    failed_gate_str = (
        str(raw.get("failed_gate"))
        if raw.get("failed_gate")
        else (", ".join(fg_list) if fg_list else "Q1-Q4")
    )
    return {
        "profile_id": profile_id,
        "model_id": model_id,
        "display_name": display_name,
        "lab": lab,
        "lab_color": get_lab_color(lab, model_id=model_id),
        "architecture_type": infer_architecture_type(merged),
        "total_params_b": total_params,
        "loaded_vram_gib": loaded_vram_gib,
        "quantization": quantization,
        "failed_gate": failed_gate_str,
        "failed_gates": fg_list or [failed_gate_str],
        "status": str(raw.get("status") or "infeasible_on_a100_vllm"),
        "reason": str(
            reason
            or raw.get("reason")
            or raw.get("error_summary")
            or "OOM / SM 8.0 vLLM startup or qualification failure"
        ),
    }


# ---------------------------------------------------------------------------
# Profile Aggregation
# ---------------------------------------------------------------------------

def _aggregate_profile(
    profile_dir: Path,
    pricing: dict[str, Any],
    *,
    qual_parsed: dict[str, Any] | None = None,
    partial: bool = False,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    dep = _read_json(profile_dir / "deployment.json")
    qual = _read_json(profile_dir / "qualification.json")
    qinfo = qual_parsed if qual_parsed is not None else _parse_qualification(qual)

    archsi = _read_json(profile_dir / "archsibench" / "summary.json")
    aecv_dir = _resolve_aecv_dir(profile_dir)
    aecv = _read_json(aecv_dir / "summary.json")
    nomic = _read_json(profile_dir / "nomic_aec" / "summary.json")
    nomic_cf = _read_json(profile_dir / "nomic_counterfactual" / "summary.json")
    fpqa = _read_json(profile_dir / "floorplanqa_fresh" / "summary.json")
    perf = _read_json(profile_dir / "perf" / "summary.json")
    power_doc = _read_json(profile_dir / "perf" / "power.json")

    profile_id = str(dep.get("profile_id") or qual.get("profile_id") or perf.get("profile_id") or profile_dir.name)
    model_id = str(dep.get("model_id") or dep.get("hf_repository") or profile_id)
    display_name = str(
        dep.get("display_name") or dep.get("model_name") or perf.get("model_name") or model_id.split("/")[-1]
    )
    lab = canonical_lab(dep.get("lab") or perf.get("lab"), model_id=model_id)
    arch_type = infer_architecture_type({**perf, **dep})

    # Reasoning mode: explicit deployment field -> sampling.enable_thinking -> profile_id heuristic
    if dep.get("reasoning_mode"):
        reasoning_mode = str(dep["reasoning_mode"]).strip().lower()
    elif isinstance(dep.get("sampling"), dict) and "enable_thinking" in dep["sampling"]:
        reasoning_mode = "thinking" if bool(dep["sampling"]["enable_thinking"]) else "non_thinking"
    elif any(tok in profile_id.lower() for tok in ("non-thinking", "non_thinking", "nonthinking")):
        reasoning_mode = "non_thinking"
    else:
        reasoning_mode = "thinking"

    # Qualification flags
    q5a_passed = qinfo.get("q5a_passed")
    tool_calling_unsupported = bool(
        (q5a_passed is False)
        or nomic.get("tool_calling_unsupported") is True
        or str(nomic.get("status", "")).strip().lower() == "tool_calling_unsupported"
    )
    q5b_ignore_eos = bool(True if qinfo.get("q5b_passed") is None else qinfo["q5b_passed"])
    max_model_len = int(
        _first_present(
            dep,
            "observed_max_model_len",
            "max_model_len",
            "target_max_model_len",
            default=(qual.get("observed_max_model_len") or 65536),
        )
    )
    reduced_context = bool(dep.get("reduced_context", False) or max_model_len < 65536)

    # Core 1: ArchSIBench
    archsi_macro, archsi_ci_h = _extract_score_and_ci(
        archsi,
        pct_keys=("macro_acc_pct", "macro_score_pct", "headline_pct"),
        frac_keys=("macro_acc", "macro_score", "accuracy"),
        pair_keys=("macro_ci95",),
    )
    archsi_pop, _ = _extract_score_and_ci(
        archsi,
        pct_keys=("pop_weighted_acc_pct", "pop_weighted_pct"),
        frac_keys=("pop_weighted_acc", "pop_weighted_score"),
        pair_keys=("pop_weighted_ci95",),
    )
    if archsi_pop is None and archsi_macro is not None:
        archsi_pop = archsi_macro

    # Core 2: AECV-Bench UC1 (`aecv_bench/` with fallback to `aecv_uc1/`)
    aecv_macro, aecv_ci_h = _extract_score_and_ci(
        aecv,
        pct_keys=("mean_accuracy_pct", "macro_acc_pct", "element_exact_match_pct"),
        frac_keys=("mean_accuracy", "macro_acc", "element_exact_match"),
        pair_keys=("mean_accuracy_ci95",),
    )
    aecv_pop, _ = _extract_score_and_ci(
        aecv,
        pct_keys=("pop_weighted_acc_pct",),
        frac_keys=("pop_weighted_acc",),
    )
    if aecv_pop is None and aecv_macro is not None:
        aecv_pop = aecv_macro

    # Core 3: Nomic AEC-Bench
    if tool_calling_unsupported:
        nomic_macro: float | None = 0.0
        nomic_pop: float | None = 0.0
        nomic_ci_h: float | None = 0.0
        nomic_schema_reward: float | None = 0.0
    else:
        nomic_macro, nomic_ci_h = _extract_score_and_ci(
            nomic,
            pct_keys=("macro_native_reward_pct", "macro_reward_pct", "mean_reward_pct", "macro_score_pct"),
            frac_keys=("macro_native_reward", "macro_reward", "mean_reward", "macro_score"),
            dict_ci_paths=(("bootstrap_95ci", "macro_native_reward"),),
        )
        nomic_pop, _ = _extract_score_and_ci(
            nomic,
            pct_keys=("pop_weighted_native_reward_pct", "pop_weighted_reward_pct", "pop_weighted_pct"),
            frac_keys=("pop_weighted_native_reward", "pop_weighted_reward", "pop_weighted_score"),
            dict_ci_paths=(("bootstrap_95ci", "pop_weighted_native_reward"),),
        )
        if nomic_pop is None and nomic_macro is not None:
            nomic_pop = nomic_macro
        nomic_schema_reward, _ = _pct_from_keys(
            nomic,
            pct_keys=(
                "macro_schema_valid_reward_pct",
                "schema_valid_macro_reward_pct",
                "schema_valid_reward_pct",
            ),
            frac_keys=(
                "macro_schema_valid_reward",
                "schema_valid_macro_reward",
                "schema_valid_reward",
            ),
        )

    # Item-level JSONL paired stratified cluster bootstrap (Issue #14: strictly filtered!)
    archsi_raw_items = _read_jsonl(profile_dir / "archsibench" / "items.jsonl")
    aecv_raw_items = _read_jsonl(aecv_dir / "items.jsonl")
    nomic_items = _read_jsonl(profile_dir / "nomic_aec" / "items.jsonl")
    fpqa_raw_items = _read_jsonl(profile_dir / "floorplanqa_fresh" / "items.jsonl")

    archsi_core_items = _filter_archsibench_core_items(archsi_raw_items)
    aecv_core_items = _filter_aecv_core_items(aecv_raw_items)
    fpqa_img_items = _filter_floorplanqa_items(fpqa_raw_items, "image_only")
    fpqa_json_items = _filter_floorplanqa_items(fpqa_raw_items, "structured_json")

    boot_dists: list[list[float]] = []
    used_item_bootstrap = False

    if archsi_core_items:
        s_map = _extract_cluster_scores(archsi_core_items, benchmark="archsibench")
        if s_map:
            b_mean, b_lo, b_hi, b_dist = stratified_cluster_bootstrap(
                s_map, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 1
            )
            archsi_ci_h = (b_hi - b_lo) * 0.5
            if archsi_macro is None:
                archsi_macro = b_mean
                archsi_pop = b_mean
            boot_dists.append(b_dist)

    if aecv_core_items:
        s_map = _extract_cluster_scores(aecv_core_items, benchmark="aecv_bench")
        if s_map:
            b_mean, b_lo, b_hi, b_dist = stratified_cluster_bootstrap(
                s_map, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 2
            )
            aecv_ci_h = (b_hi - b_lo) * 0.5
            if aecv_macro is None:
                aecv_macro = b_mean
                aecv_pop = b_mean
            boot_dists.append(b_dist)

    if tool_calling_unsupported and len(boot_dists) == 2:
        boot_dists.append([0.0] * bootstrap_resamples)
    elif nomic_items and not tool_calling_unsupported:
        s_map = _extract_cluster_scores(nomic_items, benchmark="nomic_aec")
        if s_map:
            b_mean, b_lo, b_hi, b_dist = stratified_cluster_bootstrap(
                s_map, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 3
            )
            nomic_ci_h = (b_hi - b_lo) * 0.5
            if nomic_macro is None:
                nomic_macro = b_mean
                nomic_pop = b_mean
            boot_dists.append(b_dist)

    # Composite AEC Open Intelligence Index (equal 1/3 weight across Core 1, Core 2, Core 3)
    if archsi_macro is not None and aecv_macro is not None and nomic_macro is not None:
        aec_index_macro: float | None = (archsi_macro + aecv_macro + nomic_macro) / 3.0
    else:
        aec_index_macro = None

    if archsi_pop is not None and aecv_pop is not None and nomic_pop is not None:
        aec_index_pop: float | None = (archsi_pop + aecv_pop + nomic_pop) / 3.0
    else:
        aec_index_pop = None

    comp_ci_low: float | None = None
    comp_ci_high: float | None = None
    comp_ci_half: float | None = None
    if (
        aec_index_macro is not None
        and len(boot_dists) == 3
        and all(len(d) == bootstrap_resamples for d in boot_dists)
    ):
        used_item_bootstrap = True
        comp_boot = sorted(
            (boot_dists[0][i] + boot_dists[1][i] + boot_dists[2][i]) / 3.0
            for i in range(bootstrap_resamples)
        )
        lo_idx = int(round(0.025 * (bootstrap_resamples - 1)))
        hi_idx = int(round(0.975 * (bootstrap_resamples - 1)))
        comp_ci_low = comp_boot[lo_idx]
        comp_ci_high = comp_boot[hi_idx]
        comp_ci_half = (comp_ci_high - comp_ci_low) * 0.5
        ci_method = "paired_stratified_cluster_bootstrap"
    elif (
        aec_index_macro is not None
        and archsi_ci_h is not None
        and aecv_ci_h is not None
        and nomic_ci_h is not None
    ):
        comp_ci_half = (1.0 / 3.0) * math.sqrt(archsi_ci_h ** 2 + aecv_ci_h ** 2 + nomic_ci_h ** 2)
        comp_ci_low = aec_index_macro - comp_ci_half
        comp_ci_high = aec_index_macro + comp_ci_half
        ci_method = "propagated_pillar_ci"
    else:
        ci_method = "unavailable"

    # Held-Out 4: FloorplanQA-Fresh (Image-Only vs Structured-JSON, strictly separated!)
    fpqa_img_block = fpqa.get("image_only") if isinstance(fpqa.get("image_only"), dict) else {}
    fpqa_json_block = fpqa.get("structured_json") if isinstance(fpqa.get("structured_json"), dict) else {}

    acc_heldout_img, fpqa_img_ci_h = _extract_score_and_ci(
        fpqa,
        pct_keys=("image_only_acc_pct", "acc_heldout_img_pct", "image_acc_pct"),
        frac_keys=("image_only_acc", "acc_heldout_img", "image_acc"),
    )
    if acc_heldout_img is None and fpqa_img_block:
        acc_heldout_img, fpqa_img_ci_h = _extract_score_and_ci(
            fpqa_img_block,
            pct_keys=("accuracy_pct",),
            frac_keys=("accuracy",),
            pair_keys=("ci95",),
        )
    elif fpqa_img_ci_h is None and fpqa_img_block:
        fpqa_img_ci_h = _extract_ci_half(fpqa_img_block, used_pct=False, pair_keys=("ci95",))

    if fpqa_img_items:
        s_map = _extract_cluster_scores(fpqa_img_items, benchmark="floorplanqa_fresh")
        if s_map:
            b_mean, b_lo, b_hi, _ = stratified_cluster_bootstrap(
                s_map, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 4
            )
            fpqa_img_ci_h = (b_hi - b_lo) * 0.5
            if acc_heldout_img is None:
                acc_heldout_img = b_mean

    acc_heldout_json, fpqa_json_ci_h = _extract_score_and_ci(
        fpqa,
        pct_keys=("structured_json_acc_pct", "acc_heldout_json_pct", "json_acc_pct"),
        frac_keys=("structured_json_acc", "acc_heldout_json", "json_acc"),
    )
    if acc_heldout_json is None and fpqa_json_block:
        acc_heldout_json, fpqa_json_ci_h = _extract_score_and_ci(
            fpqa_json_block,
            pct_keys=("accuracy_pct",),
            frac_keys=("accuracy",),
            pair_keys=("ci95",),
        )
    elif fpqa_json_ci_h is None and fpqa_json_block:
        fpqa_json_ci_h = _extract_ci_half(fpqa_json_block, used_pct=False, pair_keys=("ci95",))

    if fpqa_json_items:
        s_map = _extract_cluster_scores(fpqa_json_items, benchmark="floorplanqa_fresh")
        if s_map:
            b_mean, b_lo, b_hi, _ = stratified_cluster_bootstrap(
                s_map, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 5
            )
            fpqa_json_ci_h = (b_hi - b_lo) * 0.5
            if acc_heldout_json is None:
                acc_heldout_json = b_mean

    modality_gap = (
        (acc_heldout_json - acc_heldout_img)
        if (acc_heldout_json is not None and acc_heldout_img is not None)
        else None
    )

    # Anti-Benchmaxing & Robustness Probes (NEVER fabricate when probes were not run!)
    archsi_probes = archsi.get("probes") if isinstance(archsi.get("probes"), dict) else {}
    opt_perm_probe = archsi_probes.get("option_permutation") if isinstance(archsi_probes.get("option_permutation"), dict) else {}
    rot90_probe = archsi_probes.get("rotation_90") if isinstance(archsi_probes.get("rotation_90"), dict) else {}

    archsi_probe_pairs: list[tuple[float, float]] = []
    if opt_perm_probe.get("acc_orig") is not None and opt_perm_probe.get("acc_perm") is not None:
        o_v = _to_pct(opt_perm_probe["acc_orig"], explicit_pct=None)
        p_v = _to_pct(opt_perm_probe["acc_perm"], explicit_pct=None)
        if o_v is not None and p_v is not None:
            archsi_probe_pairs.append((o_v, p_v))
    if rot90_probe.get("acc_orig") is not None and rot90_probe.get("acc_rot90") is not None:
        o_v = _to_pct(rot90_probe["acc_orig"], explicit_pct=None)
        r_v = _to_pct(rot90_probe["acc_rot90"], explicit_pct=None)
        if o_v is not None and r_v is not None:
            archsi_probe_pairs.append((o_v, r_v))

    if archsi_probe_pairs:
        archsi_pub_probe: float | None = sum(p for p, _ in archsi_probe_pairs) / len(archsi_probe_pairs)
        archsi_pert: float | None = sum(q for _, q in archsi_probe_pairs) / len(archsi_probe_pairs)
    else:
        archsi_pub_probe, _ = _pct_from_keys(
            archsi,
            pct_keys=("invariance_public_acc_pct", "public_probe_acc_pct"),
            frac_keys=("invariance_public_acc", "public_probe_acc"),
        )
        archsi_pert, _ = _pct_from_keys(
            archsi,
            pct_keys=("perturbed_acc_pct", "invariance_perturbed_acc_pct"),
            frac_keys=("perturbed_acc", "invariance_perturbed_acc"),
        )

    aecv_rob = aecv.get("robustness") if isinstance(aecv.get("robustness"), dict) else {}
    if aecv_rob.get("acc_orig") is not None and aecv_rob.get("acc_perturbed") is not None:
        aecv_pub_probe: float | None = _to_pct(aecv_rob["acc_orig"], explicit_pct=None)
        aecv_pert: float | None = _to_pct(aecv_rob["acc_perturbed"], explicit_pct=None)
    else:
        aecv_pub_probe, _ = _pct_from_keys(
            aecv,
            pct_keys=("invariance_public_acc_pct", "public_probe_acc_pct"),
            frac_keys=("invariance_public_acc", "public_probe_acc"),
        )
        aecv_pert, _ = _pct_from_keys(
            aecv,
            pct_keys=("perturbed_acc_pct", "invariance_perturbed_acc_pct"),
            frac_keys=("perturbed_acc", "invariance_perturbed_acc"),
        )

    inv_pairs: list[tuple[float, float]] = []
    if archsi_pub_probe is not None and archsi_pert is not None:
        inv_pairs.append((archsi_pub_probe, archsi_pert))
    if aecv_pub_probe is not None and aecv_pert is not None:
        inv_pairs.append((aecv_pub_probe, aecv_pert))

    if inv_pairs:
        public_probe_score: float | None = sum(p for p, _ in inv_pairs) / len(inv_pairs)
        perturbed_score: float | None = sum(q for _, q in inv_pairs) / len(inv_pairs)
        delta_inv: float | None = public_probe_score - perturbed_score
    else:
        public_probe_score = None
        perturbed_score = None
        delta_inv = None

    option_perm_flip_rate = _to_pct(opt_perm_probe.get("option_permutation_flip_rate"), explicit_pct=None)
    if option_perm_flip_rate is None:
        option_perm_flip_rate, _ = _pct_from_keys(
            archsi,
            pct_keys=("option_perm_flip_rate_pct", "option_permutation_flip_rate_pct"),
            frac_keys=("option_perm_flip_rate", "option_permutation_flip_rate"),
        )
    rotation_flip_rate = _to_pct(rot90_probe.get("rotation_flip_rate"), explicit_pct=None)

    count_flip_rate = _to_pct(
        _first_present(aecv_rob, "element_count_flip_rate", "plan_count_flip_rate"),
        explicit_pct=None,
    )
    if count_flip_rate is None:
        count_flip_rate, _ = _pct_from_keys(
            aecv,
            pct_keys=("count_flip_rate_pct", "element_count_flip_rate_pct"),
            frac_keys=("count_flip_rate", "element_count_flip_rate"),
        )

    # Counterfactual Clean-Sheet FPR & Fresh Defect Recall (`nomic_counterfactual/summary.json`)
    cf_unsupported = str(nomic_cf.get("status") or "").strip().lower() == "tool_calling_unsupported"
    clean_block = nomic_cf.get("clean_sheet_twins") if isinstance(nomic_cf.get("clean_sheet_twins"), dict) else {}
    fresh_block = nomic_cf.get("fresh_injected_defects") if isinstance(nomic_cf.get("fresh_injected_defects"), dict) else {}

    clean_fp: int | None = None
    clean_total: int | None = None
    fpr_clean: float | None = None
    fpr_ci_low: float | None = None
    fpr_ci_high: float | None = None
    fresh_defect_recall: float | None = None
    fresh_defect_ci_low: float | None = None
    fresh_defect_ci_high: float | None = None
    delta_fresh: float | None = None
    raw_invalid = _first_present(clean_block, "invalid_trials")
    if raw_invalid is None:
        raw_invalid = _first_present(nomic_cf, "invalid_trials")
    invalid_trials: int | None = int(raw_invalid) if raw_invalid is not None else None

    if not cf_unsupported:
        raw_cfp = _first_present(clean_block, "false_positives", "false_positive_trials", "fp_count")
        # Always prefer valid_clean_trials as the denominator (excluding invalid/timed-out trials).
        raw_ctot = _first_present(clean_block, "valid_clean_trials", "valid_trials", "total", "n_clean")
        if raw_cfp is None and raw_ctot is None:
            raw_cfp = _first_present(nomic_cf, "clean_sheet_fp", "clean_fp_count")
            raw_ctot = _first_present(nomic_cf, "valid_clean_trials", "clean_sheet_total", "clean_total")
        if raw_cfp is None and raw_ctot is None and not tool_calling_unsupported:
            raw_cfp = _first_present(nomic, "clean_sheet_fp", "clean_fp_count")
            raw_ctot = _first_present(nomic, "valid_clean_trials", "clean_sheet_total", "clean_total")

        if raw_ctot is not None and int(raw_ctot) > 0 and raw_cfp is not None:
            clean_fp = int(raw_cfp)
            clean_total = int(raw_ctot)
            fpr_clean, fpr_ci_low, fpr_ci_high = wilson_ci(clean_fp, clean_total)
        elif raw_ctot is not None and int(raw_ctot) == 0:
            clean_fp = 0
            clean_total = 0
            fpr_clean = None
            fpr_ci_low = None
            fpr_ci_high = None
        else:
            fpr_clean, fpr_used_pct = _pct_from_keys(
                clean_block,
                pct_keys=("fpr_clean_pct",),
                frac_keys=("fpr_clean",),
            )
            if fpr_clean is None:
                fpr_clean, fpr_used_pct = _pct_from_keys(
                    nomic_cf,
                    pct_keys=("fpr_clean_pct",),
                    frac_keys=("fpr_clean",),
                )
            if fpr_clean is None and not tool_calling_unsupported:
                fpr_clean, fpr_used_pct = _pct_from_keys(
                    nomic,
                    pct_keys=("fpr_clean_pct",),
                    frac_keys=("fpr_clean",),
                )
            if fpr_clean is not None:
                ci_pair = _first_present(
                    clean_block, "fpr_clean_wilson_95ci", "fpr_clean_wilson_ci"
                ) or _first_present(
                    nomic_cf, "fpr_clean_wilson_95ci", "fpr_clean_wilson_ci"
                )
                if isinstance(ci_pair, (list, tuple)) and len(ci_pair) == 2 and ci_pair[0] is not None and ci_pair[1] is not None:
                    fpr_ci_low = _to_pct(ci_pair[0], explicit_pct=True if fpr_used_pct else None)
                    fpr_ci_high = _to_pct(ci_pair[1], explicit_pct=True if fpr_used_pct else None)

        # Fresh injected defect recall (NEVER fabricate nomic_macro when absent!)
        raw_fd_det = _first_present(fresh_block, "detected", "hits")
        raw_fd_tot = _first_present(fresh_block, "total", "n_fresh")
        if raw_fd_tot is not None and int(raw_fd_tot) > 0 and raw_fd_det is not None:
            fresh_defect_recall, fresh_defect_ci_low, fresh_defect_ci_high = wilson_ci(
                int(raw_fd_det), int(raw_fd_tot)
            )
        else:
            fresh_defect_recall, fdr_used_pct = _pct_from_keys(
                fresh_block,
                pct_keys=("fresh_defect_recall_pct",),
                frac_keys=("fresh_defect_recall",),
            )
            if fresh_defect_recall is None:
                fresh_defect_recall, fdr_used_pct = _pct_from_keys(
                    nomic_cf,
                    pct_keys=("fresh_defect_recall_pct",),
                    frac_keys=("fresh_defect_recall",),
                )
            if fresh_defect_recall is None and not tool_calling_unsupported:
                fresh_defect_recall, fdr_used_pct = _pct_from_keys(
                    nomic,
                    pct_keys=("fresh_defect_recall_pct",),
                    frac_keys=("fresh_defect_recall",),
                )
            if fresh_defect_recall is not None:
                fdr_ci = _first_present(
                    fresh_block, "fresh_defect_wilson_95ci", "fresh_defect_wilson_ci"
                ) or _first_present(
                    nomic_cf, "fresh_defect_wilson_95ci", "fresh_defect_wilson_ci"
                )
                if isinstance(fdr_ci, (list, tuple)) and len(fdr_ci) == 2 and fdr_ci[0] is not None and fdr_ci[1] is not None:
                    fresh_defect_ci_low = _to_pct(fdr_ci[0], explicit_pct=True if fdr_used_pct else None)
                    fresh_defect_ci_high = _to_pct(fdr_ci[1], explicit_pct=True if fdr_used_pct else None)

        df_raw = _first_present(fresh_block, "delta_fresh")
        if df_raw is None:
            df_raw = _first_present(nomic_cf, "delta_fresh")
        if df_raw is not None:
            delta_fresh = _to_pct(df_raw, explicit_pct=None)

    # Repeat stability (pass@1, pass@3, pass^3) across Core benchmarks — NEVER fabricate!
    def _extract_pillar_repeat(d: dict[str, Any], *, kind: str) -> tuple[float | None, float | None, float | None]:
        if not d:
            return None, None, None
        rm: dict[str, Any] = {}
        if kind == "archsibench" and isinstance(d.get("repeat_metrics"), dict):
            rm = d["repeat_metrics"]
        elif kind == "aecv_bench":
            if isinstance(d.get("element_repeat_metrics"), dict):
                rm = d["element_repeat_metrics"]
            elif isinstance(d.get("repeat_metrics"), dict):
                rm = d["repeat_metrics"]
        elif kind == "nomic_aec" and isinstance(d.get("repeat_metrics"), dict):
            rm = d["repeat_metrics"]

        if kind == "nomic_aec":
            p1, _ = _pct_from_keys(d, pct_keys=("pass_at_1_pct", "macro_pass_at_1_pct"), frac_keys=("macro_pass_at_1", "pass_at_1"))
            p3, _ = _pct_from_keys(d, pct_keys=("pass_at_3_pct", "macro_pass_at_3_pct"), frac_keys=("macro_pass_at_3", "pass_at_3"))
            pp3, _ = _pct_from_keys(d, pct_keys=("pass_pow_3_pct", "macro_pass_pow_3_pct"), frac_keys=("macro_pass_pow_3", "pass_pow_3"))
        elif kind == "aecv_bench":
            p1, _ = _pct_from_keys(d, pct_keys=("pass_at_1_pct",), frac_keys=("element_pass_at_1", "pass_at_1"))
            p3, _ = _pct_from_keys(d, pct_keys=("pass_at_3_pct",), frac_keys=("element_pass_at_k", "pass_at_3"))
            pp3, _ = _pct_from_keys(d, pct_keys=("pass_pow_3_pct",), frac_keys=("element_pass_pow_k", "pass_pow_3"))
        else:
            p1, _ = _pct_from_keys(d, pct_keys=("pass_at_1_pct",), frac_keys=("pass_at_1",))
            p3, _ = _pct_from_keys(d, pct_keys=("pass_at_3_pct",), frac_keys=("pass_at_3",))
            pp3, _ = _pct_from_keys(d, pct_keys=("pass_pow_3_pct",), frac_keys=("pass_pow_3",))

        if rm:
            k_val = rm.get("k")
            if p1 is None and rm.get("pass_at_1") is not None:
                p1 = _to_pct(rm["pass_at_1"], explicit_pct=False)
            if k_val is None or int(k_val) == 3:
                if p3 is None and rm.get("pass_at_k") is not None:
                    p3 = _to_pct(rm["pass_at_k"], explicit_pct=False)
                if pp3 is None and rm.get("pass_pow_k") is not None:
                    pp3 = _to_pct(rm["pass_pow_k"], explicit_pct=False)
        return p1, p3, pp3

    a_p1, a_p3, a_pp3 = _extract_pillar_repeat(archsi, kind="archsibench")
    e_p1, e_p3, e_pp3 = _extract_pillar_repeat(aecv, kind="aecv_bench")
    if tool_calling_unsupported:
        n_p1, n_p3, n_pp3 = 0.0, 0.0, 0.0
    else:
        n_p1, n_p3, n_pp3 = _extract_pillar_repeat(nomic, kind="nomic_aec")

    def _mean_non_none(vals: tuple[float | None, ...]) -> float | None:
        present = [v for v in vals if v is not None]
        if not present:
            return None
        return sum(present) / len(present)

    pass_at_1 = _mean_non_none((a_p1, e_p1, n_p1))
    pass_at_3 = _mean_non_none((a_p3, e_p3, n_p3))
    pass_pow_3 = _mean_non_none((a_pp3, e_pp3, n_pp3))
    consistency_gap = (
        (pass_at_3 - pass_pow_3)
        if (pass_at_3 is not None and pass_pow_3 is not None)
        else None
    )

    # Real repeat bucket histograms ONLY (NEVER algebraically fabricated!)
    archsi_buckets = (
        _normalize_real_histogram(archsi.get("repeat_buckets"))
        or _histogram_from_repeat_dict(archsi.get("repeat_metrics"))
        or _histogram_from_archsi_items(archsi_core_items)
    )
    aecv_buckets = (
        _normalize_real_histogram(aecv.get("repeat_buckets"))
        or _histogram_from_repeat_dict(aecv.get("element_repeat_metrics"))
        or _histogram_from_repeat_dict(aecv.get("repeat_metrics"))
        or _histogram_from_aecv_items(aecv_core_items)
    )
    nomic_buckets = _histogram_from_nomic(nomic, nomic_items, tool_calling_unsupported)

    present_pillars_count = sum(1 for v in (archsi_macro, aecv_macro, nomic_macro) if v is not None)
    avail_buckets = [b for b in (archsi_buckets, aecv_buckets, nomic_buckets) if b is not None]
    if avail_buckets and len(avail_buckets) == present_pillars_count:
        repeat_buckets: dict[str, float] | None = {
            k: sum(b[k] for b in avail_buckets) / len(avail_buckets)
            for k in ("3/3", "2/3", "1/3", "0/3")
        }
    else:
        repeat_buckets = None

    # Layer A extracted early so single-stream c=1 studio latency budget can be evaluated directly on items.jsonl
    rates = pricing["rates_per_hour"]
    layer_a = _extract_layer_a(perf)
    bc = _extract_layer_b_and_c(perf, power_doc, layer_a, payg_rate=rates["payg"])

    # Budget & Truncation Overrun Audit (NEVER fabricate missing budget scores!)
    def _extract_budget(d: dict[str, Any]) -> tuple[float | None, float | None, float | None, float | None]:
        if not d:
            return None, None, None, None
        unc, _ = _pct_from_keys(d, pct_keys=("uncapped_score_64k_pct",), frac_keys=("uncapped_score_64k",))
        bud, _ = _pct_from_keys(d, pct_keys=("studio_budget_score_pct",), frac_keys=("studio_budget_score",))
        ovr, _ = _pct_from_keys(d, pct_keys=("context_overrun_pct",), frac_keys=("context_overrun_rate",))
        pip, _ = _pct_from_keys(
            d,
            pct_keys=("pipette_blanked_truncated_pct", "blanked_truncated_pct"),
            frac_keys=("pipette_blanked_truncated_rate", "blanked_truncated_rate"),
        )
        return unc, bud, ovr, pip

    s1_ttft_s = (
        float(layer_a["1_sheet"]["ttft_ms"]) / 1000.0
        if layer_a.get("1_sheet", {}).get("ttft_ms") is not None
        else 0.5
    )
    s1_decode_tps = (
        float(layer_a["1_sheet"]["decode_tps"])
        if layer_a.get("1_sheet", {}).get("decode_tps") is not None
        and float(layer_a["1_sheet"]["decode_tps"]) > 0.0
        else None
    )

    def _single_turn_studio_sec(row: dict[str, Any]) -> float | None:
        comp_tok = row.get("completion_tokens")
        if s1_decode_tps is not None and comp_tok is not None:
            return s1_ttft_s + float(comp_tok) / s1_decode_tps
        lat = row.get("latency_s")
        return float(lat) if lat is not None else None

    def _compute_archsi_budget_from_items(
        rows: list[dict[str, Any]],
        base: tuple[float | None, float | None, float | None, float | None],
    ) -> tuple[float | None, float | None, float | None, float | None]:
        unc, bud, ovr, pip = base
        if not rows or archsi_macro is None:
            return base
        has_timing = any(r.get("completion_tokens") is not None or r.get("latency_s") is not None for r in rows)
        if not has_timing:
            return base
        if unc is None:
            unc = archsi_macro
        if bud is None:
            by_sub: dict[str, list[float]] = {}
            for r in rows:
                sub = str(r.get("sub_task_type") or r.get("subtask") or "all")
                t_s = _single_turn_studio_sec(r)
                ok = bool(r.get("correct_blanked", r.get("correct", False))) and (t_s is not None and t_s <= 60.0)
                by_sub.setdefault(sub, []).append(100.0 if ok else 0.0)
            if by_sub:
                bud = sum(sum(v) / len(v) for v in by_sub.values()) / len(by_sub)
        if ovr is None:
            len_cuts = sum(1 for r in rows if str(r.get("finish_reason") or "").lower() == "length")
            ovr = 100.0 * len_cuts / len(rows)
        return unc, bud, ovr, pip

    def _compute_aecv_budget_from_items(
        rows: list[dict[str, Any]],
        base: tuple[float | None, float | None, float | None, float | None],
    ) -> tuple[float | None, float | None, float | None, float | None]:
        unc, bud, ovr, pip = base
        if not rows or aecv_macro is None:
            return base
        has_timing = any(r.get("completion_tokens") is not None or r.get("latency_s") is not None for r in rows)
        if not has_timing:
            return base
        if unc is None:
            unc = aecv_macro
        if bud is None:
            vals: list[float] = []
            for r in rows:
                t_s = _single_turn_studio_sec(r)
                sc = r.get("element_accuracy_blanked", r.get("element_accuracy"))
                if sc is None:
                    vals.append(0.0)
                elif t_s is not None and t_s <= 60.0:
                    vals.append(float(sc) * 100.0)
                else:
                    vals.append(0.0)
            if vals:
                bud = sum(vals) / len(vals)
        if ovr is None:
            len_cuts = sum(1 for r in rows if str(r.get("finish_reason") or "").lower() == "length")
            ovr = 100.0 * len_cuts / len(rows)
        return unc, bud, ovr, pip

    def _compute_nomic_budget_from_items(
        rows: list[dict[str, Any]],
        base: tuple[float | None, float | None, float | None, float | None],
    ) -> tuple[float | None, float | None, float | None, float | None]:
        unc, bud, ovr, pip = base
        if not rows or nomic_macro is None:
            return base
        has_timing = any(r.get("elapsed_sec") is not None for r in rows)
        if not has_timing:
            return base
        if unc is None:
            unc = nomic_macro
        if bud is None:
            by_fam: dict[str, list[float]] = {}
            for r in rows:
                fam = str(r.get("family_key") or r.get("family") or "all")
                el = r.get("elapsed_sec")
                rew = float(r.get("native_reward") or 0.0) * 100.0
                by_fam.setdefault(fam, []).append(rew if (el is not None and float(el) <= 300.0) else 0.0)
            if by_fam:
                bud = sum(sum(v) / len(v) for v in by_fam.values()) / len(by_fam)
        return unc, bud, ovr, pip

    b_a = _compute_archsi_budget_from_items(archsi_core_items, _extract_budget(archsi))
    b_e = _compute_aecv_budget_from_items(aecv_core_items, _extract_budget(aecv))
    b_n = (
        (
            0.0 if (b_a[0] is not None or b_e[0] is not None) else None,
            0.0 if (b_a[1] is not None or b_e[1] is not None) else None,
            None,
            None,
        )
        if tool_calling_unsupported
        else _compute_nomic_budget_from_items(nomic_items, _extract_budget(nomic))
    )

    # Note: for tool_calling_unsupported, include 0.0 in uncapped/studio ONLY if archsi & aecv have budget scores
    if b_a[0] is not None and b_e[0] is not None and (b_n[0] is not None):
        uncapped_score_64k: float | None = (b_a[0] + b_e[0] + b_n[0]) / 3.0
    else:
        uncapped_score_64k = _mean_non_none(
            (b_a[0], b_e[0], None if tool_calling_unsupported else b_n[0])
        )
    if b_a[1] is not None and b_e[1] is not None and (b_n[1] is not None):
        studio_budget_score: float | None = (b_a[1] + b_e[1] + b_n[1]) / 3.0
    else:
        studio_budget_score = _mean_non_none(
            (b_a[1], b_e[1], None if tool_calling_unsupported else b_n[1])
        )
    budget_inversion_delta = (
        (uncapped_score_64k - studio_budget_score)
        if (uncapped_score_64k is not None and studio_budget_score is not None)
        else None
    )
    context_overrun_pct = _mean_non_none((b_a[2], b_e[2], b_n[2]))
    pipette_blanked_truncated_pct = _mean_non_none((b_a[3], b_e[3], b_n[3]))

    # Token Economy & Compute Proxy (use explicit token_economy OR real item/runtime counts — NEVER fabricate!)
    tok_raw = perf.get("token_economy") if isinstance(perf.get("token_economy"), dict) else {}
    in_txt_raw = _first_present(tok_raw, "input_text_tokens", default=perf.get("mean_input_text_tokens"))
    img_tok_raw = _first_present(tok_raw, "image_tokens", default=perf.get("mean_image_tokens"))
    reas_raw = _first_present(tok_raw, "reasoning_tokens", default=perf.get("mean_reasoning_tokens"))
    vis_raw = _first_present(tok_raw, "visible_answer_tokens", default=perf.get("mean_visible_answer_tokens"))

    input_text_tokens: float | None = float(in_txt_raw) if in_txt_raw is not None else None
    image_tokens: float | None = float(img_tok_raw) if img_tok_raw is not None else None
    reasoning_tokens: float | None = float(reas_raw) if reas_raw is not None else None
    visible_answer_tokens: float | None = float(vis_raw) if vis_raw is not None else None
    mean_prompt_tokens_per_task: float | None = None
    mean_output_tokens_per_task: float | None = None
    total_tokens_per_task: float | None = None

    if reasoning_tokens is not None and visible_answer_tokens is not None:
        mean_output_tokens_per_task = reasoning_tokens + visible_answer_tokens
    elif perf.get("mean_output_tokens_per_task") is not None:
        mean_output_tokens_per_task = float(perf["mean_output_tokens_per_task"])

    if input_text_tokens is not None and image_tokens is not None:
        mean_prompt_tokens_per_task = input_text_tokens + image_tokens

    # If token_economy was not explicitly supplied, compute real prompt/output token means from eval artifacts
    if mean_output_tokens_per_task is None:
        pillar_prompt_means: list[float] = []
        pillar_out_means: list[float] = []
        for rows_src in (archsi_core_items, aecv_core_items):
            p_vals = [float(r["prompt_tokens"]) for r in rows_src if r.get("prompt_tokens") is not None]
            c_vals = [float(r["completion_tokens"]) for r in rows_src if r.get("completion_tokens") is not None]
            if p_vals:
                pillar_prompt_means.append(sum(p_vals) / len(p_vals))
            if c_vals:
                pillar_out_means.append(sum(c_vals) / len(c_vals))
        rt_stats = nomic.get("runtime_stats") if isinstance(nomic.get("runtime_stats"), dict) else {}
        n_trials = int(nomic.get("num_trials") or 0)
        if not tool_calling_unsupported and n_trials > 0 and rt_stats:
            if rt_stats.get("total_prompt_tokens") is not None:
                pillar_prompt_means.append(float(rt_stats["total_prompt_tokens"]) / n_trials)
            if rt_stats.get("total_completion_tokens") is not None:
                pillar_out_means.append(float(rt_stats["total_completion_tokens"]) / n_trials)
        if pillar_prompt_means and mean_prompt_tokens_per_task is None:
            mean_prompt_tokens_per_task = sum(pillar_prompt_means) / len(pillar_prompt_means)
        if pillar_out_means:
            mean_output_tokens_per_task = sum(pillar_out_means) / len(pillar_out_means)

    if mean_prompt_tokens_per_task is not None and mean_output_tokens_per_task is not None:
        total_tokens_per_task = mean_prompt_tokens_per_task + mean_output_tokens_per_task
    elif mean_output_tokens_per_task is not None:
        total_tokens_per_task = mean_output_tokens_per_task

    total_params_b = float(dep.get("total_params_b") or 0.0)
    active_params_b = float(dep.get("active_params_b") or dep.get("effective_active_params_b") or total_params_b)
    loop_count = int(dep.get("loop_count") or 1)
    eff_active_raw = _first_present(dep, "effective_active_params_b")
    if eff_active_raw is None:
        eff_active_raw = perf.get("effective_active_params_b")
    effective_active_params_b = (
        float(eff_active_raw) if eff_active_raw is not None else (active_params_b * loop_count)
    )
    compute_proxy = (
        (effective_active_params_b * mean_output_tokens_per_task)
        if (mean_output_tokens_per_task is not None and effective_active_params_b > 0.0)
        else None
    )

    # Self-Hosted Unit Economics (Layer A/B/C already extracted above)
    gpu_sec_per_task = bc["gpu_sec_per_task"]
    sustained_agg_out_tps = bc["sustained_agg_out_tps"]

    cost_per_100_tasks: dict[str, dict[str, float | None]] = {}
    cost_per_1m_out_tokens: dict[str, dict[str, float | None]] = {}
    for tier in PRICING_TIER_KEYS:
        r_hr = rates[tier]
        cost_per_100_tasks[tier] = {}
        cost_per_1m_out_tokens[tier] = {}
        for u in UTILIZATION_LEVELS:
            uk = f"{u:.2f}"
            cost_per_100_tasks[tier][uk] = (
                compute_cost_per_100_tasks(r_hr, gpu_sec_per_task, u)
                if gpu_sec_per_task is not None
                else None
            )
            cost_per_1m_out_tokens[tier][uk] = (
                compute_cost_per_1m_out_tokens(r_hr, sustained_agg_out_tps, u)
                if (sustained_agg_out_tps is not None and sustained_agg_out_tps > 0.0)
                else None
            )

    # Diagnostics
    archsi_dimensions = _extract_archsi_dimensions(archsi, archsi_core_items)
    stirrup_tools, mean_tool_calls, raw_tool_taxonomy = _extract_stirrup_tools(nomic)

    plan_exact_5of5, _ = _pct_from_keys(aecv, pct_keys=("plan_exact_5of5_pct",), frac_keys=("plan_exact_5of5",))
    aecv_mae_raw = _first_present(aecv, "mae_overall", "mae")
    aecv_mae = float(aecv_mae_raw) if aecv_mae_raw is not None else None

    _CURATED_SHORT_NAMES: dict[str, str] = {
        "gemma-4-31b-it": "Gemma 4 31B",
        "gemma-4-26b-a4b-it": "Gemma 4 26B-A4B",
        "muse-glimmer-30b": "Muse-Glimmer-30B",
        "qwen3.8-27b-thinking": "Qwen3.8-27B (Thk)",
        "qwen3.8-27b-non-thinking": "Qwen3.8-27B (Fast)",
        "qwen3.8-27b-fp8": "Qwen3.8-27B FP8",
        "qwen3.6-35b-a3b-fp8-thinking": "Qwen3.6-35B (Thk)",
        "qwen3.6-35b-a3b-fp8-non-thinking": "Qwen3.6-35B (Fast)",
        "qwen3.5-9b": "Qwen3.5-9B",
        "inkling-2-mini": "Inkling-2-Mini",
        "step3-vl-10b": "Step3-VL-10B",
        "glm-4.6v-awq-4bit": "GLM-4.6V AWQ",
        "glm-4.6v-flash": "GLM-4.6V-Flash",
        "llama-4-scout-w4a16": "Llama 4 Scout",
        "ministral-3-14b-reasoning-2512": "Ministral-3-14B",
        "mimo-v2.6-distill-qwen-9b": "MiMo-v2.6-9B",
        "internvl3.5-30b-a3b-hf": "InternVL3.5-30B",
        "kimi-vl-a3b-thinking-2506": "Kimi-VL-A3B",
    }

    return {
        "profile_id": profile_id,
        "model_id": model_id,
        "display_name": display_name,
        "short_name": str(dep.get("short_name") or _CURATED_SHORT_NAMES.get(profile_id, display_name)),
        "lab": lab,
        "lab_color": get_lab_color(lab, model_id=model_id),
        "architecture": str(dep.get("architecture") or dep.get("arch_kind") or perf.get("arch_kind") or ""),
        "architecture_type": arch_type,
        "total_params_b": total_params_b,
        "active_params_b": active_params_b,
        "effective_active_params_b": effective_active_params_b,
        "loop_count": loop_count,
        "quantization": str(dep.get("quantization") or dep.get("precision") or "BF16"),
        "reasoning_mode": reasoning_mode,
        "variant_pair_id": dep.get("variant_pair_id") or dep.get("base_model_id"),
        "loaded_vram_gib": float(dep.get("loaded_vram_gib") or 0.0),
        "max_model_len": max_model_len,
        "reduced_context": reduced_context,
        "license": str(dep.get("license") or "Apache-2.0"),
        "hf_revision": str(dep.get("hf_revision") or ""),
        "vllm_image_digest": str(_first_present(dep, "vllm_image_digest", "container_digest", default="") or ""),
        "qualified": True,
        "partial": bool(partial),
        "tool_calling_unsupported": tool_calling_unsupported,
        "ignore_eos_supported": q5b_ignore_eos,
        "status": "partial" if partial else "qualified",
        "intelligence": {
            "aec_index_macro": aec_index_macro,
            "aec_index_pop_weighted": aec_index_pop,
            "aec_index_ci_low": comp_ci_low,
            "aec_index_ci_high": comp_ci_high,
            "aec_index_ci_half": comp_ci_half,
            "ci_method": ci_method,
            "used_item_bootstrap": used_item_bootstrap,
            "pillars": {
                "archsibench": {
                    "macro": archsi_macro,
                    "pop_weighted": archsi_pop,
                    "ci_half": archsi_ci_h,
                },
                "aecv_uc1": {
                    "macro": aecv_macro,
                    "pop_weighted": aecv_pop,
                    "ci_half": aecv_ci_h,
                    "plan_exact_5of5": plan_exact_5of5,
                    "mae": aecv_mae,
                    "zero_target_fpr": aecv.get("zero_target_fpr") if isinstance(aecv.get("zero_target_fpr"), dict) else None,
                },
                "nomic_aec": {
                    "macro": nomic_macro,
                    "pop_weighted": nomic_pop,
                    "ci_half": nomic_ci_h,
                    "schema_valid_reward": nomic_schema_reward,
                    "tool_calling_unsupported": tool_calling_unsupported,
                },
            },
            "thinking_delta": None,  # Populated after pairing pass
        },
        "anti_benchmaxing": {
            "public_probe_score": public_probe_score,
            "perturbed_score": perturbed_score,
            "delta_inv": delta_inv,
            "archsi_public_probe": archsi_pub_probe,
            "archsi_perturbed": archsi_pert,
            "aecv_public_probe": aecv_pub_probe,
            "aecv_perturbed": aecv_pert,
            "option_perm_flip_rate": option_perm_flip_rate,
            "rotation_flip_rate": rotation_flip_rate,
            "count_flip_rate": count_flip_rate,
            "acc_heldout_img": acc_heldout_img,
            "acc_heldout_img_ci_half": fpqa_img_ci_h,
            "acc_heldout_json": acc_heldout_json,
            "acc_heldout_json_ci_half": fpqa_json_ci_h,
            "modality_gap": modality_gap,
            "clean_sheet_fp": clean_fp,
            "clean_sheet_total": clean_total,
            "fpr_clean": fpr_clean,
            "fpr_clean_ci_low": fpr_ci_low,
            "fpr_clean_ci_high": fpr_ci_high,
            "fresh_defect_recall": fresh_defect_recall,
            "fresh_defect_ci_low": fresh_defect_ci_low,
            "fresh_defect_ci_high": fresh_defect_ci_high,
            "delta_fresh": delta_fresh,
            "invalid_trials": invalid_trials,
        },
        "consistency": {
            "pass_at_1": pass_at_1,
            "pass_at_3": pass_at_3,
            "pass_pow_3": pass_pow_3,
            "consistency_gap": consistency_gap,
            "repeat_buckets": repeat_buckets,
            "pillar_pass_at_1": {"archsibench": a_p1, "aecv_uc1": e_p1, "nomic_aec": n_p1},
            "pillar_pass_at_3": {"archsibench": a_p3, "aecv_uc1": e_p3, "nomic_aec": n_p3},
            "pillar_pass_pow_3": {"archsibench": a_pp3, "aecv_uc1": e_pp3, "nomic_aec": n_pp3},
        },
        "budget_audit": {
            "uncapped_score_64k": uncapped_score_64k,
            "studio_budget_score": studio_budget_score,
            "budget_inversion_delta": budget_inversion_delta,
            "context_overrun_pct": context_overrun_pct,
            "pipette_blanked_truncated_pct": pipette_blanked_truncated_pct,
            "pillar_uncapped": {"archsibench": b_a[0], "aecv_uc1": b_e[0], "nomic_aec": b_n[0]},
            "pillar_studio": {"archsibench": b_a[1], "aecv_uc1": b_e[1], "nomic_aec": b_n[1]},
        },
        "tokens": {
            "input_text_tokens": input_text_tokens,
            "image_tokens": image_tokens,
            "reasoning_tokens": reasoning_tokens,
            "visible_answer_tokens": visible_answer_tokens,
            "mean_prompt_tokens_per_task": mean_prompt_tokens_per_task,
            "mean_output_tokens_per_task": mean_output_tokens_per_task,
            "total_tokens_per_task": total_tokens_per_task,
            "compute_proxy": compute_proxy,
        },
        "performance": {
            "e2e_task_sec": bc["e2e_task_sec"],
            "operating_concurrency": bc["operating_concurrency"],
            "elapsed_paid_wall_gpu_seconds": bc["elapsed_paid_wall_gpu_seconds"],
            "completed_tasks": bc["completed_tasks"],
            "gpu_sec_per_task": gpu_sec_per_task,
            "sustained_agg_out_tps": sustained_agg_out_tps,
            "mean_gpu_power_w": bc["mean_gpu_power_w"],
            "peak_aggregate_output_tps": bc["peak_aggregate_output_tps"],
            "slo_max_concurrent_agents": bc["slo_max_concurrent_agents"],
            "layer_a": layer_a,
            "concurrency_curve": bc["concurrency_curve"],
            "layer_b_curve": bc["layer_b_curve"],
            "layer_c_curve": bc["layer_c_curve"],
        },
        "economics": {
            "cost_per_100_tasks": cost_per_100_tasks,
            "cost_per_1m_out_tokens": cost_per_1m_out_tokens,
            "headline_cost_per_100_payg_u50": cost_per_100_tasks["payg"]["0.50"],
            "headline_cost_per_100_ri3yr_u50": cost_per_100_tasks["ri_3yr"]["0.50"],
            "headline_cost_per_1m_payg_u50": cost_per_1m_out_tokens["payg"]["0.50"],
        },
        "diagnostics": {
            "archsi_dimensions": archsi_dimensions,
            "stirrup_tools": stirrup_tools,
            "mean_tool_calls_per_task": mean_tool_calls,
            "tool_taxonomy": raw_tool_taxonomy,
        },
    }


def _load_infeasible_models(results_dir: Path) -> list[dict[str, Any]]:
    infeasible_dir = results_dir / "infeasible"
    if not infeasible_dir.is_dir():
        return []
    records: list[dict[str, Any]] = []
    candidates: list[Path] = []
    for entry in sorted(infeasible_dir.iterdir()):
        if entry.is_dir() and (entry / "infeasible.json").is_file():
            candidates.append(entry / "infeasible.json")
        elif entry.is_file() and entry.suffix == ".json":
            candidates.append(entry)

    for fp in candidates:
        raw = _read_json(fp)
        fallback_pid = fp.parent.name if fp.name == "infeasible.json" else fp.stem
        records.append(_build_infeasible_record(raw, fallback_profile_id=fallback_pid))
    return records


def _link_thinking_pairs(models: list[dict[str, Any]]) -> None:
    """Annotate paired Thinking vs. Non-Thinking variants with exact score deltas."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for m in models:
        pair_key = m.get("variant_pair_id")
        if not pair_key:
            pid_low = str(m["profile_id"]).lower()
            for suffix in ("-non-thinking", "-nonthinking", "-thinking", "_non_thinking", "_nonthinking", "_thinking"):
                if pid_low.endswith(suffix):
                    pair_key = pid_low[: -len(suffix)]
                    break
        if not pair_key and "/" in str(m.get("model_id") or ""):
            pair_key = str(m["model_id"]).lower()
        if pair_key:
            groups.setdefault(str(pair_key), []).append(m)

    for _, members in groups.items():
        thinking = [m for m in members if m["reasoning_mode"] == "thinking"]
        non_thinking = [
            m
            for m in members
            if m["reasoning_mode"] in ("non_thinking", "non-thinking", "nonthinking", "direct", "standard")
        ]
        if thinking and non_thinking:
            t_m = thinking[0]
            nt_m = non_thinking[0]
            t_score = t_m["intelligence"].get("aec_index_macro")
            nt_score = nt_m["intelligence"].get("aec_index_macro")
            if t_score is not None and nt_score is not None:
                delta = t_score - nt_score
                t_m["intelligence"]["thinking_delta"] = delta
                nt_m["intelligence"]["thinking_delta"] = -delta


def build_warehouse(
    results_dir: Path,
    pricing_path: Path,
    output_path: Path | None = None,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Aggregate all qualified profile directories and pricing into the canonical warehouse dict.

    Strict qualification gate (Issue #13):
      - Never admits a model into `models` merely because `deployment.json` exists.
      - Requires `qualification.json` with `core_passed == True` AND at least one completed
        benchmark `summary.json`.
      - Flags `partial: True` if `COMPLETE.json` is absent.
      - Routes any failed/infeasible model strictly into `infeasible` (and alias `infeasible_models`).
    """
    pricing = load_pricing_snapshot(pricing_path)
    models: list[dict[str, Any]] = []
    infeasible_by_id: dict[str, dict[str, Any]] = {
        rec["profile_id"]: rec for rec in _load_infeasible_models(results_dir)
    }

    if results_dir.is_dir():
        for entry in sorted(results_dir.iterdir()):
            if not entry.is_dir() or entry.name == "infeasible" or entry.name.startswith("."):
                continue

            dep = _read_json(entry / "deployment.json")
            qual = _read_json(entry / "qualification.json")
            perf = _read_json(entry / "perf" / "summary.json")
            qinfo = _parse_qualification(qual)
            pid = str(dep.get("profile_id") or qual.get("profile_id") or entry.name)
            is_complete = (entry / "COMPLETE.json").is_file()

            # Already recorded infeasible (e.g., OOM/crash during benchmark) without COMPLETE.json
            if pid in infeasible_by_id and not is_complete:
                continue

            # Explicit qualification failure or infeasible perf status -> route strictly to infeasible
            perf_infeasible = str(perf.get("status") or "").strip().lower() == "infeasible_on_a100_vllm"
            dep_infeasible = str(dep.get("status") or "").strip().lower() == "infeasible_on_a100_vllm"
            if (qinfo["present"] and not qinfo["core_passed"]) or perf_infeasible or dep_infeasible:
                if pid not in infeasible_by_id:
                    infeasible_by_id[pid] = _build_infeasible_record(
                        qual or perf or dep,
                        fallback_profile_id=pid,
                        dep=dep,
                        failed_gates=qinfo["failed_gates"] if qinfo["present"] else ["infeasible"],
                        reason=qinfo["reason"] if qinfo["present"] else "Marked infeasible_on_a100_vllm",
                    )
                continue

            # Strict admission gate: qualified core gate + >=1 completed benchmark summary.json
            if not (qinfo["present"] and qinfo["core_passed"] and _has_completed_benchmark(entry)):
                continue

            models.append(
                _aggregate_profile(
                    entry,
                    pricing=pricing,
                    qual_parsed=qinfo,
                    partial=not is_complete,
                    bootstrap_resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                )
            )

    _link_thinking_pairs(models)
    models.sort(
        key=lambda m: (
            m["intelligence"]["aec_index_macro"] is None,
            -(m["intelligence"]["aec_index_macro"] if m["intelligence"]["aec_index_macro"] is not None else 0.0),
            m["profile_id"],
        )
    )
    infeasible = [infeasible_by_id[k] for k in sorted(infeasible_by_id.keys())]

    warehouse = {
        "schema_version": "1.0.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "methodology_version": "1.0.0",
        "hardware_envelope": {
            "gpu_count": 1,
            "gpu_model": pricing["gpu_model"],
            "vram_gib": 80.0,
            "compute_capability": "SM 8.0",
            "inference_engine": "vLLM",
        },
        "pricing": pricing,
        "utilization_levels": list(UTILIZATION_LEVELS),
        "models": models,
        "infeasible": infeasible,
        "infeasible_models": infeasible,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.parent / f".{output_path.name}.tmp.{os.getpid()}"
        tmp_path.write_text(json.dumps(warehouse, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, output_path)

    return warehouse


# ---------------------------------------------------------------------------
# Strict Numerical Reconciliation Verifier (tolerance <= 1e-6)
# ---------------------------------------------------------------------------

def verify_reconciliation(warehouse: dict[str, Any], tol: float = 1e-6) -> list[str]:
    """Recompute every derived metric from unrounded inputs and assert agreement within `tol`.

    Returns a list of discrepancy descriptions (empty list == 100% reconciled).
    """
    errors: list[str] = []
    rates = warehouse["pricing"]["rates_per_hour"]

    def _chk(label: str, actual: float | None, expected: float | None) -> None:
        if expected is None:
            if actual is not None:
                errors.append(f"{label}: expected None, got {actual}")
            return
        if actual is None:
            errors.append(f"{label}: actual is None, expected {expected:.12g}")
            return
        if not (math.isfinite(actual) and math.isfinite(expected)):
            errors.append(f"{label}: non-finite value actual={actual} expected={expected}")
            return
        if abs(actual - expected) > tol:
            errors.append(
                f"{label}: actual={actual:.12g} vs expected={expected:.12g} (diff={abs(actual - expected):.3e} > {tol})"
            )

    for m in warehouse.get("models", []):
        pid = m["profile_id"]
        if not m.get("qualified", False):
            errors.append(f"{pid}.qualified: unqualified model admitted into warehouse['models']")

        intel = m["intelligence"]
        pil = intel["pillars"]
        a_mac = pil["archsibench"]["macro"]
        e_mac = pil["aecv_uc1"]["macro"]
        n_mac = pil["nomic_aec"]["macro"]
        a_pop = pil["archsibench"]["pop_weighted"]
        e_pop = pil["aecv_uc1"]["pop_weighted"]
        n_pop = pil["nomic_aec"]["pop_weighted"]

        if a_mac is not None and e_mac is not None and n_mac is not None:
            _chk(f"{pid}.aec_index_macro", intel["aec_index_macro"], (a_mac + e_mac + n_mac) / 3.0)
        else:
            _chk(f"{pid}.aec_index_macro", intel["aec_index_macro"], None)

        if a_pop is not None and e_pop is not None and n_pop is not None:
            _chk(f"{pid}.aec_index_pop_weighted", intel["aec_index_pop_weighted"], (a_pop + e_pop + n_pop) / 3.0)
        else:
            _chk(f"{pid}.aec_index_pop_weighted", intel["aec_index_pop_weighted"], None)

        if intel.get("ci_method") == "propagated_pillar_ci" and intel["aec_index_macro"] is not None:
            exp_h = (1.0 / 3.0) * math.sqrt(
                pil["archsibench"]["ci_half"] ** 2
                + pil["aecv_uc1"]["ci_half"] ** 2
                + pil["nomic_aec"]["ci_half"] ** 2
            )
            _chk(f"{pid}.aec_index_ci_half", intel["aec_index_ci_half"], exp_h)
            _chk(f"{pid}.aec_index_ci_low", intel["aec_index_ci_low"], intel["aec_index_macro"] - exp_h)
            _chk(f"{pid}.aec_index_ci_high", intel["aec_index_ci_high"], intel["aec_index_macro"] + exp_h)
        elif intel.get("ci_method") == "paired_stratified_cluster_bootstrap":
            _chk(
                f"{pid}.aec_index_ci_half",
                intel["aec_index_ci_half"],
                (intel["aec_index_ci_high"] - intel["aec_index_ci_low"]) * 0.5,
            )

        # Anti-benchmaxing
        ab = m["anti_benchmaxing"]
        inv_pairs: list[tuple[float, float]] = []
        if ab["archsi_public_probe"] is not None and ab["archsi_perturbed"] is not None:
            inv_pairs.append((ab["archsi_public_probe"], ab["archsi_perturbed"]))
        if ab["aecv_public_probe"] is not None and ab["aecv_perturbed"] is not None:
            inv_pairs.append((ab["aecv_public_probe"], ab["aecv_perturbed"]))
        if inv_pairs:
            exp_pub = sum(p for p, _ in inv_pairs) / len(inv_pairs)
            exp_pert = sum(q for _, q in inv_pairs) / len(inv_pairs)
            _chk(f"{pid}.public_probe_score", ab["public_probe_score"], exp_pub)
            _chk(f"{pid}.perturbed_score", ab["perturbed_score"], exp_pert)
            _chk(f"{pid}.delta_inv", ab["delta_inv"], exp_pub - exp_pert)
        else:
            _chk(f"{pid}.public_probe_score", ab["public_probe_score"], None)
            _chk(f"{pid}.perturbed_score", ab["perturbed_score"], None)
            _chk(f"{pid}.delta_inv", ab["delta_inv"], None)

        if ab["acc_heldout_json"] is not None and ab["acc_heldout_img"] is not None:
            _chk(f"{pid}.modality_gap", ab["modality_gap"], ab["acc_heldout_json"] - ab["acc_heldout_img"])
        else:
            _chk(f"{pid}.modality_gap", ab["modality_gap"], None)

        if ab["clean_sheet_total"] is not None and ab["clean_sheet_total"] > 0 and ab["clean_sheet_fp"] is not None:
            exp_fpr, exp_lo, exp_hi = wilson_ci(ab["clean_sheet_fp"], ab["clean_sheet_total"])
            _chk(f"{pid}.fpr_clean", ab["fpr_clean"], exp_fpr)
            _chk(f"{pid}.fpr_clean_ci_low", ab["fpr_clean_ci_low"], exp_lo)
            _chk(f"{pid}.fpr_clean_ci_high", ab["fpr_clean_ci_high"], exp_hi)

        # Consistency
        cons = m["consistency"]
        if cons["pass_at_3"] is not None and cons["pass_pow_3"] is not None:
            _chk(f"{pid}.consistency_gap", cons["consistency_gap"], cons["pass_at_3"] - cons["pass_pow_3"])
        else:
            _chk(f"{pid}.consistency_gap", cons["consistency_gap"], None)
        buckets = cons["repeat_buckets"]
        if buckets is not None:
            _chk(f"{pid}.repeat_buckets_sum", sum(buckets.values()), 100.0)

        # Budget audit
        ba = m["budget_audit"]
        if ba["uncapped_score_64k"] is not None and ba["studio_budget_score"] is not None:
            _chk(f"{pid}.budget_inversion_delta", ba["budget_inversion_delta"], ba["uncapped_score_64k"] - ba["studio_budget_score"])
        else:
            _chk(f"{pid}.budget_inversion_delta", ba["budget_inversion_delta"], None)

        # Tokens & Compute Proxy
        tok = m["tokens"]
        if tok["reasoning_tokens"] is not None and tok["visible_answer_tokens"] is not None:
            _chk(
                f"{pid}.mean_output_tokens_per_task",
                tok["mean_output_tokens_per_task"],
                tok["reasoning_tokens"] + tok["visible_answer_tokens"],
            )
        if (
            tok["input_text_tokens"] is not None
            and tok["image_tokens"] is not None
            and tok["mean_output_tokens_per_task"] is not None
        ):
            _chk(
                f"{pid}.total_tokens_per_task",
                tok["total_tokens_per_task"],
                tok["input_text_tokens"] + tok["image_tokens"] + tok["mean_output_tokens_per_task"],
            )
        if tok["mean_output_tokens_per_task"] is not None and m["effective_active_params_b"] > 0.0:
            _chk(
                f"{pid}.compute_proxy",
                tok["compute_proxy"],
                m["effective_active_params_b"] * tok["mean_output_tokens_per_task"],
            )

        # Performance & Self-Hosted Economics
        perf = m["performance"]
        if (
            perf["elapsed_paid_wall_gpu_seconds"] is not None
            and perf["completed_tasks"] is not None
            and perf["completed_tasks"] > 0
        ):
            _chk(
                f"{pid}.gpu_sec_per_task",
                perf["gpu_sec_per_task"],
                perf["elapsed_paid_wall_gpu_seconds"] / perf["completed_tasks"],
            )

        econ = m["economics"]
        for tier in PRICING_TIER_KEYS:
            r_hr = rates[tier]
            for u in UTILIZATION_LEVELS:
                uk = f"{u:.2f}"
                exp_c100 = (
                    compute_cost_per_100_tasks(r_hr, perf["gpu_sec_per_task"], u)
                    if perf["gpu_sec_per_task"] is not None
                    else None
                )
                exp_c1m = (
                    compute_cost_per_1m_out_tokens(r_hr, perf["sustained_agg_out_tps"], u)
                    if (perf["sustained_agg_out_tps"] is not None and perf["sustained_agg_out_tps"] > 0.0)
                    else None
                )
                _chk(f"{pid}.cost_per_100_tasks[{tier}][{uk}]", econ["cost_per_100_tasks"][tier][uk], exp_c100)
                _chk(f"{pid}.cost_per_1m_out_tokens[{tier}][{uk}]", econ["cost_per_1m_out_tokens"][tier][uk], exp_c1m)

        _chk(f"{pid}.headline_cost_per_100_payg_u50", econ["headline_cost_per_100_payg_u50"], econ["cost_per_100_tasks"]["payg"]["0.50"])
        _chk(f"{pid}.headline_cost_per_100_ri3yr_u50", econ["headline_cost_per_100_ri3yr_u50"], econ["cost_per_100_tasks"]["ri_3yr"]["0.50"])
        _chk(f"{pid}.headline_cost_per_1m_payg_u50", econ["headline_cost_per_1m_payg_u50"], econ["cost_per_1m_out_tokens"]["payg"]["0.50"])

        for pt in perf.get("concurrency_curve", []):
            c = pt["concurrency"]
            exp_kw = (
                (pt["agg_tps"] / (pt["power_w"] / 1000.0))
                if (pt["agg_tps"] is not None and pt["power_w"] is not None and pt["power_w"] > 0)
                else None
            )
            exp_dh = (
                (pt["agg_tps"] / rates["payg"])
                if (pt["agg_tps"] is not None and rates["payg"] > 0)
                else None
            )
            _chk(f"{pid}.curve[c={c}].agg_tps_per_kw", pt["agg_tps_per_kw"], exp_kw)
            _chk(f"{pid}.curve[c={c}].agg_tps_per_dollar_hr", pt["agg_tps_per_dollar_hr"], exp_dh)

    return errors


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build canonical AEC-Open-Bench warehouse.json")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--pricing",
        type=Path,
        default=Path("infra/azure-centralus-pricing-2026-11-29.json"),
    )
    parser.add_argument("--output", type=Path, default=Path("results/warehouse.json"))
    parser.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--verify-reconciliation", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    if args.verify_only:
        warehouse = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        warehouse = build_warehouse(
            results_dir=args.results_dir,
            pricing_path=args.pricing,
            output_path=args.output,
            bootstrap_resamples=args.bootstrap_resamples,
        )
        print(
            f"Wrote {args.output} ({len(warehouse['models'])} qualified models, "
            f"{len(warehouse['infeasible_models'])} infeasible models)."
        )

    if args.verify_reconciliation or args.verify_only:
        errs = verify_reconciliation(warehouse, tol=1e-6)
        if errs:
            print(f"RECONCILIATION FAILED ({len(errs)} discrepancies):", file=sys.stderr)
            for e in errs[:25]:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print("Reconciliation check PASSED (all derived metrics match unrounded inputs within 1e-6).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
