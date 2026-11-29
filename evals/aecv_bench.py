"""Core 2: AECV-Bench UC1 (Object Counting) loader, scorer, robustness suite, and runner.

Upstream dataset: `AECFoundry/AECV-Bench` pinned to `e6f9364`.

Disclosed upstream fixes (METHODOLOGY.md §3.2):
  1. Loads all 120 real floorplans strictly from `1 - Full Datasets/<folder>/`
     (bypassing the 120 broken symlinks in `all-images/`).
  2. Reads `metadata.json` with `utf-8-sig` (handling the 17 BOM-prefixed files).
  3. Detects MIME type strictly from magic bytes (fixing the 3 WebP files named `.jpg`).
  4. Reports native 5-field exact-match accuracy (`Door`, `Window`, `Space`, `Bedroom`,
     `Toilet`), `plan_exact_5of5`, `element_pass^3`, `plan_pass^3`, `pass@3`, MAE,
     Zero-Target False-Positive Rate (`y == 0 and y_hat > 0`) with 95% Wilson CI,
     and labeled native MAPE (explicitly skipping `y == 0 and y_hat != 0` to match
     upstream `visualizer.py`).
  5. Includes the 120-probe Orientation & Contrast Robustness suite (40 `rot90`,
     40 `flip180`, 40 `style_inv`), explicitly framed as orientation & OCR robustness.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from evals.common import (
    InfrastructureError,
    RunArtifactWriter,
    VLLMClient,
    add_sampling_cli_args,
    assert_acceptable_transport_error_rate,
    build_multimodal_messages,
    detect_image_mime,
    image_to_data_uri,
    make_cache_salt,
    resolve_sampling_config,
    resolve_sampling_from_cli_args,
    stable_int_seed,
)
from evals.markup import extract_json_object, normalize_completion
from evals.stats import (
    compute_repeat_metrics,
    paired_bootstrap_diff,
    paired_stratified_cluster_bootstrap,
    wilson_ci,
)

FIELDS: tuple[str, ...] = ("Door", "Window", "Space", "Bedroom", "Toilet")
DEFAULT_SEEDS: tuple[int, ...] = (101, 202, 303)
MANIFEST_SEED = "2026-11-29"
PERTURBATION_TYPES: tuple[str, ...] = ("rot90", "flip180", "style_inv")
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})

# Verbatim upstream COUNTING_RULES from AECFoundry/AECV-Bench/src/analyzers/prompts.py
COUNTING_RULES = """
1. Counting Rules and Interpretation Guidelines

You must follow these rules precisely—these match the logic used in preparing the ground-truth dataset. All counts MUST be based on the entire floor-plan image.

1.1 General

- Always consider the entire drawing before counting anything.
- Understand the entire drawing as a architectural and/or engineering drawing before counting anything.
Drawings may use different languages, symbols, and conventions; interpret them consistently.

1.2 Doors

- Count only openable doors (swing doors drawn with an arc).
- Do NOT count sliding closet doors, pantry sliders, or furniture-like wooden sliders on internal walls.
- Each leaf counts separately, i.e, a double-leaf door = 2 doors and a triple-leaf door = 3 doors, etc. and so on.
- Garage entrances are NOT doors.

1.3 Windows

- All sliding openings are counted as windows.
- French doors or large glazed openings are counted as windows, NOT doors.
- Multiple adjacent windows (or sliding units) without a gap between them count as ONE single window group.
- Tiny toilet windows must be counted even if very small.
- Garage entrances are NOT windows. 

1.4 Spaces / Rooms

- Count all enclosed spaces, even if unlabeled.
- Partnerships of adjacent but separated spaces (e.g., WC next to Bath) are counted individually.

1.5 Bedrooms

A space labeled "Bedroom,","Chambre," "Zimmer," "Camera," etc., or equivalent should be counted as a bedroom.

1.6 Toilets

- The following labels all count as toilet units, each counted individually:
WC, W.C., Bath, Bain, Douche, Shower, SDB, Bathroom, Toilet, etc.
- Lavatory are not counted as toilets.

Make sure your counts follow all the rules above.
"""

# Exact upstream PlanElements JSON schema (AECV-Bench/src/models/plan_elements.py)
PLAN_ELEMENTS_JSON_SCHEMA: dict[str, Any] = {
    "title": "PlanElements",
    "description": "Schema for floor plan element counts.",
    "type": "object",
    "properties": {
        "Door": {
            "title": "Door",
            "type": "integer",
            "description": "TOTAL number of doors (all types)",
        },
        "Window": {
            "title": "Window",
            "type": "integer",
            "description": "TOTAL number of windows (all types)",
        },
        "Space": {
            "title": "Space",
            "type": "integer",
            "description": (
                "TOTAL count of distinct spaces/rooms — "
                "include every enclosed area, large or small, habitable or not "
                "(bedrooms, closets, terrace, WC, storage, halls, etc.)."
            ),
        },
        "Bedroom": {
            "title": "Bedroom",
            "type": "integer",
            "description": "TOTAL number of bedrooms",
        },
        "Toilet": {
            "title": "Toilet",
            "type": "integer",
            "description": "TOTAL number of toilets/WCs",
        },
    },
    "required": list(FIELDS),
    "additionalProperties": False,
}


@dataclass(frozen=True)
class AECVPlan:
    """One verified real floorplan from AECV-Bench UC1 `1 - Full Datasets/`."""

    plan_id: str
    image_path: Path
    ground_truth: dict[str, int]
    width: int
    height: int
    mime: str
    file_ext: str


# ---------------------------------------------------------------------------
# Dataset loader (strictly `1 - Full Datasets/`, magic-byte MIME, utf-8-sig BOM)
# ---------------------------------------------------------------------------


def resolve_full_datasets_dir(data_dir: Path | str) -> Path:
    """Locate `1 - Full Datasets` strictly, refusing `all-images/` symlinks."""
    root = Path(data_dir)
    if root.name == "all-images":
        raise ValueError("Refusing broken `all-images/` directory; pass `1 - Full Datasets/` or repo root")
    candidates = [
        root,
        root / "1 - Full Datasets",
        root / "Use Case 1 - Object Counting" / "1 - Full Datasets",
        root / "data" / "Use Case 1 - Object Counting" / "1 - Full Datasets",
    ]
    for cand in candidates:
        if cand.is_dir() and any((child / "metadata.json").is_file() for child in cand.iterdir() if child.is_dir()):
            return cand
    raise FileNotFoundError(
        f"Could not find AECV-Bench `1 - Full Datasets/` folders under {root}"
    )


def _find_plan_image(folder: Path) -> Path:
    """Find the floorplan image inside a single plan folder (ignoring symlinks)."""
    for ext in (".png", ".jpg", ".jpeg", ".webp", ".PNG", ".JPG", ".JPEG", ".WEBP"):
        cand = folder / f"{folder.name}{ext}"
        if cand.is_file() and not cand.is_symlink():
            return cand
    for child in sorted(folder.iterdir()):
        if child.is_file() and not child.is_symlink() and child.suffix.lower() in IMAGE_EXTENSIONS:
            return child
    raise FileNotFoundError(f"No floorplan image found in {folder}")


def load_aecv_dataset(data_dir: Path | str) -> list[AECVPlan]:
    """Load all real floorplans strictly from `1 - Full Datasets/<folder>/`."""
    base = resolve_full_datasets_dir(data_dir)
    plans: list[AECVPlan] = []
    for folder in sorted(p for p in base.iterdir() if p.is_dir()):
        meta_path = folder / "metadata.json"
        if not meta_path.is_file():
            continue
        meta_raw = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        gt: dict[str, int] = {}
        for field in FIELDS:
            if field not in meta_raw:
                raise KeyError(f"Missing field '{field}' in {meta_path}")
            val = meta_raw[field]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"Invalid integer count for {field} in {meta_path}: {val!r}")
            gt[field] = val

        img_path = _find_plan_image(folder)
        raw_bytes = img_path.read_bytes()
        mime = detect_image_mime(raw_bytes)
        with Image.open(img_path) as im:
            w, h = im.size

        plans.append(
            AECVPlan(
                plan_id=folder.name,
                image_path=img_path,
                ground_truth=gt,
                width=w,
                height=h,
                mime=mime,
                file_ext=img_path.suffix.lower(),
            )
        )

    if not plans:
        raise ValueError(f"No valid AECV-Bench floorplan folders found in {base}")
    return plans


# ---------------------------------------------------------------------------
# Prompt & response_format builders
# ---------------------------------------------------------------------------


def build_aecv_prompt(*, use_structured_output: bool = True) -> tuple[str, dict[str, Any] | None]:
    """Build upstream AECV-Bench counting prompt and optional vLLM JSON `response_format`."""
    if use_structured_output:
        intro = (
            "You are an expert floor-plan analyst trained to interpret architectural "
            "and engineering drawings in any language.\n\n"
            "Your task is to fully understand the drawing first, then count the elements exactly "
            "according to the rules below, and then return ONLY the JSON strictly following the provided schema."
        )
        response_format: dict[str, Any] | None = {
            "type": "json_schema",
            "json_schema": {
                "name": "PlanElements",
                "strict": True,
                "schema": PLAN_ELEMENTS_JSON_SCHEMA,
            },
        }
    else:
        schema_str = json.dumps(PLAN_ELEMENTS_JSON_SCHEMA, indent=2)
        intro = (
            "You are an expert floor-plan analyst trained to interpret architectural "
            "and engineering drawings in any language.\n\n"
            "Your task is to fully understand the drawing first, then count the elements exactly "
            "according to the rules below, and then return ONLY the JSON strictly following the provided schema:\n\n"
            f"{schema_str}\n"
        )
        response_format = None

    return f"{intro}\n\n{COUNTING_RULES}", response_format


# ---------------------------------------------------------------------------
# Orientation & Contrast Robustness Suite (120 probes: 40 rot90, 40 flip180, 40 style_inv)
# ---------------------------------------------------------------------------


def build_aecv_robustness_probes(
    plans: Sequence[AECVPlan],
    *,
    seed: str = MANIFEST_SEED,
) -> list[dict[str, Any]]:
    """Deterministically partition plans evenly across `rot90`, `flip180`, and `style_inv`.

    For the full 120-plan dataset, produces exactly 40 `rot90`, 40 `flip180`,
    and 40 `style_inv` probes with strictly invariant ground-truth counts.
    """
    ordered = sorted(plans, key=lambda p: p.plan_id)
    rng = np.random.default_rng(stable_int_seed(seed, "aecv_robustness_partition"))
    perm_idx = [int(i) for i in rng.permutation(len(ordered))]

    probes: list[dict[str, Any]] = []
    for rank, idx in enumerate(perm_idx):
        plan = ordered[idx]
        ptype = PERTURBATION_TYPES[rank % len(PERTURBATION_TYPES)]
        probes.append(
            {
                "plan_id": plan.plan_id,
                "probe_id": f"{plan.plan_id}__{ptype}",
                "perturbation": ptype,
                "plan": plan,
            }
        )
    probes.sort(key=lambda x: (x["perturbation"], x["plan_id"]))
    return probes


def perturb_aecv_image(image: Image.Image, perturbation: str) -> Image.Image:
    """Apply an orientation or contrast/inversion perturbation to a floorplan image."""
    rgb = image.convert("RGB")
    if perturbation == "rot90":
        return rgb.transpose(Image.Transpose.ROTATE_90)
    if perturbation == "flip180":
        return rgb.transpose(Image.Transpose.ROTATE_180)
    if perturbation == "style_inv":
        inverted = ImageOps.invert(rgb)
        return ImageEnhance.Contrast(inverted).enhance(1.25)
    raise ValueError(f"Unknown AECV-Bench perturbation: {perturbation!r}")


# ---------------------------------------------------------------------------
# Deterministic scoring & aggregation
# ---------------------------------------------------------------------------


def _coerce_count(val: Any) -> int | None:
    """Parse a single integer count strictly (rejecting booleans and non-integers)."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if s.lstrip("-").isdigit():
            return int(s)
    return None


def parse_plan_elements(raw_obj: Mapping[str, Any] | None) -> dict[str, int] | None:
    """Extract all 5 integer counts from a parsed JSON object, or `None` if invalid."""
    if not isinstance(raw_obj, Mapping):
        return None
    # Case-insensitive key lookup while preferring exact upstream capitalization.
    lower_map = {str(k).strip().lower(): v for k, v in raw_obj.items()}
    parsed: dict[str, int] = {}
    for field in FIELDS:
        val = raw_obj.get(field) if field in raw_obj else lower_map.get(field.lower())
        coerced = _coerce_count(val)
        if coerced is None:
            return None
        parsed[field] = coerced
    return parsed


def score_aecv_response(
    ground_truth: Mapping[str, int],
    raw_text: str | None,
    *,
    finish_reason: str | None = None,
    reasoning_content: str | None = None,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Score a single AECV-Bench UC1 completion across all 5 native fields."""
    norm = normalize_completion(
        raw_text,
        finish_reason=finish_reason,
        reasoning_content=reasoning_content,
        enable_thinking=enable_thinking,
    )
    obj = extract_json_object(norm.answer_text)
    pred = parse_plan_elements(obj)

    field_exact: dict[str, bool] = {}
    field_abs_err: dict[str, int | None] = {}
    field_zero_fp: dict[str, bool | None] = {}

    if pred is None:
        for f in FIELDS:
            field_exact[f] = False
            field_abs_err[f] = None
            field_zero_fp[f] = None
        plan_exact = False
        element_acc = 0.0
    else:
        for f in FIELDS:
            gt_v = int(ground_truth[f])
            pr_v = int(pred[f])
            field_exact[f] = pr_v == gt_v
            field_abs_err[f] = abs(pr_v - gt_v)
            field_zero_fp[f] = (pr_v > 0) if gt_v == 0 else None
        plan_exact = all(field_exact.values())
        element_acc = sum(1 for v in field_exact.values() if v) / len(FIELDS)

    element_acc_blanked = 0.0 if norm.blanked_truncated else element_acc
    plan_exact_blanked = False if norm.blanked_truncated else plan_exact

    return {
        "ground_truth": {f: int(ground_truth[f]) for f in FIELDS},
        "predicted": pred,
        "parsed": pred is not None,
        "field_exact": field_exact,
        "field_abs_err": field_abs_err,
        "field_zero_fp": field_zero_fp,
        "element_accuracy": float(element_acc),
        "element_accuracy_blanked": float(element_acc_blanked),
        "plan_exact_5of5": plan_exact,
        "plan_exact_5of5_blanked": plan_exact_blanked,
        "had_reasoning": norm.had_reasoning,
        "reasoning_closed": norm.reasoning_closed,
        "blanked_truncated": norm.blanked_truncated,
        "reasoning_status": norm.status,
    }


def aggregate_aecv_results(
    records: Sequence[Mapping[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Compute all native & strengthened AECV-Bench UC1 metrics across `k` repeats."""
    if not records:
        raise ValueError("Cannot aggregate empty AECV-Bench records")

    # Per-plan clustering for bootstrap CIs and repeat stability.
    plan_elem_acc: dict[str, list[float]] = {}
    plan_elem_acc_blanked: dict[str, list[float]] = {}
    plan_exact_passes: dict[str, list[int]] = {}
    element_passes: dict[tuple[str, str], list[int]] = {}

    field_exact_hits: dict[str, int] = {f: 0 for f in FIELDS}
    field_total: dict[str, int] = {f: 0 for f in FIELDS}
    field_ae_sum: dict[str, float] = {f: 0.0 for f in FIELDS}
    field_ae_cnt: dict[str, int] = {f: 0 for f in FIELDS}

    zero_fp_hits: dict[str, int] = {f: 0 for f in FIELDS}
    zero_fp_total: dict[str, int] = {f: 0 for f in FIELDS}

    # Upstream visualizer.py native MAPE (explicitly skips y == 0 and y_hat != 0)
    mape_sum: dict[str, float] = {f: 0.0 for f in FIELDS}
    mape_cnt: dict[str, int] = {f: 0 for f in FIELDS}
    mape_skipped_zero_fp: dict[str, int] = {f: 0 for f in FIELDS}

    parse_failures = 0
    blanked_count = 0

    for rec in records:
        pid = str(rec["plan_id"])
        plan_elem_acc.setdefault(pid, []).append(float(rec["element_accuracy"]))
        plan_elem_acc_blanked.setdefault(pid, []).append(
            float(rec.get("element_accuracy_blanked", rec["element_accuracy"]))
        )
        plan_exact_passes.setdefault(pid, []).append(1 if rec["plan_exact_5of5"] else 0)
        if not rec["parsed"]:
            parse_failures += 1
        if rec.get("blanked_truncated"):
            blanked_count += 1

        gt = rec["ground_truth"]
        pred = rec.get("predicted")
        f_exact = rec["field_exact"]

        for f in FIELDS:
            field_total[f] += 1
            hit = bool(f_exact[f])
            if hit:
                field_exact_hits[f] += 1
            element_passes.setdefault((pid, f), []).append(1 if hit else 0)

            gt_v = int(gt[f])
            if pred is not None:
                pr_v = int(pred[f])
                field_ae_sum[f] += abs(pr_v - gt_v)
                field_ae_cnt[f] += 1

                if gt_v == 0:
                    zero_fp_total[f] += 1
                    if pr_v > 0:
                        zero_fp_hits[f] += 1
                        mape_skipped_zero_fp[f] += 1
                    elif pr_v == 0:
                        mape_sum[f] += 0.0
                        mape_cnt[f] += 1
                    else:
                        mape_skipped_zero_fp[f] += 1
                else:
                    mape_sum[f] += abs(pr_v - gt_v) / abs(gt_v)
                    mape_cnt[f] += 1

    per_field_accuracy = {
        f: float(field_exact_hits[f] / field_total[f]) for f in FIELDS
    }
    mean_accuracy = float(sum(per_field_accuracy.values()) / len(FIELDS))

    # Plan-clustered bootstrap CI for headline 5-field mean accuracy.
    plan_ids_sorted = sorted(plan_elem_acc.keys())
    plan_cluster_scores = [float(np.mean(plan_elem_acc[pid])) for pid in plan_ids_sorted]
    plan_cluster_blanked = [float(np.mean(plan_elem_acc_blanked[pid])) for pid in plan_ids_sorted]
    boot_mean, boot_lo, boot_hi, boot_se = paired_stratified_cluster_bootstrap(
        {"all_plans": plan_cluster_scores}, n_resamples=n_resamples, seed=seed
    )
    boot_b_mean, boot_b_lo, boot_b_hi, boot_b_se = paired_stratified_cluster_bootstrap(
        {"all_plans": plan_cluster_blanked}, n_resamples=n_resamples, seed=seed
    )

    plan_repeat_metrics = compute_repeat_metrics(
        [plan_exact_passes[pid] for pid in plan_ids_sorted]
    )
    element_repeat_metrics = compute_repeat_metrics(
        [element_passes[k] for k in sorted(element_passes.keys())]
    )

    mae_by_field = {
        f: (float(field_ae_sum[f] / field_ae_cnt[f]) if field_ae_cnt[f] > 0 else None)
        for f in FIELDS
    }
    total_ae_cnt = sum(field_ae_cnt.values())
    mae_overall = (
        float(sum(field_ae_sum.values()) / total_ae_cnt) if total_ae_cnt > 0 else None
    )

    # Zero-Target False-Positive Rate (y == 0 and y_hat > 0) with exact 95% Wilson CI.
    total_zero_fp = sum(zero_fp_hits.values())
    total_zero_n = sum(zero_fp_total.values())
    zfpr_rate, zfpr_lo, zfpr_hi = wilson_ci(total_zero_fp, total_zero_n)
    zero_target_fpr_by_field = {}
    for f in FIELDS:
        r_f, lo_f, hi_f = wilson_ci(zero_fp_hits[f], zero_fp_total[f])
        zero_target_fpr_by_field[f] = {
            "fp_count": zero_fp_hits[f],
            "zero_target_count": zero_fp_total[f],
            "rate": r_f,
            "wilson_ci95": [lo_f, hi_f],
        }

    # Labeled native MAPE (explicitly noting upstream skips y == 0 and y_hat != 0).
    native_mape_by_field = {
        f: (float(mape_sum[f] / mape_cnt[f]) if mape_cnt[f] > 0 else None)
        for f in FIELDS
    }
    valid_field_mapes = [v for v in native_mape_by_field.values() if v is not None]
    mean_native_mape = (
        float(sum(valid_field_mapes) / len(valid_field_mapes)) if valid_field_mapes else None
    )

    return {
        "n_plans": len(plan_ids_sorted),
        "n_attempts": len(records),
        "mean_accuracy": mean_accuracy,
        "mean_accuracy_ci95": [boot_lo, boot_hi],
        "mean_accuracy_se": boot_se,
        "mean_accuracy_blanked": boot_b_mean,
        "mean_accuracy_blanked_ci95": [boot_b_lo, boot_b_hi],
        "per_field_accuracy": per_field_accuracy,
        "plan_exact_5of5": plan_repeat_metrics["pass_at_1"],
        "element_pass_at_1": element_repeat_metrics["pass_at_1"],
        "element_pass_at_k": element_repeat_metrics["pass_at_k"],
        "element_pass_pow_k": element_repeat_metrics["pass_pow_k"],
        "element_repeat_metrics": element_repeat_metrics,
        "plan_pass_at_k": plan_repeat_metrics["pass_at_k"],
        "plan_pass_pow_k": plan_repeat_metrics["pass_pow_k"],
        "plan_repeat_metrics": plan_repeat_metrics,
        "mae_overall": mae_overall,
        "mae_by_field": mae_by_field,
        "zero_target_fpr": {
            "fp_count": total_zero_fp,
            "zero_target_count": total_zero_n,
            "rate": zfpr_rate,
            "wilson_ci95": [zfpr_lo, zfpr_hi],
            "by_field": zero_target_fpr_by_field,
        },
        "native_mape_skipping_zero_fp": {
            "note": "Matches upstream visualizer.py: skips entries where ground_truth == 0 and pred != 0",
            "mean_mape": mean_native_mape,
            "by_field": native_mape_by_field,
            "skipped_zero_fp_by_field": dict(mape_skipped_zero_fp),
            "skipped_zero_fp_total": sum(mape_skipped_zero_fp.values()),
        },
        "parse_failure_count": parse_failures,
        "parse_failure_rate": float(parse_failures / len(records)),
        "blanked_truncated_count": blanked_count,
        "blanked_truncated_rate": float(blanked_count / len(records)),
        "cluster_bootstrap_mean_check": boot_mean,
    }


def compute_aecv_robustness_metrics(
    orig_records: Sequence[Mapping[str, Any]],
    perturbed_records: Sequence[Mapping[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Compute Orientation & Contrast Robustness metrics (Count Flip Rate & Drop).

    Explicitly framed as `orientation_and_ocr_robustness` (METHODOLOGY.md §4).
    """
    orig_by_plan = {str(r["plan_id"]): r for r in orig_records}
    matched_orig: list[float] = []
    matched_pert: list[float] = []
    matched_strata: list[str] = []

    elem_flips = 0
    elem_total = 0
    plan_flips = 0
    by_pert: dict[str, dict[str, Any]] = {}

    for pr in perturbed_records:
        pid = str(pr["plan_id"])
        ptype = str(pr["perturbation"])
        if pid not in orig_by_plan:
            continue
        or_rec = orig_by_plan[pid]
        s_orig = float(or_rec["element_accuracy"])
        s_pert = float(pr["element_accuracy"])
        matched_orig.append(s_orig)
        matched_pert.append(s_pert)
        matched_strata.append(ptype)

        pred_orig = or_rec.get("predicted")
        pred_pert = pr.get("predicted")
        any_flip = False
        cur_elem_flips = 0
        for f in FIELDS:
            v_o = pred_orig.get(f) if isinstance(pred_orig, Mapping) else None
            v_p = pred_pert.get(f) if isinstance(pred_pert, Mapping) else None
            elem_total += 1
            if v_o != v_p:
                elem_flips += 1
                cur_elem_flips += 1
                any_flip = True
        if any_flip:
            plan_flips += 1

        bucket = by_pert.setdefault(
            ptype,
            {"orig_scores": [], "pert_scores": [], "elem_flips": 0, "elem_total": 0, "plan_flips": 0},
        )
        bucket["orig_scores"].append(s_orig)
        bucket["pert_scores"].append(s_pert)
        bucket["elem_flips"] += cur_elem_flips
        bucket["elem_total"] += len(FIELDS)
        if any_flip:
            bucket["plan_flips"] += 1

    n = len(matched_orig)
    if n == 0:
        raise ValueError("No matched original/perturbed AECV-Bench pairs to score")

    diff, ci_lo, ci_hi, ratio, r_lo, r_hi = paired_bootstrap_diff(
        matched_orig, matched_pert, matched_strata, n_resamples=n_resamples, seed=seed
    )

    per_pert_summary: dict[str, Any] = {}
    for ptype, b in sorted(by_pert.items()):
        ao = float(np.mean(b["orig_scores"]))
        ap = float(np.mean(b["pert_scores"]))
        n_p = len(b["orig_scores"])
        per_pert_summary[ptype] = {
            "n_plans": n_p,
            "acc_orig": ao,
            "acc_perturbed": ap,
            "robustness_drop": ao - ap,
            "element_count_flip_rate": float(b["elem_flips"] / b["elem_total"]),
            "plan_count_flip_rate": float(b["plan_flips"] / n_p),
        }

    return {
        "framing": "orientation_and_ocr_robustness",
        "note": (
            "Door/Window/Space/Bedroom/Toilet counts are geometrically invariant under "
            "rotation and contrast inversion; drops reflect combined orientation and rotated-label OCR robustness."
        ),
        "n_plans": n,
        "acc_orig": float(np.mean(matched_orig)),
        "acc_perturbed": float(np.mean(matched_pert)),
        "robustness_drop": diff,
        "robustness_drop_ci95": [ci_lo, ci_hi],
        "accuracy_ratio": ratio,
        "accuracy_ratio_ci95": [r_lo, r_hi],
        "element_count_flip_rate": float(elem_flips / elem_total),
        "plan_count_flip_rate": float(plan_flips / n),
        "by_perturbation": per_pert_summary,
    }


# ---------------------------------------------------------------------------
# Async runner & CLI
# ---------------------------------------------------------------------------


def select_stratified_aecv_plans(
    plans: Sequence[AECVPlan],
    max_plans: int | None,
    *,
    seed: str = MANIFEST_SEED,
) -> list[AECVPlan]:
    """Deterministically select a complexity-stratified subset of AECV-Bench plans."""
    ordered = sorted(plans, key=lambda p: p.plan_id)
    if max_plans is None or max_plans <= 0 or max_plans >= len(ordered):
        return ordered
    # Stratify into 3 complexity tertiles by total ground-truth element count so
    # small, medium, and complex floorplans are represented identically for every model.
    ranked = sorted(
        ordered,
        key=lambda p: (sum(p.ground_truth.values()), p.plan_id),
    )
    n_strata = 3
    buckets: list[list[AECVPlan]] = [[] for _ in range(n_strata)]
    for idx, plan in enumerate(ranked):
        s_idx = min(n_strata - 1, (idx * n_strata) // len(ranked))
        buckets[s_idx].append(plan)

    base_q, rem = divmod(max_plans, n_strata)
    selected: list[AECVPlan] = []
    for s_idx, bucket in enumerate(buckets):
        take = min(len(bucket), base_q + (1 if s_idx < rem else 0))
        rng = np.random.default_rng(stable_int_seed(seed, f"aecv_stratum_{s_idx}"))
        chosen_idx = sorted(int(i) for i in rng.choice(len(bucket), size=take, replace=False))
        selected.extend(bucket[i] for i in chosen_idx)
    selected.sort(key=lambda p: p.plan_id)
    return selected


async def run_aecv_bench(
    *,
    base_url: str,
    model: str,
    data_dir: Path | str,
    out_dir: Path | str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
    max_tokens: int | None = None,
    max_image_side: int | None = None,
    max_plans: int | None = None,
    use_structured_output: bool = True,
    concurrency: int = 8,
    enable_thinking: bool | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    extra_body: Mapping[str, Any] | None = None,
    sampling_config: Mapping[str, Any] | None = None,
    recipe: str | Path | None = None,
    run_robustness: bool = False,
    run_id: str = "aecv-bench-uc1-v1",
    deployment_meta: dict[str, Any] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Run AECV-Bench UC1 (real floorplans x k=3 + optional orientation/contrast robustness probes)."""
    resolved_sampling = resolve_sampling_config(
        recipe=recipe,
        sampling_json=sampling_config,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        chat_template_kwargs=chat_template_kwargs,
        extra_body=extra_body,
        default_temperature=0.6,
        default_max_tokens=4096,
    )
    eff_enable_thinking = bool(resolved_sampling["enable_thinking"])

    all_plans = load_aecv_dataset(data_dir)
    plans = select_stratified_aecv_plans(all_plans, max_plans, seed=MANIFEST_SEED)
    prompt_text, response_format = build_aecv_prompt(
        use_structured_output=use_structured_output
    )

    writer = RunArtifactWriter(out_dir)
    deployment = {
        "model": model,
        "base_url": base_url,
        "max_image_side": max_image_side,
        "native_bytes_mode": max_image_side is None,
        "use_structured_output": use_structured_output,
        "enable_thinking": eff_enable_thinking,
        "sampling": resolved_sampling,
        **(deployment_meta or {}),
    }
    measurement = {
        "benchmark": "aecv_bench_uc1",
        "n_plans": len(plans),
        "eligible_population": len(all_plans),
        "max_plans": max_plans,
        "seeds": list(seeds),
        "temperature": resolved_sampling["temperature"],
        "top_p": resolved_sampling["top_p"],
        "top_k": resolved_sampling["top_k"],
        "presence_penalty": resolved_sampling["presence_penalty"],
        "repetition_penalty": resolved_sampling["repetition_penalty"],
        "max_tokens": resolved_sampling["max_tokens"],
        "enable_thinking": eff_enable_thinking,
        "chat_template_kwargs": resolved_sampling["chat_template_kwargs"],
        "extra_body": resolved_sampling["extra_body"],
        "run_robustness": run_robustness,
        "native_over_2048_count": sum(1 for p in plans if max(p.width, p.height) > 2048),
        "native_over_3000_count": sum(1 for p in plans if max(p.width, p.height) > 3000),
        "webp_as_jpg_count": sum(
            1 for p in plans if p.mime == "image/webp" and p.file_ext in (".jpg", ".jpeg")
        ),
        "run_id": run_id,
    }
    writer.write_deployment(deployment)
    writer.write_measurement(measurement)

    completed = writer.load_completed_keys(
        lambda r: (str(r.get("track", "core")), str(r["plan_id"]), int(r["repeat_idx"]))
    )

    work_sem = asyncio.Semaphore(max(1, concurrency))

    def _encode_aecv_plan(
        plan: AECVPlan,
        perturbation: str | None,
    ) -> tuple[str, dict[str, Any]]:
        if perturbation is None:
            return image_to_data_uri(plan.image_path, max_long_side=max_image_side)
        with Image.open(plan.image_path) as im:
            pert_im = perturb_aecv_image(im, perturbation)
        return image_to_data_uri(pert_im, max_long_side=max_image_side, output_format="PNG")

    async def _eval_plan(
        client: VLLMClient,
        plan: AECVPlan,
        track: str,
        repeat_idx: int,
        seed_val: int,
        perturbation: str | None = None,
    ) -> dict[str, Any]:
        key = (track, plan.plan_id, repeat_idx)
        if key in completed:
            return completed[key]

        async with work_sem:
            data_uri, img_meta = await asyncio.to_thread(_encode_aecv_plan, plan, perturbation)
            messages = build_multimodal_messages(prompt_text, [data_uri])
            salt = make_cache_salt(run_id, f"aecv:{track}", plan.plan_id, repeat_idx, seed_val)
            res = await client.chat_completion(
                messages,
                seed=seed_val,
                cache_salt=salt,
                response_format=response_format,
            )
        scored = score_aecv_response(
            plan.ground_truth,
            res.text,
            finish_reason=res.finish_reason,
            reasoning_content=res.reasoning_content,
            enable_thinking=eff_enable_thinking,
        )
        record: dict[str, Any] = {
            "track": track,
            "plan_id": plan.plan_id,
            "perturbation": perturbation,
            "repeat_idx": repeat_idx,
            "seed": seed_val,
            "cache_salt": salt,
            "image_meta": img_meta,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.total_tokens,
            "latency_s": res.latency_s,
            "finish_reason": res.finish_reason,
            "error": res.error,
            "is_transport_error": res.is_transport_error,
            "http_status": res.http_status,
            "raw_response": res.text,
            **scored,
        }
        await writer.append_item(record)
        if not res.is_transport_error:
            completed[key] = record
        return record

    async with VLLMClient(
        base_url=base_url,
        model=model,
        max_concurrency=concurrency,
        default_sampling=resolved_sampling,
        transport=transport,
    ) as client:
        core_records = await asyncio.gather(
            *[
                _eval_plan(client, plan, "core", r_idx, int(s))
                for r_idx, s in enumerate(seeds)
                for plan in plans
            ]
        )
        assert_acceptable_transport_error_rate(core_records, benchmark="aecv_bench")

        robustness_summary: dict[str, Any] | None = None
        pert_records: list[dict[str, Any]] = []
        if run_robustness:
            seed0 = int(seeds[0])
            core_r0 = [r for r in core_records if int(r["repeat_idx"]) == 0]
            probes = build_aecv_robustness_probes(plans, seed=MANIFEST_SEED)
            pert_records = await asyncio.gather(
                *[
                    _eval_plan(
                        client,
                        p["plan"],
                        f"probe_{p['perturbation']}",
                        0,
                        seed0,
                        perturbation=p["perturbation"],
                    )
                    for p in probes
                ]
            )
            assert_acceptable_transport_error_rate(pert_records, benchmark="aecv_bench:robustness")
            robustness_summary = compute_aecv_robustness_metrics(core_r0, pert_records)

    assert_acceptable_transport_error_rate(
        [*core_records, *pert_records], benchmark="aecv_bench"
    )
    summary = aggregate_aecv_results(core_records)
    if robustness_summary is not None:
        summary["robustness"] = robustness_summary
    writer.write_summary(summary)
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run AECV-Bench UC1 Core 2 evaluation.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--max-image-side", type=int, default=1536)
    ap.add_argument("--max-plans", type=int, default=None)
    ap.add_argument("--no-structured-output", action="store_true")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--run-robustness", action="store_true")
    add_sampling_cli_args(ap)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    resolved_sampling = resolve_sampling_from_cli_args(
        args, default_temperature=0.6, default_max_tokens=4096
    )
    try:
        summary = asyncio.run(
            run_aecv_bench(
                base_url=args.base_url,
                model=args.model,
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                seeds=args.seeds,
                sampling_config=resolved_sampling,
                max_image_side=args.max_image_side,
                max_plans=args.max_plans,
                use_structured_output=not args.no_structured_output,
                concurrency=args.concurrency,
                run_robustness=args.run_robustness,
            )
        )
    except InfrastructureError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(
        json.dumps(
            {
                "mean_accuracy": summary["mean_accuracy"],
                "plan_exact_5of5": summary["plan_exact_5of5"],
                "mae_overall": summary["mae_overall"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
