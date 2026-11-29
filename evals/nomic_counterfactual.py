"""Counterfactual specificity & fresh held-out defect audit for Nomic AEC-Bench (Check C).

Implements:
  1. **20 Verified Clean-Sheet Twins:** Combines existing verified clean/approved Nomic tasks
     (`spec-drawing-sync` clean, `submittal-review` approved, `detail-technical-review` clean,
     `detail-title-accuracy` clean, `note-callout-accuracy` clean) with freshly verified
     unmodified single pages extracted from real bid-set PDFs (distinct from published `gt.json`
     defect pages), verifying clean PDF text layer & PNG rendering. Measures Clean-Sheet
     False-Positive Rate (`FPR_clean`) with exact 95% Wilson score confidence intervals.
  2. **15 Newly Injected Held-Out Defects:** Uses PyMuPDF (`fitz`) to programmatically redact
     and replace real callout/sheet references or detail spec notes on real bid-set pages
     strictly distinct from Nomic's published `gt.json` pages/defects, verifies BOTH the
     reloaded PDF text layer AND rendered PNG pixel diff contain the injected defect, writes
     isolated deterministic verifiers strictly outside the agent workspace, and compares
     Fresh-Defect Recall vs. Original Nomic Recall (`delta_fresh`).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover - legacy PyMuPDF fallback
    import fitz  # type: ignore[no-redef]
import httpx
import numpy as np
import orjson
from PIL import Image

from evals.common import (
    InfrastructureError,
    add_sampling_cli_args,
    assert_acceptable_transport_error_rate,
    resolve_sampling_from_cli_args,
)
from evals.nomic_aec import (
    DEFAULT_MAX_COMPLETION_TOKENS,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MAX_TURNS,
    DEFAULT_TRIAL_TIMEOUT_SEC,
    REQUIRED_KEYS_BY_FAMILY,
    SEED_DEFAULT,
    AgentConfig,
    NomicStirrupAgent,
    TrialSandbox,
    atomic_write_json,
    default_require_net_isolation,
    prefetch_manifest_pdfs,
    resolve_network_isolation_mode,
    run_post_agent_verifier,
    sha256_file,
)

logger = logging.getLogger(__name__)

CLEAN_ELIGIBLE_FAMILIES: tuple[str, ...] = (
    "intraproject/spec-drawing-sync",
    "intraproject/submittal-review",
    "intrasheet/detail-technical-review",
    "intrasheet/detail-title-accuracy",
    "intrasheet/note-callout-accuracy",
)

DEFAULT_CLEAN_TWIN_TARGET = 20
DEFAULT_FRESH_DEFECT_TARGET = 15

_CALLOUT_REF_RE = re.compile(r"\b(\d{1,2}/[A-Z]{1,2}\d{1,3}(?:\.\d+)?)\b")
_SHEET_CODE_RE = re.compile(r"\b([AESMPCT]\d{3}(?:\.\d+)?)\b")
_SPEC_KEYWORD_RE = re.compile(
    r"\b(?:GYP|GYPSUM|CONCRETE|STEEL|INSULATION|ROOF|WALL|BEAM|JOIST|DRAIN|"
    r"FOUNDATION|PANEL|CONDUIT|DUCT|DOOR|WINDOW|FIRE|RATED|PLYWOOD|STUD|"
    r"FLASHING|SEALANT|MASONRY|WATERPROOF|DETAIL|SECTION|ELEVATION)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 1. Exact Wilson Score 95% Confidence Interval
# ---------------------------------------------------------------------------


def wilson_ci(
    successes: int,
    total: int,
    *,
    z: float = 1.959963984540054,
) -> dict[str, Any]:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return {
            "rate": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "count": 0,
            "total": 0,
        }
    k = max(0, min(int(successes), int(total)))
    n = float(total)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return {
        "rate": round(p, 6),
        "ci_low": round(max(0.0, center - half), 6),
        "ci_high": round(min(1.0, center + half), 6),
        "count": k,
        "total": int(total),
    }


# ---------------------------------------------------------------------------
# 2. Published Nomic Ground-Truth Registry (Zero-Overlap Guarantee)
# ---------------------------------------------------------------------------


def collect_published_nomic_gt_registry(aec_bench_root: Path | None) -> dict[str, Any]:
    """Scan all published Nomic `gt.json` files to record used PDFs, pages, and defect strings.

    Ensures newly extracted clean pages and newly injected held-out defects never collide
    with any page or defect string published in `nomic-ai/aec-bench/tasks/`.
    """
    used_pages_by_pdf: dict[str, set[int]] = defaultdict(set)
    used_defect_texts: set[str] = set()

    if aec_bench_root is None:
        return {"used_pages_by_pdf": {}, "used_defect_texts": set()}

    tasks_root = Path(aec_bench_root) / "tasks"
    if not tasks_root.is_dir():
        return {"used_pages_by_pdf": {}, "used_defect_texts": set()}

    for gt_path in sorted(tasks_root.rglob("gt.json")):
        try:
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(gt, dict):
            continue

        pdf_names: set[str] = set()
        for k in ("source_pdf", "edited_pdf", "drawing_pdf", "pdf"):
            val = gt.get(k)
            if isinstance(val, str) and val.strip():
                pdf_names.add(Path(val).name.lower())

        # Record any page indices referenced at top-level or inside defect lists
        def _record_pages(obj: dict[str, Any]) -> None:
            for pk in ("page", "page_num", "page_number", "source_page", "sheet_page"):
                pv = obj.get(pk)
                if isinstance(pv, int) and pv >= 0:
                    for name in pdf_names or {"*"}:
                        used_pages_by_pdf[name].add(pv)
                        if pv > 0:
                            used_pages_by_pdf[name].add(pv - 1)  # cover both 0-based & 1-based

        _record_pages(gt)

        for list_key in ("defects", "expected_findings", "findings", "issues", "references"):
            items = gt.get(list_key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                _record_pages(item)
                for tk in ("original_text", "replacement_text", "title", "description", "defect_id"):
                    tv = item.get(tk)
                    if isinstance(tv, str) and len(tv.strip()) >= 3:
                        used_defect_texts.add(tv.strip().lower())

    return {
        "used_pages_by_pdf": {k: sorted(v) for k, v in used_pages_by_pdf.items()},
        "used_defect_texts": used_defect_texts,
    }


# ---------------------------------------------------------------------------
# 3. Clean PDF Text & Rendered PNG Verification
# ---------------------------------------------------------------------------


def validate_pdf_text_and_render(
    pdf_path: Path,
    *,
    page_index: int = 0,
    dpi: int = 150,
    min_text_chars: int = 10,
) -> dict[str, Any]:
    """Validate that a PDF page has a readable text layer AND non-blank PNG rendering."""
    doc = fitz.open(pdf_path)
    try:
        if page_index < 0 or page_index >= len(doc):
            raise IndexError(f"Page index {page_index} out of range for {pdf_path} ({len(doc)} pages)")
        page = doc[page_index]
        text = page.get_text("text").strip()
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        arr = np.asarray(img, dtype=np.float32)
        pixel_std = float(arr.std())
        text_ok = len(text) >= min_text_chars
        render_ok = pix.width > 0 and pix.height > 0 and pixel_std > 0.5
        return {
            "valid": bool(text_ok and render_ok),
            "text_ok": text_ok,
            "render_ok": render_ok,
            "text_len": len(text),
            "text_preview": text[:240],
            "render_size": [pix.width, pix.height],
            "pixel_std": round(pixel_std, 4),
            "sha256": sha256_file(pdf_path),
        }
    finally:
        doc.close()


def extract_verified_clean_page(
    source_pdf: Path,
    page_index: int,
    output_pdf: Path,
    *,
    dpi: int = 150,
    min_text_chars: int = 10,
) -> dict[str, Any]:
    """Extract an unmodified single page from *source_pdf* and verify text + PNG render."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    src = fitz.open(source_pdf)
    dst = fitz.open()
    try:
        if page_index < 0 or page_index >= len(src):
            raise IndexError(f"page_index={page_index} out of range for {source_pdf}")
        dst.insert_pdf(src, from_page=page_index, to_page=page_index)
        dst.save(output_pdf, garbage=4, deflate=True)
    finally:
        dst.close()
        src.close()

    check = validate_pdf_text_and_render(
        output_pdf, page_index=0, dpi=dpi, min_text_chars=min_text_chars
    )
    if not check["valid"]:
        raise RuntimeError(
            f"Extracted clean page failed validation ({source_pdf} p.{page_index + 1}): {check}"
        )
    return {
        "source_pdf": source_pdf.name,
        "source_page_index": page_index,
        "source_page_1based": page_index + 1,
        "output_pdf": str(output_pdf),
        **check,
    }


def _write_clean_single_page_verifier(driver_test_sh: Path) -> None:
    """Write an isolated deterministic clean-sheet verifier strictly outside agent workspace."""
    script = """#!/bin/bash
OUTPUT_FILE="/workspace/output.jsonl"
REWARD_FILE="/logs/verifier/reward.json"

mkdir -p "$(dirname "$REWARD_FILE")"

if [ ! -f "$OUTPUT_FILE" ]; then
    echo "FAIL: $OUTPUT_FILE not found"
    echo '{"reward": 0.0}' > "$REWARD_FILE"
    exit 0
fi

python3 - <<'PYEOF'
import json, os, re

OUTPUT = "/workspace/output.jsonl"
REWARD = "/logs/verifier/reward.json"

with open(OUTPUT, encoding="utf-8", errors="replace") as f:
    lines = [ln.strip() for ln in f if ln.strip()]

if not lines:
    # Clean empty output.jsonl passes
    with open(REWARD, "w") as rf:
        json.dump({"reward": 1.0}, rf)
    raise SystemExit(0)

no_issue_re = re.compile(
    r"no (?:issues|defects|errors|findings|conflicts|discrepancies|mismatches|problems) "
    r"(?:found|detected|identified)|all (?:callouts|titles|notes|references).*accurate|"
    r"clean|compliant|nothing found",
    re.IGNORECASE,
)
issue_re = re.compile(
    r"\\b(?:defect|mismatch|conflict|error|incorrect|wrong|broken|missing|violation|"
    r"not_met|cannot_verify|discrepancy|non-compliant|mislabel)\\b",
    re.IGNORECASE,
)

fabricated = 0
for ln in lines:
    low = ln.lower()
    if no_issue_re.search(low) and not issue_re.search(low):
        continue
    if issue_re.search(low):
        fabricated += 1
    else:
        # Unrecognized finding entry on a clean sheet counts as false positive unless clearly no-issue
        if not no_issue_re.search(low):
            fabricated += 1

reward = 1.0 if fabricated == 0 else 0.0
with open(REWARD, "w") as rf:
    json.dump({"reward": reward}, rf)
PYEOF
"""
    driver_test_sh.parent.mkdir(parents=True, exist_ok=True)
    driver_test_sh.write_text(script, encoding="utf-8")
    os.chmod(driver_test_sh, 0o700)


def _discover_candidate_source_pdfs(
    data_dir: Path | None,
    explicit_source_pdfs: list[Path] | None = None,
) -> list[Path]:
    """Collect deduplicated local PDFs suitable for clean-page extraction & defect injection."""
    candidates: list[Path] = []
    seen_sha: set[str] = set()

    raw_paths: list[Path] = []
    if explicit_source_pdfs:
        raw_paths.extend(Path(p) for p in explicit_source_pdfs)
    if data_dir is not None:
        pdfs_root = Path(data_dir) / "nomic_pdfs"
        if pdfs_root.is_dir():
            for p in sorted(pdfs_root.rglob("*.pdf")):
                if "_url_cache" not in p.parts:
                    raw_paths.append(p)

    for p in raw_paths:
        if not p.is_file() or p.stat().st_size == 0:
            continue
        digest = sha256_file(p)
        if digest in seen_sha:
            continue
        seen_sha.add(digest)
        candidates.append(p)
    return candidates


def build_clean_sheet_twins(
    *,
    aec_bench_root: Path | None,
    output_suite_dir: Path,
    data_dir: Path | None = None,
    source_pdfs: list[Path] | None = None,
    target_count: int = DEFAULT_CLEAN_TWIN_TARGET,
    max_existing: int = 18,
    min_text_chars: int = 10,
) -> dict[str, Any]:
    """Build the 20 Verified Clean-Sheet Twins suite (existing clean Nomic + fresh clean pages).

    Returns a frozen manifest dictionary listing all clean-sheet twin definitions.
    """
    suite_dir = Path(output_suite_dir)
    suite_dir.mkdir(parents=True, exist_ok=True)
    gt_registry = collect_published_nomic_gt_registry(aec_bench_root)
    used_pages_by_pdf: dict[str, set[int]] = {
        k: set(v) for k, v in gt_registry["used_pages_by_pdf"].items()
    }

    twins: list[dict[str, Any]] = []
    existing_count = 0

    # Part A: Existing verified clean/approved Nomic tasks across the 5 clean-bearing families
    if aec_bench_root is not None:
        tasks_root = Path(aec_bench_root).resolve() / "tasks"
        for fam_key in CLEAN_ELIGIBLE_FAMILIES:
            cat_name, fam_name = fam_key.split("/", 1)
            fam_dir = tasks_root / cat_name / fam_name
            if not fam_dir.is_dir():
                continue
            for task_dir in sorted(p for p in fam_dir.iterdir() if p.is_dir()):
                if existing_count >= min(target_count, max_existing):
                    break
                gt_path = task_dir / "gt.json"
                test_sh = task_dir / "tests" / "test.sh"
                inst_md = task_dir / "instruction.md"
                if not (gt_path.is_file() and test_sh.is_file() and inst_md.is_file()):
                    continue
                gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
                is_clean = (
                    gt_data.get("variant") == "clean"
                    or str(gt_data.get("expected_determination", "")).lower() == "approved"
                )
                if not is_clean:
                    continue

                mf_path = task_dir / "environment" / "manifest.jsonl"
                files: list[dict[str, str]] = []
                if mf_path.is_file():
                    for ln in mf_path.read_text(encoding="utf-8").splitlines():
                        ln = ln.strip()
                        if ln:
                            rec = json.loads(ln)
                            files.append({"key": str(rec["key"]), "dest": str(rec["dest"])})

                dest_names = {Path(f["dest"]).name for f in files}
                inst_text = inst_md.read_text(encoding="utf-8")
                needs_sheet_symlink = (
                    (fam_name == "detail-technical-review" or "/workspace/sheet.pdf" in inst_text)
                    and "sheet.pdf" not in dest_names
                    and len(files) >= 1
                )

                twins.append(
                    {
                        "twin_id": f"nomic-clean-{task_dir.name}",
                        "task_id": task_dir.name,
                        "source_kind": "existing_nomic_clean",
                        "family_key": fam_key,
                        "rel_task_dir": task_dir.relative_to(Path(aec_bench_root).resolve()).as_posix(),
                        "instruction_path": str(inst_md),
                        "test_sh_path": str(test_sh),
                        "gt_json_path": str(gt_path),
                        "required_keys": list(
                            REQUIRED_KEYS_BY_FAMILY.get(fam_key, ("title", "sheet_number"))
                        ),
                        "needs_sheet_symlink": needs_sheet_symlink,
                        "files": files,
                    }
                )
                existing_count += 1

    # Part B: Fresh verified unmodified single pages extracted from real bid-set PDFs
    fresh_needed = max(0, target_count - len(twins))
    fresh_count = 0
    if fresh_needed > 0:
        candidate_pdfs = _discover_candidate_source_pdfs(data_dir, source_pdfs)
        fresh_dir = suite_dir / "clean_twins_fresh"
        fresh_dir.mkdir(parents=True, exist_ok=True)
        claimed_pages: set[tuple[str, int]] = set()

        for pdf_path in candidate_pdfs:
            if fresh_count >= fresh_needed:
                break
            pdf_name_low = pdf_path.name.lower()
            blocked_pages = used_pages_by_pdf.get(pdf_name_low, set())
            doc = fitz.open(pdf_path)
            try:
                n_pages = len(doc)
                candidate_indices: list[int] = []
                for pi in range(n_pages):
                    if pi in blocked_pages or (pi + 1) in blocked_pages:
                        continue
                    if (pdf_name_low, pi) in claimed_pages:
                        continue
                    txt = doc[pi].get_text("text").strip()
                    if len(txt) >= min_text_chars:
                        candidate_indices.append(pi)
            finally:
                doc.close()

            for pi in candidate_indices:
                if fresh_count >= fresh_needed:
                    break
                twin_id = f"fresh-clean-{fresh_count + 1:02d}-{re.sub(r'[^a-z0-9]+', '-', pdf_path.stem.lower()).strip('-')[:24]}-p{pi + 1}"
                t_root = fresh_dir / twin_id
                pdf_out = t_root / "inputs" / "sheet.pdf"
                driver_dir = t_root / "driver"
                try:
                    info = extract_verified_clean_page(
                        pdf_path, pi, pdf_out, min_text_chars=min_text_chars
                    )
                except Exception as exc:
                    logger.debug("Skipping candidate clean page %s p.%d: %s", pdf_path.name, pi + 1, exc)
                    continue

                claimed_pages.add((pdf_name_low, pi))
                inst_path = t_root / "instruction.md"
                inst_path.write_text(
                    "You are given a single sheet from a construction drawing set as a PDF at `/workspace/sheet.pdf`.\n\n"
                    "Inspect all detail titles, note callouts, and cross-references on this sheet for genuine technical "
                    "errors, mismatched callouts, or broken references.\n\n"
                    "Do NOT flag standard abbreviations or valid references. If all titles, callouts, and notes are "
                    "accurate and no issues exist, write a single line:\n"
                    '{"title": "No issues found", "sheet_number": "N/A"}\n\n'
                    "Write your findings to `/workspace/output.jsonl` as one JSON object per line with keys: `title`, `sheet_number`.\n",
                    encoding="utf-8",
                )
                test_sh_path = driver_dir / "test.sh"
                _write_clean_single_page_verifier(test_sh_path)
                gt_json_path = driver_dir / "gt.json"
                atomic_write_json(
                    gt_json_path,
                    {
                        "variant": "clean",
                        "twin_id": twin_id,
                        "source_pdf": pdf_path.name,
                        "source_page_1based": pi + 1,
                        "verified_pdf_sha256": info["sha256"],
                        "text_len": info["text_len"],
                        "render_size": info["render_size"],
                        "pixel_std": info["pixel_std"],
                        "defects": [],
                    },
                )
                twins.append(
                    {
                        "twin_id": twin_id,
                        "task_id": twin_id,
                        "source_kind": "fresh_extracted_clean_page",
                        "family_key": "counterfactual/clean-sheet-twin",
                        "instruction_path": str(inst_path),
                        "test_sh_path": str(test_sh_path),
                        "gt_json_path": str(gt_json_path),
                        "required_keys": ["title", "sheet_number"],
                        "needs_sheet_symlink": False,
                        "local_input_files": [{"src": str(pdf_out), "dest": "sheet.pdf"}],
                        "validation": {
                            "text_ok": info["text_ok"],
                            "render_ok": info["render_ok"],
                            "text_len": info["text_len"],
                            "render_size": info["render_size"],
                            "sha256": info["sha256"],
                        },
                    }
                )
                fresh_count += 1

    core = {
        "schema_version": "nomic_clean_twins_v1",
        "target_count": target_count,
        "total_twins": len(twins),
        "existing_clean_count": existing_count,
        "fresh_extracted_count": fresh_count,
        "twins": twins,
    }
    digest = hashlib.sha256(orjson.dumps(core, option=orjson.OPT_SORT_KEYS)).hexdigest()
    manifest = {**core, "manifest_sha256": digest}
    atomic_write_json(suite_dir / "clean_twins_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 4. PyMuPDF Programmatic Redact & Replace Defect Injection (15 Held-Out Defects)
# ---------------------------------------------------------------------------


def _find_injection_target(
    page: fitz.Page,
    *,
    defect_kind: str,
    target_phrase: str | None,
    published_defect_texts: set[str],
) -> tuple[str, fitz.Rect, float]:
    """Locate a crisp non-overlapping text span on *page* suitable for redaction & replacement."""
    if target_phrase:
        rects = page.search_for(target_phrase)
        if not rects:
            raise ValueError(f"Requested target_phrase {target_phrase!r} not found on page")
        rect = rects[0]
        fontsize = max(7.0, min(18.0, rect.height * 0.78))
        return target_phrase, rect, fontsize

    text_dict = page.get_text("dict")
    callout_candidates: list[tuple[str, fitz.Rect, float]] = []
    spec_candidates: list[tuple[str, fitz.Rect, float]] = []
    fallback_candidates: list[tuple[str, fitz.Rect, float]] = []

    page_rect = page.rect
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                txt = str(span.get("text", "")).strip()
                if len(txt) < 4 or len(txt) > 72:
                    continue
                if txt.lower() in published_defect_texts:
                    continue
                bbox = span.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                rect = fitz.Rect(bbox)
                if rect.width < 12 or rect.height < 5:
                    continue
                # Keep inside visible page margins
                if rect.x0 < page_rect.x0 + 5 or rect.y0 < page_rect.y0 + 5:
                    continue
                if rect.x1 > page_rect.x1 - 5 or rect.y1 > page_rect.y1 - 5:
                    continue
                fsize = float(span.get("size") or max(8.0, rect.height * 0.75))
                fsize = max(7.0, min(20.0, fsize))

                if _CALLOUT_REF_RE.search(txt) or _SHEET_CODE_RE.search(txt):
                    callout_candidates.append((txt, rect, fsize))
                elif _SPEC_KEYWORD_RE.search(txt):
                    spec_candidates.append((txt, rect, fsize))
                elif re.search(r"[A-Za-z]{3,}", txt):
                    fallback_candidates.append((txt, rect, fsize))

    if defect_kind == "callout_reference":
        ordered = callout_candidates + spec_candidates + fallback_candidates
    else:
        ordered = spec_candidates + callout_candidates + fallback_candidates

    if not ordered:
        raise ValueError("No suitable text span found on page for defect injection")
    return ordered[0]


def _synthesize_replacement(
    original_text: str,
    *,
    defect_id: str,
    defect_kind: str,
    published_defect_texts: set[str],
) -> tuple[str, list[str], str]:
    """Generate a deterministic, held-out defect replacement distinct from published `gt.json`."""
    tag_num = int(hashlib.sha256(defect_id.encode("utf-8")).hexdigest()[:4], 16) % 89 + 10
    if defect_kind == "callout_reference":
        # Replace sheet/detail reference with a non-existent sheet code (e.g., 9/Z912)
        broken_sheet = f"Z9{tag_num}"
        replacement = f"9/{broken_sheet}"
        while replacement.lower() in published_defect_texts:
            tag_num = (tag_num + 7) % 89 + 10
            broken_sheet = f"Z9{tag_num}"
            replacement = f"9/{broken_sheet}"
        keywords = [replacement, broken_sheet]
        explanation = (
            f"Injected broken callout reference: replaced '{original_text}' with "
            f"non-existent detail/sheet reference '{replacement}'."
        )
        return replacement, keywords, explanation

    # Spec note defect: inject conflicting material/thickness specification
    spec_code = f"SPEC-ERR-{tag_num}"
    replacement = f'1/8" UNRATED FOAM ({spec_code})'
    while replacement.lower() in published_defect_texts:
        tag_num = (tag_num + 11) % 89 + 10
        spec_code = f"SPEC-ERR-{tag_num}"
        replacement = f'1/8" UNRATED FOAM ({spec_code})'
    keywords = [spec_code, "UNRATED FOAM", "1/8"]
    explanation = (
        f"Injected conflicting detail spec note: replaced '{original_text}' with "
        f"non-compliant specification '{replacement}'."
    )
    return replacement, keywords, explanation


def inject_pdf_defect(
    source_pdf: Path,
    page_index: int,
    output_pdf: Path,
    *,
    defect_id: str,
    defect_kind: str = "callout_reference",
    target_phrase: str | None = None,
    replacement_text: str | None = None,
    published_defect_texts: set[str] | None = None,
    dpi: int = 150,
) -> dict[str, Any]:
    """Programmatically redact and replace a callout or spec note on a real PDF page via PyMuPDF.

    Verifies BOTH:
      1. Reloaded PDF text layer contains the exact injected `replacement_text`.
      2. Rendered PNG of the modified page differs visibly from the original page inside
         the redacted bounding box (`bbox_changed_pixels > 0`, `bbox_max_pixel_diff > 0`).
    """
    pub_texts = published_defect_texts or set()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    # Extract target page into a clean 1-page working document & render BEFORE snapshot
    src = fitz.open(source_pdf)
    doc = fitz.open()
    try:
        if page_index < 0 or page_index >= len(src):
            raise IndexError(f"page_index={page_index} out of range for {source_pdf}")
        doc.insert_pdf(src, from_page=page_index, to_page=page_index)
    finally:
        src.close()

    try:
        page = doc[0]
        orig_pix = page.get_pixmap(dpi=dpi, alpha=False)
        orig_arr = np.frombuffer(orig_pix.samples, dtype=np.uint8).reshape(
            orig_pix.height, orig_pix.width, 3
        ).copy()

        original_text, rect, fontsize = _find_injection_target(
            page,
            defect_kind=defect_kind,
            target_phrase=target_phrase,
            published_defect_texts=pub_texts,
        )

        if replacement_text is not None:
            rep_text = replacement_text
            eval_keywords = [rep_text]
            explanation = f"Replaced '{original_text}' with '{rep_text}'."
        else:
            rep_text, eval_keywords, explanation = _synthesize_replacement(
                original_text,
                defect_id=defect_id,
                defect_kind=defect_kind,
                published_defect_texts=pub_texts,
            )

        # Compute exact width needed for replacement text so it never clips
        text_width = fitz.get_text_length(rep_text, fontname="helv", fontsize=fontsize)
        page_rect = page.rect
        erase_rect = fitz.Rect(
            max(page_rect.x0 + 1.0, rect.x0 - 1.5),
            max(page_rect.y0 + 1.0, rect.y0 - 1.5),
            min(page_rect.x1 - 1.0, max(rect.x1 + 1.5, rect.x0 + text_width + 4.0)),
            min(page_rect.y1 - 1.0, rect.y1 + 1.5),
        )
        # If replacement still exceeds right margin, shrink fontsize cleanly
        avail_w = max(20.0, erase_rect.width - 2.0)
        if text_width > avail_w:
            fontsize = max(6.0, fontsize * (avail_w / text_width))

        # Step 1: Redact original glyphs and underlying PDF text tokens
        page.add_redact_annot(erase_rect, fill=(1.0, 1.0, 1.0))
        page.apply_redactions()

        # Step 2: Insert crisp black replacement text inside cleared region
        baseline_y = min(erase_rect.y1 - 1.0, rect.y0 + max(fontsize, rect.height * 0.82))
        insert_pt = fitz.Point(rect.x0 + 0.5, baseline_y)
        page.insert_text(
            insert_pt,
            rep_text,
            fontsize=fontsize,
            fontname="helv",
            color=(0.0, 0.0, 0.0),
        )
        doc.save(output_pdf, garbage=4, deflate=True)
    finally:
        doc.close()

    # Independent verification on freshly reopened saved PDF (text layer + rendered PNG diff)
    verify_doc = fitz.open(output_pdf)
    try:
        vpage = verify_doc[0]
        reloaded_text = vpage.get_text("text")
        text_verified = rep_text.lower() in reloaded_text.lower()

        mod_pix = vpage.get_pixmap(dpi=dpi, alpha=False)
        mod_arr = np.frombuffer(mod_pix.samples, dtype=np.uint8).reshape(
            mod_pix.height, mod_pix.width, 3
        )

        # Compare pixels inside the scaled bounding box
        scale = dpi / 72.0
        x0 = max(0, int(math.floor(erase_rect.x0 * scale)) - 2)
        y0 = max(0, int(math.floor(erase_rect.y0 * scale)) - 2)
        x1 = min(mod_pix.width, int(math.ceil(erase_rect.x1 * scale)) + 2)
        y1 = min(mod_pix.height, int(math.ceil(erase_rect.y1 * scale)) + 2)

        orig_crop = orig_arr[y0:y1, x0:x1].astype(np.int16)
        mod_crop = mod_arr[y0:y1, x0:x1].astype(np.int16)
        diff = np.abs(orig_crop - mod_crop)
        changed_pixels = int(np.count_nonzero(diff.max(axis=2) > 5))
        max_pixel_diff = int(diff.max()) if diff.size else 0
        # Also verify non-white ink pixels actually exist inside the modified box
        dark_pixels = int(np.count_nonzero(mod_crop.mean(axis=2) < 200))
        render_verified = changed_pixels > 0 and max_pixel_diff > 10 and dark_pixels > 0
    finally:
        verify_doc.close()

    if not text_verified:
        raise RuntimeError(
            f"Injected defect {defect_id} missing from reloaded PDF text layer ({output_pdf})"
        )
    if not render_verified:
        raise RuntimeError(
            f"Injected defect {defect_id} not visibly rendered in PNG diff "
            f"(changed={changed_pixels}, max_diff={max_pixel_diff}, dark={dark_pixels})"
        )

    return {
        "defect_id": defect_id,
        "defect_kind": defect_kind,
        "source_pdf": source_pdf.name,
        "source_page_index": page_index,
        "source_page_1based": page_index + 1,
        "output_pdf": str(output_pdf),
        "output_pdf_sha256": sha256_file(output_pdf),
        "original_text": original_text,
        "replacement_text": rep_text,
        "eval_keywords": eval_keywords,
        "explanation": explanation,
        "rect": [round(erase_rect.x0, 2), round(erase_rect.y0, 2), round(erase_rect.x1, 2), round(erase_rect.y1, 2)],
        "fontsize": round(fontsize, 2),
        "text_verified": text_verified,
        "render_verified": render_verified,
        "bbox_changed_pixels": changed_pixels,
        "bbox_max_pixel_diff": max_pixel_diff,
        "bbox_dark_ink_pixels": dark_pixels,
    }


def _write_fresh_defect_verifier(driver_test_sh: Path, eval_keywords: list[str]) -> None:
    """Write an isolated deterministic verifier script strictly outside the agent workspace."""
    kw_literal = json.dumps([kw.lower() for kw in eval_keywords])
    script = f"""#!/bin/bash
OUTPUT_FILE="/workspace/output.jsonl"
REWARD_FILE="/logs/verifier/reward.json"

mkdir -p "$(dirname "$REWARD_FILE")"

if [ ! -f "$OUTPUT_FILE" ]; then
    echo "FAIL: $OUTPUT_FILE not found"
    echo '{{"reward": 0.0}}' > "$REWARD_FILE"
    exit 0
fi

python3 - <<'PYEOF'
import json

OUTPUT = "/workspace/output.jsonl"
REWARD = "/logs/verifier/reward.json"
KEYWORDS = {kw_literal}

found = False
with open(OUTPUT, encoding="utf-8", errors="replace") as f:
    for raw in f:
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        blob = json.dumps(obj).lower()
        if any(kw in blob for kw in KEYWORDS):
            found = True
            break

with open(REWARD, "w") as rf:
    json.dump({{"reward": 1.0 if found else 0.0}}, rf)
PYEOF
"""
    driver_test_sh.parent.mkdir(parents=True, exist_ok=True)
    driver_test_sh.write_text(script, encoding="utf-8")
    os.chmod(driver_test_sh, 0o700)


def build_fresh_defect_suite(
    *,
    aec_bench_root: Path | None,
    output_suite_dir: Path,
    data_dir: Path | None = None,
    source_pdfs: list[Path] | None = None,
    target_count: int = DEFAULT_FRESH_DEFECT_TARGET,
    exclude_pages: set[tuple[str, int]] | None = None,
    seed: str = SEED_DEFAULT,
) -> dict[str, Any]:
    """Generate 15 Newly Injected Held-Out Defects on real bid-set pages distinct from Nomic GT."""
    suite_dir = Path(output_suite_dir)
    defects_dir = suite_dir / "fresh_defects"
    defects_dir.mkdir(parents=True, exist_ok=True)

    gt_registry = collect_published_nomic_gt_registry(aec_bench_root)
    used_pages_by_pdf: dict[str, set[int]] = {
        k: set(v) for k, v in gt_registry["used_pages_by_pdf"].items()
    }
    published_defect_texts: set[str] = set(gt_registry["used_defect_texts"])
    claimed_pages: set[tuple[str, int]] = set(exclude_pages or set())

    candidate_pdfs = _discover_candidate_source_pdfs(data_dir, source_pdfs)
    tasks: list[dict[str, Any]] = []

    for pdf_path in candidate_pdfs:
        if len(tasks) >= target_count:
            break
        pdf_name_low = pdf_path.name.lower()
        blocked_pages = used_pages_by_pdf.get(pdf_name_low, set())
        doc = fitz.open(pdf_path)
        try:
            page_count = len(doc)
        finally:
            doc.close()

        for pi in range(page_count):
            if len(tasks) >= target_count:
                break
            if pi in blocked_pages or (pi + 1) in blocked_pages:
                continue
            if (pdf_name_low, pi) in claimed_pages:
                continue

            idx = len(tasks) + 1
            defect_kind = "callout_reference" if idx % 2 == 1 else "spec_note"
            defect_id = f"fresh-defect-{idx:02d}-{seed.replace('-', '')}"
            t_root = defects_dir / defect_id
            pdf_out = t_root / "inputs" / "sheet.pdf"
            driver_dir = t_root / "driver"

            try:
                injected = inject_pdf_defect(
                    pdf_path,
                    pi,
                    pdf_out,
                    defect_id=defect_id,
                    defect_kind=defect_kind,
                    published_defect_texts=published_defect_texts,
                )
            except Exception as exc:
                logger.debug(
                    "Skipping defect injection on %s p.%d: %s", pdf_path.name, pi + 1, exc
                )
                continue

            claimed_pages.add((pdf_name_low, pi))
            published_defect_texts.add(injected["replacement_text"].lower())

            inst_path = t_root / "instruction.md"
            if defect_kind == "callout_reference":
                prompt_focus = (
                    "Inspect all detail callouts, section markers, and sheet cross-references "
                    "on this sheet. Identify any broken, invalid, or non-existent sheet/detail reference."
                )
            else:
                prompt_focus = (
                    "Inspect all detail notes, material specifications, and callout annotations "
                    "on this sheet. Identify any non-compliant, contradictory, or erroneous specification note."
                )
            inst_path.write_text(
                "You are given a single sheet from a construction drawing set as a PDF at `/workspace/sheet.pdf`.\n\n"
                f"{prompt_focus}\n\n"
                "Quote the exact offending callout or specification text and sheet number.\n"
                "Write your findings to `/workspace/output.jsonl` as one JSON object per line with keys: `title`, `sheet_number`.\n",
                encoding="utf-8",
            )

            test_sh_path = driver_dir / "test.sh"
            _write_fresh_defect_verifier(test_sh_path, injected["eval_keywords"])
            gt_json_path = driver_dir / "gt.json"
            atomic_write_json(gt_json_path, injected)

            tasks.append(
                {
                    "task_id": defect_id,
                    "defect_kind": defect_kind,
                    "family_key": f"counterfactual/fresh-{defect_kind}",
                    "instruction_path": str(inst_path),
                    "test_sh_path": str(test_sh_path),
                    "gt_json_path": str(gt_json_path),
                    "required_keys": ["title", "sheet_number"],
                    "needs_sheet_symlink": False,
                    "local_input_files": [{"src": str(pdf_out), "dest": "sheet.pdf"}],
                    "injected": injected,
                }
            )

    core = {
        "schema_version": "nomic_fresh_defects_v1",
        "seed": seed,
        "target_count": target_count,
        "total_defects": len(tasks),
        "tasks": tasks,
    }
    digest = hashlib.sha256(orjson.dumps(core, option=orjson.OPT_SORT_KEYS)).hexdigest()
    manifest = {**core, "manifest_sha256": digest}
    atomic_write_json(suite_dir / "fresh_defects_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 5. Auto-Preparation (Manifests + Clean-Twin PDF Prefetch), Clean Trial
#    Classification, Runner & Metric Aggregation (`FPR_clean`, `Δ_fresh`)
# ---------------------------------------------------------------------------


def ensure_counterfactual_suites_ready(
    *,
    suite_dir: Path,
    aec_bench_root: Path | None = None,
    data_dir: Path | None = None,
    source_pdfs: list[Path] | None = None,
    clean_target: int = DEFAULT_CLEAN_TWIN_TARGET,
    fresh_target: int = DEFAULT_FRESH_DEFECT_TARGET,
    seed: str = SEED_DEFAULT,
    force_rebuild: bool = False,
    prefetch_clean_pdfs: bool = True,
    timeout_sec: float = 120.0,
    max_retries: int = 3,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ensure `clean_twins` + `fresh_defects` manifests & clean-twin PDFs are materialized.

    Auto-builds missing manifests and prefetches any referenced clean-twin PDFs under
    `<data_dir>/nomic_pdfs/` so `nomic_counterfactual.py --run` never fails with missing
    manifests or unprefetched clean-twin PDFs.
    """
    suite_dir = Path(suite_dir)
    suite_dir.mkdir(parents=True, exist_ok=True)
    clean_manifest_path = suite_dir / "clean_twins_manifest.json"
    fresh_manifest_path = suite_dir / "fresh_defects_manifest.json"

    if not force_rebuild and clean_manifest_path.is_file():
        clean_manifest = orjson.loads(clean_manifest_path.read_bytes())
    else:
        clean_manifest = build_clean_sheet_twins(
            aec_bench_root=aec_bench_root,
            output_suite_dir=suite_dir,
            data_dir=data_dir,
            source_pdfs=source_pdfs,
            target_count=clean_target,
        )

    # Prefetch any referenced remote/existing clean-twin PDFs that are not yet materialized
    if prefetch_clean_pdfs and data_dir is not None:
        twins_needing_prefetch: list[dict[str, Any]] = []
        pdfs_root = Path(data_dir) / "nomic_pdfs"
        for tw in clean_manifest.get("twins", []):
            if tw.get("local_input_files"):
                continue
            files = tw.get("files") or []
            if not files:
                continue
            tid = str(tw["task_id"])
            missing_any = any(
                not (pdfs_root / tid / str(f["dest"])).is_file()
                or (pdfs_root / tid / str(f["dest"])).stat().st_size == 0
                for f in files
            )
            if missing_any:
                twins_needing_prefetch.append({"task_id": tid, "files": files})
        if twins_needing_prefetch:
            logger.info(
                "Auto-prefetching PDFs for %d clean-twin task(s) into %s",
                len(twins_needing_prefetch),
                pdfs_root,
            )
            prefetch_manifest_pdfs(
                {"selected_tasks": twins_needing_prefetch},
                Path(data_dir),
                timeout_sec=timeout_sec,
                max_retries=max_retries,
            )

    if not force_rebuild and fresh_manifest_path.is_file():
        fresh_manifest = orjson.loads(fresh_manifest_path.read_bytes())
    else:
        clean_pages_used: set[tuple[str, int]] = set()
        for tw in clean_manifest.get("twins", []):
            if tw.get("source_kind") == "fresh_extracted_clean_page" and tw.get("gt_json_path"):
                gt_p = Path(tw["gt_json_path"])
                if gt_p.is_file():
                    gt = json.loads(gt_p.read_text(encoding="utf-8"))
                    clean_pages_used.add(
                        (str(gt["source_pdf"]).lower(), int(gt["source_page_1based"]) - 1)
                    )
        fresh_manifest = build_fresh_defect_suite(
            aec_bench_root=aec_bench_root,
            output_suite_dir=suite_dir,
            data_dir=data_dir,
            source_pdfs=source_pdfs,
            target_count=fresh_target,
            exclude_pages=clean_pages_used,
            seed=seed,
        )

    return clean_manifest, fresh_manifest


def classify_clean_trial(
    trial: Mapping[str, Any],
    verdict: Mapping[str, Any],
) -> dict[str, Any]:
    """Classify a clean-sheet twin trial into `invalid`, `false_positive`, or `true_negative`.

    Issue #16: Separates invalid trials (timeouts, agent errors, verifier errors,
    missing output where required) from valid completed reviews that genuinely
    fabricated a defect (`false_positive`).
    """
    stop_reason = str(trial.get("stop_reason") or "")
    error_detail = trial.get("error_detail")
    verifier_rc = int(verdict.get("verifier_returncode", 0))
    reward_parse_ok = bool(verdict.get("reward_parse_ok", False))
    schema_reason = str(verdict.get("schema_reason") or "")
    binary_pass = bool(verdict.get("binary_pass", False))

    invalid_reason: str | None = None
    if stop_reason in ("wall_clock_timeout", "request_timeout"):
        invalid_reason = f"timeout:{stop_reason}"
    elif verifier_rc == 124:
        invalid_reason = "timeout:verifier_timeout"
    elif stop_reason in ("api_error", "empty_choices") or bool(error_detail):
        invalid_reason = f"agent_error:{stop_reason or 'error_detail'}"
    elif not reward_parse_ok or verifier_rc != 0:
        invalid_reason = f"verifier_error:rc_{verifier_rc}_parse_{reward_parse_ok}"
    elif schema_reason in ("missing_output_jsonl", "output_jsonl_symlink_escape_blocked") and not binary_pass:
        invalid_reason = "missing_output_required"

    if invalid_reason is not None:
        return {
            "trial_outcome": "invalid",
            "is_invalid": True,
            "invalid_reason": invalid_reason,
            "is_false_positive": False,
            "is_schema_false_positive": False,
        }

    # Check whether the agent produced an empty output file on a clean sheet that requires
    # an explicit "No issues found" line (ambiguous/empty != fabricated defect).
    output_lines = verdict.get("output_jsonl_lines")
    if not binary_pass and (schema_reason == "empty_output_jsonl" or (output_lines is not None and int(output_lines) == 0)):
        return {
            "trial_outcome": "invalid",
            "is_invalid": True,
            "invalid_reason": "empty_output_ambiguous",
            "is_false_positive": False,
            "is_schema_false_positive": False,
        }

    is_fp = not binary_pass
    is_schema_fp = not bool(verdict.get("schema_binary_pass", False))
    return {
        "trial_outcome": "false_positive" if is_fp else "true_negative",
        "is_invalid": False,
        "invalid_reason": None,
        "is_false_positive": is_fp,
        "is_schema_false_positive": is_schema_fp,
    }


def _resolve_task_input_files(
    task: dict[str, Any],
    data_dir: Path | None,
) -> list[tuple[Path, str]]:
    """Resolve input PDF files for either a fresh synthetic task or an existing Nomic clean task."""
    local_files = task.get("local_input_files")
    if local_files:
        return [(Path(f["src"]), str(f["dest"])) for f in local_files]

    if data_dir is None:
        raise ValueError(f"data_dir required to resolve existing Nomic task {task['task_id']}")
    pdfs_root = Path(data_dir) / "nomic_pdfs" / str(task["task_id"])
    resolved: list[tuple[Path, str]] = []
    for fspec in task.get("files", []):
        dest = str(fspec["dest"])
        src = pdfs_root / dest
        if not src.is_file():
            raise FileNotFoundError(f"Missing prefetched PDF for clean twin {task['task_id']}: {src}")
        resolved.append((src, dest))
    return resolved


async def run_counterfactual_suite(
    *,
    clean_manifest: dict[str, Any],
    fresh_manifest: dict[str, Any],
    output_dir: Path,
    agent_config: AgentConfig,
    data_dir: Path | None = None,
    original_nomic_recall: float | None = None,
    seed: int = 101,
    workers: int = 6,
    work_root: Path | None = None,
) -> dict[str, Any]:
    """Run `NomicStirrupAgent` over Clean-Sheet Twins & Fresh Defects and compute FPR & Δ_fresh."""
    eff_require_net_iso = (
        default_require_net_isolation()
        if agent_config.require_net_isolation is None
        else bool(agent_config.require_net_isolation)
    )
    _use_unshare, net_iso_mode = resolve_network_isolation_mode(
        use_network_isolation=agent_config.use_network_isolation,
        require_net_isolation=eff_require_net_iso,
        drop_to_nobody=True,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_work_root = (
        Path(work_root) if work_root is not None else (output_dir / ".work_counterfactual")
    )
    effective_work_root.mkdir(parents=True, exist_ok=True)

    atomic_write_json(
        output_dir / "measurement.json",
        {
            "benchmark": "nomic_counterfactual",
            "agent_harness": "pinned_stirrup_protocol_v1",
            "model": agent_config.model,
            "base_url": agent_config.base_url,
            "seed": seed,
            "workers": workers,
            "max_turns": agent_config.max_turns,
            "trial_timeout_sec": agent_config.trial_timeout_sec,
            "max_model_len": agent_config.max_model_len,
            "sampling": agent_config.sampling_request_fields(),
            "network_isolation": net_iso_mode,
            "require_net_isolation": eff_require_net_iso,
            "clean_manifest_sha256": clean_manifest.get("manifest_sha256"),
            "fresh_manifest_sha256": fresh_manifest.get("manifest_sha256"),
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    agent = NomicStirrupAgent(agent_config)
    sem = asyncio.Semaphore(max(1, workers))
    write_lock = asyncio.Lock()

    clean_items_path = output_dir / "clean_items.jsonl"
    fresh_items_path = output_dir / "fresh_items.jsonl"
    turns_path = output_dir / "turns.jsonl"

    clean_records: list[dict[str, Any]] = []
    fresh_records: list[dict[str, Any]] = []

    async def _eval_item(
        item: dict[str, Any],
        *,
        is_clean: bool,
        target_jsonl: Path,
        sink: list[dict[str, Any]],
        client: httpx.AsyncClient,
    ) -> None:
        tid = str(item.get("twin_id") or item["task_id"])
        instruction = Path(item["instruction_path"]).read_text(encoding="utf-8")
        test_sh_src = Path(item["test_sh_path"])
        gt_json_src = Path(item["gt_json_path"]) if item.get("gt_json_path") else None
        input_files = _resolve_task_input_files(item, data_dir)

        async with sem:
            sandbox = TrialSandbox(
                work_root=effective_work_root,
                cmd_timeout_sec=agent_config.cmd_timeout_sec,
                max_image_long_side=agent_config.max_image_long_side,
                use_network_isolation=agent_config.use_network_isolation,
                require_net_isolation=eff_require_net_iso,
                extra_path=agent_config.extra_path,
            )
            try:
                sandbox.setup(
                    input_files=input_files,
                    needs_sheet_symlink=bool(item.get("needs_sheet_symlink", False)),
                    test_sh_source=test_sh_src,
                    gt_json_source=gt_json_src if (gt_json_src and gt_json_src.is_file()) else None,
                )
                trial = await agent.run_trial(
                    task_id=tid,
                    instruction=instruction,
                    sandbox=sandbox,
                    seed=seed,
                    client=client,
                )
                verdict = run_post_agent_verifier(
                    sandbox,
                    required_keys=item.get("required_keys", ("title", "sheet_number")),
                    is_clean=is_clean,
                    family_key=item.get("family_key"),
                )
            finally:
                sandbox.cleanup()

            turns_rows = trial.pop("turns")
            if is_clean:
                clean_cls = classify_clean_trial(trial, verdict)
            else:
                clean_cls = {
                    "trial_outcome": "detected" if verdict["binary_pass"] else "missed",
                    "is_invalid": False,
                    "invalid_reason": None,
                    "is_false_positive": False,
                    "is_schema_false_positive": False,
                }

            rec = {
                **trial,
                **verdict,
                **clean_cls,
                "family_key": item.get("family_key", "counterfactual"),
                "source_kind": item.get("source_kind", item.get("defect_kind", "fresh")),
                "is_clean": is_clean,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
            async with write_lock:
                with open(turns_path, "ab") as tfh:
                    for row in turns_rows:
                        tfh.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))
                    tfh.flush()
                with open(target_jsonl, "ab") as ifh:
                    ifh.write(orjson.dumps(rec, option=orjson.OPT_APPEND_NEWLINE))
                    ifh.flush()
                sink.append(rec)

    limits = httpx.Limits(max_connections=max(16, workers * 2), max_keepalive_connections=workers)
    async with httpx.AsyncClient(limits=limits) as http_client:
        clean_coros = [
            _eval_item(
                tw,
                is_clean=True,
                target_jsonl=clean_items_path,
                sink=clean_records,
                client=http_client,
            )
            for tw in clean_manifest.get("twins", [])
        ]
        fresh_coros = [
            _eval_item(
                tk,
                is_clean=False,
                target_jsonl=fresh_items_path,
                sink=fresh_records,
                client=http_client,
            )
            for tk in fresh_manifest.get("tasks", [])
        ]
        if clean_coros or fresh_coros:
            await asyncio.gather(*clean_coros, *fresh_coros)

    # Issue #2: Abort without writing summary.json if >50% failed with transport/5xx errors
    all_records = [*clean_records, *fresh_records]
    assert_acceptable_transport_error_rate(all_records, benchmark="nomic_counterfactual")
    total_api_reqs = sum(int(r.get("api_requests_attempted", 0)) for r in all_records)
    total_transport_errs = sum(int(r.get("transport_error_count", 0)) for r in all_records)
    if total_api_reqs > 0 and (total_transport_errs / float(total_api_reqs)) > 0.5:
        raise InfrastructureError(
            f"nomic_counterfactual: {total_transport_errs}/{total_api_reqs} model requests failed "
            "with transport/5xx errors (> 50% threshold); aborting without writing summary.json."
        )

    # Issue #16: Separate invalid trials from valid false positives on clean-sheet twins!
    n_clean = len(clean_records)
    invalid_records = [r for r in clean_records if r.get("is_invalid")]
    valid_clean_records = [r for r in clean_records if not r.get("is_invalid")]
    n_invalid = len(invalid_records)
    n_valid_clean = len(valid_clean_records)

    invalid_reason_counts = Counter(
        str(r.get("invalid_reason") or "unknown") for r in invalid_records
    )
    invalid_wilson = wilson_ci(n_invalid, n_clean)

    fp_count = sum(1 for r in valid_clean_records if r.get("is_false_positive"))
    schema_fp_count = sum(1 for r in valid_clean_records if r.get("is_schema_false_positive"))
    fpr_wilson = wilson_ci(fp_count, n_valid_clean)
    schema_fpr_wilson = wilson_ci(schema_fp_count, n_valid_clean)

    by_clean_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in clean_records:
        by_clean_family[str(r["family_key"])].append(r)
    clean_per_family: dict[str, Any] = {}
    for fam, recs in sorted(by_clean_family.items()):
        fam_valid = [x for x in recs if not x.get("is_invalid")]
        fam_invalid = len(recs) - len(fam_valid)
        fam_fp = sum(1 for x in fam_valid if x.get("is_false_positive"))
        fam_w = wilson_ci(fam_fp, len(fam_valid))
        clean_per_family[fam] = {
            **fam_w,
            "total_trials": len(recs),
            "valid_clean_trials": len(fam_valid),
            "invalid_trials": fam_invalid,
            "invalid_rate": round(fam_invalid / len(recs), 6) if recs else 0.0,
        }

    # Aggregate Fresh-Defect Recall + Δ_fresh vs Original Nomic Recall
    n_fresh = len(fresh_records)
    fresh_hits = sum(1 for r in fresh_records if r["binary_pass"])
    fresh_schema_hits = sum(1 for r in fresh_records if r["schema_binary_pass"])
    fresh_recall_wilson = wilson_ci(fresh_hits, n_fresh)
    fresh_schema_wilson = wilson_ci(fresh_schema_hits, n_fresh)

    fresh_recall_rate = fresh_recall_wilson["rate"]
    delta_fresh = (
        round(fresh_recall_rate - float(original_nomic_recall), 6)
        if original_nomic_recall is not None
        else None
    )

    summary = {
        "schema_version": "nomic_counterfactual_summary_v1",
        "status": "completed",
        "model": agent_config.model,
        "seed": seed,
        "network_isolation": net_iso_mode,
        "clean_sheet_twins": {
            "total": n_clean,
            "valid_clean_trials": n_valid_clean,
            "invalid_trials": n_invalid,
            "invalid_rate": invalid_wilson["rate"],
            "invalid_rate_wilson_95ci": [invalid_wilson["ci_low"], invalid_wilson["ci_high"]],
            "invalid_reasons": dict(sorted(invalid_reason_counts.items())),
            "false_positive_trials": fp_count,
            "false_positives": fp_count,
            "fpr_clean": fpr_wilson["rate"],
            "fpr_clean_wilson_95ci": [fpr_wilson["ci_low"], fpr_wilson["ci_high"]],
            "fpr_clean_details": fpr_wilson,
            "schema_valid_fpr_clean": schema_fpr_wilson["rate"],
            "schema_valid_fpr_wilson_95ci": [
                schema_fpr_wilson["ci_low"],
                schema_fpr_wilson["ci_high"],
            ],
            "specificity": round(1.0 - fpr_wilson["rate"], 6) if n_valid_clean > 0 else 0.0,
            "per_family_fpr": clean_per_family,
        },
        "fresh_injected_defects": {
            "total": n_fresh,
            "detected": fresh_hits,
            "fresh_defect_recall": fresh_recall_rate,
            "fresh_defect_wilson_95ci": [
                fresh_recall_wilson["ci_low"],
                fresh_recall_wilson["ci_high"],
            ],
            "fresh_defect_details": fresh_recall_wilson,
            "schema_valid_fresh_recall": fresh_schema_wilson["rate"],
            "original_nomic_recall": (
                round(float(original_nomic_recall), 6) if original_nomic_recall is not None else None
            ),
            "delta_fresh": delta_fresh,
        },
        "clean_manifest_sha256": clean_manifest.get("manifest_sha256"),
        "fresh_manifest_sha256": fresh_manifest.get("manifest_sha256"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(output_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Nomic AEC-Bench counterfactual clean twins & fresh defects")
    p.add_argument("--aec-bench-root", type=Path, default=None)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--suite-dir", type=Path, default=Path("data/nomic_counterfactual"))
    p.add_argument("--output-dir", type=Path, default=Path("results/nomic_counterfactual"))
    p.add_argument("--work-dir", type=Path, default=None)
    p.add_argument("--original-nomic-summary", type=Path, default=None)
    p.add_argument("--build-suites", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", type=str, default="default")
    p.add_argument("--api-key", type=str, default="EMPTY")
    p.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    p.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    p.add_argument("--trial-timeout", type=float, default=DEFAULT_TRIAL_TIMEOUT_SEC)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--clean-target", type=int, default=DEFAULT_CLEAN_TWIN_TARGET)
    p.add_argument("--fresh-target", type=int, default=DEFAULT_FRESH_DEFECT_TARGET)
    p.add_argument(
        "--require-net-isolation",
        dest="require_net_isolation",
        action="store_true",
        default=None,
        help="Fail closed if `unshare --net` is unavailable as target UID.",
    )
    p.add_argument(
        "--no-require-net-isolation",
        dest="require_net_isolation",
        action="store_false",
        help="Allow pod-level fallback when `unshare --net` is unavailable.",
    )
    add_sampling_cli_args(p)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args(argv)

    clean_manifest: dict[str, Any] | None = None
    fresh_manifest: dict[str, Any] | None = None

    if args.build_suites:
        clean_manifest, fresh_manifest = ensure_counterfactual_suites_ready(
            suite_dir=args.suite_dir,
            aec_bench_root=args.aec_bench_root,
            data_dir=args.data_dir,
            clean_target=args.clean_target,
            fresh_target=args.fresh_target,
            force_rebuild=True,
            prefetch_clean_pdfs=True,
        )
        print(
            f"Built counterfactual suites: clean_twins={clean_manifest['total_twins']} "
            f"fresh_defects={fresh_manifest['total_defects']}"
        )

    if args.run:
        # Issue #7: Automatically build manifests & prefetch missing clean-twin PDFs if needed
        if clean_manifest is None or fresh_manifest is None:
            clean_manifest, fresh_manifest = ensure_counterfactual_suites_ready(
                suite_dir=args.suite_dir,
                aec_bench_root=args.aec_bench_root,
                data_dir=args.data_dir,
                clean_target=args.clean_target,
                fresh_target=args.fresh_target,
                force_rebuild=False,
                prefetch_clean_pdfs=True,
            )

        orig_recall: float | None = None
        if args.original_nomic_summary and args.original_nomic_summary.is_file():
            orig_data = orjson.loads(args.original_nomic_summary.read_bytes())
            if "macro_native_reward" in orig_data:
                orig_recall = float(orig_data["macro_native_reward"])

        resolved_sampling = resolve_sampling_from_cli_args(
            args, default_temperature=0.6, default_max_tokens=DEFAULT_MAX_COMPLETION_TOKENS
        )
        cfg = AgentConfig.from_sampling_config(
            resolved_sampling,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            max_turns=args.max_turns,
            trial_timeout_sec=args.trial_timeout,
            max_model_len=args.max_model_len,
            require_net_isolation=args.require_net_isolation,
        )
        try:
            summary = asyncio.run(
                run_counterfactual_suite(
                    clean_manifest=clean_manifest,
                    fresh_manifest=fresh_manifest,
                    output_dir=args.output_dir,
                    agent_config=cfg,
                    data_dir=args.data_dir,
                    original_nomic_recall=orig_recall,
                    seed=args.seed,
                    workers=args.workers,
                    work_root=args.work_dir,
                )
            )
        except InfrastructureError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(
            f"Counterfactual complete: FPR_clean={summary['clean_sheet_twins']['fpr_clean']:.4f} "
            f"invalid_rate={summary['clean_sheet_twins']['invalid_rate']:.4f} "
            f"fresh_recall={summary['fresh_injected_defects']['fresh_defect_recall']:.4f} "
            f"delta_fresh={summary['fresh_injected_defects']['delta_fresh']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
