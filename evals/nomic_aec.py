"""Core 3: Nomic AEC-Bench manifest builder, PDF prefetcher, sandboxed Stirrup-protocol agent, and evaluator.

Implements:
  1. Programmatic verifier audit & frozen 45-task Stratified Core manifest builder
     (detects & excludes the 16 broken upstream `cross-reference-tracing` verifiers
     where a 1-element `keywords` list is checked against `matches >= 2`, preserving
     exact eligible stratum sizes N_h summing to 180 for Horvitz-Thompson weighting).
  2. Retry-safe PDF prefetcher with local caching and SHA-256 verification.
  3. Pinned `Stirrup`-protocol constant agent harness (`NomicStirrupAgent` in
     `evals/nomic_aec.py`), mirroring `ArtificialAnalysis/Stirrup`'s 3-tool
     (`code_exec`, `view_image`, `finish`) and 70%-compaction contract with
     strictly native `tool_choice: "auto"` (zero prompt-mode rescue hacks) under
     hardened fail-closed sandbox isolation (self-contained implementation; does
     not import the upstream PyPI `stirrup` wheel).
  4. Clean post-agent execution of upstream `tests/test.sh` against a root-owned
     staging copy of `/workspace/output.jsonl`, strict family-specific
     `schema_valid_reward`, VIALS-AA tool-call taxonomy classification, and
     `aa-agentperf-local`-compatible `turns.jsonl` + full OpenAI-snapshot
     `replay_trajectories.jsonl` recording.
  5. Multi-seed (`k=3`, seeds {101, 202, 303}) parallel runner with macro +
     eligible-population-weighted (`N_h / 180`) aggregation, `pass@1`/`pass@3`/`pass^3`,
     and 10,000-resample stratified cluster bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import base64
import copy
import dataclasses
import hashlib
import io
import json
import logging
import os
import pwd
import random
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import httpx
import numpy as np
import orjson
from PIL import Image

from evals.common import (
    InfrastructureError,
    add_sampling_cli_args,
    assert_acceptable_transport_error_rate,
    build_sampling_request_fields,
    is_transport_failure_record,
    resolve_sampling_config,
    resolve_sampling_from_cli_args,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Canonical Schemas
# ---------------------------------------------------------------------------

SEED_DEFAULT = "2026-11-29"
REPEAT_SEEDS: tuple[int, ...] = (101, 202, 303)
DEFAULT_STRATUM_SIZE = 5
DEFAULT_MAX_TURNS = 30
DEFAULT_TRIAL_TIMEOUT_SEC = 600.0
DEFAULT_CMD_TIMEOUT_SEC = 60.0
DEFAULT_MAX_OUTPUT_CHARS = 12_000
DEFAULT_MAX_IMAGE_LONG_SIDE = 1600
DEFAULT_COMPACTION_FRACTION = 0.70
DEFAULT_MAX_MODEL_LEN = 65_536
DEFAULT_MAX_COMPLETION_TOKENS = 4096
DEFAULT_MANIFEST_PATH = Path("evals/manifests/nomic_stratified_45.json")

RLIMIT_CPU_SEC = 60
RLIMIT_AS_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
RLIMIT_FSIZE_BYTES = 256 * 1024 * 1024  # 256 MiB
RLIMIT_NOFILE_COUNT = 256

STRIPPED_PATH = "/usr/local/bin:/usr/bin:/bin"

ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
)

TOOL_TAXONOMY: tuple[str, ...] = (
    "view_image",
    "crop_zoom_render",
    "ocr_text_extract",
    "measurement_calc",
    "file_inspect",
    "answer_write",
    "commentary_noop",
)

REQUIRED_KEYS_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "intradrawing/cross-reference-resolution": ("title", "sheet_number"),
    "intradrawing/cross-reference-tracing": ("title", "sheet_number"),
    "intradrawing/sheet-index-consistency": ("title", "sheet_number"),
    "intraproject/drawing-navigation": ("source_pdf", "sheet_number", "sheet_title", "page_num"),
    "intraproject/spec-drawing-sync": ("title", "sheet_number"),
    "intraproject/submittal-review": ("status", "spec_clause", "requirement", "title"),
    "intrasheet/detail-technical-review": ("title", "sheet_number"),
    "intrasheet/detail-title-accuracy": ("title", "severity", "discipline", "sheet_number"),
    "intrasheet/note-callout-accuracy": ("title", "sheet_number"),
}

STIRRUP_SYSTEM_PROMPT = (
    "You are an expert Architecture, Engineering, and Construction (AEC) document reviewer "
    "operating inside an isolated workspace at /workspace.\n"
    "You have three tools:\n"
    "  1. code_exec(command): Run bash commands inside /workspace (e.g., pdftotext, pdfinfo, "
    "pdftoppm -scale-to 1800 -png, python3 with PyMuPDF/PIL). Input PDFs are read-only.\n"
    "  2. view_image(path): Inspect a rendered PNG/JPG image inside /workspace visually.\n"
    "  3. finish(summary): Call once /workspace/output.jsonl is written and verified.\n\n"
    "Follow the task instructions strictly. Write valid JSONL (one JSON object per line with all "
    "required keys) to /workspace/output.jsonl, verify its contents, then call finish."
)

STIRRUP_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "code_exec",
            "description": (
                "Execute a bash command inside the isolated /workspace directory. "
                "Returns exit code, stdout, and stderr (truncated to 12,000 chars)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Bash command to run inside /workspace.",
                    }
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "view_image",
            "description": (
                "Load a rendered PNG/JPG image from /workspace (resized to max 1600px on the "
                "long side if larger) so you can inspect architectural drawings visually."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to an image inside /workspace (e.g. 'page-1.png' or '/workspace/page-1.png').",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Signal that /workspace/output.jsonl is complete and ready for grading.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Brief summary of findings written to /workspace/output.jsonl.",
                    }
                },
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    },
]

_UNSHARE_NET_AVAILABLE: bool | None = None
CAP_SYS_ADMIN_BIT = 21

NET_ISOLATION_UNSHARE = "unshare_net"
NET_ISOLATION_FALLBACK = "env_stripped_no_proxy_unshare_unavailable"
NET_ISOLATION_DISABLED = "env_stripped_no_proxy_disabled"


# ---------------------------------------------------------------------------
# Atomic File & Hash Utilities
# ---------------------------------------------------------------------------


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically with fsync + os.replace in the destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Serialize payload as indented UTF-8 JSON and atomically replace *path*."""
    data = orjson.dumps(payload, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE)
    atomic_write_bytes(path, data)


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def truncate_head_tail(text: str, max_chars: int = DEFAULT_MAX_OUTPUT_CHARS) -> str:
    """Truncate text keeping equal head + tail slices when exceeding *max_chars*."""
    if len(text) <= max_chars:
        return text
    marker_budget = 64
    usable = max(0, max_chars - marker_budget)
    half = usable // 2
    tail_len = usable - half
    omitted = len(text) - half - tail_len
    return f"{text[:half]}\n[... {omitted} chars omitted ...]\n{text[len(text) - tail_len:]}"


def has_cap_sys_admin() -> bool:
    """Return True if the current Linux process holds CAP_SYS_ADMIN in CapEff."""
    if sys.platform != "linux":
        return False
    try:
        status = Path("/proc/self/status").read_text(encoding="utf-8", errors="replace")
        for line in status.splitlines():
            if line.startswith("CapEff:"):
                cap_hex = line.split(":", 1)[1].strip()
                return bool(int(cap_hex, 16) & (1 << CAP_SYS_ADMIN_BIT))
    except (OSError, ValueError):
        pass
    return False


def default_require_net_isolation() -> bool:
    """Default fail-closed policy: True when CAP_SYS_ADMIN is present, False in non-privileged pods."""
    return has_cap_sys_admin()


def _probe_unshare_net(*, drop_to_nobody: bool = True, force: bool = False) -> bool:
    """Probe whether `unshare --net --pid --fork --kill-child` succeeds in this environment."""
    global _UNSHARE_NET_AVAILABLE
    if not force and _UNSHARE_NET_AVAILABLE is not None:
        return _UNSHARE_NET_AVAILABLE
    if sys.platform != "linux" or shutil.which("unshare") is None:
        _UNSHARE_NET_AVAILABLE = False
        return False
    try:
        # When running as root with CAP_SYS_ADMIN, unshare creates isolated net+pid namespaces
        # and then drops privileges inside the namespace via setpriv/su/bash; probe exact flags.
        is_root = os.geteuid() == 0
        cmd = ["unshare", "--net", "--pid", "--fork", "--kill-child", "true"]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=5,
            check=False,
            preexec_fn=_make_rlimit_preexec(drop_to_nobody=(drop_to_nobody and not is_root)),
        )
        _UNSHARE_NET_AVAILABLE = proc.returncode == 0
    except Exception:
        _UNSHARE_NET_AVAILABLE = False
    return _UNSHARE_NET_AVAILABLE


def resolve_network_isolation_mode(
    *,
    use_network_isolation: bool = True,
    require_net_isolation: bool | None = None,
    drop_to_nobody: bool = True,
) -> tuple[bool, str]:
    """Resolve sandbox network-isolation posture and enforce fail-closed `--require-net-isolation`.

    Returns `(use_unshare_net, network_isolation_label)`.
    """
    eff_require = (
        default_require_net_isolation()
        if require_net_isolation is None
        else bool(require_net_isolation)
    )
    if use_network_isolation and _probe_unshare_net(drop_to_nobody=drop_to_nobody):
        return True, NET_ISOLATION_UNSHARE

    if eff_require:
        raise RuntimeError(
            "Fail-closed sandbox: network isolation via `unshare --net` is required "
            "(--require-net-isolation) but unavailable as the target UID."
        )

    if use_network_isolation:
        return False, NET_ISOLATION_FALLBACK
    return False, NET_ISOLATION_FALLBACK


# ---------------------------------------------------------------------------
# 1. Verifier Audit & Stratified Manifest Builder
# ---------------------------------------------------------------------------

_KW_MATCH_BLOCK_RE = re.compile(
    r"keywords\s*=\s*(\[[^\]]*\])(.*?)matches\s*>=\s*(\d+)",
    re.DOTALL,
)


def audit_verifier_script(test_sh_path: Path) -> tuple[bool, str | None]:
    """Audit a Nomic `tests/test.sh` verifier for impossible keyword-threshold checks.

    Specifically detects the upstream `cross-reference-tracing` bug where a Python
    check block defines a 1-element (or <K-element) `keywords = [...]` list and
    requires `matches >= K` (e.g. `matches >= 2`), making the check mathematically
    impossible to pass.

    Returns:
        (is_broken, reason_or_none)
    """
    text = test_sh_path.read_text(encoding="utf-8", errors="replace")
    impossible_blocks: list[tuple[list[str], int]] = []
    total_blocks = 0

    for match in _KW_MATCH_BLOCK_RE.finditer(text):
        raw_list, middle, raw_thresh = match.group(1), match.group(2), match.group(3)
        # Ensure we didn't span across separate shell check blocks
        if "python3 -c" in middle or "\nfi\n" in middle:
            continue
        total_blocks += 1
        normalized_list = raw_list.replace('\\"', '"').replace("\\'", "'")
        try:
            parsed = ast.literal_eval(normalized_list)
        except (ValueError, SyntaxError):
            continue
        threshold = int(raw_thresh)
        if isinstance(parsed, list) and len(parsed) < threshold:
            impossible_blocks.append(([str(x) for x in parsed], threshold))

    if impossible_blocks:
        sample_kws, sample_thresh = impossible_blocks[0]
        reason = (
            f"impossible_keyword_threshold: {len(impossible_blocks)}/{total_blocks} "
            f"check(s) require matches >= {sample_thresh} with only {len(sample_kws)} "
            f"keyword(s) (e.g. keywords={sample_kws!r})"
        )
        return True, reason

    return False, None


def _is_clean_task(gt_data: Any) -> bool:
    """Return True if a Nomic task's gt.json represents a clean/approved zero-defect case."""
    if not isinstance(gt_data, dict):
        return False
    if gt_data.get("variant") == "clean":
        return True
    if str(gt_data.get("expected_determination", "")).lower() == "approved":
        return True
    return False


def _read_manifest_jsonl(path: Path) -> list[dict[str, str]]:
    """Parse a task's `environment/manifest.jsonl` into `{key, dest}` records."""
    if not path.exists():
        return []
    items: list[dict[str, str]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        key = str(obj.get("key", "")).strip()
        dest = str(obj.get("dest", "")).strip()
        if key and dest:
            items.append({"key": key, "dest": dest})
    return items


def build_stratified_manifest(
    aec_bench_root: Path,
    output_path: Path | None = DEFAULT_MANIFEST_PATH,
    *,
    per_family: int = DEFAULT_STRATUM_SIZE,
    seed: str = SEED_DEFAULT,
) -> dict[str, Any]:
    """Scan `nomic-ai/aec-bench/tasks/`, audit verifiers, and freeze Stratified Core.

    Args:
        aec_bench_root: Path to cloned `nomic-ai/aec-bench` repository (must contain `tasks/`).
        output_path: Destination JSON path (defaults to `evals/manifests/nomic_stratified_45.json`).
            Pass None to skip writing to disk.
        per_family: Number of tasks sampled per family (default 5 -> 45 across 9 families).
        seed: Deterministic sampling seed string (default `"2026-11-29"`).

    Returns:
        Frozen manifest dictionary including `excluded_broken_verifiers`, `stratum_sizes`,
        `stratum_weights`, `selected_tasks`, and `manifest_sha256`.
    """
    root = Path(aec_bench_root).resolve()
    tasks_root = root / "tasks"
    if not tasks_root.is_dir():
        raise FileNotFoundError(f"Expected tasks directory at {tasks_root}")

    excluded_broken_verifiers: list[dict[str, Any]] = []
    eligible_by_family: dict[str, list[dict[str, Any]]] = {}
    upstream_counts_by_family: dict[str, int] = {}

    for cat_dir in sorted(p for p in tasks_root.iterdir() if p.is_dir()):
        for fam_dir in sorted(p for p in cat_dir.iterdir() if p.is_dir()):
            family_key = f"{cat_dir.name}/{fam_dir.name}"
            eligible_tasks: list[dict[str, Any]] = []
            upstream_total = 0

            for task_dir in sorted(p for p in fam_dir.iterdir() if p.is_dir()):
                test_sh = task_dir / "tests" / "test.sh"
                inst_md = task_dir / "instruction.md"
                if not test_sh.is_file() or not inst_md.is_file():
                    continue
                upstream_total += 1
                full_id = f"{family_key}/{task_dir.name}"
                is_broken, reason = audit_verifier_script(test_sh)
                if is_broken:
                    excluded_broken_verifiers.append(
                        {
                            "task_id": task_dir.name,
                            "full_id": full_id,
                            "category": cat_dir.name,
                            "family": fam_dir.name,
                            "family_key": family_key,
                            "reason": reason,
                            "test_sh_relpath": test_sh.relative_to(root).as_posix(),
                        }
                    )
                    continue

                gt_path = task_dir / "gt.json"
                gt_data = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else {}
                instruction_text = inst_md.read_text(encoding="utf-8")
                files = _read_manifest_jsonl(task_dir / "environment" / "manifest.jsonl")
                dest_names = {Path(f["dest"]).name for f in files}
                needs_sheet_symlink = (
                    (fam_dir.name == "detail-technical-review" or "/workspace/sheet.pdf" in instruction_text)
                    and "sheet.pdf" not in dest_names
                    and len(files) >= 1
                )

                eligible_tasks.append(
                    {
                        "task_id": task_dir.name,
                        "full_id": full_id,
                        "category": cat_dir.name,
                        "family": fam_dir.name,
                        "family_key": family_key,
                        "rel_task_dir": task_dir.relative_to(root).as_posix(),
                        "is_clean": _is_clean_task(gt_data),
                        "required_keys": list(
                            REQUIRED_KEYS_BY_FAMILY.get(family_key, ("title", "sheet_number"))
                        ),
                        "needs_sheet_symlink": needs_sheet_symlink,
                        "files": files,
                    }
                )

            if upstream_total > 0:
                upstream_counts_by_family[family_key] = upstream_total
                eligible_by_family[family_key] = eligible_tasks

    stratum_sizes = {fam: len(items) for fam, items in sorted(eligible_by_family.items())}
    total_eligible = sum(stratum_sizes.values())
    total_upstream = sum(upstream_counts_by_family.values())
    stratum_weights = {
        fam: (size / total_eligible if total_eligible > 0 else 0.0)
        for fam, size in stratum_sizes.items()
    }

    selected_tasks: list[dict[str, Any]] = []
    for fam, items in sorted(eligible_by_family.items()):
        if len(items) < per_family:
            raise ValueError(
                f"Family {fam} has only {len(items)} eligible tasks (< per_family={per_family})"
            )
        seed_hex = hashlib.sha256(f"{seed}:{fam}".encode("utf-8")).hexdigest()
        rng = random.Random(int(seed_hex, 16))
        chosen = sorted(rng.sample(items, k=per_family), key=lambda x: x["task_id"])
        for entry in chosen:
            selected_tasks.append(
                {
                    **entry,
                    "stratum_size_N_h": stratum_sizes[fam],
                    "stratum_weight": stratum_weights[fam],
                }
            )

    manifest_core: dict[str, Any] = {
        "schema_version": "nomic_stratified_manifest_v1",
        "benchmark": "nomic-ai/aec-bench",
        "seed": seed,
        "per_family": per_family,
        "num_families": len(stratum_sizes),
        "total_upstream_tasks": total_upstream,
        "total_excluded_broken_verifiers": len(excluded_broken_verifiers),
        "total_eligible_tasks": total_eligible,
        "total_selected_tasks": len(selected_tasks),
        "upstream_counts_by_family": upstream_counts_by_family,
        "stratum_sizes": stratum_sizes,
        "stratum_weights": stratum_weights,
        "excluded_broken_verifiers": excluded_broken_verifiers,
        "selected_tasks": selected_tasks,
    }
    digest = hashlib.sha256(
        orjson.dumps(manifest_core, option=orjson.OPT_SORT_KEYS)
    ).hexdigest()
    manifest = {**manifest_core, "manifest_sha256": digest}

    if output_path is not None:
        atomic_write_json(Path(output_path), manifest)
        logger.info(
            "Saved Nomic Stratified Core manifest (%d/%d eligible tasks, %d excluded) -> %s",
            len(selected_tasks),
            total_eligible,
            len(excluded_broken_verifiers),
            output_path,
        )

    return manifest


def load_manifest(path: Path) -> dict[str, Any]:
    """Load a frozen Nomic manifest JSON from disk."""
    return orjson.loads(Path(path).read_bytes())


# ---------------------------------------------------------------------------
# 2. PDF Prefetcher with Retries, Caching, and SHA-256 Verification
# ---------------------------------------------------------------------------


def _safe_rel_dest(dest: str) -> Path:
    """Validate that a manifest `dest` path cannot escape its task PDF directory."""
    rel = Path(dest)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError(f"Unsafe manifest dest path: {dest!r}")
    return rel


def _download_url_with_retries(
    client: httpx.Client,
    url: str,
    dest_path: Path,
    *,
    max_retries: int = 3,
) -> str:
    """Download *url* (or copy local file path) atomically to *dest_path*, returning SHA-256."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if not url.startswith(("http://", "https://")):
        src = Path(url)
        if not src.is_file():
            raise FileNotFoundError(f"Local source PDF not found: {url}")
        data = src.read_bytes()
        atomic_write_bytes(dest_path, data)
        return hashlib.sha256(data).hexdigest()

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        tmp_path = dest_path.parent / f".{dest_path.name}.{uuid.uuid4().hex[:8]}.part"
        try:
            h = hashlib.sha256()
            with client.stream("GET", url, follow_redirects=True) as resp:
                resp.raise_for_status()
                with open(tmp_path, "wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
                            h.update(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())
            os.replace(tmp_path, dest_path)
            return h.hexdigest()
        except Exception as exc:
            last_exc = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(min(2.0 ** (attempt - 1), 8.0))
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_exc}")


def prefetch_manifest_pdfs(
    manifest: dict[str, Any],
    data_dir: Path,
    *,
    timeout_sec: float = 120.0,
    max_retries: int = 3,
    verify_existing: bool = True,
) -> dict[str, Any]:
    """Download all PDFs referenced by *manifest* into `<data_dir>/nomic_pdfs/<task_id>/<dest>`.

    Deduplicates shared upstream URLs via `<data_dir>/nomic_pdfs/_url_cache/` and persists
    SHA-256 digests in `<data_dir>/nomic_pdfs/sha256_manifest.json`.
    """
    pdfs_root = Path(data_dir) / "nomic_pdfs"
    url_cache_dir = pdfs_root / "_url_cache"
    sha_manifest_path = pdfs_root / "sha256_manifest.json"
    pdfs_root.mkdir(parents=True, exist_ok=True)
    url_cache_dir.mkdir(parents=True, exist_ok=True)

    existing_hashes: dict[str, str] = {}
    if sha_manifest_path.exists():
        try:
            loaded = orjson.loads(sha_manifest_path.read_bytes())
            if isinstance(loaded, dict):
                existing_hashes = {str(k): str(v) for k, v in loaded.get("files", {}).items()}
        except Exception:
            existing_hashes = {}

    verified_files: dict[str, str] = dict(existing_hashes)
    downloaded_count = 0
    cached_count = 0
    url_to_cached_file: dict[str, tuple[Path, str]] = {}

    with httpx.Client(timeout=httpx.Timeout(timeout_sec, connect=20.0)) as client:
        for task in manifest.get("selected_tasks", []):
            task_id = str(task["task_id"])
            task_pdf_dir = pdfs_root / task_id
            for file_spec in task.get("files", []):
                key = str(file_spec["key"])
                rel_dest = _safe_rel_dest(str(file_spec["dest"]))
                target_path = task_pdf_dir / rel_dest
                rel_key = target_path.relative_to(pdfs_root).as_posix()

                # Check existing materialized file first
                if target_path.is_file() and target_path.stat().st_size > 0:
                    actual_sha = sha256_file(target_path)
                    expected_sha = verified_files.get(rel_key)
                    if not verify_existing or expected_sha is None or actual_sha == expected_sha:
                        verified_files[rel_key] = actual_sha
                        cached_count += 1
                        continue
                    logger.warning(
                        "SHA-256 mismatch on cached %s (expected %s, got %s); re-downloading",
                        rel_key,
                        expected_sha,
                        actual_sha,
                    )

                # Reuse URL cache if already downloaded
                url_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
                cache_path = url_cache_dir / f"{url_hash}.bin"
                if key in url_to_cached_file:
                    src_cache, file_sha = url_to_cached_file[key]
                elif cache_path.is_file() and cache_path.stat().st_size > 0:
                    src_cache = cache_path
                    file_sha = sha256_file(cache_path)
                    url_to_cached_file[key] = (src_cache, file_sha)
                    cached_count += 1
                else:
                    file_sha = _download_url_with_retries(
                        client, key, cache_path, max_retries=max_retries
                    )
                    src_cache = cache_path
                    url_to_cached_file[key] = (src_cache, file_sha)
                    downloaded_count += 1

                target_path.parent.mkdir(parents=True, exist_ok=True)
                if target_path.exists():
                    target_path.unlink()
                try:
                    os.link(src_cache, target_path)
                except OSError:
                    shutil.copyfile(src_cache, target_path)

                verified_files[rel_key] = file_sha

    report = {
        "schema_version": "nomic_pdf_sha256_v1",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "downloaded_count": downloaded_count,
        "cached_count": cached_count,
        "total_files": len(verified_files),
        "files": verified_files,
    }
    atomic_write_json(sha_manifest_path, report)
    return report


# ---------------------------------------------------------------------------
# 3. VIALS-AA Tool-Call Taxonomy Classifier
# ---------------------------------------------------------------------------

_WRITE_OUTPUT_RE = re.compile(
    r"(?:>>?|\btee\b|\bmv\b|\bcp\b|\btouch\b|write_text|write\(|json\.dump|open\s*\([^)]*['\"][wa])"
    r".*output\.jsonl|output\.jsonl.*(?:['\"][wa]['\"]|\bwrite\b|json\.dump)",
    re.IGNORECASE | re.DOTALL,
)
_CROP_ZOOM_RENDER_RE = re.compile(
    r"\b(?:pdftoppm|pdfimages|mutool\s+draw|get_pixmap|convert|magick|gs)\b|"
    r"\b(?:PIL|Image\.open|\.crop\(|fitz\.Matrix|clip=|save\(['\"][^'\"]*\.(?:png|jpg|jpeg))",
    re.IGNORECASE,
)
_OCR_TEXT_EXTRACT_RE = re.compile(
    r"\b(?:pdftotext|tesseract|pytesseract|easyocr|rapidocr|get_text|extract_text|"
    r"pdfplumber|pypdf|pypdf2|pdfminer|strings)\b",
    re.IGNORECASE,
)
_MEASUREMENT_CALC_RE = re.compile(
    r"\b(?:math\.|numpy|scipy|bc\b|perimeter|distance|hypot|atan2|degrees|radians|"
    r"area\b|scale_factor|dimension|sqft|sq_ft)\b|"
    r"(?:python3?\s+-c\s+['\"][^'\"]*(?:\d+\s*[\+\-\*/]\s*\d+|sum\(|round\())",
    re.IGNORECASE,
)
_FILE_INSPECT_RE = re.compile(
    r"\b(?:ls|ll|pdfinfo|find|cat|head|tail|wc|file|stat|grep|egrep|rg|sed|awk|du|tree|jq|pdfdetach)\b",
    re.IGNORECASE,
)


def classify_tool_call(tool_name: str, arguments: dict[str, Any] | str | None = None) -> str:
    """Classify a Stirrup-protocol tool call into the 7-category VIALS-AA taxonomy.

    Categories:
      - `view_image`
      - `crop_zoom_render`
      - `ocr_text_extract`
      - `measurement_calc`
      - `file_inspect`
      - `answer_write`
      - `commentary_noop`
    """
    name = (tool_name or "").strip().lower()
    if name == "view_image":
        return "view_image"
    if name == "finish":
        return "answer_write"
    if name != "code_exec":
        return "commentary_noop"

    command = ""
    if isinstance(arguments, dict):
        command = str(arguments.get("command", ""))
    elif isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
            command = str(parsed.get("command", "")) if isinstance(parsed, dict) else arguments
        except json.JSONDecodeError:
            command = arguments

    stripped = command.strip()
    if not stripped or stripped.startswith("#"):
        return "commentary_noop"

    if "output.jsonl" in stripped and _WRITE_OUTPUT_RE.search(stripped):
        return "answer_write"
    if _CROP_ZOOM_RENDER_RE.search(stripped):
        return "crop_zoom_render"
    if _OCR_TEXT_EXTRACT_RE.search(stripped):
        return "ocr_text_extract"
    if _MEASUREMENT_CALC_RE.search(stripped):
        return "measurement_calc"
    if _FILE_INSPECT_RE.search(stripped):
        return "file_inspect"
    return "commentary_noop"


# ---------------------------------------------------------------------------
# 4. Strengthened Strict Family-Specific Schema-Valid JSONL Check
# ---------------------------------------------------------------------------

ALLOWED_SUBMITTAL_STATUSES: frozenset[str] = frozenset(
    {"MET", "NOT_MET", "CANNOT_VERIFY", "MET_WITH_NOTE"}
)
NON_EMPTY_STR_SCHEMA_FIELDS: frozenset[str] = frozenset(
    {
        "title",
        "sheet_number",
        "source_pdf",
        "sheet_title",
        "spec_clause",
        "requirement",
        "status",
        "severity",
        "discipline",
    }
)
NUMERIC_INT_SCHEMA_FIELDS: frozenset[str] = frozenset({"page_num"})
_NUMERIC_PAGE_RE = re.compile(r"^\d+$")


def normalize_submittal_status(value: str) -> str:
    """Normalize a submittal-review status string into canonical uppercase underscore form."""
    return re.sub(r"[\s\-]+", "_", value.strip().upper()).strip("_")


def _validate_required_field_value(
    key: str,
    val: Any,
    *,
    family_key: str | None = None,
) -> tuple[bool, str | None]:
    """Validate a single required field value strictly against family schema types."""
    if val is None:
        return False, f"null_{key}"
    # Unconditionally reject nested dicts, lists, and booleans across all required fields
    if isinstance(val, (dict, list, bool)):
        return False, f"invalid_type_{key}_{type(val).__name__}"

    if key in NUMERIC_INT_SCHEMA_FIELDS:
        if isinstance(val, int):
            if val < 0:
                return False, f"negative_{key}"
            return True, None
        if isinstance(val, str):
            stripped = val.strip()
            if _NUMERIC_PAGE_RE.match(stripped):
                return True, None
            return False, f"non_numeric_{key}"
        return False, f"invalid_type_{key}_{type(val).__name__}"

    if key == "status" and (
        family_key == "intraproject/submittal-review" or family_key is None
    ):
        if not isinstance(val, str) or not val.strip():
            return False, f"invalid_type_{key}"
        norm = normalize_submittal_status(val)
        if norm not in ALLOWED_SUBMITTAL_STATUSES:
            return False, f"invalid_submittal_status_{norm}"
        return True, None

    if key in NON_EMPTY_STR_SCHEMA_FIELDS or True:
        if not isinstance(val, str) or not val.strip():
            return False, f"invalid_non_empty_str_{key}"
        return True, None


def validate_output_jsonl_schema(
    output_path: Path,
    required_keys: tuple[str, ...] | list[str],
    *,
    is_clean: bool = False,
    family_key: str | None = None,
) -> tuple[bool, str]:
    """Validate `/workspace/output.jsonl` strictly against the family's required JSONL schema.

    Returns `(is_valid, reason)`.
    - Returns False if `output.jsonl` does not exist.
    - Clean/approved tasks may pass with an empty `output.jsonl` (0 non-empty lines).
    - Non-clean tasks with an empty file fail schema validation.
    - Every non-empty line must be a valid JSON object (`dict`) containing all
      `required_keys` with strictly typed non-empty values:
        * String fields (`title`, `sheet_number`, `source_pdf`, `sheet_title`,
          `spec_clause`, `requirement`, `status`, `severity`, `discipline`): non-empty `str`
        * `page_num`: `int` (non-bool, >= 0) or numeric `str`
        * `status` (submittal-review): normalizes to `{MET, NOT_MET, CANNOT_VERIFY, MET_WITH_NOTE}`
        * Nested dicts, lists, and booleans are strictly rejected.
    """
    if not output_path.is_file():
        return False, "missing_output_jsonl"

    try:
        raw_text = output_path.read_text(encoding="utf-8")
    except OSError as exc:
        return False, f"unreadable_output_jsonl: {exc}"

    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        if is_clean:
            return True, "clean_empty_file"
        return False, "empty_output_jsonl"

    req = tuple(required_keys)
    for idx, line in enumerate(lines, start=1):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            return False, f"line_{idx}_invalid_json: {exc.msg}"
        if not isinstance(obj, dict):
            return False, f"line_{idx}_not_json_object"
        missing = [k for k in req if k not in obj or obj[k] is None]
        if missing:
            return False, f"line_{idx}_missing_keys: {missing}"
        for k in req:
            ok_field, err_code = _validate_required_field_value(
                k, obj[k], family_key=family_key
            )
            if not ok_field:
                return False, f"line_{idx}_{err_code}"

    return True, f"valid_jsonl_{len(lines)}_lines"


# ---------------------------------------------------------------------------
# 5. Enforced Sandbox Isolation (`TrialSandbox`)
# ---------------------------------------------------------------------------

_VIRTUAL_WORKSPACE_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])/workspace(?=/|\s|$|['\";|&<>():,])"
)


def _make_rlimit_preexec(
    *,
    cpu_sec: int = RLIMIT_CPU_SEC,
    as_bytes: int = RLIMIT_AS_BYTES,
    fsize_bytes: int = RLIMIT_FSIZE_BYTES,
    nofile_count: int = RLIMIT_NOFILE_COUNT,
    drop_to_nobody: bool = True,
):
    """Build a subprocess `preexec_fn` enforcing session isolation, rlimits, and UID drop."""

    def _apply_limits() -> None:
        os.setsid()

        def _cap(res_id: int, limit_val: int) -> None:
            try:
                _soft, hard = resource.getrlimit(res_id)
                if hard != resource.RLIM_INFINITY:
                    bounded = min(limit_val, hard)
                else:
                    bounded = limit_val
                resource.setrlimit(res_id, (bounded, bounded))
            except (ValueError, OSError):
                pass

        _cap(resource.RLIMIT_CPU, cpu_sec)
        _cap(resource.RLIMIT_FSIZE, fsize_bytes)
        _cap(resource.RLIMIT_NOFILE, nofile_count)
        _cap(resource.RLIMIT_AS, as_bytes)

        if drop_to_nobody and os.geteuid() == 0:
            try:
                nobody = pwd.getpwnam("nobody")
                uid, gid = nobody.pw_uid, nobody.pw_gid
            except KeyError:
                uid, gid = 65534, 65534
            os.setgroups([])
            os.setgid(gid)
            os.setuid(uid)

    return _apply_limits


class TrialSandbox:
    """Isolated per-trial filesystem and execution sandbox for Review Gate 1 Req #10.

    Layout:
      `<work_root>/trial_<hex>/workspace/`   -> Agent CWD, HOME, writable scratch, read-only `0444` PDFs
      `<work_root>/trial_<hex>/workspace/.tmp` -> Agent TMPDIR
      `<work_root>/driver_<hex>/`            -> Isolated driver directory (`0700`) holding
                                                `gt.json`, `tests/test.sh`, and `logs/verifier/`
                                                (NEVER placed inside `workspace/`!)
    """

    def __init__(
        self,
        *,
        work_root: Path,
        cmd_timeout_sec: float = DEFAULT_CMD_TIMEOUT_SEC,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
        max_image_long_side: int = DEFAULT_MAX_IMAGE_LONG_SIDE,
        use_network_isolation: bool = True,
        require_net_isolation: bool | None = None,
        extra_path: str | None = None,
    ) -> None:
        self._work_root = Path(work_root).resolve()
        self._work_root.mkdir(parents=True, exist_ok=True)
        self.trial_id = uuid.uuid4().hex[:12]
        self._driver_token = uuid.uuid4().hex[:12]

        self.trial_root = self._work_root / f"trial_{self.trial_id}"
        self.workspace_dir = self.trial_root / "workspace"
        self.tmp_dir = self.workspace_dir / ".tmp"
        # Driver directory is a sibling with independent random token and mode 0700
        self.driver_dir = self._work_root / f"driver_{self._driver_token}"
        self.verifier_logs_dir = self.driver_dir / "logs" / "verifier"

        self.cmd_timeout_sec = cmd_timeout_sec
        self.max_output_chars = max_output_chars
        self.max_image_long_side = max_image_long_side
        self.use_network_isolation = use_network_isolation
        self.require_net_isolation = (
            default_require_net_isolation()
            if require_net_isolation is None
            else bool(require_net_isolation)
        )
        self.extra_path = extra_path
        self._use_unshare_net = False
        self.network_isolation_mode = NET_ISOLATION_FALLBACK

        self._started = False
        self._readonly_files: list[Path] = []

    def setup(
        self,
        *,
        input_files: list[tuple[Path, str]],
        needs_sheet_symlink: bool = False,
        test_sh_source: Path | None = None,
        gt_json_source: Path | None = None,
    ) -> None:
        """Materialize isolated workspace + driver directories and copy read-only input PDFs."""
        # Resolve & fail-closed on network isolation BEFORE starting any trial work.
        self._use_unshare_net, self.network_isolation_mode = resolve_network_isolation_mode(
            use_network_isolation=self.use_network_isolation,
            require_net_isolation=self.require_net_isolation,
            drop_to_nobody=True,
        )

        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.driver_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.driver_dir, 0o700)
        if os.geteuid() == 0:
            os.chown(self.driver_dir, 0, 0)
            os.chmod(self.driver_dir, 0o700)
        self.verifier_logs_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.verifier_logs_dir, 0o700)

        # Copy gt.json and tests/test.sh strictly into isolated driver_dir (NEVER workspace!)
        if test_sh_source is not None and test_sh_source.is_file():
            dst_test = self.driver_dir / "test.sh"
            shutil.copyfile(test_sh_source, dst_test)
            os.chmod(dst_test, 0o700)
        if gt_json_source is not None and gt_json_source.is_file():
            dst_gt = self.driver_dir / "gt.json"
            shutil.copyfile(gt_json_source, dst_gt)
            os.chmod(dst_gt, 0o600)

        # Copy task input PDFs into workspace with chmod 0444 (read-only)
        first_pdf_rel: Path | None = None
        for src_path, dest_rel_str in input_files:
            rel_dest = _safe_rel_dest(dest_rel_str)
            dst_path = self.workspace_dir / rel_dest
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_path, dst_path)
            os.chmod(dst_path, 0o444)
            self._readonly_files.append(dst_path)
            if first_pdf_rel is None and dst_path.suffix.lower() == ".pdf":
                first_pdf_rel = rel_dest

        # For detail-technical-review (or tasks mentioning /workspace/sheet.pdf), create symlink
        if needs_sheet_symlink and first_pdf_rel is not None:
            sheet_link = self.workspace_dir / "sheet.pdf"
            if not sheet_link.exists() and not sheet_link.is_symlink():
                os.symlink(first_pdf_rel.as_posix(), sheet_link)

        # If running as root inside a K8s pod, let `nobody` traverse trial_root and write
        # workspace & .tmp while read-only input PDFs remain root-owned 0444 and driver_dir
        # stays strictly root-owned 0700 (inaccessible to `nobody`).
        if os.geteuid() == 0:
            try:
                nobody = pwd.getpwnam("nobody")
                uid, gid = nobody.pw_uid, nobody.pw_gid
            except KeyError:
                uid, gid = 65534, 65534
            os.chown(self.driver_dir, 0, 0)
            os.chmod(self.driver_dir, 0o700)
            os.chmod(self.trial_root, 0o755)
            os.chown(self.workspace_dir, uid, gid)
            os.chown(self.tmp_dir, uid, gid)
            os.chmod(self.workspace_dir, 0o755)
            os.chmod(self.tmp_dir, 0o755)
            for p in self._readonly_files:
                cur = p.parent
                while cur != self.workspace_dir and cur != cur.parent:
                    os.chmod(cur, 0o755)
                    cur = cur.parent

        self._started = True

    def cleanup(self) -> None:
        """Remove the isolated trial workspace and driver directory safely."""
        for p in self._readonly_files:
            if p.exists():
                try:
                    os.chmod(p, 0o644)
                except OSError:
                    pass
        shutil.rmtree(self.trial_root, ignore_errors=True)
        shutil.rmtree(self.driver_dir, ignore_errors=True)
        self._started = False

    def stripped_env(self) -> dict[str, str]:
        """Return a minimal stripped environment with ZERO cloud/K8s/API variables."""
        path_val = STRIPPED_PATH
        if self.extra_path:
            path_val = f"{self.extra_path}:{STRIPPED_PATH}"
        return {
            "PATH": path_val,
            "HOME": str(self.workspace_dir),
            "TMPDIR": str(self.tmp_dir),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }

    def resolve_workspace_path(self, raw_path: str) -> Path:
        """Resolve a relative or virtual `/workspace/...` path strictly inside `workspace_dir`.

        Blocks any path traversal (`..`, absolute escape, or symlink escaping workspace).
        """
        if not raw_path or not isinstance(raw_path, str):
            raise ValueError("Path must be a non-empty string")
        cleaned = raw_path.strip()
        ws_real = self.workspace_dir.resolve()

        if cleaned == "/workspace":
            candidate = ws_real
        elif cleaned.startswith("/workspace/"):
            candidate = ws_real / cleaned[len("/workspace/"):]
        else:
            p = Path(cleaned)
            candidate = p if p.is_absolute() else (ws_real / p)

        resolved = candidate.resolve()
        try:
            resolved.relative_to(ws_real)
        except ValueError as exc:
            raise PermissionError(
                f"Path traversal blocked: {raw_path!r} resolves outside /workspace"
            ) from exc
        return resolved

    def _rewrite_command_paths(self, command: str) -> str:
        """Translate virtual `/workspace` references in shell commands to `self.workspace_dir`."""
        ws_str = str(self.workspace_dir.resolve())
        return _VIRTUAL_WORKSPACE_RE.sub(lambda _m: ws_str, command)

    async def code_exec(self, command: str, *, timeout_sec: float | None = None) -> dict[str, Any]:
        """Run a bash command inside the sandboxed workspace with rlimits & stripped env."""
        if not self._started:
            raise RuntimeError("TrialSandbox must be set up before calling code_exec")
        if not isinstance(command, str) or not command.strip():
            return {"exit_code": 1, "stdout": "", "stderr": "Empty command", "duration_ms": 0.0}

        # Reject explicit references to the isolated driver directory
        driver_str = str(self.driver_dir.resolve())
        if driver_str in command or f"driver_{self._driver_token}" in command:
            return {
                "exit_code": 126,
                "stdout": "",
                "stderr": "Access to isolated driver directory is blocked.",
                "duration_ms": 0.0,
            }

        rewritten = self._rewrite_command_paths(command)
        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        if self._use_unshare_net and is_root:
            # Create isolated net+pid namespaces as root (CAP_SYS_ADMIN), then drop to nobody inside.
            if shutil.which("setpriv"):
                argv = [
                    "unshare", "--net", "--pid", "--fork", "--kill-child",
                    "setpriv", "--reuid=65534", "--regid=65534", "--clear-groups",
                    "bash", "-c", rewritten,
                ]
            else:
                argv = ["unshare", "--net", "--pid", "--fork", "--kill-child", "bash", "-c", rewritten]
            drop_preexec = False
        elif self._use_unshare_net:
            argv = ["unshare", "--net", "--pid", "--fork", "--kill-child", "bash", "-c", rewritten]
            drop_preexec = True
        else:
            argv = ["bash", "-c", rewritten]
            drop_preexec = True

        t0 = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(self.workspace_dir),
            env=self.stripped_env(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            preexec_fn=_make_rlimit_preexec(drop_to_nobody=drop_preexec),
        )
        timed_out = False
        stdout_b = b""
        stderr_b = b""
        exit_code = 1
        eff_timeout = self.cmd_timeout_sec if timeout_sec is None else max(0.5, float(timeout_sec))
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=eff_timeout
            )
            exit_code = int(proc.returncode or 0)
        except asyncio.TimeoutError:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            except Exception:
                stdout_b, stderr_b = b"", b""
            exit_code = 124
        finally:
            # Issue #4: Always terminate the ENTIRE child process group immediately
            # after EVERY command completes (even on exit code 0!) so zero background
            # children can outlive code_exec or mutate /workspace/output.jsonl during grading.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                pass
            if proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    pass

        duration_ms = (time.perf_counter() - t0) * 1000.0
        stdout_text = truncate_head_tail(
            stdout_b.decode("utf-8", errors="replace"), self.max_output_chars
        )
        stderr_text = truncate_head_tail(
            stderr_b.decode("utf-8", errors="replace"), self.max_output_chars
        )
        if timed_out:
            stderr_text = (
                f"Command timed out after {self.cmd_timeout_sec:.0f}s.\n{stderr_text}".strip()
            )

        return {
            "exit_code": exit_code,
            "stdout": stdout_text,
            "stderr": stderr_text,
            "duration_ms": round(duration_ms, 2),
            "timed_out": timed_out,
        }

    def view_image(self, path: str) -> dict[str, Any]:
        """Load an image inside `/workspace`, resize to `max_long_side=1600`, return data URI block.

        Strictly blocks path traversal outside `workspace_dir`.
        """
        if not self._started:
            raise RuntimeError("TrialSandbox must be set up before calling view_image")

        resolved = self.resolve_workspace_path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Image not found inside /workspace: {path}")
        if resolved.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image file extension: {resolved.suffix}")

        with Image.open(resolved) as img:
            orig_w, orig_h = img.size
            work = img.convert("RGB") if img.mode not in ("RGB", "RGBA", "L") else img.copy()
            long_side = max(work.size)
            resized = False
            if long_side > self.max_image_long_side:
                scale = self.max_image_long_side / float(long_side)
                new_size = (max(1, int(round(work.width * scale))), max(1, int(round(work.height * scale))))
                work = work.resize(new_size, Image.Resampling.LANCZOS)
                resized = True

            buf = io.BytesIO()
            work.save(buf, format="PNG", optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            final_w, final_h = work.size

        return {
            "content_block": {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            },
            "path": path,
            "original_size": [orig_w, orig_h],
            "returned_size": [final_w, final_h],
            "resized": resized,
        }


# ---------------------------------------------------------------------------
# 6. Clean Post-Agent Verifier Execution
# ---------------------------------------------------------------------------


def run_post_agent_verifier(
    sandbox: TrialSandbox,
    *,
    required_keys: tuple[str, ...] | list[str],
    is_clean: bool = False,
    family_key: str | None = None,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Execute the task's isolated upstream `tests/test.sh` after the agent finishes.

    Copies `/workspace/output.jsonl` out of the agent workspace into a separate
    driver-owned (`0700`) staging directory BEFORE running `test.sh` or schema
    validation so neither symlink escapes nor late workspace mutations can affect
    grading. Computes:
      - `native_reward`: float in [0.0, 1.0] from `reward.json`
      - `binary_pass`: strict `native_reward == 1.0`
      - `schema_valid`: whether staged `output.jsonl` satisfies the strict family JSONL schema
      - `schema_valid_reward`: `native_reward` if `schema_valid` else `0.0`
    """
    test_sh = sandbox.driver_dir / "test.sh"
    if not test_sh.is_file():
        raise FileNotFoundError(f"Verifier script not staged in driver_dir: {test_sh}")

    sandbox.verifier_logs_dir.mkdir(parents=True, exist_ok=True)
    reward_file = sandbox.verifier_logs_dir / "reward.json"
    if reward_file.exists():
        reward_file.unlink()

    # Copy /workspace/output.jsonl into an isolated driver-owned staging temp dir BEFORE grading.
    verifier_staging_dir = sandbox.driver_dir / f"verifier_staging_{uuid.uuid4().hex[:8]}"
    verifier_staging_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(verifier_staging_dir, 0o700)
    if os.geteuid() == 0:
        os.chown(verifier_staging_dir, 0, 0)
        os.chmod(verifier_staging_dir, 0o700)

    staged_output = verifier_staging_dir / "output.jsonl"
    raw_output = sandbox.workspace_dir / "output.jsonl"
    symlink_escape_blocked = False
    if raw_output.exists() or raw_output.is_symlink():
        try:
            resolved_out = sandbox.resolve_workspace_path("output.jsonl")
            if resolved_out.is_file():
                shutil.copyfile(resolved_out, staged_output)
                os.chmod(staged_output, 0o600)
        except PermissionError:
            symlink_escape_blocked = True

    staged_ws_str = str(verifier_staging_dir.resolve())
    logs_str = str(sandbox.verifier_logs_dir.resolve())

    script_text = test_sh.read_text(encoding="utf-8", errors="replace")
    rewritten = script_text.replace("/logs/verifier", logs_str).replace("/workspace", staged_ws_str)
    run_script = sandbox.driver_dir / "run_verifier.sh"
    run_script.write_text(rewritten, encoding="utf-8")
    os.chmod(run_script, 0o700)

    verifier_stdout = ""
    verifier_stderr = ""
    verifier_rc = -1
    try:
        proc = subprocess.run(
            ["bash", str(run_script)],
            cwd=str(sandbox.driver_dir),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        verifier_stdout = truncate_head_tail(proc.stdout, 4000)
        verifier_stderr = truncate_head_tail(proc.stderr, 4000)
        verifier_rc = proc.returncode
    except subprocess.TimeoutExpired:
        verifier_stderr = f"Verifier timed out after {timeout_sec:.0f}s"
        verifier_rc = 124

    native_reward = 0.0
    reward_parse_ok = False
    if reward_file.is_file():
        try:
            parsed = json.loads(reward_file.read_text(encoding="utf-8"))
            raw_val = float(parsed.get("reward", 0.0))
            native_reward = max(0.0, min(1.0, raw_val))
            reward_parse_ok = True
        except Exception as exc:
            verifier_stderr = f"{verifier_stderr}\nFailed parsing reward.json: {exc}".strip()

    binary_pass = bool(native_reward >= 1.0 - 1e-9)
    if symlink_escape_blocked:
        schema_valid, schema_reason = False, "output_jsonl_symlink_escape_blocked"
    else:
        schema_valid, schema_reason = validate_output_jsonl_schema(
            staged_output, required_keys, is_clean=is_clean, family_key=family_key
        )
    schema_valid_reward = native_reward if schema_valid else 0.0
    schema_binary_pass = bool(schema_valid_reward >= 1.0 - 1e-9)

    shutil.rmtree(verifier_staging_dir, ignore_errors=True)

    return {
        "native_reward": round(native_reward, 6),
        "binary_pass": binary_pass,
        "schema_valid": schema_valid,
        "schema_reason": schema_reason,
        "schema_valid_reward": round(schema_valid_reward, 6),
        "schema_binary_pass": schema_binary_pass,
        "reward_parse_ok": reward_parse_ok,
        "verifier_returncode": verifier_rc,
        "verifier_stdout": verifier_stdout,
        "verifier_stderr": verifier_stderr,
    }


# ---------------------------------------------------------------------------
# 7. Pinned Stirrup-Protocol Constant Agent Harness (`NomicStirrupAgent`)
# ---------------------------------------------------------------------------


def _estimate_message_tokens(messages: list[dict[str, Any]]) -> int:
    """Fast deterministic token estimator (~4 chars/token, ~1200 tokens/image)."""
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += max(1, len(content) // 4)
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    total += max(1, len(str(block.get("text", ""))) // 4)
                elif btype == "image_url":
                    total += 1200
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            total += max(1, len(json.dumps(tool_calls)) // 4)
    return total


def _sanitize_messages_for_trace(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deep-copy messages for `turns.jsonl` & replay snapshots preserving exact OpenAI wire structure."""
    out: list[dict[str, Any]] = []
    for m in messages:
        rec: dict[str, Any] = {"role": m["role"]}
        if "content" in m:
            rec["content"] = copy.deepcopy(m["content"])
        if m.get("name") is not None:
            rec["name"] = m["name"]
        if m.get("tool_calls") is not None:
            rec["tool_calls"] = copy.deepcopy(m["tool_calls"])
        if m.get("tool_call_id") is not None:
            rec["tool_call_id"] = m["tool_call_id"]
        out.append(rec)
    return out


def _compact_history(
    messages: list[dict[str, Any]],
    *,
    workspace_dir: Path,
    turn_idx: int,
    keep_recent: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically compact middle turns when context crosses 70% of max_model_len.

    Preserves system prompt, original user instruction, a concise summary of earlier
    commands/observations and current `/workspace/output.jsonl` status, and the last
    `keep_recent` messages (dropping older base64 images).
    """
    if len(messages) <= 2 + keep_recent:
        return messages, {"compacted": False, "dropped_messages": 0}

    prefix = messages[:2]
    middle = messages[2:-keep_recent]
    tail = messages[-keep_recent:]

    # Ensure tail does not start with an orphaned role="tool" message
    while tail and tail[0].get("role") == "tool":
        middle.append(tail.pop(0))

    cmd_summaries: list[str] = []
    img_summaries: list[str] = []
    for m in middle:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            fname = fn.get("name", "")
            fargs = fn.get("arguments", "")
            if fname == "code_exec":
                cmd_summaries.append(f"code_exec({str(fargs)[:140]})")
            elif fname == "view_image":
                img_summaries.append(f"view_image({str(fargs)[:120]})")

    output_jsonl = workspace_dir / "output.jsonl"
    out_lines = 0
    if output_jsonl.is_file():
        out_lines = sum(
            1 for ln in output_jsonl.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()
        )

    summary_lines = [
        f"[Context compacted at turn {turn_idx} after reaching 70% of max_model_len]",
        f"Earlier messages summarized: {len(middle)}.",
        f"Current /workspace/output.jsonl non-empty line count: {out_lines}.",
    ]
    if cmd_summaries:
        summary_lines.append("Recent shell calls: " + "; ".join(cmd_summaries[-8:]))
    if img_summaries:
        summary_lines.append("Images viewed earlier: " + "; ".join(img_summaries[-6:]))
    summary_lines.append("Continue from your current workspace state and call finish when ready.")

    compacted_msg = {"role": "user", "content": "\n".join(summary_lines)}
    new_messages = [*prefix, compacted_msg, *tail]
    meta = {
        "compacted": True,
        "dropped_messages": len(middle),
        "before_messages": len(messages),
        "after_messages": len(new_messages),
    }
    return new_messages, meta


@dataclasses.dataclass
class AgentConfig:
    """Configuration for `NomicStirrupAgent` (pinned Stirrup-protocol constant agent harness)."""

    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "default"
    api_key: str = "EMPTY"
    max_turns: int = DEFAULT_MAX_TURNS
    trial_timeout_sec: float = DEFAULT_TRIAL_TIMEOUT_SEC
    cmd_timeout_sec: float = DEFAULT_CMD_TIMEOUT_SEC
    max_model_len: int = DEFAULT_MAX_MODEL_LEN
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS
    compaction_fraction: float = DEFAULT_COMPACTION_FRACTION
    temperature: float = 0.6
    top_p: float | None = 0.95
    top_k: int | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    enable_thinking: bool | None = None
    send_chat_template_kwargs: bool = True
    chat_template_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
    max_image_long_side: int = DEFAULT_MAX_IMAGE_LONG_SIDE
    request_timeout_sec: float = 180.0
    use_network_isolation: bool = True
    require_net_isolation: bool | None = None
    extra_body: dict[str, Any] = dataclasses.field(default_factory=dict)
    extra_path: str | None = None
    image_in_user_message: bool = True

    def sampling_request_fields(self) -> dict[str, Any]:
        """Serialize complete sampling configuration for `/v1/chat/completions`."""
        ctk = dict(self.chat_template_kwargs) if self.send_chat_template_kwargs else {}
        if self.send_chat_template_kwargs and self.enable_thinking is not None and "enable_thinking" not in ctk:
            ctk["enable_thinking"] = bool(self.enable_thinking)
        resolved = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "presence_penalty": self.presence_penalty,
            "repetition_penalty": self.repetition_penalty,
            "max_tokens": self.max_completion_tokens,
            "chat_template_kwargs": ctk,
            "extra_body": self.extra_body,
        }
        return build_sampling_request_fields(resolved)

    @classmethod
    def from_sampling_config(
        cls,
        sampling: Mapping[str, Any],
        **kwargs: Any,
    ) -> "AgentConfig":
        """Construct an `AgentConfig` populated with complete resolved recipe sampling config."""
        cfg_kwargs = dict(kwargs)
        cfg_kwargs.setdefault("temperature", float(sampling.get("temperature", 0.6)))
        if sampling.get("top_p") is not None:
            cfg_kwargs.setdefault("top_p", float(sampling["top_p"]))
        if sampling.get("top_k") is not None:
            cfg_kwargs.setdefault("top_k", int(sampling["top_k"]))
        if sampling.get("presence_penalty") is not None:
            cfg_kwargs.setdefault("presence_penalty", float(sampling["presence_penalty"]))
        if sampling.get("repetition_penalty") is not None:
            cfg_kwargs.setdefault("repetition_penalty", float(sampling["repetition_penalty"]))
        if sampling.get("max_tokens") is not None:
            # Cap per-turn completion budget in multi-turn agentic loops so a single turn
            # cannot starve context history while giving thinking models 6144 tokens per tool turn.
            turn_cap = 6144 if sampling.get("enable_thinking") else 4096
            cfg_kwargs.setdefault("max_completion_tokens", min(int(sampling["max_tokens"]), turn_cap))
        if sampling.get("enable_thinking") is not None:
            cfg_kwargs.setdefault("enable_thinking", bool(sampling["enable_thinking"]))
        if sampling.get("send_chat_template_kwargs") is not None:
            cfg_kwargs.setdefault("send_chat_template_kwargs", bool(sampling["send_chat_template_kwargs"]))
        if isinstance(sampling.get("chat_template_kwargs"), Mapping):
            cfg_kwargs.setdefault("chat_template_kwargs", dict(sampling["chat_template_kwargs"]))
        if isinstance(sampling.get("extra_body"), Mapping):
            cfg_kwargs.setdefault("extra_body", copy.deepcopy(dict(sampling["extra_body"])))
        if cfg_kwargs.get("extra_path") is None:
            exe_dir = str(Path(sys.executable).resolve().parent)
            if exe_dir not in ("/usr/bin", "/bin", "/usr/local/bin"):
                cfg_kwargs["extra_path"] = exe_dir
        return cls(**cfg_kwargs)


class NomicStirrupAgent:
    """Pinned `Stirrup`-protocol constant agent harness (`evals/nomic_aec.py`) for Nomic AEC-Bench.

    Mirrors `ArtificialAnalysis/Stirrup`'s 3-tool (`code_exec`, `view_image`, `finish`) and
    70%-compaction contract inside our self-contained fail-closed sandbox (does not import the
    upstream PyPI `stirrup` wheel). Strictly sends `tool_choice: "auto"` to an OpenAI-compatible
    vLLM endpoint with ZERO prompt-mode rescue hacks, enforcing 30 turns, 600s wall-clock cap,
    and `aa-agentperf-local`-compatible `turns.jsonl` + full-snapshot `replay_trajectories.jsonl`
    recording.
    """

    def __init__(self, config: AgentConfig) -> None:
        self.config = config

    async def _call_model(
        self,
        client: httpx.AsyncClient,
        messages: list[dict[str, Any]],
        *,
        seed: int,
        remaining_timeout: float,
    ) -> tuple[dict[str, Any], float]:
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        sampling_fields = self.config.sampling_request_fields()
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "tools": STIRRUP_TOOL_DEFINITIONS,
            "tool_choice": "auto",
            "seed": seed,
            **sampling_fields,
        }
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        timeout = max(5.0, min(self.config.request_timeout_sec, remaining_timeout))
        t0 = time.perf_counter()
        resp = await client.post(url, json=payload, headers=headers, timeout=timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        return resp.json(), elapsed_ms

    async def run_trial(
        self,
        *,
        task_id: str,
        instruction: str,
        sandbox: TrialSandbox,
        seed: int,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Run one complete multi-turn Stirrup-protocol trial inside an already-prepared *sandbox*.

        Returns a dict containing trial telemetry, taxonomy counts, `turns` (list of
        `aa-agentperf-local`-compatible TraceRow dicts), and completion reason.
        """
        owns_client = client is None
        http_client = client or httpx.AsyncClient()

        conversation_id = f"{task_id}:s{seed}"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": STIRRUP_SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ]

        turns_rows: list[dict[str, Any]] = []
        taxonomy_counts: Counter[str] = Counter()
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_reasoning_tokens = 0
        compaction_count = 0
        malformed_tool_calls = 0
        consecutive_noop_turns = 0
        api_requests_attempted = 0
        transport_error_count = 0
        is_transport_error = False
        last_http_status: int | None = None
        last_total_tokens = _estimate_message_tokens(messages)
        stop_reason = "max_turns"
        finish_summary: str | None = None
        error_detail: str | None = None

        trial_start = time.perf_counter()
        deadline = trial_start + self.config.trial_timeout_sec

        try:
            for turn_idx in range(self.config.max_turns):
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    stop_reason = "wall_clock_timeout"
                    break

                # Context compaction check at 70% of max_model_len
                compaction_applied = False
                compaction_meta: dict[str, Any] = {}
                threshold_tokens = int(self.config.max_model_len * self.config.compaction_fraction)
                est_tokens = max(last_total_tokens, _estimate_message_tokens(messages))
                if est_tokens >= threshold_tokens and len(messages) > 6:
                    messages, compaction_meta = _compact_history(
                        messages,
                        workspace_dir=sandbox.workspace_dir,
                        turn_idx=turn_idx,
                    )
                    if compaction_meta.get("compacted"):
                        compaction_applied = True
                        compaction_count += 1
                        last_total_tokens = _estimate_message_tokens(messages)

                request_snapshot = _sanitize_messages_for_trace(messages)

                api_requests_attempted += 1
                try:
                    response_json, model_ms = await self._call_model(
                        http_client, messages, seed=seed, remaining_timeout=remaining
                    )
                except httpx.TimeoutException as exc:
                    # Distinguish legitimate per-trial wall-clock budget expiry on a healthy
                    # server (turn_idx > 0 and trial deadline reached) from a real transport crash.
                    if turn_idx > 0 and not isinstance(exc, httpx.ConnectTimeout) and (deadline - time.perf_counter()) <= 2.5:
                        stop_reason = "wall_clock_timeout"
                        error_detail = None
                        is_transport_error = False
                    else:
                        stop_reason = "request_timeout"
                        error_detail = f"{type(exc).__name__}: {exc}"
                        is_transport_error = True
                        transport_error_count += 1
                    break
                except httpx.TransportError as exc:
                    stop_reason = "api_error"
                    error_detail = f"{type(exc).__name__}: {exc}"
                    is_transport_error = True
                    transport_error_count += 1
                    break
                except httpx.HTTPStatusError as exc:
                    stop_reason = "api_error"
                    last_http_status = exc.response.status_code
                    error_detail = f"HTTP {last_http_status}: {exc.response.text[:300]}"
                    if last_http_status == 429 or 500 <= last_http_status < 600:
                        is_transport_error = True
                        transport_error_count += 1
                    break
                except Exception as exc:
                    stop_reason = "api_error"
                    error_detail = f"{type(exc).__name__}: {exc}"
                    break

                choices = response_json.get("choices") or []
                if not choices:
                    stop_reason = "empty_choices"
                    break

                choice = choices[0]
                finish_reason = str(choice.get("finish_reason") or "")
                msg = choice.get("message") or {}
                usage = response_json.get("usage") or {}

                prompt_tok = int(usage.get("prompt_tokens") or 0)
                comp_tok = int(usage.get("completion_tokens") or 0)
                total_tok = int(usage.get("total_tokens") or (prompt_tok + comp_tok))
                details = usage.get("completion_tokens_details") or {}
                reasoning_tok = int(details.get("reasoning_tokens") or 0)

                total_prompt_tokens += prompt_tok
                total_completion_tokens += comp_tok
                total_reasoning_tokens += reasoning_tok
                if total_tok > 0:
                    last_total_tokens = total_tok
                else:
                    last_total_tokens = _estimate_message_tokens(messages) + max(1, comp_tok)

                assistant_content = msg.get("content")
                raw_tool_calls = msg.get("tool_calls") or []

                # Append exact assistant turn to conversation
                assistant_msg: dict[str, Any] = {"role": "assistant"}
                if assistant_content is not None:
                    assistant_msg["content"] = assistant_content
                if raw_tool_calls:
                    assistant_msg["tool_calls"] = raw_tool_calls
                messages.append(assistant_msg)

                recorded_tool_calls: list[dict[str, Any]] = []
                turn_taxonomy: Counter[str] = Counter()
                tool_delay_ms_sum = 0.0
                finished_now = False
                timed_out_in_tools = False

                if not raw_tool_calls:
                    # Strictly NO prompt-mode rescue parsing! Log commentary_noop cleanly.
                    taxonomy_counts["commentary_noop"] += 1
                    turn_taxonomy["commentary_noop"] += 1
                    consecutive_noop_turns += 1
                else:
                    consecutive_noop_turns = 0
                    deferred_image_blocks: list[tuple[str, str, dict[str, Any]]] = []

                    for action_idx, tc in enumerate(raw_tool_calls):
                        remaining_tool = deadline - time.perf_counter()
                        if remaining_tool <= 0:
                            stop_reason = "wall_clock_timeout"
                            timed_out_in_tools = True
                            break
                        tc_id = str(tc.get("id") or f"call_{turn_idx}_{action_idx}")
                        fn = tc.get("function") or {}
                        fn_name = str(fn.get("name") or "")
                        raw_args = fn.get("arguments")

                        parsed_args: dict[str, Any] | None = None
                        parse_error: str | None = None
                        if isinstance(raw_args, dict):
                            parsed_args = raw_args
                        elif isinstance(raw_args, str):
                            try:
                                loaded = json.loads(raw_args) if raw_args.strip() else {}
                                if isinstance(loaded, dict):
                                    parsed_args = loaded
                                else:
                                    parse_error = "Tool arguments JSON must be an object."
                            except json.JSONDecodeError as exc:
                                parse_error = f"Malformed tool arguments JSON: {exc.msg}"
                        else:
                            parsed_args = {}

                        category = classify_tool_call(fn_name, parsed_args if parsed_args is not None else str(raw_args))
                        taxonomy_counts[category] += 1
                        turn_taxonomy[category] += 1

                        if parse_error is not None or parsed_args is None:
                            malformed_tool_calls += 1
                            tool_content: Any = f"Error: {parse_error}"
                            tool_ms = 0.0
                            rc: int | None = 1
                            action_obj: dict[str, Any] = {"name": fn_name, "raw_arguments": str(raw_args)}
                        elif fn_name == "code_exec":
                            cmd = str(parsed_args.get("command", ""))
                            res = await sandbox.code_exec(
                                cmd,
                                timeout_sec=max(1.0, min(self.config.cmd_timeout_sec, remaining_tool)),
                            )
                            tool_ms = float(res.get("duration_ms", 0.0))
                            rc = int(res.get("exit_code", 0))
                            tool_content = (
                                f"<exit_code>{rc}</exit_code>\n"
                                f"<stdout>\n{res['stdout']}\n</stdout>\n"
                                f"<stderr>\n{res['stderr']}\n</stderr>"
                            )
                            action_obj = {"name": "code_exec", "command": cmd}
                        elif fn_name == "view_image":
                            img_path = str(parsed_args.get("path", ""))
                            t_img = time.perf_counter()
                            try:
                                img_res = sandbox.view_image(img_path)
                                tool_ms = round((time.perf_counter() - t_img) * 1000.0, 2)
                                rc = 0
                                info_txt = (
                                    f"Loaded image '{img_path}' "
                                    f"({img_res['returned_size'][0]}x{img_res['returned_size'][1]}"
                                    f"{', resized' if img_res['resized'] else ''})."
                                )
                                if self.config.image_in_user_message:
                                    tool_content = f"{info_txt} Image attached in the following user message."
                                    deferred_image_blocks.append(
                                        (tc_id, img_path, img_res["content_block"])
                                    )
                                else:
                                    tool_content = [
                                        {"type": "text", "text": info_txt},
                                        img_res["content_block"],
                                    ]
                            except (
                                PermissionError,
                                FileNotFoundError,
                                ValueError,
                                OSError,
                                Image.DecompressionBombError,
                            ) as exc:
                                tool_ms = round((time.perf_counter() - t_img) * 1000.0, 2)
                                rc = 1
                                tool_content = (
                                    f"Error viewing image '{img_path}': {exc}. "
                                    "If this image is very large, re-render at <=150 DPI or crop a smaller region."
                                )
                            action_obj = {"name": "view_image", "path": img_path}
                        elif fn_name == "finish":
                            tool_ms = 0.0
                            rc = 0
                            finish_summary = str(parsed_args.get("summary", ""))
                            tool_content = "Task marked finished."
                            action_obj = {"name": "finish", "summary": finish_summary}
                            finished_now = True
                        else:
                            malformed_tool_calls += 1
                            tool_ms = 0.0
                            rc = 1
                            tool_content = f"Error: unknown tool '{fn_name}'."
                            action_obj = {"name": fn_name, "arguments": parsed_args}

                        tool_delay_ms_sum += tool_ms
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "name": fn_name,
                                "content": tool_content,
                            }
                        )
                        recorded_tool_calls.append(
                            {
                                "duration_ms": round(tool_ms, 2),
                                "action_index": action_idx,
                                "step": turn_idx,
                                "recorded_returncode": rc,
                                "tool_call_id": tc_id,
                                "tool_name": fn_name,
                                "action": action_obj,
                                "taxonomy": category,
                            }
                        )

                    for tc_id, img_path, img_block in deferred_image_blocks:
                        messages.append(
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": f"Here is the image for tool call {tc_id} ({img_path}):",
                                    },
                                    img_block,
                                ],
                            }
                        )

                # Record aa-agentperf-local compatible TraceRow
                turns_rows.append(
                    {
                        "version": 1,
                        "turn_id": f"{conversation_id}:{turn_idx:04d}",
                        "task_id": task_id,
                        "conversation_id": conversation_id,
                        "conversation_idx": turn_idx,
                        "messages": request_snapshot,
                        "tools": STIRRUP_TOOL_DEFINITIONS,
                        "target_output_tokens": comp_tok if comp_tok > 0 else None,
                        "max_output_tokens": self.config.max_completion_tokens,
                        "recorded_prompt_tokens": prompt_tok,
                        "recorded_completion_tokens": comp_tok,
                        "recorded_total_tokens": total_tok,
                        "recorded_model_duration_ms": round(model_ms, 2),
                        "simulated_tool_delay_ms_after": round(tool_delay_ms_sum, 2),
                        "recorded_tool_calls_after": recorded_tool_calls,
                        "compaction_applied": compaction_applied,
                        "compaction_meta": compaction_meta if compaction_applied else None,
                        "finish_reason": finish_reason,
                        "reasoning_tokens": reasoning_tok,
                        "tool_taxonomy_counts": dict(turn_taxonomy),
                    }
                )

                if finished_now:
                    stop_reason = "finish_tool"
                    break
                if timed_out_in_tools:
                    break

                if not raw_tool_calls:
                    if consecutive_noop_turns >= 3:
                        stop_reason = "no_tool_calls"
                        break
                    turns_left = self.config.max_turns - (turn_idx + 1)
                    if turns_left > 0:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Please use code_exec or view_image to inspect the documents, "
                                    f"write /workspace/output.jsonl, and call finish. "
                                    f"({turns_left} turns remaining.)"
                                ),
                            }
                        )
                elif turn_idx == self.config.max_turns - 2:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "This is the final turn. Ensure /workspace/output.jsonl is written "
                                "and call the finish tool now."
                            ),
                        }
                    )
        finally:
            if owns_client:
                await http_client.aclose()

        elapsed_sec = time.perf_counter() - trial_start
        return {
            "task_id": task_id,
            "seed": seed,
            "conversation_id": conversation_id,
            "turns_used": len(turns_rows),
            "stop_reason": stop_reason,
            "finish_summary": finish_summary,
            "error_detail": error_detail,
            "is_transport_error": is_transport_error,
            "http_status": last_http_status,
            "api_requests_attempted": api_requests_attempted,
            "transport_error_count": transport_error_count,
            "elapsed_sec": round(elapsed_sec, 3),
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_reasoning_tokens": total_reasoning_tokens,
            "compaction_count": compaction_count,
            "malformed_tool_calls": malformed_tool_calls,
            "tool_taxonomy_counts": {k: int(taxonomy_counts.get(k, 0)) for k in TOOL_TAXONOMY},
            "turns": turns_rows,
        }


# ---------------------------------------------------------------------------
# 8. Statistical Aggregation & Stratified Cluster Bootstrap CIs
# ---------------------------------------------------------------------------


def stratified_cluster_bootstrap_ci(
    by_family_task_scores: dict[str, list[float]],
    weights: dict[str, float],
    *,
    n_resamples: int = 10_000,
    seed: int = 20261129,
) -> dict[str, float]:
    """Compute paired stratified task-cluster bootstrap 95% CI for weighted score."""
    families = sorted(f for f, vals in by_family_task_scores.items() if vals)
    if not families:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_resamples": n_resamples}

    raw_w = np.array([float(weights.get(f, 0.0)) for f in families], dtype=np.float64)
    w_sum = float(raw_w.sum())
    norm_w = raw_w / w_sum if w_sum > 0 else np.full(len(families), 1.0 / len(families))

    arrays = [np.asarray(by_family_task_scores[f], dtype=np.float64) for f in families]
    point_est = float(sum(norm_w[i] * float(arrays[i].mean()) for i in range(len(families))))

    rng = np.random.default_rng(seed)
    boot_totals = np.zeros(n_resamples, dtype=np.float64)
    for i, arr in enumerate(arrays):
        idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
        boot_totals += norm_w[i] * arr[idx].mean(axis=1)

    ci_low, ci_high = np.percentile(boot_totals, [2.5, 97.5])
    return {
        "mean": round(point_est, 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "n_resamples": n_resamples,
    }


def aggregate_nomic_results(
    trial_records: list[dict[str, Any]],
    manifest: dict[str, Any],
    *,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    """Aggregate multi-seed Nomic trials into macro + Horvitz-Thompson population metrics."""
    stratum_sizes: dict[str, int] = dict(manifest.get("stratum_sizes", {}))
    total_eligible = int(manifest.get("total_eligible_tasks", sum(stratum_sizes.values())))
    stratum_weights: dict[str, float] = {
        fam: (size / total_eligible if total_eligible > 0 else 0.0)
        for fam, size in stratum_sizes.items()
    }

    task_family_map = {t["task_id"]: t["family_key"] for t in manifest.get("selected_tasks", [])}
    trials_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in trial_records:
        trials_by_task[str(rec["task_id"])].append(rec)

    per_task_metrics: dict[str, dict[str, Any]] = {}
    fam_native: dict[str, list[float]] = defaultdict(list)
    fam_schema: dict[str, list[float]] = defaultdict(list)
    fam_pass1: dict[str, list[float]] = defaultdict(list)
    fam_pass3: dict[str, list[float]] = defaultdict(list)
    fam_pass_pow3: dict[str, list[float]] = defaultdict(list)
    fam_schema_pass_pow3: dict[str, list[float]] = defaultdict(list)

    total_taxonomy: Counter[str] = Counter()
    total_turns = 0
    total_compactions = 0
    total_malformed_tools = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_reasoning_tokens = 0
    total_elapsed_sec = 0.0

    for task in manifest.get("selected_tasks", []):
        tid = str(task["task_id"])
        fkey = task_family_map[tid]
        t_list = trials_by_task.get(tid, [])
        if not t_list:
            continue

        native_vals = [float(r["native_reward"]) for r in t_list]
        schema_vals = [float(r["schema_valid_reward"]) for r in t_list]
        bpass_vals = [1.0 if r["binary_pass"] else 0.0 for r in t_list]
        spass_vals = [1.0 if r.get("schema_binary_pass", False) else 0.0 for r in t_list]

        mean_native = float(np.mean(native_vals))
        mean_schema = float(np.mean(schema_vals))
        pass_at_1 = float(np.mean(bpass_vals))
        pass_at_3 = 1.0 if any(v >= 1.0 for v in bpass_vals) else 0.0
        pass_pow_3 = 1.0 if all(v >= 1.0 for v in bpass_vals) else 0.0
        schema_pass_pow_3 = 1.0 if all(v >= 1.0 for v in spass_vals) else 0.0

        per_task_metrics[tid] = {
            "task_id": tid,
            "family_key": fkey,
            "n_repeats": len(t_list),
            "mean_native_reward": round(mean_native, 6),
            "mean_schema_valid_reward": round(mean_schema, 6),
            "pass_at_1": round(pass_at_1, 6),
            "pass_at_3": round(pass_at_3, 6),
            "pass_pow_3": round(pass_pow_3, 6),
            "schema_pass_pow_3": round(schema_pass_pow_3, 6),
        }

        fam_native[fkey].append(mean_native)
        fam_schema[fkey].append(mean_schema)
        fam_pass1[fkey].append(pass_at_1)
        fam_pass3[fkey].append(pass_at_3)
        fam_pass_pow3[fkey].append(pass_pow_3)
        fam_schema_pass_pow3[fkey].append(schema_pass_pow_3)

        for r in t_list:
            total_turns += int(r.get("turns_used", 0))
            total_compactions += int(r.get("compaction_count", 0))
            total_malformed_tools += int(r.get("malformed_tool_calls", 0))
            total_prompt_tokens += int(r.get("total_prompt_tokens", 0))
            total_completion_tokens += int(r.get("total_completion_tokens", 0))
            total_reasoning_tokens += int(r.get("total_reasoning_tokens", 0))
            total_elapsed_sec += float(r.get("elapsed_sec", 0.0))
            for cat, cnt in (r.get("tool_taxonomy_counts") or {}).items():
                total_taxonomy[cat] += int(cnt)

    families_present = sorted(fam_native.keys())
    macro_weights = {f: 1.0 / len(families_present) for f in families_present} if families_present else {}

    per_family_summary: dict[str, Any] = {}
    for fkey in families_present:
        per_family_summary[fkey] = {
            "n_tasks_evaluated": len(fam_native[fkey]),
            "eligible_stratum_size_N_h": stratum_sizes.get(fkey, len(fam_native[fkey])),
            "population_weight": round(stratum_weights.get(fkey, 0.0), 6),
            "mean_native_reward": round(float(np.mean(fam_native[fkey])), 6),
            "mean_schema_valid_reward": round(float(np.mean(fam_schema[fkey])), 6),
            "pass_at_1": round(float(np.mean(fam_pass1[fkey])), 6),
            "pass_at_3": round(float(np.mean(fam_pass3[fkey])), 6),
            "pass_pow_3": round(float(np.mean(fam_pass_pow3[fkey])), 6),
            "schema_pass_pow_3": round(float(np.mean(fam_schema_pass_pow3[fkey])), 6),
        }

    def _weighted_mean(by_fam: dict[str, list[float]], w_map: dict[str, float]) -> float:
        if not families_present:
            return 0.0
        w_vals = [float(w_map.get(f, 0.0)) for f in families_present]
        w_tot = sum(w_vals)
        if w_tot <= 0:
            return float(np.mean([float(np.mean(by_fam[f])) for f in families_present]))
        return float(
            sum((w_vals[i] / w_tot) * float(np.mean(by_fam[f])) for i, f in enumerate(families_present))
        )

    total_tool_calls = sum(total_taxonomy.values())
    n_trials = len(trial_records)
    taxonomy_breakdown = {
        cat: {
            "count": int(total_taxonomy.get(cat, 0)),
            "fraction": round(
                (total_taxonomy.get(cat, 0) / total_tool_calls) if total_tool_calls > 0 else 0.0,
                6,
            ),
            "mean_per_trial": round(
                (total_taxonomy.get(cat, 0) / n_trials) if n_trials > 0 else 0.0,
                4,
            ),
        }
        for cat in TOOL_TAXONOMY
    }

    return {
        "schema_version": "nomic_aec_summary_v1",
        "status": "completed",
        "total_eligible_population": total_eligible,
        "excluded_broken_verifiers_count": int(manifest.get("total_excluded_broken_verifiers", 0)),
        "num_tasks_evaluated": len(per_task_metrics),
        "num_trials": n_trials,
        "macro_native_reward": round(_weighted_mean(fam_native, macro_weights), 6),
        "macro_schema_valid_reward": round(_weighted_mean(fam_schema, macro_weights), 6),
        "macro_pass_at_1": round(_weighted_mean(fam_pass1, macro_weights), 6),
        "macro_pass_at_3": round(_weighted_mean(fam_pass3, macro_weights), 6),
        "macro_pass_pow_3": round(_weighted_mean(fam_pass_pow3, macro_weights), 6),
        "macro_schema_pass_pow_3": round(_weighted_mean(fam_schema_pass_pow3, macro_weights), 6),
        "pop_weighted_native_reward": round(_weighted_mean(fam_native, stratum_weights), 6),
        "pop_weighted_schema_valid_reward": round(_weighted_mean(fam_schema, stratum_weights), 6),
        "pop_weighted_pass_at_1": round(_weighted_mean(fam_pass1, stratum_weights), 6),
        "pop_weighted_pass_at_3": round(_weighted_mean(fam_pass3, stratum_weights), 6),
        "pop_weighted_pass_pow_3": round(_weighted_mean(fam_pass_pow3, stratum_weights), 6),
        "pop_weighted_schema_pass_pow_3": round(
            _weighted_mean(fam_schema_pass_pow3, stratum_weights), 6
        ),
        "bootstrap_95ci": {
            "macro_native_reward": stratified_cluster_bootstrap_ci(
                fam_native, macro_weights, n_resamples=n_bootstrap
            ),
            "pop_weighted_native_reward": stratified_cluster_bootstrap_ci(
                fam_native, stratum_weights, n_resamples=n_bootstrap
            ),
            "macro_schema_valid_reward": stratified_cluster_bootstrap_ci(
                fam_schema, macro_weights, n_resamples=n_bootstrap
            ),
            "macro_pass_pow_3": stratified_cluster_bootstrap_ci(
                fam_pass_pow3, macro_weights, n_resamples=n_bootstrap
            ),
        },
        "per_family": per_family_summary,
        "per_task": per_task_metrics,
        "tool_call_taxonomy": {
            "total_calls": total_tool_calls,
            "mean_calls_per_trial": round(total_tool_calls / n_trials, 4) if n_trials > 0 else 0.0,
            "by_category": taxonomy_breakdown,
        },
        "runtime_stats": {
            "mean_turns_per_trial": round(total_turns / n_trials, 3) if n_trials > 0 else 0.0,
            "total_compactions": total_compactions,
            "total_malformed_tool_calls": total_malformed_tools,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_reasoning_tokens": total_reasoning_tokens,
            "mean_elapsed_sec_per_trial": round(total_elapsed_sec / n_trials, 3) if n_trials > 0 else 0.0,
        },
    }


def write_tool_calling_unsupported_summary(
    output_dir: Path,
    manifest: dict[str, Any],
    *,
    model: str,
    reason: str = "Q5a native tool-calling gate failed",
) -> dict[str, Any]:
    """Write a transparent zero-scored summary when a model fails Q5a (`tool_calling_unsupported`)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": "nomic_aec_summary_v1",
        "status": "tool_calling_unsupported",
        "model": model,
        "reason": reason,
        "total_eligible_population": int(manifest.get("total_eligible_tasks", 180)),
        "excluded_broken_verifiers_count": int(manifest.get("total_excluded_broken_verifiers", 16)),
        "num_tasks_evaluated": 0,
        "num_trials": 0,
        "macro_native_reward": 0.0,
        "macro_schema_valid_reward": 0.0,
        "macro_pass_at_1": 0.0,
        "macro_pass_at_3": 0.0,
        "macro_pass_pow_3": 0.0,
        "pop_weighted_native_reward": 0.0,
        "pop_weighted_schema_valid_reward": 0.0,
        "pop_weighted_pass_at_1": 0.0,
        "pop_weighted_pass_at_3": 0.0,
        "pop_weighted_pass_pow_3": 0.0,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(output_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# 9. Parallel Multi-Seed Benchmark Runner
# ---------------------------------------------------------------------------


def _load_completed_items(items_jsonl: Path) -> list[dict[str, Any]]:
    """Load previously completed `(task_id, seed)` trial records for crash-resumption.

    Skips records that failed with transport/5xx errors so resumed runs retry them cleanly.
    """
    if not items_jsonl.is_file():
        return []
    records: list[dict[str, Any]] = []
    for raw_line in items_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = orjson.loads(line)
            if isinstance(obj, dict) and "task_id" in obj and "seed" in obj:
                if is_transport_failure_record(obj):
                    continue
                records.append(obj)
        except Exception:
            continue
    return records


def build_layer_c_trajectory(
    conversation_id: str,
    turns_rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Export full OpenAI-format request snapshots for `replay_trajectories.jsonl`.

    Preserves each turn's exact `messages` (including `role: "assistant"` with
    `tool_calls` and `role: "tool"` observations), `tools` schema definitions,
    `target_output_tokens`, and real measured `simulated_tool_delay_ms_after`,
    while also retaining compact `user_text`/`images`/`max_tokens` fields for
    backward compatibility with `perf/run_perf_suite.py`.
    """
    if not turns_rows:
        return None
    system_prompt = STIRRUP_SYSTEM_PROMPT
    first_tools = copy.deepcopy(turns_rows[0].get("tools") or STIRRUP_TOOL_DEFINITIONS)
    replay_turns: list[dict[str, Any]] = []
    for idx, row in enumerate(turns_rows):
        msgs = copy.deepcopy(row.get("messages") or [])
        if idx == 0 and msgs and msgs[0].get("role") == "system":
            system_prompt = str(msgs[0].get("content") or STIRRUP_SYSTEM_PROMPT)

        # Extract the newest user/tool observation added since the previous turn
        user_chunks: list[str] = []
        image_uris: list[str] = []
        prev_len = len(turns_rows[idx - 1].get("messages") or []) if idx > 0 else 1
        for m in msgs[prev_len:]:
            role = m.get("role")
            if role not in ("user", "tool"):
                continue
            content = m.get("content")
            if isinstance(content, str):
                user_chunks.append(content[:4000])
            elif isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    if blk.get("type") == "text":
                        user_chunks.append(str(blk.get("text", ""))[:4000])
                    elif blk.get("type") == "image_url":
                        url = (blk.get("image_url") or {}).get("url")
                        if isinstance(url, str) and url:
                            image_uris.append(url)

        raw_target = row.get("target_output_tokens")
        if raw_target is None:
            rec_comp = int(row.get("recorded_completion_tokens") or 0)
            target_out_tok: int | None = rec_comp if rec_comp > 0 else None
        else:
            target_out_tok = int(raw_target)
        max_tok = int(row.get("recorded_completion_tokens") or target_out_tok or 256)
        sim_delay_ms = round(float(row.get("simulated_tool_delay_ms_after") or 0.0), 2)
        turn_tools = copy.deepcopy(row.get("tools") or STIRRUP_TOOL_DEFINITIONS)

        replay_turns.append(
            {
                "turn_index": idx,
                "turn_id": row.get("turn_id", f"{conversation_id}:{idx:04d}"),
                "messages": msgs,
                "tools": turn_tools,
                "tool_choice": "auto",
                "target_output_tokens": target_out_tok,
                "simulated_tool_delay_ms_after": sim_delay_ms,
                "recorded_tool_calls_after": copy.deepcopy(
                    row.get("recorded_tool_calls_after") or []
                ),
                "user_text": "\n".join(user_chunks) if user_chunks else f"Continue turn {idx + 1}.",
                "images": image_uris,
                "max_tokens": max(16, min(max_tok, 2048)),
            }
        )
    return {
        "schema_version": "nomic_replay_trajectory_v2",
        "trajectory_id": conversation_id,
        "system_prompt": system_prompt,
        "tools": first_tools,
        "tool_choice": "auto",
        "turns": replay_turns,
    }


async def run_nomic_benchmark(
    *,
    manifest: dict[str, Any],
    aec_bench_root: Path,
    data_dir: Path,
    output_dir: Path,
    agent_config: AgentConfig,
    seeds: tuple[int, ...] = REPEAT_SEEDS,
    workers: int = 6,
    work_root: Path | None = None,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    """Execute all selected Nomic tasks across *seeds* with *workers* parallel sandboxes.

    Streams incremental `items.jsonl` and `turns.jsonl` (crash-resumable), writes
    `measurement.json` upfront (including `network_isolation` posture and complete
    sampling parameters), and fsyncs `summary.json` atomically last.
    """
    # Resolve fail-closed network isolation posture upfront before launching trials.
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
        Path(work_root) if work_root is not None else (output_dir / ".work_sandboxes")
    )
    effective_work_root.mkdir(parents=True, exist_ok=True)

    items_path = output_dir / "items.jsonl"
    turns_path = output_dir / "turns.jsonl"
    replay_traj_path = output_dir / "replay_trajectories.jsonl"
    summary_path = output_dir / "summary.json"

    atomic_write_json(
        output_dir / "measurement.json",
        {
            "benchmark": "nomic-ai/aec-bench",
            "agent_harness": "pinned_stirrup_protocol_v1",
            "model": agent_config.model,
            "base_url": agent_config.base_url,
            "seeds": list(seeds),
            "workers": workers,
            "max_turns": agent_config.max_turns,
            "trial_timeout_sec": agent_config.trial_timeout_sec,
            "cmd_timeout_sec": agent_config.cmd_timeout_sec,
            "max_model_len": agent_config.max_model_len,
            "compaction_fraction": agent_config.compaction_fraction,
            "sampling": agent_config.sampling_request_fields(),
            "network_isolation": net_iso_mode,
            "require_net_isolation": eff_require_net_iso,
            "manifest_sha256": manifest.get("manifest_sha256"),
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    existing_records = _load_completed_items(items_path)
    done_keys = {(str(r["task_id"]), int(r["seed"])) for r in existing_records}
    all_records: list[dict[str, Any]] = list(existing_records)

    pdfs_root = Path(data_dir) / "nomic_pdfs"
    bench_root = Path(aec_bench_root).resolve()
    agent = NomicStirrupAgent(agent_config)
    sem = asyncio.Semaphore(max(1, workers))
    write_lock = asyncio.Lock()

    async def _run_one(task: dict[str, Any], seed: int, client: httpx.AsyncClient) -> None:
        task_id = str(task["task_id"])
        if (task_id, seed) in done_keys:
            return

        task_dir = bench_root / str(task["rel_task_dir"])
        instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
        test_sh_src = task_dir / "tests" / "test.sh"
        gt_json_src = task_dir / "gt.json"

        input_files: list[tuple[Path, str]] = []
        for fspec in task.get("files", []):
            rel_dest = _safe_rel_dest(str(fspec["dest"]))
            src_pdf = pdfs_root / task_id / rel_dest
            if not src_pdf.is_file():
                raise FileNotFoundError(
                    f"Prefetched PDF missing for task {task_id}: {src_pdf}. Run prefetch first."
                )
            input_files.append((src_pdf, rel_dest.as_posix()))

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
                    needs_sheet_symlink=bool(task.get("needs_sheet_symlink", False)),
                    test_sh_source=test_sh_src,
                    gt_json_source=gt_json_src if gt_json_src.exists() else None,
                )
                trial = await agent.run_trial(
                    task_id=task_id,
                    instruction=instruction,
                    sandbox=sandbox,
                    seed=seed,
                    client=client,
                )
                verdict = run_post_agent_verifier(
                    sandbox,
                    required_keys=task.get("required_keys", ("title", "sheet_number")),
                    is_clean=bool(task.get("is_clean", False)),
                    family_key=task.get("family_key"),
                )
            finally:
                sandbox.cleanup()

            turns_rows = trial.pop("turns")
            item_record = {
                **trial,
                **verdict,
                "family_key": task["family_key"],
                "category": task["category"],
                "family": task["family"],
                "is_clean": bool(task.get("is_clean", False)),
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }

            async with write_lock:
                with open(turns_path, "ab") as tfh:
                    for row in turns_rows:
                        tfh.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))
                    tfh.flush()
                traj_obj = build_layer_c_trajectory(item_record["conversation_id"], turns_rows)
                if traj_obj is not None:
                    with open(replay_traj_path, "ab") as rfh:
                        rfh.write(orjson.dumps(traj_obj, option=orjson.OPT_APPEND_NEWLINE))
                        rfh.flush()
                with open(items_path, "ab") as ifh:
                    ifh.write(orjson.dumps(item_record, option=orjson.OPT_APPEND_NEWLINE))
                    ifh.flush()
                all_records.append(item_record)
                if not item_record.get("is_transport_error"):
                    done_keys.add((task_id, seed))

    limits = httpx.Limits(max_connections=max(16, workers * 2), max_keepalive_connections=workers)
    async with httpx.AsyncClient(limits=limits) as http_client:
        coros = [
            _run_one(task, seed, http_client)
            for seed in seeds
            for task in manifest.get("selected_tasks", [])
            if (str(task["task_id"]), int(seed)) not in done_keys
        ]
        if coros:
            await asyncio.gather(*coros)

    # Issue #2: Fail closed if >50% of trials/requests failed with connection/5xx errors
    assert_acceptable_transport_error_rate(all_records, benchmark="nomic_aec")
    total_api_reqs = sum(int(r.get("api_requests_attempted", 0)) for r in all_records)
    total_transport_errs = sum(int(r.get("transport_error_count", 0)) for r in all_records)
    if total_api_reqs > 0 and (total_transport_errs / float(total_api_reqs)) > 0.5:
        raise InfrastructureError(
            f"nomic_aec: {total_transport_errs}/{total_api_reqs} model requests failed "
            "with transport/5xx errors (> 50% threshold); aborting without writing summary.json."
        )

    summary = aggregate_nomic_results(all_records, manifest, n_bootstrap=n_bootstrap)
    summary["model"] = agent_config.model
    summary["manifest_sha256"] = manifest.get("manifest_sha256")
    summary["seeds"] = list(seeds)
    summary["network_isolation"] = net_iso_mode
    summary["generated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(summary_path, summary)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Nomic AEC-Bench manifest, prefetcher, and pinned Stirrup-protocol evaluator"
    )
    p.add_argument("--aec-bench-root", type=Path, help="Path to cloned nomic-ai/aec-bench repo")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Frozen manifest JSON path")
    p.add_argument("--build-manifest", action="store_true", help="Audit verifiers & build stratified manifest")
    p.add_argument("--prefetch", action="store_true", help="Prefetch manifest PDFs into --data-dir")
    p.add_argument("--run", action="store_true", help="Run multi-seed Stirrup-protocol evaluation")
    p.add_argument("--tool-calling-unsupported", action="store_true", help="Record Q5a unsupported 0.0 summary")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset root directory")
    p.add_argument("--output-dir", type=Path, default=Path("results/nomic_aec"), help="Run artifact directory")
    p.add_argument("--work-dir", type=Path, default=None, help="Isolated sandbox root directory")
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", type=str, default="default")
    p.add_argument("--api-key", type=str, default="EMPTY")
    p.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    p.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    p.add_argument("--trial-timeout", type=float, default=DEFAULT_TRIAL_TIMEOUT_SEC)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="+", default=list(REPEAT_SEEDS))
    p.add_argument("--per-family", type=int, default=DEFAULT_STRATUM_SIZE)
    p.add_argument("--seed", type=str, default=SEED_DEFAULT)
    p.add_argument(
        "--require-net-isolation",
        dest="require_net_isolation",
        action="store_true",
        default=None,
        help="Fail closed if `unshare --net` is unavailable as target UID (default: True iff CAP_SYS_ADMIN is present).",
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

    manifest: dict[str, Any] | None = None
    if args.build_manifest:
        if not args.aec_bench_root:
            raise SystemExit("--aec-bench-root is required with --build-manifest")
        manifest = build_stratified_manifest(
            args.aec_bench_root,
            output_path=args.manifest,
            per_family=args.per_family,
            seed=args.seed,
        )
        print(
            f"Built manifest: {manifest['total_selected_tasks']} selected / "
            f"{manifest['total_eligible_tasks']} eligible "
            f"({manifest['total_excluded_broken_verifiers']} excluded broken verifiers)"
        )

    if manifest is None and args.manifest.exists():
        manifest = load_manifest(args.manifest)

    if args.tool_calling_unsupported:
        if manifest is None:
            manifest = {"total_eligible_tasks": 180, "total_excluded_broken_verifiers": 16}
        summary = write_tool_calling_unsupported_summary(
            args.output_dir, manifest, model=args.model
        )
        print(f"Wrote tool_calling_unsupported summary -> {args.output_dir / 'summary.json'}")
        return 0

    if args.prefetch:
        if manifest is None:
            raise SystemExit(f"Manifest not found at {args.manifest}; pass --build-manifest first")
        report = prefetch_manifest_pdfs(manifest, args.data_dir)
        print(
            f"Prefetched PDFs: downloaded={report['downloaded_count']} "
            f"cached={report['cached_count']} total={report['total_files']}"
        )

    if args.run:
        if manifest is None:
            raise SystemExit(f"Manifest not found at {args.manifest}; pass --build-manifest first")
        if not args.aec_bench_root:
            raise SystemExit("--aec-bench-root is required with --run")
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
                run_nomic_benchmark(
                    manifest=manifest,
                    aec_bench_root=args.aec_bench_root,
                    data_dir=args.data_dir,
                    output_dir=args.output_dir,
                    agent_config=cfg,
                    seeds=tuple(args.seeds),
                    workers=args.workers,
                    work_root=args.work_dir,
                )
            )
        except InfrastructureError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(
            f"Nomic AEC-Bench complete: macro_native={summary['macro_native_reward']:.4f} "
            f"pop_native={summary['pop_weighted_native_reward']:.4f} "
            f"macro_schema={summary['macro_schema_valid_reward']:.4f} "
            f"pass^3={summary['macro_pass_pow_3']:.4f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
