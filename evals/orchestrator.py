"""Master per-node autonomous benchmark queue orchestrator for Single-A100 80GiB vLLM runs.

Executes a pinned YAML model queue (`recipes/queues/*.yaml`) end-to-end on one A100 node:
  1. Crash-resumability: skips any model whose `<results_dir>/<profile_id>/COMPLETE.json` exists.
  2. NVMe free-space guard: if free space < 180 GiB, prunes oldest HF cached snapshots not in
     the active/pinned keep-list (`thinkingmachines/Inkling-2-Mini` always kept cached).
  3. Launches `vllm serve` using `recipes/loader.py` exact SM 8.0 flags, logging to
     `<logs_dir>/<profile_id>_vllm.log` and polling `/v1/models` up to 20 min startup timeout
     (excluding Hugging Face weight download intervals).
  4. Runs live qualification (`perf/qualification.py`: Q1-Q4, Q5a, Q5b). On Q1-Q4 failure or
     vLLM OOM/crash, captures the last 200 log lines into
     `<results_dir>/infeasible/<profile_id>/infeasible.json`, terminates vLLM cleanly (waiting
     until GPU VRAM < 1000 MiB), and advances to the next model.
  5. Runs benchmarks in canonical order (each atomic & resumable if its `summary.json` exists):
       - Core 1: ArchSIBench (Stratified-510 x k=3 + probes; + `--full` 3,000 on anchor models)
       - Core 2: AECV-Bench UC1 (120 x k=3 + 120 orientation/contrast probes)
       - Held-Out 4: FloorplanQA-Fresh (160 unseen rooms paired Image vs JSON)
       - Core 3: Nomic AEC-Bench (45 x k=3 + 20 clean twins + 15 fresh defects; skipped and
         transparently scored 0.0 `tool_calling_unsupported` if Q5a failed)
       - 3-Layer vLLM Perf + Live GPU Power (`perf/run_perf_suite.py`)
  6. Writes atomic `COMPLETE.json` with elapsed wall & GPU seconds per benchmark, shuts down
     vLLM cleanly, and optionally runs `infra/aks/blob_sync.sh`.
  7. In `--pilot-mode`, writes `pilot_budget_report.json` projecting Wave 1/Wave 2 wall-clock budgets.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
import orjson

from evals.common import sampling_dict_from_recipe
from evals.nomic_aec import (
    DEFAULT_MANIFEST_PATH as DEFAULT_NOMIC_MANIFEST,
    atomic_write_json,
    load_manifest,
    write_tool_calling_unsupported_summary,
)
from recipes.loader import (
    ModelRecipe,
    QueueSpec,
    build_vllm_command,
    load_catalog,
    load_queue,
)

logger = logging.getLogger(__name__)

DEFAULT_MIN_FREE_GIB = 180.0
DEFAULT_STARTUP_TIMEOUT_SEC = 1200.0  # 20 minutes excluding HF weight download
DEFAULT_GPU_DRAIN_THRESHOLD_MIB = 1000.0
DEFAULT_GPU_DRAIN_TIMEOUT_SEC = 120.0
DEFAULT_LOG_TAIL_LINES = 200
PINNED_KEEP_REPOS: tuple[str, ...] = ("thinkingmachines/Inkling-2-Mini",)
# Opt-in anchor profiles for full 3,000-item ArchSIBench calibration (default empty so all
# models run the uniform pre-materialized Stratified-510 manifest without unauthenticated HF 429s).
DEFAULT_FULL_ARCHSI_ANCHORS: tuple[str, ...] = ()

_HF_DOWNLOAD_LOG_RE = re.compile(
    r"(?:Fetching \d+ files|Downloading|model-\d+-of-\d+\.safetensors|\.safetensors:|\bMiB/s\b|\bMB/s\b)",
    re.IGNORECASE,
)
_OOM_LOG_RE = re.compile(
    r"(?:CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError|"
    r"No available memory for the cache blocks|ValueError:.*not enough memory|"
    r"EngineCore failed to start)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# NVMe Disk Guard & HF Snapshot Pruner
# ---------------------------------------------------------------------------


def hf_repo_to_cache_dirname(repo_id: str) -> str:
    """Convert `org/model` Hugging Face repository ID to `models--org--model` cache dir name."""
    cleaned = repo_id.strip().strip("/")
    return f"models--{cleaned.replace('/', '--')}"


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                if not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                pass
    return total


def ensure_nvme_free_space(
    *,
    disk_root: Path,
    hf_cache_dir: Path,
    min_free_gib: float = DEFAULT_MIN_FREE_GIB,
    keep_repos: tuple[str, ...] | list[str] = PINNED_KEEP_REPOS,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
) -> dict[str, Any]:
    """Ensure *disk_root* has >= *min_free_gib* free, pruning oldest unpinned HF caches if needed."""
    disk_root = Path(disk_root)
    disk_root.mkdir(parents=True, exist_ok=True)
    initial_free_gib = disk_usage_fn(disk_root).free / (1024.0 ** 3)

    if initial_free_gib >= min_free_gib:
        return {
            "initial_free_gib": round(initial_free_gib, 2),
            "final_free_gib": round(initial_free_gib, 2),
            "min_free_gib": min_free_gib,
            "pruned": [],
            "freed_gib": 0.0,
        }

    keep_names = {hf_repo_to_cache_dirname(r).lower() for r in keep_repos}
    # Always pin Inkling-2-Mini regardless of caller arguments
    keep_names.add(hf_repo_to_cache_dirname("thinkingmachines/Inkling-2-Mini").lower())

    hub_dir = Path(hf_cache_dir) / "hub" if (Path(hf_cache_dir) / "hub").is_dir() else Path(hf_cache_dir)
    candidates: list[tuple[float, Path]] = []
    if hub_dir.is_dir():
        for child in hub_dir.iterdir():
            if not child.is_dir() or not child.name.startswith("models--"):
                continue
            if child.name.lower() in keep_names:
                continue
            try:
                mtime = child.stat().st_mtime
            except OSError:
                mtime = 0.0
            candidates.append((mtime, child))

    candidates.sort(key=lambda pair: pair[0])

    pruned: list[dict[str, Any]] = []
    freed_bytes = 0
    current_free_gib = initial_free_gib

    for _mtime, snap_dir in candidates:
        if current_free_gib >= min_free_gib:
            break
        size_b = _dir_size_bytes(snap_dir)
        try:
            shutil.rmtree(snap_dir)
            freed_bytes += size_b
            pruned.append({"path": str(snap_dir), "name": snap_dir.name, "freed_gib": round(size_b / (1024.0 ** 3), 3)})
            logger.info("Pruned unpinned HF cache %s (%.2f GiB)", snap_dir.name, size_b / (1024.0 ** 3))
        except OSError as exc:
            logger.warning("Failed pruning %s: %s", snap_dir, exc)
        current_free_gib = disk_usage_fn(disk_root).free / (1024.0 ** 3)

    return {
        "initial_free_gib": round(initial_free_gib, 2),
        "final_free_gib": round(current_free_gib, 2),
        "min_free_gib": min_free_gib,
        "pruned": pruned,
        "freed_gib": round(freed_bytes / (1024.0 ** 3), 3),
    }


# ---------------------------------------------------------------------------
# Log Inspection & GPU VRAM Drain Utilities
# ---------------------------------------------------------------------------


def read_log_tail(log_path: Path, max_lines: int = DEFAULT_LOG_TAIL_LINES) -> list[str]:
    """Return the last *max_lines* lines of *log_path* (or empty list if missing)."""
    if not log_path.is_file():
        return []
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return lines[-max_lines:]


def is_oom_log(lines: list[str]) -> bool:
    """Return True if vLLM log lines indicate CUDA OOM or KV cache allocation failure."""
    blob = "\n".join(lines)
    return bool(_OOM_LOG_RE.search(blob))


def query_gpu_memory_used_mib() -> float | None:
    """Query max used GPU memory (MiB) via `nvidia-smi`, or None if no NVIDIA GPU/tool."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return None
        vals = [
            float(tok.strip())
            for tok in proc.stdout.splitlines()
            if tok.strip() and tok.strip().replace(".", "", 1).isdigit()
        ]
        return max(vals) if vals else None
    except Exception:
        return None


def wait_for_gpu_memory_below(
    threshold_mib: float = DEFAULT_GPU_DRAIN_THRESHOLD_MIB,
    *,
    timeout_sec: float = DEFAULT_GPU_DRAIN_TIMEOUT_SEC,
    poll_interval_sec: float = 2.0,
    query_fn: Callable[[], float | None] = query_gpu_memory_used_mib,
) -> tuple[bool, float | None]:
    """Wait until `nvidia-smi` reports GPU memory used < *threshold_mib*."""
    deadline = time.monotonic() + timeout_sec
    last_val: float | None = None
    while True:
        val = query_fn()
        if val is None:
            return True, None
        last_val = val
        if val < threshold_mib:
            return True, val
        if time.monotonic() >= deadline:
            return False, last_val
        time.sleep(poll_interval_sec)


# ---------------------------------------------------------------------------
# vLLM Subprocess Lifecycle Manager
# ---------------------------------------------------------------------------


class VLLMServerManager:
    """Manages a single `vllm serve` subprocess, startup polling, and clean GPU teardown."""

    def __init__(
        self,
        recipe: ModelRecipe,
        *,
        log_path: Path,
        host: str = "127.0.0.1",
        port: int = 8000,
        vllm_bin: str = "vllm",
        hf_cache_dir: Path | None = None,
        enable_prefix_caching: bool = False,
    ) -> None:
        self.recipe = recipe
        self.log_path = Path(log_path)
        self.host = host
        self.port = port
        self.vllm_bin = vllm_bin
        self.hf_cache_dir = hf_cache_dir
        self.enable_prefix_caching = enable_prefix_caching
        self.base_url = f"http://{host}:{port}/v1"

        self.argv: list[str] = []
        self.env: dict[str, str] = {}
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None

    def start(self) -> list[str]:
        """Spawn `vllm serve` with exact SM 8.0 flags from `recipes/loader.py`."""
        base_env = dict(os.environ)
        if self.hf_cache_dir is not None:
            base_env["HF_HOME"] = str(self.hf_cache_dir)
            base_env.setdefault("HUGGINGFACE_HUB_CACHE", str(self.hf_cache_dir / "hub"))

        self.argv, self.env = build_vllm_command(
            self.recipe,
            host=self.host,
            port=self.port,
            enable_prefix_caching=self.enable_prefix_caching,
            vllm_bin=self.vllm_bin,
            base_env=base_env,
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self.log_path, "wb")
        self.proc = subprocess.Popen(
            self.argv,
            env=self.env,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        logger.info("Started vLLM pid=%d for %s -> %s", self.proc.pid, self.recipe.profile_id, self.log_path)
        return self.argv

    def wait_ready(
        self,
        *,
        startup_timeout_sec: float = DEFAULT_STARTUP_TIMEOUT_SEC,
        poll_interval_sec: float = 2.0,
        max_download_grace_sec: float = 3600.0,
    ) -> dict[str, Any]:
        """Poll `/v1/models` until healthy, excluding active HF weight download time."""
        models_url = f"{self.base_url}/models"
        overall_start = time.monotonic()
        non_download_elapsed = 0.0
        download_elapsed = 0.0
        last_tick = overall_start
        last_log_size = 0

        with httpx.Client(timeout=5.0) as client:
            while True:
                now = time.monotonic()
                dt = now - last_tick
                last_tick = now

                if self.proc is not None and self.proc.poll() is not None:
                    rc = self.proc.returncode
                    tail = read_log_tail(self.log_path, DEFAULT_LOG_TAIL_LINES)
                    reason = (
                        f"vllm_oom_during_startup (rc={rc})"
                        if is_oom_log(tail)
                        else f"vllm_exited_during_startup (rc={rc})"
                    )
                    return {
                        "ready": False,
                        "reason": reason,
                        "startup_sec": round(non_download_elapsed, 2),
                        "download_sec": round(download_elapsed, 2),
                        "total_wait_sec": round(now - overall_start, 2),
                    }

                try:
                    resp = client.get(models_url)
                    if resp.status_code == 200:
                        data = resp.json()
                        if isinstance(data, dict) and data.get("data"):
                            return {
                                "ready": True,
                                "reason": "ok",
                                "startup_sec": round(non_download_elapsed, 2),
                                "download_sec": round(download_elapsed, 2),
                                "total_wait_sec": round(now - overall_start, 2),
                            }
                except Exception:
                    pass

                # Exclude active HF download intervals from the 20-minute startup budget
                downloading_now = False
                if self.log_path.is_file():
                    cur_size = self.log_path.stat().st_size
                    if cur_size > last_log_size:
                        last_log_size = cur_size
                        recent = read_log_tail(self.log_path, 20)
                        if any(_HF_DOWNLOAD_LOG_RE.search(ln) for ln in recent):
                            downloading_now = True

                if downloading_now and download_elapsed < max_download_grace_sec:
                    download_elapsed += dt
                else:
                    non_download_elapsed += dt

                if non_download_elapsed >= startup_timeout_sec:
                    return {
                        "ready": False,
                        "reason": f"startup_timeout_exceeded ({startup_timeout_sec:.0f}s excl. download)",
                        "startup_sec": round(non_download_elapsed, 2),
                        "download_sec": round(download_elapsed, 2),
                        "total_wait_sec": round(now - overall_start, 2),
                    }
                time.sleep(poll_interval_sec)

    def stop(
        self,
        *,
        gpu_drain_threshold_mib: float = DEFAULT_GPU_DRAIN_THRESHOLD_MIB,
        gpu_drain_timeout_sec: float = DEFAULT_GPU_DRAIN_TIMEOUT_SEC,
        query_gpu_fn: Callable[[], float | None] = query_gpu_memory_used_mib,
    ) -> dict[str, Any]:
        """Terminate `vllm serve` cleanly and wait until GPU VRAM drops below threshold."""
        if self.proc is not None:
            pid = self.proc.pid
            if self.proc.poll() is None:
                try:
                    os.killpg(pid, signal.SIGTERM)
                except OSError:
                    self.proc.terminate()
                try:
                    self.proc.wait(timeout=20.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except OSError:
                        self.proc.kill()
                    self.proc.wait(timeout=10.0)
            self.proc = None

        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None

        drained, final_mib = wait_for_gpu_memory_below(
            gpu_drain_threshold_mib,
            timeout_sec=gpu_drain_timeout_sec,
            query_fn=query_gpu_fn,
        )
        return {"gpu_drained": drained, "gpu_memory_used_mib": final_mib}


# ---------------------------------------------------------------------------
# Qualification Parser & Infeasible Circuit Breaker
# ---------------------------------------------------------------------------


def parse_qualification_report(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize `qualification.json` output across gate/probe shapes into canonical flags."""
    gates = (
        data.get("probes")
        if isinstance(data.get("probes"), dict)
        else (data.get("gates") if isinstance(data.get("gates"), dict) else {})
    )

    def _gate_ok(name: str, default: bool | None = None) -> bool | None:
        if name in gates:
            val = gates[name]
            if isinstance(val, dict):
                return bool(val.get("passed", val.get("ok", False)))
            return bool(val)
        low = name.lower()
        for key in (f"{low}_passed", low):
            if key in data:
                return bool(data[key])
        return default

    failed_core: list[str] = []
    for g in ("Q1", "Q2", "Q3", "Q4"):
        ok = _gate_ok(g)
        if ok is False:
            failed_core.append(g)

    if "core_gate_passed" in data:
        core_passed = bool(data["core_gate_passed"])
    elif "core_passed" in data:
        core_passed = bool(data["core_passed"])
    elif "passed" in data:
        core_passed = bool(data["passed"]) and not failed_core
    else:
        core_passed = len(failed_core) == 0 and all(_gate_ok(g, False) for g in ("Q1", "Q2", "Q3", "Q4"))

    if "q5a_tool_calling_passed" in data:
        q5a_val: bool | None = bool(data["q5a_tool_calling_passed"])
    else:
        q5a_val = _gate_ok("Q5a")
        if q5a_val is None:
            q5a_val = bool(data.get("tool_calling_supported", True))

    if "q5b_ignore_eos_passed" in data:
        q5b_val: bool | None = bool(data["q5b_ignore_eos_passed"])
    else:
        q5b_val = _gate_ok("Q5b")
        if q5b_val is None:
            q5b_val = bool(data.get("ignore_eos_supported", True))

    return {
        "core_passed": core_passed,
        "q5a_passed": bool(q5a_val),
        "q5b_passed": bool(q5b_val),
        "failed_core_gates": failed_core,
        "raw": data,
    }


def record_infeasible_model(
    *,
    results_dir: Path,
    recipe: ModelRecipe,
    reason: str,
    log_path: Path,
    failed_gates: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write `results/infeasible/<profile_id>/infeasible.json` with last 200 vLLM log lines."""
    infeasible_dir = Path(results_dir) / "infeasible" / recipe.profile_id
    infeasible_dir.mkdir(parents=True, exist_ok=True)
    log_tail = read_log_tail(log_path, DEFAULT_LOG_TAIL_LINES)

    payload: dict[str, Any] = {
        "schema_version": "infeasible_model_v1",
        "status": "infeasible_on_a100_vllm",
        "profile_id": recipe.profile_id,
        "model_name": recipe.model_name,
        "lab": recipe.lab,
        "hf_repository": recipe.hf_repository,
        "hf_revision": recipe.hf_revision,
        "loaded_vram_gib": recipe.loaded_vram_gib,
        "max_model_len": recipe.max_model_len,
        "reason": reason,
        "failed_gates": list(failed_gates or []),
        "vllm_log_path": str(log_path),
        "log_tail_line_count": len(log_tail),
        "log_tail_200": log_tail,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        payload["details"] = extra

    atomic_write_json(infeasible_dir / "infeasible.json", payload)
    logger.warning("Marked %s infeasible_on_a100_vllm: %s", recipe.profile_id, reason)
    return payload


# ---------------------------------------------------------------------------
# Orchestrator Config, Pluggable Hooks, and Benchmark Dispatch
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class OrchestratorConfig:
    """Configuration for the autonomous per-node queue runner."""

    queue_path: Path
    results_dir: Path
    data_dir: Path
    logs_dir: Path | None = None
    hf_cache_dir: Path | None = None
    aec_bench_root: Path | None = None
    nomic_manifest_path: Path = DEFAULT_NOMIC_MANIFEST
    node_slot: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    min_free_gib: float = DEFAULT_MIN_FREE_GIB
    startup_timeout_sec: float = DEFAULT_STARTUP_TIMEOUT_SEC
    gpu_drain_threshold_mib: float = DEFAULT_GPU_DRAIN_THRESHOLD_MIB
    gpu_drain_timeout_sec: float = DEFAULT_GPU_DRAIN_TIMEOUT_SEC
    max_consecutive_ooms: int = 3
    single_turn_concurrency: int = 24
    archsi_manifest_path: Path | None = None
    archsi_per_subtask: int = 6
    archsi_probe_per_subtask: int = 3
    aecv_max_image_side: int = 1536
    aecv_max_plans: int | None = 60
    fpqa_n_per_family: int = 10
    nomic_workers: int = 8
    nomic_max_turns: int = 15
    nomic_trial_timeout: float = 240.0
    perf_phase_seconds: float = 25.0
    perf_ramp_seconds: float = 8.0
    perf_layer_a_requests: int = 3
    perf_layer_b_concurrencies: str = "1,2,4,8,16,32"
    perf_layer_c_concurrencies: str = "1,2,4"
    perf_layer_c_waves: int = 1
    pilot_mode: bool = False
    sync_blob: bool = False
    pinned_keep_repos: tuple[str, ...] = PINNED_KEEP_REPOS
    full_archsi_anchors: tuple[str, ...] = DEFAULT_FULL_ARCHSI_ANCHORS
    vllm_bin: str = "vllm"
    python_bin: str = sys.executable
    repo_root: Path = dataclasses.field(default_factory=lambda: Path(__file__).resolve().parents[1])

    @property
    def effective_logs_dir(self) -> Path:
        if self.logs_dir is not None:
            return Path(self.logs_dir)
        return Path(self.results_dir).parent / "logs"

    @property
    def effective_hf_cache_dir(self) -> Path:
        if self.hf_cache_dir is not None:
            return Path(self.hf_cache_dir)
        env_home = os.environ.get("HF_HOME")
        if env_home:
            return Path(env_home)
        return Path(self.results_dir).parent / "hf_cache"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


@dataclasses.dataclass
class OrchestratorHooks:
    """Optional injectable hooks for unit testing or custom execution harnesses."""

    start_server: Callable[[ModelRecipe, Path, OrchestratorConfig], Any] | None = None
    wait_ready: Callable[[Any, OrchestratorConfig], dict[str, Any]] | None = None
    stop_server: Callable[[Any, OrchestratorConfig], dict[str, Any]] | None = None
    run_qualification: Callable[[ModelRecipe, Path, OrchestratorConfig], dict[str, Any]] | None = None
    run_step: Callable[[str, ModelRecipe, Path, dict[str, Any], OrchestratorConfig], dict[str, Any]] | None = None
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage
    query_gpu_fn: Callable[[], float | None] = query_gpu_memory_used_mib
    blob_sync_fn: Callable[[Path, OrchestratorConfig], bool] | None = None


def _run_subprocess_checked(
    argv: list[str],
    *,
    cwd: Path,
    log_path: Path | None = None,
    timeout_sec: float | None = None,
) -> tuple[int, str]:
    """Run a child Python/bash benchmark command, optionally teeing output to *log_path*."""
    proc = subprocess.run(
        argv,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    combined = f"{proc.stdout}\n{proc.stderr}".strip()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(combined + "\n", encoding="utf-8")
    return proc.returncode, combined


def _decode_stream_tail(raw: str | bytes | None, limit: int = 2000) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw)
    return text[-limit:]


def _has_valid_summary(step_dir: Path) -> bool:
    """Return True iff `<step_dir>/summary.json` parses cleanly and represents a succeeded run."""
    summary_path = Path(step_dir) / "summary.json"
    if not summary_path.is_file():
        return False
    try:
        data = orjson.loads(summary_path.read_bytes())
    except Exception:
        return False
    if not isinstance(data, dict) or not data:
        return False
    status = str(data.get("status") or "").strip().lower()
    if status in ("infeasible", "failed", "error", "aborted", "incomplete"):
        return False
    if data.get("failed") is True or data.get("ok") is False:
        return False
    return True


def _default_run_qualification(
    recipe: ModelRecipe,
    profile_dir: Path,
    config: OrchestratorConfig,
) -> dict[str, Any]:
    """Run `perf/qualification.py` against the live vLLM server and parse `qualification.json`.

    Issue #6: Catches `subprocess.TimeoutExpired` cleanly so a hung qualification probe
    marks the model infeasible, drains GPU, and advances to the next queued model.
    """
    qual_path = profile_dir / "qualification.json"
    qual_log = profile_dir / "qualification.log"
    recipe_arg = str(recipe.source_path) if recipe.source_path else recipe.profile_id
    argv = [
        config.python_bin,
        "-m",
        "perf.qualification",
        "--recipe",
        recipe_arg,
        "--base-url",
        config.base_url,
        "--out-dir",
        str(profile_dir),
    ]
    try:
        rc, output = _run_subprocess_checked(
            argv,
            cwd=config.repo_root,
            log_path=qual_log,
            timeout_sec=300.0,
        )
    except subprocess.TimeoutExpired as exc:
        stdout_tail = _decode_stream_tail(exc.stdout, 2000)
        stderr_tail = _decode_stream_tail(exc.stderr, 2000)
        qual_log.parent.mkdir(parents=True, exist_ok=True)
        qual_log.write_text(
            f"TimeoutExpired after {exc.timeout}s running: {' '.join(argv)}\n"
            f"--- stdout tail ---\n{stdout_tail}\n"
            f"--- stderr tail ---\n{stderr_tail}\n",
            encoding="utf-8",
        )
        return {
            "core_passed": False,
            "q5a_passed": False,
            "q5b_passed": False,
            "failed_core_gates": ["qualification_timeout"],
            "timed_out": True,
            "timeout_sec": exc.timeout,
            "raw": {
                "error": "TimeoutExpired",
                "timeout_sec": exc.timeout,
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
            },
        }

    if qual_path.is_file():
        raw = orjson.loads(qual_path.read_bytes())
        parsed = parse_qualification_report(raw)
        if rc != 0 and parsed["core_passed"]:
            parsed["core_passed"] = False
            parsed["failed_core_gates"].append(f"exit_code_{rc}")
        return parsed

    return {
        "core_passed": False,
        "q5a_passed": False,
        "q5b_passed": False,
        "failed_core_gates": [f"qualification_exec_rc_{rc}"],
        "raw": {"returncode": rc, "output_tail": output[-2000:]},
    }


def _recipe_sampling_cli_args(recipe: ModelRecipe) -> list[str]:
    """Build complete recipe & serialized sampling CLI flags for eval runners (Issue #2)."""
    args: list[str] = []
    if recipe.source_path is not None and Path(recipe.source_path).is_file():
        args.extend(["--recipe", str(recipe.source_path)])
    sampling_payload = sampling_dict_from_recipe(recipe)
    args.extend(["--sampling-json", json.dumps(sampling_payload, sort_keys=True)])
    return args


def build_benchmark_step_argv(
    step_name: str,
    recipe: ModelRecipe,
    profile_dir: Path,
    qual: dict[str, Any],
    config: OrchestratorConfig,
) -> list[str]:
    """Construct exact CLI argv for one benchmark step with full recipe sampling propagation."""
    step_dir = profile_dir / step_name
    sampling_cli = _recipe_sampling_cli_args(recipe)

    if step_name == "archsibench":
        argv = [
            config.python_bin,
            "-m",
            "evals.archsibench",
            "--data-dir",
            str(config.data_dir / "archsibench"),
            "--out-dir",
            str(step_dir),
            "--base-url",
            config.base_url,
            "--model",
            recipe.profile_id,
            "--concurrency",
            str(config.single_turn_concurrency),
            "--per-subtask",
            str(config.archsi_per_subtask),
            "--probe-per-subtask",
            str(config.archsi_probe_per_subtask),
            *sampling_cli,
            "--run-probes",
        ]
        if config.archsi_manifest_path is not None:
            argv.extend(["--manifest", str(config.archsi_manifest_path)])
        if recipe.profile_id in config.full_archsi_anchors:
            argv.append("--full")
        return argv

    if step_name == "aecv_bench":
        argv = [
            config.python_bin,
            "-m",
            "evals.aecv_bench",
            "--data-dir",
            str(config.data_dir / "aecv_bench"),
            "--out-dir",
            str(step_dir),
            "--base-url",
            config.base_url,
            "--model",
            recipe.profile_id,
            "--concurrency",
            str(config.single_turn_concurrency),
            "--max-image-side",
            str(config.aecv_max_image_side),
            *sampling_cli,
            "--run-robustness",
        ]
        if config.aecv_max_plans is not None:
            argv.extend(["--max-plans", str(config.aecv_max_plans)])
        return argv

    if step_name == "floorplanqa_fresh":
        return [
            config.python_bin,
            "-m",
            "evals.floorplanqa_fresh",
            "--data-dir",
            str(config.data_dir / "floorplanqa_fresh"),
            "--out-dir",
            str(step_dir),
            "--base-url",
            config.base_url,
            "--model",
            recipe.profile_id,
            "--concurrency",
            str(config.single_turn_concurrency),
            "--n-per-family",
            str(config.fpqa_n_per_family),
            *sampling_cli,
        ]

    if step_name == "nomic_aec":
        if config.aec_bench_root is None:
            raise FileNotFoundError("aec_bench_root is required to run Nomic AEC-Bench")
        return [
            config.python_bin,
            "-m",
            "evals.nomic_aec",
            "--run",
            "--aec-bench-root",
            str(config.aec_bench_root),
            "--manifest",
            str(config.nomic_manifest_path),
            "--data-dir",
            str(config.data_dir),
            "--output-dir",
            str(step_dir),
            "--base-url",
            config.base_url,
            "--model",
            recipe.profile_id,
            "--max-model-len",
            str(recipe.max_model_len),
            "--max-turns",
            str(config.nomic_max_turns),
            "--trial-timeout",
            str(config.nomic_trial_timeout),
            *sampling_cli,
            "--workers",
            str(config.nomic_workers),
        ]

    if step_name == "nomic_counterfactual":
        orig_summary = profile_dir / "nomic_aec" / "summary.json"
        argv = [
            config.python_bin,
            "-m",
            "evals.nomic_counterfactual",
            "--run",
            "--data-dir",
            str(config.data_dir),
            "--suite-dir",
            str(config.data_dir / "nomic_counterfactual"),
            "--output-dir",
            str(step_dir),
            "--base-url",
            config.base_url,
            "--model",
            recipe.profile_id,
            "--max-model-len",
            str(recipe.max_model_len),
            "--max-turns",
            str(config.nomic_max_turns),
            "--trial-timeout",
            str(config.nomic_trial_timeout),
            *sampling_cli,
            "--workers",
            str(config.nomic_workers),
        ]
        if config.aec_bench_root is not None:
            argv.extend(["--aec-bench-root", str(config.aec_bench_root)])
        if orig_summary.is_file():
            argv.extend(["--original-nomic-summary", str(orig_summary)])
        return argv

    if step_name == "perf":
        recipe_arg = str(recipe.source_path) if recipe.source_path else recipe.profile_id
        argv = [
            config.python_bin,
            "-m",
            "perf.run_perf_suite",
            "--recipe",
            recipe_arg,
            "--base-url",
            config.base_url,
            "--out-dir",
            str(step_dir),
            "--phase-seconds",
            str(config.perf_phase_seconds),
            "--ramp-seconds",
            str(config.perf_ramp_seconds),
            "--layer-a-warmup",
            "1",
            "--layer-a-requests",
            str(config.perf_layer_a_requests),
            "--layer-b-concurrencies",
            config.perf_layer_b_concurrencies,
            "--layer-c-concurrencies",
            config.perf_layer_c_concurrencies,
            "--layer-c-waves",
            str(config.perf_layer_c_waves),
        ]
        replay_file = profile_dir / "nomic_aec" / "replay_trajectories.jsonl"
        if replay_file.is_file():
            argv.extend(["--trajectories-jsonl", str(replay_file)])
        if qual.get("q5b_passed", True):
            argv.append("--skip-qualification")
        return argv

    raise ValueError(f"Unknown orchestrator benchmark step: {step_name}")


def _default_run_benchmark_step(
    step_name: str,
    recipe: ModelRecipe,
    profile_dir: Path,
    qual: dict[str, Any],
    config: OrchestratorConfig,
) -> dict[str, Any]:
    """Execute one benchmark step cleanly via its module CLI."""
    step_dir = profile_dir / step_name
    step_dir.mkdir(parents=True, exist_ok=True)
    log_path = step_dir / "run.log"

    if step_name == "nomic_aec" and not qual.get("q5a_passed", True):
        manifest = (
            load_manifest(config.nomic_manifest_path)
            if config.nomic_manifest_path.is_file()
            else {"total_eligible_tasks": 180, "total_excluded_broken_verifiers": 16}
        )
        write_tool_calling_unsupported_summary(
            step_dir, manifest, model=recipe.profile_id
        )
        return {"status": "tool_calling_unsupported", "returncode": 0}

    if step_name == "nomic_counterfactual" and not qual.get("q5a_passed", True):
        atomic_write_json(
            step_dir / "summary.json",
            {
                "schema_version": "nomic_counterfactual_summary_v1",
                "status": "tool_calling_unsupported",
                "model": recipe.profile_id,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        return {"status": "tool_calling_unsupported", "returncode": 0}

    argv = build_benchmark_step_argv(step_name, recipe, profile_dir, qual, config)
    rc, output = _run_subprocess_checked(argv, cwd=config.repo_root, log_path=log_path)
    return {
        "status": "completed" if rc == 0 else "failed",
        "returncode": rc,
        "oom_detected": is_oom_log(output.splitlines()[-200:]),
    }


def _default_blob_sync(results_dir: Path, config: OrchestratorConfig) -> bool:
    script = config.repo_root / "infra" / "aks" / "blob_sync.sh"
    if not script.is_file():
        logger.warning("Blob sync script not found at %s; skipping sync", script)
        return False
    try:
        rc, output = _run_subprocess_checked(
            ["bash", str(script), "--source", str(results_dir)],
            cwd=config.repo_root,
            timeout_sec=600.0,
        )
    except subprocess.TimeoutExpired as exc:
        logger.warning("Blob sync timed out after %ss", exc.timeout)
        return False
    if rc != 0:
        logger.warning("Blob sync exited rc=%d: %s", rc, output[-500:])
    return rc == 0


def _sync_model_to_blob(
    *,
    profile_dir: Path,
    results_dir: Path,
    recipe: ModelRecipe,
    config: OrchestratorConfig,
    hooks: OrchestratorHooks,
) -> bool:
    """Run Blob sync and atomically write `blob_synced.json` ONLY when sync exits 0 (Issue #9)."""
    if hooks.blob_sync_fn is not None:
        ok = bool(hooks.blob_sync_fn(results_dir, config))
    else:
        ok = _default_blob_sync(results_dir, config)
    if ok:
        atomic_write_json(
            profile_dir / "blob_synced.json",
            {
                "schema_version": "orchestrator_blob_synced_v1",
                "profile_id": recipe.profile_id,
                "results_dir": str(results_dir),
                "synced_at": datetime.now(timezone.utc).isoformat(),
            },
        )
    return ok


# ---------------------------------------------------------------------------
# Pilot Budget Report Generator
# ---------------------------------------------------------------------------


def write_pilot_budget_report(
    *,
    results_dir: Path,
    completed_profiles: list[dict[str, Any]],
    catalog: dict[str, ModelRecipe],
    num_nodes: int = 2,
    phase6_reserve_min: float = 60.0,
) -> dict[str, Any]:
    """Generate `pilot_budget_report.json` estimating remaining Wave 1 / Wave 2 wall-clock budget."""
    completed_ids = {p["profile_id"] for p in completed_profiles}
    pilot_timings = {p["profile_id"]: p.get("timings_sec", {}) for p in completed_profiles}

    # Estimate seconds/model by architecture class (MoE vs dense) from empirical pilot runs
    moe_secs: list[float] = []
    dense_secs: list[float] = []
    all_secs: list[float] = []
    for pid, tmap in pilot_timings.items():
        tot = float(tmap.get("total_wall_sec", 0.0))
        if tot <= 0:
            continue
        all_secs.append(tot)
        rec = catalog.get(pid)
        if rec and rec.arch_kind == "dense":
            dense_secs.append(tot)
        else:
            moe_secs.append(tot)

    mean_all = sum(all_secs) / len(all_secs) if all_secs else 3600.0
    mean_moe = sum(moe_secs) / len(moe_secs) if moe_secs else mean_all
    mean_dense = sum(dense_secs) / len(dense_secs) if dense_secs else mean_all

    def _estimate_wave(wave_num: int) -> dict[str, Any]:
        remaining = [
            rec for pid, rec in sorted(catalog.items()) if rec.wave == wave_num and pid not in completed_ids
        ]
        per_model_est: dict[str, float] = {}
        for rec in remaining:
            est = mean_dense if rec.arch_kind == "dense" else mean_moe
            per_model_est[rec.profile_id] = round(est, 1)
        total_gpu_sec = sum(per_model_est.values())
        wall_sec_2nodes = total_gpu_sec / max(1, num_nodes)
        return {
            "remaining_models": len(remaining),
            "estimated_total_gpu_hours": round(total_gpu_sec / 3600.0, 2),
            "estimated_wall_hours_on_nodes": round(wall_sec_2nodes / 3600.0, 2),
            "per_model_estimated_sec": per_model_est,
        }

    w1 = _estimate_wave(1)
    w2 = _estimate_wave(2)
    total_wall_hours = round(
        w1["estimated_wall_hours_on_nodes"]
        + w2["estimated_wall_hours_on_nodes"]
        + (phase6_reserve_min / 60.0),
        2,
    )

    report = {
        "schema_version": "pilot_budget_report_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "num_a100_nodes": num_nodes,
        "phase6_reserve_minutes": phase6_reserve_min,
        "observed_pilot_profiles": completed_profiles,
        "empirical_means_sec": {
            "all_pilot_models": round(mean_all, 1),
            "moe_models": round(mean_moe, 1),
            "dense_models": round(mean_dense, 1),
        },
        "wave1_remaining_budget": w1,
        "wave2_remaining_budget": w2,
        "projected_total_remaining_wall_hours_incl_phase6": total_wall_hours,
    }
    atomic_write_json(Path(results_dir) / "pilot_budget_report.json", report)
    return report


# ---------------------------------------------------------------------------
# Master Queue Runner
# ---------------------------------------------------------------------------

BENCHMARK_PIPELINE_STEPS: tuple[str, ...] = (
    "archsibench",
    "aecv_bench",
    "floorplanqa_fresh",
    "nomic_aec",
    "nomic_counterfactual",
    "perf",
)


def resolve_queue_profiles(queue: QueueSpec, node_slot: str | None = None) -> list[str]:
    """Resolve the ordered profile IDs for *queue*, filtering by *node_slot* if multi-node."""
    if node_slot and queue.node_assignments:
        if node_slot not in queue.node_assignments:
            raise KeyError(
                f"node_slot {node_slot!r} not in queue '{queue.queue_id}' "
                f"(available: {sorted(queue.node_assignments)})"
            )
        return list(queue.node_assignments[node_slot])
    return list(queue.profiles)


def run_queue(
    config: OrchestratorConfig,
    *,
    catalog: dict[str, ModelRecipe] | None = None,
    hooks: OrchestratorHooks | None = None,
) -> dict[str, Any]:
    """Execute the full per-node benchmark queue with crash-resumability & circuit breakers."""
    eff_hooks = hooks or OrchestratorHooks()
    eff_catalog = catalog if catalog is not None else load_catalog()
    queue_spec = load_queue(config.queue_path, catalog=eff_catalog)
    profile_ids = resolve_queue_profiles(queue_spec, config.node_slot)

    results_dir = Path(config.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = config.effective_logs_dir
    logs_dir.mkdir(parents=True, exist_ok=True)

    run_summary: dict[str, Any] = {
        "queue_id": queue_spec.queue_id,
        "node_slot": config.node_slot or queue_spec.node_slot,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "skipped_completed": [],
        "completed": [],
        "failed": [],
        "infeasible": [],
        "blob_sync_retried": [],
    }

    for profile_id in profile_ids:
        recipe = eff_catalog[profile_id]
        profile_dir = results_dir / profile_id
        complete_path = profile_dir / "COMPLETE.json"
        blob_synced_path = profile_dir / "blob_synced.json"

        # 1. Crash-resumability: skip cleanly if COMPLETE.json already exists,
        #    and retry durable Blob sync if blob_synced.json is still missing (Issue #9).
        if complete_path.is_file():
            logger.info("Skipping %s: %s already exists", profile_id, complete_path)
            existing = orjson.loads(complete_path.read_bytes())
            if config.sync_blob and not blob_synced_path.is_file():
                logger.info("Retrying pending Blob sync for %s (COMPLETE.json without blob_synced.json)", profile_id)
                synced = _sync_model_to_blob(
                    profile_dir=profile_dir,
                    results_dir=results_dir,
                    recipe=recipe,
                    config=config,
                    hooks=eff_hooks,
                )
                run_summary["blob_sync_retried"].append({"profile_id": profile_id, "synced": synced})
            run_summary["skipped_completed"].append(profile_id)
            run_summary["completed"].append(existing)
            continue

        profile_dir.mkdir(parents=True, exist_ok=True)
        vllm_log_path = logs_dir / f"{profile_id}_vllm.log"
        model_t0 = time.monotonic()
        timings_sec: dict[str, float] = {}
        bench_statuses: dict[str, str] = {}

        # 2. NVMe free-space guard (< 180 GiB triggers unpinned HF cache pruning)
        keep_list = (*config.pinned_keep_repos, recipe.hf_repository)
        disk_report = ensure_nvme_free_space(
            disk_root=results_dir,
            hf_cache_dir=config.effective_hf_cache_dir,
            min_free_gib=config.min_free_gib,
            keep_repos=keep_list,
            disk_usage_fn=eff_hooks.disk_usage_fn,
        )

        # Write deployment.json before launching server
        atomic_write_json(
            profile_dir / "deployment.json",
            {
                "profile_id": recipe.profile_id,
                "model_name": recipe.model_name,
                "lab": recipe.lab,
                "arch_kind": recipe.arch_kind,
                "total_params_b": recipe.total_params_b,
                "effective_active_params_b": recipe.effective_active_params_b,
                "hf_repository": recipe.hf_repository,
                "hf_revision": recipe.hf_revision,
                "precision": recipe.precision,
                "loaded_vram_gib": recipe.loaded_vram_gib,
                "max_model_len": recipe.max_model_len,
                "reduced_context": recipe.reduced_context,
                "apc_safe_sm80": recipe.apc_safe_sm80,
                "vllm_args": list(recipe.vllm_args),
                "sampling": sampling_dict_from_recipe(recipe),
                "env_overrides": dict(recipe.env),
                "disk_check": disk_report,
                "started_at": datetime.now(timezone.utc).isoformat(),
            },
        )

        # 3. Launch vLLM serve & poll /v1/models (20 min timeout excluding HF download)
        server_handle: Any = None
        if eff_hooks.start_server is not None:
            server_handle = eff_hooks.start_server(recipe, vllm_log_path, config)
        else:
            mgr = VLLMServerManager(
                recipe,
                log_path=vllm_log_path,
                host=config.host,
                port=config.port,
                vllm_bin=config.vllm_bin,
                hf_cache_dir=config.effective_hf_cache_dir,
                enable_prefix_caching=False,
            )
            mgr.start()
            server_handle = mgr

        def _stop_current_server() -> dict[str, Any]:
            if eff_hooks.stop_server is not None:
                return eff_hooks.stop_server(server_handle, config)
            if isinstance(server_handle, VLLMServerManager):
                return server_handle.stop(
                    gpu_drain_threshold_mib=config.gpu_drain_threshold_mib,
                    gpu_drain_timeout_sec=config.gpu_drain_timeout_sec,
                    query_gpu_fn=eff_hooks.query_gpu_fn,
                )
            return {"gpu_drained": True, "gpu_memory_used_mib": None}

        marked_infeasible = False
        model_failed = False
        failure_info: dict[str, Any] | None = None
        qual: dict[str, Any] = {}
        try:
            if eff_hooks.wait_ready is not None:
                ready_info = eff_hooks.wait_ready(server_handle, config)
            else:
                ready_info = server_handle.wait_ready(
                    startup_timeout_sec=config.startup_timeout_sec
                )
            timings_sec["vllm_download_sec"] = float(ready_info.get("download_sec", 0.0))
            timings_sec["vllm_startup_sec"] = float(ready_info.get("startup_sec", 0.0))

            if not ready_info.get("ready", False):
                infeasible_rec = record_infeasible_model(
                    results_dir=results_dir,
                    recipe=recipe,
                    reason=str(ready_info.get("reason", "vllm_startup_failed")),
                    log_path=vllm_log_path,
                    failed_gates=["startup"],
                    extra=ready_info,
                )
                run_summary["infeasible"].append(infeasible_rec)
                marked_infeasible = True
                continue

            # 4. Run perf/qualification.py (Q1-Q4, Q5a, Q5b) with TimeoutExpired protection (Issue #6)
            q_t0 = time.monotonic()
            try:
                if eff_hooks.run_qualification is not None:
                    qual_raw = eff_hooks.run_qualification(recipe, profile_dir, config)
                    qual = (
                        qual_raw
                        if "core_passed" in qual_raw and "q5a_passed" in qual_raw
                        else parse_qualification_report(qual_raw)
                    )
                else:
                    qual = _default_run_qualification(recipe, profile_dir, config)
            except subprocess.TimeoutExpired as exc:
                qual = {
                    "core_passed": False,
                    "q5a_passed": False,
                    "q5b_passed": False,
                    "failed_core_gates": ["qualification_timeout"],
                    "timed_out": True,
                    "timeout_sec": exc.timeout,
                    "raw": {
                        "error": "TimeoutExpired",
                        "timeout_sec": exc.timeout,
                        "stdout_tail": _decode_stream_tail(exc.stdout, 2000),
                        "stderr_tail": _decode_stream_tail(exc.stderr, 2000),
                    },
                }
            timings_sec["qualification_sec"] = round(time.monotonic() - q_t0, 2)

            if not qual.get("core_passed", False):
                reason = (
                    f"qualification_timeout ({qual.get('timeout_sec')}s)"
                    if qual.get("timed_out")
                    else f"qualification_core_failed: {qual.get('failed_core_gates', [])}"
                )
                infeasible_rec = record_infeasible_model(
                    results_dir=results_dir,
                    recipe=recipe,
                    reason=reason,
                    log_path=vllm_log_path,
                    failed_gates=list(qual.get("failed_core_gates", [])),
                    extra={"qualification": qual},
                )
                run_summary["infeasible"].append(infeasible_rec)
                marked_infeasible = True
                continue

            # 5. Run benchmark pipeline in canonical order (atomic & resumable per valid summary.json)
            for step_name in BENCHMARK_PIPELINE_STEPS:
                step_dir = profile_dir / step_name
                if _has_valid_summary(step_dir):
                    logger.info("Resuming %s: %s/summary.json already exists", profile_id, step_name)
                    bench_statuses[step_name] = "skipped_cached"
                    timings_sec[f"{step_name}_sec"] = 0.0
                    continue

                step_t0 = time.monotonic()
                try:
                    if eff_hooks.run_step is not None:
                        res = eff_hooks.run_step(step_name, recipe, profile_dir, qual, config)
                    else:
                        res = _default_run_benchmark_step(step_name, recipe, profile_dir, qual, config)
                except Exception as exc:
                    res = {
                        "status": "failed",
                        "returncode": 1,
                        "error": f"{type(exc).__name__}: {exc}",
                        "oom_detected": False,
                    }
                timings_sec[f"{step_name}_sec"] = round(time.monotonic() - step_t0, 2)

                rc = int(res.get("returncode", 0) or 0)
                status = str(res.get("status", "completed" if rc == 0 else "failed"))
                summary_ok = _has_valid_summary(step_dir)
                step_ok = (
                    rc == 0
                    and status in ("completed", "tool_calling_unsupported", "skipped_cached")
                    and summary_ok
                )

                if step_ok:
                    bench_statuses[step_name] = status
                    continue

                # Step failed or omitted a valid summary.json!
                bench_statuses[step_name] = "failed_missing_summary" if (rc == 0 and not summary_ok) else "failed"

                # Check vLLM crash/OOM circuit breaker first
                server_dead = (
                    isinstance(server_handle, VLLMServerManager)
                    and server_handle.proc is not None
                    and server_handle.proc.poll() is not None
                )
                vllm_oom = bool(res.get("oom_detected")) or is_oom_log(read_log_tail(vllm_log_path, 80))
                if vllm_oom or server_dead:
                    infeasible_rec = record_infeasible_model(
                        results_dir=results_dir,
                        recipe=recipe,
                        reason=f"vllm_oom_or_crash_during_{step_name}",
                        log_path=vllm_log_path,
                        failed_gates=[step_name],
                        extra={"step_result": res},
                    )
                    run_summary["infeasible"].append(infeasible_rec)
                    marked_infeasible = True
                    break

                # Issue #5: Abort this model as failed/incomplete WITHOUT writing COMPLETE.json
                # so resume retries cleanly on the missing/failed step(s).
                model_failed = True
                failure_info = {
                    "profile_id": recipe.profile_id,
                    "failed_step": step_name,
                    "returncode": rc,
                    "step_status": status,
                    "summary_valid": summary_ok,
                    "benchmark_statuses": dict(bench_statuses),
                    "reason": (
                        f"step '{step_name}' exited rc={rc} (status={status!r}, summary_valid={summary_ok})"
                    ),
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                }
                logger.error(
                    "Aborting %s without COMPLETE.json: %s",
                    recipe.profile_id,
                    failure_info["reason"],
                )
                break
        finally:
            teardown_info = _stop_current_server()

        if marked_infeasible:
            continue

        # Double-check ALL required benchmarks have valid summary.json before writing COMPLETE.json
        missing_summaries = [
            s for s in BENCHMARK_PIPELINE_STEPS if not _has_valid_summary(profile_dir / s)
        ]
        if model_failed or missing_summaries:
            if failure_info is None:
                failure_info = {
                    "profile_id": recipe.profile_id,
                    "failed_step": missing_summaries[0],
                    "returncode": 1,
                    "step_status": "missing_summary",
                    "summary_valid": False,
                    "missing_summaries": missing_summaries,
                    "benchmark_statuses": dict(bench_statuses),
                    "reason": f"Missing or invalid summary.json for steps: {missing_summaries}",
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                }
            failure_info["teardown"] = teardown_info
            run_summary["failed"].append(failure_info)
            continue

        # 6. Write atomic COMPLETE.json ONLY when ALL required benchmarks succeeded with valid summaries
        total_wall_sec = round(time.monotonic() - model_t0, 2)
        gpu_active_sec = round(
            sum(
                v
                for k, v in timings_sec.items()
                if k != "vllm_download_sec"
            ),
            2,
        )
        timings_sec["total_wall_sec"] = total_wall_sec
        timings_sec["total_gpu_sec"] = gpu_active_sec

        complete_payload = {
            "schema_version": "orchestrator_complete_v1",
            "status": "completed",
            "profile_id": recipe.profile_id,
            "model_name": recipe.model_name,
            "lab": recipe.lab,
            "hf_repository": recipe.hf_repository,
            "hf_revision": recipe.hf_revision,
            "qualification": {
                "core_passed": bool(qual.get("core_passed", True)),
                "q5a_passed": bool(qual.get("q5a_passed", True)),
                "q5b_passed": bool(qual.get("q5b_passed", True)),
            },
            "benchmark_statuses": bench_statuses,
            "timings_sec": timings_sec,
            "teardown": teardown_info,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(complete_path, complete_payload)
        run_summary["completed"].append(complete_payload)

        # Optional durable Blob Storage sync immediately after each model completes (Issue #9)
        if config.sync_blob:
            _sync_model_to_blob(
                profile_dir=profile_dir,
                results_dir=results_dir,
                recipe=recipe,
                config=config,
                hooks=eff_hooks,
            )

    # 7. Pilot timing breakdown & Wave 1/Wave 2 budget projection
    if config.pilot_mode:
        budget_report = write_pilot_budget_report(
            results_dir=results_dir,
            completed_profiles=run_summary["completed"],
            catalog=eff_catalog,
        )
        run_summary["pilot_budget_report"] = budget_report

    run_summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    return run_summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Autonomous Single-A100 vLLM benchmark queue orchestrator")
    p.add_argument("--queue", type=Path, required=True, help="Queue YAML path or name (e.g. recipes/queues/pilot.yaml)")
    p.add_argument("--results-dir", type=Path, required=True, help="Results root directory (e.g. /mnt/nvme/results)")
    p.add_argument("--data-dir", type=Path, required=True, help="Datasets root directory (e.g. /mnt/nvme/datasets)")
    p.add_argument("--logs-dir", type=Path, default=None, help="vLLM log directory (default: <results_dir>/../logs)")
    p.add_argument("--hf-cache-dir", type=Path, default=None, help="Hugging Face cache directory")
    p.add_argument("--aec-bench-root", type=Path, default=None, help="Path to cloned nomic-ai/aec-bench repo")
    p.add_argument("--nomic-manifest", type=Path, default=DEFAULT_NOMIC_MANIFEST)
    p.add_argument("--node-slot", type=str, default=None, help="Node slot for multi-node queues (e.g. node0 or node1)")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--min-free-gib", type=float, default=DEFAULT_MIN_FREE_GIB)
    p.add_argument("--startup-timeout-sec", type=float, default=DEFAULT_STARTUP_TIMEOUT_SEC)
    p.add_argument("--single-turn-concurrency", type=int, default=24)
    p.add_argument("--archsi-manifest", type=Path, default=None)
    p.add_argument("--archsi-per-subtask", type=int, default=6)
    p.add_argument("--archsi-probe-per-subtask", type=int, default=3)
    p.add_argument("--fpqa-n-per-family", type=int, default=10)
    p.add_argument("--nomic-workers", type=int, default=8)
    p.add_argument("--nomic-max-turns", type=int, default=15)
    p.add_argument("--nomic-trial-timeout", type=float, default=240.0)
    p.add_argument("--perf-phase-seconds", type=float, default=25.0)
    p.add_argument("--perf-ramp-seconds", type=float, default=8.0)
    p.add_argument("--perf-layer-a-requests", type=int, default=3)
    p.add_argument("--pilot-mode", action="store_true", help="Write pilot_budget_report.json estimating Wave 1/2 budgets")
    p.add_argument("--sync-blob", action="store_true", help="Run infra/aks/blob_sync.sh after each completed model")
    p.add_argument("--vllm-bin", type=str, default="vllm")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args(argv)

    cfg = OrchestratorConfig(
        queue_path=args.queue,
        results_dir=args.results_dir,
        data_dir=args.data_dir,
        logs_dir=args.logs_dir,
        hf_cache_dir=args.hf_cache_dir,
        aec_bench_root=args.aec_bench_root,
        nomic_manifest_path=args.nomic_manifest,
        node_slot=args.node_slot,
        host=args.host,
        port=args.port,
        min_free_gib=args.min_free_gib,
        startup_timeout_sec=args.startup_timeout_sec,
        single_turn_concurrency=args.single_turn_concurrency,
        archsi_manifest_path=args.archsi_manifest,
        archsi_per_subtask=args.archsi_per_subtask,
        archsi_probe_per_subtask=args.archsi_probe_per_subtask,
        fpqa_n_per_family=args.fpqa_n_per_family,
        nomic_workers=args.nomic_workers,
        nomic_max_turns=args.nomic_max_turns,
        nomic_trial_timeout=args.nomic_trial_timeout,
        perf_phase_seconds=args.perf_phase_seconds,
        perf_ramp_seconds=args.perf_ramp_seconds,
        perf_layer_a_requests=args.perf_layer_a_requests,
        pilot_mode=args.pilot_mode,
        sync_blob=args.sync_blob,
        vllm_bin=args.vllm_bin,
    )
    summary = run_queue(cfg)
    print(
        f"Orchestrator finished queue={summary['queue_id']}: "
        f"completed={len(summary['completed'])} "
        f"skipped={len(summary['skipped_completed'])} "
        f"failed={len(summary['failed'])} "
        f"infeasible={len(summary['infeasible'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
