"""Three-layer vLLM inference, power, SLO, and shared-GPU cost benchmark suite.

Implements METHODOLOGY.md §6 against a single-A100 80GiB vLLM OpenAI endpoint:
  - Layer A: Single-stream multimodal payloads (1-sheet ~2K+1 PNG, 5-sheet ~16K+5 PNGs,
    15-sheet ~48K+15 PNGs -> 512 out, c=1, warmup + measured warm requests, cache_salt isolated).
  - Layer B (AA-SLT): Stepped concurrency c in [1, 2, 4, 8, 16, 32] with ramp + steady-state
    window, early stop on aggregate TPS plateau or >5% error/OOM rate, ignore_eos aware.
  - Layer C (aa-agentperf): Multi-turn AEC trajectory replay (real Nomic JSONL or built-in
    synthetic 6-turn architectural PDF trajectories) at c in [1, 2, 4, 8] in cache-off baseline
    (and optional per-trajectory-salt APC mode), computing P25 speed, P95 TTFT, Interactive &
    Batch SLO max concurrent agents, shared-GPU `gpu_sec_per_task`, `$/100 tasks` across Azure
    centralus PAYG/1yr-RI/3yr-RI/Spot & u in {0.25, 0.50, 0.80}, `$/1M output tokens`, and
    `throughput_per_kw`.
"""

from __future__ import annotations

import asyncio
import copy
import datetime as dt
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from perf import json_dumps_bytes, json_loads, write_json_atomic
from perf.qualification import (
    QualificationReport,
    png_data_uri,
    run_qualification,
)
from perf.sse_client import CLIENT_ID, DirectSSEClient, SSERequestResult
from perf.telemetry import (
    DEFAULT_INTERVAL_MS,
    NvidiaTelemetryCollector,
    PowerSummary,
)
from recipes.loader import ModelRecipe, load_recipe

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRICING_PATH = REPO_ROOT / "infra" / "azure-centralus-pricing-2026-11-29.json"

UTILIZATIONS: tuple[float, ...] = (0.25, 0.50, 0.80)
HEADLINE_UTILIZATION = 0.50

# SLO thresholds (METHODOLOGY.md §6.2)
INTERACTIVE_SLO_MIN_P25_TPS = 30.0
INTERACTIVE_SLO_MAX_P95_TTFT_S = 5.0
BATCH_SLO_MIN_P25_TPS = 10.0
BATCH_SLO_MAX_P95_TTFT_S = 15.0
MAX_ERROR_RATE = 0.05

# Layer A canonical multimodal drawing shapes
LAYER_A_SHAPES: tuple[dict[str, Any], ...] = (
    {"shape_id": "sheet_1", "target_prompt_tokens": 2000, "num_images": 1, "max_tokens": 512},
    {"shape_id": "sheet_5", "target_prompt_tokens": 16000, "num_images": 5, "max_tokens": 512},
    {"shape_id": "sheet_15", "target_prompt_tokens": 48000, "num_images": 15, "max_tokens": 512},
)


def load_azure_pricing(pricing_path: Path = DEFAULT_PRICING_PATH) -> dict[str, float]:
    """Load Standard_NC24ads_A100_v4 hourly USD rates from the pinned centralus snapshot."""
    doc = json_loads(pricing_path.read_bytes())
    sku = doc["compute"]["Standard_NC24ads_A100_v4"]
    return {
        "payg": float(sku["payg_per_hour"]),
        "savings_plan_1yr": float(sku["savings_plan_1yr_per_hour"]),
        "reserved_1yr": float(sku["reserved_1yr_effective_per_hour"]),
        "savings_plan_3yr": float(sku["savings_plan_3yr_per_hour"]),
        "reserved_3yr": float(sku["reserved_3yr_effective_per_hour"]),
        "spot": float(sku["spot_per_hour"]),
    }


def compute_gpu_sec_per_task(elapsed_paid_gpu_sec: float, completed_tasks: int) -> float | None:
    """Shared-GPU wall seconds amortized over concurrently completed tasks."""
    if completed_tasks <= 0 or elapsed_paid_gpu_sec < 0.0:
        return None
    return elapsed_paid_gpu_sec / float(completed_tasks)


def compute_cost_per_100_tasks(
    gpu_sec_per_task: float,
    rate_per_hour_usd: float,
    utilization: float,
) -> float:
    """Self-hosted USD per 100 completed AEC tasks (METHODOLOGY.md §6.3)."""
    if utilization <= 0.0 or utilization > 1.0:
        raise ValueError(f"utilization must be in (0, 1], got {utilization}")
    return 100.0 * (rate_per_hour_usd / (3600.0 * utilization)) * gpu_sec_per_task


def compute_cost_per_1m_output_tokens(
    sustained_aggregate_tps: float,
    rate_per_hour_usd: float,
    utilization: float,
) -> float | None:
    """Effective self-hosted USD per 1M output tokens (METHODOLOGY.md §6.3)."""
    if utilization <= 0.0 or utilization > 1.0:
        raise ValueError(f"utilization must be in (0, 1], got {utilization}")
    if sustained_aggregate_tps <= 0.0:
        return None
    return (rate_per_hour_usd / (3600.0 * sustained_aggregate_tps * utilization)) * 1_000_000.0


def compute_throughput_per_kw(
    sustained_aggregate_tps: float | None,
    mean_power_w: float | None,
) -> float | None:
    """Aggregate output tokens/sec normalized per measured GPU kilowatt."""
    if sustained_aggregate_tps is None or sustained_aggregate_tps <= 0.0:
        return None
    if mean_power_w is None or mean_power_w <= 0.0:
        return None
    return sustained_aggregate_tps / (mean_power_w / 1000.0)


def build_cost_tables(
    *,
    gpu_sec_per_task: float | None,
    sustained_aggregate_tps: float | None,
    rates: dict[str, float],
    utilizations: Sequence[float] = UTILIZATIONS,
) -> dict[str, Any]:
    """Build $/100 tasks and $/1M output tokens tables across pricing tiers and utilizations."""
    cost_100_tasks: dict[str, dict[str, float | None]] = {}
    cost_1m_out: dict[str, dict[str, float | None]] = {}
    for tier, rate in rates.items():
        cost_100_tasks[tier] = {}
        cost_1m_out[tier] = {}
        for u in utilizations:
            u_key = f"u_{int(round(u * 100))}"
            cost_100_tasks[tier][u_key] = (
                compute_cost_per_100_tasks(gpu_sec_per_task, rate, u)
                if gpu_sec_per_task is not None
                else None
            )
            cost_1m_out[tier][u_key] = (
                compute_cost_per_1m_output_tokens(sustained_aggregate_tps, rate, u)
                if sustained_aggregate_tps is not None
                else None
            )
    return {
        "pricing_rates_usd_per_hour": dict(rates),
        "cost_per_100_tasks_usd": cost_100_tasks,
        "cost_per_1m_output_tokens_usd": cost_1m_out,
    }


def _build_aec_filler_text(target_tokens: int, *, salt_label: str) -> str:
    """Generate deterministic AEC specification text approximating target_tokens (~4 chars/tok)."""
    base_block = (
        "ARCHITECTURAL SPECIFICATION SCHEDULE — DIVISION 08 OPENINGS & DIVISION 09 FINISHES: "
        "Room A-101 Lobby 142.5 m2 clear height 3.60 m, Door D-101 1050x2150 mm 90-min fire-rated "
        "hollow metal frame with closer and ADA 815 mm clear opening; Corridor C-102 width 1830 mm "
        "egress travel distance 34.2 m to Stair S-01; Structural Grid A1-D6 composite beam W18x35 "
        "bearing on concrete shear wall SW-02, slab edge recess 50 mm, MEP duct clash check clear. "
    )
    approx_chars = max(64, target_tokens * 4)
    header = f"[Request {salt_label}] Architectural drawing review specification packet:\n"
    repeats = max(1, (approx_chars - len(header)) // len(base_block) + 1)
    body = (base_block * repeats)[: max(0, approx_chars - len(header))]
    return header + body


def _make_multimodal_messages(
    *,
    prompt_text: str,
    image_uris: Sequence[str],
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for uri in image_uris:
        content.append({"type": "image_url", "image_url": {"url": uri}})
    messages.append({"role": "user", "content": content})
    return messages


def _percentiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p25": None, "p50": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def _build_synthetic_aec_trajectories(
    num_trajectories: int = 8,
    *,
    max_tokens_per_turn: int = 256,
    image_width: int = 384,
    image_height: int = 256,
) -> list[dict[str, Any]]:
    """Built-in 6-turn architectural PDF review trajectories matching Nomic AEC-Bench cadence."""
    trajectories: list[dict[str, Any]] = []
    system_prompt = (
        "You are an architectural plan reviewer inspecting multi-sheet construction PDF drawings. "
        "Verify schedules, egress codes, dimensions, cross-sheet callouts, and emit JSONL findings."
    )
    for t_idx in range(num_trajectories):
        sheet_uri_1 = png_data_uri(image_width, image_height, variant=t_idx * 2)
        sheet_uri_2 = png_data_uri(image_width, image_height, variant=t_idx * 2 + 1)
        turns = [
            {
                "turn_index": 0,
                "user_text": (
                    f"Trajectory {t_idx:02d} Turn 1/6 — Sheet A-101 Plan Inspection: "
                    "Identify sheet scale, north arrow orientation, structural grid lines, and room count."
                ),
                "images": [sheet_uri_1],
                "max_tokens": max_tokens_per_turn,
            },
            {
                "turn_index": 1,
                "user_text": (
                    "Turn 2/6 — Door & Window Schedule Audit: Cross-check door tags D-101 through D-108 "
                    "against the partition openings on A-101 and flag any missing hardware or rating tags."
                ),
                "images": [],
                "max_tokens": max_tokens_per_turn,
            },
            {
                "turn_index": 2,
                "user_text": (
                    "Turn 3/6 — Enlarged Detail & ADA Egress Check: Inspect enlarged corridor/restroom detail "
                    "sheet A-401 for 815 mm clear door width, 1525 mm turning circle, and egress width compliance."
                ),
                "images": [sheet_uri_2],
                "max_tokens": max_tokens_per_turn,
            },
            {
                "turn_index": 3,
                "user_text": (
                    "Turn 4/6 — Cross-Reference Tracing: Verify section cut callout 3/A-502 and structural "
                    "detail S-301 references match sheet titles and grid intersection B4."
                ),
                "images": [],
                "max_tokens": max_tokens_per_turn,
            },
            {
                "turn_index": 4,
                "user_text": (
                    "Turn 5/6 — Draft Pre-Construction RFI Summary: Summarize concrete discrepancies with "
                    "sheet numbers, grid coordinates, and code citations."
                ),
                "images": [],
                "max_tokens": max_tokens_per_turn,
            },
            {
                "turn_index": 5,
                "user_text": (
                    "Turn 6/6 — Final JSONL Defect Output: Emit one JSON object per verified finding with "
                    "fields sheet, grid, category, severity, and recommendation."
                ),
                "images": [],
                "max_tokens": max_tokens_per_turn,
            },
        ]
        trajectories.append(
            {
                "trajectory_id": f"aec-synth-{t_idx:02d}",
                "system_prompt": system_prompt,
                "turns": turns,
            }
        )
    return trajectories


def _normalize_loaded_turn(
    turn: dict[str, Any],
    *,
    default_index: int,
    inherited_tools: list[dict[str, Any]] | None = None,
    inherited_tool_choice: Any = None,
) -> dict[str, Any]:
    """Normalize one trajectory turn while preserving full OpenAI request snapshot fields."""
    raw_idx = turn.get("turn_index")
    if raw_idx is None:
        raw_idx = turn.get("conversation_idx")
    turn_idx = int(raw_idx) if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else default_index

    norm: dict[str, Any] = dict(turn)
    norm["turn_index"] = turn_idx

    raw_messages = turn.get("messages")
    if isinstance(raw_messages, list) and raw_messages:
        if not all(isinstance(m, dict) and isinstance(m.get("role"), str) for m in raw_messages):
            raise ValueError(f"turn {turn_idx} contains invalid OpenAI message entries")
        norm["messages"] = copy.deepcopy(raw_messages)

    raw_tools = turn.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        norm["tools"] = copy.deepcopy(raw_tools)
    elif inherited_tools:
        norm["tools"] = copy.deepcopy(inherited_tools)

    if norm.get("tool_choice") is None and inherited_tool_choice is not None:
        norm["tool_choice"] = copy.deepcopy(inherited_tool_choice)

    delay_raw = turn.get("simulated_tool_delay_ms_after")
    if isinstance(delay_raw, (int, float)) and not isinstance(delay_raw, bool) and float(delay_raw) > 0.0:
        norm["simulated_tool_delay_ms_after"] = float(delay_raw)
    else:
        norm["simulated_tool_delay_ms_after"] = 0.0

    return norm


def _resolve_turn_max_tokens(turn: dict[str, Any], default_max_tokens: int) -> int:
    """Resolve target output token count for a Layer C turn."""
    for key in ("target_output_tokens", "recorded_completion_tokens", "max_tokens"):
        val = turn.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and int(val) > 0:
            return int(val)
    return max(1, int(default_max_tokens))


def _resolve_turn_delay_ms(turn: dict[str, Any]) -> float:
    """Resolve simulated client-side tool execution pause (ms) after a turn."""
    raw = turn.get("simulated_tool_delay_ms_after")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and float(raw) > 0.0:
        return float(raw)
    return 0.0


def load_trajectories_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load recorded multi-turn AEC trajectories JSONL.

    Supports both:
      1. Trajectory-per-line JSONL (`{"trajectory_id": ..., "turns": [...]}`), preserving
         full recorded OpenAI request snapshots (`messages` incl. assistant/tool roles,
         `tools`, `tool_choice`, `target_output_tokens`, `simulated_tool_delay_ms_after`)
         as well as legacy `user_text`/`images` trajectories.
      2. Flat `aa-agentperf-local` / `nomic_aec/turns.jsonl` TraceRow JSONL (one turn per
         line with `conversation_id`, `conversation_idx`, `messages`, `tools`,
         `target_output_tokens`, `simulated_tool_delay_ms_after`), automatically grouped
         by `conversation_id` in turn order.
    """
    trajectories: list[dict[str, Any]] = []
    flat_groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    row_seq = 0

    for raw in path.read_bytes().splitlines():
        if not raw.strip():
            continue
        obj = json_loads(raw)
        if not isinstance(obj, dict):
            continue

        if isinstance(obj.get("turns"), list) and obj["turns"]:
            traj_tools = obj.get("tools") if isinstance(obj.get("tools"), list) and obj["tools"] else None
            traj_tool_choice = obj.get("tool_choice")
            norm_turns = [
                _normalize_loaded_turn(
                    t,
                    default_index=idx,
                    inherited_tools=traj_tools,
                    inherited_tool_choice=traj_tool_choice,
                )
                for idx, t in enumerate(obj["turns"])
                if isinstance(t, dict)
            ]
            if not norm_turns:
                continue
            traj_entry: dict[str, Any] = {
                "trajectory_id": str(
                    obj.get("trajectory_id") or obj.get("conversation_id") or f"traj-{len(trajectories):02d}"
                ),
                "turns": norm_turns,
            }
            if obj.get("system_prompt") is not None:
                traj_entry["system_prompt"] = str(obj["system_prompt"])
            if traj_tools is not None:
                traj_entry["tools"] = copy.deepcopy(traj_tools)
            if traj_tool_choice is not None:
                traj_entry["tool_choice"] = copy.deepcopy(traj_tool_choice)
            trajectories.append(traj_entry)
        elif isinstance(obj.get("messages"), list) and obj["messages"]:
            conv_id = str(
                obj.get("conversation_id")
                or obj.get("trajectory_id")
                or obj.get("task_id")
                or "traj-00"
            )
            flat_groups.setdefault(conv_id, []).append((row_seq, obj))
            row_seq += 1

    for conv_id, indexed_rows in flat_groups.items():
        indexed_rows.sort(
            key=lambda pair: (
                int(pair[1]["conversation_idx"])
                if isinstance(pair[1].get("conversation_idx"), int)
                and not isinstance(pair[1].get("conversation_idx"), bool)
                else (
                    int(pair[1]["turn_index"])
                    if isinstance(pair[1].get("turn_index"), int)
                    and not isinstance(pair[1].get("turn_index"), bool)
                    else pair[0]
                ),
                pair[0],
            )
        )
        norm_turns = [
            _normalize_loaded_turn(row, default_index=pos)
            for pos, (_, row) in enumerate(indexed_rows)
        ]
        trajectories.append({"trajectory_id": conv_id, "turns": norm_turns})

    if not trajectories:
        raise ValueError(f"no valid trajectories found in {path}")
    return trajectories


@dataclass
class PerfSuiteConfig:
    """Configuration knobs for the 3-layer vLLM performance suite."""

    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str | None = None
    pricing_path: Path = DEFAULT_PRICING_PATH
    layers: tuple[str, ...] = ("A", "B", "C")
    layer_a_warmup: int = 2
    layer_a_requests: int = 5
    layer_b_concurrencies: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    layer_b_ramp_seconds: float = 10.0
    layer_b_phase_seconds: float = 45.0
    layer_b_prompt_tokens: int = 4000
    layer_b_max_tokens: int = 512
    layer_c_concurrencies: tuple[int, ...] = (1, 2, 4, 8)
    layer_c_waves: int = 1
    layer_c_max_tokens: int = 256
    include_apc_mode: bool = False
    trajectories_jsonl: Path | None = None
    timeout_seconds: float = 300.0
    enable_telemetry: bool = True
    telemetry_interval_ms: int = DEFAULT_INTERVAL_MS
    telemetry_executable: str = "nvidia-smi"
    telemetry_command_builder: Callable[[tuple[str, ...]], Sequence[str]] | None = None
    image_width: int = 384
    image_height: int = 256
    layer_a_shapes: tuple[dict[str, Any], ...] = LAYER_A_SHAPES


class _TurnsLogWriter:
    """Incremental JSONL logger for every measured request/turn."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self.path, "wb")

    def write(self, record: dict[str, Any]) -> None:
        self._handle.write(json_dumps_bytes(record) + b"\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def _base_sampling(recipe: ModelRecipe) -> dict[str, Any]:
    return recipe.sampling.to_request_params()


def _reduce_phase_power(
    collector: NvidiaTelemetryCollector | None,
    *,
    start_ns: int,
    end_ns: int,
    phase_id: str,
) -> PowerSummary | None:
    if collector is None:
        return None
    return collector.reduce(start_ns=start_ns, end_ns=end_ns, phase_id=phase_id)


async def _run_layer_a(
    client: DirectSSEClient,
    recipe: ModelRecipe,
    served_model: str,
    config: PerfSuiteConfig,
    turns_log: _TurnsLogWriter,
    collector: NvidiaTelemetryCollector | None,
    phase_powers: list[PowerSummary],
) -> dict[str, Any]:
    """Layer A: single-stream multimodal payloads (1-sheet, 5-sheet, 15-sheet -> 512 out)."""
    shapes_out: dict[str, Any] = {}
    sampling = _base_sampling(recipe)

    for shape in config.layer_a_shapes:
        shape_id = str(shape["shape_id"])
        target_tokens = int(shape["target_prompt_tokens"])
        num_images = int(shape["num_images"])
        max_tokens = int(shape["max_tokens"])

        # Guard reduced-context models (e.g., 32768 cap) from 48K 15-sheet OOM/400 rejection.
        if target_tokens + max_tokens > recipe.max_model_len:
            shapes_out[shape_id] = {
                "status": "skipped_exceeds_max_model_len",
                "target_prompt_tokens": target_tokens,
                "num_images": num_images,
                "max_tokens": max_tokens,
                "recipe_max_model_len": recipe.max_model_len,
            }
            continue

        image_uris = [
            png_data_uri(config.image_width, config.image_height, variant=idx)
            for idx in range(num_images)
        ]

        # Warmup requests (not included in headline stats)
        for w in range(config.layer_a_warmup):
            salt = f"layerA-{shape_id}-warm-{w:03d}"
            payload = {
                "model": served_model,
                "messages": _make_multimodal_messages(
                    prompt_text=_build_aec_filler_text(target_tokens, salt_label=salt),
                    image_uris=image_uris,
                ),
                "max_tokens": max_tokens,
                "cache_salt": salt,
                **sampling,
            }
            await client.stream_chat_completion(payload)

        measured_results: list[SSERequestResult] = []
        phase_start_ns = time.monotonic_ns()
        for r in range(config.layer_a_requests):
            salt = f"layerA-{shape_id}-req-{r:03d}"
            payload = {
                "model": served_model,
                "messages": _make_multimodal_messages(
                    prompt_text=_build_aec_filler_text(target_tokens, salt_label=salt),
                    image_uris=image_uris,
                ),
                "max_tokens": max_tokens,
                "cache_salt": salt,
                **sampling,
            }
            res = await client.stream_chat_completion(payload)
            measured_results.append(res)
            turns_log.write(
                {
                    "layer": "A",
                    "shape_id": shape_id,
                    "request_index": r,
                    "cache_salt": salt,
                    **res.to_summary_dict(),
                }
            )
        phase_end_ns = time.monotonic_ns()

        ok = [r for r in measured_results if r.error is None and r.http_status == 200]
        pw = _reduce_phase_power(
            collector, start_ns=phase_start_ns, end_ns=phase_end_ns, phase_id=f"layerA_{shape_id}"
        )
        if pw is not None:
            phase_powers.append(pw)

        shapes_out[shape_id] = {
            "status": "ok" if ok else "failed",
            "target_prompt_tokens": target_tokens,
            "num_images": num_images,
            "max_tokens": max_tokens,
            "warmup_requests": config.layer_a_warmup,
            "measured_requests": len(measured_results),
            "succeeded_requests": len(ok),
            "error_rate": 1.0 - (len(ok) / max(1, len(measured_results))),
            "ttft_s": _percentiles([r.ttft_s for r in ok if r.ttft_s is not None]),
            "ttfa_s": _percentiles([r.ttfa_s for r in ok if r.ttfa_s is not None]),
            "decode_tps": _percentiles([r.decode_tps for r in ok if r.decode_tps is not None]),
            "output_tps": _percentiles([r.output_tps for r in ok if r.output_tps is not None]),
            "e2e_s": _percentiles([r.e2e_s for r in ok]),
            "prompt_tokens_median": (
                float(np.median([r.prompt_tokens for r in ok if r.prompt_tokens is not None]))
                if any(r.prompt_tokens is not None for r in ok)
                else None
            ),
            "completion_tokens_median": (
                float(np.median([r.completion_tokens for r in ok if r.completion_tokens is not None]))
                if any(r.completion_tokens is not None for r in ok)
                else None
            ),
            "power": pw.to_json_dict() if pw is not None else None,
        }

    return {"shapes": shapes_out}


async def _run_layer_b(
    client: DirectSSEClient,
    recipe: ModelRecipe,
    served_model: str,
    config: PerfSuiteConfig,
    *,
    use_ignore_eos: bool,
    rates: dict[str, float],
    turns_log: _TurnsLogWriter,
    collector: NvidiaTelemetryCollector | None,
    phase_powers: list[PowerSummary],
) -> dict[str, Any]:
    """Layer B (AA-SLT): stepped concurrency load test with ramp, steady-state & plateau stop."""
    output_policy = "ignore_eos_exact" if use_ignore_eos else "natural_eos_non_comparable"
    sampling = _base_sampling(recipe)
    img_uri = png_data_uri(config.image_width, config.image_height, variant=0)

    levels: list[dict[str, Any]] = []
    peak_agg_tps = 0.0
    prev_agg_tps: float | None = None
    stop_reason: str | None = None

    for concurrency in config.layer_b_concurrencies:
        phase_id = f"layerB_c{concurrency}"
        ramp_s = max(0.0, config.layer_b_ramp_seconds)
        steady_s = max(0.05, config.layer_b_phase_seconds)

        start_wall_ns = time.monotonic_ns()
        steady_start_ns = start_wall_ns + int(ramp_s * 1e9)
        phase_end_ns = steady_start_ns + int(steady_s * 1e9)

        steady_results: list[SSERequestResult] = []
        total_requests_in_steady = 0
        seq_counter = 0

        async def worker(worker_id: int) -> None:
            nonlocal seq_counter, total_requests_in_steady
            while time.monotonic_ns() < phase_end_ns:
                seq_counter += 1
                salt = f"layerB-c{concurrency}-w{worker_id}-n{seq_counter:05d}"
                payload: dict[str, Any] = {
                    "model": served_model,
                    "messages": _make_multimodal_messages(
                        prompt_text=_build_aec_filler_text(config.layer_b_prompt_tokens, salt_label=salt),
                        image_uris=[img_uri],
                    ),
                    "max_tokens": config.layer_b_max_tokens,
                    "cache_salt": salt,
                    **sampling,
                }
                if use_ignore_eos:
                    payload["ignore_eos"] = True

                res = await client.stream_chat_completion(payload)
                # Count request if it finished during (or overlapped with) the steady-state window.
                if res.request_end_ns >= steady_start_ns and res.request_start_ns <= phase_end_ns:
                    total_requests_in_steady += 1
                    steady_results.append(res)
                    turns_log.write(
                        {
                            "layer": "B",
                            "concurrency": concurrency,
                            "worker_id": worker_id,
                            "output_policy": output_policy,
                            "cache_salt": salt,
                            **res.to_summary_dict(),
                        }
                    )

        await asyncio.gather(*(worker(w) for w in range(concurrency)))
        actual_end_ns = max(phase_end_ns, time.monotonic_ns())
        actual_steady_s = max(steady_s, (actual_end_ns - steady_start_ns) / 1e9)

        ok = [r for r in steady_results if r.error is None and r.http_status == 200]
        error_rate = 1.0 - (len(ok) / max(1, total_requests_in_steady)) if total_requests_in_steady else 1.0
        total_out_tokens = sum(r.completion_tokens or 0 for r in ok)
        agg_tps = total_out_tokens / actual_steady_s if actual_steady_s > 0 else 0.0

        pw = _reduce_phase_power(
            collector, start_ns=steady_start_ns, end_ns=actual_end_ns, phase_id=phase_id
        )
        if pw is not None:
            phase_powers.append(pw)
        mean_pw = pw.mean_power_w if pw is not None else None

        level_record = {
            "concurrency": concurrency,
            "output_policy": output_policy,
            "ramp_seconds": ramp_s,
            "steady_seconds": actual_steady_s,
            "steady_requests": total_requests_in_steady,
            "succeeded_requests": len(ok),
            "error_rate": error_rate,
            "total_output_tokens": total_out_tokens,
            "aggregate_output_tps": agg_tps,
            "per_request_output_tps": _percentiles([r.output_tps for r in ok if r.output_tps is not None]),
            "per_request_decode_tps": _percentiles([r.decode_tps for r in ok if r.decode_tps is not None]),
            "ttft_s": _percentiles([r.ttft_s for r in ok if r.ttft_s is not None]),
            "ttfa_s": _percentiles([r.ttfa_s for r in ok if r.ttfa_s is not None]),
            "throughput_per_kw": compute_throughput_per_kw(agg_tps, mean_pw),
            "cost_per_1m_output_tokens_usd": build_cost_tables(
                gpu_sec_per_task=None,
                sustained_aggregate_tps=agg_tps,
                rates=rates,
            )["cost_per_1m_output_tokens_usd"],
            "power": pw.to_json_dict() if pw is not None else None,
        }
        levels.append(level_record)

        if error_rate > MAX_ERROR_RATE:
            stop_reason = f"error_rate_exceeded_at_c{concurrency}"
            break
        if concurrency >= 4 and peak_agg_tps > 0.0:
            if agg_tps < peak_agg_tps * 0.95:
                stop_reason = f"aggregate_tps_degraded_at_c{concurrency}"
                break
            if prev_agg_tps is not None and prev_agg_tps > 0.0:
                gain = (agg_tps - prev_agg_tps) / prev_agg_tps
                if gain < 0.02:
                    stop_reason = f"aggregate_tps_plateau_at_c{concurrency}"
                    break
        peak_agg_tps = max(peak_agg_tps, agg_tps)
        prev_agg_tps = agg_tps

    return {
        "output_policy": output_policy,
        "levels": levels,
        "peak_aggregate_output_tps": peak_agg_tps,
        "stop_reason": stop_reason,
    }


async def _run_layer_c_mode(
    client: DirectSSEClient,
    recipe: ModelRecipe,
    served_model: str,
    config: PerfSuiteConfig,
    trajectories: list[dict[str, Any]],
    *,
    cache_mode: str,  # "cache_off" | "apc_per_trajectory_salt"
    use_ignore_eos: bool,
    rates: dict[str, float],
    turns_log: _TurnsLogWriter,
    collector: NvidiaTelemetryCollector | None,
    phase_powers: list[PowerSummary],
) -> dict[str, Any]:
    """Run Layer C multi-turn AEC trajectory replay across configured concurrency levels."""
    output_policy = "ignore_eos_exact" if use_ignore_eos else "natural_eos_non_comparable"
    sampling = _base_sampling(recipe)
    levels: list[dict[str, Any]] = []

    for concurrency in config.layer_c_concurrencies:
        phase_id = f"layerC_{cache_mode}_c{concurrency}"
        total_tasks = max(concurrency, concurrency * max(1, config.layer_c_waves))
        sem = asyncio.Semaphore(concurrency)

        turn_results: list[SSERequestResult] = []
        completed_tasks = 0
        failed_tasks = 0

        async def run_one_task(task_idx: int) -> None:
            nonlocal completed_tasks, failed_tasks
            traj = trajectories[task_idx % len(trajectories)]
            traj_id = str(traj.get("trajectory_id", f"traj-{task_idx:02d}"))
            traj_salt = f"layerC-{cache_mode}-c{concurrency}-t{task_idx:04d}"

            async with sem:
                messages: list[dict[str, Any]] = []
                if traj.get("system_prompt"):
                    messages.append({"role": "system", "content": str(traj["system_prompt"])})
                traj_tools = traj.get("tools") if isinstance(traj.get("tools"), list) and traj["tools"] else None
                traj_tool_choice = traj.get("tool_choice")
                turns = traj["turns"]
                task_ok = True
                for turn_pos, turn in enumerate(turns):
                    raw_t_idx = turn.get("turn_index")
                    if raw_t_idx is None:
                        raw_t_idx = turn.get("conversation_idx")
                    t_idx = (
                        int(raw_t_idx)
                        if isinstance(raw_t_idx, int) and not isinstance(raw_t_idx, bool)
                        else turn_pos
                    )

                    recorded_messages = turn.get("messages")
                    is_snapshot_turn = isinstance(recorded_messages, list) and len(recorded_messages) > 0
                    if is_snapshot_turn:
                        req_messages = copy.deepcopy(recorded_messages)
                    else:
                        user_text = str(turn.get("user_text", ""))
                        images = turn.get("images") or []
                        if images:
                            user_content: Any = [{"type": "text", "text": user_text}] + [
                                {"type": "image_url", "image_url": {"url": uri}} for uri in images
                            ]
                        else:
                            user_content = user_text
                        messages.append({"role": "user", "content": user_content})
                        req_messages = copy.deepcopy(messages)

                    req_salt = traj_salt if cache_mode == "apc_per_trajectory_salt" else f"{traj_salt}-turn{t_idx}"
                    max_tok = _resolve_turn_max_tokens(turn, config.layer_c_max_tokens)
                    payload: dict[str, Any] = {
                        "model": served_model,
                        "messages": req_messages,
                        "max_tokens": max_tok,
                        "cache_salt": req_salt,
                        **sampling,
                    }

                    turn_tools = turn.get("tools") if isinstance(turn.get("tools"), list) and turn["tools"] else traj_tools
                    if turn_tools:
                        payload["tools"] = copy.deepcopy(turn_tools)
                        turn_tool_choice = (
                            turn.get("tool_choice")
                            if turn.get("tool_choice") is not None
                            else traj_tool_choice
                        )
                        if turn_tool_choice is not None:
                            payload["tool_choice"] = copy.deepcopy(turn_tool_choice)

                    if use_ignore_eos:
                        payload["ignore_eos"] = True

                    delay_ms = _resolve_turn_delay_ms(turn)
                    applied_delay_ms = delay_ms if (delay_ms > 0.0 and turn_pos < len(turns) - 1) else 0.0

                    res = await client.stream_chat_completion(payload)
                    turn_results.append(res)
                    turns_log.write(
                        {
                            "layer": "C",
                            "cache_mode": cache_mode,
                            "concurrency": concurrency,
                            "task_index": task_idx,
                            "trajectory_id": traj_id,
                            "turn_index": t_idx,
                            "replay_mode": "recorded_snapshot" if is_snapshot_turn else "conversational",
                            "has_tools": bool(turn_tools),
                            "target_output_tokens": max_tok,
                            "simulated_tool_delay_ms_after": applied_delay_ms,
                            "output_policy": output_policy,
                            "cache_salt": req_salt,
                            **res.to_summary_dict(),
                        }
                    )
                    if res.error is not None or res.http_status != 200:
                        task_ok = False
                        break
                    if not is_snapshot_turn:
                        assistant_reply = res.answer_text or res.raw_content_text or "Acknowledged."
                        messages.append({"role": "assistant", "content": assistant_reply})
                    if applied_delay_ms > 0.0:
                        await asyncio.sleep(applied_delay_ms / 1000.0)

                if task_ok:
                    completed_tasks += 1
                else:
                    failed_tasks += 1

        batch_start_ns = time.monotonic_ns()
        await asyncio.gather(*(run_one_task(i) for i in range(total_tasks)))
        batch_end_ns = time.monotonic_ns()

        elapsed_paid_gpu_sec = max(1e-9, (batch_end_ns - batch_start_ns) / 1e9)
        gpu_sec_per_task = compute_gpu_sec_per_task(elapsed_paid_gpu_sec, completed_tasks)

        ok_turns = [r for r in turn_results if r.error is None and r.http_status == 200]
        error_rate = 1.0 - (len(ok_turns) / max(1, len(turn_results)))
        total_out_tokens = sum(r.completion_tokens or 0 for r in ok_turns)
        sustained_agg_tps = total_out_tokens / elapsed_paid_gpu_sec

        # Per-request speed: prefer decode_tps (falling back to output_tps when single-token)
        per_req_speeds = [
            r.decode_tps if r.decode_tps is not None else r.output_tps
            for r in ok_turns
            if (r.decode_tps is not None or r.output_tps is not None)
        ]
        speed_stats = _percentiles([float(v) for v in per_req_speeds if v is not None])
        output_tps_stats = _percentiles([r.output_tps for r in ok_turns if r.output_tps is not None])
        ttft_stats = _percentiles([r.ttft_s for r in ok_turns if r.ttft_s is not None])
        ttfa_stats = _percentiles([r.ttfa_s for r in ok_turns if r.ttfa_s is not None])

        p25_speed = speed_stats["p25"]
        p95_ttft = ttft_stats["p95"]

        interactive_pass = (
            completed_tasks > 0
            and error_rate <= MAX_ERROR_RATE
            and p25_speed is not None
            and p25_speed >= INTERACTIVE_SLO_MIN_P25_TPS
            and p95_ttft is not None
            and p95_ttft <= INTERACTIVE_SLO_MAX_P95_TTFT_S
        )
        batch_pass = (
            completed_tasks > 0
            and error_rate <= MAX_ERROR_RATE
            and p25_speed is not None
            and p25_speed >= BATCH_SLO_MIN_P25_TPS
            and p95_ttft is not None
            and p95_ttft <= BATCH_SLO_MAX_P95_TTFT_S
        )

        pw = _reduce_phase_power(
            collector, start_ns=batch_start_ns, end_ns=batch_end_ns, phase_id=phase_id
        )
        if pw is not None:
            phase_powers.append(pw)
        mean_pw = pw.mean_power_w if pw is not None else None

        cost_tables = build_cost_tables(
            gpu_sec_per_task=gpu_sec_per_task,
            sustained_aggregate_tps=sustained_agg_tps,
            rates=rates,
        )

        levels.append(
            {
                "concurrency": concurrency,
                "cache_mode": cache_mode,
                "output_policy": output_policy,
                "total_tasks": total_tasks,
                "completed_tasks": completed_tasks,
                "failed_tasks": failed_tasks,
                "total_turns": len(turn_results),
                "succeeded_turns": len(ok_turns),
                "error_rate": error_rate,
                "elapsed_paid_gpu_sec": elapsed_paid_gpu_sec,
                "gpu_sec_per_task": gpu_sec_per_task,
                "total_output_tokens": total_out_tokens,
                "sustained_aggregate_output_tps": sustained_agg_tps,
                "per_request_speed_tps": speed_stats,
                "per_request_output_tps": output_tps_stats,
                "ttft_s": ttft_stats,
                "ttfa_s": ttfa_stats,
                "p25_speed_tps": p25_speed,
                "p95_ttft_s": p95_ttft,
                "interactive_slo_passed": interactive_pass,
                "batch_slo_passed": batch_pass,
                "throughput_per_kw": compute_throughput_per_kw(sustained_agg_tps, mean_pw),
                "economics": cost_tables,
                "power": pw.to_json_dict() if pw is not None else None,
            }
        )

    interactive_max_c = max((lv["concurrency"] for lv in levels if lv["interactive_slo_passed"]), default=0)
    batch_max_c = max((lv["concurrency"] for lv in levels if lv["batch_slo_passed"]), default=0)

    # Select headline operating point: highest Interactive SLO concurrency -> Batch SLO -> c=1
    headline_level = None
    if interactive_max_c > 0:
        headline_level = next(lv for lv in levels if lv["concurrency"] == interactive_max_c)
    elif batch_max_c > 0:
        headline_level = next(lv for lv in levels if lv["concurrency"] == batch_max_c)
    elif levels:
        headline_level = levels[0]

    return {
        "cache_mode": cache_mode,
        "output_policy": output_policy,
        "slo_thresholds": {
            "interactive": {
                "min_p25_speed_tps": INTERACTIVE_SLO_MIN_P25_TPS,
                "max_p95_ttft_s": INTERACTIVE_SLO_MAX_P95_TTFT_S,
            },
            "batch": {
                "min_p25_speed_tps": BATCH_SLO_MIN_P25_TPS,
                "max_p95_ttft_s": BATCH_SLO_MAX_P95_TTFT_S,
            },
        },
        "slo_max_concurrent_agents": {
            "interactive": interactive_max_c,
            "batch": batch_max_c,
        },
        "headline_operating_point": {
            "concurrency": headline_level["concurrency"] if headline_level else None,
            "gpu_sec_per_task": headline_level["gpu_sec_per_task"] if headline_level else None,
            "payg_u50_cost_per_100_tasks_usd": (
                headline_level["economics"]["cost_per_100_tasks_usd"]["payg"]["u_50"]
                if headline_level
                else None
            ),
            "reserved_3yr_u50_cost_per_100_tasks_usd": (
                headline_level["economics"]["cost_per_100_tasks_usd"]["reserved_3yr"]["u_50"]
                if headline_level
                else None
            ),
            "throughput_per_kw": headline_level["throughput_per_kw"] if headline_level else None,
        },
        "levels": levels,
    }


run_layer_c = _run_layer_c_mode


async def run_perf_suite(
    recipe: ModelRecipe,
    *,
    out_dir: Path,
    config: PerfSuiteConfig | None = None,
    qualification: QualificationReport | None = None,
    skip_qualification: bool = False,
) -> dict[str, Any]:
    """Run qualification (unless skipped) and Layers A, B, and C with 1 Hz GPU telemetry."""
    cfg = config if config is not None else PerfSuiteConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    rates = load_azure_pricing(cfg.pricing_path)

    if qualification is None and not skip_qualification:
        qualification = await run_qualification(
            recipe,
            base_url=cfg.base_url,
            out_dir=out_dir,
            api_key=cfg.api_key,
            telemetry_interval_ms=cfg.telemetry_interval_ms,
            timeout_seconds=min(cfg.timeout_seconds, 120.0),
        )
        if not qualification.core_gate_passed:
            summary = {
                "schema_version": "1.0",
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "profile_id": recipe.profile_id,
                "status": "infeasible_on_a100_vllm",
                "qualification": qualification.to_dict(),
                "layers": {},
            }
            write_json_atomic(out_dir / "summary.json", summary)
            return summary

    served_model = (
        qualification.served_model_id
        if qualification is not None and qualification.served_model_id
        else recipe.profile_id
    )
    use_ignore_eos = qualification.q5b_ignore_eos_passed if qualification is not None else True

    collector: NvidiaTelemetryCollector | None = None
    if cfg.enable_telemetry:
        collector = NvidiaTelemetryCollector(
            out_dir / "telemetry.jsonl",
            interval_ms=cfg.telemetry_interval_ms,
            executable=cfg.telemetry_executable,
            command_builder=cfg.telemetry_command_builder,
            run_id=f"perf-{recipe.profile_id}",
        )
        collector.start()
        collector.wait_for_first_sample(timeout_s=3.0)

    turns_log = _TurnsLogWriter(out_dir / "turns.jsonl")
    phase_powers: list[PowerSummary] = []
    suite_start_ns = time.monotonic_ns()
    layers_out: dict[str, Any] = {}

    try:
        max_conns = max(
            64,
            max(cfg.layer_b_concurrencies, default=1) * 2,
            max(cfg.layer_c_concurrencies, default=1) * 2,
        )
        async with DirectSSEClient(
            cfg.base_url,
            api_key=cfg.api_key,
            timeout_seconds=cfg.timeout_seconds,
            max_connections=max_conns,
        ) as client:
            if "A" in cfg.layers:
                layers_out["A"] = await _run_layer_a(
                    client, recipe, served_model, cfg, turns_log, collector, phase_powers
                )

            if "B" in cfg.layers:
                layers_out["B"] = await _run_layer_b(
                    client,
                    recipe,
                    served_model,
                    cfg,
                    use_ignore_eos=use_ignore_eos,
                    rates=rates,
                    turns_log=turns_log,
                    collector=collector,
                    phase_powers=phase_powers,
                )

            if "C" in cfg.layers:
                if cfg.trajectories_jsonl is not None and cfg.trajectories_jsonl.is_file():
                    trajectories = load_trajectories_jsonl(cfg.trajectories_jsonl)
                    traj_source = str(cfg.trajectories_jsonl)
                else:
                    trajectories = _build_synthetic_aec_trajectories(
                        num_trajectories=max(8, max(cfg.layer_c_concurrencies, default=1)),
                        max_tokens_per_turn=cfg.layer_c_max_tokens,
                        image_width=cfg.image_width,
                        image_height=cfg.image_height,
                    )
                    traj_source = "synthetic_6turn_aec_pdf"

                layer_c_modes: dict[str, Any] = {}
                layer_c_modes["cache_off"] = await _run_layer_c_mode(
                    client,
                    recipe,
                    served_model,
                    cfg,
                    trajectories,
                    cache_mode="cache_off",
                    use_ignore_eos=use_ignore_eos,
                    rates=rates,
                    turns_log=turns_log,
                    collector=collector,
                    phase_powers=phase_powers,
                )
                if cfg.include_apc_mode and recipe.apc_safe_sm80:
                    layer_c_modes["apc_per_trajectory_salt"] = await _run_layer_c_mode(
                        client,
                        recipe,
                        served_model,
                        cfg,
                        trajectories,
                        cache_mode="apc_per_trajectory_salt",
                        use_ignore_eos=use_ignore_eos,
                        rates=rates,
                        turns_log=turns_log,
                        collector=collector,
                        phase_powers=phase_powers,
                    )
                layers_out["C"] = {
                    "trajectory_source": traj_source,
                    "trajectory_count": len(trajectories),
                    "modes": layer_c_modes,
                }
    finally:
        turns_log.close()
        suite_end_ns = time.monotonic_ns()
        overall_power: PowerSummary | None = None
        if collector is not None:
            collector.stop()
            overall_power = collector.write_power_json(
                out_dir / "power.json",
                start_ns=suite_start_ns,
                end_ns=suite_end_ns,
                phase_id="suite_total",
                phases=phase_powers,
            )

    summary = {
        "schema_version": "1.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "client_id": CLIENT_ID,
        "profile_id": recipe.profile_id,
        "model_name": recipe.model_name,
        "lab": recipe.lab,
        "arch_kind": recipe.arch_kind,
        "effective_active_params_b": recipe.effective_active_params_b,
        "status": "completed",
        "output_policy": "ignore_eos_exact" if use_ignore_eos else "natural_eos_non_comparable",
        "qualification_status": qualification.status if qualification else "skipped",
        "pricing_rates_usd_per_hour": rates,
        "power_summary": overall_power.to_json_dict() if overall_power is not None else None,
        "layers": layers_out,
    }
    # Fsync summary.json LAST as the atomic completion marker (METHODOLOGY.md §7).
    write_json_atomic(out_dir / "summary.json", summary)
    return summary


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    return tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run 3-layer vLLM performance & power suite.")
    parser.add_argument("--recipe", required=True, help="Recipe profile_id or YAML path")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--layers", default="A,B,C", help="Comma-separated layers among A,B,C")
    parser.add_argument("--phase-seconds", type=float, default=45.0, help="Layer B steady-state seconds")
    parser.add_argument("--ramp-seconds", type=float, default=10.0, help="Layer B ramp seconds")
    parser.add_argument("--layer-a-warmup", type=int, default=2)
    parser.add_argument("--layer-a-requests", type=int, default=5)
    parser.add_argument("--layer-b-concurrencies", default="1,2,4,8,16,32")
    parser.add_argument("--layer-c-concurrencies", default="1,2,4,8")
    parser.add_argument("--layer-c-waves", type=int, default=1)
    parser.add_argument("--trajectories-jsonl", type=Path, default=None)
    parser.add_argument("--include-apc-mode", action="store_true")
    parser.add_argument("--skip-qualification", action="store_true")
    parser.add_argument("--disable-telemetry", action="store_true")
    parser.add_argument("--pricing-path", type=Path, default=DEFAULT_PRICING_PATH)
    args = parser.parse_args()

    recipe = load_recipe(args.recipe)
    cfg = PerfSuiteConfig(
        base_url=args.base_url,
        pricing_path=args.pricing_path,
        layers=tuple(x.strip().upper() for x in args.layers.split(",") if x.strip()),
        layer_a_warmup=args.layer_a_warmup,
        layer_a_requests=args.layer_a_requests,
        layer_b_concurrencies=_parse_int_csv(args.layer_b_concurrencies),
        layer_b_ramp_seconds=args.ramp_seconds,
        layer_b_phase_seconds=args.phase_seconds,
        layer_c_concurrencies=_parse_int_csv(args.layer_c_concurrencies),
        layer_c_waves=args.layer_c_waves,
        trajectories_jsonl=args.trajectories_jsonl,
        include_apc_mode=args.include_apc_mode,
        enable_telemetry=not args.disable_telemetry,
    )
    summary = asyncio.run(
        run_perf_suite(
            recipe,
            out_dir=args.out_dir,
            config=cfg,
            skip_qualification=args.skip_qualification,
        )
    )
    print(f"Perf suite [{recipe.profile_id}] finished with status={summary['status']}.")


if __name__ == "__main__":
    _cli()
