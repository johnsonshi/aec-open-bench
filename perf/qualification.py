"""Live SM 8.0 vLLM qualification probes (`Q1`-`Q5a`/`Q5b`) and provenance writers.

Implements METHODOLOGY.md §2.3:
  Core Gate (mandatory):
    - Q1: `/v1/models` health & alias match
    - Q2: observed `max_model_len >= recipe.max_model_len`
    - Q3: multimodal synthetic floorplan PNG completion + raw reasoning markup observation
    - Q4: direct HTTP/1.1 streaming SSE (`direct-sse-no-retry-v1`) + server `usage`
  Capability Sub-Gates (non-blocking for non-agentic tracks):
    - Q5a: native `tool_choice: "auto"` structured tool calling
    - Q5b: `ignore_eos: true` exact-length completion probe

Writes `deployment.json`, `measurement.json`, and `qualification.json` atomically.
"""

from __future__ import annotations

import asyncio
import base64
import datetime as dt
import struct
import subprocess
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from perf import json_loads, write_json_atomic
from perf.sse_client import (
    CLIENT_ID,
    DirectSSEClient,
    detect_inline_reasoning_tags,
)
from recipes.loader import ModelRecipe, load_recipe

DEFAULT_PRICING_SNAPSHOT = "infra/azure-centralus-pricing-2026-11-29.json"
Q5B_TARGET_TOKENS = 64


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def make_synthetic_floorplan_png(width: int = 384, height: int = 256, *, variant: int = 0) -> bytes:
    """Synthesize a deterministic RGB architectural floorplan PNG without Pillow."""
    # Off-white blueprint canvas with dark charcoal walls, light metric grid, blue window ticks, red door arc.
    bg = (248, 250, 252)
    grid = (226, 232, 240)
    wall = (24, 32, 44)
    window_c = (37, 99, 235)
    door_c = (220, 38, 38)

    row_stride = width * 3
    buf = bytearray(row_stride * height)
    # Fill background
    bg_row = bytes(bg) * width
    for y in range(height):
        buf[y * row_stride : (y + 1) * row_stride] = bg_row

    def set_px(x: int, y: int, rgb: tuple[int, int, int]) -> None:
        if 0 <= x < width and 0 <= y < height:
            off = y * row_stride + x * 3
            buf[off] = rgb[0]
            buf[off + 1] = rgb[1]
            buf[off + 2] = rgb[2]

    def fill_rect(x0: int, y0: int, x1: int, y1: int, rgb: tuple[int, int, int]) -> None:
        cx0, cx1 = max(0, x0), min(width, x1)
        cy0, cy1 = max(0, y0), min(height, y1)
        if cx0 >= cx1 or cy0 >= cy1:
            return
        span = bytes(rgb) * (cx1 - cx0)
        for y in range(cy0, cy1):
            off = y * row_stride + cx0 * 3
            buf[off : off + len(span)] = span

    # Metric 32px grid
    for gx in range(0, width, 32):
        fill_rect(gx, 0, gx + 1, height, grid)
    for gy in range(0, height, 32):
        fill_rect(0, gy, width, gy + 1, grid)

    # Outer structural walls (margin 24px, thickness 6px)
    m, t = 24, 6
    fill_rect(m, m, width - m, m + t, wall)
    fill_rect(m, height - m - t, width - m, height - m, wall)
    fill_rect(m, m, m + t, height - m, wall)
    fill_rect(width - m - t, m, width - m, height - m, wall)

    # Interior partition shifted slightly per variant so multi-sheet images are distinct
    split_x = width // 2 + ((variant % 5) - 2) * 18
    split_y = height // 2 + (((variant // 5) % 3) - 1) * 14
    fill_rect(split_x, m, split_x + 4, height - m, wall)
    fill_rect(m, split_y, split_x, split_y + 4, wall)

    # Door opening cut in interior partition + red door swing mark
    door_y0 = max(m + 18, split_y - 42)
    door_y1 = min(height - m - 18, door_y0 + 28)
    fill_rect(split_x, door_y0, split_x + 4, door_y1, bg)
    fill_rect(split_x + 4, door_y0, split_x + 28, door_y0 + 2, door_c)
    for dy in range(0, 24):
        dx = int((24 * 24 - dy * dy) ** 0.5)
        set_px(split_x + 4 + dx, door_y0 + dy, door_c)

    # Exterior window markers along top and right walls
    fill_rect(m + 40, m, m + 100, m + t, window_c)
    fill_rect(width - m - t, m + 44, width - m, m + 104, window_c)

    # Encode RGB PNG (color type 2, bit depth 8)
    raw_scanlines = bytearray()
    for y in range(height):
        raw_scanlines.append(0)  # Filter type None
        raw_scanlines.extend(buf[y * row_stride : (y + 1) * row_stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_scanlines), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def png_data_uri(width: int = 384, height: int = 256, *, variant: int = 0) -> str:
    """Return a `data:image/png;base64,...` URI for a deterministic floorplan PNG."""
    raw = make_synthetic_floorplan_png(width=width, height=height, variant=variant)
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def probe_gpu_hardware(executable: str = "nvidia-smi") -> dict[str, Any]:
    """Best-effort single-shot GPU hardware metadata query for deployment.json."""
    try:
        proc = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
        first = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 4:
            return {
                "available": True,
                "gpu_name": parts[0],
                "memory_total_mib": int(float(parts[1])),
                "driver_version": parts[2],
                "compute_capability": parts[3],
            }
    except Exception:
        pass
    return {"available": False}


@dataclass(frozen=True)
class ProbeOutcome:
    """Result of one live qualification probe."""

    probe_id: str
    passed: bool
    latency_s: float
    details: dict[str, Any]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QualificationReport:
    """Aggregate qualification outcome for one recipe against a live vLLM endpoint."""

    profile_id: str
    served_model_id: str | None
    observed_max_model_len: int | None
    core_gate_passed: bool
    status: str  # "qualified" | "infeasible_on_a100_vllm"
    q5a_tool_calling_passed: bool
    q5b_ignore_eos_passed: bool
    nomic_policy: str  # "native_tool_calling" | "tool_calling_unsupported"
    output_policy: str  # "ignore_eos_exact" | "natural_eos_non_comparable"
    reasoning_markup_observation: dict[str, Any]
    probes: dict[str, dict[str, Any]]
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _select_model_entry(models_payload: dict[str, Any], recipe: ModelRecipe) -> dict[str, Any] | None:
    data = models_payload.get("data")
    if not isinstance(data, list):
        return None
    wanted = {recipe.profile_id, recipe.hf_repository}
    for entry in data:
        if isinstance(entry, dict) and entry.get("id") in wanted:
            return entry
    return None


def _resolve_cluster_image_digest(explicit_digest: str | None) -> str | None:
    """Resolve pinned cluster image digest from argument, env, or NVMe marker file."""
    if explicit_digest:
        return explicit_digest
    import os

    env_digest = os.environ.get("BENCH_IMAGE_DIGEST", "").strip()
    if env_digest:
        return env_digest
    marker = Path("/mnt/nvme/results/cluster_image_digest.txt")
    try:
        if marker.is_file():
            text = marker.read_text(encoding="utf-8").strip()
            if text:
                return text
    except OSError:
        pass
    return None


def _sampling_kwargs(recipe: ModelRecipe) -> dict[str, Any]:
    return recipe.sampling.to_request_params()


async def run_qualification(
    recipe: ModelRecipe,
    *,
    base_url: str = "http://127.0.0.1:8000/v1",
    out_dir: Path | None = None,
    api_key: str | None = None,
    container_image: str | None = None,
    container_digest: str | None = None,
    prefix_caching_enabled: bool = False,
    telemetry_interval_ms: int = 1000,
    timeout_seconds: float = 120.0,
) -> QualificationReport:
    """Execute Q1, Q2, Q3, Q4, Q5a, and Q5b against `base_url` and write provenance files."""
    probes: dict[str, ProbeOutcome] = {}
    served_model_id: str | None = None
    observed_max_model_len: int | None = None
    reasoning_obs: dict[str, Any] = {
        "structured_reasoning_present": False,
        "inline_reasoning_styles_observed": [],
        "raw_content_preview": "",
        "answer_preview": "",
        "reasoning_preview": "",
        "recommended_reasoning_handling": "none_observed",
    }

    async with DirectSSEClient(base_url, api_key=api_key, timeout_seconds=timeout_seconds) as client:
        # --- Q1: /v1/models health & alias match ---
        t0 = asyncio.get_running_loop().time()
        status_code, models_json, err = await client.get_models()
        q1_lat = asyncio.get_running_loop().time() - t0
        matched_entry = _select_model_entry(models_json, recipe) if models_json else None
        if status_code == 200 and matched_entry is not None:
            served_model_id = str(matched_entry["id"])
            probes["Q1"] = ProbeOutcome(
                probe_id="Q1",
                passed=True,
                latency_s=q1_lat,
                details={
                    "http_status": status_code,
                    "served_model_id": served_model_id,
                    "owned_by": matched_entry.get("owned_by"),
                },
            )
        else:
            available = (
                [e.get("id") for e in models_json.get("data", []) if isinstance(e, dict)]
                if isinstance(models_json, dict)
                else []
            )
            probes["Q1"] = ProbeOutcome(
                probe_id="Q1",
                passed=False,
                latency_s=q1_lat,
                details={"http_status": status_code, "available_models": available},
                error=err or f"model alias '{recipe.profile_id}' not found in /v1/models",
            )

        # --- Q2: observed max_model_len >= recipe target ---
        t0 = asyncio.get_running_loop().time()
        raw_len = matched_entry.get("max_model_len") if matched_entry is not None else None
        if isinstance(raw_len, int) and not isinstance(raw_len, bool):
            observed_max_model_len = raw_len
        q2_passed = observed_max_model_len is not None and observed_max_model_len >= recipe.max_model_len
        probes["Q2"] = ProbeOutcome(
            probe_id="Q2",
            passed=q2_passed,
            latency_s=asyncio.get_running_loop().time() - t0,
            details={
                "target_max_model_len": recipe.max_model_len,
                "observed_max_model_len": observed_max_model_len,
                "reduced_context": recipe.reduced_context,
            },
            error=None
            if q2_passed
            else f"observed max_model_len ({observed_max_model_len}) < target ({recipe.max_model_len})",
        )

        target_model = served_model_id or recipe.profile_id

        # --- Q3: Multimodal synthetic floorplan PNG + raw reasoning markup observation ---
        q3_payload: dict[str, Any] = {
            "model": target_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Inspect this architectural floorplan drawing. "
                                "Briefly state how many rooms and door openings are visible."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": png_data_uri(384, 256, variant=0)},
                        },
                    ],
                }
            ],
            "max_tokens": 128,
            "cache_salt": f"qual-q3-{recipe.profile_id}",
            **_sampling_kwargs(recipe),
        }
        q3_res = await client.stream_chat_completion(q3_payload)
        inline_styles = sorted(
            set(q3_res.inline_reasoning_styles) | set(detect_inline_reasoning_tags(q3_res.raw_content_text))
        )
        if q3_res.structured_reasoning_present and inline_styles:
            rec_handling = "hybrid"
        elif q3_res.structured_reasoning_present:
            rec_handling = "server_parser"
        elif inline_styles:
            rec_handling = "client_inline_normalizer"
        else:
            rec_handling = "none_observed"

        reasoning_obs = {
            "structured_reasoning_present": q3_res.structured_reasoning_present,
            "inline_reasoning_styles_observed": inline_styles,
            "raw_content_preview": q3_res.raw_content_text[:240],
            "answer_preview": q3_res.answer_text[:240],
            "reasoning_preview": q3_res.reasoning_text[:240],
            "recommended_reasoning_handling": rec_handling,
        }
        q3_non_empty = bool(q3_res.answer_text.strip() or q3_res.reasoning_text.strip())
        q3_passed = q3_res.error is None and q3_res.http_status == 200 and q3_non_empty
        probes["Q3"] = ProbeOutcome(
            probe_id="Q3",
            passed=q3_passed,
            latency_s=q3_res.e2e_s,
            details={
                "http_status": q3_res.http_status,
                "ttft_s": q3_res.ttft_s,
                "ttfa_s": q3_res.ttfa_s,
                "completion_tokens": q3_res.completion_tokens,
                "finish_reason": q3_res.finish_reason,
                "reasoning_markup_observation": reasoning_obs,
            },
            error=q3_res.error or (None if q3_passed else "empty multimodal completion"),
        )

        # --- Q4: Direct HTTP/1.1 streaming SSE + server usage accounting ---
        q4_payload: dict[str, Any] = {
            "model": target_model,
            "messages": [
                {
                    "role": "user",
                    "content": "List three standard architectural drawing sheet prefixes (e.g., A, S, M).",
                }
            ],
            "max_tokens": 64,
            "cache_salt": f"qual-q4-{recipe.profile_id}",
            **_sampling_kwargs(recipe),
        }
        q4_res = await client.stream_chat_completion(q4_payload)
        q4_usage_ok = (
            q4_res.prompt_tokens is not None
            and q4_res.prompt_tokens > 0
            and q4_res.completion_tokens is not None
            and q4_res.completion_tokens > 0
        )
        q4_passed = (
            q4_res.error is None
            and q4_res.http_status == 200
            and q4_res.sse_event_count >= 1
            and q4_res.ttft_s is not None
            and q4_usage_ok
        )
        probes["Q4"] = ProbeOutcome(
            probe_id="Q4",
            passed=q4_passed,
            latency_s=q4_res.e2e_s,
            details={
                "http_status": q4_res.http_status,
                "sse_event_count": q4_res.sse_event_count,
                "ttft_s": q4_res.ttft_s,
                "prompt_tokens": q4_res.prompt_tokens,
                "completion_tokens": q4_res.completion_tokens,
                "cached_tokens": q4_res.cached_tokens,
            },
            error=q4_res.error or (None if q4_passed else "SSE stream missing valid server usage counts"),
        )

        # --- Q5a: Native tool_choice: auto function-calling sub-gate ---
        # Match NomicStirrupAgent's actual non-streaming /v1/chat/completions call path
        # with max_tokens=1024 so thinking models have budget to reason before emitting a tool call.
        q5a_payload: dict[str, Any] = {
            "model": target_model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Call the measure_room_area tool for room_id 'A-101' with width_m=4.5 and length_m=6.0."
                    ),
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "measure_room_area",
                        "description": "Compute floor area of a rectangular architectural room in square meters.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "room_id": {"type": "string"},
                                "width_m": {"type": "number"},
                                "length_m": {"type": "number"},
                            },
                            "required": ["room_id", "width_m", "length_m"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "stream": False,
            "max_tokens": 1024,
            "cache_salt": f"qual-q5a-{recipe.profile_id}",
            **_sampling_kwargs(recipe),
        }
        t_q5a = asyncio.get_running_loop().time()
        q5a_status, q5a_body, q5a_err = await client.post_chat_completion(q5a_payload)
        q5a_lat = asyncio.get_running_loop().time() - t_q5a
        valid_tool_call = False
        parsed_args: dict[str, Any] | None = None
        q5a_tool_calls: list[dict[str, Any]] = []
        q5a_finish_reason: str | None = None
        if q5a_err is None and q5a_status == 200 and isinstance(q5a_body, dict):
            choices = q5a_body.get("choices") or []
            if choices and isinstance(choices[0], dict):
                q5a_finish_reason = choices[0].get("finish_reason")
                msg = choices[0].get("message") or {}
                raw_tcs = msg.get("tool_calls") or []
                if isinstance(raw_tcs, list):
                    q5a_tool_calls = [tc for tc in raw_tcs if isinstance(tc, dict)]
        for tc in q5a_tool_calls:
            fn = tc.get("function", {})
            if fn.get("name") == "measure_room_area":
                try:
                    raw_args = fn.get("arguments", "")
                    args_obj = raw_args if isinstance(raw_args, dict) else json_loads(raw_args)
                    if isinstance(args_obj, dict):
                        valid_tool_call = True
                        parsed_args = args_obj
                        break
                except Exception:
                    pass
        q5a_passed = q5a_err is None and q5a_status == 200 and valid_tool_call
        probes["Q5a"] = ProbeOutcome(
            probe_id="Q5a",
            passed=q5a_passed,
            latency_s=q5a_lat,
            details={
                "http_status": q5a_status,
                "tool_call_count": len(q5a_tool_calls),
                "parsed_arguments": parsed_args,
                "finish_reason": q5a_finish_reason,
                "mode": "non_streaming",
            },
            error=q5a_err or (None if q5a_passed else "no valid structured tool call emitted"),
        )

        # --- Q5b: ignore_eos: true exact-length probe ---
        q5b_payload: dict[str, Any] = {
            "model": target_model,
            "messages": [
                {
                    "role": "user",
                    "content": "Reply with only the single word: OK.",
                }
            ],
            "max_tokens": Q5B_TARGET_TOKENS,
            "ignore_eos": True,
            "cache_salt": f"qual-q5b-{recipe.profile_id}",
            **_sampling_kwargs(recipe),
        }
        q5b_res = await client.stream_chat_completion(q5b_payload)
        q5b_passed = (
            q5b_res.error is None
            and q5b_res.http_status == 200
            and q5b_res.completion_tokens == Q5B_TARGET_TOKENS
            and q5b_res.finish_reason == "length"
        )
        probes["Q5b"] = ProbeOutcome(
            probe_id="Q5b",
            passed=q5b_passed,
            latency_s=q5b_res.e2e_s,
            details={
                "http_status": q5b_res.http_status,
                "target_tokens": Q5B_TARGET_TOKENS,
                "observed_completion_tokens": q5b_res.completion_tokens,
                "finish_reason": q5b_res.finish_reason,
            },
            error=q5b_res.error
            or (
                None
                if q5b_passed
                else (
                    f"expected {Q5B_TARGET_TOKENS} tokens with finish_reason='length', "
                    f"got tokens={q5b_res.completion_tokens}, finish_reason={q5b_res.finish_reason!r}"
                )
            ),
        )

    core_passed = all(probes[k].passed for k in ("Q1", "Q2", "Q3", "Q4"))
    nomic_policy = "native_tool_calling" if probes["Q5a"].passed else "tool_calling_unsupported"
    output_policy = "ignore_eos_exact" if probes["Q5b"].passed else "natural_eos_non_comparable"
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    report = QualificationReport(
        profile_id=recipe.profile_id,
        served_model_id=served_model_id,
        observed_max_model_len=observed_max_model_len,
        core_gate_passed=core_passed,
        status="qualified" if core_passed else "infeasible_on_a100_vllm",
        q5a_tool_calling_passed=probes["Q5a"].passed,
        q5b_ignore_eos_passed=probes["Q5b"].passed,
        nomic_policy=nomic_policy,
        output_policy=output_policy,
        reasoning_markup_observation=reasoning_obs,
        probes={k: v.to_dict() for k, v in probes.items()},
        timestamp_utc=now_utc,
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        deployment_doc = {
            "schema_version": "1.0",
            "timestamp_utc": now_utc,
            "engine": "vllm",
            "hardware_envelope": "single-a100-80gb-sm80",
            "profile_id": recipe.profile_id,
            "model_name": recipe.model_name,
            "lab": recipe.lab,
            "arch_kind": recipe.arch_kind,
            "total_params_b": recipe.total_params_b,
            "effective_active_params_b": recipe.effective_active_params_b,
            "hf_repository": recipe.hf_repository,
            "hf_revision": recipe.hf_revision,
            "license": recipe.license,
            "precision": recipe.precision,
            "loaded_vram_gib": recipe.loaded_vram_gib,
            "target_max_model_len": recipe.max_model_len,
            "observed_max_model_len": observed_max_model_len,
            "reduced_context": recipe.reduced_context,
            "served_model_id": served_model_id,
            "vllm_args": list(recipe.vllm_args),
            "env": dict(recipe.env),
            "sampling": asdict(recipe.sampling),
            "wave": recipe.wave,
            "container_image": container_image,
            "container_digest": _resolve_cluster_image_digest(container_digest),
            "gpu_hardware": probe_gpu_hardware(),
        }
        measurement_doc = {
            "schema_version": "1.0",
            "timestamp_utc": now_utc,
            "client_id": CLIENT_ID,
            "endpoint_base_url": base_url,
            "prefix_caching_enabled": prefix_caching_enabled,
            "apc_safe_sm80": recipe.apc_safe_sm80,
            "nomic_policy": nomic_policy,
            "output_policy": output_policy,
            "telemetry_interval_ms": telemetry_interval_ms,
            "pricing_snapshot_ref": DEFAULT_PRICING_SNAPSHOT,
        }
        write_json_atomic(out_dir / "deployment.json", deployment_doc)
        write_json_atomic(out_dir / "measurement.json", measurement_doc)
        write_json_atomic(out_dir / "qualification.json", report.to_dict())

    return report


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run live SM 8.0 vLLM qualification probes (Q1-Q5a/Q5b).")
    parser.add_argument("--recipe", required=True, help="Recipe profile_id or YAML path")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--container-image", default=None)
    parser.add_argument("--container-digest", default=None)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    args = parser.parse_args()

    recipe = load_recipe(args.recipe)
    report = asyncio.run(
        run_qualification(
            recipe,
            base_url=args.base_url,
            out_dir=args.out_dir,
            container_image=args.container_image,
            container_digest=args.container_digest,
            timeout_seconds=args.timeout_seconds,
        )
    )
    print(
        f"Qualification [{report.profile_id}]: status={report.status} "
        f"Q5a={report.q5a_tool_calling_passed} Q5b={report.q5b_ignore_eos_passed}"
    )
    if not report.core_gate_passed:
        raise SystemExit(2)


if __name__ == "__main__":
    _cli()
