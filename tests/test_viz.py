"""Comprehensive unit and integration tests for viz/ (theme, warehouse, charts, PNG, interactive HTML)."""

from __future__ import annotations

import json
import os
import re
import shutil
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from evals.stats import (
    compute_repeat_metrics,
    paired_stratified_cluster_bootstrap,
    wilson_ci as evals_wilson_ci,
)
from viz.build_interactive import build_html, build_interactive_html
from viz.charts import CHART_FILENAMES, generate_all_charts
from viz.render_png import (
    PNG_MAGIC,
    find_chrome_binary,
    parse_svg_dimensions,
    read_png_dimensions,
    render_svg_to_png,
)
from viz.theme import (
    ARCH_DENSE,
    ARCH_LOOPED_MOE,
    ARCH_QUANTIZED_100B_MOE,
    ARCH_SPARSE_MOE,
    LAB_COLORS,
    METHODOLOGY_FOOTER,
    LabelSpec,
    compute_pareto_frontier,
    get_lab_color,
    resolve_label_collisions,
    svg_marker,
)
from viz.warehouse import (
    build_warehouse,
    compute_cost_per_100_tasks,
    compute_cost_per_1m_out_tokens,
    main as warehouse_main,
    verify_reconciliation,
    wilson_ci,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PRICING_PATH = REPO_ROOT / "infra" / "azure-centralus-pricing-2026-11-29.json"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _populate_synthetic_results(results_dir: Path, include_items_jsonl: bool = True) -> None:
    """Populate a realistic 6-model (+ 1 infeasible) raw results tree covering all architectures."""
    profiles = [
        {
            "profile_id": "inkling-2-mini-thinking",
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "display_name": "Inkling-2-Mini",
            "short_name": "Inkling-2-Mini",
            "lab": "Thinking Machines",
            "architecture": "Looped MoE 26.4B / 5.4B eff. (3x loop)",
            "architecture_type": ARCH_LOOPED_MOE,
            "total_params_b": 26.4,
            "active_params_b": 1.8,
            "effective_active_params_b": 5.4,
            "loop_count": 3,
            "quantization": "BF16",
            "reasoning_mode": "thinking",
            "loaded_vram_gib": 18.78,
            "max_model_len": 65536,
            "q5a_tool_calling": True,
            "archsi": (71.2, 70.6, 1.9, 68.0, 5.2, {"Metric Geometry": 74.5, "Topology & Adjacency": 72.0, "Multi-View & 3D": 67.4, "Symbol & Plan Reading": 73.1, "Layout Synthesis": 69.0}),
            "aecv": (74.8, 2.2, 71.1, 6.4),
            "nomic": (62.5, 61.2, 2.8, 2, 20, 58.4, {"view_image": 28, "crop_zoom": 26, "ocr": 18, "calc": 14, "inspect": 10, "noop": 4}, 9.4),
            "fpqa": (64.2, 79.5, 2.4),
            "consistency": (69.5, 78.2, 60.8),
            "budget": (69.5, 68.1, 2.1, 1.4),
            "tokens": (1450, 2100, 1280, 340),
            "e2e_s": 18.4,
            "c_opt": 16,
            "wall_s": 128.0,
            "tasks": 100,
            "agg_tps": 980.0,
            "power_w": 248.0,
            "layer_a": {
                "1_sheet": {"ttft_ms": 142.0, "ttfa_s": 4.2, "decode_tps": 112.0, "output_tps": 88.0, "e2e_s": 12.1},
                "5_sheet": {"ttft_ms": 385.0, "ttfa_s": 6.4, "decode_tps": 98.0, "output_tps": 76.0, "e2e_s": 18.4},
                "15_sheet": {"ttft_ms": 1120.0, "ttfa_s": 10.8, "decode_tps": 82.0, "output_tps": 61.0, "e2e_s": 31.5},
            },
            "curve": [
                {"concurrency": 1, "p25_agent_tps": 96.0, "agg_tps": 102.0, "p95_ttft_s": 0.42, "power_w": 162.0},
                {"concurrency": 4, "p25_agent_tps": 78.0, "agg_tps": 340.0, "p95_ttft_s": 0.78, "power_w": 198.0},
                {"concurrency": 8, "p25_agent_tps": 62.0, "agg_tps": 580.0, "p95_ttft_s": 1.35, "power_w": 225.0},
                {"concurrency": 16, "p25_agent_tps": 46.0, "agg_tps": 980.0, "p95_ttft_s": 2.40, "power_w": 248.0},
                {"concurrency": 32, "p25_agent_tps": 28.0, "agg_tps": 1210.0, "p95_ttft_s": 4.90, "power_w": 268.0},
            ],
        },
        {
            "profile_id": "qwen3.8-27b-thinking",
            "model_id": "Qwen/Qwen3.8-27B",
            "display_name": "Qwen3.8-27B (Thinking)",
            "short_name": "Qwen3.8-27B Think",
            "lab": "Alibaba Qwen",
            "architecture": "Dense Hybrid 27.8B",
            "architecture_type": ARCH_DENSE,
            "total_params_b": 27.8,
            "active_params_b": 27.8,
            "effective_active_params_b": 27.8,
            "loop_count": 1,
            "quantization": "BF16",
            "reasoning_mode": "thinking",
            "variant_pair_id": "qwen/qwen3.8-27b",
            "loaded_vram_gib": 51.75,
            "max_model_len": 65536,
            "q5a_tool_calling": True,
            "archsi": (76.4, 75.8, 1.8, 72.9, 4.1, {"Metric Geometry": 79.0, "Topology & Adjacency": 77.2, "Multi-View & 3D": 73.8, "Symbol & Plan Reading": 78.1, "Layout Synthesis": 73.9}),
            "aecv": (78.2, 2.0, 74.0, 5.3),
            "nomic": (68.9, 67.4, 2.6, 1, 20, 64.5, {"view_image": 24, "crop_zoom": 30, "ocr": 20, "calc": 15, "inspect": 9, "noop": 2}, 11.2),
            "fpqa": (68.5, 84.1, 2.1),
            "consistency": (74.5, 82.8, 66.2),
            "budget": (74.5, 67.2, 8.6, 5.4),
            "tokens": (1480, 2450, 2950, 410),
            "e2e_s": 54.2,
            "c_opt": 8,
            "wall_s": 560.0,
            "tasks": 100,
            "agg_tps": 310.0,
            "power_w": 286.0,
            "layer_a": {
                "1_sheet": {"ttft_ms": 235.0, "ttfa_s": 14.5, "decode_tps": 48.0, "output_tps": 38.0, "e2e_s": 38.0},
                "5_sheet": {"ttft_ms": 620.0, "ttfa_s": 21.2, "decode_tps": 43.0, "output_tps": 34.0, "e2e_s": 54.2},
                "15_sheet": {"ttft_ms": 1840.0, "ttfa_s": 32.4, "decode_tps": 35.0, "output_tps": 27.0, "e2e_s": 88.5},
            },
            "curve": [
                {"concurrency": 1, "p25_agent_tps": 44.0, "agg_tps": 46.0, "p95_ttft_s": 0.65, "power_w": 212.0},
                {"concurrency": 4, "p25_agent_tps": 38.0, "agg_tps": 162.0, "p95_ttft_s": 1.40, "power_w": 258.0},
                {"concurrency": 8, "p25_agent_tps": 31.0, "agg_tps": 310.0, "p95_ttft_s": 2.95, "power_w": 286.0},
                {"concurrency": 16, "p25_agent_tps": 19.0, "agg_tps": 385.0, "p95_ttft_s": 6.80, "power_w": 295.0},
            ],
        },
        {
            "profile_id": "qwen3.8-27b-nonthinking",
            "model_id": "Qwen/Qwen3.8-27B",
            "display_name": "Qwen3.8-27B (Non-Thinking)",
            "short_name": "Qwen3.8-27B Direct",
            "lab": "Alibaba Qwen",
            "architecture": "Dense Hybrid 27.8B",
            "architecture_type": ARCH_DENSE,
            "total_params_b": 27.8,
            "active_params_b": 27.8,
            "effective_active_params_b": 27.8,
            "loop_count": 1,
            "quantization": "BF16",
            "reasoning_mode": "non_thinking",
            "variant_pair_id": "qwen/qwen3.8-27b",
            "loaded_vram_gib": 51.75,
            "max_model_len": 65536,
            "q5a_tool_calling": True,
            "archsi": (69.8, 69.2, 2.0, 65.5, 6.8, {"Metric Geometry": 70.1, "Topology & Adjacency": 71.0, "Multi-View & 3D": 66.2, "Symbol & Plan Reading": 73.5, "Layout Synthesis": 68.2}),
            "aecv": (74.1, 2.1, 70.4, 6.2),
            "nomic": (59.2, 58.1, 2.7, 3, 20, 54.0, {"view_image": 34, "crop_zoom": 22, "ocr": 20, "calc": 10, "inspect": 8, "noop": 6}, 7.6),
            "fpqa": (61.0, 77.2, 2.3),
            "consistency": (67.7, 74.1, 61.5),
            "budget": (67.7, 67.4, 0.8, 0.4),
            "tokens": (1480, 2450, 0, 440),
            "e2e_s": 14.6,
            "c_opt": 12,
            "wall_s": 175.0,
            "tasks": 100,
            "agg_tps": 360.0,
            "power_w": 274.0,
            "layer_a": {
                "1_sheet": {"ttft_ms": 230.0, "ttfa_s": 0.4, "decode_tps": 49.0, "output_tps": 43.0, "e2e_s": 9.8},
                "5_sheet": {"ttft_ms": 610.0, "ttfa_s": 0.8, "decode_tps": 44.0, "output_tps": 38.0, "e2e_s": 14.6},
                "15_sheet": {"ttft_ms": 1820.0, "ttfa_s": 2.1, "decode_tps": 36.0, "output_tps": 30.0, "e2e_s": 24.5},
            },
            "curve": [
                {"concurrency": 1, "p25_agent_tps": 46.0, "agg_tps": 48.0, "p95_ttft_s": 0.62, "power_w": 205.0},
                {"concurrency": 4, "p25_agent_tps": 40.0, "agg_tps": 172.0, "p95_ttft_s": 1.30, "power_w": 248.0},
                {"concurrency": 8, "p25_agent_tps": 33.0, "agg_tps": 318.0, "p95_ttft_s": 2.65, "power_w": 270.0},
                {"concurrency": 12, "p25_agent_tps": 27.0, "agg_tps": 360.0, "p95_ttft_s": 4.20, "power_w": 274.0},
            ],
        },
        {
            "profile_id": "gemma-4-26b-a4b-it",
            "model_id": "google/gemma-4-26B-A4B-it",
            "display_name": "Gemma-4-26B-A4B",
            "short_name": "Gemma-4-26B MoE",
            "lab": "Google",
            "architecture": "Sparse MoE 25.8B / 4B active",
            "architecture_type": ARCH_SPARSE_MOE,
            "total_params_b": 25.8,
            "active_params_b": 4.0,
            "effective_active_params_b": 4.0,
            "loop_count": 1,
            "quantization": "BF16",
            "reasoning_mode": "thinking",
            "loaded_vram_gib": 48.07,
            "max_model_len": 65536,
            "q5a_tool_calling": True,
            "archsi": (70.1, 69.5, 2.0, 66.2, 6.0, {"Metric Geometry": 71.5, "Topology & Adjacency": 69.8, "Multi-View & 3D": 68.5, "Symbol & Plan Reading": 71.2, "Layout Synthesis": 69.5}),
            "aecv": (71.5, 2.3, 66.8, 8.1),
            "nomic": (58.4, 57.1, 2.9, 3, 20, 54.2, {"view_image": 30, "crop_zoom": 24, "ocr": 17, "calc": 14, "inspect": 10, "noop": 5}, 8.8),
            "fpqa": (62.8, 78.6, 2.5),
            "consistency": (66.7, 76.0, 57.4),
            "budget": (66.7, 65.0, 3.2, 2.2),
            "tokens": (1420, 1850, 1520, 360),
            "e2e_s": 22.8,
            "c_opt": 16,
            "wall_s": 164.0,
            "tasks": 100,
            "agg_tps": 840.0,
            "power_w": 254.0,
            "layer_a": {
                "1_sheet": {"ttft_ms": 168.0, "ttfa_s": 5.6, "decode_tps": 94.0, "output_tps": 76.0, "e2e_s": 15.2},
                "5_sheet": {"ttft_ms": 440.0, "ttfa_s": 8.4, "decode_tps": 83.0, "output_tps": 64.0, "e2e_s": 22.8},
                "15_sheet": {"ttft_ms": 1290.0, "ttfa_s": 14.2, "decode_tps": 68.0, "output_tps": 52.0, "e2e_s": 39.0},
            },
            "curve": [
                {"concurrency": 1, "p25_agent_tps": 84.0, "agg_tps": 88.0, "p95_ttft_s": 0.48, "power_w": 175.0},
                {"concurrency": 4, "p25_agent_tps": 68.0, "agg_tps": 295.0, "p95_ttft_s": 0.92, "power_w": 212.0},
                {"concurrency": 8, "p25_agent_tps": 54.0, "agg_tps": 510.0, "p95_ttft_s": 1.65, "power_w": 236.0},
                {"concurrency": 16, "p25_agent_tps": 38.0, "agg_tps": 840.0, "p95_ttft_s": 3.10, "power_w": 254.0},
                {"concurrency": 32, "p25_agent_tps": 21.0, "agg_tps": 990.0, "p95_ttft_s": 6.40, "power_w": 272.0},
            ],
        },
        {
            "profile_id": "glm-4.6v-awq-4bit",
            "model_id": "cyankiwi/GLM-4.6V-AWQ-4bit",
            "display_name": "GLM-4.6V-108B (W4A16)",
            "short_name": "GLM-4.6V W4A16",
            "lab": "Z.ai GLM",
            "architecture": "Quantized 107.7B / 12B MoE W4A16 Marlin",
            "architecture_type": ARCH_QUANTIZED_100B_MOE,
            "total_params_b": 107.7,
            "active_params_b": 12.0,
            "effective_active_params_b": 12.0,
            "loop_count": 1,
            "quantization": "W4A16-AWQ",
            "reasoning_mode": "thinking",
            "loaded_vram_gib": 60.65,
            "max_model_len": 32768,
            "reduced_context": True,
            "q5a_tool_calling": True,
            "archsi": (74.8, 74.1, 1.9, 69.8, 7.1, {"Metric Geometry": 77.2, "Topology & Adjacency": 75.0, "Multi-View & 3D": 72.1, "Symbol & Plan Reading": 76.8, "Layout Synthesis": 72.9}),
            "aecv": (76.0, 2.1, 70.2, 8.9),
            "nomic": (66.1, 64.8, 2.7, 4, 20, 61.0, {"view_image": 26, "crop_zoom": 25, "ocr": 22, "calc": 13, "inspect": 10, "noop": 4}, 10.1),
            "fpqa": (65.4, 82.8, 2.2),
            "consistency": (72.3, 81.2, 62.4),
            "budget": (72.3, 64.1, 11.4, 7.8),
            "tokens": (1460, 2320, 2480, 390),
            "e2e_s": 44.5,
            "c_opt": 8,
            "wall_s": 420.0,
            "tasks": 100,
            "agg_tps": 395.0,
            "power_w": 278.0,
            "layer_a": {
                "1_sheet": {"ttft_ms": 215.0, "ttfa_s": 12.2, "decode_tps": 56.0, "output_tps": 44.0, "e2e_s": 31.0},
                "5_sheet": {"ttft_ms": 580.0, "ttfa_s": 18.0, "decode_tps": 49.0, "output_tps": 39.0, "e2e_s": 44.5},
                "15_sheet": {"ttft_ms": 1720.0, "ttfa_s": 28.5, "decode_tps": 40.0, "output_tps": 31.0, "e2e_s": 74.2},
            },
            "curve": [
                {"concurrency": 1, "p25_agent_tps": 52.0, "agg_tps": 55.0, "p95_ttft_s": 0.60, "power_w": 198.0},
                {"concurrency": 4, "p25_agent_tps": 43.0, "agg_tps": 195.0, "p95_ttft_s": 1.25, "power_w": 244.0},
                {"concurrency": 8, "p25_agent_tps": 34.0, "agg_tps": 395.0, "p95_ttft_s": 2.75, "power_w": 278.0},
                {"concurrency": 16, "p25_agent_tps": 21.0, "agg_tps": 470.0, "p95_ttft_s": 6.10, "power_w": 288.0},
            ],
        },
        {
            "profile_id": "kimi-vl-a3b-thinking",
            "model_id": "moonshotai/Kimi-VL-A3B-Thinking-2506",
            "display_name": "Kimi-VL-A3B-Thinking",
            "short_name": "Kimi-VL-A3B",
            "lab": "Moonshot Kimi",
            "architecture": "MLA MoE 16.4B / 2.8B active",
            "architecture_type": ARCH_SPARSE_MOE,
            "total_params_b": 16.4,
            "active_params_b": 2.8,
            "effective_active_params_b": 2.8,
            "loop_count": 1,
            "quantization": "BF16",
            "reasoning_mode": "thinking",
            "loaded_vram_gib": 30.56,
            "max_model_len": 65536,
            "q5a_tool_calling": False,  # Exercises tool_calling_unsupported -> 0.0 on Nomic!
            "archsi": (67.2, 66.5, 2.1, 61.4, 9.4, {"Metric Geometry": 69.0, "Topology & Adjacency": 66.5, "Multi-View & 3D": 64.2, "Symbol & Plan Reading": 68.8, "Layout Synthesis": 67.5}),
            "aecv": (68.4, 2.4, 62.0, 11.2),
            "nomic": (0.0, 0.0, 0.0, 0, 0, 0.0, {}, 0.0),
            "fpqa": (57.6, 75.0, 2.6),
            "consistency": (45.2, 52.8, 37.9),
            "budget": (45.2, 43.1, 4.8, 3.6),
            "tokens": (1400, 1920, 1890, 290),
            "e2e_s": 21.0,
            "c_opt": 16,
            "wall_s": 148.0,
            "tasks": 100,
            "agg_tps": 910.0,
            "power_w": 236.0,
            "layer_a": {
                "1_sheet": {"ttft_ms": 152.0, "ttfa_s": 6.4, "decode_tps": 104.0, "output_tps": 81.0, "e2e_s": 14.0},
                "5_sheet": {"ttft_ms": 405.0, "ttfa_s": 9.8, "decode_tps": 91.0, "output_tps": 70.0, "e2e_s": 21.0},
                "15_sheet": {"ttft_ms": 1190.0, "ttfa_s": 15.6, "decode_tps": 75.0, "output_tps": 56.0, "e2e_s": 36.2},
            },
            "curve": [
                {"concurrency": 1, "p25_agent_tps": 92.0, "agg_tps": 96.0, "p95_ttft_s": 0.44, "power_w": 168.0},
                {"concurrency": 4, "p25_agent_tps": 74.0, "agg_tps": 320.0, "p95_ttft_s": 0.85, "power_w": 202.0},
                {"concurrency": 8, "p25_agent_tps": 59.0, "agg_tps": 545.0, "p95_ttft_s": 1.50, "power_w": 222.0},
                {"concurrency": 16, "p25_agent_tps": 42.0, "agg_tps": 910.0, "p95_ttft_s": 2.85, "power_w": 236.0},
                {"concurrency": 32, "p25_agent_tps": 24.0, "agg_tps": 1105.0, "p95_ttft_s": 5.80, "power_w": 252.0},
            ],
        },
    ]

    for p in profiles:
        pdir = results_dir / p["profile_id"]
        _write_json(
            pdir / "deployment.json",
            {
                "profile_id": p["profile_id"],
                "model_id": p["model_id"],
                "display_name": p["display_name"],
                "short_name": p["short_name"],
                "lab": p["lab"],
                "architecture": p["architecture"],
                "architecture_type": p["architecture_type"],
                "total_params_b": p["total_params_b"],
                "active_params_b": p["active_params_b"],
                "effective_active_params_b": p["effective_active_params_b"],
                "loop_count": p["loop_count"],
                "quantization": p["quantization"],
                "reasoning_mode": p["reasoning_mode"],
                "variant_pair_id": p.get("variant_pair_id"),
                "loaded_vram_gib": p["loaded_vram_gib"],
                "max_model_len": p["max_model_len"],
                "reduced_context": p.get("reduced_context", False),
                "license": "Apache-2.0",
            },
        )
        _write_json(
            pdir / "qualification.json",
            {
                "qualified": True,
                "q1": True,
                "q2": True,
                "q3": True,
                "q4": True,
                "q5a_tool_calling": p["q5a_tool_calling"],
                "q5b_ignore_eos": True,
            },
        )
        a_mac, a_pop, a_ci, a_pert, a_flip, a_dims = p["archsi"]
        e_mac, e_ci, e_pert, e_cflip = p["aecv"]
        n_mac, n_pop, n_ci, n_fp, n_tot, n_fresh, n_tools, n_calls = p["nomic"]
        f_img, f_jsn, f_ci = p["fpqa"]
        c_p1, c_p3, c_pp3 = p["consistency"]
        b_unc, b_stu, b_ovr, b_pip = p["budget"]
        t_in, t_im, t_re, t_an = p["tokens"]

        _write_json(
            pdir / "archsibench" / "summary.json",
            {
                "macro_acc_pct": a_mac,
                "pop_weighted_acc_pct": a_pop,
                "ci_95_half_pct": a_ci,
                "invariance_public_acc_pct": a_mac,
                "perturbed_acc_pct": a_pert,
                "option_perm_flip_rate_pct": a_flip,
                "pass_at_1_pct": c_p1,
                "pass_at_3_pct": c_p3,
                "pass_pow_3_pct": c_pp3,
                "uncapped_score_64k_pct": b_unc,
                "studio_budget_score_pct": b_stu,
                "context_overrun_pct": b_ovr,
                "pipette_blanked_truncated_pct": b_pip,
                "dimensions": a_dims,
            },
        )
        _write_json(
            pdir / "aecv_uc1" / "summary.json",
            {
                "mean_accuracy_pct": e_mac,
                "ci_95_half_pct": e_ci,
                "invariance_public_acc_pct": e_mac,
                "perturbed_acc_pct": e_pert,
                "count_flip_rate_pct": e_cflip,
                "pass_at_1_pct": c_p1,
                "pass_at_3_pct": c_p3,
                "pass_pow_3_pct": c_pp3,
                "uncapped_score_64k_pct": b_unc,
                "studio_budget_score_pct": b_stu,
                "context_overrun_pct": b_ovr,
                "pipette_blanked_truncated_pct": b_pip,
            },
        )
        _write_json(
            pdir / "nomic_aec" / "summary.json",
            {
                "macro_reward_pct": n_mac,
                "pop_weighted_reward_pct": n_pop,
                "ci_95_half_pct": n_ci,
                "clean_sheet_fp": n_fp,
                "clean_sheet_total": n_tot,
                "fresh_defect_recall_pct": n_fresh,
                "pass_at_1_pct": c_p1,
                "pass_at_3_pct": c_p3,
                "pass_pow_3_pct": c_pp3,
                "uncapped_score_64k_pct": b_unc,
                "studio_budget_score_pct": b_stu,
                "context_overrun_pct": b_ovr,
                "pipette_blanked_truncated_pct": b_pip,
                "stirrup_tools": n_tools,
                "mean_tool_calls_per_task": n_calls,
                "tool_calling_unsupported": not p["q5a_tool_calling"],
            },
        )
        _write_json(
            pdir / "floorplanqa_fresh" / "summary.json",
            {
                "image_only_acc_pct": f_img,
                "structured_json_acc_pct": f_jsn,
                "ci_95_half_pct": f_ci,
            },
        )
        _write_json(
            pdir / "perf" / "summary.json",
            {
                "e2e_task_sec": p["e2e_s"],
                "operating_concurrency": p["c_opt"],
                "elapsed_paid_wall_gpu_seconds": p["wall_s"],
                "completed_tasks": p["tasks"],
                "sustained_agg_out_tps": p["agg_tps"],
                "mean_gpu_power_w": p["power_w"],
                "token_economy": {
                    "input_text_tokens": t_in,
                    "image_tokens": t_im,
                    "reasoning_tokens": t_re,
                    "visible_answer_tokens": t_an,
                },
                "layer_a": p["layer_a"],
                "concurrency_curve": p["curve"],
            },
        )

    # Also write item-level JSONL for the first profile to exercise paired cluster bootstrap path!
    if include_items_jsonl:
        p0 = results_dir / "inkling-2-mini-thinking"
        for sub, base in (("archsibench", 0.71), ("aecv_uc1", 0.75), ("nomic_aec", 0.62)):
            rows = []
            for s_idx in range(3):
                for item_i in range(10):
                    sc = 1.0 if ((item_i + s_idx) % 10) < int(round(base * 10)) else 0.0
                    rows.append({
                        "stratum": f"stratum_{s_idx}",
                        "item_id": f"{sub}_{s_idx}_{item_i}",
                        "score": sc,
                    })
            _write_jsonl(p0 / sub / "items.jsonl", rows)

    # Disclosed infeasible model
    _write_json(
        results_dir / "infeasible" / "qwen3.5-122b-gptq-int4" / "infeasible.json",
        {
            "profile_id": "qwen3.5-122b-gptq-int4",
            "model_id": "Qwen/Qwen3.5-122B-A10B-GPTQ-Int4",
            "display_name": "Qwen3.5-122B-A10B (GPTQ-Int4)",
            "lab": "Alibaba Qwen",
            "architecture_type": ARCH_QUANTIZED_100B_MOE,
            "total_params_b": 122.0,
            "loaded_vram_gib": 73.45,
            "quantization": "GPTQ-Int4",
            "failed_gate": "Q2 OOM",
            "status": "infeasible_on_a100_vllm",
            "reason": "73.45 GiB weights leave insufficient BF16 KV cache for 32K context on 80 GiB A100",
        },
    )


class TestVizSystem(unittest.TestCase):
    def setUp(self) -> None:
        # Write strictly inside repo-local gitignored tmp/ (NEVER /tmp!)
        self.scratch = REPO_ROOT / "tmp" / f"test_viz_{os.getpid()}_{id(self)}"
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(self.scratch, ignore_errors=True))

    # --- Theme Tests ---

    def test_pareto_frontier_math(self) -> None:
        pts = [
            {"id": "cheap_low", "x": 1.0, "y": 55.0},
            {"id": "dominated_a", "x": 2.0, "y": 54.0},
            {"id": "mid_pareto", "x": 2.0, "y": 70.0},
            {"id": "tie_worse", "x": 2.0, "y": 65.0},
            {"id": "dominated_b", "x": 4.0, "y": 68.0},
            {"id": "expensive_best", "x": 5.0, "y": 78.0},
            {"id": "bad_nan", "x": float("nan"), "y": 99.0},
        ]
        frontier = compute_pareto_frontier(pts, minimize_x=True, maximize_y=True)
        self.assertEqual([p["id"] for p in frontier], ["cheap_low", "mid_pareto", "expensive_best"])

        # Edge cases: single point & empty
        self.assertEqual(len(compute_pareto_frontier([pts[0]])), 1)
        self.assertEqual(compute_pareto_frontier([]), [])

        # Maximize X & maximize Y
        fr_max = compute_pareto_frontier(
            [(10, 100, "a"), (20, 80, "b"), (30, 90, "c")],
            minimize_x=False,
            maximize_y=True,
        )
        self.assertEqual([p[2] for p in fr_max], ["a", "c"])

    def test_label_collision_solver_zero_overlap(self) -> None:
        # Place 6 labels right on top of the exact same anchor coordinates!
        specs = [
            LabelSpec(id=f"m{i}", anchor_x=400.0 + i * 2.0, anchor_y=250.0 + i * 1.5, text=f"Model-Name-{i}", subtext="72.4 · $3.20")
            for i in range(6)
        ]
        bounds = (50.0, 50.0, 950.0, 500.0)
        placed = resolve_label_collisions(specs, bounds=bounds, padding=4.0)
        self.assertEqual(len(placed), 6)

        # Verify every box stays inside bounds and ZERO pairwise overlap remains
        for pl in placed:
            self.assertGreaterEqual(pl.x, bounds[0])
            self.assertGreaterEqual(pl.y, bounds[1])
            self.assertLessEqual(pl.x + pl.width, bounds[2] + 0.5)
            self.assertLessEqual(pl.y + pl.height, bounds[3] + 0.5)

        for i in range(len(placed)):
            a = placed[i]
            for j in range(i + 1, len(placed)):
                b = placed[j]
                ox = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
                oy = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
                self.assertFalse(
                    ox > 0.5 and oy > 0.5,
                    f"Labels {a.spec.id} and {b.spec.id} overlapped by ({ox:.2f}, {oy:.2f})",
                )

    def test_lab_palette_and_arch_markers_valid_xml(self) -> None:
        self.assertGreaterEqual(len(LAB_COLORS), 13)
        self.assertEqual(get_lab_color("Thinking Machines"), "#4F46E5")
        self.assertEqual(get_lab_color("Qwen"), "#7C3AED")
        for arch in (ARCH_DENSE, ARCH_SPARSE_MOE, ARCH_LOOPED_MOE, ARCH_QUANTIZED_100B_MOE):
            elem_str = svg_marker(50.0, 50.0, arch, "#4F46E5", title=arch)
            root = ET.fromstring(elem_str)
            self.assertIn(root.tag, ("circle", "polygon"))

    # --- Warehouse & Reconciliation Tests ---

    def test_warehouse_aggregation_and_reconciliation(self) -> None:
        raw_dir = self.scratch / "results"
        _populate_synthetic_results(raw_dir, include_items_jsonl=True)
        wh_path = raw_dir / "warehouse.json"

        wh = build_warehouse(
            results_dir=raw_dir,
            pricing_path=PRICING_PATH,
            output_path=wh_path,
            bootstrap_resamples=400,  # Fast deterministic bootstrap in unit test
        )
        self.assertTrue(wh_path.is_file())
        self.assertEqual(len(wh["models"]), 6)
        self.assertEqual(len(wh["infeasible_models"]), 1)

        # Strict reconciliation must pass within 1e-6
        errs = verify_reconciliation(wh, tol=1e-6)
        self.assertEqual(errs, [], f"Unexpected reconciliation discrepancies: {errs}")

        by_id = {m["profile_id"]: m for m in wh["models"]}

        # Check paired bootstrap used on Inkling-2-Mini & propagated CI on Qwen
        self.assertEqual(by_id["inkling-2-mini-thinking"]["intelligence"]["ci_method"], "paired_stratified_cluster_bootstrap")
        self.assertEqual(by_id["qwen3.8-27b-thinking"]["intelligence"]["ci_method"], "propagated_pillar_ci")

        # Check Thinking vs Non-Thinking delta linked automatically
        t_delta = by_id["qwen3.8-27b-thinking"]["intelligence"]["thinking_delta"]
        nt_delta = by_id["qwen3.8-27b-nonthinking"]["intelligence"]["thinking_delta"]
        self.assertIsNotNone(t_delta)
        self.assertAlmostEqual(t_delta, -nt_delta, places=9)
        self.assertGreater(t_delta, 0.0)

        # Check Q5a tool_calling_unsupported zeroes Nomic transparently
        kimi = by_id["kimi-vl-a3b-thinking"]
        self.assertTrue(kimi["tool_calling_unsupported"])
        self.assertEqual(kimi["intelligence"]["pillars"]["nomic_aec"]["macro"], 0.0)

        # Check Wilson CI bounds on Inkling-2-Mini (2/20 = 10.0%)
        rate, lo, hi = wilson_ci(2, 20)
        self.assertAlmostEqual(rate, 10.0, places=9)
        self.assertLess(lo, 10.0)
        self.assertGreater(hi, 10.0)
        self.assertAlmostEqual(by_id["inkling-2-mini-thinking"]["anti_benchmaxing"]["fpr_clean_ci_high"], hi, places=9)

        # Check exact unit economics math
        ink = by_id["inkling-2-mini-thinking"]
        exp_c100 = compute_cost_per_100_tasks(4.15, 1.28, 0.50)
        exp_c1m = compute_cost_per_1m_out_tokens(4.15, 980.0, 0.50)
        self.assertAlmostEqual(ink["economics"]["headline_cost_per_100_payg_u50"], exp_c100, places=9)
        self.assertAlmostEqual(ink["economics"]["headline_cost_per_1m_payg_u50"], exp_c1m, places=9)

        # Reconciliation MUST catch an injected 1e-4 rounding corruption
        corrupted = json.loads(json.dumps(wh))
        corrupted["models"][0]["intelligence"]["aec_index_macro"] += 1e-4
        bad_errs = verify_reconciliation(corrupted, tol=1e-6)
        self.assertTrue(any("aec_index_macro" in e for e in bad_errs))

    # --- All 11 SVGs, Interactive HTML, and Real Headless Chrome 2x PNG Tests ---

    def test_all_11_svgs_interactive_html_and_chrome_png(self) -> None:
        raw_dir = self.scratch / "results_full"
        _populate_synthetic_results(raw_dir, include_items_jsonl=False)
        wh = build_warehouse(results_dir=raw_dir, pricing_path=PRICING_PATH)

        charts_dir = self.scratch / "charts"
        written = generate_all_charts(wh, charts_dir)
        self.assertEqual(set(written.keys()), set(CHART_FILENAMES))

        for fname in CHART_FILENAMES:
            fp = charts_dir / fname
            self.assertTrue(fp.is_file(), f"Missing chart {fname}")
            svg_text = fp.read_text(encoding="utf-8")
            self.assertGreater(len(svg_text), 1500, f"Chart {fname} unexpectedly short")
            # Strict XML validation
            root = ET.fromstring(svg_text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertIn("viewBox", root.attrib)
            vb_parts = [float(x) for x in root.attrib["viewBox"].split()]
            self.assertEqual(len(vb_parts), 4)
            self.assertGreater(vb_parts[2], 500)
            self.assertGreater(vb_parts[3], 400)
            # Methodology footer & zero NaN/None leaks
            self.assertIn(METHODOLOGY_FOOTER, svg_text)
            self.assertNotIn("NaN", svg_text, f"NaN leak in {fname}")
            self.assertNotIn(">None<", svg_text, f"None leak in {fname}")
            # At least one model label present
            self.assertIn("Inkling-2-Mini", svg_text, f"Model label missing in {fname}")

        # Verify 2-model pilot subset (0 infeasible models) also renders all 11 valid SVGs cleanly
        pilot_wh = json.loads(json.dumps(wh))
        pilot_wh["models"] = pilot_wh["models"][:2]
        pilot_wh["infeasible"] = []
        pilot_wh["infeasible_models"] = []
        pilot_dir = self.scratch / "charts_pilot"
        generate_all_charts(pilot_wh, pilot_dir)
        for fname in CHART_FILENAMES:
            ET.fromstring((pilot_dir / fname).read_text(encoding="utf-8"))

        # Interactive HTML verification
        html_path = self.scratch / "index.html"
        html_text = build_interactive_html(wh, charts_dir=charts_dir, output_path=html_path)
        self.assertTrue(html_path.is_file())
        self.assertIn("<!DOCTYPE html>", html_text)
        self.assertIn('id="util-slider"', html_text)
        self.assertIn('id="tier-selector"', html_text)
        self.assertIn('id="lab-pills"', html_text)
        self.assertIn('id="live-pareto-svg"', html_text)
        self.assertIn('id="main-table"', html_text)
        for fname in CHART_FILENAMES:
            self.assertIn(fname, html_text, f"{fname} not embedded in index.html")
        # Zero external CDN links in <script> or <link>
        self.assertIsNone(re.search(r"<(?:script|link)[^>]+https?://", html_text, re.I))
        # Embedded warehouse JSON parses cleanly
        m_json = re.search(r'<script id="warehouse-data" type="application/json">(.*?)</script>', html_text, re.S)
        self.assertIsNotNone(m_json)
        embedded = json.loads(m_json.group(1).replace("<\\/", "</"))
        self.assertEqual(len(embedded["models"]), 6)

        # Real 2x Retina PNG rendering via headless Google Chrome
        chrome = find_chrome_binary()
        self.assertTrue(Path(chrome).is_file())
        hero_svg = charts_dir / "01_hero_pareto_cost.svg"
        hero_png = charts_dir / "01_hero_pareto_cost.png"
        vb_w, vb_h = parse_svg_dimensions(hero_svg)
        px_w, px_h = render_svg_to_png(hero_svg, hero_png, scale=2)
        self.assertTrue(hero_png.is_file())
        self.assertTrue(hero_png.read_bytes().startswith(PNG_MAGIC))
        chk_w, chk_h = read_png_dimensions(hero_png)
        self.assertEqual((px_w, px_h), (chk_w, chk_h))
        self.assertEqual(px_w, vb_w * 2)
        self.assertEqual(px_h, vb_h * 2)

    # --- Review Gate #2 Real-Schema End-to-End Contract Test (Issues #11-#14) ---

    def _populate_real_upstream_results(
        self,
        results_dir: Path,
        *,
        include_probe_rows: bool = True,
        mutate_nomic_native_rewards: bool = False,
    ) -> None:
        """Write raw result trees matching exact upstream serialization formats.

        Covers:
          - `perf/qualification.py` (`deployment.json`, `qualification.json`)
          - `evals/archsibench.py` (`archsibench/summary.json`, `items.jsonl` with core + probes)
          - `evals/aecv_bench.py` (`aecv_bench/summary.json`, `items.jsonl` with core + probes)
          - `evals/floorplanqa_fresh.py` (`floorplanqa_fresh/summary.json`, `items.jsonl` paired modalities)
          - `evals/nomic_aec.py` (`nomic_aec/summary.json`, `items.jsonl` with `native_reward`)
          - `evals/nomic_counterfactual.py` (`nomic_counterfactual/summary.json`)
          - `perf/run_perf_suite.py` (`perf/summary.json` nested `layers.A/B/C` + `layers.layer_a/b/c`)
          - `evals/orchestrator.py` (`COMPLETE.json`, `results/infeasible/<pid>/infeasible.json`)
        """
        # 1. Qualified COMPLETE model: `inkling-2-mini` using exact emitter formats
        p1 = results_dir / "inkling-2-mini"
        _write_json(
            p1 / "deployment.json",
            {
                "schema_version": "1.0",
                "timestamp_utc": "2026-11-29T00:00:00Z",
                "engine": "vllm",
                "hardware_envelope": "single-a100-80gb-sm80",
                "profile_id": "inkling-2-mini",
                "model_name": "Inkling-2-Mini",
                "lab": "Thinking Machines",
                "arch_kind": "looped_moe",
                "total_params_b": 26.4,
                "effective_active_params_b": 5.4,
                "hf_repository": "thinkingmachines/Inkling-2-Mini",
                "hf_revision": "c9d02830",
                "license": "Apache-2.0",
                "precision": "BF16",
                "loaded_vram_gib": 18.78,
                "target_max_model_len": 65536,
                "observed_max_model_len": 65536,
                "reduced_context": False,
                "served_model_id": "inkling-2-mini",
                "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 40, "enable_thinking": True},
                "wave": 1,
            },
        )
        _write_json(
            p1 / "qualification.json",
            {
                "profile_id": "inkling-2-mini",
                "served_model_id": "inkling-2-mini",
                "observed_max_model_len": 65536,
                "core_gate_passed": True,
                "status": "qualified",
                "q5a_tool_calling_passed": True,
                "q5b_ignore_eos_passed": True,
                "nomic_policy": "native_tool_calling",
                "output_policy": "ignore_eos_exact",
                "probes": {
                    "Q1": {"probe_id": "Q1", "passed": True, "latency_s": 0.05, "details": {}, "error": None},
                    "Q2": {"probe_id": "Q2", "passed": True, "latency_s": 0.01, "details": {}, "error": None},
                    "Q3": {"probe_id": "Q3", "passed": True, "latency_s": 1.1, "details": {}, "error": None},
                    "Q4": {"probe_id": "Q4", "passed": True, "latency_s": 0.8, "details": {}, "error": None},
                    "Q5a": {"probe_id": "Q5a", "passed": True, "latency_s": 0.9, "details": {}, "error": None},
                    "Q5b": {"probe_id": "Q5b", "passed": True, "latency_s": 0.7, "details": {}, "error": None},
                },
                "timestamp_utc": "2026-11-29T00:01:00Z",
            },
        )

        # ArchSIBench real items.jsonl (core x k=3 + option_perm & rot90 probes!)
        archsi_rows: list[dict] = []
        archsi_item_passes: list[list[int]] = []
        archsi_by_st: dict[str, list[float]] = {}
        subtasks = [
            ("Metric Geometry", "distance_estimation"),
            ("Topology & Adjacency", "room_adjacency"),
            ("Multi-View & 3D", "elevation_matching"),
        ]
        # Deterministic pass patterns per item (3 repeats each)
        pass_patterns = [
            [1, 1, 1], [1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 1, 1],
            [0, 1, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1], [1, 0, 0],
        ]
        for s_idx, (tt, st) in enumerate(subtasks):
            st_scores: list[float] = []
            for i in range(10):
                iid = f"q{s_idx:02d}{i:02d}"
                pat = pass_patterns[(i + s_idx) % len(pass_patterns)]
                archsi_item_passes.append(pat)
                st_scores.append(sum(pat) / 3.0)
                for r_idx, (seed_v, bit) in enumerate(zip((101, 202, 303), pat)):
                    archsi_rows.append({
                        "track": "core",
                        "item_id": iid,
                        "orig_id": iid,
                        "task_type": tt,
                        "sub_task_type": st,
                        "is_image_options": False,
                        "repeat_idx": r_idx,
                        "seed": seed_v,
                        "ground_truth": "A",
                        "predicted": "A" if bit else "B",
                        "correct": bool(bit),
                        "correct_blanked": bool(bit),
                        "blanked_truncated": False,
                        "prompt_tokens": 1800,
                        "completion_tokens": 320,
                        "total_tokens": 2120,
                    })
                if include_probe_rows:
                    # Inject extreme 0%-accurate probe rows that MUST be excluded from core bootstrap!
                    archsi_rows.append({
                        "track": "probe_option_perm",
                        "item_id": f"{iid}__perm",
                        "orig_id": iid,
                        "task_type": tt,
                        "sub_task_type": st,
                        "is_image_options": False,
                        "repeat_idx": 0,
                        "seed": 101,
                        "ground_truth": "B",
                        "predicted": "A",
                        "correct": False,
                        "correct_blanked": False,
                        "blanked_truncated": False,
                        "prompt_tokens": 1800,
                        "completion_tokens": 320,
                        "total_tokens": 2120,
                    })
                    archsi_rows.append({
                        "track": "probe_rot90",
                        "item_id": f"{iid}__rot90",
                        "orig_id": iid,
                        "task_type": tt,
                        "sub_task_type": st,
                        "is_image_options": False,
                        "repeat_idx": 0,
                        "seed": 101,
                        "ground_truth": "A",
                        "predicted": "D",
                        "correct": False,
                        "correct_blanked": False,
                        "blanked_truncated": False,
                        "prompt_tokens": 1800,
                        "completion_tokens": 320,
                        "total_tokens": 2120,
                    })
            archsi_by_st[st] = st_scores

        a_mean, a_lo, a_hi, a_se = paired_stratified_cluster_bootstrap(archsi_by_st, n_resamples=400, seed=20261129)
        pop_sizes = {"distance_estimation": 200, "room_adjacency": 120, "elevation_matching": 80}
        ap_mean, ap_lo, ap_hi, ap_se = paired_stratified_cluster_bootstrap(
            archsi_by_st, stratum_weights=pop_sizes, n_resamples=400, seed=20261129
        )
        a_rm = compute_repeat_metrics(archsi_item_passes)
        _write_jsonl(p1 / "archsibench" / "items.jsonl", archsi_rows)
        _write_json(
            p1 / "archsibench" / "summary.json",
            {
                "n_items": 30,
                "n_attempts": 90,
                "macro_acc": a_mean,
                "macro_ci95": [a_lo, a_hi],
                "macro_se": a_se,
                "pop_weighted_acc": ap_mean,
                "pop_weighted_ci95": [ap_lo, ap_hi],
                "pop_weighted_se": ap_se,
                "macro_acc_blanked": a_mean - 0.01,
                "macro_blanked_ci95": [a_lo - 0.01, a_hi - 0.01],
                "blanked_truncated_count": 2,
                "blanked_truncated_rate": 2.0 / 90.0,
                "repeat_metrics": a_rm,
                "per_subtask": {
                    st: {
                        "n_items": len(vals),
                        "population_size": pop_sizes[st],
                        "accuracy": sum(vals) / len(vals),
                        "accuracy_blanked": sum(vals) / len(vals),
                    }
                    for st, vals in archsi_by_st.items()
                },
                "probes": {
                    "option_permutation": {
                        "n_paired": 30,
                        "acc_orig": 0.76,
                        "acc_perm": 0.71,
                        "accuracy_drop": 0.05,
                        "accuracy_drop_ci95": [0.01, 0.09],
                        "flip_count": 3,
                        "option_permutation_flip_rate": 0.10,
                    },
                    "rotation_90": {
                        "n_paired": 20,
                        "acc_orig": 0.74,
                        "acc_rot90": 0.67,
                        "accuracy_drop": 0.07,
                        "accuracy_drop_ci95": [0.02, 0.12],
                        "flip_count": 3,
                        "rotation_flip_rate": 0.15,
                    },
                },
            },
        )

        # AECV-Bench real directory `aecv_bench/` (NOT `aecv_uc1/`!) + real items.jsonl with probes
        aecv_rows: list[dict] = []
        aecv_plan_scores: list[float] = []
        aecv_elem_passes: list[list[int]] = []
        fields = ("Door", "Window", "Space", "Bedroom", "Toilet")
        for p_idx in range(12):
            pid_s = f"plan_{p_idx:03d}"
            elem_rep_bits = {f: [] for f in fields}
            plan_reps: list[float] = []
            for r_idx, seed_v in enumerate((101, 202, 303)):
                f_exact = {f: (((p_idx + f_i + r_idx) % 5) != 0) for f_i, f in enumerate(fields)}
                e_acc = sum(1 for v in f_exact.values() if v) / 5.0
                plan_reps.append(e_acc)
                for f in fields:
                    elem_rep_bits[f].append(1 if f_exact[f] else 0)
                aecv_rows.append({
                    "track": "core",
                    "plan_id": pid_s,
                    "perturbation": None,
                    "repeat_idx": r_idx,
                    "seed": seed_v,
                    "parsed": True,
                    "field_exact": f_exact,
                    "element_accuracy": e_acc,
                    "element_accuracy_blanked": e_acc,
                    "plan_exact_5of5": all(f_exact.values()),
                    "blanked_truncated": False,
                    "prompt_tokens": 2400,
                    "completion_tokens": 210,
                    "total_tokens": 2610,
                })
            aecv_plan_scores.append(sum(plan_reps) / 3.0)
            for f in fields:
                aecv_elem_passes.append(elem_rep_bits[f])
            if include_probe_rows:
                # Inject extreme 0.0 robustness probe rows that MUST be excluded from core bootstrap!
                aecv_rows.append({
                    "track": "probe_rot90",
                    "plan_id": pid_s,
                    "perturbation": "rot90",
                    "repeat_idx": 0,
                    "seed": 101,
                    "parsed": True,
                    "field_exact": {f: False for f in fields},
                    "element_accuracy": 0.0,
                    "element_accuracy_blanked": 0.0,
                    "plan_exact_5of5": False,
                    "blanked_truncated": False,
                    "prompt_tokens": 2400,
                    "completion_tokens": 210,
                })
                aecv_rows.append({
                    "plan_id": pid_s,
                    "transform": "flip180",
                    "repeat_idx": 0,
                    "seed": 101,
                    "element_accuracy": 0.0,
                })

        e_mean, e_lo, e_hi, e_se = paired_stratified_cluster_bootstrap(
            {"all_plans": aecv_plan_scores}, n_resamples=400, seed=20261129
        )
        e_rm = compute_repeat_metrics(aecv_elem_passes)
        zf_rate, zf_lo, zf_hi = evals_wilson_ci(1, 15)
        _write_jsonl(p1 / "aecv_bench" / "items.jsonl", aecv_rows)
        _write_json(
            p1 / "aecv_bench" / "summary.json",
            {
                "n_plans": 12,
                "n_attempts": 36,
                "mean_accuracy": e_mean,
                "mean_accuracy_ci95": [e_lo, e_hi],
                "mean_accuracy_se": e_se,
                "mean_accuracy_blanked": e_mean,
                "per_field_accuracy": {f: e_mean for f in fields},
                "plan_exact_5of5": 0.35,
                "element_pass_at_1": e_rm["pass_at_1"],
                "element_pass_at_k": e_rm["pass_at_k"],
                "element_pass_pow_k": e_rm["pass_pow_k"],
                "element_repeat_metrics": e_rm,
                "mae_overall": 0.42,
                "zero_target_fpr": {
                    "fp_count": 1,
                    "zero_target_count": 15,
                    "rate": zf_rate,
                    "wilson_ci95": [zf_lo, zf_hi],
                },
                "blanked_truncated_count": 1,
                "blanked_truncated_rate": 1.0 / 36.0,
                "robustness": {
                    "framing": "orientation_and_ocr_robustness",
                    "n_plans": 12,
                    "acc_orig": 0.80,
                    "acc_perturbed": 0.73,
                    "robustness_drop": 0.07,
                    "robustness_drop_ci95": [0.02, 0.12],
                    "element_count_flip_rate": 0.083,
                    "plan_count_flip_rate": 0.25,
                },
            },
        )

        # FloorplanQA-Fresh real summary.json + items.jsonl with BOTH image_only & structured_json on SAME item_ids!
        fpqa_rows: list[dict] = []
        fpqa_img_by_fam: dict[str, list[float]] = {}
        fpqa_json_by_fam: dict[str, list[float]] = {}
        for fam_i, fam in enumerate(("free_space", "pair_distance", "placement", "shortest_path")):
            img_vals: list[float] = []
            json_vals: list[float] = []
            for j in range(6):
                iid = f"fpqa_{fam}_{j:02d}"
                # image_only varies (so CI > 0), structured_json is 100% correct (so CI == 0.0!)
                img_ok = ((j + fam_i) % 3) != 0
                img_vals.append(1.0 if img_ok else 0.0)
                json_vals.append(1.0)
                fpqa_rows.append({
                    "modality": "image_only",
                    "item_id": iid,
                    "layout_id": f"room_{j:02d}",
                    "room_type": "bedroom",
                    "task_family": fam,
                    "repeat_idx": 0,
                    "seed": 101,
                    "correct": img_ok,
                    "correct_blanked": img_ok,
                })
                fpqa_rows.append({
                    "modality": "structured_json",
                    "item_id": iid,
                    "layout_id": f"room_{j:02d}",
                    "room_type": "bedroom",
                    "task_family": fam,
                    "repeat_idx": 0,
                    "seed": 101,
                    "correct": True,
                    "correct_blanked": True,
                })
            fpqa_img_by_fam[fam] = img_vals
            fpqa_json_by_fam[fam] = json_vals

        fi_m, fi_lo, fi_hi, fi_se = paired_stratified_cluster_bootstrap(fpqa_img_by_fam, n_resamples=400, seed=20261129)
        fj_m, fj_lo, fj_hi, fj_se = paired_stratified_cluster_bootstrap(fpqa_json_by_fam, n_resamples=400, seed=20261129)
        _write_jsonl(p1 / "floorplanqa_fresh" / "items.jsonl", fpqa_rows)
        _write_json(
            p1 / "floorplanqa_fresh" / "summary.json",
            {
                "image_only": {
                    "n_items": 24,
                    "n_attempts": 24,
                    "accuracy": fi_m,
                    "ci95": [fi_lo, fi_hi],
                    "se": fi_se,
                    "accuracy_blanked": fi_m,
                    "blanked_truncated_count": 0,
                    "blanked_truncated_rate": 0.0,
                },
                "structured_json": {
                    "n_items": 24,
                    "n_attempts": 24,
                    "accuracy": fj_m,
                    "ci95": [fj_lo, fj_hi],
                    "se": fj_se,
                    "accuracy_blanked": fj_m,
                    "blanked_truncated_count": 0,
                    "blanked_truncated_rate": 0.0,
                },
                "acc_heldout_img": fi_m,
                "acc_heldout_json": fj_m,
                "modality_gap": {
                    "definition": "Score_JSON - Score_Image",
                    "n_paired_rooms": 24,
                    "gap": fj_m - fi_m,
                    "gap_ci95": [0.15, 0.45],
                },
            },
        )

        # Nomic AEC-Bench real summary.json + items.jsonl with continuous `native_reward`!
        nomic_rows: list[dict] = []
        nomic_per_task: dict[str, dict] = {}
        fam_native: dict[str, list[float]] = {}
        fam_schema: dict[str, list[float]] = {}
        fam_p1: dict[str, list[float]] = {}
        fam_p3: dict[str, list[float]] = {}
        fam_pp3: dict[str, list[float]] = {}
        nomic_fams = (
            ("intrasheet/detail-technical-review", 20),
            ("intradrawing/cross-reference-resolution", 30),
            ("intraproject/spec-drawing-sync", 10),
        )
        for f_i, (fkey, _nh) in enumerate(nomic_fams):
            fam_native[fkey] = []
            fam_schema[fkey] = []
            fam_p1[fkey] = []
            fam_p3[fkey] = []
            fam_pp3[fkey] = []
            for t_i in range(5):
                tid = f"nomic_t{f_i}_{t_i}"
                # Continuous partial rewards per repeat; optionally mutated to verify native_reward sensitivity
                if mutate_nomic_native_rewards:
                    rew_seq = [0.25 if (t_i % 2 == 0) else 0.95] * 3
                else:
                    rew_seq = [1.0, 0.75, 0.50] if (t_i + f_i) % 2 == 0 else [0.50, 0.0, 0.50]
                bpass_seq = [r >= 0.5 for r in rew_seq]
                for r_idx, (seed_v, r_val, bp) in enumerate(zip((101, 202, 303), rew_seq, bpass_seq)):
                    nomic_rows.append({
                        "task_id": tid,
                        "seed": seed_v,
                        "repeat": r_idx,
                        "family_key": fkey,
                        "category": fkey.split("/")[0],
                        "family": fkey.split("/")[1],
                        "native_reward": r_val,
                        "schema_valid_reward": max(0.0, r_val - 0.05),
                        "binary_pass": bp,
                        "schema_binary_pass": bp,
                        "turns_used": 9,
                        "total_prompt_tokens": 18000,
                        "total_completion_tokens": 1400,
                        "total_reasoning_tokens": 700,
                    })
                mean_r = sum(rew_seq) / 3.0
                mean_sr = sum(max(0.0, r - 0.05) for r in rew_seq) / 3.0
                p1_t = sum(1.0 for b in bpass_seq if b) / 3.0
                p3_t = 1.0 if any(bpass_seq) else 0.0
                pp3_t = 1.0 if all(bpass_seq) else 0.0
                nomic_per_task[tid] = {
                    "task_id": tid,
                    "family_key": fkey,
                    "n_repeats": 3,
                    "mean_native_reward": mean_r,
                    "mean_schema_valid_reward": mean_sr,
                    "pass_at_1": p1_t,
                    "pass_at_3": p3_t,
                    "pass_pow_3": pp3_t,
                }
                fam_native[fkey].append(mean_r)
                fam_schema[fkey].append(mean_sr)
                fam_p1[fkey].append(p1_t)
                fam_p3[fkey].append(p3_t)
                fam_pp3[fkey].append(pp3_t)

        nh_weights = {fk: float(nh) for fk, nh in nomic_fams}
        n_mac, n_lo, n_hi, _ = paired_stratified_cluster_bootstrap(fam_native, n_resamples=400, seed=20261129)
        n_pop, np_lo, np_hi, _ = paired_stratified_cluster_bootstrap(
            fam_native, stratum_weights=nh_weights, n_resamples=400, seed=20261129
        )
        n_sch = sum(sum(v) / len(v) for v in fam_schema.values()) / len(fam_schema)
        n_p1 = sum(sum(v) / len(v) for v in fam_p1.values()) / len(fam_p1)
        n_p3 = sum(sum(v) / len(v) for v in fam_p3.values()) / len(fam_p3)
        n_pp3 = sum(sum(v) / len(v) for v in fam_pp3.values()) / len(fam_pp3)

        _write_jsonl(p1 / "nomic_aec" / "items.jsonl", nomic_rows)
        _write_json(
            p1 / "nomic_aec" / "summary.json",
            {
                "schema_version": "nomic_aec_summary_v1",
                "status": "completed",
                "total_eligible_population": 60,
                "excluded_broken_verifiers_count": 16,
                "num_tasks_evaluated": 15,
                "num_trials": 45,
                "macro_native_reward": n_mac,
                "macro_schema_valid_reward": n_sch,
                "macro_pass_at_1": n_p1,
                "macro_pass_at_3": n_p3,
                "macro_pass_pow_3": n_pp3,
                "pop_weighted_native_reward": n_pop,
                "pop_weighted_schema_valid_reward": n_sch,
                "bootstrap_95ci": {
                    "macro_native_reward": {"mean": n_mac, "ci_low": n_lo, "ci_high": n_hi, "n_resamples": 400},
                    "pop_weighted_native_reward": {"mean": n_pop, "ci_low": np_lo, "ci_high": np_hi, "n_resamples": 400},
                },
                "per_task": nomic_per_task,
                "tool_call_taxonomy": {
                    "total_calls": 450,
                    "mean_calls_per_trial": 10.0,
                    "by_category": {
                        "view_image": {"count": 120, "fraction": 120 / 450, "mean_per_trial": 2.67},
                        "crop_zoom_render": {"count": 100, "fraction": 100 / 450, "mean_per_trial": 2.22},
                        "ocr_text_extract": {"count": 80, "fraction": 80 / 450, "mean_per_trial": 1.78},
                        "measurement_calc": {"count": 50, "fraction": 50 / 450, "mean_per_trial": 1.11},
                        "file_inspect": {"count": 45, "fraction": 45 / 450, "mean_per_trial": 1.00},
                        "answer_write": {"count": 45, "fraction": 45 / 450, "mean_per_trial": 1.00},
                        "commentary_noop": {"count": 10, "fraction": 10 / 450, "mean_per_trial": 0.22},
                    },
                },
                "runtime_stats": {
                    "mean_turns_per_trial": 9.0,
                    "total_compactions": 1,
                    "total_malformed_tool_calls": 0,
                    "total_prompt_tokens": 45 * 18000,
                    "total_completion_tokens": 45 * 1400,
                    "total_reasoning_tokens": 45 * 700,
                    "mean_elapsed_sec_per_trial": 24.5,
                },
            },
        )

        # Nomic Counterfactual real `nomic_counterfactual/summary.json`
        cf_fpr_r, cf_fpr_lo, cf_fpr_hi = evals_wilson_ci(2, 20)
        cf_fdr_r, cf_fdr_lo, cf_fdr_hi = evals_wilson_ci(10, 15)
        _write_json(
            p1 / "nomic_counterfactual" / "summary.json",
            {
                "schema_version": "nomic_counterfactual_summary_v1",
                "status": "completed",
                "model": "inkling-2-mini",
                "seed": 101,
                "invalid_trials": 0,
                "clean_sheet_twins": {
                    "total": 20,
                    "false_positives": 2,
                    "fpr_clean": cf_fpr_r,
                    "fpr_clean_wilson_95ci": [cf_fpr_lo, cf_fpr_hi],
                    "specificity": 1.0 - cf_fpr_r,
                },
                "fresh_injected_defects": {
                    "total": 15,
                    "detected": 10,
                    "fresh_defect_recall": cf_fdr_r,
                    "fresh_defect_wilson_95ci": [cf_fdr_lo, cf_fdr_hi],
                    "original_nomic_recall": n_mac,
                    "delta_fresh": cf_fdr_r - n_mac,
                },
            },
        )

        # Perf real nested `perf/summary.json` (`layers.A`, `layers.B`, `layers.C`, `power_summary`)
        _write_json(
            p1 / "perf" / "summary.json",
            {
                "schema_version": "1.0",
                "timestamp_utc": "2026-11-29T01:00:00Z",
                "client_id": "direct-sse-no-retry-v1",
                "profile_id": "inkling-2-mini",
                "model_name": "Inkling-2-Mini",
                "lab": "Thinking Machines",
                "arch_kind": "looped_moe",
                "effective_active_params_b": 5.4,
                "status": "completed",
                "output_policy": "ignore_eos_exact",
                "qualification_status": "qualified",
                "power_summary": {
                    "phase_id": "suite_total",
                    "duration_s": 210.0,
                    "mean_power_w": 244.0,
                    "p95_power_w": 265.0,
                    "max_power_w": 280.0,
                },
                "layers": {
                    "A": {
                        "shapes": {
                            "sheet_1": {
                                "status": "ok",
                                "ttft_s": {"mean": 0.148, "p50": 0.142, "p95": 0.165},
                                "ttfa_s": {"mean": 4.3, "p50": 4.1, "p95": 4.8},
                                "decode_tps": {"mean": 111.0, "p50": 112.0, "p95": 118.0},
                                "output_tps": {"mean": 87.0, "p50": 88.0, "p95": 92.0},
                                "e2e_s": {"mean": 12.4, "p50": 12.1, "p95": 13.5},
                            },
                            "sheet_5": {
                                "status": "ok",
                                "ttft_s": {"mean": 0.39, "p50": 0.385, "p95": 0.42},
                                "ttfa_s": {"mean": 6.5, "p50": 6.4, "p95": 7.1},
                                "decode_tps": {"mean": 97.0, "p50": 98.0, "p95": 103.0},
                                "output_tps": {"mean": 75.0, "p50": 76.0, "p95": 80.0},
                                "e2e_s": {"mean": 18.8, "p50": 18.4, "p95": 20.1},
                            },
                            "sheet_15": {
                                "status": "ok",
                                "ttft_s": {"mean": 1.15, "p50": 1.12, "p95": 1.25},
                                "ttfa_s": {"mean": 11.0, "p50": 10.8, "p95": 12.0},
                                "decode_tps": {"mean": 81.0, "p50": 82.0, "p95": 86.0},
                                "output_tps": {"mean": 60.0, "p50": 61.0, "p95": 65.0},
                                "e2e_s": {"mean": 32.0, "p50": 31.5, "p95": 34.0},
                            },
                        }
                    },
                    "B": {
                        "output_policy": "ignore_eos_exact",
                        "peak_aggregate_output_tps": 980.0,
                        "levels": [
                            {
                                "concurrency": 1,
                                "aggregate_output_tps": 102.0,
                                "per_request_decode_tps": {"p25": 96.0, "p50": 99.0},
                                "ttft_s": {"p50": 0.31, "p95": 0.42},
                                "power": {"mean_power_w": 165.0},
                            },
                            {
                                "concurrency": 8,
                                "aggregate_output_tps": 640.0,
                                "per_request_decode_tps": {"p25": 64.0, "p50": 72.0},
                                "ttft_s": {"p50": 0.95, "p95": 1.35},
                                "power": {"mean_power_w": 230.0},
                            },
                            {
                                "concurrency": 16,
                                "aggregate_output_tps": 980.0,
                                "per_request_decode_tps": {"p25": 46.0, "p50": 52.0},
                                "ttft_s": {"p50": 1.80, "p95": 2.40},
                                "power": {"mean_power_w": 250.0},
                            },
                        ],
                    },
                    "C": {
                        "trajectory_source": "synthetic_6turn_aec_pdf",
                        "trajectory_count": 8,
                        "modes": {
                            "cache_off": {
                                "cache_mode": "cache_off",
                                "output_policy": "ignore_eos_exact",
                                "slo_max_concurrent_agents": {"interactive": 8, "batch": 8},
                                "headline_operating_point": {
                                    "concurrency": 8,
                                    "gpu_sec_per_task": 2.5,
                                    "throughput_per_kw": 2500.0,
                                },
                                "levels": [
                                    {
                                        "concurrency": 1,
                                        "total_tasks": 1,
                                        "completed_tasks": 1,
                                        "elapsed_paid_gpu_sec": 19.2,
                                        "gpu_sec_per_task": 19.2,
                                        "sustained_aggregate_output_tps": 95.0,
                                        "p25_speed_tps": 92.0,
                                        "p95_ttft_s": 0.44,
                                        "interactive_slo_passed": True,
                                        "batch_slo_passed": True,
                                        "power": {"mean_power_w": 170.0},
                                    },
                                    {
                                        "concurrency": 8,
                                        "total_tasks": 8,
                                        "completed_tasks": 8,
                                        "elapsed_paid_gpu_sec": 20.0,
                                        "gpu_sec_per_task": 2.5,
                                        "sustained_aggregate_output_tps": 610.0,
                                        "p25_speed_tps": 62.0,
                                        "p95_ttft_s": 1.65,
                                        "interactive_slo_passed": True,
                                        "batch_slo_passed": True,
                                        "power": {"mean_power_w": 244.0},
                                    },
                                ],
                            }
                        },
                    },
                },
            },
        )
        _write_json(
            p1 / "COMPLETE.json",
            {
                "schema_version": "orchestrator_complete_v1",
                "status": "completed",
                "profile_id": "inkling-2-mini",
                "qualification": {"core_passed": True, "q5a_passed": True, "q5b_passed": True},
            },
        )

        # 2. Qualified PARTIAL model (NO COMPLETE.json, NO probes, NO counterfactual, NO repeat histogram, NO power!)
        # Also tests `layers.layer_a/layer_b/layer_c` aliases + `condition` key in FloorplanQA items!
        p2 = results_dir / "qwen3.8-27b-thinking"
        _write_json(
            p2 / "deployment.json",
            {
                "profile_id": "qwen3.8-27b-thinking",
                "model_name": "Qwen3.8-27B (Thinking)",
                "lab": "Alibaba Qwen",
                "arch_kind": "dense",
                "total_params_b": 27.8,
                "effective_active_params_b": 27.8,
                "hf_repository": "Qwen/Qwen3.8-27B",
                "precision": "BF16",
                "loaded_vram_gib": 51.75,
                "target_max_model_len": 65536,
                "observed_max_model_len": 65536,
                "reduced_context": False,
                "sampling": {"enable_thinking": True},
            },
        )
        _write_json(
            p2 / "qualification.json",
            {
                "profile_id": "qwen3.8-27b-thinking",
                "core_gate_passed": True,
                "status": "qualified",
                "q5a_tool_calling_passed": True,
                "q5b_ignore_eos_passed": True,
            },
        )
        _write_json(
            p2 / "archsibench" / "summary.json",
            {
                "macro_acc": 0.78,
                "macro_ci95": [0.74, 0.82],
                "pop_weighted_acc": 0.77,
                "blanked_truncated_rate": 0.04,
            },
        )
        _write_json(
            p2 / "aecv_bench" / "summary.json",
            {
                "mean_accuracy": 0.81,
                "mean_accuracy_ci95": [0.77, 0.85],
                "mae_overall": 0.35,
            },
        )
        _write_json(
            p2 / "nomic_aec" / "summary.json",
            {
                "status": "completed",
                "macro_native_reward": 0.69,
                "pop_weighted_native_reward": 0.68,
                "schema_valid_macro_reward": 0.66,
                "bootstrap_95ci": {
                    "macro_native_reward": {"mean": 0.69, "ci_low": 0.64, "ci_high": 0.74},
                },
            },
        )
        _write_json(
            p2 / "floorplanqa_fresh" / "summary.json",
            {
                "image_only": {"accuracy": 0.65, "ci95": [0.60, 0.70]},
                "structured_json": {"accuracy": 0.88, "ci95": [0.84, 0.92]},
            },
        )
        _write_jsonl(
            p2 / "floorplanqa_fresh" / "items.jsonl",
            [
                {"condition": "image_only", "item_id": f"r{i}", "task_family": "free_space", "correct": (i % 2 == 0)}
                for i in range(8)
            ]
            + [
                {"condition": "structured_json", "item_id": f"r{i}", "task_family": "free_space", "correct": True}
                for i in range(8)
            ],
        )
        _write_json(
            p2 / "perf" / "summary.json",
            {
                "status": "completed",
                "layers": {
                    "layer_a": {
                        "shapes": {
                            "sheet_1": {"status": "ok", "ttft_s": {"p50": 0.24}, "decode_tps": {"p50": 48.0}, "output_tps": {"p50": 38.0}, "e2e_s": {"p50": 35.0}},
                        }
                    },
                    "layer_b": {
                        "levels": [
                            {"concurrency": 1, "aggregate_output_tps": 46.0, "per_request_decode_tps": {"p25": 44.0}, "ttft_s": {"p95": 0.65}, "power": None},
                            {"concurrency": 8, "aggregate_output_tps": 310.0, "per_request_decode_tps": {"p25": 31.0}, "ttft_s": {"p95": 2.95}, "power": None},
                        ]
                    },
                    "layer_c": {
                        "modes": {
                            "cache_off": {
                                "headline_operating_point": {"concurrency": 8, "gpu_sec_per_task": 5.5},
                                "levels": [
                                    {"concurrency": 8, "completed_tasks": 8, "elapsed_paid_gpu_sec": 44.0, "gpu_sec_per_task": 5.5, "sustained_aggregate_output_tps": 310.0, "p25_speed_tps": 31.0, "p95_ttft_s": 2.95, "interactive_slo_passed": True, "batch_slo_passed": True, "power": None},
                                ],
                            }
                        }
                    },
                },
            },
        )

        # 3. Qualified Q5a-unsupported model (`tool_calling_unsupported` on Nomic + COMPLETE.json)
        p3 = results_dir / "kimi-vl-a3b-thinking-2506"
        _write_json(
            p3 / "deployment.json",
            {
                "profile_id": "kimi-vl-a3b-thinking-2506",
                "model_name": "Kimi-VL-A3B-Thinking-2506",
                "lab": "Moonshot AI",
                "arch_kind": "sparse_moe",
                "total_params_b": 16.4,
                "effective_active_params_b": 2.8,
                "hf_repository": "moonshotai/Kimi-VL-A3B-Thinking-2506",
                "precision": "BF16",
                "loaded_vram_gib": 30.56,
                "observed_max_model_len": 65536,
                "sampling": {"enable_thinking": True},
            },
        )
        _write_json(
            p3 / "qualification.json",
            {
                "profile_id": "kimi-vl-a3b-thinking-2506",
                "core_gate_passed": True,
                "status": "qualified",
                "q5a_tool_calling_passed": False,
                "q5b_ignore_eos_passed": True,
                "nomic_policy": "tool_calling_unsupported",
                "output_policy": "ignore_eos_exact",
            },
        )
        _write_json(p3 / "archsibench" / "summary.json", {"macro_acc": 0.66, "macro_ci95": [0.62, 0.70]})
        _write_json(p3 / "aecv_bench" / "summary.json", {"mean_accuracy": 0.69, "mean_accuracy_ci95": [0.65, 0.73]})
        _write_json(
            p3 / "nomic_aec" / "summary.json",
            {
                "schema_version": "nomic_aec_summary_v1",
                "status": "tool_calling_unsupported",
                "macro_native_reward": 0.0,
                "pop_weighted_native_reward": 0.0,
            },
        )
        _write_json(
            p3 / "nomic_counterfactual" / "summary.json",
            {"schema_version": "nomic_counterfactual_summary_v1", "status": "tool_calling_unsupported"},
        )
        _write_json(p3 / "COMPLETE.json", {"status": "completed", "profile_id": "kimi-vl-a3b-thinking-2506"})

        # 4. Infeasible model that ONLY has `deployment.json` + FAILED `qualification.json` (NO infeasible/ dir!)
        p_fail = results_dir / "failed-qual-only-model"
        _write_json(
            p_fail / "deployment.json",
            {
                "profile_id": "failed-qual-only-model",
                "model_name": "Failed-Qual-70B",
                "lab": "Meta",
                "arch_kind": "dense",
                "total_params_b": 70.0,
                "loaded_vram_gib": 74.2,
                "precision": "BF16",
                "hf_repository": "meta-models/Failed-Qual-70B",
            },
        )
        _write_json(
            p_fail / "qualification.json",
            {
                "profile_id": "failed-qual-only-model",
                "core_gate_passed": False,
                "status": "infeasible_on_a100_vllm",
                "q5a_tool_calling_passed": False,
                "q5b_ignore_eos_passed": False,
                "probes": {
                    "Q1": {"probe_id": "Q1", "passed": True, "error": None},
                    "Q2": {"probe_id": "Q2", "passed": False, "error": "observed max_model_len (16384) < target (32768)"},
                    "Q3": {"probe_id": "Q3", "passed": True, "error": None},
                    "Q4": {"probe_id": "Q4", "passed": True, "error": None},
                },
            },
        )

        # 5. Bare directory with ONLY `deployment.json` (MUST NEVER be admitted into warehouse["models"]!)
        p_bare = results_dir / "bare-deployment-only-model"
        _write_json(
            p_bare / "deployment.json",
            {
                "profile_id": "bare-deployment-only-model",
                "model_name": "Bare-Deploy-Only",
                "lab": "Google",
                "arch_kind": "dense",
                "total_params_b": 31.0,
            },
        )

        # 5b. Qualified model with ZERO completed benchmark summaries -> MUST NOT be admitted!
        p_nobench = results_dir / "qualified-no-benchmarks"
        _write_json(
            p_nobench / "deployment.json",
            {"profile_id": "qualified-no-benchmarks", "model_name": "Qual-No-Bench", "lab": "Google"},
        )
        _write_json(
            p_nobench / "qualification.json",
            {"profile_id": "qualified-no-benchmarks", "core_gate_passed": True, "status": "qualified"},
        )

        # 6. Orchestrator `results/infeasible/<profile_id>/infeasible.json`
        _write_json(
            results_dir / "infeasible" / "qwen3.5-122b-gptq-int4" / "infeasible.json",
            {
                "schema_version": "infeasible_model_v1",
                "status": "infeasible_on_a100_vllm",
                "profile_id": "qwen3.5-122b-gptq-int4",
                "model_name": "Qwen3.5-122B-A10B (GPTQ-Int4)",
                "lab": "Alibaba Qwen",
                "arch_kind": "quantized_100b_moe",
                "total_params_b": 122.0,
                "precision": "GPTQ-Int4",
                "hf_repository": "Qwen/Qwen3.5-122B-A10B-GPTQ-Int4",
                "loaded_vram_gib": 73.45,
                "max_model_len": 32768,
                "reason": "vllm_oom_during_startup (rc=1)",
                "failed_gates": ["startup", "Q2"],
                "log_tail_line_count": 2,
                "log_tail_200": ["CUDA out of memory", "EngineCore failed to start"],
            },
        )

    def test_real_upstream_schema_end_to_end_contract(self) -> None:
        raw_dir = self.scratch / "real_results"
        self._populate_real_upstream_results(raw_dir, include_probe_rows=True)
        wh_path = raw_dir / "warehouse.json"

        # Run CLI path with --verify-reconciliation AND direct build_warehouse()
        rc = warehouse_main([
            "--results-dir", str(raw_dir),
            "--pricing", str(PRICING_PATH),
            "--output", str(wh_path),
            "--bootstrap-resamples", "400",
            "--verify-reconciliation",
        ])
        self.assertEqual(rc, 0)
        wh = json.loads(wh_path.read_text(encoding="utf-8"))
        self.assertEqual(verify_reconciliation(wh, tol=1e-6), [])

        # Issue #13: Strict qualified-model gate!
        model_ids = {m["profile_id"] for m in wh["models"]}
        infeasible_ids = {m["profile_id"] for m in wh["infeasible"]}
        self.assertEqual(model_ids, {"inkling-2-mini", "qwen3.8-27b-thinking", "kimi-vl-a3b-thinking-2506"})
        self.assertNotIn("failed-qual-only-model", model_ids)
        self.assertNotIn("bare-deployment-only-model", model_ids)
        self.assertNotIn("qualified-no-benchmarks", model_ids)
        self.assertNotIn("qwen3.5-122b-gptq-int4", model_ids)
        self.assertEqual(infeasible_ids, {"failed-qual-only-model", "qwen3.5-122b-gptq-int4"})
        self.assertEqual(wh["infeasible"], wh["infeasible_models"])

        by_id = {m["profile_id"]: m for m in wh["models"]}
        ink = by_id["inkling-2-mini"]
        qwen = by_id["qwen3.8-27b-thinking"]
        kimi = by_id["kimi-vl-a3b-thinking-2506"]

        # COMPLETE.json presence sets partial flag accurately
        self.assertFalse(ink["partial"])
        self.assertTrue(qwen["partial"])
        self.assertFalse(kimi["partial"])

        # Issue #11: ZERO scores silently zeroed across real directory paths & keys!
        self.assertGreater(ink["intelligence"]["pillars"]["archsibench"]["macro"], 50.0)
        self.assertGreater(ink["intelligence"]["pillars"]["aecv_uc1"]["macro"], 50.0)
        self.assertGreater(ink["intelligence"]["pillars"]["nomic_aec"]["macro"], 40.0)
        self.assertGreater(ink["intelligence"]["pillars"]["nomic_aec"]["schema_valid_reward"], 35.0)
        self.assertGreater(ink["intelligence"]["aec_index_macro"], 50.0)
        self.assertGreater(ink["anti_benchmaxing"]["acc_heldout_img"], 50.0)
        self.assertAlmostEqual(ink["anti_benchmaxing"]["acc_heldout_json"], 100.0, places=6)
        self.assertAlmostEqual(ink["intelligence"]["pillars"]["aecv_uc1"]["mae"], 0.42, places=6)
        self.assertAlmostEqual(ink["intelligence"]["pillars"]["aecv_uc1"]["plan_exact_5of5"], 35.0, places=6)
        # Qwen real scores from aecv_bench/, nomic_aec (`schema_valid_macro_reward`), floorplanqa_fresh
        self.assertAlmostEqual(qwen["intelligence"]["pillars"]["archsibench"]["macro"], 78.0, places=6)
        self.assertAlmostEqual(qwen["intelligence"]["pillars"]["aecv_uc1"]["macro"], 81.0, places=6)
        self.assertAlmostEqual(qwen["intelligence"]["pillars"]["nomic_aec"]["macro"], 69.0, places=6)
        self.assertAlmostEqual(qwen["intelligence"]["pillars"]["nomic_aec"]["schema_valid_reward"], 66.0, places=6)
        self.assertAlmostEqual(qwen["anti_benchmaxing"]["acc_heldout_img"], 65.0, places=6)
        self.assertAlmostEqual(qwen["anti_benchmaxing"]["acc_heldout_json"], 88.0, places=6)
        self.assertAlmostEqual(qwen["anti_benchmaxing"]["modality_gap"], 23.0, places=6)
        # Kimi Q5a unsupported -> transparent 0.0 on Nomic, non-zero on ArchSI & AECV
        self.assertTrue(kimi["tool_calling_unsupported"])
        self.assertEqual(kimi["intelligence"]["pillars"]["nomic_aec"]["macro"], 0.0)
        self.assertAlmostEqual(kimi["intelligence"]["pillars"]["archsibench"]["macro"], 66.0, places=6)
        self.assertAlmostEqual(kimi["intelligence"]["pillars"]["aecv_uc1"]["macro"], 69.0, places=6)

        # Issue #12: Exact real nested perf, probes, counterfactuals & ZERO fabricated defaults!
        # Inkling has real nested layers A/B/C, power, probes, counterfactuals, repeat histogram, tool taxonomy
        self.assertEqual(ink["architecture_type"], ARCH_LOOPED_MOE)
        self.assertAlmostEqual(ink["performance"]["layer_a"]["1_sheet"]["ttft_ms"], 142.0, places=6)
        self.assertAlmostEqual(ink["performance"]["layer_a"]["5_sheet"]["e2e_s"], 18.4, places=6)
        self.assertAlmostEqual(ink["performance"]["layer_a"]["15_sheet"]["decode_tps"], 82.0, places=6)
        self.assertEqual(len(ink["performance"]["concurrency_curve"]), 3)
        self.assertEqual(ink["performance"]["operating_concurrency"], 8)
        self.assertAlmostEqual(ink["performance"]["gpu_sec_per_task"], 2.5, places=6)
        self.assertAlmostEqual(ink["performance"]["sustained_agg_out_tps"], 610.0, places=6)
        self.assertAlmostEqual(ink["performance"]["mean_gpu_power_w"], 244.0, places=6)
        self.assertAlmostEqual(ink["performance"]["e2e_task_sec"], 19.2, places=6)
        self.assertGreater(ink["economics"]["headline_cost_per_100_payg_u50"], 0.0)

        # Inkling probes & counterfactuals
        self.assertAlmostEqual(ink["anti_benchmaxing"]["archsi_public_probe"], 75.0, places=6)
        self.assertAlmostEqual(ink["anti_benchmaxing"]["archsi_perturbed"], 69.0, places=6)
        self.assertAlmostEqual(ink["anti_benchmaxing"]["aecv_public_probe"], 80.0, places=6)
        self.assertAlmostEqual(ink["anti_benchmaxing"]["aecv_perturbed"], 73.0, places=6)
        self.assertAlmostEqual(ink["anti_benchmaxing"]["option_perm_flip_rate"], 10.0, places=6)
        self.assertAlmostEqual(ink["anti_benchmaxing"]["rotation_flip_rate"], 15.0, places=6)
        self.assertAlmostEqual(ink["anti_benchmaxing"]["count_flip_rate"], 8.3, places=6)
        exp_fpr, exp_fpr_lo, exp_fpr_hi = wilson_ci(2, 20)
        self.assertAlmostEqual(ink["anti_benchmaxing"]["fpr_clean"], exp_fpr, places=6)
        self.assertAlmostEqual(ink["anti_benchmaxing"]["fpr_clean_ci_low"], exp_fpr_lo, places=6)
        self.assertAlmostEqual(ink["anti_benchmaxing"]["fpr_clean_ci_high"], exp_fpr_hi, places=6)
        self.assertAlmostEqual(ink["anti_benchmaxing"]["fresh_defect_recall"], 100.0 * 10.0 / 15.0, places=6)
        self.assertEqual(ink["anti_benchmaxing"]["invalid_trials"], 0)
        self.assertIsNotNone(ink["consistency"]["repeat_buckets"])
        self.assertAlmostEqual(sum(ink["consistency"]["repeat_buckets"].values()), 100.0, places=6)
        self.assertAlmostEqual(ink["diagnostics"]["mean_tool_calls_per_task"], 10.0, places=6)
        self.assertGreater(ink["diagnostics"]["stirrup_tools"]["answer_write"], 0.0)

        # Qwen has NO probes, NO counterfactual, NO repeat histogram, NO power, NO budget audit -> MUST be None!
        self.assertIsNone(qwen["anti_benchmaxing"]["delta_inv"])
        self.assertIsNone(qwen["anti_benchmaxing"]["option_perm_flip_rate"])
        self.assertIsNone(qwen["anti_benchmaxing"]["count_flip_rate"])
        self.assertIsNone(qwen["anti_benchmaxing"]["fpr_clean"])
        self.assertIsNone(qwen["anti_benchmaxing"]["fresh_defect_recall"])
        self.assertIsNone(qwen["consistency"]["repeat_buckets"])
        self.assertIsNone(qwen["consistency"]["pass_at_3"])
        self.assertIsNone(qwen["consistency"]["pass_pow_3"])
        self.assertIsNone(qwen["budget_audit"]["studio_budget_score"])
        self.assertIsNone(qwen["performance"]["mean_gpu_power_w"])
        self.assertIsNone(qwen["performance"]["concurrency_curve"][0]["agg_tps_per_kw"])
        # Yet Qwen's real `layers.layer_a/layer_b/layer_c` economics ARE populated!
        self.assertAlmostEqual(qwen["performance"]["gpu_sec_per_task"], 5.5, places=6)
        self.assertAlmostEqual(qwen["performance"]["layer_a"]["1_sheet"]["ttft_ms"], 240.0, places=6)
        self.assertAlmostEqual(
            qwen["economics"]["headline_cost_per_100_payg_u50"],
            compute_cost_per_100_tasks(4.15, 5.5, 0.50),
            places=6,
        )

        # Issue #14: Strict item-level filtering for paired cluster bootstrap CIs!
        self.assertEqual(ink["intelligence"]["ci_method"], "paired_stratified_cluster_bootstrap")
        # 1) Compare against an identical tree with ALL probe rows stripped -> CIs must be BIT-EXACT identical!
        clean_dir = self.scratch / "real_results_no_probes"
        self._populate_real_upstream_results(clean_dir, include_probe_rows=False)
        wh_clean = build_warehouse(clean_dir, PRICING_PATH, bootstrap_resamples=400)
        ink_clean = {m["profile_id"]: m for m in wh_clean["models"]}["inkling-2-mini"]
        self.assertAlmostEqual(
            ink["intelligence"]["pillars"]["archsibench"]["ci_half"],
            ink_clean["intelligence"]["pillars"]["archsibench"]["ci_half"],
            places=12,
        )
        self.assertAlmostEqual(
            ink["intelligence"]["pillars"]["aecv_uc1"]["ci_half"],
            ink_clean["intelligence"]["pillars"]["aecv_uc1"]["ci_half"],
            places=12,
        )
        self.assertAlmostEqual(
            ink["intelligence"]["aec_index_ci_low"],
            ink_clean["intelligence"]["aec_index_ci_low"],
            places=12,
        )
        self.assertAlmostEqual(
            ink["intelligence"]["aec_index_ci_high"],
            ink_clean["intelligence"]["aec_index_ci_high"],
            places=12,
        )

        # 2) FloorplanQA-Fresh modalities NEVER mixed (`structured_json` is all-1.0 => CI == 0.0, `image_only` > 0.0!)
        self.assertAlmostEqual(ink["anti_benchmaxing"]["acc_heldout_json_ci_half"], 0.0, places=12)
        self.assertGreater(ink["anti_benchmaxing"]["acc_heldout_img_ci_half"], 0.0)
        self.assertAlmostEqual(qwen["anti_benchmaxing"]["acc_heldout_json_ci_half"], 0.0, places=12)
        self.assertGreater(qwen["anti_benchmaxing"]["acc_heldout_img_ci_half"], 0.0)

        # 3) Nomic AEC bootstrap strictly uses continuous `native_reward` per (task_id, repeat) row!
        mut_dir = self.scratch / "real_results_mut_nomic"
        self._populate_real_upstream_results(mut_dir, include_probe_rows=False, mutate_nomic_native_rewards=True)
        wh_mut = build_warehouse(mut_dir, PRICING_PATH, bootstrap_resamples=400)
        ink_mut = {m["profile_id"]: m for m in wh_mut["models"]}["inkling-2-mini"]
        self.assertNotAlmostEqual(
            ink["intelligence"]["pillars"]["nomic_aec"]["ci_half"],
            ink_mut["intelligence"]["pillars"]["nomic_aec"]["ci_half"],
            places=3,
        )

        # End-to-end charts & interactive HTML generation (including partial/None fields rendering N/A cleanly!)
        charts_dir = self.scratch / "real_charts"
        written = generate_all_charts(wh, charts_dir)
        self.assertEqual(set(written.keys()), set(CHART_FILENAMES))
        for fname in CHART_FILENAMES:
            svg_text = (charts_dir / fname).read_text(encoding="utf-8")
            root = ET.fromstring(svg_text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertNotIn("NaN", svg_text, f"NaN leak in {fname}")
            self.assertNotIn(">None<", svg_text, f"None leak in {fname}")
        # Verify missing repeat histogram on Qwen renders clean N/A (not fabricated slices!)
        c05_svg = (charts_dir / "05_consistency_pass_pow3.svg").read_text(encoding="utf-8")
        self.assertIn("N/A", c05_svg)
        c04_svg = (charts_dir / "04_anti_benchmaxing_audit.svg").read_text(encoding="utf-8")
        self.assertIn("N/A", c04_svg)

        html_path = self.scratch / "real_index.html"
        html_text = build_html(wh, charts_dir=charts_dir, output_path=html_path)
        self.assertTrue(html_path.is_file())
        self.assertIn("<!DOCTYPE html>", html_text)
        self.assertIn("Failed-Qual-70B", html_text)
        self.assertNotIn("Bare-Deploy-Only", html_text)
        self.assertNotIn("Qual-No-Bench", html_text)
        self.assertIsNone(re.search(r"<(?:script|link)[^>]+https?://", html_text, re.I))

        # Single partial model (only 1 completed benchmark, all other fields None) must reconcile & render N/A cleanly!
        partial_dir = self.scratch / "partial_only_results"
        p_one = partial_dir / "partial-one-bench"
        _write_json(
            p_one / "deployment.json",
            {"profile_id": "partial-one-bench", "model_name": "Partial-One-Bench", "lab": "Meta", "arch_kind": "dense"},
        )
        _write_json(
            p_one / "qualification.json",
            {"profile_id": "partial-one-bench", "core_passed": True, "status": "qualified"},
        )
        _write_json(p_one / "archsibench" / "summary.json", {"macro_acc": 0.72, "macro_ci95": [0.68, 0.76]})
        wh_partial = build_warehouse(partial_dir, PRICING_PATH, bootstrap_resamples=200)
        self.assertEqual(len(wh_partial["models"]), 1)
        pm = wh_partial["models"][0]
        self.assertTrue(pm["partial"])
        self.assertAlmostEqual(pm["intelligence"]["pillars"]["archsibench"]["macro"], 72.0, places=6)
        self.assertIsNone(pm["intelligence"]["aec_index_macro"])
        self.assertIsNone(pm["consistency"]["repeat_buckets"])
        self.assertIsNone(pm["performance"]["gpu_sec_per_task"])
        self.assertEqual(verify_reconciliation(wh_partial, tol=1e-6), [])
        p_charts = self.scratch / "partial_charts"
        generate_all_charts(wh_partial, p_charts)
        for fname in CHART_FILENAMES:
            txt = (p_charts / fname).read_text(encoding="utf-8")
            ET.fromstring(txt)
            self.assertNotIn("NaN", txt, f"NaN leak in partial {fname}")
            self.assertNotIn(">None<", txt, f"None leak in partial {fname}")
        p_html = build_html(wh_partial, charts_dir=p_charts, output_path=self.scratch / "partial_index.html")
        self.assertIn("Partial-One-Bench", p_html)

    def test_infeasible_recipe_metadata_validation(self) -> None:
        import sys
        from unittest import mock

        from viz.warehouse import (
            _build_infeasible_record,
            _load_recipe_metadata_fallback,
        )

        recipes_dir = self.scratch / "recipes"
        recipes_dir.mkdir(parents=True, exist_ok=True)

        # Valid recipe loads cleanly via PyYAML
        valid_yaml = (
            "profile_id: demo-moe\n"
            "arch_kind: sparse_moe\n"
            "total_params_b: 29.7\n"
            "loaded_vram_gib: 55.27\n"
            "precision: BF16\n"
        )
        (recipes_dir / "demo-moe.yaml").write_text(valid_yaml, encoding="utf-8")
        loaded = _load_recipe_metadata_fallback("demo-moe", recipes_dir=recipes_dir)
        self.assertAlmostEqual(loaded["total_params_b"], 29.7)
        self.assertEqual(loaded["arch_kind"], "sparse_moe")
        self.assertEqual(loaded["precision"], "BF16")

        # Missing PyYAML raises RuntimeError explicitly (never silently produces 0B!)
        with mock.patch.dict(sys.modules, {"yaml": None}):
            with self.assertRaises(RuntimeError):
                _load_recipe_metadata_fallback("demo-moe", recipes_dir=recipes_dir)

        # Missing recipe raises RuntimeError (never returns {})
        with self.assertRaises(RuntimeError):
            _load_recipe_metadata_fallback("does-not-exist", recipes_dir=recipes_dir)

        # Malformed YAML (standalone and alongside valid metadata) raises RuntimeError
        bad_yaml_cases = {
            "bad-yaml": "profile_id: [unclosed\n",
            "bad-yaml-with-valid-meta": (
                "arch_kind: dense\n"
                "total_params_b: 14.0\n"
                "precision: BF16\n"
                "broken_field: [unclosed\n"
            ),
            "bad-collection": "arch_kind: dense\ntotal_params_b: 14.0\nprecision: BF16\nextra: [x] trailing [y]\n",
        }
        for name, body in bad_yaml_cases.items():
            (recipes_dir / f"{name}.yaml").write_text(body, encoding="utf-8")
            with self.assertRaises(RuntimeError, msg=f"Expected RuntimeError for {name}"):
                _load_recipe_metadata_fallback(name, recipes_dir=recipes_dir)

        # NaN, inf, <= 0, bool total_params_b, and invalid arch_kind/precision/VRAM lists all raise RuntimeError
        bad_cases = {
            "nan-params": "arch_kind: dense\ntotal_params_b: .nan\nprecision: BF16\n",
            "inf-params": "arch_kind: dense\ntotal_params_b: .inf\nprecision: BF16\n",
            "zero-params": "arch_kind: dense\ntotal_params_b: 0\nprecision: BF16\n",
            "bool-params": "arch_kind: dense\ntotal_params_b: true\nprecision: BF16\n",
            "bad-arch": "arch_kind: [dense]\ntotal_params_b: 14.0\nprecision: BF16\n",
            "bad-prec": "arch_kind: dense\ntotal_params_b: 14.0\nprecision: 16\n",
            "nan-vram": "arch_kind: dense\ntotal_params_b: 14.0\nprecision: BF16\nloaded_vram_gib: .nan\n",
            "null-vram": "arch_kind: dense\ntotal_params_b: 14.0\nprecision: BF16\nloaded_vram_gib: null\n",
            "overflow-params": f"arch_kind: dense\ntotal_params_b: {'9' * 400}\nprecision: BF16\n",
            "list-vram": "arch_kind: dense\ntotal_params_b: 14.0\nprecision: BF16\nloaded_vram_gib: [55.0]\n",
            "block-list-vram": "arch_kind: dense\ntotal_params_b: 14.0\nprecision: BF16\nloaded_vram_gib:\n  - 55.0\n",
        }
        for name, body in bad_cases.items():
            (recipes_dir / f"{name}.yaml").write_text(body, encoding="utf-8")
            with self.assertRaises(RuntimeError, msg=f"Expected RuntimeError for {name}"):
                _load_recipe_metadata_fallback(name, recipes_dir=recipes_dir)

        # Invalid explicit overrides in raw infeasible.json must raise RuntimeError (never masked by recipe!)
        huge_int = 1 << 20000
        bad_overrides = [
            {"profile_id": "deepseek-vl2", "total_params_b": float("nan")},
            {"profile_id": "deepseek-vl2", "total_params_b": huge_int},
            {"profile_id": "deepseek-vl2", "loaded_vram_gib": float("nan")},
            {"profile_id": "deepseek-vl2", "loaded_vram_gib": huge_int},
            {"profile_id": "deepseek-vl2", "loaded_vram_gib": None},
            {"profile_id": "deepseek-vl2", "quantization": []},
            {"profile_id": "deepseek-vl2", "arch_kind": ""},
        ]
        for override in bad_overrides:
            with self.assertRaises(RuntimeError):
                _build_infeasible_record(override, fallback_profile_id="deepseek-vl2")

    def test_article_charts_generation_and_embedded_logos(self) -> None:
        from viz.article_charts import (
            ARTICLE_CHART_FILENAMES,
            LAB_LOGO_SLUG,
            LOGOS_DIR,
            generate_all_article_charts,
        )

        # Every active lab logo asset must exist cleanly in viz/logos/
        for lab, slug in LAB_LOGO_SLUG.items():
            logo_file = LOGOS_DIR / f"{slug}.png"
            self.assertTrue(logo_file.is_file(), f"Missing logo asset for {lab}: {logo_file}")
            self.assertGreater(logo_file.stat().st_size, 200)

        wh_path = REPO_ROOT / "results" / "warehouse.json"
        if not wh_path.is_file():
            self.skipTest("Canonical results/warehouse.json not present")
        wh = json.loads(wh_path.read_text(encoding="utf-8"))

        out_dir = self.scratch / "article_charts"
        written = generate_all_article_charts(wh, out_dir)
        self.assertEqual(set(written.keys()), set(ARTICLE_CHART_FILENAMES))

        for fname in ARTICLE_CHART_FILENAMES:
            svg_text = (out_dir / fname).read_text(encoding="utf-8")
            root = ET.fromstring(svg_text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertNotIn("NaN", svg_text, f"NaN leak in {fname}")
            self.assertNotIn(">None<", svg_text, f"None leak in {fname}")
            if fname != "02_score_vs_cost.svg":
                self.assertIn("data:image/png;base64,", svg_text, f"Expected embedded company logos in {fname}")

    def test_github_pages_site_builder_article_homepage_and_links(self) -> None:
        from viz.build_pages import build_pages_site

        out_dir = self.scratch / "site"
        written = build_pages_site(repo_root=REPO_ROOT, out_dir=out_dir)
        self.assertEqual(
            set(written.keys()),
            {"index.html", "explorer.html", "technical-report.html", "methodology.html"},
        )
        self.assertTrue((out_dir / ".nojekyll").is_file())

        # Root homepage MUST render ARTICLE.md (NOT interactive explorer!)
        home_html = (out_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn("article_charts/01_overall_score.png", home_html)
        self.assertIn("href=\"explorer.html\"", home_html)
        self.assertIn("href=\"technical-report.html\"", home_html)
        self.assertIn("href=\"methodology.html\"", home_html)
        self.assertNotIn("live-pareto-svg", home_html)

        # Interactive explorer lives at explorer.html AND report/index.html
        exp_html = (out_dir / "explorer.html").read_text(encoding="utf-8")
        self.assertIn("live-pareto-svg", exp_html)
        self.assertIn("AEC Open Bench", exp_html)
        self.assertTrue((out_dir / "report" / "index.html").is_file())
        self.assertTrue((out_dir / "og-preview.png").is_file())

        # Every built page includes Open Graph & Twitter Card metadata with absolute og-preview.png
        for page_name in ("index.html", "explorer.html", "technical-report.html", "methodology.html"):
            page_txt = (out_dir / page_name).read_text(encoding="utf-8")
            self.assertIn('property="og:image" content="https://johnsonshi.com/aec-open-bench/og-preview.png"', page_txt)
            self.assertIn('name="twitter:card" content="summary_large_image"', page_txt)

        # Technical report & methodology render cleanly with zero broken local assets
        for page_name in ("index.html", "technical-report.html", "methodology.html"):
            page_txt = (out_dir / page_name).read_text(encoding="utf-8")
            for src in re.findall(r'<img[^>]+src="([^"]+)"', page_txt):
                if src.startswith(("http://", "https://", "data:")):
                    continue
                self.assertTrue(
                    (out_dir / src).is_file(),
                    f"Broken image src {src!r} in {page_name}",
                )
            for href in re.findall(r'<a[^>]+href="([^"]+)"', page_txt):
                if href.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                clean = href.split("#", 1)[0]
                if clean in ("", "./"):
                    continue
                self.assertTrue(
                    (out_dir / clean).exists(),
                    f"Broken internal link {href!r} in {page_name}",
                )


if __name__ == "__main__":
    unittest.main()
