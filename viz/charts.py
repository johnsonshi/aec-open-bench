"""All 11 publication-grade Artificial Analysis-style standalone SVG charts.

Pure Python stdlib + viz.theme (zero Matplotlib). Every chart renders deterministically
from `results/warehouse.json` and adapts gracefully from 2-model pilots to 14+ models
while disclosing infeasible models in muted hatch styling.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

from viz.theme import (
    ARCH_DENSE,
    ARCH_LOOPED_MOE,
    ARCH_QUANTIZED_100B_MOE,
    ARCH_SPARSE_MOE,
    COLORS,
    CONSISTENCY_COLORS,
    PILLAR_COLORS,
    TIER_COLORS,
    TOKEN_COLORS,
    TOOL_COLORS,
    TOOL_LABELS,
    LabelSpec,
    LinearScale,
    LogScale,
    PlacedLabel,
    SVGCanvas,
    compute_pareto_frontier,
    estimate_text_width,
    get_lab_color,
    heatmap_color,
    infer_architecture_type,
    nice_linear_ticks,
    nice_log_ticks,
    resolve_label_collisions,
    svg_marker,
    xml_escape,
)
from viz.warehouse import DEFAULT_ARCHSI_DIMENSIONS, DEFAULT_STIRRUP_TOOLS, compute_cost_per_100_tasks

CHART_FILENAMES = (
    "01_hero_pareto_cost.svg",
    "02_hero_pareto_speed.svg",
    "03_leaderboard_pillars.svg",
    "04_anti_benchmaxing_audit.svg",
    "05_consistency_pass_pow3.svg",
    "06_budget_overrun_inversion.svg",
    "07_latency_speed_dashboard.svg",
    "08_concurrency_power_pareto.svg",
    "09_compute_proxy_tokens.svg",
    "10_cost_utilization_curves.svg",
    "11_diagnostic_panels.svg",
)


# ---------------------------------------------------------------------------
# Formatting & Shared Layout Helpers
# ---------------------------------------------------------------------------

def _fmt_dollars(val: float) -> str:
    if val >= 100.0:
        return f"${val:,.0f}"
    if val >= 10.0:
        return f"${val:.1f}"
    if val >= 1.0:
        return f"${val:.2f}"
    return f"${val:.2f}"


def _fmt_seconds(val: float) -> str:
    if val >= 100.0:
        return f"{val:.0f}s"
    if val >= 10.0:
        return f"{val:.0f}s" if abs(val - round(val)) < 0.05 else f"{val:.1f}s"
    return f"{val:.1f}s"


def _fmt_compact_num(val: float) -> str:
    av = abs(val)
    if av >= 1_000_000.0:
        return f"{val / 1_000_000.0:.1f}M"
    if av >= 1_000.0:
        return f"{val / 1_000.0:.1f}K" if av < 100_000 else f"{val / 1_000.0:.0f}K"
    if av >= 10.0:
        return f"{val:.0f}"
    return f"{val:.1f}"


def _short_label(m: dict[str, Any], max_chars: int = 24) -> str:
    name = str(m.get("short_name") or m.get("display_name") or m.get("profile_id") or "")
    if len(name) <= max_chars:
        return name
    return name[: max_chars - 1].rstrip() + "…"


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _get_infeasible(warehouse: dict[str, Any]) -> list[dict[str, Any]]:
    if "infeasible" in warehouse and isinstance(warehouse["infeasible"], list):
        return warehouse["infeasible"]
    if "infeasible_models" in warehouse and isinstance(warehouse["infeasible_models"], list):
        return warehouse["infeasible_models"]
    return []


def _desc_key(val: Any) -> tuple[int, float]:
    """Sort descending placing None / non-finite last."""
    if _is_num(val):
        return (0, -float(val))
    return (1, 0.0)


def _draw_placed_labels(canvas: SVGCanvas, placed: list[PlacedLabel]) -> None:
    """Render collision-resolved inline scatter labels + optional leader hairlines."""
    for pl in placed:
        sp = pl.spec
        if pl.leader_line:
            canvas.add(
                f'<line x1="{sp.anchor_x:.2f}" y1="{sp.anchor_y:.2f}" '
                f'x2="{pl.leader_target_x:.2f}" y2="{pl.leader_target_y:.2f}" '
                f'stroke="{COLORS["ink_subtle"]}" stroke-width="0.9" stroke-dasharray="2,2"/>'
            )
        # Subtle semi-transparent white pill halo behind label text so gridlines never cut through words
        canvas.add(
            f'<rect x="{pl.x:.2f}" y="{pl.y:.2f}" width="{pl.width:.2f}" height="{pl.height:.2f}" '
            f'rx="3.5" fill="#FFFFFF" fill-opacity="0.88" stroke="none"/>'
        )
        weight = "700" if sp.bold else "600"
        tx = pl.x + 4.0
        ty1 = pl.y + sp.font_size + 1.0
        canvas.add(
            f'<text x="{tx:.2f}" y="{ty1:.2f}" class="sans" font-size="{sp.font_size:.1f}" '
            f'font-weight="{weight}" fill="{sp.color}">{xml_escape(sp.text)}</text>'
        )
        if sp.subtext:
            ty2 = ty1 + sp.sub_font_size + 2.5
            canvas.add(
                f'<text x="{tx:.2f}" y="{ty2:.2f}" class="mono" font-size="{sp.sub_font_size:.1f}" '
                f'fill="{COLORS["ink_muted"]}">{xml_escape(sp.subtext)}</text>'
            )


def _draw_infeasible_banner(canvas: SVGCanvas, infeasible: list[dict[str, Any]], y: float) -> None:
    if not infeasible:
        return
    names = ", ".join(
        f"{m.get('display_name', m.get('profile_id', ''))} ({m.get('failed_gate', 'OOM')})"
        for m in infeasible[:4]
    )
    if len(infeasible) > 4:
        names += f", +{len(infeasible) - 4} more"
    text = f"Infeasible on 1× A100 80GB vLLM: {names}"
    canvas.add(
        f'<g>'
        f'<rect x="32" y="{y:.2f}" width="14" height="10" rx="2" fill="url(#hatch-infeasible)" '
        f'stroke="{COLORS["infeasible_stroke"]}" stroke-width="1" stroke-dasharray="2,1"/>'
        f'<text x="52" y="{y + 8.5:.2f}" class="sans" font-size="10.5" fill="{COLORS["ink_muted"]}">'
        f'{xml_escape(text)}</text>'
        f'</g>'
    )


def _draw_empty_state(canvas: SVGCanvas, px: float, py: float, pw: float, ph: float, message: str) -> None:
    canvas.add_plot_surface(px, py, pw, ph)
    canvas.add(
        f'<text x="{px + pw * 0.5:.2f}" y="{py + ph * 0.5:.2f}" text-anchor="middle" '
        f'class="sans" font-size="13" fill="{COLORS["ink_muted"]}">{xml_escape(message)}</text>'
    )


def _draw_pareto_polyline(canvas: SVGCanvas, pts_xy: list[tuple[float, float]]) -> None:
    if len(pts_xy) < 2:
        return
    coord_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts_xy)
    canvas.add(
        f'<polyline points="{coord_str}" fill="none" stroke="{COLORS["pareto_line"]}" '
        f'stroke-width="2.0" stroke-dasharray="6,4" stroke-linecap="round" stroke-linejoin="round" opacity="0.88"/>'
    )


def _draw_right_margin_labels(
    canvas: SVGCanvas,
    items: list[tuple[float, float, str, str]],
    y_min: float,
    y_max: float,
    min_gap: float = 13.0,
    font_size: float = 9.0,
) -> None:
    """Place right-edge curve labels with guaranteed zero vertical overlap (top-down + bottom-up)."""
    if not items:
        return
    ordered = sorted(items, key=lambda t: t[0])
    n = len(ordered)
    eff_gap = min(min_gap, max(8.5, (y_max - y_min) / max(n, 1)))
    ys = [max(y_min, min(y_max, t[0])) for t in ordered]

    # Top-down pass
    for i in range(1, n):
        if ys[i] < ys[i - 1] + eff_gap:
            ys[i] = ys[i - 1] + eff_gap
    # Bottom-up pass if pushed past y_max
    if ys[-1] > y_max:
        ys[-1] = y_max
        for i in range(n - 2, -1, -1):
            if ys[i] > ys[i + 1] - eff_gap:
                ys[i] = ys[i + 1] - eff_gap
    # Final safety clamp
    for i in range(n):
        ys[i] = max(y_min, min(y_max, ys[i]))

    for (raw_y, x_end, txt, col), py_lbl in zip(ordered, ys):
        if abs(py_lbl - raw_y) > 3.5:
            canvas.add(
                f'<line x1="{x_end + 2.0:.2f}" y1="{raw_y:.2f}" '
                f'x2="{x_end + 8.0:.2f}" y2="{py_lbl:.2f}" '
                f'stroke="{col}" stroke-width="0.9" opacity="0.6"/>'
            )
        canvas.add(
            f'<text x="{x_end + 10.0:.2f}" y="{py_lbl + 3.0:.2f}" class="mono" font-size="{font_size:.1f}" '
            f'font-weight="600" fill="{col}">{xml_escape(txt)}</text>'
        )


# ---------------------------------------------------------------------------
# Chart 01: Hero Pareto — AEC Index vs. Cost per 100 Tasks (Log-X)
# ---------------------------------------------------------------------------

def chart_01_hero_pareto_cost(warehouse: dict[str, Any]) -> str:
    w, h = 1200, 690
    models = warehouse.get("models", [])
    infeasible = _get_infeasible(warehouse)
    rates = warehouse.get("pricing", {}).get("rates_per_hour", {})
    payg_r = rates.get("payg", 4.15)
    ri3_r = rates.get("ri_3yr", 1.54)

    canvas = SVGCanvas(
        width=w,
        height=h,
        title="AEC Open Intelligence Index vs. Self-Hosted Cost per 100 Tasks",
        subtitle=(
            f"Macro-balanced index (0–100, k=3 repeats) vs. $/100 tasks on 1× A100 80GB · "
            f"PAYG ${payg_r:.2f}/hr @ 50% util (whisker to 3-Yr RI ${ri3_r:.2f}/hr) · Up-left is better"
        ),
        direction_badge="↖ Up-left is better",
    )

    px, py, pw, ph = 86.0, 134.0, 1076.0, 444.0
    canvas.add_arch_legend(32.0, 92.0, include_pareto=True, include_ri_whisker=True)
    canvas.add_lab_legend([m["lab"] for m in models], 32.0, 114.0, max_width=w - 64.0)

    valid = [
        m for m in models
        if _is_num(m.get("economics", {}).get("headline_cost_per_100_payg_u50"))
        and float(m["economics"]["headline_cost_per_100_payg_u50"]) > 0.0
        and _is_num(m.get("intelligence", {}).get("aec_index_macro"))
    ]
    if not valid:
        _draw_empty_state(canvas, px, py, pw, ph, "N/A — no cost-reconciled models available yet.")
        _draw_infeasible_banner(canvas, infeasible, h - 58.0)
        return canvas.render()

    canvas.add_plot_surface(px, py, pw, ph)

    # Axis domains
    all_costs: list[float] = []
    all_scores: list[float] = []
    for m in valid:
        c_payg = float(m["economics"]["headline_cost_per_100_payg_u50"])
        c_ri3 = m["economics"].get("headline_cost_per_100_ri3yr_u50")
        all_costs.append(c_payg)
        if _is_num(c_ri3) and float(c_ri3) > 0.0:
            all_costs.append(float(c_ri3))
        all_scores.append(float(m["intelligence"]["aec_index_macro"]))

    x_lo, x_hi, x_majors, x_minors = nice_log_ticks(min(all_costs) * 0.85, max(all_costs) * 1.15)
    y_min_raw = max(0.0, min(all_scores) - 8.0)
    y_max_raw = min(100.0, max(all_scores) + 7.0)
    y_lo, y_hi, y_ticks = nice_linear_ticks(y_min_raw, y_max_raw, target_count=5)
    y_lo = max(0.0, y_lo)
    y_hi = min(100.0, max(y_hi, y_lo + 10.0))

    sx = LogScale(x_lo, x_hi, px, px + pw)
    sy = LinearScale(y_lo, y_hi, py + ph, py)

    # Gridlines & ticks
    for mv in x_minors:
        canvas.add_gridline_v(sx(mv), py, py + ph, major=False)
    for xv in x_majors:
        gx = sx(xv)
        canvas.add_gridline_v(gx, py, py + ph, major=True)
        canvas.add(
            f'<text x="{gx:.2f}" y="{py + ph + 20.0:.2f}" text-anchor="middle" class="tick">'
            f'{xml_escape(_fmt_dollars(xv))}</text>'
        )
    for yv in y_ticks:
        if yv < y_lo - 1e-6 or yv > y_hi + 1e-6:
            continue
        gy = sy(yv)
        canvas.add_gridline_h(px, px + pw, gy, major=True)
        canvas.add(
            f'<text x="{px - 10.0:.2f}" y="{gy + 3.5:.2f}" text-anchor="end" class="tick">{yv:.0f}</text>'
        )

    canvas.add_axes_l_spines(px, py, pw, ph)
    canvas.add(
        f'<text x="{px + pw * 0.5:.2f}" y="{py + ph + 44.0:.2f}" text-anchor="middle" class="axis-title">'
        f'Self-Hosted Cost per 100 Completed AEC Tasks (USD, log scale · 50% GPU utilization)</text>'
    )
    canvas.add(
        f'<text transform="translate(26,{py + ph * 0.5:.2f}) rotate(-90)" text-anchor="middle" class="axis-title">'
        f'AEC Open Intelligence Index (0–100)</text>'
    )

    # Most attractive quadrant pill
    pill_box = canvas.add_pill(
        px + 14.0,
        py + 12.0,
        "↖ Most attractive quadrant",
        bg=COLORS["pareto_pill_bg"],
        border=COLORS["pareto_pill_border"],
        ink=COLORS["pareto_pill_ink"],
        font_size=10.5,
    )

    # Pareto frontier on PAYG @ 50% cost
    pareto_models = compute_pareto_frontier(
        valid,
        minimize_x=True,
        maximize_y=True,
        x_key=lambda m: m["economics"]["headline_cost_per_100_payg_u50"],
        y_key=lambda m: m["intelligence"]["aec_index_macro"],
    )
    pareto_ids = {m["profile_id"] for m in pareto_models}
    pareto_xy = [
        (sx(m["economics"]["headline_cost_per_100_payg_u50"]), sy(m["intelligence"]["aec_index_macro"]))
        for m in pareto_models
    ]
    _draw_pareto_polyline(canvas, pareto_xy)

    # Horizontal 3-Yr RI commitment whiskers (drawn beneath markers)
    for m in valid:
        c_payg = float(m["economics"]["headline_cost_per_100_payg_u50"])
        c_ri3 = m["economics"].get("headline_cost_per_100_ri3yr_u50")
        cy = sy(float(m["intelligence"]["aec_index_macro"]))
        x_payg = sx(c_payg)
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        if _is_num(c_ri3) and float(c_ri3) > 0.0:
            x_ri3 = sx(float(c_ri3))
            if x_payg - x_ri3 > 2.0:
                canvas.add(
                    f'<g opacity="0.62">'
                    f'<line x1="{x_ri3:.2f}" y1="{cy:.2f}" x2="{x_payg:.2f}" y2="{cy:.2f}" '
                    f'stroke="{col}" stroke-width="1.8"/>'
                    f'<line x1="{x_ri3:.2f}" y1="{cy - 4.0:.2f}" x2="{x_ri3:.2f}" y2="{cy + 4.0:.2f}" '
                    f'stroke="{col}" stroke-width="1.8"/>'
                    f'</g>'
                )

    # Markers + collision-avoided inline labels
    label_specs: list[LabelSpec] = []
    for m in valid:
        c_payg = m["economics"]["headline_cost_per_100_payg_u50"]
        score = m["intelligence"]["aec_index_macro"]
        cx, cy = sx(c_payg), sy(score)
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)
        is_pareto = m["profile_id"] in pareto_ids
        if is_pareto:
            canvas.add(
                f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="11.0" fill="{COLORS["pareto_line"]}" fill-opacity="0.11"/>'
            )
        canvas.add(
            svg_marker(
                cx,
                cy,
                arch,
                col,
                size=7.0 if is_pareto else 6.2,
                title=f"{m['display_name']} | Index {score:.1f} | PAYG {_fmt_dollars(c_payg)}/100 tasks",
            )
        )
        label_specs.append(
            LabelSpec(
                id=m["profile_id"],
                anchor_x=cx,
                anchor_y=cy,
                text=_short_label(m, 23),
                subtext=f"{score:.1f} · {_fmt_dollars(c_payg)}",
                font_size=11.0,
                sub_font_size=9.5,
                priority=(100.0 if is_pareto else 0.0) + score,
                marker_radius=9.5 if is_pareto else 8.0,
                color=COLORS["ink_primary"] if is_pareto else COLORS["ink_secondary"],
                bold=is_pareto,
            )
        )

    placed = resolve_label_collisions(
        label_specs,
        bounds=(px + 4.0, py + 4.0, px + pw - 4.0, py + ph - 4.0),
        padding=4.5,
        extra_obstacles=[pill_box],
    )
    _draw_placed_labels(canvas, placed)
    _draw_infeasible_banner(canvas, infeasible, h - 58.0)

    return canvas.render()


# ---------------------------------------------------------------------------
# Chart 02: Hero Pareto — AEC Index vs. End-to-End Time per Task (Log-X)
# ---------------------------------------------------------------------------

def chart_02_hero_pareto_speed(warehouse: dict[str, Any]) -> str:
    w, h = 1200, 690
    models = warehouse.get("models", [])
    infeasible = _get_infeasible(warehouse)

    canvas = SVGCanvas(
        width=w,
        height=h,
        title="AEC Open Intelligence Index vs. Agent Replay End-to-End Time",
        subtitle=(
            "Macro-balanced index (0–100, k=3 repeats) vs. Layer C c=1 multi-turn AEC trajectory replay E2E time "
            "(seconds, log scale) · ≤ 60s fast-replay reference · Up-left is better"
        ),
        direction_badge="↖ Faster & smarter",
    )

    px, py, pw, ph = 86.0, 134.0, 1076.0, 444.0
    canvas.add_arch_legend(32.0, 92.0, include_pareto=True, include_ri_whisker=False)
    canvas.add_lab_legend([m["lab"] for m in models], 32.0, 114.0, max_width=w - 64.0)

    valid = [
        m for m in models
        if _is_num(m.get("performance", {}).get("e2e_task_sec"))
        and float(m["performance"]["e2e_task_sec"]) > 0.0
        and _is_num(m.get("intelligence", {}).get("aec_index_macro"))
    ]
    if not valid:
        _draw_empty_state(canvas, px, py, pw, ph, "N/A — no latency-measured models available yet.")
        _draw_infeasible_banner(canvas, infeasible, h - 58.0)
        return canvas.render()

    canvas.add_plot_surface(px, py, pw, ph)

    times = [m["performance"]["e2e_task_sec"] for m in valid]
    scores = [m["intelligence"]["aec_index_macro"] for m in valid]

    # Ensure 60s studio interactive threshold is cleanly visible
    x_lo, x_hi, x_majors, x_minors = nice_log_ticks(min(min(times) * 0.8, 45.0), max(max(times) * 1.18, 72.0))
    y_lo, y_hi, y_ticks = nice_linear_ticks(max(0.0, min(scores) - 8.0), min(100.0, max(scores) + 7.0), target_count=5)
    y_lo = max(0.0, y_lo)
    y_hi = min(100.0, max(y_hi, y_lo + 10.0))

    sx = LogScale(x_lo, x_hi, px, px + pw)
    sy = LinearScale(y_lo, y_hi, py + ph, py)

    # Interactive studio threshold band (<= 60s)
    obstacles: list[tuple[float, float, float, float]] = []
    if x_lo < 60.0 < x_hi:
        x60 = sx(60.0)
        canvas.add(
            f'<rect x="{px:.2f}" y="{py:.2f}" width="{max(0.0, x60 - px):.2f}" height="{ph:.2f}" '
            f'fill="{COLORS["positive_bg"]}" opacity="0.45"/>'
        )
        canvas.add(
            f'<line x1="{x60:.2f}" y1="{py:.2f}" x2="{x60:.2f}" y2="{py + ph:.2f}" '
            f'stroke="{COLORS["positive"]}" stroke-width="1.5" stroke-dasharray="5,4"/>'
        )
        obs = canvas.add_pill(
            x60 - 6.0,
            py + 12.0,
            "≤ 60s Fast Agent Replay",
            bg=COLORS["positive_bg"],
            border=COLORS["positive_border"],
            ink=COLORS["positive"],
            font_size=10.0,
            anchor="end",
        )
        obstacles.append(obs)

    if x_lo < 300.0 < x_hi:
        x300 = sx(300.0)
        canvas.add(
            f'<line x1="{x300:.2f}" y1="{py:.2f}" x2="{x300:.2f}" y2="{py + ph:.2f}" '
            f'stroke="{COLORS["warning"]}" stroke-width="1.4" stroke-dasharray="4,4"/>'
        )
        obs2 = canvas.add_pill(
            x300 - 6.0,
            py + 12.0,
            "5m Agentic Cap",
            bg=COLORS["warning_bg"],
            border=COLORS["warning_border"],
            ink=COLORS["warning"],
            font_size=10.0,
            anchor="end",
        )
        obstacles.append(obs2)

    # Gridlines & ticks
    for mv in x_minors:
        canvas.add_gridline_v(sx(mv), py, py + ph, major=False)
    for xv in x_majors:
        gx = sx(xv)
        canvas.add_gridline_v(gx, py, py + ph, major=True)
        canvas.add(
            f'<text x="{gx:.2f}" y="{py + ph + 20.0:.2f}" text-anchor="middle" class="tick">'
            f'{xml_escape(_fmt_seconds(xv))}</text>'
        )
    for yv in y_ticks:
        if yv < y_lo - 1e-6 or yv > y_hi + 1e-6:
            continue
        gy = sy(yv)
        canvas.add_gridline_h(px, px + pw, gy, major=True)
        canvas.add(
            f'<text x="{px - 10.0:.2f}" y="{gy + 3.5:.2f}" text-anchor="end" class="tick">{yv:.0f}</text>'
        )

    canvas.add_axes_l_spines(px, py, pw, ph)
    canvas.add(
        f'<text x="{px + pw * 0.5:.2f}" y="{py + ph + 44.0:.2f}" text-anchor="middle" class="axis-title">'
        f'Single-Agent Replay Time per Task (c=1, seconds, log scale)</text>'
    )
    canvas.add(
        f'<text transform="translate(26,{py + ph * 0.5:.2f}) rotate(-90)" text-anchor="middle" class="axis-title">'
        f'AEC Open Intelligence Index (0–100)</text>'
    )

    pill_box = canvas.add_pill(
        px + 14.0,
        py + 12.0,
        "↖ Most attractive quadrant",
        bg=COLORS["pareto_pill_bg"],
        border=COLORS["pareto_pill_border"],
        ink=COLORS["pareto_pill_ink"],
        font_size=10.5,
    )
    obstacles.append(pill_box)

    pareto_models = compute_pareto_frontier(
        valid,
        minimize_x=True,
        maximize_y=True,
        x_key=lambda m: m["performance"]["e2e_task_sec"],
        y_key=lambda m: m["intelligence"]["aec_index_macro"],
    )
    pareto_ids = {m["profile_id"] for m in pareto_models}
    _draw_pareto_polyline(
        canvas,
        [(sx(m["performance"]["e2e_task_sec"]), sy(m["intelligence"]["aec_index_macro"])) for m in pareto_models],
    )

    label_specs: list[LabelSpec] = []
    for m in valid:
        t_sec = m["performance"]["e2e_task_sec"]
        score = m["intelligence"]["aec_index_macro"]
        cx, cy = sx(t_sec), sy(score)
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)
        is_pareto = m["profile_id"] in pareto_ids
        if is_pareto:
            canvas.add(
                f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="11.0" fill="{COLORS["pareto_line"]}" fill-opacity="0.11"/>'
            )
        canvas.add(
            svg_marker(
                cx,
                cy,
                arch,
                col,
                size=7.0 if is_pareto else 6.2,
                title=f"{m['display_name']} | Index {score:.1f} | {_fmt_seconds(t_sec)}/task",
            )
        )
        label_specs.append(
            LabelSpec(
                id=m["profile_id"],
                anchor_x=cx,
                anchor_y=cy,
                text=_short_label(m, 23),
                subtext=f"{score:.1f} · {_fmt_seconds(t_sec)}",
                font_size=11.0,
                sub_font_size=9.5,
                priority=(100.0 if is_pareto else 0.0) + score,
                marker_radius=9.5 if is_pareto else 8.0,
                color=COLORS["ink_primary"] if is_pareto else COLORS["ink_secondary"],
                bold=is_pareto,
            )
        )

    placed = resolve_label_collisions(
        label_specs,
        bounds=(px + 4.0, py + 4.0, px + pw - 4.0, py + ph - 4.0),
        padding=4.5,
        extra_obstacles=obstacles,
    )
    _draw_placed_labels(canvas, placed)
    _draw_infeasible_banner(canvas, infeasible, h - 58.0)

    return canvas.render()


# ---------------------------------------------------------------------------
# Chart 03: Overall AEC Index & Per-Pillar Grouped Leaderboard
# ---------------------------------------------------------------------------

def chart_03_leaderboard_pillars(warehouse: dict[str, Any]) -> str:
    models = sorted(
        warehouse.get("models", []),
        key=lambda m: (*_desc_key(m["intelligence"].get("aec_index_macro")), m["profile_id"]),
    )
    infeasible = _get_infeasible(warehouse)

    row_h = 46.0
    inf_row_h = 34.0
    top_y = 148.0
    inf_header_h = 42.0 if infeasible else 0.0
    content_h = max(1, len(models)) * row_h + inf_header_h + len(infeasible) * inf_row_h
    w = 1200
    h = int(max(520.0, top_y + content_h + 76.0))

    canvas = SVGCanvas(
        width=w,
        height=h,
        title="AEC Open Intelligence Index & Per-Pillar Leaderboard",
        subtitle=(
            "Equal-weighted composite of ArchSIBench · AECV-Bench UC1 · Nomic AEC-Bench (k=3 repeats) · "
            "95% CIs shown; diamond = Pop-Weighted · Higher is better"
        ),
        direction_badge="Higher is better →",
    )

    # Legend strip
    canvas.add_arch_legend(32.0, 92.0, include_pareto=False, include_ri_whisker=False)
    lx = 565.0
    # CI whisker legend + Pop-weighted diamond legend
    canvas.add(
        f'<line x1="{lx:.2f}" y1="88.5" x2="{lx + 20.0:.2f}" y2="88.5" stroke="{COLORS["ink_primary"]}" stroke-width="1.6"/>'
        f'<line x1="{lx:.2f}" y1="85.0" x2="{lx:.2f}" y2="92.0" stroke="{COLORS["ink_primary"]}" stroke-width="1.6"/>'
        f'<line x1="{lx + 20.0:.2f}" y1="85.0" x2="{lx + 20.0:.2f}" y2="92.0" stroke="{COLORS["ink_primary"]}" stroke-width="1.6"/>'
        f'<text x="{lx + 27.0:.2f}" y="92.0" class="sans" font-size="10.5" fill="{COLORS["ink_secondary"]}">95% CI</text>'
    )
    lx2 = lx + 82.0
    canvas.add(
        f'<polygon points="{lx2 + 5:.2f},84.0 {lx2 + 10:.2f},88.5 {lx2 + 5:.2f},93.0 {lx2:.2f},88.5" '
        f'fill="#FFFFFF" stroke="{COLORS["ink_primary"]}" stroke-width="1.6"/>'
        f'<text x="{lx2 + 16.0:.2f}" y="92.0" class="sans" font-size="10.5" fill="{COLORS["ink_secondary"]}">'
        f'Pop-Weighted</text>'
    )

    # Column geometry
    comp_x, comp_w = 344.0, 290.0
    p1_x, p_w = 720.0, 128.0
    p2_x = 876.0
    p3_x = 1032.0

    # Column headers
    hdr_y = 128.0
    canvas.add(
        f'<text x="32" y="{hdr_y:.2f}" class="axis-title">MODEL &amp; BUILD</text>'
        f'<text x="{comp_x:.2f}" y="{hdr_y:.2f}" class="axis-title">AEC OPEN INDEX (0–100)</text>'
        f'<text x="{p1_x:.2f}" y="{hdr_y:.2f}" class="axis-title" fill="{PILLAR_COLORS["archsibench"]}">ARCHSIBENCH</text>'
        f'<text x="{p2_x:.2f}" y="{hdr_y:.2f}" class="axis-title" fill="{PILLAR_COLORS["aecv_uc1"]}">AECV UC1</text>'
        f'<text x="{p3_x:.2f}" y="{hdr_y:.2f}" class="axis-title" fill="{PILLAR_COLORS["nomic_aec"]}">NOMIC AEC</text>'
        f'<line x1="32" y1="{hdr_y + 10.0:.2f}" x2="{w - 32}" y2="{hdr_y + 10.0:.2f}" '
        f'stroke="{COLORS["axis"]}" stroke-width="1.2"/>'
    )

    qual_h = max(1, len(models)) * row_h
    canvas.add_plot_surface(comp_x, top_y - 4.0, comp_w, qual_h + 6.0, rx=4.0)
    sx_comp = LinearScale(0.0, 100.0, comp_x, comp_x + comp_w)
    for tick in (0, 25, 50, 75, 100):
        tx = sx_comp(tick)
        canvas.add_gridline_v(tx, top_y - 4.0, top_y + qual_h + 2.0, major=True)
        canvas.add(
            f'<text x="{tx:.2f}" y="{top_y + qual_h + 16.0:.2f}" text-anchor="middle" class="tick">{tick}</text>'
        )

    for idx, m in enumerate(models):
        ry = top_y + idx * row_h
        mid_y = ry + row_h * 0.5
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)

        # Zebra divider
        if idx > 0:
            canvas.add(
                f'<line x1="32" y1="{ry:.2f}" x2="{w - 32}" y2="{ry:.2f}" '
                f'stroke="{COLORS["grid"]}" stroke-width="0.8"/>'
            )

        # Rank + Marker + Name + Subline
        canvas.add(
            f'<text x="34" y="{mid_y + 3.5:.2f}" class="mono" font-size="11" font-weight="700" '
            f'fill="{COLORS["ink_muted"]}">#{idx + 1}</text>'
        )
        canvas.add(svg_marker(66.0, mid_y - 4.0, arch, col, size=5.5))
        name_txt = _short_label(m, 26)
        canvas.add(
            f'<text x="80" y="{mid_y - 1.5:.2f}" class="sans" font-size="12" font-weight="700" '
            f'fill="{COLORS["ink_primary"]}">{xml_escape(name_txt)}</text>'
        )

        # Subline: Lab · Quant · Context + Thinking delta badge
        ctx_tag = f"{m.get('max_model_len', 65536) // 1024}K"
        sub_bits = [m["lab"], m.get("quantization", "BF16"), ctx_tag]
        sub_str = " · ".join(sub_bits)
        canvas.add(
            f'<text x="80" y="{mid_y + 13.5:.2f}" class="sans" font-size="10" fill="{COLORS["ink_muted"]}">'
            f'{xml_escape(sub_str)}</text>'
        )
        t_delta = m["intelligence"].get("thinking_delta")
        if t_delta is not None:
            is_pos = t_delta >= 0.0
            sign = "+" if is_pos else ""
            d_txt = f"{sign}{t_delta:.1f} vs {'Non-Think' if m.get('reasoning_mode') == 'thinking' else 'Think'}"
            pill_x = 80.0 + estimate_text_width(sub_str, 10.0) + 8.0
            if pill_x < comp_x - 70.0:
                canvas.add_pill(
                    pill_x,
                    mid_y + 2.5,
                    d_txt,
                    bg=COLORS["positive_bg"] if is_pos else COLORS["warning_bg"],
                    border=COLORS["positive_border"] if is_pos else COLORS["warning_border"],
                    ink=COLORS["positive"] if is_pos else COLORS["warning"],
                    font_size=8.8,
                    mono=True,
                )

        # Composite horizontal bar + 95% CI whisker + Pop-Weighted diamond
        intel = m["intelligence"]
        score = intel.get("aec_index_macro")
        pop_score = intel.get("aec_index_pop_weighted")
        ci_lo = intel.get("aec_index_ci_low")
        ci_hi = intel.get("aec_index_ci_high")
        ci_h = intel.get("aec_index_ci_half")

        bar_y = mid_y - 9.0
        bar_h = 18.0
        val_x = comp_x + comp_w + 8.0
        if _is_num(score):
            score_f = float(score)
            bw = max(2.0, sx_comp(score_f) - comp_x)
            canvas.add(
                f'<rect x="{comp_x:.2f}" y="{bar_y:.2f}" width="{bw:.2f}" height="{bar_h:.2f}" '
                f'rx="4" fill="{col}" opacity="0.9"/>'
            )
            # 95% CI whisker
            if _is_num(ci_h) and float(ci_h) > 0.05 and _is_num(ci_lo) and _is_num(ci_hi):
                x_lo_px = sx_comp(max(0.0, float(ci_lo)))
                x_hi_px = sx_comp(min(100.0, float(ci_hi)))
                canvas.add(
                    f'<line x1="{x_lo_px:.2f}" y1="{mid_y:.2f}" x2="{x_hi_px:.2f}" y2="{mid_y:.2f}" '
                    f'stroke="{COLORS["ink_primary"]}" stroke-width="1.6"/>'
                    f'<line x1="{x_lo_px:.2f}" y1="{mid_y - 4.0:.2f}" x2="{x_lo_px:.2f}" y2="{mid_y + 4.0:.2f}" '
                    f'stroke="{COLORS["ink_primary"]}" stroke-width="1.6"/>'
                    f'<line x1="{x_hi_px:.2f}" y1="{mid_y - 4.0:.2f}" x2="{x_hi_px:.2f}" y2="{mid_y + 4.0:.2f}" '
                    f'stroke="{COLORS["ink_primary"]}" stroke-width="1.6"/>'
                )
            # Pop-weighted diamond indicator
            if _is_num(pop_score) and abs(float(pop_score) - score_f) >= 0.1:
                px_pop = sx_comp(float(pop_score))
                canvas.add(
                    f'<polygon points="{px_pop:.2f},{mid_y - 5.0:.2f} {px_pop + 5.0:.2f},{mid_y:.2f} '
                    f'{px_pop:.2f},{mid_y + 5.0:.2f} {px_pop - 5.0:.2f},{mid_y:.2f}" '
                    f'fill="#FFFFFF" stroke="{COLORS["ink_primary"]}" stroke-width="1.5"/>'
                )

            # Exact composite numeric badge
            ci_suffix = (
                f'<text x="{val_x + 33.0:.2f}" y="{mid_y + 3.5:.2f}" class="mono" font-size="9.5" '
                f'fill="{COLORS["ink_muted"]}">±{float(ci_h):.1f}</text>'
                if _is_num(ci_h)
                else ""
            )
            canvas.add(
                f'<text x="{val_x:.2f}" y="{mid_y + 3.5:.2f}" class="mono" font-size="11.5" font-weight="700" '
                f'fill="{COLORS["ink_primary"]}">{score_f:.1f}</text>{ci_suffix}'
            )
        else:
            canvas.add(
                f'<rect x="{comp_x:.2f}" y="{bar_y:.2f}" width="{comp_w:.2f}" height="{bar_h:.2f}" '
                f'rx="4" fill="url(#hatch-infeasible)" stroke="{COLORS["infeasible_stroke"]}" '
                f'stroke-width="1" stroke-dasharray="3,2"/>'
                f'<text x="{comp_x + comp_w * 0.5:.2f}" y="{mid_y + 3.5:.2f}" text-anchor="middle" '
                f'class="sans" font-size="9.8" fill="{COLORS["ink_muted"]}">N/A (partial run)</text>'
                f'<text x="{val_x:.2f}" y="{mid_y + 3.5:.2f}" class="mono" font-size="11" '
                f'fill="{COLORS["ink_subtle"]}">N/A</text>'
            )

        # 3 Pillar mini-bars
        pillars = intel["pillars"]
        pillar_specs = [
            (p1_x, pillars["archsibench"].get("macro"), PILLAR_COLORS["archsibench"], False),
            (p2_x, pillars["aecv_uc1"].get("macro"), PILLAR_COLORS["aecv_uc1"], False),
            (p3_x, pillars["nomic_aec"].get("macro"), PILLAR_COLORS["nomic_aec"], bool(m.get("tool_calling_unsupported"))),
        ]
        for col_x, p_val, p_col, no_tools in pillar_specs:
            bar_max_w = p_w - 42.0
            if no_tools:
                canvas.add(
                    f'<rect x="{col_x:.2f}" y="{mid_y - 7.0:.2f}" width="{bar_max_w:.2f}" height="14.0" '
                    f'rx="3" fill="url(#hatch-infeasible)" stroke="{COLORS["infeasible_stroke"]}" '
                    f'stroke-width="1" stroke-dasharray="2,2"/>'
                    f'<text x="{col_x + bar_max_w * 0.5:.2f}" y="{mid_y + 3.0:.2f}" text-anchor="middle" '
                    f'class="sans" font-size="8.8" font-weight="600" fill="{COLORS["ink_muted"]}">No Tools</text>'
                    f'<text x="{col_x + p_w - 2.0:.2f}" y="{mid_y + 3.5:.2f}" text-anchor="end" '
                    f'class="mono" font-size="10.5" fill="{COLORS["ink_subtle"]}">0.0</text>'
                )
            elif not _is_num(p_val):
                canvas.add(
                    f'<rect x="{col_x:.2f}" y="{mid_y - 6.5:.2f}" width="{bar_max_w:.2f}" height="13.0" '
                    f'rx="3" fill="{COLORS["plot_bg"]}" stroke="{COLORS["card_border"]}" stroke-dasharray="2,2"/>'
                    f'<text x="{col_x + p_w - 2.0:.2f}" y="{mid_y + 3.5:.2f}" text-anchor="end" '
                    f'class="mono" font-size="10.2" fill="{COLORS["ink_subtle"]}">N/A</text>'
                )
            else:
                p_val_f = float(p_val)
                pbw = max(1.5, (max(0.0, min(100.0, p_val_f)) / 100.0) * bar_max_w)
                canvas.add(
                    f'<rect x="{col_x:.2f}" y="{mid_y - 6.5:.2f}" width="{bar_max_w:.2f}" height="13.0" '
                    f'rx="3" fill="{COLORS["plot_bg"]}"/>'
                    f'<rect x="{col_x:.2f}" y="{mid_y - 6.5:.2f}" width="{pbw:.2f}" height="13.0" '
                    f'rx="3" fill="{p_col}" opacity="0.82"/>'
                    f'<text x="{col_x + p_w - 2.0:.2f}" y="{mid_y + 3.5:.2f}" text-anchor="end" '
                    f'class="mono" font-size="10.5" font-weight="600" fill="{COLORS["ink_secondary"]}">'
                    f'{p_val_f:.1f}</text>'
                )

    # Disclosed Infeasible Models Section
    if infeasible:
        sec_y = top_y + qual_h + 34.0
        canvas.add(
            f'<line x1="32" y1="{sec_y - 8.0:.2f}" x2="{w - 32}" y2="{sec_y - 8.0:.2f}" '
            f'stroke="{COLORS["card_border"]}" stroke-width="1.2" stroke-dasharray="4,3"/>'
            f'<text x="32" y="{sec_y + 10.0:.2f}" class="section-title" fill="{COLORS["ink_muted"]}">'
            f'INFEASIBLE / DISQUALIFIED ON 1× A100 80GB (vLLM SM 8.0)</text>'
        )
        for j, im in enumerate(infeasible):
            iy = sec_y + 20.0 + j * inf_row_h
            imid = iy + inf_row_h * 0.5
            arch = infer_architecture_type(im)
            canvas.add(svg_marker(66.0, imid, arch, COLORS["infeasible_stroke"], size=5.2, infeasible=True))
            canvas.add(
                f'<text x="34" y="{imid + 3.5:.2f}" class="mono" font-size="10.5" fill="{COLORS["ink_subtle"]}">—</text>'
                f'<text x="80" y="{imid + 3.5:.2f}" class="sans" font-size="11.5" font-weight="600" '
                f'fill="{COLORS["ink_muted"]}">{xml_escape(im["display_name"])}</text>'
            )
            canvas.add(
                f'<rect x="{comp_x:.2f}" y="{imid - 8.0:.2f}" width="110" height="16.0" rx="3" '
                f'fill="url(#hatch-infeasible)" stroke="{COLORS["infeasible_stroke"]}" stroke-width="1" '
                f'stroke-dasharray="3,2"/>'
                f'<text x="{comp_x + 55.0:.2f}" y="{imid + 3.2:.2f}" text-anchor="middle" '
                f'class="mono" font-size="9.5" font-weight="600" fill="{COLORS["ink_muted"]}">'
                f'{xml_escape(im.get("failed_gate", "INFEASIBLE"))}</text>'
                f'<text x="{comp_x + 124.0:.2f}" y="{imid + 3.5:.2f}" class="sans" font-size="10.5" '
                f'fill="{COLORS["ink_muted"]}">{xml_escape(im.get("reason", ""))}</text>'
            )

    return canvas.render()


# ---------------------------------------------------------------------------
# Chart 04: Robustness & Anti-Benchmaxing Dual-Panel Audit
# ---------------------------------------------------------------------------

def chart_04_anti_benchmaxing_audit(warehouse: dict[str, Any]) -> str:
    models = sorted(
        warehouse.get("models", []),
        key=lambda m: (
            *_desc_key(m["anti_benchmaxing"].get("acc_heldout_img")),
            *_desc_key(m["intelligence"].get("aec_index_macro")),
            m["profile_id"],
        ),
    )
    row_h = 48.0
    top_y = 152.0
    w = 1200
    h = int(max(540.0, top_y + max(1, len(models)) * row_h + 90.0))

    canvas = SVGCanvas(
        width=w,
        height=h,
        title="Robustness, Generalization & Anti-Benchmaxing Audit",
        subtitle=(
            "Left: Public vs. Perturbed (Δ_inv) vs. FloorplanQA-Fresh (Higher is better) · "
            "Right: Clean-Sheet FPR (Wilson 95% CI) & Perm Flip (Lower is better)"
        ),
        direction_badge="Anti-Benchmaxing Audit",
    )

    # Panel geometry
    left_x, left_w = 264.0, 474.0
    fpr_x, fpr_w = 782.0, 188.0
    flip_x, flip_w = 1004.0, 156.0
    plot_h = max(1, len(models)) * row_h

    # Panel titles & legends
    canvas.add(
        f'<text x="{left_x:.2f}" y="100.0" class="section-title">Public vs. Perturbed vs. Held-Out Generalization</text>'
        f'<text x="{fpr_x:.2f}" y="100.0" class="section-title">Clean-Sheet FPR (Wilson 95%)</text>'
        f'<text x="{flip_x:.2f}" y="100.0" class="section-title">Option-Perm Flip</text>'
    )
    # Left legend
    canvas.add(
        f'<circle cx="{left_x + 6:.2f}" cy="118.0" r="4.8" fill="{COLORS["ink_secondary"]}"/>'
        f'<text x="{left_x + 15:.2f}" y="121.5" class="sans" font-size="10.2" fill="{COLORS["ink_secondary"]}">Public Probe</text>'
        f'<circle cx="{left_x + 104:.2f}" cy="118.0" r="4.8" fill="#FFFFFF" stroke="{COLORS["warning"]}" stroke-width="2.2"/>'
        f'<text x="{left_x + 114:.2f}" y="121.5" class="sans" font-size="10.2" fill="{COLORS["ink_secondary"]}">Perturbed / Permuted</text>'
        f'<polygon points="{left_x + 244:.2f},112.5 {left_x + 249.5:.2f},118.0 {left_x + 244:.2f},123.5 {left_x + 238.5:.2f},118.0" '
        f'fill="{COLORS["positive"]}" stroke="#FFFFFF" stroke-width="1"/>'
        f'<text x="{left_x + 255:.2f}" y="121.5" class="sans" font-size="10.2" fill="{COLORS["positive"]}" font-weight="600">'
        f'FloorplanQA-Fresh (Image)</text>'
    )
    canvas.add(
        f'<text x="{fpr_x:.2f}" y="121.5" class="sans" font-size="10" fill="{COLORS["ink_muted"]}">Lower is better (% of clean sheets)</text>'
        f'<text x="{flip_x:.2f}" y="121.5" class="sans" font-size="10" fill="{COLORS["ink_muted"]}">Lower is better (% flipped)</text>'
    )

    canvas.add_plot_surface(left_x, top_y - 6.0, left_w, plot_h + 8.0, rx=5.0)
    canvas.add_plot_surface(fpr_x, top_y - 6.0, fpr_w, plot_h + 8.0, rx=5.0)
    canvas.add_plot_surface(flip_x, top_y - 6.0, flip_w, plot_h + 8.0, rx=5.0)

    sx_l = LinearScale(0.0, 100.0, left_x + 10.0, left_x + left_w - 14.0)
    fpr_vals = [
        float(v)
        for m in models
        for v in (m["anti_benchmaxing"].get("fpr_clean_ci_high"), m["anti_benchmaxing"].get("fpr_clean"))
        if _is_num(v)
    ]
    max_fpr = max(fpr_vals + [35.0])
    _, fpr_hi, fpr_ticks = nice_linear_ticks(0.0, min(100.0, max_fpr * 1.1), target_count=3)
    sx_fpr = LinearScale(0.0, max(fpr_hi, 25.0), fpr_x + 6.0, fpr_x + fpr_w - 42.0)

    flip_vals = [
        float(m["anti_benchmaxing"]["option_perm_flip_rate"])
        for m in models
        if _is_num(m["anti_benchmaxing"].get("option_perm_flip_rate"))
    ]
    max_flip = max(flip_vals + [25.0])
    _, flip_hi, flip_ticks = nice_linear_ticks(0.0, min(100.0, max_flip * 1.15), target_count=3)
    sx_flip = LinearScale(0.0, max(flip_hi, 20.0), flip_x + 6.0, flip_x + flip_w - 42.0)

    for tv in (0, 20, 40, 60, 80, 100):
        tx = sx_l(tv)
        canvas.add_gridline_v(tx, top_y - 6.0, top_y + plot_h + 2.0)
        canvas.add(f'<text x="{tx:.2f}" y="{top_y + plot_h + 18.0:.2f}" text-anchor="middle" class="tick">{tv}</text>')
    for tv in fpr_ticks:
        if tv > fpr_hi + 1e-6:
            continue
        tx = sx_fpr(tv)
        canvas.add_gridline_v(tx, top_y - 6.0, top_y + plot_h + 2.0)
        canvas.add(f'<text x="{tx:.2f}" y="{top_y + plot_h + 18.0:.2f}" text-anchor="middle" class="tick">{tv:.0f}%</text>')
    for tv in flip_ticks:
        if tv > flip_hi + 1e-6:
            continue
        tx = sx_flip(tv)
        canvas.add_gridline_v(tx, top_y - 6.0, top_y + plot_h + 2.0)
        canvas.add(f'<text x="{tx:.2f}" y="{top_y + plot_h + 18.0:.2f}" text-anchor="middle" class="tick">{tv:.0f}%</text>')

    canvas.add_axes_l_spines(left_x, top_y - 6.0, left_w, plot_h + 8.0)
    canvas.add_axes_l_spines(fpr_x, top_y - 6.0, fpr_w, plot_h + 8.0)
    canvas.add_axes_l_spines(flip_x, top_y - 6.0, flip_w, plot_h + 8.0)

    for idx, m in enumerate(models):
        ry = top_y + idx * row_h
        my = ry + row_h * 0.5
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)
        ab = m["anti_benchmaxing"]

        if idx > 0:
            canvas.add(
                f'<line x1="32" y1="{ry:.2f}" x2="{w - 32}" y2="{ry:.2f}" '
                f'stroke="{COLORS["grid"]}" stroke-width="0.7"/>'
            )

        # Model rail
        d_inv = ab.get("delta_inv")
        fresh_v = ab.get("acc_heldout_img")
        d_str = f"Δ_inv {float(d_inv):+.1f}" if _is_num(d_inv) else "Δ_inv N/A"
        f_str = f"Fresh {float(fresh_v):.1f}" if _is_num(fresh_v) else "Fresh N/A"
        canvas.add(svg_marker(42.0, my - 3.0, arch, col, size=5.2))
        canvas.add(
            f'<text x="56" y="{my - 1.0:.2f}" class="sans" font-size="11.5" font-weight="700" '
            f'fill="{COLORS["ink_primary"]}">{xml_escape(_short_label(m, 23))}</text>'
            f'<text x="56" y="{my + 13.0:.2f}" class="mono" font-size="9.5" fill="{COLORS["ink_muted"]}">'
            f'{xml_escape(d_str)} · {xml_escape(f_str)}</text>'
        )

        # Left dumbbell: Public -> Perturbed -> Fresh (plot only available measurements)
        pub_v = ab.get("public_probe_score")
        pert_v = ab.get("perturbed_score")
        pts_x: list[float] = []
        x_pub = sx_l(float(pub_v)) if _is_num(pub_v) else None
        x_pert = sx_l(float(pert_v)) if _is_num(pert_v) else None
        x_fresh = sx_l(float(fresh_v)) if _is_num(fresh_v) else None
        for xv in (x_pub, x_pert, x_fresh):
            if xv is not None:
                pts_x.append(xv)

        if not pts_x:
            canvas.add(
                f'<text x="{left_x + left_w * 0.5:.2f}" y="{my + 3.5:.2f}" text-anchor="middle" '
                f'class="sans" font-size="10" fill="{COLORS["ink_subtle"]}">N/A</text>'
            )
        else:
            if len(pts_x) >= 2:
                canvas.add(
                    f'<line x1="{min(pts_x):.2f}" y1="{my:.2f}" x2="{max(pts_x):.2f}" y2="{my:.2f}" '
                    f'stroke="{COLORS["axis"]}" stroke-width="1.5" stroke-dasharray="2,2"/>'
                )
            if x_pub is not None and x_pert is not None and _is_num(d_inv):
                d_inv_f = float(d_inv)
                drop_col = COLORS["danger"] if d_inv_f >= 6.0 else COLORS["warning"]
                canvas.add(
                    f'<line x1="{x_pert:.2f}" y1="{my:.2f}" x2="{x_pub:.2f}" y2="{my:.2f}" '
                    f'stroke="{drop_col}" stroke-width="3.4" stroke-linecap="round" opacity="0.82"/>'
                    f'<circle cx="{x_pub:.2f}" cy="{my:.2f}" r="5.2" fill="{COLORS["ink_secondary"]}" stroke="#FFFFFF" stroke-width="1.2"/>'
                    f'<circle cx="{x_pert:.2f}" cy="{my:.2f}" r="5.0" fill="#FFFFFF" stroke="{drop_col}" stroke-width="2.2"/>'
                    f'<text x="{(x_pub + x_pert) * 0.5:.2f}" y="{my - 10.5:.2f}" text-anchor="middle" class="mono" '
                    f'font-size="9.2" font-weight="600" fill="{drop_col}">{-d_inv_f:+.1f}</text>'
                )
            elif x_pub is not None:
                canvas.add(
                    f'<circle cx="{x_pub:.2f}" cy="{my:.2f}" r="5.2" fill="{COLORS["ink_secondary"]}" stroke="#FFFFFF" stroke-width="1.2"/>'
                )
            if x_fresh is not None:
                canvas.add(
                    f'<polygon points="{x_fresh:.2f},{my - 6.2:.2f} {x_fresh + 6.2:.2f},{my:.2f} '
                    f'{x_fresh:.2f},{my + 6.2:.2f} {x_fresh - 6.2:.2f},{my:.2f}" '
                    f'fill="{COLORS["positive"]}" stroke="#FFFFFF" stroke-width="1.2"/>'
                )

        # Right panel 1: Clean-sheet FPR + 95% Wilson CI
        fpr = ab.get("fpr_clean")
        f_lo = ab.get("fpr_clean_ci_low")
        f_hi = ab.get("fpr_clean_ci_high")
        if m.get("tool_calling_unsupported") and not ab.get("clean_sheet_total"):
            canvas.add(
                f'<text x="{fpr_x + 12.0:.2f}" y="{my + 3.5:.2f}" class="sans" font-size="10" '
                f'fill="{COLORS["ink_subtle"]}">N/A (No Tools)</text>'
            )
        elif not _is_num(fpr) and ab.get("clean_sheet_total") == 0 and (ab.get("invalid_trials") or 0) > 0:
            inv_n = int(ab.get("invalid_trials") or 0)
            canvas.add(
                f'<rect x="{fpr_x + 6.0:.2f}" y="{my - 7.5:.2f}" width="{fpr_w - 12.0:.2f}" height="15.0" rx="3" '
                f'fill="url(#hatch-infeasible)" stroke="{COLORS["infeasible_stroke"]}" stroke-width="0.9" stroke-dasharray="2,2"/>'
                f'<text x="{fpr_x + fpr_w * 0.5:.2f}" y="{my + 3.5:.2f}" text-anchor="middle" class="mono" font-size="9.2" '
                f'fill="{COLORS["ink_muted"]}">0/{inv_n} valid</text>'
            )
        elif not _is_num(fpr):
            canvas.add(
                f'<text x="{fpr_x + 12.0:.2f}" y="{my + 3.5:.2f}" class="sans" font-size="10" '
                f'fill="{COLORS["ink_subtle"]}">N/A</text>'
            )
        else:
            fpr_f = float(fpr)
            bx0 = sx_fpr(0.0)
            bw = max(2.0, sx_fpr(fpr_f) - bx0)
            canvas.add(
                f'<rect x="{bx0:.2f}" y="{my - 7.5:.2f}" width="{bw:.2f}" height="15.0" rx="3" '
                f'fill="{COLORS["danger"]}" opacity="0.78"/>'
            )
            if _is_num(f_lo) and _is_num(f_hi):
                x_wlo = sx_fpr(float(f_lo))
                x_whi = sx_fpr(float(f_hi))
                canvas.add(
                    f'<line x1="{x_wlo:.2f}" y1="{my:.2f}" x2="{x_whi:.2f}" y2="{my:.2f}" '
                    f'stroke="{COLORS["ink_primary"]}" stroke-width="1.4"/>'
                    f'<line x1="{x_wlo:.2f}" y1="{my - 3.5:.2f}" x2="{x_wlo:.2f}" y2="{my + 3.5:.2f}" '
                    f'stroke="{COLORS["ink_primary"]}" stroke-width="1.4"/>'
                    f'<line x1="{x_whi:.2f}" y1="{my - 3.5:.2f}" x2="{x_whi:.2f}" y2="{my + 3.5:.2f}" '
                    f'stroke="{COLORS["ink_primary"]}" stroke-width="1.4"/>'
                )
            canvas.add(
                f'<text x="{fpr_x + fpr_w - 4.0:.2f}" y="{my + 3.5:.2f}" text-anchor="end" '
                f'class="mono" font-size="10.2" font-weight="600" fill="{COLORS["ink_primary"]}">'
                f'{fpr_f:.1f}%</text>'
            )

        # Right panel 2: Option-Perm Flip Rate
        flip = ab.get("option_perm_flip_rate")
        if not _is_num(flip):
            canvas.add(
                f'<text x="{flip_x + 12.0:.2f}" y="{my + 3.5:.2f}" class="sans" font-size="10" '
                f'fill="{COLORS["ink_subtle"]}">N/A</text>'
            )
        else:
            flip_f = float(flip)
            fx0 = sx_flip(0.0)
            fbw = max(2.0, sx_flip(flip_f) - fx0)
            canvas.add(
                f'<rect x="{fx0:.2f}" y="{my - 7.5:.2f}" width="{fbw:.2f}" height="15.0" rx="3" '
                f'fill="{COLORS["warning"]}" opacity="0.82"/>'
                f'<text x="{flip_x + flip_w - 4.0:.2f}" y="{my + 3.5:.2f}" text-anchor="end" '
                f'class="mono" font-size="10.2" font-weight="600" fill="{COLORS["ink_primary"]}">'
                f'{flip_f:.1f}%</text>'
            )

    return canvas.render()


# ---------------------------------------------------------------------------
# Chart 05: Multi-Run Consistency (VIALS-AA 100% Stacked 3/3, 2/3, 1/3, 0/3)
# ---------------------------------------------------------------------------

def chart_05_consistency_pass_pow3(warehouse: dict[str, Any]) -> str:
    models = sorted(
        warehouse.get("models", []),
        key=lambda m: (
            *_desc_key(m["consistency"].get("pass_pow_3")),
            *_desc_key(m["intelligence"].get("aec_index_macro")),
            m["profile_id"],
        ),
    )
    row_h = 46.0
    top_y = 148.0
    w = 1200
    h = int(max(520.0, top_y + max(1, len(models)) * row_h + 84.0))

    canvas = SVGCanvas(
        width=w,
        height=h,
        title="Multi-Run Task Consistency Across k = 3 Independent Seeds",
        subtitle=(
            "Share of core AEC tasks passing 3/3 (pass^3), 2/3, 1/3, or 0/3 independent repeats "
            "(seeds {101, 202, 303}) · Higher 3/3 reliability share is better"
        ),
        direction_badge="Higher 3/3 share is better",
    )

    # Stacked bucket legend
    lx = 32.0
    for key, label in (
        ("3/3", "3/3 Consistent Pass (pass^3)"),
        ("2/3", "2/3 Intermittent"),
        ("1/3", "1/3 Fragile"),
        ("0/3", "0/3 Consistent Fail"),
    ):
        canvas.add(
            f'<rect x="{lx:.2f}" y="83.0" width="12" height="12" rx="2.5" fill="{CONSISTENCY_COLORS[key]}"/>'
            f'<text x="{lx + 18.0:.2f}" y="92.5" class="sans" font-size="10.8" fill="{COLORS["ink_secondary"]}">'
            f'{xml_escape(label)}</text>'
        )
        lx += 34.0 + estimate_text_width(label, 10.8)

    bar_x, bar_w = 276.0, 590.0
    tbl_x = 892.0
    plot_h = max(1, len(models)) * row_h

    # Column headers
    canvas.add(
        f'<text x="32" y="130" class="axis-title">MODEL</text>'
        f'<text x="{bar_x:.2f}" y="130" class="axis-title">TASK REPEAT DISTRIBUTION (0% – 100%)</text>'
        f'<text x="{tbl_x + 42:.2f}" y="130" text-anchor="end" class="axis-title">pass@1</text>'
        f'<text x="{tbl_x + 114:.2f}" y="130" text-anchor="end" class="axis-title">pass@3</text>'
        f'<text x="{tbl_x + 186:.2f}" y="130" text-anchor="end" class="axis-title" fill="{COLORS["positive"]}">pass^3</text>'
        f'<text x="{tbl_x + 266:.2f}" y="130" text-anchor="end" class="axis-title">Gap (Δ)</text>'
        f'<line x1="32" y1="138" x2="{w - 32}" y2="138" stroke="{COLORS["axis"]}" stroke-width="1.2"/>'
    )

    sx = LinearScale(0.0, 100.0, bar_x, bar_x + bar_w)
    for tv in (0, 25, 50, 75, 100):
        tx = sx(tv)
        canvas.add_gridline_v(tx, top_y - 4.0, top_y + plot_h + 2.0)
        canvas.add(f'<text x="{tx:.2f}" y="{top_y + plot_h + 18.0:.2f}" text-anchor="middle" class="tick">{tv}%</text>')

    for idx, m in enumerate(models):
        ry = top_y + idx * row_h
        my = ry + row_h * 0.5
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)
        cons = m["consistency"]
        buckets = cons.get("repeat_buckets")

        if idx > 0:
            canvas.add(f'<line x1="32" y1="{ry:.2f}" x2="{w - 32}" y2="{ry:.2f}" stroke="{COLORS["grid"]}" stroke-width="0.7"/>')

        canvas.add(svg_marker(42.0, my - 3.0, arch, col, size=5.2))
        canvas.add(
            f'<text x="56" y="{my - 1.0:.2f}" class="sans" font-size="11.8" font-weight="700" '
            f'fill="{COLORS["ink_primary"]}">{xml_escape(_short_label(m, 25))}</text>'
            f'<text x="56" y="{my + 13.0:.2f}" class="sans" font-size="10" fill="{COLORS["ink_muted"]}">'
            f'{xml_escape(m["lab"])}</text>'
        )

        # 100% stacked horizontal bar (or clean N/A if real histogram is unavailable)
        bh = 22.0
        by = my - bh * 0.5
        if isinstance(buckets, dict) and sum(float(buckets.get(k, 0.0) or 0.0) for k in ("3/3", "2/3", "1/3", "0/3")) > 0.0:
            cur_x = bar_x
            for bkey in ("3/3", "2/3", "1/3", "0/3"):
                pct = max(0.0, float(buckets.get(bkey, 0.0)))
                seg_w = (pct / 100.0) * bar_w
                if seg_w > 0.3:
                    canvas.add(
                        f'<rect x="{cur_x:.2f}" y="{by:.2f}" width="{seg_w:.2f}" height="{bh:.2f}" '
                        f'fill="{CONSISTENCY_COLORS[bkey]}" stroke="#FFFFFF" stroke-width="1"/>'
                    )
                    if pct >= 8.5:
                        ink = "#FFFFFF" if bkey == "3/3" else COLORS["ink_primary"]
                        canvas.add(
                            f'<text x="{cur_x + seg_w * 0.5:.2f}" y="{my + 3.6:.2f}" text-anchor="middle" '
                            f'class="mono" font-size="10" font-weight="700" fill="{ink}">{pct:.0f}%</text>'
                        )
                cur_x += seg_w
        else:
            canvas.add(
                f'<rect x="{bar_x:.2f}" y="{by:.2f}" width="{bar_w:.2f}" height="{bh:.2f}" rx="3" '
                f'fill="url(#hatch-infeasible)" stroke="{COLORS["infeasible_stroke"]}" '
                f'stroke-width="1" stroke-dasharray="3,2"/>'
                f'<text x="{bar_x + bar_w * 0.5:.2f}" y="{my + 3.6:.2f}" text-anchor="middle" '
                f'class="sans" font-size="10" fill="{COLORS["ink_muted"]}">N/A — repeat histogram unavailable</text>'
            )

        # Right numeric columns
        p1 = cons.get("pass_at_1")
        p3 = cons.get("pass_at_3")
        pp3 = cons.get("pass_pow_3")
        gap = cons.get("consistency_gap")
        p1_str = f"{float(p1):.1f}%" if _is_num(p1) else "N/A"
        p3_str = f"{float(p3):.1f}%" if _is_num(p3) else "N/A"
        pp3_str = f"{float(pp3):.1f}%" if _is_num(pp3) else "N/A"
        if _is_num(gap):
            gap_f = float(gap)
            gap_str = f"{gap_f:.1f}pt"
            gap_col = COLORS["danger"] if gap_f >= 18.0 else (COLORS["warning"] if gap_f >= 10.0 else COLORS["ink_secondary"])
        else:
            gap_str = "N/A"
            gap_col = COLORS["ink_subtle"]

        canvas.add(
            f'<text x="{tbl_x + 42:.2f}" y="{my + 4.0:.2f}" text-anchor="end" class="mono" font-size="11" '
            f'fill="{COLORS["ink_secondary"] if _is_num(p1) else COLORS["ink_subtle"]}">{p1_str}</text>'
            f'<text x="{tbl_x + 114:.2f}" y="{my + 4.0:.2f}" text-anchor="end" class="mono" font-size="11" '
            f'fill="{COLORS["ink_secondary"] if _is_num(p3) else COLORS["ink_subtle"]}">{p3_str}</text>'
            f'<text x="{tbl_x + 186:.2f}" y="{my + 4.0:.2f}" text-anchor="end" class="mono" font-size="11.5" '
            f'font-weight="700" fill="{COLORS["positive"] if _is_num(pp3) else COLORS["ink_subtle"]}">{pp3_str}</text>'
            f'<text x="{tbl_x + 266:.2f}" y="{my + 4.0:.2f}" text-anchor="end" class="mono" font-size="11" '
            f'font-weight="600" fill="{gap_col}">{gap_str}</text>'
        )

    return canvas.render()


# ---------------------------------------------------------------------------
# Chart 06: Budget & Truncation Overrun Inversion (Dual-Budget Ghost Bars)
# ---------------------------------------------------------------------------

def chart_06_budget_overrun_inversion(warehouse: dict[str, Any]) -> str:
    models = sorted(
        warehouse.get("models", []),
        key=lambda m: (
            *_desc_key(m["budget_audit"].get("studio_budget_score")),
            *_desc_key(m["budget_audit"].get("uncapped_score_64k")),
            *_desc_key(m["intelligence"].get("aec_index_macro")),
            m["profile_id"],
        ),
    )
    row_h = 48.0
    top_y = 152.0
    w = 1200
    h = int(max(540.0, top_y + max(1, len(models)) * row_h + 88.0))

    canvas = SVGCanvas(
        width=w,
        height=h,
        title="Interactive Budget Inversion & Reasoning Truncation Audit",
        subtitle=(
            "Solid bar = 60s / 5m Interactive Studio Budget · Ghost outline = 64K Uncapped · "
            "Right: Context Overruns % & Liquid AI Pipette _blanked_truncated %"
        ),
        direction_badge="Ranked by Studio Budget",
    )

    left_x, left_w = 264.0, 520.0
    ovr_x, ovr_w = 824.0, 156.0
    pip_x, pip_w = 1008.0, 156.0
    plot_h = max(1, len(models)) * row_h

    # Legend
    canvas.add(
        f'<rect x="{left_x:.2f}" y="88" width="14" height="12" rx="2.5" fill="{COLORS["pareto_line"]}"/>'
        f'<text x="{left_x + 20:.2f}" y="97.5" class="sans" font-size="10.5" fill="{COLORS["ink_secondary"]}">'
        f'60s / 5m Interactive Studio Budget</text>'
        f'<rect x="{left_x + 225:.2f}" y="88" width="14" height="12" rx="2.5" fill="{COLORS["ghost_fill"]}" '
        f'stroke="{COLORS["ghost_stroke"]}" stroke-width="1.2" stroke-dasharray="2,1.5"/>'
        f'<text x="{left_x + 245:.2f}" y="97.5" class="sans" font-size="10.5" fill="{COLORS["ink_secondary"]}">'
        f'64K Uncapped Ceiling (Ghost)</text>'
    )
    canvas.add(
        f'<text x="{left_x:.2f}" y="130" class="section-title">Dual-Budget AEC Score (0–100)</text>'
        f'<text x="{ovr_x:.2f}" y="130" class="section-title">Context Overruns</text>'
        f'<text x="{pip_x:.2f}" y="130" class="section-title">Pipette Truncated</text>'
    )

    canvas.add_plot_surface(left_x, top_y - 6.0, left_w, plot_h + 8.0, rx=5.0)
    canvas.add_plot_surface(ovr_x, top_y - 6.0, ovr_w, plot_h + 8.0, rx=5.0)
    canvas.add_plot_surface(pip_x, top_y - 6.0, pip_w, plot_h + 8.0, rx=5.0)

    sx_l = LinearScale(0.0, 100.0, left_x + 6.0, left_x + left_w - 86.0)
    strip_vals = [
        float(v)
        for m in models
        for v in (
            m["budget_audit"].get("context_overrun_pct"),
            m["budget_audit"].get("pipette_blanked_truncated_pct"),
        )
        if _is_num(v)
    ]
    max_strip = max(strip_vals + [20.0])
    _, strip_hi, strip_ticks = nice_linear_ticks(0.0, min(100.0, max_strip * 1.15), target_count=3)
    sx_ovr = LinearScale(0.0, max(strip_hi, 20.0), ovr_x + 6.0, ovr_x + ovr_w - 40.0)
    sx_pip = LinearScale(0.0, max(strip_hi, 20.0), pip_x + 6.0, pip_x + pip_w - 40.0)

    for tv in (0, 25, 50, 75, 100):
        tx = sx_l(tv)
        canvas.add_gridline_v(tx, top_y - 6.0, top_y + plot_h + 2.0)
        canvas.add(f'<text x="{tx:.2f}" y="{top_y + plot_h + 18.0:.2f}" text-anchor="middle" class="tick">{tv}</text>')
    for tv in strip_ticks:
        if tv > strip_hi + 1e-6:
            continue
        tx1, tx2 = sx_ovr(tv), sx_pip(tv)
        canvas.add_gridline_v(tx1, top_y - 6.0, top_y + plot_h + 2.0)
        canvas.add_gridline_v(tx2, top_y - 6.0, top_y + plot_h + 2.0)
        canvas.add(f'<text x="{tx1:.2f}" y="{top_y + plot_h + 18.0:.2f}" text-anchor="middle" class="tick">{tv:.0f}%</text>')
        canvas.add(f'<text x="{tx2:.2f}" y="{top_y + plot_h + 18.0:.2f}" text-anchor="middle" class="tick">{tv:.0f}%</text>')

    canvas.add_axes_l_spines(left_x, top_y - 6.0, left_w, plot_h + 8.0)
    canvas.add_axes_l_spines(ovr_x, top_y - 6.0, ovr_w, plot_h + 8.0)
    canvas.add_axes_l_spines(pip_x, top_y - 6.0, pip_w, plot_h + 8.0)

    for idx, m in enumerate(models):
        ry = top_y + idx * row_h
        my = ry + row_h * 0.5
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)
        ba = m["budget_audit"]

        if idx > 0:
            canvas.add(f'<line x1="32" y1="{ry:.2f}" x2="{w - 32}" y2="{ry:.2f}" stroke="{COLORS["grid"]}" stroke-width="0.7"/>')

        canvas.add(svg_marker(42.0, my - 3.0, arch, col, size=5.2))
        canvas.add(
            f'<text x="56" y="{my - 1.0:.2f}" class="sans" font-size="11.5" font-weight="700" '
            f'fill="{COLORS["ink_primary"]}">{xml_escape(_short_label(m, 23))}</text>'
            f'<text x="56" y="{my + 13.0:.2f}" class="sans" font-size="10" fill="{COLORS["ink_muted"]}">'
            f'{xml_escape(m["lab"])} · {xml_escape(m.get("reasoning_mode", ""))}</text>'
        )

        # Ghost uncapped bar behind solid interactive budget bar (or N/A if absent)
        x0 = sx_l(0.0)
        unc_v = ba.get("uncapped_score_64k")
        stu_v = ba.get("studio_budget_score")
        inv_v = ba.get("budget_inversion_delta")
        if _is_num(unc_v) and _is_num(stu_v):
            unc_f, stu_f = float(unc_v), float(stu_v)
            inv_f = float(inv_v) if _is_num(inv_v) else (unc_f - stu_f)
            unc_w = max(2.0, sx_l(unc_f) - x0)
            stu_w = max(2.0, sx_l(stu_f) - x0)
            canvas.add(
                f'<rect x="{x0:.2f}" y="{my - 11.0:.2f}" width="{unc_w:.2f}" height="22.0" rx="4" '
                f'fill="{col}" fill-opacity="0.16" stroke="{col}" stroke-width="1.2" stroke-dasharray="3,2"/>'
                f'<rect x="{x0:.2f}" y="{my - 8.0:.2f}" width="{stu_w:.2f}" height="16.0" rx="3.5" '
                f'fill="{col}" opacity="0.92"/>'
            )
            inv_col = COLORS["danger"] if inv_f >= 5.0 else (COLORS["warning"] if inv_f >= 2.0 else COLORS["ink_muted"])
            canvas.add(
                f'<text x="{left_x + left_w - 6.0:.2f}" y="{my - 1.0:.2f}" text-anchor="end" '
                f'class="mono" font-size="10.8" font-weight="700" fill="{COLORS["ink_primary"]}">'
                f'{stu_f:.1f}</text>'
                f'<text x="{left_x + left_w - 6.0:.2f}" y="{my + 11.5:.2f}" text-anchor="end" '
                f'class="mono" font-size="9.2" fill="{inv_col}">64K: {unc_f:.1f} ({-inv_f:+.1f})</text>'
            )
        else:
            canvas.add(
                f'<rect x="{x0:.2f}" y="{my - 9.0:.2f}" width="{left_w - 96.0:.2f}" height="18.0" rx="3" '
                f'fill="url(#hatch-infeasible)" stroke="{COLORS["infeasible_stroke"]}" '
                f'stroke-width="1" stroke-dasharray="3,2"/>'
                f'<text x="{x0 + (left_w - 96.0) * 0.5:.2f}" y="{my + 3.5:.2f}" text-anchor="middle" '
                f'class="sans" font-size="9.8" fill="{COLORS["ink_muted"]}">N/A — budget audit unavailable</text>'
                f'<text x="{left_x + left_w - 6.0:.2f}" y="{my + 3.5:.2f}" text-anchor="end" '
                f'class="mono" font-size="10.2" fill="{COLORS["ink_subtle"]}">N/A</text>'
            )

        # Context overruns strip
        ov = ba.get("context_overrun_pct")
        if _is_num(ov):
            ov_f = float(ov)
            ov_x0 = sx_ovr(0.0)
            ov_bw = max(1.5, sx_ovr(ov_f) - ov_x0)
            canvas.add(
                f'<rect x="{ov_x0:.2f}" y="{my - 7.0:.2f}" width="{ov_bw:.2f}" height="14.0" rx="3" '
                f'fill="{COLORS["warning"]}" opacity="0.85"/>'
                f'<text x="{ovr_x + ovr_w - 4.0:.2f}" y="{my + 3.5:.2f}" text-anchor="end" '
                f'class="mono" font-size="10.2" font-weight="600" fill="{COLORS["ink_primary"]}">{ov_f:.1f}%</text>'
            )
        else:
            canvas.add(
                f'<text x="{ovr_x + ovr_w - 4.0:.2f}" y="{my + 3.5:.2f}" text-anchor="end" '
                f'class="mono" font-size="10.2" fill="{COLORS["ink_subtle"]}">N/A</text>'
            )

        # Pipette _blanked_truncated strip
        pip = ba.get("pipette_blanked_truncated_pct")
        if _is_num(pip):
            pip_f = float(pip)
            pp_x0 = sx_pip(0.0)
            pp_bw = max(1.5, sx_pip(pip_f) - pp_x0)
            canvas.add(
                f'<rect x="{pp_x0:.2f}" y="{my - 7.0:.2f}" width="{pp_bw:.2f}" height="14.0" rx="3" '
                f'fill="{COLORS["danger"]}" opacity="0.82"/>'
                f'<text x="{pip_x + pip_w - 4.0:.2f}" y="{my + 3.5:.2f}" text-anchor="end" '
                f'class="mono" font-size="10.2" font-weight="600" fill="{COLORS["ink_primary"]}">{pip_f:.1f}%</text>'
            )
        else:
            canvas.add(
                f'<text x="{pip_x + pip_w - 4.0:.2f}" y="{my + 3.5:.2f}" text-anchor="end" '
                f'class="mono" font-size="10.2" fill="{COLORS["ink_subtle"]}">N/A</text>'
            )

    return canvas.render()


# ---------------------------------------------------------------------------
# Chart 07: Multimodal Latency & Speed 4-Panel Dashboard (1/5/15 Sheets)
# ---------------------------------------------------------------------------

def chart_07_latency_speed_dashboard(warehouse: dict[str, Any]) -> str:
    w, h = 1200, 790
    models = warehouse.get("models", [])

    canvas = SVGCanvas(
        width=w,
        height=h,
        title="Multimodal Inference Latency & Throughput Across Drawing Payloads",
        subtitle=(
            "Layer A single-stream (c=1, prefix caching disabled) across 1-sheet (~2K), 5-sheet (~16K), "
            "and 15-sheet (~48K) blueprint prompts"
        ),
        direction_badge="4-Panel Layer A Telemetry",
    )

    # Top model swatch legend (up to 10 clearly wrapped)
    lx, ly = 32.0, 92.0
    for m in models:
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)
        lbl = _short_label(m, 20)
        iw = 18.0 + estimate_text_width(lbl, 10.2) + 12.0
        if lx + iw > w - 32.0 and lx > 32.0:
            lx = 32.0
            ly += 18.0
        canvas.add(svg_marker(lx + 5.5, ly - 3.5, arch, col, size=4.6))
        canvas.add(
            f'<text x="{lx + 15.0:.2f}" y="{ly:.2f}" class="sans" font-size="10.2" '
            f'fill="{COLORS["ink_secondary"]}">{xml_escape(lbl)}</text>'
        )
        lx += iw

    panels = [
        ("ttft_ms", "Time to First Token (TTFT, ms)", "Lower is better", False, lambda v: f"{v:.0f}ms"),
        ("ttfa_s", "Time to First Answer incl. Reasoning (TTFA, s)", "Lower is better", False, lambda v: f"{v:.1f}s"),
        ("decode_tps", "Decode Speed at c=1 (tok/s)", "Higher is better", True, lambda v: f"{v:.0f}"),
        ("output_tps", "Full-Duration Output Speed (tok/s)", "Higher is better", True, lambda v: f"{v:.0f}"),
    ]
    shapes = ("1_sheet", "5_sheet", "15_sheet")
    shape_labels = ("1-sheet (~2K)", "5-sheet (~16K)", "15-sheet (~48K)")

    grid_top = max(ly + 24.0, 128.0)
    col_gap, row_gap = 64.0, 62.0
    pw = (w - 32.0 - 76.0 - col_gap - 32.0) * 0.5
    ph = (h - 56.0 - grid_top - row_gap - 34.0) * 0.5

    for pidx, (metric_key, ptitle, pdir, higher_better, fmt_fn) in enumerate(panels):
        col_i = pidx % 2
        row_i = pidx // 2
        px = 78.0 + col_i * (pw + col_gap + 38.0)
        py = grid_top + row_i * (ph + row_gap)

        canvas.add(
            f'<text x="{px:.2f}" y="{py - 12.0:.2f}" class="section-title">{xml_escape(ptitle)}</text>'
            f'<text x="{px + pw:.2f}" y="{py - 12.0:.2f}" text-anchor="end" class="sans" font-size="10" '
            f'font-weight="600" fill="{COLORS["positive"] if higher_better else COLORS["ink_muted"]}">'
            f'{xml_escape(pdir)}</text>'
        )
        canvas.add_plot_surface(px, py, pw, ph, rx=5.0)

        vals: list[float] = []
        for m in models:
            la = m.get("performance", {}).get("layer_a", {})
            for sh in shapes:
                if sh in la and _is_num(la[sh].get(metric_key)):
                    vals.append(float(la[sh][metric_key]))

        if not vals:
            canvas.add(
                f'<text x="{px + pw * 0.5:.2f}" y="{py + ph * 0.5:.2f}" text-anchor="middle" '
                f'class="sans" font-size="11.5" fill="{COLORS["ink_muted"]}">N/A — no Layer A telemetry</text>'
            )
            continue

        y_lo, y_hi, y_ticks = nice_linear_ticks(0.0, max(vals) * 1.12, target_count=4)
        sy = LinearScale(y_lo, max(y_hi, 1.0), py + ph, py + 8.0)
        xs = [px + 34.0, px + pw * 0.44, px + pw - 108.0]

        for yv in y_ticks:
            if yv < y_lo - 1e-6 or yv > y_hi + 1e-6:
                continue
            gy = sy(yv)
            canvas.add_gridline_h(px, px + pw, gy)
            canvas.add(
                f'<text x="{px - 8.0:.2f}" y="{gy + 3.5:.2f}" text-anchor="end" class="tick">'
                f'{xml_escape(fmt_fn(yv))}</text>'
            )

        for sx_pt, slbl in zip(xs, shape_labels):
            canvas.add_gridline_v(sx_pt, py, py + ph, major=False)
            canvas.add(
                f'<text x="{sx_pt:.2f}" y="{py + ph + 17.0:.2f}" text-anchor="middle" '
                f'class="sans" font-size="10.2" font-weight="600" fill="{COLORS["ink_secondary"]}">'
                f'{xml_escape(slbl)}</text>'
            )

        canvas.add_axes_l_spines(px, py, pw, ph)

        # Draw model curves + collect right-edge labels
        end_specs: list[LabelSpec] = []
        for m in models:
            la = m.get("performance", {}).get("layer_a", {})
            col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
            arch = infer_architecture_type(m)
            pts: list[tuple[float, float, float]] = []
            for sx_pt, sh in zip(xs, shapes):
                if sh in la and _is_num(la[sh].get(metric_key)):
                    val = float(la[sh][metric_key])
                    pts.append((sx_pt, sy(val), val))
            if len(pts) >= 2:
                pstr = " ".join(f"{x:.2f},{y:.2f}" for x, y, _ in pts)
                canvas.add(
                    f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="2.1" '
                    f'stroke-linecap="round" stroke-linejoin="round" opacity="0.88"/>'
                )
            for xpt, ypt, _ in pts:
                canvas.add(svg_marker(xpt, ypt, arch, col, size=4.6))
            if pts:
                lx_end, ly_end, lval = pts[-1]
                end_specs.append(
                    LabelSpec(
                        id=f"{metric_key}_{m['profile_id']}",
                        anchor_x=lx_end,
                        anchor_y=ly_end,
                        text=f"{_short_label(m, 11)} {fmt_fn(lval)}",
                        font_size=9.2,
                        priority=lval if higher_better else -lval,
                        marker_radius=5.0,
                        color=col,
                        bold=False,
                    )
                )

        # Resolve right-margin end labels vertically without overlap
        _draw_right_margin_labels(
            canvas,
            [(sp.anchor_y, sp.anchor_x, sp.text, sp.color) for sp in end_specs],
            y_min=py + 10.0,
            y_max=py + ph - 6.0,
            min_gap=13.5,
            font_size=9.1,
        )

    return canvas.render()


# ---------------------------------------------------------------------------
# Chart 08: vLLM Concurrency & GPU Power Pareto (AA-SLT / AA-AgentPerf)
# ---------------------------------------------------------------------------

def chart_08_concurrency_power_pareto(warehouse: dict[str, Any]) -> str:
    w, h = 1200, 700
    models = warehouse.get("models", [])

    canvas = SVGCanvas(
        width=w,
        height=h,
        title="vLLM Concurrency Scaling & GPU Power Efficiency (AA-SLT / AA-AgentPerf)",
        subtitle=(
            "Left: Aggregate System Output TPS vs. P25 Per-Agent Speed (c=1..32) · "
            "Right: Aggregate Output TPS per kW measured GPU power · Up-right is better"
        ),
        direction_badge="↗ Up-right is better",
    )

    # Top model swatch legend
    lx, ly = 32.0, 92.0
    for m in models:
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)
        lbl = _short_label(m, 20)
        iw = 18.0 + estimate_text_width(lbl, 10.2) + 12.0
        if lx + iw > w - 32.0 and lx > 32.0:
            lx = 32.0
            ly += 18.0
        canvas.add(svg_marker(lx + 5.5, ly - 3.5, arch, col, size=4.6))
        canvas.add(
            f'<text x="{lx + 15.0:.2f}" y="{ly:.2f}" class="sans" font-size="10.2" '
            f'fill="{COLORS["ink_secondary"]}">{xml_escape(lbl)}</text>'
        )
        lx += iw

    panel_top = max(ly + 26.0, 132.0)
    ph = h - panel_top - 96.0
    pw = 496.0
    left_px = 78.0
    right_px = 668.0

    all_pts = [
        pt for m in models for pt in m.get("performance", {}).get("concurrency_curve", [])
        if _is_num(pt.get("p25_agent_tps")) and _is_num(pt.get("agg_tps"))
    ]
    if not all_pts:
        _draw_empty_state(canvas, left_px, panel_top, w - left_px - 32.0, ph, "N/A — no concurrency telemetry available yet.")
        return canvas.render()

    max_p25 = max([float(pt["p25_agent_tps"]) for pt in all_pts] + [45.0])
    _, x_hi, x_ticks = nice_linear_ticks(0.0, max_p25 * 1.1, target_count=5)
    max_agg = max([float(pt["agg_tps"]) for pt in all_pts] + [100.0])
    _, y1_hi, y1_ticks = nice_linear_ticks(0.0, max_agg * 1.12, target_count=5)
    kw_vals = [float(pt["agg_tps_per_kw"]) for pt in all_pts if _is_num(pt.get("agg_tps_per_kw"))]
    max_kw = max(kw_vals + [300.0])
    _, y2_hi, y2_ticks = nice_linear_ticks(0.0, max_kw * 1.12, target_count=5)

    panel_configs = [
        (left_px, "Aggregate System Output TPS (per 1× A100)", "agg_tps", y1_hi, y1_ticks, "Aggregate Output TPS (tok/s)"),
        (right_px, "Power-Normalized Throughput (TPS per kW GPU)", "agg_tps_per_kw", y2_hi, y2_ticks, "Aggregate Output TPS / kW"),
    ]

    for px, ptitle, y_field, y_hi, y_ticks, y_axis_lbl in panel_configs:
        canvas.add(f'<text x="{px:.2f}" y="{panel_top - 10.0:.2f}" class="section-title">{xml_escape(ptitle)}</text>')
        canvas.add_plot_surface(px, panel_top, pw, ph, rx=5.0)
        if y_field == "agg_tps_per_kw" and not kw_vals:
            canvas.add(
                f'<text x="{px + pw * 0.5:.2f}" y="{panel_top + ph * 0.5:.2f}" text-anchor="middle" '
                f'class="sans" font-size="12" fill="{COLORS["ink_muted"]}">N/A — GPU power telemetry unavailable</text>'
            )
            continue

        sx = LinearScale(0.0, max(x_hi, 35.0), px, px + pw)
        sy = LinearScale(0.0, max(y_hi, 10.0), panel_top + ph, panel_top + 10.0)

        obstacles: list[tuple[float, float, float, float]] = []
        # Interactive SLO band (>= 30 tok/s) and Batch SLO threshold (10 tok/s)
        if x_hi >= 30.0:
            x30 = sx(30.0)
            canvas.add(
                f'<rect x="{x30:.2f}" y="{panel_top:.2f}" width="{max(0.0, px + pw - x30):.2f}" '
                f'height="{ph:.2f}" fill="{COLORS["positive_bg"]}" opacity="0.45"/>'
                f'<line x1="{x30:.2f}" y1="{panel_top:.2f}" x2="{x30:.2f}" y2="{panel_top + ph:.2f}" '
                f'stroke="{COLORS["positive"]}" stroke-width="1.4" stroke-dasharray="5,3"/>'
            )
            obstacles.append(
                canvas.add_pill(
                    x30 + 5.0,
                    panel_top + 10.0,
                    "Interactive ≥30",
                    bg=COLORS["positive_bg"],
                    border=COLORS["positive_border"],
                    ink=COLORS["positive"],
                    font_size=9.2,
                )
            )
        if x_hi >= 10.0:
            x10 = sx(10.0)
            canvas.add(
                f'<line x1="{x10:.2f}" y1="{panel_top:.2f}" x2="{x10:.2f}" y2="{panel_top + ph:.2f}" '
                f'stroke="{COLORS["warning"]}" stroke-width="1.3" stroke-dasharray="4,3"/>'
            )
            obstacles.append(
                canvas.add_pill(
                    x10 + 4.0,
                    panel_top + 34.0,
                    "Batch ≥10",
                    bg=COLORS["warning_bg"],
                    border=COLORS["warning_border"],
                    ink=COLORS["warning"],
                    font_size=9.0,
                )
            )

        for xv in x_ticks:
            if xv > x_hi + 1e-6:
                continue
            gx = sx(xv)
            canvas.add_gridline_v(gx, panel_top, panel_top + ph)
            canvas.add(f'<text x="{gx:.2f}" y="{panel_top + ph + 18.0:.2f}" text-anchor="middle" class="tick">{xv:.0f}</text>')
        for yv in y_ticks:
            if yv > y_hi + 1e-6:
                continue
            gy = sy(yv)
            canvas.add_gridline_h(px, px + pw, gy)
            canvas.add(f'<text x="{px - 8.0:.2f}" y="{gy + 3.5:.2f}" text-anchor="end" class="tick">{yv:,.0f}</text>')

        canvas.add_axes_l_spines(px, panel_top, pw, ph)
        canvas.add(
            f'<text x="{px + pw * 0.5:.2f}" y="{panel_top + ph + 40.0:.2f}" text-anchor="middle" class="axis-title">'
            f'P25 Per-Agent Speed (tok/s)</text>'
        )
        canvas.add(
            f'<text transform="translate({px - 52.0:.2f},{panel_top + ph * 0.5:.2f}) rotate(-90)" '
            f'text-anchor="middle" class="axis-title">{xml_escape(y_axis_lbl)}</text>'
        )

        # Plot each model's concurrency curve
        label_specs: list[LabelSpec] = []
        for m in models:
            curve = [
                pt for pt in m.get("performance", {}).get("concurrency_curve", [])
                if _is_num(pt.get("p25_agent_tps")) and _is_num(pt.get(y_field))
            ]
            if not curve:
                continue
            col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
            arch = infer_architecture_type(m)
            pts_xy = [(sx(float(pt["p25_agent_tps"])), sy(float(pt[y_field])), pt) for pt in curve]
            if len(pts_xy) >= 2:
                pstr = " ".join(f"{x:.2f},{y:.2f}" for x, y, _ in pts_xy)
                canvas.add(
                    f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="2.2" '
                    f'stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/>'
                )
            for idx_pt, (xpt, ypt, pt) in enumerate(pts_xy):
                canvas.add(
                    svg_marker(
                        xpt,
                        ypt,
                        arch,
                        col,
                        size=5.0 if idx_pt in (0, len(pts_xy) - 1) else 3.8,
                        title=f"{m['display_name']} c={pt['concurrency']} | P25={float(pt['p25_agent_tps']):.1f} | {y_field}={float(pt[y_field]):.0f}",
                    )
                )
            # Label at peak-Y concurrency point
            peak_x, peak_y, peak_pt = max(pts_xy, key=lambda tup: float(tup[2][y_field]))
            label_specs.append(
                LabelSpec(
                    id=f"{y_field}_{m['profile_id']}",
                    anchor_x=peak_x,
                    anchor_y=peak_y,
                    text=_short_label(m, 16),
                    subtext=f"c={peak_pt['concurrency']} · {float(peak_pt[y_field]):,.0f}",
                    font_size=9.8,
                    sub_font_size=8.8,
                    priority=float(peak_pt[y_field]),
                    marker_radius=7.0,
                    color=col,
                    bold=True,
                )
            )

        placed = resolve_label_collisions(
            label_specs,
            bounds=(px + 4.0, panel_top + 4.0, px + pw - 4.0, panel_top + ph - 4.0),
            padding=3.5,
            extra_obstacles=obstacles,
        )
        _draw_placed_labels(canvas, placed)

    return canvas.render()


# ---------------------------------------------------------------------------
# Chart 09: Compute Proxy & Token Economy (AA Inkling 2 Mini Style)
# ---------------------------------------------------------------------------

def chart_09_compute_proxy_tokens(warehouse: dict[str, Any]) -> str:
    w, h = 1200, 700
    models = sorted(
        warehouse.get("models", []),
        key=lambda m: (*_desc_key(m["intelligence"].get("aec_index_macro")), m["profile_id"]),
    )

    canvas = SVGCanvas(
        width=w,
        height=h,
        title="Compute Proxy Efficiency & Multimodal Token Economy",
        subtitle=(
            "Left: AEC Index vs. Compute Proxy (Eff. Active Params B × Mean OutTok/Task, log-X) · "
            "Right: Mean Tokens per Task Breakdown (Input Text, Image, Reasoning, Answer)"
        ),
        direction_badge="Compute Efficiency",
    )

    canvas.add_arch_legend(32.0, 92.0, include_pareto=True, include_ri_whisker=False)

    # Right panel token legend
    tx_leg = 696.0
    for key, lbl in (
        ("input_text", "Input Text"),
        ("image", "Image"),
        ("reasoning", "Reasoning"),
        ("visible_answer", "Answer"),
    ):
        canvas.add(
            f'<rect x="{tx_leg:.2f}" y="83" width="11" height="11" rx="2" fill="{TOKEN_COLORS[key]}"/>'
            f'<text x="{tx_leg + 15.0:.2f}" y="92" class="sans" font-size="10.2" fill="{COLORS["ink_secondary"]}">'
            f'{xml_escape(lbl)}</text>'
        )
        tx_leg += 24.0 + estimate_text_width(lbl, 10.2)

    panel_top = 136.0
    ph = h - panel_top - 92.0

    # --- Left Panel: Compute Proxy Scatter ---
    lpx, lpw = 78.0, 560.0
    canvas.add(f'<text x="{lpx:.2f}" y="{panel_top - 10.0:.2f}" class="section-title">AEC Index vs. Compute Proxy (B-Params × OutTok)</text>')
    canvas.add_plot_surface(lpx, panel_top, lpw, ph, rx=5.0)

    valid_cp = [
        m for m in models
        if _is_num(m.get("tokens", {}).get("compute_proxy"))
        and float(m["tokens"]["compute_proxy"]) > 0.0
        and _is_num(m.get("intelligence", {}).get("aec_index_macro"))
    ]
    if not valid_cp:
        canvas.add(
            f'<text x="{lpx + lpw * 0.5:.2f}" y="{panel_top + ph * 0.5:.2f}" text-anchor="middle" '
            f'class="sans" font-size="12" fill="{COLORS["ink_muted"]}">N/A — token compute proxy unavailable</text>'
        )
    if valid_cp:
        cps = [float(m["tokens"]["compute_proxy"]) for m in valid_cp]
        scores = [float(m["intelligence"]["aec_index_macro"]) for m in valid_cp]
        x_lo, x_hi, x_majors, x_minors = nice_log_ticks(min(cps) * 0.85, max(cps) * 1.15)
        y_lo, y_hi, y_ticks = nice_linear_ticks(max(0.0, min(scores) - 8.0), min(100.0, max(scores) + 7.0), target_count=5)
        y_lo = max(0.0, y_lo)
        y_hi = min(100.0, max(y_hi, y_lo + 10.0))

        sx = LogScale(x_lo, x_hi, lpx, lpx + lpw)
        sy = LinearScale(y_lo, y_hi, panel_top + ph, panel_top + 6.0)

        for mv in x_minors:
            canvas.add_gridline_v(sx(mv), panel_top, panel_top + ph, major=False)
        for xv in x_majors:
            gx = sx(xv)
            canvas.add_gridline_v(gx, panel_top, panel_top + ph)
            canvas.add(
                f'<text x="{gx:.2f}" y="{panel_top + ph + 18.0:.2f}" text-anchor="middle" class="tick">'
                f'{xml_escape(_fmt_compact_num(xv))}</text>'
            )
        for yv in y_ticks:
            if yv < y_lo - 1e-6 or yv > y_hi + 1e-6:
                continue
            gy = sy(yv)
            canvas.add_gridline_h(lpx, lpx + lpw, gy)
            canvas.add(f'<text x="{lpx - 8.0:.2f}" y="{gy + 3.5:.2f}" text-anchor="end" class="tick">{yv:.0f}</text>')

        canvas.add_axes_l_spines(lpx, panel_top, lpw, ph)
        canvas.add(
            f'<text x="{lpx + lpw * 0.5:.2f}" y="{panel_top + ph + 40.0:.2f}" text-anchor="middle" class="axis-title">'
            f'Compute Proxy = Eff. Active Params (B) × Mean Output Tokens/Task (log scale)</text>'
        )
        canvas.add(
            f'<text transform="translate(24,{panel_top + ph * 0.5:.2f}) rotate(-90)" text-anchor="middle" class="axis-title">'
            f'AEC Open Intelligence Index (0–100)</text>'
        )

        pill_box = canvas.add_pill(
            lpx + 12.0,
            panel_top + 10.0,
            "↖ More compute-efficient",
            bg=COLORS["pareto_pill_bg"],
            border=COLORS["pareto_pill_border"],
            ink=COLORS["pareto_pill_ink"],
            font_size=10.0,
        )

        pareto = compute_pareto_frontier(
            valid_cp,
            minimize_x=True,
            maximize_y=True,
            x_key=lambda m: m["tokens"]["compute_proxy"],
            y_key=lambda m: m["intelligence"]["aec_index_macro"],
        )
        pareto_ids = {m["profile_id"] for m in pareto}
        _draw_pareto_polyline(
            canvas,
            [(sx(m["tokens"]["compute_proxy"]), sy(m["intelligence"]["aec_index_macro"])) for m in pareto],
        )

        specs: list[LabelSpec] = []
        for m in valid_cp:
            cp = m["tokens"]["compute_proxy"]
            sc = m["intelligence"]["aec_index_macro"]
            cx, cy = sx(cp), sy(sc)
            col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
            arch = infer_architecture_type(m)
            is_p = m["profile_id"] in pareto_ids
            if is_p:
                canvas.add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="10.5" fill="{COLORS["pareto_line"]}" fill-opacity="0.11"/>')
            canvas.add(svg_marker(cx, cy, arch, col, size=6.6 if is_p else 5.8))
            specs.append(
                LabelSpec(
                    id=m["profile_id"],
                    anchor_x=cx,
                    anchor_y=cy,
                    text=_short_label(m, 19),
                    subtext=f"{m['effective_active_params_b']:.1f}B×{_fmt_compact_num(m['tokens']['mean_output_tokens_per_task'])}",
                    font_size=10.2,
                    sub_font_size=8.8,
                    priority=(100.0 if is_p else 0.0) + sc,
                    marker_radius=8.5,
                    color=COLORS["ink_primary"] if is_p else COLORS["ink_secondary"],
                    bold=is_p,
                )
            )

        placed = resolve_label_collisions(
            specs,
            bounds=(lpx + 4.0, panel_top + 4.0, lpx + lpw - 4.0, panel_top + ph - 4.0),
            padding=4.0,
            extra_obstacles=[pill_box],
        )
        _draw_placed_labels(canvas, placed)

    # --- Right Panel: Stacked Token Economy ---
    rpx, rpw = 696.0, 472.0
    lbl_col_w = 152.0
    bar_x = rpx + lbl_col_w
    bar_max_w = rpw - lbl_col_w - 52.0
    canvas.add(f'<text x="{rpx:.2f}" y="{panel_top - 10.0:.2f}" class="section-title">Mean Token Economy per Task</text>')
    canvas.add_plot_surface(bar_x, panel_top, bar_max_w + 52.0, ph, rx=5.0)

    tok_totals = [
        float(m["tokens"]["total_tokens_per_task"])
        for m in models
        if _is_num(m.get("tokens", {}).get("total_tokens_per_task"))
        and float(m["tokens"]["total_tokens_per_task"]) > 0.0
    ]
    max_tok = max(tok_totals + [1000.0])
    _, t_hi, t_ticks = nice_linear_ticks(0.0, max_tok * 1.12, target_count=4)
    sx_t = LinearScale(0.0, max(t_hi, 100.0), bar_x + 4.0, bar_x + bar_max_w)

    for tv in t_ticks:
        if tv > t_hi + 1e-6:
            continue
        gx = sx_t(tv)
        canvas.add_gridline_v(gx, panel_top, panel_top + ph)
        canvas.add(
            f'<text x="{gx:.2f}" y="{panel_top + ph + 18.0:.2f}" text-anchor="middle" class="tick">'
            f'{xml_escape(_fmt_compact_num(tv))}</text>'
        )
    canvas.add_axes_l_spines(bar_x, panel_top, bar_max_w + 52.0, ph)
    canvas.add(
        f'<text x="{bar_x + (bar_max_w + 52.0) * 0.5:.2f}" y="{panel_top + ph + 40.0:.2f}" '
        f'text-anchor="middle" class="axis-title">Mean Tokens / Task (Input + Image + Reasoning + Answer)</text>'
    )

    n_m = max(1, len(models))
    row_h = min(46.0, ph / n_m)
    bh = min(22.0, row_h * 0.56)
    for idx, m in enumerate(models):
        my = panel_top + (idx + 0.5) * row_h
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)
        tok = m["tokens"]

        canvas.add(svg_marker(rpx + 8.0, my, arch, col, size=4.6))
        canvas.add(
            f'<text x="{rpx + 20.0:.2f}" y="{my + 3.5:.2f}" class="sans" font-size="10.6" font-weight="600" '
            f'fill="{COLORS["ink_primary"]}">{xml_escape(_short_label(m, 18))}</text>'
        )

        tot_v = tok.get("total_tokens_per_task")
        if not _is_num(tot_v) or float(tot_v) <= 0.0:
            canvas.add(
                f'<text x="{bar_x + 12.0:.2f}" y="{my + 3.5:.2f}" class="sans" font-size="10" '
                f'fill="{COLORS["ink_subtle"]}">N/A</text>'
            )
            continue

        cur_x = sx_t(0.0)
        has_split_input = _is_num(tok.get("input_text_tokens")) or _is_num(tok.get("image_tokens"))
        has_split_output = _is_num(tok.get("reasoning_tokens")) or _is_num(tok.get("visible_answer_tokens"))
        segments: list[tuple[str, float]] = []
        if has_split_input:
            segments.append(("input_text", max(0.0, float(tok.get("input_text_tokens") or 0.0))))
            segments.append(("image", max(0.0, float(tok.get("image_tokens") or 0.0))))
        elif _is_num(tok.get("mean_prompt_tokens_per_task")):
            segments.append(("input_text", max(0.0, float(tok["mean_prompt_tokens_per_task"]))))

        if has_split_output:
            segments.append(("reasoning", max(0.0, float(tok.get("reasoning_tokens") or 0.0))))
            segments.append(("visible_answer", max(0.0, float(tok.get("visible_answer_tokens") or 0.0))))
        elif _is_num(tok.get("mean_output_tokens_per_task")):
            segments.append(("visible_answer", max(0.0, float(tok["mean_output_tokens_per_task"]))))

        for tkey, val in segments:
            seg_w = sx_t(val) - sx_t(0.0)
            if seg_w > 0.5:
                canvas.add(
                    f'<rect x="{cur_x:.2f}" y="{my - bh * 0.5:.2f}" width="{seg_w:.2f}" height="{bh:.2f}" '
                    f'fill="{TOKEN_COLORS[tkey]}" stroke="#FFFFFF" stroke-width="0.8"/>'
                )
            cur_x += seg_w

        canvas.add(
            f'<text x="{cur_x + 6.0:.2f}" y="{my + 3.5:.2f}" class="mono" font-size="10" font-weight="600" '
            f'fill="{COLORS["ink_secondary"]}">{xml_escape(_fmt_compact_num(float(tot_v)))}</text>'
        )

    return canvas.render()


# ---------------------------------------------------------------------------
# Chart 10: Cost-Utilization Sensitivity Curves (20%-90% x 4 Azure Tiers)
# ---------------------------------------------------------------------------

def chart_10_cost_utilization_curves(warehouse: dict[str, Any]) -> str:
    w, h = 1200, 780
    models = warehouse.get("models", [])
    rates = warehouse.get("pricing", {}).get("rates_per_hour", {})

    canvas = SVGCanvas(
        width=w,
        height=h,
        title="Self-Hosted Cost Sensitivity: GPU Utilization × Azure Commitment Tier",
        subtitle=(
            "$/100 completed AEC tasks across 20%–90% GPU utilization on 1× Standard_NC24ads_A100_v4 "
            "(centralus) · Markers highlight headline 50% util · Lower is better"
        ),
        direction_badge="Lower is better ↓",
    )

    valid = [
        m for m in models
        if _is_num(m.get("performance", {}).get("gpu_sec_per_task"))
        and float(m["performance"]["gpu_sec_per_task"]) > 0.0
    ]
    # Select top Pareto + highest-intelligence models (up to 6 for crisp readability)
    pareto_pool = [
        m for m in valid
        if _is_num(m.get("economics", {}).get("headline_cost_per_100_payg_u50"))
        and _is_num(m.get("intelligence", {}).get("aec_index_macro"))
    ]
    pareto = compute_pareto_frontier(
        pareto_pool,
        minimize_x=True,
        maximize_y=True,
        x_key=lambda m: float(m["economics"]["headline_cost_per_100_payg_u50"]),
        y_key=lambda m: float(m["intelligence"]["aec_index_macro"]),
    )
    selected: list[dict[str, Any]] = list(pareto)
    sel_ids = {m["profile_id"] for m in selected}
    for m in sorted(valid, key=lambda x: _desc_key(x["intelligence"].get("aec_index_macro"))):
        if len(selected) >= 6:
            break
        if m["profile_id"] not in sel_ids:
            selected.append(m)
            sel_ids.add(m["profile_id"])
    selected.sort(key=lambda m: float(m["performance"]["gpu_sec_per_task"]))

    # Shared top legend
    lx, ly = 32.0, 92.0
    for m in selected:
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)
        idx_v = m["intelligence"].get("aec_index_macro")
        idx_tag = f"Idx {float(idx_v):.0f}" if _is_num(idx_v) else "Idx N/A"
        lbl = f"{_short_label(m, 18)} ({idx_tag})"
        iw = 18.0 + estimate_text_width(lbl, 10.2) + 14.0
        if lx + iw > w - 32.0 and lx > 32.0:
            lx = 32.0
            ly += 18.0
        canvas.add(svg_marker(lx + 5.5, ly - 3.5, arch, col, size=4.6))
        canvas.add(
            f'<text x="{lx + 15.0:.2f}" y="{ly:.2f}" class="sans" font-size="10.2" font-weight="600" '
            f'fill="{COLORS["ink_secondary"]}">{xml_escape(lbl)}</text>'
        )
        lx += iw

    tiers = [
        ("payg", f"On-Demand PAYG (${rates.get('payg', 4.15):.2f}/hr)", TIER_COLORS["payg"]),
        ("ri_1yr", f"1-Yr Reserved (${rates.get('ri_1yr', 2.71):.2f}/hr)", TIER_COLORS["ri_1yr"]),
        ("ri_3yr", f"3-Yr Reserved (${rates.get('ri_3yr', 1.54):.2f}/hr)", TIER_COLORS["ri_3yr"]),
        ("spot", f"Spot / Preemptible (${rates.get('spot', 0.84):.2f}/hr)", TIER_COLORS["spot"]),
    ]

    grid_top = max(ly + 26.0, 128.0)
    col_gap, row_gap = 64.0, 62.0
    pw = (w - 32.0 - 76.0 - col_gap - 32.0) * 0.5
    ph = (h - 56.0 - grid_top - row_gap - 34.0) * 0.5
    utils = [0.20 + i * 0.025 for i in range(29)]  # 0.20 .. 0.90 inclusive

    for tidx, (tkey, ttitle, accent) in enumerate(tiers):
        col_i = tidx % 2
        row_i = tidx // 2
        px = 78.0 + col_i * (pw + col_gap + 38.0)
        py = grid_top + row_i * (ph + row_gap)
        r_hr = float(rates.get(tkey, 1.0))

        canvas.add(
            f'<circle cx="{px + 5.0:.2f}" cy="{py - 16.0:.2f}" r="4.2" fill="{accent}"/>'
            f'<text x="{px + 15.0:.2f}" y="{py - 12.0:.2f}" class="section-title">{xml_escape(ttitle)}</text>'
        )
        canvas.add_plot_surface(px, py, pw, ph, rx=5.0)

        if not selected:
            canvas.add(
                f'<text x="{px + pw * 0.5:.2f}" y="{py + ph * 0.5:.2f}" text-anchor="middle" '
                f'class="sans" font-size="11.5" fill="{COLORS["ink_muted"]}">N/A — no cost telemetry</text>'
            )
            continue

        max_c = max(compute_cost_per_100_tasks(r_hr, m["performance"]["gpu_sec_per_task"], 0.20) for m in selected)
        _, y_hi, y_ticks = nice_linear_ticks(0.0, max_c * 1.08, target_count=4)
        sx = LinearScale(20.0, 90.0, px + 8.0, px + pw - 96.0)
        sy = LinearScale(0.0, max(y_hi, 0.5), py + ph, py + 8.0)

        # Highlight 25%, 50%, 80% utilization ticks
        for uv in (25.0, 50.0, 80.0):
            gx = sx(uv)
            is_hl = abs(uv - 50.0) < 0.1
            canvas.add(
                f'<line x1="{gx:.2f}" y1="{py:.2f}" x2="{gx:.2f}" y2="{py + ph:.2f}" '
                f'stroke="{COLORS["pareto_line"] if is_hl else COLORS["grid"]}" '
                f'stroke-width="{1.3 if is_hl else 1.0}" stroke-dasharray="3,3" '
                f'opacity="{0.75 if is_hl else 1.0}"/>'
            )
            canvas.add(
                f'<text x="{gx:.2f}" y="{py + ph + 17.0:.2f}" text-anchor="middle" class="tick" '
                f'font-weight="{"700" if is_hl else "400"}">{uv:.0f}%</text>'
            )

        for yv in y_ticks:
            if yv > y_hi + 1e-6:
                continue
            gy = sy(yv)
            canvas.add_gridline_h(px, px + pw, gy)
            canvas.add(
                f'<text x="{px - 8.0:.2f}" y="{gy + 3.5:.2f}" text-anchor="end" class="tick">'
                f'{xml_escape(_fmt_dollars(yv))}</text>'
            )
        canvas.add_axes_l_spines(px, py, pw, ph)
        if row_i == 1:
            canvas.add(
                f'<text x="{px + (pw - 96.0) * 0.5:.2f}" y="{py + ph + 36.0:.2f}" text-anchor="middle" '
                f'class="axis-title">GPU Utilization (%)</text>'
            )

        end_labels: list[tuple[float, float, str, str]] = []
        for m in selected:
            gsec = m["performance"]["gpu_sec_per_task"]
            col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
            arch = infer_architecture_type(m)
            pts = [(sx(u * 100.0), sy(compute_cost_per_100_tasks(r_hr, gsec, u))) for u in utils]
            pstr = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
            canvas.add(
                f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="2.1" '
                f'stroke-linecap="round" opacity="0.9"/>'
            )
            # Marker at 50% headline utilization
            c50 = compute_cost_per_100_tasks(r_hr, gsec, 0.50)
            canvas.add(svg_marker(sx(50.0), sy(c50), arch, col, size=4.8))
            c90 = compute_cost_per_100_tasks(r_hr, gsec, 0.90)
            end_labels.append((sy(c90), sx(90.0), f"{_short_label(m, 10)} {_fmt_dollars(c50)}", col))

        # Non-overlapping right-edge labels (showing 50% headline cost)
        _draw_right_margin_labels(
            canvas,
            end_labels,
            y_min=py + 10.0,
            y_max=py + ph - 6.0,
            min_gap=13.5,
            font_size=8.9,
        )

    return canvas.render()


# ---------------------------------------------------------------------------
# Chart 11: 3-Panel Deep Diagnostics (ArchSIBench Heatmap, Stirrup Tools, Modality Gap)
# ---------------------------------------------------------------------------

def chart_11_diagnostic_panels(warehouse: dict[str, Any]) -> str:
    models = sorted(
        warehouse.get("models", []),
        key=lambda m: (*_desc_key(m["intelligence"]["pillars"]["archsibench"].get("macro")), m["profile_id"]),
    )
    n_m = max(1, len(models))

    # Top heatmap height + bottom dual-panel height
    hm_row_h = 34.0
    hm_h = 46.0 + n_m * hm_row_h
    bot_row_h = 38.0
    bot_h = 40.0 + n_m * bot_row_h
    top_y = 112.0
    bot_y = top_y + hm_h + 62.0
    w = 1200
    h = int(max(780.0, bot_y + bot_h + 82.0))

    canvas = SVGCanvas(
        width=w,
        height=h,
        title="Architectural Spatial & Agentic Diagnostic Breakdown",
        subtitle=(
            "Top: ArchSIBench 5-dimension normalized heatmap · "
            "Bottom-Left: Stirrup agent tool-call anatomy · "
            "Bottom-Right: FloorplanQA-Fresh paired JSON vs. Image Modality Gap"
        ),
        direction_badge="Deep Diagnostics",
    )

    # --- Top Panel: ArchSIBench 5-Dimension Normalized Heatmap ---
    # Collect dimension keys in canonical order
    dim_keys: list[str] = []
    for m in models:
        for k in m.get("diagnostics", {}).get("archsi_dimensions", {}).keys():
            if k not in dim_keys:
                dim_keys.append(k)
    if not dim_keys:
        dim_keys = list(DEFAULT_ARCHSI_DIMENSIONS)
    dim_keys = dim_keys[:6]

    canvas.add(f'<text x="32" y="{top_y - 10.0:.2f}" class="section-title">A. ArchSIBench 5-Dimension Normalized Heatmap (0–100)</text>')

    rail_w = 240.0
    mean_col_w = 88.0
    grid_x = 32.0 + rail_w
    grid_w = (w - 64.0) - rail_w - mean_col_w
    cell_w = grid_w / max(1, len(dim_keys))
    hdr_y = top_y + 20.0

    for cidx, dk in enumerate(dim_keys):
        cx = grid_x + (cidx + 0.5) * cell_w
        canvas.add(
            f'<text x="{cx:.2f}" y="{hdr_y:.2f}" text-anchor="middle" class="axis-title">'
            f'{xml_escape(dk)}</text>'
        )
    canvas.add(
        f'<text x="{grid_x + grid_w + mean_col_w * 0.5:.2f}" y="{hdr_y:.2f}" text-anchor="middle" '
        f'class="axis-title" fill="{COLORS["ink_primary"]}">Macro Mean</text>'
    )

    hm_body_y = top_y + 32.0
    for ridx, m in enumerate(models):
        ry = hm_body_y + ridx * hm_row_h
        my = ry + hm_row_h * 0.5
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)

        canvas.add(svg_marker(42.0, my, arch, col, size=4.6))
        canvas.add(
            f'<text x="55" y="{my + 3.5:.2f}" class="sans" font-size="11.2" font-weight="600" '
            f'fill="{COLORS["ink_primary"]}">{xml_escape(_short_label(m, 24))}</text>'
        )

        dims = m.get("diagnostics", {}).get("archsi_dimensions", {})
        for cidx, dk in enumerate(dim_keys):
            cx = grid_x + cidx * cell_w
            raw_v = dims.get(dk)
            if _is_num(raw_v):
                val = float(raw_v)
                fill_hex, ink_hex = heatmap_color(val)
                canvas.add(
                    f'<rect x="{cx + 2.0:.2f}" y="{ry + 2.0:.2f}" width="{cell_w - 4.0:.2f}" height="{hm_row_h - 4.0:.2f}" '
                    f'rx="4" fill="{fill_hex}"/>'
                    f'<text x="{cx + cell_w * 0.5:.2f}" y="{my + 3.8:.2f}" text-anchor="middle" '
                    f'class="mono" font-size="11" font-weight="700" fill="{ink_hex}">{val:.1f}</text>'
                )
            else:
                canvas.add(
                    f'<rect x="{cx + 2.0:.2f}" y="{ry + 2.0:.2f}" width="{cell_w - 4.0:.2f}" height="{hm_row_h - 4.0:.2f}" '
                    f'rx="4" fill="{COLORS["plot_bg"]}" stroke="{COLORS["card_border"]}" stroke-dasharray="2,2"/>'
                    f'<text x="{cx + cell_w * 0.5:.2f}" y="{my + 3.8:.2f}" text-anchor="middle" '
                    f'class="mono" font-size="10" fill="{COLORS["ink_subtle"]}">N/A</text>'
                )

        macro_val = m["intelligence"]["pillars"]["archsibench"].get("macro")
        macro_str = f"{float(macro_val):.1f}" if _is_num(macro_val) else "N/A"
        mx = grid_x + grid_w + 4.0
        canvas.add(
            f'<rect x="{mx:.2f}" y="{ry + 2.0:.2f}" width="{mean_col_w - 6.0:.2f}" height="{hm_row_h - 4.0:.2f}" '
            f'rx="4" fill="{COLORS["plot_bg"]}" stroke="{COLORS["card_border"]}" stroke-width="1"/>'
            f'<text x="{mx + (mean_col_w - 6.0) * 0.5:.2f}" y="{my + 3.8:.2f}" text-anchor="middle" '
            f'class="mono" font-size="11" font-weight="700" fill="{COLORS["ink_primary"] if _is_num(macro_val) else COLORS["ink_subtle"]}">{macro_str}</text>'
        )

    # --- Bottom-Left Panel: Stirrup Tool-Call Anatomy ---
    bl_x, bl_w = 32.0, 560.0
    canvas.add(f'<text x="{bl_x:.2f}" y="{bot_y - 26.0:.2f}" class="section-title">B. Stirrup Agent Tool-Call Anatomy (Nomic AEC-Bench)</text>')

    tlx = bl_x
    for tkey in DEFAULT_STIRRUP_TOOLS:
        tlbl = TOOL_LABELS[tkey]
        canvas.add(
            f'<rect x="{tlx:.2f}" y="{bot_y - 16.0:.2f}" width="10" height="10" rx="2" fill="{TOOL_COLORS[tkey]}"/>'
            f'<text x="{tlx + 14.0:.2f}" y="{bot_y - 7.5:.2f}" class="sans" font-size="9.5" '
            f'fill="{COLORS["ink_secondary"]}">{xml_escape(tlbl)}</text>'
        )
        tlx += 19.0 + estimate_text_width(tlbl, 9.5)

    bl_bar_x = bl_x + 160.0
    bl_bar_w = bl_w - 160.0 - 66.0
    bl_body_y = bot_y + 8.0
    for idx, m in enumerate(models):
        ry = bl_body_y + idx * bot_row_h
        my = ry + bot_row_h * 0.5
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)
        tools = m.get("diagnostics", {}).get("stirrup_tools", {})
        calls_raw = m.get("diagnostics", {}).get("mean_tool_calls_per_task")
        calls_str = f"{float(calls_raw):.1f}/t" if _is_num(calls_raw) else "N/A"

        canvas.add(svg_marker(bl_x + 8.0, my, arch, col, size=4.4))
        canvas.add(
            f'<text x="{bl_x + 19.0:.2f}" y="{my + 3.5:.2f}" class="sans" font-size="10.5" font-weight="600" '
            f'fill="{COLORS["ink_primary"]}">{xml_escape(_short_label(m, 18))}</text>'
        )

        if m.get("tool_calling_unsupported") or not tools or sum(tools.values()) <= 0.0:
            msg_txt = "Tool calling unsupported" if m.get("tool_calling_unsupported") else "N/A — no tool telemetry"
            end_txt = "0.0/t" if m.get("tool_calling_unsupported") else "N/A"
            canvas.add(
                f'<rect x="{bl_bar_x:.2f}" y="{my - 9.0:.2f}" width="{bl_bar_w:.2f}" height="18.0" rx="3" '
                f'fill="url(#hatch-infeasible)" stroke="{COLORS["infeasible_stroke"]}" stroke-width="1" stroke-dasharray="2,2"/>'
                f'<text x="{bl_bar_x + bl_bar_w * 0.5:.2f}" y="{my + 3.2:.2f}" text-anchor="middle" '
                f'class="sans" font-size="9.5" fill="{COLORS["ink_muted"]}">{xml_escape(msg_txt)}</text>'
                f'<text x="{bl_x + bl_w:.2f}" y="{my + 3.5:.2f}" text-anchor="end" class="mono" '
                f'font-size="9.8" fill="{COLORS["ink_subtle"]}">{end_txt}</text>'
            )
        else:
            cur_x = bl_bar_x
            for tkey in DEFAULT_STIRRUP_TOOLS:
                pct = max(0.0, float(tools.get(tkey, 0.0)))
                sw = (pct / 100.0) * bl_bar_w
                if sw > 0.4:
                    canvas.add(
                        f'<rect x="{cur_x:.2f}" y="{my - 9.0:.2f}" width="{sw:.2f}" height="18.0" '
                        f'fill="{TOOL_COLORS[tkey]}" stroke="#FFFFFF" stroke-width="0.8"/>'
                    )
                    if pct >= 14.0:
                        ink = COLORS["ink_primary"] if tkey == "noop" else "#FFFFFF"
                        canvas.add(
                            f'<text x="{cur_x + sw * 0.5:.2f}" y="{my + 3.2:.2f}" text-anchor="middle" '
                            f'class="mono" font-size="9.0" font-weight="700" fill="{ink}">{pct:.0f}%</text>'
                        )
                cur_x += sw
            canvas.add(
                f'<text x="{bl_x + bl_w:.2f}" y="{my + 3.5:.2f}" text-anchor="end" class="mono" '
                f'font-size="9.8" font-weight="600" fill="{COLORS["ink_secondary"]}">{calls_str}</text>'
            )

    # --- Bottom-Right Panel: FloorplanQA-Fresh JSON vs. Image Modality Gap ---
    br_x, br_w = 626.0, 542.0
    br_plot_x = br_x + 154.0
    br_plot_w = br_w - 154.0 - 68.0
    br_plot_h = n_m * bot_row_h

    canvas.add(f'<text x="{br_x:.2f}" y="{bot_y - 26.0:.2f}" class="section-title">C. FloorplanQA-Fresh Modality Gap (JSON vs. Image)</text>')
    canvas.add(
        f'<circle cx="{br_x + 6:.2f}" cy="{bot_y - 11.0:.2f}" r="4.5" fill="{COLORS["pareto_line"]}"/>'
        f'<text x="{br_x + 15:.2f}" y="{bot_y - 7.5:.2f}" class="sans" font-size="9.8" fill="{COLORS["ink_secondary"]}">Image-Only</text>'
        f'<polygon points="{br_x + 98:.2f},{bot_y - 16.0:.2f} {br_x + 103:.2f},{bot_y - 11.0:.2f} '
        f'{br_x + 98:.2f},{bot_y - 6.0:.2f} {br_x + 93:.2f},{bot_y - 11.0:.2f}" '
        f'fill="#FFFFFF" stroke="{COLORS["ink_primary"]}" stroke-width="1.8"/>'
        f'<text x="{br_x + 109:.2f}" y="{bot_y - 7.5:.2f}" class="sans" font-size="9.8" fill="{COLORS["ink_secondary"]}">Structured-JSON (Upper Bound)</text>'
    )

    canvas.add_plot_surface(br_plot_x, bl_body_y - 4.0, br_plot_w, br_plot_h + 6.0, rx=5.0)
    sx_mg = LinearScale(0.0, 100.0, br_plot_x + 8.0, br_plot_x + br_plot_w - 8.0)
    for tv in (0, 25, 50, 75, 100):
        tx = sx_mg(tv)
        canvas.add_gridline_v(tx, bl_body_y - 4.0, bl_body_y + br_plot_h + 2.0)
        canvas.add(f'<text x="{tx:.2f}" y="{bl_body_y + br_plot_h + 16.0:.2f}" text-anchor="middle" class="tick">{tv}</text>')
    canvas.add_axes_l_spines(br_plot_x, bl_body_y - 4.0, br_plot_w, br_plot_h + 6.0)

    for idx, m in enumerate(models):
        ry = bl_body_y + idx * bot_row_h
        my = ry + bot_row_h * 0.5
        col = m.get("lab_color") or get_lab_color(m["lab"], m["model_id"])
        arch = infer_architecture_type(m)
        ab = m["anti_benchmaxing"]
        img_s = ab.get("acc_heldout_img")
        jsn_s = ab.get("acc_heldout_json")
        gap = ab.get("modality_gap")

        canvas.add(svg_marker(br_x + 8.0, my, arch, col, size=4.4))
        canvas.add(
            f'<text x="{br_x + 19.0:.2f}" y="{my + 3.5:.2f}" class="sans" font-size="10.5" font-weight="600" '
            f'fill="{COLORS["ink_primary"]}">{xml_escape(_short_label(m, 17))}</text>'
        )

        if _is_num(img_s) and _is_num(jsn_s):
            img_f, jsn_f = float(img_s), float(jsn_s)
            gap_f = float(gap) if _is_num(gap) else (jsn_f - img_f)
            x_img = sx_mg(img_f)
            x_jsn = sx_mg(jsn_f)
            canvas.add(
                f'<line x1="{x_img:.2f}" y1="{my:.2f}" x2="{x_jsn:.2f}" y2="{my:.2f}" '
                f'stroke="{col}" stroke-width="2.6" opacity="0.55"/>'
                f'<circle cx="{x_img:.2f}" cy="{my:.2f}" r="5.0" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>'
                f'<polygon points="{x_jsn:.2f},{my - 5.4:.2f} {x_jsn + 5.4:.2f},{my:.2f} '
                f'{x_jsn:.2f},{my + 5.4:.2f} {x_jsn - 5.4:.2f},{my:.2f}" '
                f'fill="#FFFFFF" stroke="{COLORS["ink_primary"]}" stroke-width="1.8"/>'
                f'<text x="{br_x + br_w:.2f}" y="{my + 3.5:.2f}" text-anchor="end" class="mono" '
                f'font-size="10" font-weight="700" fill="{COLORS["warning"] if gap_f > 20.0 else COLORS["ink_secondary"]}">'
                f'{gap_f:+.1f}pt</text>'
            )
        else:
            if _is_num(img_s):
                x_img = sx_mg(float(img_s))
                canvas.add(f'<circle cx="{x_img:.2f}" cy="{my:.2f}" r="5.0" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
            elif _is_num(jsn_s):
                x_jsn = sx_mg(float(jsn_s))
                canvas.add(
                    f'<polygon points="{x_jsn:.2f},{my - 5.4:.2f} {x_jsn + 5.4:.2f},{my:.2f} '
                    f'{x_jsn:.2f},{my + 5.4:.2f} {x_jsn - 5.4:.2f},{my:.2f}" '
                    f'fill="#FFFFFF" stroke="{COLORS["ink_primary"]}" stroke-width="1.8"/>'
                )
            else:
                canvas.add(
                    f'<text x="{br_plot_x + br_plot_w * 0.5:.2f}" y="{my + 3.5:.2f}" text-anchor="middle" '
                    f'class="sans" font-size="9.8" fill="{COLORS["ink_subtle"]}">N/A</text>'
                )
            canvas.add(
                f'<text x="{br_x + br_w:.2f}" y="{my + 3.5:.2f}" text-anchor="end" class="mono" '
                f'font-size="10" fill="{COLORS["ink_subtle"]}">N/A</text>'
            )

    return canvas.render()


# ---------------------------------------------------------------------------
# Batch Generator & CLI
# ---------------------------------------------------------------------------

CHART_BUILDERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "01_hero_pareto_cost.svg": chart_01_hero_pareto_cost,
    "02_hero_pareto_speed.svg": chart_02_hero_pareto_speed,
    "03_leaderboard_pillars.svg": chart_03_leaderboard_pillars,
    "04_anti_benchmaxing_audit.svg": chart_04_anti_benchmaxing_audit,
    "05_consistency_pass_pow3.svg": chart_05_consistency_pass_pow3,
    "06_budget_overrun_inversion.svg": chart_06_budget_overrun_inversion,
    "07_latency_speed_dashboard.svg": chart_07_latency_speed_dashboard,
    "08_concurrency_power_pareto.svg": chart_08_concurrency_power_pareto,
    "09_compute_proxy_tokens.svg": chart_09_compute_proxy_tokens,
    "10_cost_utilization_curves.svg": chart_10_cost_utilization_curves,
    "11_diagnostic_panels.svg": chart_11_diagnostic_panels,
}


def generate_all_charts(warehouse: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Generate all 11 standalone publication SVGs atomically into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for filename in CHART_FILENAMES:
        svg_text = CHART_BUILDERS[filename](warehouse)
        target = out_dir / filename
        tmp = out_dir / f".{filename}.tmp.{os.getpid()}"
        tmp.write_text(svg_text, encoding="utf-8")
        os.replace(tmp, target)
        written[filename] = target
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render all 11 Artificial Analysis-style SVGs.")
    parser.add_argument("--warehouse", type=Path, default=Path("results/warehouse.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("report/charts"))
    args = parser.parse_args(argv)

    warehouse = json.loads(args.warehouse.read_text(encoding="utf-8"))
    written = generate_all_charts(warehouse, args.out_dir)
    print(f"Generated {len(written)} SVG charts in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
