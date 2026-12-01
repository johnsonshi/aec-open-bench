"""Clean, non-technical editorial SVG chart generator for report/ARTICLE.md.

Generates 7 accessible, high-level architecture & construction charts directly from
`results/warehouse.json` using pure Python stdlib SVG (zero Matplotlib):

  01_overall_score.svg          — Overall Architecture & Construction Score (all 18 models)
  02_score_vs_cost.svg          — Overall Score vs. Estimated Cost per 100 Drawing Tasks
  03_four_tests_breakdown.svg   — 2×2 Top-10 horizontal leaders across the 4 evaluations
  04_sixty_second_wait.svg      — 60-second architect wait limit vs. no time limit
  05_fast_vs_thinking.svg       — Fast Direct Mode vs. Step-by-Step Thinking Mode
  06_skills_heatmap.svg         — Horizontal 18×7 red-to-green skills matrix (zero tilted names)
  07_plan_review_trust.svg      — False alarms on clean drawings & newly edited errors caught

Run:
    python -m viz.article_charts --warehouse results/warehouse.json --out-dir report/article_charts
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path
from typing import Any, Sequence
from xml.sax.saxutils import escape as xml_escape

from viz.theme import (
    FONT_SANS,
    LabelSpec,
    canonical_lab,
    compute_pareto_frontier,
    resolve_label_collisions,
)

FONT_SERIF = "Georgia, 'Iowan Old Style', 'Times New Roman', Times, serif"

ARTICLE_CHART_FILENAMES: tuple[str, ...] = (
    "01_overall_score.svg",
    "02_score_vs_cost.svg",
    "03_four_tests_breakdown.svg",
    "04_sixty_second_wait.svg",
    "05_fast_vs_thinking.svg",
    "06_skills_heatmap.svg",
    "07_plan_review_trust.svg",
)

# Clean, human-readable names for non-technical Architecture, Engineering & Construction readers
ARTICLE_NAMES: dict[str, tuple[str, str]] = {
    "gemma-4-31b-it": ("Gemma 4 31B", ""),
    "muse-glimmer-30b": ("Muse Glimmer", "30B"),
    "step3-vl-10b": ("Step3 VL 10B", ""),
    "gemma-4-26b-a4b-it": ("Gemma 4 26B", ""),
    "qwen3.6-35b-a3b-fp8-non-thinking": ("Qwen3.6 35B", "(Fast)"),
    "qwen3.8-27b-non-thinking": ("Qwen3.8 27B", "(Fast)"),
    "glm-4.6v-awq-4bit": ("GLM-4.6V", "(Compact)"),
    "llama-4-scout-w4a16": ("Llama 4 Scout", ""),
    "glm-4.6v-flash": ("GLM-4.6V Flash", ""),
    "qwen3.8-27b-thinking": ("Qwen3.8 27B", "(Thinking)"),
    "ministral-3-14b-reasoning-2512": ("Ministral 3 14B", ""),
    "qwen3.8-27b-fp8": ("Qwen3.8 27B", "(8-bit)"),
    "mimo-v2.6-distill-qwen-9b": ("MiMo 9B", ""),
    "qwen3.6-35b-a3b-fp8-thinking": ("Qwen3.6 35B", "(Thinking)"),
    "inkling-2-mini": ("Inkling 2 Mini", ""),
    "qwen3.5-9b": ("Qwen3.5 9B", ""),
    "internvl3.5-30b-a3b-hf": ("InternVL3.5 30B", ""),
    "kimi-vl-a3b-thinking-2506": ("Kimi VL", ""),
}

# Rich, high-contrast editorial lab colors (all 10 active labs visually distinct)
EDITORIAL_LAB_COLORS: dict[str, str] = {
    "Google": "#2E9E5B",          # Emerald green
    "Meta": "#0081FB",            # Vivid blue
    "Alibaba Qwen": "#F97316",    # Warm orange
    "StepFun": "#06B6D4",         # Crisp cyan
    "Z.ai GLM": "#0D9488",        # Deep teal
    "Mistral": "#EF4444",         # Bright red
    "Xiaomi MiMo": "#DB2777",     # Magenta-berry
    "Thinking Machines": "#4B5563",  # Neutral charcoal slate
    "Shanghai AI Lab": "#7C3AED", # Rich violet
    "Moonshot Kimi": "#1E293B",   # Deep midnight ink
    "OpenBMB": "#EC4899",
    "Baidu": "#D97706",
    "DeepSeek": "#1D4ED8",
}

EDITORIAL_LAB_LABELS: dict[str, str] = {
    "Google": "Google",
    "Meta": "Meta",
    "Alibaba Qwen": "Alibaba",
    "StepFun": "StepFun",
    "Z.ai GLM": "Z.ai",
    "Mistral": "Mistral",
    "Xiaomi MiMo": "Xiaomi",
    "Thinking Machines": "Thinking Machines",
    "Shanghai AI Lab": "InternVL",
    "Moonshot Kimi": "Kimi",
}

LAB_LOGO_SLUG: dict[str, str] = {
    "Google": "google",
    "Meta": "meta",
    "Alibaba Qwen": "qwen",
    "StepFun": "stepfun",
    "Z.ai GLM": "zai",
    "Mistral": "mistral",
    "Xiaomi MiMo": "xiaomi",
    "Thinking Machines": "thinking_machines",
    "Shanghai AI Lab": "internvl",
    "Moonshot Kimi": "kimi",
}

LOGOS_DIR = Path(__file__).resolve().parent / "logos"
_LOGO_DATA_URI_CACHE: dict[str, str | None] = {}


def _get_logo_data_uri(slug: str) -> str | None:
    if slug in _LOGO_DATA_URI_CACHE:
        return _LOGO_DATA_URI_CACHE[slug]
    logo_path = LOGOS_DIR / f"{slug}.png"
    if not logo_path.is_file():
        _LOGO_DATA_URI_CACHE[slug] = None
        return None
    b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    uri = f"data:image/png;base64,{b64}"
    _LOGO_DATA_URI_CACHE[slug] = uri
    return uri


def _lab_logo_slug(m: dict[str, Any]) -> str | None:
    lab = canonical_lab(m.get("lab"), model_id=m.get("model_id"))
    return LAB_LOGO_SLUG.get(lab)


def _model_name_lines(m: dict[str, Any]) -> tuple[str, str]:
    pid = str(m.get("profile_id", ""))
    if pid in ARTICLE_NAMES:
        return ARTICLE_NAMES[pid]
    raw = str(m.get("short_name") or m.get("display_name") or pid)
    return (raw, "")


def _model_name_flat(m: dict[str, Any]) -> str:
    l1, l2 = _model_name_lines(m)
    return f"{l1} {l2}".strip() if l2 else l1


def _lab_color(m: dict[str, Any]) -> str:
    lab = canonical_lab(m.get("lab"), model_id=m.get("model_id"))
    return EDITORIAL_LAB_COLORS.get(lab, "#4B5563")


def _lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> str:
    t = max(0.0, min(1.0, t))
    r = int(round(c1[0] + (c2[0] - c1[0]) * t))
    g = int(round(c1[1] + (c2[1] - c1[1]) * t))
    b = int(round(c1[2] + (c2[2] - c1[2]) * t))
    return f"#{r:02X}{g:02X}{b:02X}"


def _heatmap_color(t: float) -> str:
    """Warm coral-red -> golden amber -> fresh emerald green (high readability)."""
    t = max(0.0, min(1.0, t))
    stops = [
        (0.00, (239, 71, 79)),
        (0.35, (249, 148, 56)),
        (0.55, (239, 196, 52)),
        (0.78, (132, 204, 82)),
        (1.00, (34, 185, 92)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            local = (t - t0) / max(1e-9, t1 - t0)
            return _lerp_rgb(c0, c1, local)
    return _lerp_rgb(stops[-1][1], stops[-1][1], 1.0)


def _rounded_top_bar_path(x: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    if h <= 0.5:
        return f"M {x:.2f},{y + h:.2f} L {x + w:.2f},{y + h:.2f}"
    rr = min(r, w * 0.5, h)
    x2 = x + w
    y2 = y + h
    return (
        f"M {x:.2f},{y2:.2f} "
        f"L {x:.2f},{y + rr:.2f} "
        f"Q {x:.2f},{y:.2f} {x + rr:.2f},{y:.2f} "
        f"L {x2 - rr:.2f},{y:.2f} "
        f"Q {x2:.2f},{y:.2f} {x2:.2f},{y + rr:.2f} "
        f"L {x2:.2f},{y2:.2f} Z"
    )


class EditorialCanvas:
    """Pure-white, borderless editorial SVG builder."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.defs: list[str] = []
        self._defined_logos: set[str] = set()
        self.body: list[str] = []

    def add(self, elem: str) -> None:
        self.body.append(elem)

    def add_def(self, elem: str) -> None:
        self.defs.append(elem)

    def _ensure_logo_symbol(self, slug: str) -> str | None:
        uri = _get_logo_data_uri(slug)
        if not uri:
            return None
        sym_id = f"logo-{slug}"
        if slug not in self._defined_logos:
            self._defined_logos.add(slug)
            self.add_def(
                f'<symbol id="{sym_id}" viewBox="0 0 128 128">'
                f'<image href="{uri}" x="0" y="0" width="128" height="128" preserveAspectRatio="xMidYMid meet"/>'
                f"</symbol>"
            )
        return sym_id

    def add_title(self, x: float, y: float, title: str, subtitle: str, *, size: float = 24.0) -> None:
        self.add(
            f'<text x="{x:.2f}" y="{y:.2f}" class="ed-title" font-size="{size:.1f}">'
            f"{xml_escape(title)}</text>"
        )
        if subtitle:
            self.add(
                f'<text x="{x:.2f}" y="{y + 24.0:.2f}" class="ed-subtitle">'
                f"{xml_escape(subtitle)}</text>"
            )

    def add_watermark(self, x_right: float, y: float, text: str = "AEC Open Bench · 2026") -> None:
        self.add(
            f'<text x="{x_right:.2f}" y="{y:.2f}" text-anchor="end" class="ed-mark">'
            f"{xml_escape(text)}</text>"
        )

    def add_lab_badge(self, cx: float, cy: float, m: dict[str, Any], *, size: float = 21.0) -> None:
        slug = _lab_logo_slug(m)
        sym_id = self._ensure_logo_symbol(slug) if slug else None
        half = size * 0.5
        if sym_id:
            self.add(
                f'<use href="#{sym_id}" x="{cx - half:.2f}" y="{cy - half:.2f}" '
                f'width="{size:.2f}" height="{size:.2f}"/>'
            )
            return
        # Clean circle fallback only for synthetic test labs without a logo asset
        color = _lab_color(m)
        self.add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{half * 0.72:.2f}" fill="{color}"/>')

    def add_angled_model_label(
        self,
        cx: float,
        y_top: float,
        m: dict[str, Any],
        *,
        font_size: float = 11.2,
        angle: float = -44.0,
    ) -> None:
        l1, l2 = _model_name_lines(m)
        if l2:
            self.add(
                f'<g transform="translate({cx:.2f},{y_top:.2f}) rotate({angle:.1f})">'
                f'<text x="0" y="0" text-anchor="end" class="ed-xlabel" font-size="{font_size:.1f}">'
                f"{xml_escape(l1)}</text>"
                f'<text x="0" y="{font_size + 2.5:.1f}" text-anchor="end" class="ed-xlabel-sub" font-size="{font_size - 0.8:.1f}">'
                f"{xml_escape(l2)}</text>"
                f"</g>"
            )
        else:
            self.add(
                f'<g transform="translate({cx:.2f},{y_top + 2.0:.2f}) rotate({angle:.1f})">'
                f'<text x="0" y="0" text-anchor="end" class="ed-xlabel" font-size="{font_size:.1f}">'
                f"{xml_escape(l1)}</text>"
                f"</g>"
            )

    def render(self) -> str:
        defs_block = "<defs>\n" + "\n".join(self.defs) + "\n</defs>" if self.defs else ""
        style = (
            "<style>\n"
            f"  .ed-title {{ font-family: {FONT_SERIF}; font-weight: 400; fill: #111827; letter-spacing: -0.01em; }}\n"
            f"  .ed-subtitle {{ font-family: {FONT_SANS}; font-size: 13px; font-weight: 400; fill: #6B7280; }}\n"
            f"  .ed-subhead {{ font-family: {FONT_SERIF}; font-size: 17.5px; font-weight: 400; fill: #111827; }}\n"
            f"  .ed-mark {{ font-family: {FONT_SERIF}; font-size: 12.5px; font-weight: 400; fill: #6B7280; }}\n"
            f"  .ed-xlabel {{ font-family: {FONT_SANS}; font-weight: 600; fill: #1F2937; }}\n"
            f"  .ed-xlabel-sub {{ font-family: {FONT_SANS}; font-weight: 400; fill: #6B7280; }}\n"
            f"  .ed-axis-title {{ font-family: {FONT_SANS}; font-size: 12.5px; font-weight: 600; fill: #374151; }}\n"
            f"  .ed-tick {{ font-family: {FONT_SANS}; font-size: 11.5px; font-weight: 400; fill: #6B7280; }}\n"
            f"  .ed-legend {{ font-family: {FONT_SANS}; font-size: 12px; font-weight: 500; fill: #374151; }}\n"
            f"  .ed-note {{ font-family: {FONT_SANS}; font-size: 11.5px; font-weight: 400; fill: #6B7280; }}\n"
            f"  .ed-bar-in {{ font-family: {FONT_SANS}; font-size: 12.5px; font-weight: 700; fill: #FFFFFF; }}\n"
            f"  .ed-bar-out {{ font-family: {FONT_SANS}; font-size: 11.5px; font-weight: 700; fill: #1F2937; }}\n"
            f"  .ed-dot-lbl {{ font-family: {FONT_SANS}; font-size: 11.5px; font-weight: 500; fill: #1F2937; }}\n"
            f"  .ed-dot-lbl-bold {{ font-family: {FONT_SANS}; font-size: 12px; font-weight: 700; fill: #111827; }}\n"
            "</style>"
        )
        return (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}">\n'
            f"{style}\n"
            f"{defs_block}\n"
            f'<rect x="0" y="0" width="{self.width}" height="{self.height}" fill="#FFFFFF"/>\n'
            + "\n".join(self.body)
            + "\n</svg>\n"
        )


def _draw_lab_legend(c: EditorialCanvas, models: Sequence[dict[str, Any]], x0: float, y: float) -> None:
    present_labs: list[str] = []
    for m in models:
        lab = canonical_lab(m.get("lab"), model_id=m.get("model_id"))
        if lab not in present_labs:
            present_labs.append(lab)
    lx = x0
    for lab in present_labs:
        col = EDITORIAL_LAB_COLORS.get(lab, "#4B5563")
        lbl = EDITORIAL_LAB_LABELS.get(lab, lab)
        c.add(f'<circle cx="{lx + 4.5:.1f}" cy="{y - 3.8:.1f}" r="4.5" fill="{col}"/>')
        c.add(f'<text x="{lx + 13:.1f}" y="{y + 0.5:.1f}" class="ed-legend">{xml_escape(lbl)}</text>')
        lx += 27.0 + len(lbl) * 7.0


# ---------------------------------------------------------------------------
# Chart 01: Overall Architecture & Construction Score (Clean Standalone Vertical Bars)
# ---------------------------------------------------------------------------

def chart_01_overall_score(warehouse: dict[str, Any]) -> str:
    models = sorted(
        warehouse["models"],
        key=lambda m: float(m["intelligence"]["aec_index_macro"] or 0.0),
        reverse=True,
    )
    W, H = 1200, 610
    c = EditorialCanvas(W, H)

    c.add_title(
        40,
        44,
        "Overall Architecture & Construction Score",
        "Average across Spatial & Drawing Q&A, Floorplan Counting, and Multi-Step Plan Review (0–100 · Higher is better)",
        size=24.0,
    )
    _draw_lab_legend(c, models, 40.0, 98.0)
    c.add_watermark(W - 40, 44)

    x0, y0, width, height = 68.0, 128.0, W - 108.0, 286.0
    base_y = y0 + height
    y_max = 45.0

    for gv in (0, 10, 20, 30, 40):
        gy = base_y - (gv / y_max) * height
        if gv > 0:
            c.add(
                f'<line x1="{x0:.2f}" y1="{gy:.2f}" x2="{x0 + width:.2f}" y2="{gy:.2f}" '
                f'stroke="#E5E7EB" stroke-width="1" stroke-dasharray="2.5,3.5"/>'
            )
        c.add(
            f'<text x="{x0 - 10:.2f}" y="{gy + 4.5:.2f}" text-anchor="end" '
            f'font-family="{FONT_SANS}" font-size="12" font-weight="500" fill="#6B7280">{gv}</text>'
        )
    c.add(
        f'<text transform="translate(24,{y0 + height * 0.5:.2f}) rotate(-90)" text-anchor="middle" '
        f'class="ed-axis-title">Score (0–100)</text>'
    )
    c.add(f'<line x1="{x0:.2f}" y1="{base_y:.2f}" x2="{x0 + width:.2f}" y2="{base_y:.2f}" stroke="#D1D5DB" stroke-width="1"/>')

    n = len(models)
    slot_w = width / n
    bar_w = min(45.0, slot_w * 0.72)

    for i, m in enumerate(models):
        val = float(m["intelligence"]["aec_index_macro"] or 0.0)
        cx = x0 + (i + 0.5) * slot_w
        bx = cx - bar_w * 0.5
        bh = (min(y_max, max(0.0, val)) / y_max) * height
        by = base_y - bh
        col = _lab_color(m)

        c.add(f'<path d="{_rounded_top_bar_path(bx, by, bar_w, bh, r=5.0)}" fill="{col}"/>')
        c.add(
            f'<text x="{cx:.2f}" y="{by + bh * 0.5 + 4.5:.2f}" text-anchor="middle" '
            f'class="ed-bar-in" font-size="13.5">{int(round(val))}</text>'
        )
        c.add_lab_badge(cx, base_y + 17.0, m, size=22.0)
        c.add_angled_model_label(cx + 6.0, base_y + 38.0, m, font_size=12.4, angle=-45.0)

    c.add(
        f'<text x="40" y="{H - 18}" font-family="{FONT_SANS}" font-size="12.8" fill="#6B7280">'
        f"Note: 18 open-weight models finished all tests on one rented cloud server; 3 more could not run reliably (see Technical Report).</text>"
    )
    return c.render()


# ---------------------------------------------------------------------------
# Chart 02: Overall Score vs. Estimated Cost per 100 Drawing Tasks (Spacious Standalone)
# ---------------------------------------------------------------------------

def chart_02_score_vs_cost(warehouse: dict[str, Any]) -> str:
    models = sorted(
        warehouse["models"],
        key=lambda m: float(m["intelligence"]["aec_index_macro"] or 0.0),
        reverse=True,
    )
    W, H = 1200, 660
    c = EditorialCanvas(W, H)

    c.add_title(
        40,
        44,
        "Overall Score vs. Estimated Cost per 100 Drawing Tasks",
        "Self-hosted on one rented cloud server ($4.15/hr on demand at 50% use; 3-year reserved cuts every cost by 63%)",
        size=24.0,
    )
    c.add_watermark(W - 40, 44)

    ly1 = 98.0
    c.add(
        f'<rect x="40" y="{ly1 - 10:.1f}" width="14" height="13" rx="2" '
        f'fill="#E4F7E7" stroke="#A7E3B2" stroke-width="1"/>'
    )
    c.add(f'<text x="60" y="{ly1 + 1:.1f}" class="ed-legend">Best value zone (higher score, lower cost)</text>')
    c.add(
        f'<line x1="342" y1="{ly1 - 3.5:.1f}" x2="374" y2="{ly1 - 3.5:.1f}" '
        f'stroke="#1F2937" stroke-width="2" stroke-dasharray="2.5,4.0"/>'
    )
    c.add(f'<text x="382" y="{ly1 + 1:.1f}" class="ed-legend">Best-value frontier (highest score for the cost)</text>')

    ly2 = 124.0
    _draw_lab_legend(c, models, 40.0, ly2)

    px, py, pw, ph = 84.0, 148.0, W - 128.0, 434.0
    x_min, x_max = 0.86, 13.8
    y_min, y_max = 15.0, 44.5

    def sx(v: float) -> float:
        return px + (math.log10(max(x_min, v)) - math.log10(x_min)) / (
            math.log10(x_max) - math.log10(x_min)
        ) * pw

    def sy(v: float) -> float:
        return py + ph - ((v - y_min) / (y_max - y_min)) * ph

    mid_x = sx(4.8)
    mid_y = sy(29.0)
    c.add(f'<rect x="{px:.2f}" y="{py:.2f}" width="{mid_x - px:.2f}" height="{mid_y - py:.2f}" fill="#E6F8E8"/>')
    c.add(
        f'<rect x="{mid_x:.2f}" y="{mid_y:.2f}" width="{px + pw - mid_x:.2f}" '
        f'height="{py + ph - mid_y:.2f}" fill="#F9FAFB"/>'
    )

    for yv in (15, 20, 25, 30, 35, 40):
        gy = sy(yv)
        c.add(
            f'<line x1="{px:.2f}" y1="{gy:.2f}" x2="{px + pw:.2f}" y2="{gy:.2f}" '
            f'stroke="#E5E7EB" stroke-width="0.9" stroke-opacity="0.75"/>'
        )
        c.add(f'<text x="{px - 12:.2f}" y="{gy + 4:.2f}" text-anchor="end" class="ed-tick">{yv}</text>')

    for xv in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        gx = sx(xv)
        c.add(f'<line x1="{gx:.2f}" y1="{py + ph:.2f}" x2="{gx:.2f}" y2="{py + ph + 5:.2f}" stroke="#9CA3AF" stroke-width="1"/>')
        lbl = f"${xv:g}" if xv != 1.5 else "$1.50"
        c.add(f'<text x="{gx:.2f}" y="{py + ph + 21:.2f}" text-anchor="middle" class="ed-tick">{lbl}</text>')

    c.add(
        f'<text x="{px + pw * 0.5:.2f}" y="{py + ph + 48:.2f}" text-anchor="middle" class="ed-axis-title">'
        f"Estimated Cost per 100 Drawing Tasks (USD, On-Demand Rented Cloud Server)</text>"
    )
    c.add(
        f'<text transform="translate(30,{py + ph * 0.5:.2f}) rotate(-90)" text-anchor="middle" class="ed-axis-title">'
        f"Overall Score (0–100)</text>"
    )

    pts = []
    for m in models:
        xv = m["economics"].get("headline_cost_per_100_payg_u50")
        yv = m["intelligence"].get("aec_index_macro")
        if xv is None or yv is None:
            continue
        pts.append({"id": m["profile_id"], "x": float(xv), "y": float(yv), "m": m})

    frontier = compute_pareto_frontier(pts, minimize_x=True, maximize_y=True)
    frontier_ids = {p["id"] for p in frontier}
    if len(frontier) >= 2:
        d_str = " ".join(f"{'M' if i == 0 else 'L'} {sx(p['x']):.2f},{sy(p['y']):.2f}" for i, p in enumerate(frontier))
        c.add(f'<path d="{d_str}" fill="none" stroke="#1F2937" stroke-width="2.1" stroke-dasharray="2.5,4.5"/>')

    for p in pts:
        cx, cy = sx(p["x"]), sy(p["y"])
        col = _lab_color(p["m"])
        r = 7.4 if p["id"] in frontier_ids else 6.2
        c.add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.6"/>')

    # Clean direct placement around dots (minimal leader lines, zero clutter around $5-$8!)
    curated: dict[str, tuple[float, float, str, bool]] = {
        "gemma-4-31b-it": (12.0, 4.0, "start", False),
        "muse-glimmer-30b": (-12.0, -12.0, "end", False),
        "step3-vl-10b": (-10.0, -14.0, "end", False),
        "qwen3.6-35b-a3b-fp8-non-thinking": (-4.0, -16.0, "start", False),
        "internvl3.5-30b-a3b-hf": (12.0, 4.0, "start", False),
        "kimi-vl-a3b-thinking-2506": (12.0, 4.0, "start", False),
        "llama-4-scout-w4a16": (12.0, 4.0, "start", False),
        "gemma-4-26b-a4b-it": (12.0, 4.0, "start", False),
        "qwen3.8-27b-non-thinking": (-10.0, -14.0, "end", False),
        "glm-4.6v-awq-4bit": (12.0, 4.0, "start", False),
        "qwen3.8-27b-thinking": (-12.0, 18.0, "end", False),
        "qwen3.8-27b-fp8": (-4.0, 22.0, "middle", False),
        "ministral-3-14b-reasoning-2512": (-12.0, 8.0, "end", False),
        "glm-4.6v-flash": (-10.0, -14.0, "end", False),
        "mimo-v2.6-distill-qwen-9b": (12.0, -4.0, "start", False),
        "qwen3.6-35b-a3b-fp8-thinking": (-12.0, -2.0, "end", False),
        "qwen3.5-9b": (-12.0, 18.0, "end", False),
        "inkling-2-mini": (12.0, 6.0, "start", False),
    }

    fallback_specs: list[LabelSpec] = []
    for p in pts:
        pid = p["id"]
        name = _model_name_flat(p["m"])
        is_f = pid in frontier_ids
        ax, ay = sx(p["x"]), sy(p["y"])
        if pid in curated:
            dx, dy, anchor, leader = curated[pid]
            tx = max(px + 8.0, min(px + pw - 8.0, ax + dx))
            ty = max(py + 16.0, min(py + ph - 8.0, ay + dy))
            if leader:
                c.add(
                    f'<line x1="{ax:.2f}" y1="{ay:.2f}" x2="{tx - (4.0 if anchor == "start" else -4.0 if anchor == "end" else 0.0):.2f}" '
                    f'y2="{ty - 4.0:.2f}" stroke="#9CA3AF" stroke-width="1.0" stroke-opacity="0.75"/>'
                )
            cls = "ed-dot-lbl-bold" if is_f else "ed-dot-lbl"
            c.add(
                f'<text x="{tx:.2f}" y="{ty:.2f}" text-anchor="{anchor}" class="{cls}" '
                f'paint-order="stroke" stroke="#FFFFFF" stroke-width="4.0" stroke-linejoin="round">'
                f"{xml_escape(name)}</text>"
            )
        else:
            fallback_specs.append(
                LabelSpec(id=pid, anchor_x=ax, anchor_y=ay, text=name, font_size=11.5, priority=2.0 if is_f else 1.0, marker_radius=9.5)
            )
    if fallback_specs:
        for pl in resolve_label_collisions(fallback_specs, bounds=(px + 8, py + 8, px + pw - 8, py + ph - 8), padding=5.0):
            cls = "ed-dot-lbl-bold" if pl.spec.id in frontier_ids else "ed-dot-lbl"
            c.add(
                f'<text x="{pl.x + 2:.2f}" y="{pl.y + pl.height - 4:.2f}" class="{cls}" '
                f'paint-order="stroke" stroke="#FFFFFF" stroke-width="4.0" stroke-linejoin="round">'
                f"{xml_escape(pl.spec.text)}</text>"
            )

    c.add(
        f'<text x="40" y="{H - 12}" font-family="{FONT_SANS}" font-size="11.5" fill="#6B7280">'
        f"Note: Estimates raw rented server time from replayed multi-step sessions (standardized synthetic 6-turn sessions for 3 models without PDF tools).</text>"
    )
    return c.render()
# ---------------------------------------------------------------------------

def chart_03_four_tests_breakdown(warehouse: dict[str, Any]) -> str:
    W, H = 1200, 1005
    c = EditorialCanvas(W, H)

    c.add_title(
        40,
        44,
        "Top Performers on Each Architecture & Construction Test",
        "Top 10 models per test (of 18 tested) · Horizontal layout for easy scanning · Higher is better",
        size=24.0,
    )
    c.add_watermark(W - 40, 44)

    models_all = list(warehouse["models"])
    panels = [
        (
            "Spatial & Drawing Q&A",
            "Reading 3D building layouts, floorplans, and visual routes",
            lambda m: float(m["intelligence"]["pillars"]["archsibench"]["macro"] or 0.0),
            100.0,
            10,
            None,
        ),
        (
            "Floorplan Element Counting",
            "Counting exact doors, windows, rooms, bedrooms, and toilets",
            lambda m: float(m["intelligence"]["pillars"]["aecv_uc1"]["macro"] or 0.0),
            100.0,
            10,
            None,
        ),
        (
            "Brand-New Unseen Floorplans",
            "Measuring room distances and clear paths on freshly drawn plans",
            lambda m: float(m["anti_benchmaxing"]["acc_heldout_img"] or 0.0),
            100.0,
            10,
            None,
        ),
        (
            "Multi-Step Construction Plan Review",
            "Inspecting full construction PDFs for errors (zoomed 0%–20% scale; max 8.4%)",
            lambda m: float(m["intelligence"]["pillars"]["nomic_aec"]["macro"] or 0.0),
            20.0,
            10,
            "Highest mean partial-credit score is 8.4%; 5 profiles scored 0% (3 could not inspect PDF files).",
        ),
    ]

    x_starts = (40.0, 622.0)
    y_starts = (108.0, 544.0)
    panel_w = 538.0

    for idx, (title, sub, getter, vmax, top_k, panel_note) in enumerate(panels):
        col = idx % 2
        row = idx // 2
        px = x_starts[col]
        py = y_starts[row]

        c.add(f'<text x="{px:.1f}" y="{py:.1f}" class="ed-subhead">{xml_escape(title)}</text>')
        c.add(f'<text x="{px:.1f}" y="{py + 20:.1f}" font-family="{FONT_SANS}" font-size="12.5" fill="#6B7280">{xml_escape(sub)}</text>')

        ordered = sorted(models_all, key=getter, reverse=True)[:top_k]
        label_w = 198.0
        val_w = 48.0
        bar_x = px + label_w
        bar_max_w = panel_w - label_w - val_w
        row_step = 33.0
        start_y = py + 38.0

        ticks = (0, 10, 20) if vmax == 20.0 else (0, 50, 100)
        for tick in ticks[1:]:
            tx = bar_x + (tick / vmax) * bar_max_w
            c.add(
                f'<line x1="{tx:.1f}" y1="{start_y - 2:.1f}" x2="{tx:.1f}" y2="{start_y + top_k * row_step - 6:.1f}" '
                f'stroke="#E5E7EB" stroke-width="0.9" stroke-dasharray="2,3"/>'
            )

        for r_i, m in enumerate(ordered):
            ry = start_y + r_i * row_step
            val = getter(m)
            name = _model_name_flat(m)
            bar_col = _lab_color(m)

            c.add_lab_badge(px + 10.0, ry + 11.5, m, size=18.5)
            c.add(
                f'<text x="{px + 27.0:.1f}" y="{ry + 16.0:.1f}" font-family="{FONT_SANS}" '
                f'font-size="13" font-weight="600" fill="#1F2937">{xml_escape(name)}</text>'
            )
            c.add(
                f'<rect x="{bar_x:.1f}" y="{ry + 2.0:.1f}" width="{bar_max_w:.1f}" height="19.0" '
                f'rx="4" fill="#F3F4F6"/>'
            )
            bw = max(3.0 if val > 0 else 0.0, (min(vmax, max(0.0, val)) / vmax) * bar_max_w)
            if bw > 0:
                c.add(f'<rect x="{bar_x:.1f}" y="{ry + 2.0:.1f}" width="{bw:.1f}" height="19.0" rx="4" fill="{bar_col}"/>')
            c.add(
                f'<text x="{bar_x + bar_max_w + 10.0:.1f}" y="{ry + 16.0:.1f}" font-family="{FONT_SANS}" '
                f'font-size="13" font-weight="700" fill="#111827">{int(round(val))}%</text>'
            )

        axis_y = start_y + top_k * row_step + 10.0
        for tick in ticks:
            tx = bar_x + (tick / vmax) * bar_max_w
            c.add(f'<text x="{tx:.1f}" y="{axis_y:.1f}" text-anchor="middle" class="ed-tick">{tick}%</text>')
        if panel_note:
            c.add(
                f'<text x="{px:.1f}" y="{axis_y + 24:.1f}" font-family="{FONT_SANS}" '
                f'font-size="12.8" font-weight="500" fill="#4B5563">{xml_escape(panel_note)}</text>'
            )

    c.add(f'<line x1="600" y1="100" x2="600" y2="{H - 28}" stroke="#E5E7EB" stroke-width="1"/>')
    c.add(f'<line x1="40" y1="512" x2="{W - 40}" y2="512" stroke="#E5E7EB" stroke-width="1"/>')
    return c.render()


# ---------------------------------------------------------------------------
# Chart 04: What Happens When an Architect Will Only Wait 60 Seconds
# ---------------------------------------------------------------------------

def chart_04_sixty_second_wait(warehouse: dict[str, Any]) -> str:
    models = sorted(
        warehouse["models"],
        key=lambda m: float(m["budget_audit"]["studio_budget_score"] or 0.0),
        reverse=True,
    )
    W, H = 1200, 620
    c = EditorialCanvas(W, H)

    c.add_title(
        40,
        44,
        "What Happens Under a 60-Second Studio Wait Limit",
        "Colored bar = modeled score with a 60-second single-sheet cap · Gray bar behind = baseline (no 60s cap) · Red = points lost",
        size=24.0,
    )
    c.add_watermark(W - 40, 44)

    ly = 100.0
    c.add(f'<rect x="40" y="{ly - 10}" width="5" height="12" rx="1" fill="#F97316"/>')
    c.add(f'<rect x="45.5" y="{ly - 10}" width="5" height="12" rx="1" fill="#2E9E5B"/>')
    c.add(f'<rect x="51" y="{ly - 10}" width="5" height="12" rx="1" fill="#0081FB"/>')
    c.add(f'<text x="64" y="{ly}" class="ed-legend">Modeled 60s studio score (colored by lab)</text>')
    c.add(f'<rect x="336" y="{ly - 10}" width="14" height="12" rx="2" fill="#E5E7EB" stroke="#CBD5E1" stroke-width="1"/>')
    c.add(f'<text x="356" y="{ly}" class="ed-legend">Baseline score (no 60s single-sheet cap)</text>')
    c.add(f'<text x="626" y="{ly}" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="#DC2626">−24</text>')
    c.add(f'<text x="654" y="{ly}" class="ed-legend">= points lost under 60s cap</text>')

    x0, y0, width, height = 68.0, 134.0, W - 108.0, 286.0
    base_y = y0 + height
    y_max = 46.0

    for gv in (0, 10, 20, 30, 40):
        gy = base_y - (gv / y_max) * height
        if gv > 0:
            c.add(
                f'<line x1="{x0:.2f}" y1="{gy:.2f}" x2="{x0 + width:.2f}" y2="{gy:.2f}" '
                f'stroke="#E5E7EB" stroke-width="1" stroke-dasharray="2.5,3.5"/>'
            )
        c.add(
            f'<text x="{x0 - 10:.2f}" y="{gy + 4.5:.2f}" text-anchor="end" '
            f'font-family="{FONT_SANS}" font-size="12" font-weight="500" fill="#6B7280">{gv}</text>'
        )
    c.add(
        f'<text transform="translate(24,{y0 + height * 0.5:.2f}) rotate(-90)" text-anchor="middle" '
        f'class="ed-axis-title">Score (0–100)</text>'
    )
    c.add(f'<line x1="{x0:.2f}" y1="{base_y:.2f}" x2="{x0 + width:.2f}" y2="{base_y:.2f}" stroke="#D1D5DB" stroke-width="1"/>')

    n = len(models)
    slot_w = width / n
    bar_w = min(45.0, slot_w * 0.72)

    for i, m in enumerate(models):
        cx = x0 + (i + 0.5) * slot_w
        bx = cx - bar_w * 0.5
        uncapped = float(m["intelligence"]["aec_index_macro"] or 0.0)
        s60 = float(m["budget_audit"]["studio_budget_score"] or 0.0)
        col = _lab_color(m)

        uh = (min(y_max, uncapped) / y_max) * height
        uy = base_y - uh
        if uncapped - s60 >= 0.5:
            c.add(
                f'<path d="{_rounded_top_bar_path(bx, uy, bar_w, uh, r=5.0)}" '
                f'fill="#E5E7EB" stroke="#CBD5E1" stroke-width="1"/>'
            )
            c.add(
                f'<text x="{cx:.2f}" y="{uy - 7.0:.2f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="#6B7280">'
                f"{int(round(uncapped))}</text>"
            )

        sh = (min(y_max, s60) / y_max) * height
        sy_top = base_y - sh
        c.add(f'<path d="{_rounded_top_bar_path(bx, sy_top, bar_w, sh, r=5.0)}" fill="{col}"/>')

        gap_h = sy_top - uy
        drop_pts = int(round(uncapped - s60))
        if drop_pts >= 8 and gap_h >= 28.0:
            c.add(
                f'<text x="{cx:.2f}" y="{uy + gap_h * 0.5 + 4.0:.2f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#DC2626">'
                f"−{drop_pts}</text>"
            )

        if sh >= 32.0:
            c.add(
                f'<text x="{cx:.2f}" y="{sy_top + sh * 0.5 + 4.5:.2f}" text-anchor="middle" '
                f'class="ed-bar-in" font-size="13">{int(round(s60))}</text>'
            )
        else:
            c.add(
                f'<text x="{cx:.2f}" y="{sy_top - 6.0:.2f}" text-anchor="middle" '
                f'class="ed-bar-out" font-size="12">{int(round(s60))}</text>'
            )

        c.add_lab_badge(cx, base_y + 17.0, m, size=22.0)
        c.add_angled_model_label(cx + 6.0, base_y + 38.0, m, font_size=12.4, angle=-45.0)

    return c.render()


# ---------------------------------------------------------------------------
# Chart 05: Fast Direct Mode vs. Step-by-Step Thinking Mode
# ---------------------------------------------------------------------------

def chart_05_fast_vs_thinking(warehouse: dict[str, Any]) -> str:
    by_id = {m["profile_id"]: m for m in warehouse["models"]}
    pairs = [
        ("Qwen3.6 35B", by_id.get("qwen3.6-35b-a3b-fp8-non-thinking"), by_id.get("qwen3.6-35b-a3b-fp8-thinking")),
        ("Qwen3.8 27B", by_id.get("qwen3.8-27b-non-thinking"), by_id.get("qwen3.8-27b-thinking")),
    ]
    W, H = 1200, 510
    c = EditorialCanvas(W, H)

    c.add_title(
        40,
        44,
        "Fast Direct Mode vs. Step-by-Step Thinking Mode",
        "Same two AI models tested with quick direct answers vs. long step-by-step reasoning · One setting does not fit every task",
        size=24.0,
    )
    c.add_watermark(W - 40, 44)

    fast_col = "#0EA5E9"
    thk_col = "#6366F1"

    ly = 100.0
    c.add(f'<rect x="40" y="{ly - 10}" width="14" height="12" rx="2" fill="{fast_col}"/>')
    c.add(f'<text x="60" y="{ly}" class="ed-legend">Fast Direct Mode (answers right away)</text>')
    c.add(f'<rect x="332" y="{ly - 10}" width="14" height="12" rx="2" fill="{thk_col}"/>')
    c.add(f'<text x="352" y="{ly}" class="ed-legend">Step-by-Step Mode (takes extra steps before answering)</text>')

    panels = [
        (
            "Counting Doors, Windows & Rooms",
            "Long reasoning makes models second-guess counts and run out of space",
            lambda m: float(m["intelligence"]["pillars"]["aecv_uc1"]["macro"] or 0.0),
            62.0,
            (20, 40, 60),
        ),
        (
            "Measuring Brand-New Floorplans",
            "Step-by-step work helps models calculate exact room distances and paths",
            lambda m: float(m["anti_benchmaxing"]["acc_heldout_img"] or 0.0),
            98.0,
            (20, 40, 60, 80),
        ),
    ]

    pw = 516.0
    ph = 240.0
    base_y = 428.0
    xs = (58.0, 626.0)

    for pidx, (ptitle, psub, getter, ymax, gticks) in enumerate(panels):
        px = xs[pidx]
        c.add(f'<text x="{px:.1f}" y="148" class="ed-subhead">{xml_escape(ptitle)}</text>')
        c.add(f'<text x="{px:.1f}" y="168" class="ed-note">{xml_escape(psub)}</text>')

        for gv in gticks:
            gy = base_y - (gv / ymax) * ph
            c.add(
                f'<line x1="{px:.1f}" y1="{gy:.1f}" x2="{px + pw:.1f}" y2="{gy:.1f}" '
                f'stroke="#E5E7EB" stroke-width="1" stroke-dasharray="2.5,3.5"/>'
            )
            c.add(f'<text x="{px - 10:.1f}" y="{gy + 4:.1f}" text-anchor="end" class="ed-tick">{gv}%</text>')
        c.add(f'<line x1="{px:.1f}" y1="{base_y:.1f}" x2="{px + pw:.1f}" y2="{base_y:.1f}" stroke="#D1D5DB" stroke-width="1"/>')

        group_w = pw / max(1, len(pairs))
        bar_w = 72.0
        gap = 18.0
        for g_i, (label, m_fast, m_thk) in enumerate(pairs):
            if not m_fast or not m_thk:
                continue
            gx_center = px + (g_i + 0.5) * group_w
            v_fast = getter(m_fast)
            v_thk = getter(m_thk)

            x_fast = gx_center - gap * 0.5 - bar_w
            x_thk = gx_center + gap * 0.5
            h_fast = (v_fast / ymax) * ph
            h_thk = (v_thk / ymax) * ph

            c.add(f'<path d="{_rounded_top_bar_path(x_fast, base_y - h_fast, bar_w, h_fast, r=5.0)}" fill="{fast_col}"/>')
            c.add(f'<path d="{_rounded_top_bar_path(x_thk, base_y - h_thk, bar_w, h_thk, r=5.0)}" fill="{thk_col}"/>')

            c.add(
                f'<text x="{x_fast + bar_w * 0.5:.1f}" y="{base_y - h_fast - 8:.1f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="14.5" font-weight="700" fill="#0369A1">{int(round(v_fast))}%</text>'
            )
            c.add(
                f'<text x="{x_thk + bar_w * 0.5:.1f}" y="{base_y - h_thk - 8:.1f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="14.5" font-weight="700" fill="#4338CA">{int(round(v_thk))}%</text>'
            )
            c.add(
                f'<text x="{x_fast + bar_w * 0.5:.1f}" y="{base_y - 12:.1f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="#FFFFFF">Fast</text>'
            )
            c.add(
                f'<text x="{x_thk + bar_w * 0.5:.1f}" y="{base_y - 12:.1f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="#FFFFFF">Thinking</text>'
            )

            diff = int(round(v_fast - v_thk))
            winner_txt = f"Fast +{diff} pts" if diff > 0 else f"Thinking +{-diff} pts"
            pill_bg = "#E0F2FE" if diff > 0 else "#EEF2FF"
            pill_fg = "#0369A1" if diff > 0 else "#4338CA"
            top_y = base_y - max(h_fast, h_thk) - 46.0
            pill_w = 114.0
            c.add(
                f'<rect x="{gx_center - pill_w * 0.5:.1f}" y="{top_y:.1f}" width="{pill_w:.1f}" height="24" '
                f'rx="12" fill="{pill_bg}"/>'
            )
            c.add(
                f'<text x="{gx_center:.1f}" y="{top_y + 16:.1f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="{pill_fg}">'
                f"{xml_escape(winner_txt)}</text>"
            )
            c.add_lab_badge(gx_center - 56.0, base_y + 21.0, m_fast, size=20.0)
            c.add(
                f'<text x="{gx_center + 8.0:.1f}" y="{base_y + 26:.1f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="#111827">'
                f"{xml_escape(label)}</text>"
            )

    return c.render()


# ---------------------------------------------------------------------------
# Chart 06: Horizontal 18×7 Skills Matrix (Zero Diagonal Text — Mobile-Friendly!)
# ---------------------------------------------------------------------------

def chart_06_skills_heatmap(warehouse: dict[str, Any]) -> str:
    models = sorted(
        warehouse["models"],
        key=lambda m: float(m["intelligence"]["aec_index_macro"] or 0.0),
        reverse=True,
    )
    W, H = 1200, 910
    c = EditorialCanvas(W, H)

    c.add_title(
        40,
        44,
        "Strengths and Blind Spots Across Architecture Skills",
        "All 18 models sorted top to bottom by overall score · Colors compare models within each column (lowest to highest in that skill)",
        size=24.0,
    )
    c.add_watermark(W - 40, 44)

    c.add_def(
        '<linearGradient id="hmScaleH" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#EF474F"/>'
        '<stop offset="35%" stop-color="#F99438"/>'
        '<stop offset="55%" stop-color="#EFC434"/>'
        '<stop offset="78%" stop-color="#84CC52"/>'
        '<stop offset="100%" stop-color="#22B95C"/>'
        "</linearGradient>"
    )
    bar_x, bar_y, bar_w = 510.0, 92.0, 260.0
    c.add(f'<text x="{bar_x - 12:.1f}" y="{bar_y + 11:.1f}" text-anchor="end" class="ed-note">Lowest in column</text>')
    c.add(f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_w:.1f}" height="14" rx="3" fill="url(#hmScaleH)"/>')
    c.add(f'<text x="{bar_x + bar_w + 12:.1f}" y="{bar_y + 11:.1f}" text-anchor="start" class="ed-note">Highest in column</text>')

    cols: list[tuple[str, str, Any]] = [
        ("Understanding", "3D Views", lambda m: m["diagnostics"]["archsi_dimensions"].get("Transformation")),
        ("Wayfinding", "& Routes", lambda m: m["diagnostics"]["archsi_dimensions"].get("Navigation")),
        ("Reading Plan", "Details", lambda m: m["diagnostics"]["archsi_dimensions"].get("Perception")),
        ("Room", "Layout", lambda m: m["diagnostics"]["archsi_dimensions"].get("Configuration")),
        ("Spatial", "Logic", lambda m: m["diagnostics"]["archsi_dimensions"].get("Reasoning")),
        ("Floorplan", "Counting", lambda m: m["intelligence"]["pillars"]["aecv_uc1"].get("macro")),
        ("Brand-New", "Floorplans", lambda m: m["anti_benchmaxing"].get("acc_heldout_img")),
    ]

    grid_x = 272.0
    header_y = 136.0
    grid_y = 168.0
    grid_w = W - grid_x - 36.0
    col_w = grid_w / len(cols)
    row_h = 38.0

    col_stats: list[tuple[float, float]] = []
    for _, _, getter in cols:
        vals = [float(getter(m)) for m in models if getter(m) is not None and math.isfinite(float(getter(m)))]
        col_stats.append((min(vals) if vals else 0.0, max(vals) if vals else 100.0))

    for c_i, (h1, h2, _) in enumerate(cols):
        cx = grid_x + (c_i + 0.5) * col_w
        c.add(
            f'<text x="{cx:.1f}" y="{header_y:.1f}" text-anchor="middle" '
            f'font-family="{FONT_SANS}" font-size="12.8" font-weight="700" fill="#1F2937">{xml_escape(h1)}</text>'
        )
        c.add(
            f'<text x="{cx:.1f}" y="{header_y + 16:.1f}" text-anchor="middle" '
            f'font-family="{FONT_SANS}" font-size="12" font-weight="500" fill="#6B7280">{xml_escape(h2)}</text>'
        )

    for r_i, m in enumerate(models):
        ry = grid_y + r_i * row_h
        name = _model_name_flat(m)
        c.add(
            f'<text x="42" y="{ry + row_h * 0.5 + 4.5:.1f}" font-family="{FONT_SANS}" '
            f'font-size="12" font-weight="500" fill="#9CA3AF">{r_i + 1}</text>'
        )
        c.add_lab_badge(76.0, ry + row_h * 0.5, m, size=20.0)
        c.add(
            f'<text x="95" y="{ry + row_h * 0.5 + 4.5:.1f}" font-family="{FONT_SANS}" '
            f'font-size="13.8" font-weight="600" fill="#1F2937">{xml_escape(name)}</text>'
        )

        for c_i, (_, _, getter) in enumerate(cols):
            val = getter(m)
            cx = grid_x + c_i * col_w
            vmin, vmax = col_stats[c_i]
            span = max(1e-6, vmax - vmin)
            if val is None or not math.isfinite(float(val)):
                fill = "#F3F4F6"
                txt = "—"
            else:
                fv = float(val)
                fill = _heatmap_color((fv - vmin) / span)
                txt = f"{int(round(fv))}%"
            c.add(
                f'<rect x="{cx + 2.0:.2f}" y="{ry + 2.0:.2f}" width="{col_w - 4.0:.2f}" '
                f'height="{row_h - 4.0:.2f}" rx="4" fill="{fill}"/>'
            )
            c.add(
                f'<text x="{cx + col_w * 0.5:.2f}" y="{ry + row_h * 0.5 + 5.0:.2f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="#111827">{txt}</text>'
            )

    c.add(
        f'<text x="40" y="{H - 20}" font-family="{FONT_SANS}" font-size="13" fill="#4B5563">'
        f"Note: Each column uses its own color scale so you can spot the best and worst models within each skill. Do not compare colors across columns.</text>"
    )
    return c.render()


# ---------------------------------------------------------------------------
# Chart 07: Plan-Review Trust — False Alarms & Newly Edited Errors Caught
# ---------------------------------------------------------------------------

def chart_07_plan_review_trust(warehouse: dict[str, Any]) -> str:
    W, H = 1200, 510
    c = EditorialCanvas(W, H)

    c.add_title(
        40,
        44,
        "False Alarms vs. Newly Found Errors on Construction Drawings",
        "Left: errors wrongly reported on error-free drawings (lower is better) · Right: newly edited sheet errors found (higher is better)",
        size=24.0,
    )
    c.add_watermark(W - 40, 44)

    models_all = list(warehouse["models"])

    clean_models = [
        m
        for m in models_all
        if m["anti_benchmaxing"].get("fpr_clean") is not None
        and (m["anti_benchmaxing"].get("clean_sheet_total") or 0) > 0
    ]
    clean_models.sort(
        key=lambda m: (
            float(m["anti_benchmaxing"]["fpr_clean"]),
            int(m["anti_benchmaxing"].get("clean_sheet_total") or 0),
        ),
        reverse=True,
    )

    fresh_models = [
        m
        for m in models_all
        if (m["anti_benchmaxing"].get("fresh_defect_recall") or 0.0) > 0.0
    ]
    fresh_models.sort(
        key=lambda m: float(m["anti_benchmaxing"]["fresh_defect_recall"] or 0.0),
        reverse=True,
    )

    lx0, ly0, lw = 40.0, 114.0, 542.0
    c.add(f'<text x="{lx0:.1f}" y="{ly0:.1f}" class="ed-subhead">False Alarms on Error-Free Drawings</text>')
    c.add(
        f'<text x="{lx0:.1f}" y="{ly0 + 19:.1f}" class="ed-note">'
        f"Share of finished clean drawings where the AI still reported a fake error · Lower is better</text>"
    )

    bar_x = lx0 + 198.0
    bar_max_w = lw - 314.0
    row_step = 44.0
    start_y = ly0 + 46.0

    for tick_pct in (0, 50, 100):
        tx = bar_x + (tick_pct / 100.0) * bar_max_w
        c.add(
            f'<text x="{tx:.1f}" y="{start_y + len(clean_models) * row_step + 14:.1f}" '
            f'text-anchor="middle" class="ed-tick">{tick_pct}%</text>'
        )

    for i, m in enumerate(clean_models):
        ry = start_y + i * row_step
        fpr = float(m["anti_benchmaxing"]["fpr_clean"])
        fp_n = int(m["anti_benchmaxing"].get("clean_sheet_fp") or 0)
        tot_n = int(m["anti_benchmaxing"].get("clean_sheet_total") or 0)
        name = _model_name_flat(m)
        fill = "#22B95C" if fpr == 0.0 else "#EF4444"

        c.add_lab_badge(lx0 + 10.0, ry + 13.0, m, size=18.0)
        c.add(
            f'<text x="{lx0 + 27.0:.1f}" y="{ry + 17.0:.1f}" font-family="{FONT_SANS}" '
            f'font-size="12" font-weight="600" fill="#1F2937">{xml_escape(name)}</text>'
        )
        c.add(
            f'<rect x="{bar_x:.1f}" y="{ry + 2.0:.1f}" width="{bar_max_w:.1f}" height="22" '
            f'rx="4" fill="#F3F4F6"/>'
        )
        bw = max(6.0 if fpr == 0.0 else 0.0, (fpr / 100.0) * bar_max_w)
        c.add(f'<rect x="{bar_x:.1f}" y="{ry + 2.0:.1f}" width="{bw:.1f}" height="22" rx="4" fill="{fill}"/>')
        c.add(
            f'<text x="{bar_x + bar_max_w + 10.0:.1f}" y="{ry + 17.0:.1f}" font-family="{FONT_SANS}" '
            f'font-size="12.2" font-weight="700" fill="{fill}">{int(round(fpr))}%</text>'
        )
        c.add(
            f'<text x="{bar_x + bar_max_w + 52.0:.1f}" y="{ry + 17.0:.1f}" font-family="{FONT_SANS}" '
            f'font-size="11.2" font-weight="500" fill="#4B5563">{fp_n} of {tot_n}</text>'
        )

    c.add(
        f'<text x="{lx0:.1f}" y="{H - 38}" font-family="{FONT_SANS}" font-size="12.8" font-weight="500" fill="#4B5563">'
        f"Small-sample caution: 9 other plan-review profiles did not finish a report on clean sheets.</text>"
    )
    c.add(
        f'<text x="{lx0:.1f}" y="{H - 18}" font-family="{FONT_SANS}" font-size="12.5" fill="#6B7280">'
        f"Counts reflect completed reviews only (such as 1 of 1 or 4 of 5 drawings).</text>"
    )

    c.add(f'<line x1="600" y1="104" x2="600" y2="{H - 16}" stroke="#E5E7EB" stroke-width="1"/>')

    rx0, ry0, rw = 618.0, 114.0, 542.0
    c.add(f'<text x="{rx0:.1f}" y="{ry0:.1f}" class="ed-subhead">Brand-New Drawing Errors Caught</text>')
    c.add(
        f'<text x="{rx0:.1f}" y="{ry0 + 19:.1f}" class="ed-note">'
        f"Share of 9 errors on newly edited drawings that the AI found (0%–100% scale) · Higher is better</text>"
    )

    rbar_x = rx0 + 198.0
    rbar_max_w = rw - 314.0

    for tick_pct in (0, 50, 100):
        tx = rbar_x + (tick_pct / 100.0) * rbar_max_w
        c.add(
            f'<text x="{tx:.1f}" y="{start_y + len(fresh_models) * row_step + 14:.1f}" '
            f'text-anchor="middle" class="ed-tick">{tick_pct}%</text>'
        )

    for i, m in enumerate(fresh_models):
        ry = start_y + i * row_step
        rec = float(m["anti_benchmaxing"]["fresh_defect_recall"])
        caught_n = int(round(rec / 100.0 * 9.0))
        name = _model_name_flat(m)
        col = _lab_color(m)

        c.add_lab_badge(rx0 + 10.0, ry + 13.0, m, size=18.0)
        c.add(
            f'<text x="{rx0 + 27.0:.1f}" y="{ry + 17.0:.1f}" font-family="{FONT_SANS}" '
            f'font-size="12" font-weight="600" fill="#1F2937">{xml_escape(name)}</text>'
        )
        c.add(
            f'<rect x="{rbar_x:.1f}" y="{ry + 2.0:.1f}" width="{rbar_max_w:.1f}" height="22" '
            f'rx="4" fill="#F3F4F6"/>'
        )
        bw = (rec / 100.0) * rbar_max_w
        c.add(f'<rect x="{rbar_x:.1f}" y="{ry + 2.0:.1f}" width="{bw:.1f}" height="22" rx="4" fill="{col}"/>')
        c.add(
            f'<text x="{rbar_x + rbar_max_w + 10.0:.1f}" y="{ry + 17.0:.1f}" font-family="{FONT_SANS}" '
            f'font-size="12.2" font-weight="700" fill="#111827">{int(round(rec))}%</text>'
        )
        c.add(
            f'<text x="{rbar_x + rbar_max_w + 52.0:.1f}" y="{ry + 17.0:.1f}" font-family="{FONT_SANS}" '
            f'font-size="11.2" font-weight="500" fill="#4B5563">{caught_n} of 9</text>'
        )

    c.add(
        f'<text x="{rx0:.1f}" y="{H - 38}" font-family="{FONT_SANS}" font-size="12.8" font-weight="500" fill="#4B5563">'
        f"All other tested models found 0 of 9 new errors within 4 minutes.</text>"
    )

    return c.render()


def generate_all_article_charts(
    warehouse: dict[str, Any],
    out_dir: Path | str,
) -> dict[str, Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    builders = {
        "01_overall_score.svg": chart_01_overall_score,
        "02_score_vs_cost.svg": chart_02_score_vs_cost,
        "03_four_tests_breakdown.svg": chart_03_four_tests_breakdown,
        "04_sixty_second_wait.svg": chart_04_sixty_second_wait,
        "05_fast_vs_thinking.svg": chart_05_fast_vs_thinking,
        "06_skills_heatmap.svg": chart_06_skills_heatmap,
        "07_plan_review_trust.svg": chart_07_plan_review_trust,
    }
    written: dict[str, Path] = {}
    for fname, fn in builders.items():
        svg = fn(warehouse)
        target = out_path / fname
        target.write_text(svg, encoding="utf-8")
        written[fname] = target
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate clean non-technical article charts.")
    parser.add_argument("--warehouse", required=True, type=Path, help="Path to results/warehouse.json")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for SVG charts")
    args = parser.parse_args(argv)

    warehouse = json.loads(args.warehouse.read_text(encoding="utf-8"))
    written = generate_all_article_charts(warehouse, args.out_dir)
    print(f"Generated {len(written)} article SVG charts in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
