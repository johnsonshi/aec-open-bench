"""Build self-contained, zero-CDN Artificial Analysis-style interactive report/index.html.

Embeds all 11 publication SVGs inline alongside interactive JavaScript controls:
  - Lab filter pills
  - Live GPU utilization (20%-90%, presets 25%/50%/80%) x Azure commitment tier calculator
  - Live interactive Pareto Explorer SVG with hover tooltips & recomputed frontier
  - Full sortable benchmark + anti-benchmaxing + vLLM telemetry + unit economics table
  - Disclosed infeasible/disqualified model table
"""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
from typing import Any

from viz.charts import CHART_FILENAMES, generate_all_charts
from viz.theme import COLORS, FONT_MONO, FONT_SANS, METHODOLOGY_FOOTER

GALLERY_SECTIONS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "sec-pareto",
        "1. Executive Pareto Frontiers",
        "Cost-vs-intelligence and latency-vs-intelligence frontiers under one equal 1× A100 80GB (SM 8.0) vLLM envelope. In both charts below, upper-left is better.",
        ("01_hero_pareto_cost.svg", "02_hero_pareto_speed.svg"),
    ),
    (
        "sec-leaderboard",
        "2. Domain Intelligence & Multi-Run Consistency",
        "Equal-weighted composite across ArchSIBench, AECV-Bench UC1, and Nomic AEC-Bench with paired bootstrap 95% CIs and k=3 repeat stability.",
        ("03_leaderboard_pillars.svg", "05_consistency_pass_pow3.svg"),
    ),
    (
        "sec-robustness",
        "3. Anti-Benchmaxing & Budget Truncation Audits",
        "Perturbation invariance (Δ_inv), zero-contamination FloorplanQA-Fresh generalization, clean-sheet false positives, and interactive studio budget inversion.",
        ("04_anti_benchmaxing_audit.svg", "06_budget_overrun_inversion.svg"),
    ),
    (
        "sec-inference",
        "4. vLLM Inference Speed, Concurrency, GPU Power & Unit Economics",
        "Multimodal drawing payload scaling (1/5/15 sheets), AA-SLT concurrency & power efficiency (upper-right is better), compute proxy (upper-left is better), and utilization × commitment curves.",
        (
            "07_latency_speed_dashboard.svg",
            "08_concurrency_power_pareto.svg",
            "09_compute_proxy_tokens.svg",
            "10_cost_utilization_curves.svg",
        ),
    ),
    (
        "sec-diagnostics",
        "5. Deep Architectural & Agentic Diagnostics",
        "ArchSIBench 5-dimension spatial heatmap, Stirrup agent tool-call anatomy, and FloorplanQA-Fresh JSON-vs-Image modality gap.",
        ("11_diagnostic_panels.svg",),
    ),
)


CHART_QUADRANT_GUIDE: dict[str, tuple[str, str]] = {
    "01_hero_pareto_cost.svg": ("Upper-left is better", "higher AEC Open Intelligence Index at lower self-hosted cost per 100 tasks."),
    "02_hero_pareto_speed.svg": ("Upper-left is better", "higher AEC Open Intelligence Index with shorter single-agent replay time."),
    "08_concurrency_power_pareto.svg": ("Upper-right is better", "faster per-agent decode speed and higher total throughput per GPU and per kilowatt."),
    "09_compute_proxy_tokens.svg": ("Upper-left is better (left scatter)", "higher AEC Open Intelligence Index using fewer active parameter-tokens per task."),
}


def _inline_svg(svg_path: Path) -> str:
    raw = svg_path.read_text(encoding="utf-8")
    if raw.lstrip().startswith("<?xml"):
        idx = raw.find("?>")
        if idx != -1:
            raw = raw[idx + 2 :].lstrip()
    return raw


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML <script> tag."""
    return json.dumps(obj, separators=(",", ":")).replace("</", "<\\/")


def build_interactive_html(
    warehouse: dict[str, Any],
    charts_dir: Path,
    output_path: Path | None = None,
) -> str:
    """Build self-contained HTML string (and optionally write atomically to `output_path`)."""
    # Ensure all 11 SVGs exist (generate if missing)
    missing = [f for f in CHART_FILENAMES if not (charts_dir / f).is_file()]
    if missing:
        generate_all_charts(warehouse, charts_dir)

    gallery_blocks: list[str] = []
    for sec_id, sec_title, sec_desc, files in GALLERY_SECTIONS:
        cards: list[str] = []
        for fname in files:
            svg_markup = _inline_svg(charts_dir / fname)
            guide = CHART_QUADRANT_GUIDE.get(fname)
            guide_html = (
                f'<p class="chart-guide"><strong>{html.escape(guide[0])}:</strong> {html.escape(guide[1])}</p>'
                if guide
                else ""
            )
            cards.append(
                f'{guide_html}'
                f'<figure class="chart-card" id="chart-{html.escape(fname[:-4])}">'
                f'<div class="svg-wrap">{svg_markup}</div>'
                f'<figcaption class="chart-cap mono">{html.escape(fname)}</figcaption>'
                f'</figure>'
            )
        gallery_blocks.append(
            f'<section class="report-section" id="{sec_id}">'
            f'<div class="sec-head">'
            f'<h2>{html.escape(sec_title)}</h2>'
            f'<p>{html.escape(sec_desc)}</p>'
            f'</div>'
            f'<div class="chart-stack">{"".join(cards)}</div>'
            f'</section>'
        )

    warehouse_json_script = _safe_json_for_script(warehouse)
    generated_utc = html.escape(str(warehouse.get("generated_utc", "")))
    pricing = warehouse.get("pricing", {})
    sku = html.escape(str(pricing.get("sku", "Standard_NC24ads_A100_v4")))
    region = html.escape(str(pricing.get("region", "centralus")))

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AEC-Open-Bench v1.0 · Open-Weight Multimodal Benchmark Explorer</title>
<style>
  :root {{
    --bg: #FFFFFF;
    --surface: #F9FAFB;
    --card: #FFFFFF;
    --border: #E5E7EB;
    --ink: #111827;
    --ink2: #374151;
    --muted: #6B7280;
    --subtle: #9CA3AF;
    --accent: #111827;
    --accent-soft: #F3F4F6;
    --link: #1D4ED8;
    --pos: {COLORS["positive"]};
    --warn: {COLORS["warning"]};
    --danger: {COLORS["danger"]};
    --font-serif: Georgia, 'Iowan Old Style', 'Times New Roman', Times, serif;
    --font-sans: {FONT_SANS};
    --font-mono: {FONT_MONO};
  }}
  *, *::before, *::after {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; scroll-padding-top: 76px; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: #1F2937;
    font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    font-size: 17px;
    line-height: 1.72;
    -webkit-font-smoothing: antialiased;
  }}
  .mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
  .explorer-shell {{
    max-width: 1220px;
    margin: 0 auto;
    padding: 40px 24px 88px;
    display: grid;
    grid-template-columns: 260px minmax(0, 1fr);
    gap: 48px;
    align-items: start;
  }}
  .explorer-sidebar {{
    position: sticky;
    top: 76px;
    max-height: calc(100vh - 96px);
    overflow-y: auto;
    padding-right: 12px;
  }}
  .sidebar-title {{
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 0 0 12px;
    padding-left: 12px;
  }}
  .nav-vertical {{
    display: flex;
    flex-direction: column;
    gap: 2px;
    border-left: 1px solid var(--border);
  }}
  .nav-vertical a {{
    display: block;
    text-decoration: none;
    font-size: 13.2px;
    line-height: 1.4;
    font-weight: 500;
    color: #4B5563;
    padding: 6px 10px 6px 12px;
    margin-left: -1px;
    border-left: 2px solid transparent;
    border-radius: 0 6px 6px 0;
    transition: color 0.15s ease, border-color 0.15s ease, background 0.15s ease;
  }}
  .nav-vertical a:hover {{
    color: var(--ink);
    border-left-color: #9CA3AF;
    background: var(--surface);
  }}
  .nav-vertical a.active {{
    color: var(--ink);
    font-weight: 650;
    border-left-color: var(--ink);
    background: var(--surface);
  }}
  .btn-export {{
    margin-top: 18px;
    width: 100%;
    text-align: center;
    font-family: var(--font-sans);
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink2);
    background: var(--card);
    border: 1px solid var(--border);
    padding: 8px 12px;
    border-radius: 7px;
    cursor: pointer;
    transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease;
  }}
  .btn-export:hover {{
    border-color: var(--ink);
    color: var(--ink);
    background: var(--surface);
  }}
  .container {{ min-width: 0; width: 100%; }}
  @media (max-width: 1080px) {{
    .explorer-shell {{
      grid-template-columns: 1fr;
      gap: 28px;
      padding: 28px 20px 64px;
    }}
    .explorer-sidebar {{
      position: static;
      max-height: none;
      overflow: visible;
      padding: 16px 18px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
    }}
    .sidebar-title {{ padding-left: 0; margin-bottom: 8px; }}
  }}
  header.hero {{
    padding: 0 0 22px;
    margin-bottom: 24px;
    border-bottom: 1px solid var(--border);
  }}
  header.hero h1 {{
    font-family: var(--font-serif);
    font-size: clamp(1.95rem, 3.6vw, 2.55rem);
    font-weight: 400;
    line-height: 1.18;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin: 0 0 12px;
  }}
  header.hero .byline {{
    font-style: italic;
    color: var(--muted);
    font-size: 16px;
    margin: 0 0 16px;
  }}
  header.hero ul.hero-bullets {{
    margin: 0;
    padding-left: 22px;
    color: var(--ink2);
    font-size: 15.5px;
    line-height: 1.65;
  }}
  header.hero ul.hero-bullets li {{
    margin: 0 0 6px;
  }}
  header.hero ul.hero-bullets li:last-child {{
    margin-bottom: 0;
  }}
  header.hero strong {{
    color: var(--ink);
    font-weight: 650;
  }}
  header.hero code {{
    font-family: var(--font-mono);
    font-size: 0.87em;
    background: #F3F4F6;
    color: var(--ink);
    padding: 2px 6px;
    border-radius: 5px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 16px 24px;
    padding: 0 0 22px;
    margin-bottom: 22px;
    border-bottom: 1px solid var(--border);
  }}
  .kpi-card {{
    background: transparent;
    border: none;
    padding: 2px 0;
  }}
  .kpi-label {{ font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi-value {{ font-family: var(--font-serif); font-size: 24px; font-weight: 400; color: var(--ink); margin-top: 3px; line-height: 1.25; letter-spacing: -0.01em; }}
  .kpi-sub {{ font-size: 12.5px; color: var(--muted); margin-top: 3px; line-height: 1.4; }}

  .controls-card {{
    background: transparent;
    border: none;
    border-bottom: 1px solid var(--border);
    border-radius: 0;
    padding: 0 0 22px;
    margin-bottom: 28px;
  }}
  .controls-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 16px 22px;
    align-items: start;
  }}
  .ctrl-group label.ctrl-title {{
    display: block;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin-bottom: 8px;
  }}
  .seg-group {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .seg-btn {{
    font-family: var(--font-sans);
    font-size: 12.5px;
    font-weight: 500;
    padding: 6px 11px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--ink2);
    cursor: pointer;
    transition: background 0.12s ease, color 0.12s ease, border-color 0.12s ease;
  }}
  .seg-btn:hover {{ border-color: #9CA3AF; color: var(--ink); }}
  .seg-btn.active {{
    background: var(--ink);
    border-color: var(--ink);
    color: #FFFFFF;
    font-weight: 600;
  }}
  .slider-row {{ display: flex; align-items: center; gap: 12px; }}
  .slider-row input[type=range] {{ flex: 1; accent-color: var(--ink); }}
  .lab-pills {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 14px; padding-top: 14px; border-top: 1px solid var(--border); }}
  .lab-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    font-weight: 500;
    padding: 5px 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--ink2);
    cursor: pointer;
    user-select: none;
  }}
  .lab-pill.active {{ border-color: #D1D5DB; background: var(--card); color: var(--ink); }}
  .lab-pill.dim {{ opacity: 0.38; }}
  .lab-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}

  .explorer-card {{
    background: var(--card);
    border: 1px solid #F1F5F9;
    border-radius: 12px;
    box-shadow: 0 2px 14px rgba(15, 23, 42, 0.04);
    padding: 18px 20px;
    margin-bottom: 34px;
    position: relative;
  }}
  .explorer-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
  }}
  .explorer-head h2 {{
    font-family: var(--font-serif);
    font-weight: 400;
    margin: 0;
    font-size: 1.45rem;
    color: var(--ink);
    letter-spacing: -0.01em;
  }}
  #live-pareto-svg {{ width: 100%; height: auto; display: block; }}
  #tooltip {{
    position: fixed;
    pointer-events: none;
    background: rgba(17, 24, 39, 0.96);
    color: #F9FAFB;
    padding: 10px 13px;
    border-radius: 8px;
    font-size: 12px;
    line-height: 1.45;
    box-shadow: 0 10px 25px rgba(17, 24, 39, 0.22);
    z-index: 999;
    display: none;
    max-width: 300px;
  }}

  .table-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px 22px;
    margin-bottom: 32px;
    overflow-x: auto;
  }}
  .table-card h2 {{
    font-family: var(--font-serif);
    font-weight: 400;
    margin: 0 0 6px;
    font-size: 1.45rem;
    color: var(--ink);
  }}
  .table-sub {{ margin: 0 0 14px; font-size: 13px; color: var(--muted); }}
  table.bench-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  table.bench-table th {{
    text-align: right;
    padding: 10px 8px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    color: var(--ink);
    font-size: 11.5px;
    font-weight: 600;
    white-space: nowrap;
    cursor: pointer;
    user-select: none;
  }}
  table.bench-table th:first-child {{ text-align: left; }}
  table.bench-table th:hover {{ color: var(--link); }}
  table.bench-table th.sorted {{ color: var(--ink); text-decoration: underline; text-underline-offset: 3px; }}
  table.bench-table td {{
    text-align: right;
    padding: 10px 8px;
    border-bottom: 1px solid #F3F4F6;
    white-space: nowrap;
  }}
  table.bench-table td:first-child {{ text-align: left; white-space: normal; min-width: 210px; }}
  table.bench-table tbody tr:hover {{ background: #FAFAFA; }}
  .model-name {{ font-weight: 650; color: var(--ink); }}
  .model-meta {{ font-size: 11.5px; color: var(--muted); }}
  .badge {{
    display: inline-block;
    font-size: 10px;
    font-weight: 600;
    padding: 2px 6px;
    border-radius: 999px;
    margin-left: 4px;
  }}
  .badge-pareto {{ background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }}
  .badge-warn {{ background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }}
  .badge-inf {{ background: #F3F4F6; color: #4B5563; border: 1px dashed #9CA3AF; }}

  .report-section {{ margin-top: 40px; }}
  .sec-head h2 {{
    font-family: var(--font-serif);
    font-weight: 400;
    margin: 0 0 6px;
    font-size: 1.55rem;
    color: var(--ink);
    letter-spacing: -0.01em;
  }}
  .sec-head p {{ margin: 0 0 16px; font-size: 14px; color: var(--muted); }}
  .chart-guide {{
    margin: 8px 0 -8px;
    font-size: 13.5px;
    color: var(--ink2);
  }}
  .chart-guide strong {{ color: var(--ink); font-weight: 650; }}
  .chart-stack {{ display: flex; flex-direction: column; gap: 20px; }}
  figure.chart-card {{
    margin: 0;
    background: var(--card);
    border: 1px solid #F1F5F9;
    border-radius: 12px;
    padding: 12px;
    box-shadow: 0 2px 14px rgba(15, 23, 42, 0.04);
  }}
  .svg-wrap svg {{ width: 100%; height: auto; display: block; }}
  figcaption.chart-cap {{
    margin-top: 8px;
    font-size: 12px;
    color: var(--muted);
    text-align: right;
    padding-right: 6px;
  }}
  footer.page-footer {{
    border-top: 1px solid var(--border);
    margin-top: 40px;
    padding: 28px 24px 44px;
    text-align: center;
    font-size: 13.5px;
    color: var(--muted);
  }}
</style>
</head>
<body>
<div id="tooltip"></div>
<div class="explorer-shell">
  <aside class="explorer-sidebar" aria-label="Explorer sections">
    <div class="sidebar-title">On this page</div>
    <nav class="nav-vertical">
      <a href="#interactive-explorer">Interactive Explorer</a>
      <a href="#full-table">Full Leaderboard Table</a>
      <a href="#sec-pareto">Pareto Frontiers</a>
      <a href="#sec-leaderboard">Pillars &amp; Consistency</a>
      <a href="#sec-robustness">Anti-Benchmaxing</a>
      <a href="#sec-inference">vLLM Speed &amp; Cost</a>
      <a href="#sec-diagnostics">Diagnostics</a>
    </nav>
    <button type="button" class="btn-export" id="btn-download-json">Download full dataset (JSON)</button>
  </aside>
  <div class="container">
    <header class="hero">
      <h1>Open-Weight Multimodal Models for Physical Architecture &amp; AEC on vLLM</h1>
      <p class="byline">By Johnson Shi</p>
      <ul class="hero-bullets">
        <li><strong>Benchmark Release:</strong> <code>v1.0.0</code> (open-weight multimodal models only)</li>
        <li><strong>Hardware &amp; Engine:</strong> Single NVIDIA A100 80GB (<code>SM 8.0</code>) running pinned <code>vLLM</code></li>
        <li><strong>What Is Measured:</strong> Domain intelligence, anti-benchmaxing generalization, multi-run consistency (<code>pass^3</code>), inference speed, GPU power efficiency, and self-hosted unit economics</li>
        <li><strong>Compute Cost Reference:</strong> <code>{sku}</code>, Azure <code>{region}</code></li>
      </ul>
    </header>

  <section class="kpi-grid" id="kpi-grid"></section>

  <section class="controls-card" aria-label="Interactive Benchmark Filters and Cost Calculator">
    <div class="controls-grid">
      <div class="ctrl-group">
        <label class="ctrl-title" for="util-slider">GPU Utilization: <span class="mono" id="util-readout">50%</span></label>
        <div class="slider-row">
          <input id="util-slider" type="range" min="20" max="90" step="5" value="50">
          <div class="seg-group">
            <button type="button" class="seg-btn util-preset" data-util="25">25%</button>
            <button type="button" class="seg-btn util-preset active" data-util="50">50%</button>
            <button type="button" class="seg-btn util-preset" data-util="80">80%</button>
          </div>
        </div>
      </div>

      <div class="ctrl-group">
        <label class="ctrl-title">Azure Commitment Tier ({sku})</label>
        <div class="seg-group" id="tier-selector"></div>
      </div>

      <div class="ctrl-group">
        <label class="ctrl-title">Composite Weighting</label>
        <div class="seg-group" id="weight-selector">
          <button type="button" class="seg-btn active" data-weight="macro">Macro-Balanced</button>
          <button type="button" class="seg-btn" data-weight="pop">Eligible-Pop-Weighted</button>
        </div>
      </div>
    </div>
    <div class="lab-pills" id="lab-pills"></div>
  </section>

  <section class="explorer-card" id="interactive-explorer">
    <div class="explorer-head">
      <div>
        <h2 id="explorer-title">Live Pareto Explorer: AEC Index vs. Self-Hosted Cost per 100 Tasks</h2>
        <div class="model-meta" id="explorer-subtitle"></div>
      </div>
      <div class="seg-group" id="xmode-selector">
        <button type="button" class="seg-btn active" data-xmode="cost">$/100 Tasks</button>
        <button type="button" class="seg-btn" data-xmode="speed">E2E Time (s)</button>
        <button type="button" class="seg-btn" data-xmode="proxy">Compute Proxy</button>
      </div>
    </div>
    <svg id="live-pareto-svg" viewBox="0 0 1160 480" role="img" aria-label="Interactive Pareto scatter plot"></svg>
  </section>

  <section class="table-card" id="full-table">
    <h2>Complete Benchmark, Anti-Benchmaxing &amp; Live Self-Hosted Economics Table</h2>
    <p class="table-sub" id="table-sub">Click any column header to sort. Unit costs update live with Utilization and Azure Commitment Tier.</p>
    <table class="bench-table" id="main-table">
      <thead>
        <tr>
          <th data-col="name">Model</th>
          <th data-col="index" class="sorted">AEC Index ▼</th>
          <th data-col="archsi">ArchSI</th>
          <th data-col="aecv">AECV UC1</th>
          <th data-col="nomic">Nomic AEC</th>
          <th data-col="fresh">Fresh Img</th>
          <th data-col="delta_inv">Δ_inv</th>
          <th data-col="fpr">FPR_clean</th>
          <th data-col="pass_pow3">pass^3</th>
          <th data-col="e2e">E2E (s)</th>
          <th data-col="tps">Agg TPS</th>
          <th data-col="power">Power (W)</th>
          <th data-col="cost100">$/100 Tasks</th>
          <th data-col="cost1m">$/1M OutTok</th>
          <th data-col="proxy">Compute Proxy</th>
        </tr>
      </thead>
      <tbody id="table-body"></tbody>
    </table>
    <div id="infeasible-section" style="margin-top: 22px; display: none;">
      <h3 style="margin: 0 0 8px; font-size: 14px; color: var(--muted);">Disclosed Infeasible Models on 1× A100 80GB (vLLM SM 8.0)</h3>
      <table class="bench-table" id="infeasible-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Lab</th>
            <th>Loaded VRAM</th>
            <th>Failed Gate</th>
            <th style="text-align: left;">Diagnostic Reason</th>
          </tr>
        </thead>
        <tbody id="infeasible-body"></tbody>
      </table>
    </div>
  </section>

  {"".join(gallery_blocks)}
  </div>
</div>
<footer class="page-footer">
  AEC Open Bench (2026) by Johnson Shi
</footer>

<script id="warehouse-data" type="application/json">{warehouse_json_script}</script>
<script>
(function() {{
  "use strict";
  const DATA = JSON.parse(document.getElementById("warehouse-data").textContent);
  const INFEASIBLE = Array.isArray(DATA.infeasible) ? DATA.infeasible : (DATA.infeasible_models || []);
  const RATES = DATA.pricing.rates_per_hour;
  const TIER_META = [
    {{ key: "payg", label: "PAYG", rate: RATES.payg }},
    {{ key: "ri_1yr", label: "1-Yr RI", rate: RATES.ri_1yr }},
    {{ key: "ri_3yr", label: "3-Yr RI", rate: RATES.ri_3yr }},
    {{ key: "spot", label: "Spot", rate: RATES.spot }}
  ];

  const state = {{
    util: 0.50,
    tier: "payg",
    weight: "macro",
    xmode: "cost",
    activeLabs: new Set(DATA.models.map(m => m.lab)),
    sortCol: "index",
    sortAsc: false
  }};

  function isNum(v) {{
    return typeof v === "number" && isFinite(v);
  }}
  function fmtNum(v, digits = 1, suffix = "") {{
    return isNum(v) ? v.toFixed(digits) + suffix : "N/A";
  }}
  function cost100(m, tier, util) {{
    const gsec = m.performance && m.performance.gpu_sec_per_task;
    if (!isNum(gsec)) return null;
    return 100.0 * (RATES[tier] / (3600.0 * util)) * gsec;
  }}
  function cost1m(m, tier, util) {{
    const tps = m.performance && m.performance.sustained_agg_out_tps;
    if (!isNum(tps) || tps <= 0) return null;
    return (RATES[tier] / (3600.0 * tps * util)) * 1e6;
  }}
  function scoreOf(m) {{
    return state.weight === "pop" ? m.intelligence.aec_index_pop_weighted : m.intelligence.aec_index_macro;
  }}
  function fmtUsd(v) {{
    if (!isNum(v)) return "N/A";
    if (v >= 100) return "$" + v.toFixed(0);
    if (v >= 10) return "$" + v.toFixed(1);
    return "$" + v.toFixed(2);
  }}
  function fmtCompact(v) {{
    if (!isNum(v)) return "N/A";
    if (v >= 1e6) return (v / 1e6).toFixed(1) + "M";
    if (v >= 1e3) return (v / 1e3).toFixed(1) + "K";
    return v.toFixed(0);
  }}
  function computePareto(models, getX, getY) {{
    const pts = models
      .map(m => ({{ m, x: getX(m), y: getY(m) }}))
      .filter(p => isNum(p.x) && p.x > 0 && isNum(p.y))
      .sort((a, b) => a.x - b.x || b.y - a.y);
    const out = [];
    let bestY = -Infinity;
    for (const p of pts) {{
      if (p.y > bestY + 1e-9) {{
        out.push(p);
        bestY = p.y;
      }}
    }}
    return out;
  }}

  function markerSvg(cx, cy, arch, color, r) {{
    if (arch === "looped_moe") {{
      const pts = [];
      for (let i = 0; i < 10; i++) {{
        const a = -Math.PI / 2 + i * Math.PI / 5;
        const rad = i % 2 === 0 ? r * 1.42 : r * 0.62;
        pts.push((cx + rad * Math.cos(a)).toFixed(1) + "," + (cy + rad * Math.sin(a)).toFixed(1));
      }}
      return `<polygon points="${{pts.join(" ")}}" fill="${{color}}" stroke="#FFFFFF" stroke-width="1.5"/>`;
    }}
    if (arch === "quantized_100b_moe") {{
      const d = r * 1.18;
      return `<polygon points="${{cx}},${{cy-d}} ${{cx+d}},${{cy}} ${{cx}},${{cy+d}} ${{cx-d}},${{cy}}" fill="#FFFFFF" stroke="${{color}}" stroke-width="2.6"/>`;
    }}
    if (arch === "sparse_moe") {{
      const d = r * 1.18;
      return `<polygon points="${{cx}},${{cy-d}} ${{cx+d}},${{cy}} ${{cx}},${{cy+d}} ${{cx-d}},${{cy}}" fill="${{color}}" stroke="#FFFFFF" stroke-width="1.5"/>`;
    }}
    return `<circle cx="${{cx}}" cy="${{cy}}" r="${{r}}" fill="${{color}}" stroke="#FFFFFF" stroke-width="1.6"/>`;
  }}

  function initControls() {{
    const tierBox = document.getElementById("tier-selector");
    tierBox.innerHTML = TIER_META.map(t =>
      `<button type="button" class="seg-btn ${{t.key === state.tier ? "active" : ""}}" data-tier="${{t.key}}">${{t.label}} ($${{t.rate.toFixed(2)}}/hr)</button>`
    ).join("");
    tierBox.addEventListener("click", e => {{
      const btn = e.target.closest("button[data-tier]");
      if (!btn) return;
      state.tier = btn.dataset.tier;
      tierBox.querySelectorAll("button").forEach(b => b.classList.toggle("active", b === btn));
      renderAll();
    }});

    const slider = document.getElementById("util-slider");
    const syncUtil = (pct) => {{
      state.util = pct / 100.0;
      slider.value = pct;
      document.getElementById("util-readout").textContent = pct + "%";
      document.querySelectorAll(".util-preset").forEach(b => b.classList.toggle("active", Number(b.dataset.util) === pct));
      renderAll();
    }};
    slider.addEventListener("input", () => syncUtil(Number(slider.value)));
    document.querySelectorAll(".util-preset").forEach(b => b.addEventListener("click", () => syncUtil(Number(b.dataset.util))));

    document.getElementById("weight-selector").addEventListener("click", e => {{
      const btn = e.target.closest("button[data-weight]");
      if (!btn) return;
      state.weight = btn.dataset.weight;
      document.querySelectorAll("#weight-selector button").forEach(b => b.classList.toggle("active", b === btn));
      renderAll();
    }});

    document.getElementById("xmode-selector").addEventListener("click", e => {{
      const btn = e.target.closest("button[data-xmode]");
      if (!btn) return;
      state.xmode = btn.dataset.xmode;
      document.querySelectorAll("#xmode-selector button").forEach(b => b.classList.toggle("active", b === btn));
      renderAll();
    }});

    const labMap = new Map();
    DATA.models.forEach(m => {{ if (!labMap.has(m.lab)) labMap.set(m.lab, m.lab_color); }});
    const labBox = document.getElementById("lab-pills");
    const renderLabPills = () => {{
      const allOn = state.activeLabs.size === labMap.size;
      let htmlStr = `<button type="button" class="lab-pill ${{allOn ? "active" : ""}}" data-lab="__ALL__">All Labs (${{labMap.size}})</button>`;
      labMap.forEach((col, lab) => {{
        const on = state.activeLabs.has(lab);
        htmlStr += `<button type="button" class="lab-pill ${{on ? "active" : "dim"}}" data-lab="${{lab}}"><span class="lab-dot" style="background:${{col}}"></span>${{lab}}</button>`;
      }});
      labBox.innerHTML = htmlStr;
    }};
    renderLabPills();
    labBox.addEventListener("click", e => {{
      const btn = e.target.closest("button[data-lab]");
      if (!btn) return;
      const lab = btn.dataset.lab;
      if (lab === "__ALL__") {{
        state.activeLabs = new Set(labMap.keys());
      }} else {{
        if (state.activeLabs.size === labMap.size) {{
          state.activeLabs = new Set([lab]);
        }} else if (state.activeLabs.has(lab)) {{
          state.activeLabs.delete(lab);
          if (state.activeLabs.size === 0) state.activeLabs = new Set(labMap.keys());
        }} else {{
          state.activeLabs.add(lab);
        }}
      }}
      renderLabPills();
      renderAll();
    }});

    document.querySelectorAll("#main-table thead th[data-col]").forEach(th => {{
      th.addEventListener("click", () => {{
        const col = th.dataset.col;
        if (state.sortCol === col) {{
          state.sortAsc = !state.sortAsc;
        }} else {{
          state.sortCol = col;
          state.sortAsc = (col === "name" || col === "cost100" || col === "cost1m" || col === "e2e" || col === "delta_inv" || col === "fpr" || col === "proxy");
        }}
        renderTable();
      }});
    }});

    document.getElementById("btn-download-json").addEventListener("click", () => {{
      const blob = new Blob([JSON.stringify(DATA, null, 2)], {{ type: "application/json" }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "aec-open-bench-dataset.json";
      a.click();
      URL.revokeObjectURL(url);
    }});
  }}

  function filteredModels() {{
    return DATA.models.filter(m => state.activeLabs.has(m.lab));
  }}

  function renderKpis(models) {{
    const grid = document.getElementById("kpi-grid");
    if (!models.length) {{
      grid.innerHTML = `<div class="kpi-card"><div class="kpi-label">No models selected</div></div>`;
      return;
    }}
    const scored = models.filter(m => isNum(scoreOf(m)));
    const topIntel = scored.length ? [...scored].sort((a, b) => scoreOf(b) - scoreOf(a))[0] : null;
    const paretoCost = computePareto(models, m => cost100(m, state.tier, state.util), scoreOf);
    const costed = models.filter(m => isNum(cost100(m, state.tier, state.util)));
    const cheapest = costed.length ? [...costed].sort((a, b) => cost100(a, state.tier, state.util) - cost100(b, state.tier, state.util))[0] : null;
    const timed = models.filter(m => isNum(m.performance.e2e_task_sec) && m.performance.e2e_task_sec > 0);
    const fastest = timed.length ? [...timed].sort((a, b) => a.performance.e2e_task_sec - b.performance.e2e_task_sec)[0] : null;
    const tierObj = TIER_META.find(t => t.key === state.tier);
    grid.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Qualified Models Shown</div>
        <div class="kpi-value mono">${{models.length}} <span style="font-size:14px;color:var(--muted)">/ ${{DATA.models.length}}</span></div>
        <div class="kpi-sub">${{INFEASIBLE.length}} infeasible disclosed · 1× A100 80GB</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Top AEC Intelligence</div>
        <div class="kpi-value mono">${{topIntel ? scoreOf(topIntel).toFixed(1) : "N/A"}}</div>
        <div class="kpi-sub">${{topIntel ? topIntel.display_name + " (" + topIntel.lab + ")" : "No composite scores"}}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Lowest Cost (${{tierObj.label}} @ ${{Math.round(state.util * 100)}}%)</div>
        <div class="kpi-value mono">${{cheapest ? fmtUsd(cost100(cheapest, state.tier, state.util)) : "N/A"}}</div>
        <div class="kpi-sub">${{cheapest ? cheapest.display_name + " · " + paretoCost.length + " on Pareto" : "No cost telemetry"}}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Fastest Studio Latency</div>
        <div class="kpi-value mono">${{fastest ? fastest.performance.e2e_task_sec.toFixed(1) + "s" : "N/A"}}</div>
        <div class="kpi-sub">${{fastest ? fastest.display_name + " · c=1 median E2E" : "No latency telemetry"}}</div>
      </div>
    `;
  }}

  function renderLivePareto(models) {{
    const svg = document.getElementById("live-pareto-svg");
    const tierObj = TIER_META.find(t => t.key === state.tier);
    const utilPct = Math.round(state.util * 100);
    let getX, xLabel, fmtX, titleTxt;
    if (state.xmode === "speed") {{
      getX = m => m.performance.e2e_task_sec;
      xLabel = "Single-Agent Replay Time per Task (c=1, seconds, log scale)";
      fmtX = v => isNum(v) ? (v >= 10 ? v.toFixed(0) + "s" : v.toFixed(1) + "s") : "N/A";
      titleTxt = "Live Pareto Explorer: AEC Index vs. Single-Agent Replay Time";
    }} else if (state.xmode === "proxy") {{
      getX = m => m.tokens.compute_proxy;
      xLabel = "Compute Proxy (Eff. Active Params B × Mean OutTok/Task, log scale)";
      fmtX = fmtCompact;
      titleTxt = "Live Pareto Explorer: AEC Index vs. Compute Proxy";
    }} else {{
      getX = m => cost100(m, state.tier, state.util);
      xLabel = `Self-Hosted Replay Cost per 100 AEC Tasks (${{tierObj.label}} $${{tierObj.rate.toFixed(2)}}/hr @ ${{utilPct}}% util, log scale)`;
      fmtX = fmtUsd;
      titleTxt = `Live Pareto Explorer: AEC Index vs. $/100 Tasks (${{tierObj.label}} @ ${{utilPct}}%)`;
    }}
    let modeGoal = "higher score at lower cost";
    if (state.xmode === "speed") modeGoal = "higher score in less time";
    else if (state.xmode === "proxy") modeGoal = "higher score with less active-parameter compute";
    document.getElementById("explorer-title").textContent = titleTxt;
    document.getElementById("explorer-subtitle").innerHTML =
      `<strong>Upper-left is better</strong> (${{modeGoal}}) · ${{state.weight === "pop" ? "Eligible-Pop-Weighted" : "Macro-Balanced"}} AEC Index · Hover any marker for details`;

    const valid = models.filter(m => isNum(getX(m)) && getX(m) > 0 && isNum(scoreOf(m)));
    const W = 1160, H = 480, px = 72, py = 26, pw = 1054, ph = 386;
    if (!valid.length) {{
      svg.innerHTML = `<rect x="${{px}}" y="${{py}}" width="${{pw}}" height="${{ph}}" rx="6" fill="#F8FAFC"/>
        <text x="${{px + pw/2}}" y="${{py + ph/2}}" text-anchor="middle" fill="#64748B" font-size="13">N/A — no matching models with telemetry</text>`;
      return;
    }}

    const xs = valid.map(getX);
    const ys = valid.map(scoreOf);
    const lxMin = Math.log10(Math.min(...xs)) - 0.14;
    const lxMax = Math.log10(Math.max(...xs)) + 0.18;
    const yMin = Math.max(0, Math.floor((Math.min(...ys) - 8) / 10) * 10);
    const yMax = Math.min(100, Math.ceil((Math.max(...ys) + 7) / 10) * 10);

    const sx = v => px + ((Math.log10(Math.max(v, 1e-6)) - lxMin) / Math.max(lxMax - lxMin, 0.2)) * pw;
    const sy = v => py + ph - ((v - yMin) / Math.max(yMax - yMin, 10)) * ph;

    let out = `<rect x="${{px}}" y="${{py}}" width="${{pw}}" height="${{ph}}" rx="6" fill="#F8FAFC"/>`;
    // Y grid
    for (let yv = yMin; yv <= yMax; yv += 10) {{
      const gy = sy(yv);
      out += `<line x1="${{px}}" y1="${{gy}}" x2="${{px+pw}}" y2="${{gy}}" stroke="#E2E8F0" stroke-dasharray="3,3"/>`;
      out += `<text x="${{px-10}}" y="${{gy+4}}" text-anchor="end" fill="#64748B" font-size="10.5" class="mono">${{yv}}</text>`;
    }}
    // X grid (1-2-5 log ticks)
    for (let e = Math.floor(lxMin) - 1; e <= Math.ceil(lxMax) + 1; e++) {{
      for (const mult of [1, 2, 5]) {{
        const xv = mult * Math.pow(10, e);
        const gx = sx(xv);
        if (gx >= px + 4 && gx <= px + pw - 4) {{
          out += `<line x1="${{gx}}" y1="${{py}}" x2="${{gx}}" y2="${{py+ph}}" stroke="#E2E8F0" stroke-dasharray="3,3"/>`;
          out += `<text x="${{gx}}" y="${{py+ph+20}}" text-anchor="middle" fill="#64748B" font-size="10.5" class="mono">${{fmtX(xv)}}</text>`;
        }}
      }}
    }}
    // L-axes
    out += `<line x1="${{px}}" y1="${{py}}" x2="${{px}}" y2="${{py+ph}}" stroke="#CBD5E1" stroke-width="1.3"/>`;
    out += `<line x1="${{px}}" y1="${{py+ph}}" x2="${{px+pw}}" y2="${{py+ph}}" stroke="#CBD5E1" stroke-width="1.3"/>`;
    out += `<text x="${{px+pw/2}}" y="${{py+ph+46}}" text-anchor="middle" fill="#334155" font-size="11.5" font-weight="600">${{xLabel}}</text>`;
    out += `<text transform="translate(22,${{py+ph/2}}) rotate(-90)" text-anchor="middle" fill="#334155" font-size="11.5" font-weight="600">AEC Open Intelligence Index (0–100)</text>`;

    // Pill
    out += `<rect x="${{px+12}}" y="${{py+10}}" width="166" height="22" rx="11" fill="#EEF2FF" stroke="#C7D2FE"/>`;
    out += `<text x="${{px+95}}" y="${{py+24.5}}" text-anchor="middle" fill="#3730A3" font-size="10.5" font-weight="600">↖ Most attractive quadrant</text>`;

    // Pareto line
    const pareto = computePareto(valid, getX, scoreOf);
    const paretoSet = new Set(pareto.map(p => p.m.profile_id));
    if (pareto.length >= 2) {{
      const ptsStr = pareto.map(p => `${{sx(p.x).toFixed(1)}},${{sy(p.y).toFixed(1)}}`).join(" ");
      out += `<polyline points="${{ptsStr}}" fill="none" stroke="#4F46E5" stroke-width="2.1" stroke-dasharray="6,4"/>`;
    }}

    // Points + labels
    valid.forEach(m => {{
      const cx = sx(getX(m));
      const cy = sy(scoreOf(m));
      const isP = paretoSet.has(m.profile_id);
      if (isP) out += `<circle cx="${{cx}}" cy="${{cy}}" r="11.5" fill="#4F46E5" fill-opacity="0.12"/>`;
      out += `<g class="pt-node" data-pid="${{m.profile_id}}" style="cursor:pointer">`;
      out += markerSvg(cx, cy, m.architecture_type, m.lab_color, isP ? 7.2 : 6.2);
      const lblX = cx + 11 > px + pw - 120 ? cx - 11 : cx + 11;
      const anc = cx + 11 > px + pw - 120 ? "end" : "start";
      out += `<text x="${{lblX}}" y="${{cy - 2}}" text-anchor="${{anc}}" fill="${{isP ? "#0F172A" : "#334155"}}" font-size="11" font-weight="${{isP ? 700 : 600}}">${{m.short_name}}</text>`;
      out += `<text x="${{lblX}}" y="${{cy + 11}}" text-anchor="${{anc}}" fill="#64748B" font-size="9.5" class="mono">${{scoreOf(m).toFixed(1)}} · ${{fmtX(getX(m))}}</text>`;
      out += `</g>`;
    }});

    svg.innerHTML = out;
    const tip = document.getElementById("tooltip");
    const byId = new Map(DATA.models.map(m => [m.profile_id, m]));
    svg.querySelectorAll(".pt-node").forEach(node => {{
      node.addEventListener("mousemove", e => {{
        const m = byId.get(node.dataset.pid);
        if (!m) return;
        tip.style.display = "block";
        tip.style.left = Math.min(window.innerWidth - 310, e.clientX + 14) + "px";
        tip.style.top = Math.max(12, e.clientY - 12) + "px";
        const ciStr = isNum(m.intelligence.aec_index_ci_half) ? `(±${{m.intelligence.aec_index_ci_half.toFixed(1)}})` : "";
        const dinvStr = isNum(m.anti_benchmaxing.delta_inv) ? `-${{m.anti_benchmaxing.delta_inv.toFixed(1)}}` : "N/A";
        tip.innerHTML = `
          <div style="font-weight:700;font-size:13px;margin-bottom:4px">${{m.display_name}}</div>
          <div style="color:#94A3B8;margin-bottom:6px">${{m.lab}} · ${{m.quantization}} · ${{Math.round(m.max_model_len/1024)}}K ctx</div>
          <div class="mono">AEC Index: <b>${{fmtNum(scoreOf(m), 1)}}</b> ${{ciStr}}</div>
          <div class="mono">ArchSI ${{fmtNum(m.intelligence.pillars.archsibench.macro, 1)}} · AECV ${{fmtNum(m.intelligence.pillars.aecv_uc1.macro, 1)}} · Nomic ${{fmtNum(m.intelligence.pillars.nomic_aec.macro, 1)}}</div>
          <div class="mono">Fresh Img: ${{fmtNum(m.anti_benchmaxing.acc_heldout_img, 1)}} · Δ_inv: ${{dinvStr}} · pass^3: ${{fmtNum(m.consistency.pass_pow_3, 1, "%")}}</div>
          <div class="mono">${{tierObj.label}} @ ${{utilPct}}%: <b>${{fmtUsd(cost100(m, state.tier, state.util))}}/100 tasks</b> · ${{fmtUsd(cost1m(m, state.tier, state.util))}}/1M tok</div>
        `;
      }});
      node.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});
    }});
  }}

  function renderTable() {{
    const models = filteredModels();
    const paretoIds = new Set(computePareto(models, m => cost100(m, state.tier, state.util), scoreOf).map(p => p.m.profile_id));
    const getter = {{
      name: m => m.display_name.toLowerCase(),
      index: m => scoreOf(m),
      archsi: m => m.intelligence.pillars.archsibench.macro,
      aecv: m => m.intelligence.pillars.aecv_uc1.macro,
      nomic: m => m.intelligence.pillars.nomic_aec.macro,
      fresh: m => m.anti_benchmaxing.acc_heldout_img,
      delta_inv: m => m.anti_benchmaxing.delta_inv,
      fpr: m => m.anti_benchmaxing.fpr_clean,
      pass_pow3: m => m.consistency.pass_pow_3,
      e2e: m => m.performance.e2e_task_sec,
      tps: m => m.performance.sustained_agg_out_tps,
      power: m => m.performance.mean_gpu_power_w,
      cost100: m => cost100(m, state.tier, state.util),
      cost1m: m => cost1m(m, state.tier, state.util),
      proxy: m => m.tokens.compute_proxy
    }}[state.sortCol] || (m => scoreOf(m));

    const sorted = [...models].sort((a, b) => {{
      const va = getter(a), vb = getter(b);
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (va < vb) return state.sortAsc ? -1 : 1;
      if (va > vb) return state.sortAsc ? 1 : -1;
      return 0;
    }});

    document.querySelectorAll("#main-table thead th[data-col]").forEach(th => {{
      const base = th.textContent.replace(/ [▲▼]$/, "");
      if (th.dataset.col === state.sortCol) {{
        th.classList.add("sorted");
        th.textContent = base + (state.sortAsc ? " ▲" : " ▼");
      }} else {{
        th.classList.remove("sorted");
        th.textContent = base;
      }}
    }});

    const tierObj = TIER_META.find(t => t.key === state.tier);
    document.getElementById("table-sub").textContent =
      `Live unit costs computed at ${{tierObj.label}} ($${{tierObj.rate.toFixed(2)}}/hr) and ${{Math.round(state.util * 100)}}% GPU utilization. Click any column header to sort.`;

    document.getElementById("table-body").innerHTML = sorted.map(m => `
      <tr>
        <td>
          <div class="model-name">
            <span class="lab-dot" style="background:${{m.lab_color}};margin-right:6px"></span>${{m.display_name}}
            ${{paretoIds.has(m.profile_id) ? '<span class="badge badge-pareto">Pareto</span>' : ""}}
            ${{m.partial ? '<span class="badge badge-warn">Partial</span>' : ""}}
            ${{m.tool_calling_unsupported ? '<span class="badge badge-warn">No Tools</span>' : ""}}
          </div>
          <div class="model-meta">${{m.lab}} · ${{m.architecture_type.replace(/_/g, " ")}} · ${{m.quantization}} · ${{m.loaded_vram_gib ? m.loaded_vram_gib.toFixed(1) + " GiB" : "—"}}</div>
        </td>
        <td class="mono"><b>${{fmtNum(scoreOf(m), 1)}}</b> ${{isNum(m.intelligence.aec_index_ci_half) ? '<span style="color:var(--muted);font-size:11px">±' + m.intelligence.aec_index_ci_half.toFixed(1) + '</span>' : ""}}</td>
        <td class="mono">${{fmtNum(m.intelligence.pillars.archsibench.macro, 1)}}</td>
        <td class="mono">${{fmtNum(m.intelligence.pillars.aecv_uc1.macro, 1)}}</td>
        <td class="mono">${{m.tool_calling_unsupported ? '<span style="color:var(--subtle)">0.0*</span>' : fmtNum(m.intelligence.pillars.nomic_aec.macro, 1)}}</td>
        <td class="mono">${{fmtNum(m.anti_benchmaxing.acc_heldout_img, 1)}}</td>
        <td class="mono" style="color:${{isNum(m.anti_benchmaxing.delta_inv) && m.anti_benchmaxing.delta_inv >= 6 ? "var(--danger)" : "var(--ink2)"}}">${{isNum(m.anti_benchmaxing.delta_inv) ? "-" + m.anti_benchmaxing.delta_inv.toFixed(1) : "N/A"}}</td>
        <td class="mono">${{fmtNum(m.anti_benchmaxing.fpr_clean, 1, "%")}}</td>
        <td class="mono" style="color:var(--pos);font-weight:700">${{fmtNum(m.consistency.pass_pow_3, 1, "%")}}</td>
        <td class="mono">${{fmtNum(m.performance.e2e_task_sec, 1, "s")}}</td>
        <td class="mono">${{fmtNum(m.performance.sustained_agg_out_tps, 0)}}</td>
        <td class="mono">${{fmtNum(m.performance.mean_gpu_power_w, 0, "W")}}</td>
        <td class="mono" style="font-weight:700">${{fmtUsd(cost100(m, state.tier, state.util))}}</td>
        <td class="mono">${{fmtUsd(cost1m(m, state.tier, state.util))}}</td>
        <td class="mono">${{fmtCompact(m.tokens.compute_proxy)}}</td>
      </tr>
    `).join("");

    if (INFEASIBLE.length) {{
      document.getElementById("infeasible-section").style.display = "block";
      document.getElementById("infeasible-body").innerHTML = INFEASIBLE.map(im => `
        <tr>
          <td><span class="model-name" style="color:var(--muted)">${{im.display_name}}</span> <span class="badge badge-inf">Infeasible</span></td>
          <td>${{im.lab}}</td>
          <td class="mono">${{im.loaded_vram_gib ? im.loaded_vram_gib.toFixed(1) + " GiB" : "—"}}</td>
          <td class="mono">${{im.failed_gate}}</td>
          <td style="text-align:left;color:var(--muted)">${{im.reason}}</td>
        </tr>
      `).join("");
    }}
  }}

  function renderAll() {{
    const models = filteredModels();
    renderKpis(models);
    renderLivePareto(models);
    renderTable();
  }}

  initControls();
  renderAll();

  // Match Technical Report & Methodology vertical TOC scroll-spy highlighting
  const sideLinks = Array.from(document.querySelectorAll(".nav-vertical a"));
  if (sideLinks.length) {{
    const sideSections = sideLinks
      .map(a => document.getElementById(a.getAttribute("href").slice(1)))
      .filter(Boolean);
    const updateSideActive = () => {{
      let current = sideSections[0];
      const y = window.scrollY + 110;
      for (const sec of sideSections) {{
        if (sec.offsetTop <= y) current = sec;
      }}
      sideLinks.forEach(a => a.classList.toggle("active", current && a.getAttribute("href") === "#" + current.id));
    }};
    window.addEventListener("scroll", updateSideActive, {{ passive: true }});
    updateSideActive();
  }}
}})();
</script>
</body>
</html>
"""

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.parent / f".{output_path.name}.tmp.{os.getpid()}"
        tmp_path.write_text(page, encoding="utf-8")
        os.replace(tmp_path, output_path)

    return page


# Public alias matching Review Gate contract (`viz.build_interactive.build_html`)
build_html = build_interactive_html


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build standalone interactive report/index.html.")
    parser.add_argument("--warehouse", type=Path, default=Path("results/warehouse.json"))
    parser.add_argument("--charts-dir", type=Path, default=Path("report/charts"))
    parser.add_argument("--output", type=Path, default=Path("report/index.html"))
    args = parser.parse_args(argv)

    warehouse = json.loads(args.warehouse.read_text(encoding="utf-8"))
    build_interactive_html(warehouse, charts_dir=args.charts_dir, output_path=args.output)
    print(f"Built self-contained interactive report at {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
