"""Artificial Analysis-style visual design system, scales, Pareto math, and label solver.

Pure Python stdlib (zero Matplotlib / external plotting dependencies).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence
from xml.sax.saxutils import escape as _xml_escape

# ---------------------------------------------------------------------------
# Typography & Visual Tokens
# ---------------------------------------------------------------------------

FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
FONT_MONO = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

METHODOLOGY_FOOTER = (
    "AEC-Open-Bench v1.0 · vLLM on 1× A100 80GB (SM 8.0) · Azure centralus compute reference"
)

COLORS = {
    "card_bg": "#FFFFFF",
    "card_border": "#E2E8F0",
    "plot_bg": "#F8FAFC",
    "grid": "#E2E8F0",
    "axis": "#CBD5E1",
    "ink_primary": "#0F172A",
    "ink_secondary": "#334155",
    "ink_muted": "#64748B",
    "ink_subtle": "#94A3B8",
    "pareto_line": "#4F46E5",
    "pareto_pill_bg": "#EEF2FF",
    "pareto_pill_border": "#C7D2FE",
    "pareto_pill_ink": "#3730A3",
    "positive": "#059669",
    "positive_bg": "#ECFDF5",
    "positive_border": "#A7F3D0",
    "warning": "#D97706",
    "warning_bg": "#FFFBEB",
    "warning_border": "#FDE68A",
    "danger": "#E11D48",
    "danger_bg": "#FFF1F2",
    "danger_border": "#FECDD3",
    "infeasible_stroke": "#94A3B8",
    "infeasible_fill": "#F1F5F9",
    "ghost_fill": "#E2E8F0",
    "ghost_stroke": "#94A3B8",
}

# Categorical Lab Palette (strictly consistent across all 11 charts & interactive UI)
LAB_COLORS: dict[str, str] = {
    "Thinking Machines": "#4F46E5",
    "Alibaba Qwen": "#7C3AED",
    "Google": "#2563EB",
    "Meta": "#0F766E",
    "OpenBMB": "#DB2777",
    "Baidu": "#D97706",
    "Shanghai AI Lab": "#0891B2",
    "Z.ai GLM": "#059669",
    "Moonshot Kimi": "#CA8A04",
    "StepFun": "#E11D48",
    "Xiaomi MiMo": "#EA580C",
    "Mistral": "#DC2626",
    "DeepSeek": "#1D4ED8",
}

_LAB_ALIASES: dict[str, str] = {
    "thinking machines": "Thinking Machines",
    "thinkingmachines": "Thinking Machines",
    "inkling": "Thinking Machines",
    "alibaba qwen": "Alibaba Qwen",
    "alibaba": "Alibaba Qwen",
    "qwen": "Alibaba Qwen",
    "google": "Google",
    "gemma": "Google",
    "meta": "Meta",
    "meta-models": "Meta",
    "llama": "Meta",
    "openbmb": "OpenBMB",
    "minicpm": "OpenBMB",
    "baidu": "Baidu",
    "ernie": "Baidu",
    "shanghai ai lab": "Shanghai AI Lab",
    "opengvlab": "Shanghai AI Lab",
    "internvl": "Shanghai AI Lab",
    "z.ai glm": "Z.ai GLM",
    "z.ai": "Z.ai GLM",
    "zai": "Z.ai GLM",
    "zai-org": "Z.ai GLM",
    "glm": "Z.ai GLM",
    "zhipu": "Z.ai GLM",
    "moonshot kimi": "Moonshot Kimi",
    "moonshot": "Moonshot Kimi",
    "moonshotai": "Moonshot Kimi",
    "kimi": "Moonshot Kimi",
    "stepfun": "StepFun",
    "step": "StepFun",
    "xiaomi mimo": "Xiaomi MiMo",
    "xiaomi": "Xiaomi MiMo",
    "mimo": "Xiaomi MiMo",
    "mistral": "Mistral",
    "mistralai": "Mistral",
    "ministral": "Mistral",
    "deepseek": "DeepSeek",
    "deepseek-ai": "DeepSeek",
}

# Architecture marker types
ARCH_DENSE = "dense"
ARCH_SPARSE_MOE = "sparse_moe"
ARCH_LOOPED_MOE = "looped_moe"
ARCH_QUANTIZED_100B_MOE = "quantized_100b_moe"

ARCH_LABELS: dict[str, str] = {
    ARCH_DENSE: "Dense",
    ARCH_SPARSE_MOE: "Sparse MoE",
    ARCH_LOOPED_MOE: "Looped MoE",
    ARCH_QUANTIZED_100B_MOE: "Quantized 100B+ MoE (W4A16)",
}

# Consistency stack colors (VIALS-AA style)
CONSISTENCY_COLORS = {
    "3/3": "#059669",
    "2/3": "#38BDF8",
    "1/3": "#F59E0B",
    "0/3": "#E2E8F0",
}

# Token economy stack colors
TOKEN_COLORS = {
    "input_text": "#94A3B8",
    "image": "#0EA5E9",
    "reasoning": "#6366F1",
    "visible_answer": "#10B981",
}

# Stirrup tool-call anatomy palette
TOOL_COLORS = {
    "view_image": "#2563EB",
    "crop_zoom": "#7C3AED",
    "ocr": "#0891B2",
    "calc": "#059669",
    "inspect": "#D97706",
    "answer_write": "#0D9488",
    "noop": "#CBD5E1",
}

TOOL_LABELS = {
    "view_image": "view_image",
    "crop_zoom": "crop / zoom",
    "ocr": "OCR",
    "calc": "calc",
    "inspect": "inspect",
    "answer_write": "write",
    "noop": "no-op",
}

# Pillar colors
PILLAR_COLORS = {
    "archsibench": "#4F46E5",
    "aecv_uc1": "#0891B2",
    "nomic_aec": "#059669",
    "floorplanqa_fresh": "#7C3AED",
}

# Pricing tier colors
TIER_COLORS = {
    "payg": "#DC2626",
    "ri_1yr": "#D97706",
    "ri_3yr": "#059669",
    "spot": "#2563EB",
}


def xml_escape(text: Any) -> str:
    """Escape text for safe XML element content and double-quoted attributes."""
    return _xml_escape(str(text), {'"': "&quot;", "'": "&#39;"})


def canonical_lab(lab: str | None, model_id: str = "") -> str:
    """Normalize lab name to one of the canonical LAB_COLORS keys."""
    raw = (lab or "").strip()
    if raw in LAB_COLORS:
        return raw
    low = raw.lower()
    if low in _LAB_ALIASES:
        return _LAB_ALIASES[low]
    for alias, canon in _LAB_ALIASES.items():
        if alias in low:
            return canon
    mid = (model_id or "").lower()
    for alias, canon in _LAB_ALIASES.items():
        if alias in mid:
            return canon
    return raw or "Other"


def get_lab_color(lab: str | None, model_id: str = "") -> str:
    """Return consistent categorical hex color for a model's lab."""
    canon = canonical_lab(lab, model_id=model_id)
    return LAB_COLORS.get(canon, "#475569")


def infer_architecture_type(model: dict[str, Any]) -> str:
    """Infer one of the 4 canonical architecture marker types."""
    explicit = str(
        model.get("architecture_type")
        or model.get("arch_kind")
        or model.get("arch_shape")
        or ""
    ).strip().lower()
    if explicit in (ARCH_DENSE, ARCH_SPARSE_MOE, ARCH_LOOPED_MOE, ARCH_QUANTIZED_100B_MOE):
        return explicit
    if explicit == "quant_moe":
        return ARCH_QUANTIZED_100B_MOE
    if "loop" in explicit:
        return ARCH_LOOPED_MOE
    if "quant" in explicit or "w4a16" in explicit or "awq" in explicit or "100b" in explicit:
        return ARCH_QUANTIZED_100B_MOE
    if "moe" in explicit or "sparse" in explicit:
        return ARCH_SPARSE_MOE
    if "dense" in explicit:
        return ARCH_DENSE

    arch_text = " ".join(
        str(model.get(k, "") or "")
        for k in ("architecture", "model_id", "display_name", "quantization")
    ).lower()
    total_params = float(model.get("total_params_b") or 0.0)
    loop_count = int(model.get("loop_count") or 1)

    if loop_count > 1 or "loop" in arch_text or "inkling" in arch_text:
        return ARCH_LOOPED_MOE
    if (total_params >= 95.0 or "107b" in arch_text or "109b" in arch_text or "122b" in arch_text) and (
        "w4" in arch_text or "awq" in arch_text or "4bit" in arch_text or "gptq" in arch_text or "moe" in arch_text
    ):
        return ARCH_QUANTIZED_100B_MOE
    if "moe" in arch_text or "-a3b" in arch_text or "-a4b" in arch_text or "16e" in arch_text:
        return ARCH_SPARSE_MOE
    return ARCH_DENSE


# ---------------------------------------------------------------------------
# SVG Marker Geometry (Dense / Sparse MoE / Looped MoE / Quantized 100B+ MoE)
# ---------------------------------------------------------------------------

def _star_points(cx: float, cy: float, r_outer: float, r_inner: float, n: int = 5) -> str:
    pts: list[str] = []
    start_angle = -math.pi / 2.0
    for i in range(n * 2):
        angle = start_angle + i * math.pi / n
        r = r_outer if i % 2 == 0 else r_inner
        x = cx + r * math.cos(angle)
        y = cy + r * math.sin(angle)
        pts.append(f"{x:.2f},{y:.2f}")
    return " ".join(pts)


def _diamond_points(cx: float, cy: float, r: float) -> str:
    return (
        f"{cx:.2f},{cy - r:.2f} "
        f"{cx + r:.2f},{cy:.2f} "
        f"{cx:.2f},{cy + r:.2f} "
        f"{cx - r:.2f},{cy:.2f}"
    )


def svg_marker(
    cx: float,
    cy: float,
    arch_type: str,
    color: str,
    size: float = 6.5,
    infeasible: bool = False,
    title: str | None = None,
) -> str:
    """Render an architecture-coded SVG marker with clean white halo for overlap clarity."""
    t_elem = f"<title>{xml_escape(title)}</title>" if title else ""
    if infeasible:
        pts = _diamond_points(cx, cy, size * 1.1) if "moe" in arch_type else ""
        if pts:
            return (
                f'<polygon points="{pts}" fill="url(#hatch-infeasible)" '
                f'stroke="{COLORS["infeasible_stroke"]}" stroke-width="1.6" '
                f'stroke-dasharray="2.5,1.5">{t_elem}</polygon>'
            )
        return (
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{size:.2f}" fill="url(#hatch-infeasible)" '
            f'stroke="{COLORS["infeasible_stroke"]}" stroke-width="1.6" '
            f'stroke-dasharray="2.5,1.5">{t_elem}</circle>'
        )

    if arch_type == ARCH_LOOPED_MOE:
        pts = _star_points(cx, cy, r_outer=size * 1.42, r_inner=size * 0.62, n=5)
        return (
            f'<polygon points="{pts}" fill="{color}" stroke="#FFFFFF" '
            f'stroke-width="1.4" stroke-linejoin="round">{t_elem}</polygon>'
        )
    if arch_type == ARCH_QUANTIZED_100B_MOE:
        pts = _diamond_points(cx, cy, size * 1.18)
        return (
            f'<polygon points="{pts}" fill="#FFFFFF" stroke="{color}" '
            f'stroke-width="2.6" stroke-linejoin="round">{t_elem}</polygon>'
        )
    if arch_type == ARCH_SPARSE_MOE:
        pts = _diamond_points(cx, cy, size * 1.18)
        return (
            f'<polygon points="{pts}" fill="{color}" stroke="#FFFFFF" '
            f'stroke-width="1.5" stroke-linejoin="round">{t_elem}</polygon>'
        )
    # Default: Dense -> crisp circle
    return (
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{size:.2f}" fill="{color}" '
        f'stroke="#FFFFFF" stroke-width="1.6">{t_elem}</circle>'
    )


# ---------------------------------------------------------------------------
# Numeric Scales & Nice Tick Generators
# ---------------------------------------------------------------------------

def nice_linear_ticks(vmin: float, vmax: float, target_count: int = 5) -> tuple[float, float, list[float]]:
    """Compute clean 1-2-5 linear axis bounds and ticks."""
    if not (math.isfinite(vmin) and math.isfinite(vmax)):
        return 0.0, 100.0, [0.0, 25.0, 50.0, 75.0, 100.0]
    if abs(vmax - vmin) < 1e-12:
        pad = max(abs(vmin) * 0.15, 1.0)
        vmin -= pad
        vmax += pad
    span = vmax - vmin
    raw_step = span / max(target_count, 2)
    exp = math.floor(math.log10(raw_step))
    frac = raw_step / (10.0 ** exp)
    if frac <= 1.0:
        nice_frac = 1.0
    elif frac <= 2.0:
        nice_frac = 2.0
    elif frac <= 2.5:
        nice_frac = 2.5
    elif frac <= 5.0:
        nice_frac = 5.0
    else:
        nice_frac = 10.0
    step = nice_frac * (10.0 ** exp)
    lo = math.floor(vmin / step) * step
    hi = math.ceil(vmax / step) * step
    ticks: list[float] = []
    cur = lo
    guard = 0
    while cur <= hi + step * 1e-6 and guard < 100:
        val = 0.0 if abs(cur) < step * 1e-9 else round(cur, 10)
        ticks.append(val)
        cur += step
        guard += 1
    return lo, hi, ticks


def nice_log_ticks(vmin: float, vmax: float) -> tuple[float, float, list[float], list[float]]:
    """Compute clean base-10 log-scale bounds, major ticks (1-2-5), and minor ticks."""
    pos_min = max(vmin, 1e-6)
    pos_max = max(vmax, pos_min * 1.5)
    log_lo = math.log10(pos_min)
    log_hi = math.log10(pos_max)
    # Give a subtle clean pad on log scale
    span = max(log_hi - log_lo, 0.45)
    pad_lo = log_lo - span * 0.08
    pad_hi = log_hi + span * 0.10
    lo_val = 10.0 ** pad_lo
    hi_val = 10.0 ** pad_hi

    exp_lo = math.floor(pad_lo) - 1
    exp_hi = math.ceil(pad_hi) + 1
    major_mults = (1.0, 2.0, 5.0) if (pad_hi - pad_lo) <= 2.6 else (1.0, 3.0) if (pad_hi - pad_lo) <= 3.5 else (1.0,)
    majors: list[float] = []
    minors: list[float] = []
    for e in range(exp_lo, exp_hi + 1):
        base = 10.0 ** e
        for m in range(1, 10):
            v = m * base
            if lo_val * 0.999 <= v <= hi_val * 1.001:
                if float(m) in major_mults:
                    majors.append(v)
                else:
                    minors.append(v)
    if len(majors) < 2:
        majors = [pos_min, math.sqrt(pos_min * pos_max), pos_max]
    return lo_val, hi_val, majors, minors


@dataclass(frozen=True)
class LinearScale:
    d_min: float
    d_max: float
    r_min: float
    r_max: float

    def __call__(self, val: float) -> float:
        span = self.d_max - self.d_min
        if abs(span) < 1e-12:
            return (self.r_min + self.r_max) * 0.5
        t = (val - self.d_min) / span
        return self.r_min + t * (self.r_max - self.r_min)


@dataclass(frozen=True)
class LogScale:
    d_min: float
    d_max: float
    r_min: float
    r_max: float

    def __call__(self, val: float) -> float:
        v = max(val, self.d_min * 0.5, 1e-9)
        lo = math.log10(max(self.d_min, 1e-9))
        hi = math.log10(max(self.d_max, max(self.d_min, 1e-9) * 1.01))
        t = (math.log10(v) - lo) / max(hi - lo, 1e-12)
        return self.r_min + t * (self.r_max - self.r_min)


# ---------------------------------------------------------------------------
# Pareto Frontier Computation
# ---------------------------------------------------------------------------

def compute_pareto_frontier(
    points: Sequence[Any],
    minimize_x: bool = True,
    maximize_y: bool = True,
    x_key: Callable[[Any], float] | None = None,
    y_key: Callable[[Any], float] | None = None,
) -> list[Any]:
    """Compute exact non-dominated Pareto frontier sorted monotonically along X.

    Each element in `points` may be a dict with 'x'/'y', a (x, y, ...) tuple,
    or any object with custom `x_key`/`y_key` extractors.
    Non-finite points are excluded cleanly.
    """
    def _get_x(p: Any) -> float:
        if x_key is not None:
            return float(x_key(p))
        if isinstance(p, dict):
            return float(p["x"])
        return float(p[0])

    def _get_y(p: Any) -> float:
        if y_key is not None:
            return float(y_key(p))
        if isinstance(p, dict):
            return float(p["y"])
        return float(p[1])

    extracted: list[tuple[float, float, int, Any]] = []
    for idx, p in enumerate(points):
        try:
            xv = _get_x(p)
            yv = _get_y(p)
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if math.isfinite(xv) and math.isfinite(yv):
            extracted.append((xv, yv, idx, p))

    if not extracted:
        return []

    # Sort best-X first; on X ties, best-Y first
    extracted.sort(
        key=lambda item: (
            item[0] if minimize_x else -item[0],
            -item[1] if maximize_y else item[1],
            item[2],
        )
    )

    frontier: list[tuple[float, float, Any]] = []
    best_y = -math.inf if maximize_y else math.inf
    last_x: float | None = None
    eps = 1e-12

    for xv, yv, _, orig in extracted:
        # Handle identical X: only the best Y (already sorted first) can be non-dominated
        if last_x is not None and abs(xv - last_x) <= eps:
            continue
        is_better_y = (yv > best_y + eps) if maximize_y else (yv < best_y - eps)
        if not frontier or is_better_y:
            frontier.append((xv, yv, orig))
            best_y = yv
            last_x = xv

    # Return sorted ascending along X for clean polyline rendering
    frontier.sort(key=lambda item: item[0])
    return [item[2] for item in frontier]


# ---------------------------------------------------------------------------
# Text Measurement & Greedy 2D Label Collision-Avoidance Solver
# ---------------------------------------------------------------------------

def estimate_text_width(text: str, font_size: float = 11.0, mono: bool = False) -> float:
    """Estimate rendered text width in SVG pixels calibrated for Inter / IBM Plex Mono."""
    if not text:
        return 0.0
    if mono:
        return len(text) * font_size * 0.62
    total = 0.0
    for ch in text:
        if ch in "ilIjft1.,:;!|'\"()[] ":
            total += 0.34
        elif ch in "mwMW@#%&":
            total += 0.84
        elif ch.isupper():
            total += 0.67
        elif ch.isdigit():
            total += 0.58
        else:
            total += 0.54
    return total * font_size


@dataclass
class LabelSpec:
    id: str
    anchor_x: float
    anchor_y: float
    text: str
    subtext: str = ""
    font_size: float = 11.0
    sub_font_size: float = 9.5
    priority: float = 0.0
    marker_radius: float = 7.5
    color: str = COLORS["ink_primary"]
    bold: bool = False


@dataclass
class PlacedLabel:
    spec: LabelSpec
    x: float  # left edge of box
    y: float  # top edge of box
    width: float
    height: float
    leader_line: bool = False
    leader_target_x: float = 0.0
    leader_target_y: float = 0.0


def _rect_overlap(
    ax: float, ay: float, aw: float, ah: float,
    bx: float, by: float, bw: float, bh: float,
    pad: float = 0.0,
) -> tuple[float, float]:
    ox = min(ax + aw + pad, bx + bw + pad) - max(ax - pad, bx - pad)
    oy = min(ay + ah + pad, by + bh + pad) - max(ay - pad, by - pad)
    if ox > 0.0 and oy > 0.0:
        return ox, oy
    return 0.0, 0.0


def _point_to_rect_dist(px: float, py: float, rx: float, ry: float, rw: float, rh: float) -> tuple[float, float, float]:
    """Return (distance, nearest_x, nearest_y) from point (px, py) to rect."""
    nx = min(max(px, rx), rx + rw)
    ny = min(max(py, ry), ry + rh)
    return math.hypot(px - nx, py - ny), nx, ny


def resolve_label_collisions(
    specs: Sequence[LabelSpec],
    bounds: tuple[float, float, float, float],
    padding: float = 4.0,
    max_iter: int = 220,
    extra_obstacles: Sequence[tuple[float, float, float, float]] = (),
) -> list[PlacedLabel]:
    """Place scatter inline labels with zero overlap using candidate search + 2D repulsion.

    Args:
        specs: List of LabelSpec objects anchored to scatter points.
        bounds: (x_min, y_min, x_max, y_max) inner plot area.
        padding: Minimum clear gap between label bounding boxes.
        max_iter: Maximum greedy repulsion iterations.
        extra_obstacles: Optional list of (x, y, w, h) fixed obstacle rects (e.g. badges).
    """
    if not specs:
        return []

    x_min, y_min, x_max, y_max = bounds
    inner_pad = 3.0

    # Precompute box dimensions
    box_dims: list[tuple[float, float]] = []
    for sp in specs:
        w1 = estimate_text_width(sp.text, sp.font_size, mono=False) * (1.05 if sp.bold else 1.0)
        w2 = estimate_text_width(sp.subtext, sp.sub_font_size, mono=True) if sp.subtext else 0.0
        w = max(w1, w2) + 8.0
        h = (sp.font_size + 4.0) + ((sp.sub_font_size + 3.0) if sp.subtext else 0.0)
        box_dims.append((w, h))

    # Order placement: highest priority first, then top-most Y, then left-most X
    order = sorted(
        range(len(specs)),
        key=lambda i: (-specs[i].priority, specs[i].anchor_y, specs[i].anchor_x, i),
    )

    placed_coords: dict[int, list[float]] = {}  # idx -> [x, y]
    all_anchors = [(sp.anchor_x, sp.anchor_y, sp.marker_radius + 3.0) for sp in specs]

    def _clamp(lx: float, ly: float, w: float, h: float) -> tuple[float, float]:
        cx = min(max(lx, x_min + inner_pad), max(x_min + inner_pad, x_max - inner_pad - w))
        cy = min(max(ly, y_min + inner_pad), max(y_min + inner_pad, y_max - inner_pad - h))
        return cx, cy

    # Phase 1: Greedy 12-candidate placement per label
    for idx in order:
        sp = specs[idx]
        w, h = box_dims[idx]
        r = sp.marker_radius + 5.0
        candidates: list[tuple[float, float, float]] = [
            # (lx, ly, directional_preference_penalty)
            (sp.anchor_x + r, sp.anchor_y - h * 0.5, 0.0),          # E (preferred)
            (sp.anchor_x + r * 0.85, sp.anchor_y - h - r * 0.45, 0.4),  # NE
            (sp.anchor_x + r * 0.85, sp.anchor_y + r * 0.45, 0.5),  # SE
            (sp.anchor_x - w * 0.5, sp.anchor_y - h - r * 0.8, 0.8),  # N
            (sp.anchor_x - w * 0.5, sp.anchor_y + r * 0.8, 1.0),    # S
            (sp.anchor_x - w - r, sp.anchor_y - h * 0.5, 1.2),      # W
            (sp.anchor_x - w - r * 0.85, sp.anchor_y - h - r * 0.45, 1.5),  # NW
            (sp.anchor_x - w - r * 0.85, sp.anchor_y + r * 0.45, 1.6),      # SW
            # Second ring (farther out)
            (sp.anchor_x + r + 18.0, sp.anchor_y - h - 10.0, 2.5),
            (sp.anchor_x + r + 18.0, sp.anchor_y + 10.0, 2.6),
            (sp.anchor_x - w - r - 18.0, sp.anchor_y - h - 10.0, 3.0),
            (sp.anchor_x - w - r - 18.0, sp.anchor_y + 10.0, 3.1),
        ]

        best_score = math.inf
        best_xy = _clamp(candidates[0][0], candidates[0][1], w, h)
        for raw_lx, raw_ly, dir_pen in candidates:
            lx, ly = _clamp(raw_lx, raw_ly, w, h)
            clamp_shift = math.hypot(lx - raw_lx, ly - raw_ly)
            score = dir_pen + clamp_shift * 0.35

            # Overlap with already placed labels
            for oidx, (ox0, oy0) in placed_coords.items():
                ow, oh = box_dims[oidx]
                ovx, ovy = _rect_overlap(lx, ly, w, h, ox0, oy0, ow, oh, pad=padding * 0.5)
                if ovx > 0.0 and ovy > 0.0:
                    score += 1000.0 + ovx * ovy * 2.5

            # Overlap with fixed obstacles (badges/legends)
            for obx, oby, obw, obh in extra_obstacles:
                ovx, ovy = _rect_overlap(lx, ly, w, h, obx, oby, obw, obh, pad=padding * 0.5)
                if ovx > 0.0 and ovy > 0.0:
                    score += 800.0 + ovx * ovy * 2.0

            # Overlap with any scatter point marker
            for ax, ay, ar in all_anchors:
                d, _, _ = _point_to_rect_dist(ax, ay, lx, ly, w, h)
                if d < ar:
                    score += 160.0 + (ar - d) * 25.0

            if score < best_score:
                best_score = score
                best_xy = (lx, ly)

        placed_coords[idx] = [best_xy[0], best_xy[1]]

    # Phase 2: Iterative 2D repulsion to eliminate any residual overlaps
    n = len(specs)
    half_pad = padding * 0.5
    for it in range(max_iter):
        max_pen = 0.0
        disps = [[0.0, 0.0] for _ in range(n)]

        # Pairwise label-label repulsion
        for i in range(n):
            xi, yi = placed_coords[i]
            wi, hi = box_dims[i]
            cxi, cyi = xi + wi * 0.5, yi + hi * 0.5
            for j in range(i + 1, n):
                xj, yj = placed_coords[j]
                wj, hj = box_dims[j]
                ovx, ovy = _rect_overlap(xi, yi, wi, hi, xj, yj, wj, hj, pad=half_pad)
                if ovx > 0.0 and ovy > 0.0:
                    max_pen = max(max_pen, min(ovx, ovy))
                    cxj, cyj = xj + wj * 0.5, yj + hj * 0.5
                    dx = cxi - cxj
                    dy = cyi - cyj
                    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                        # Deterministic tie-break
                        dy = -1.0 if i < j else 1.0
                        dx = -0.35 if (i % 2 == 0) else 0.35
                    # Prefer separating along vertical axis (readability) unless horizontal overlap is much smaller
                    if ovy <= ovx * 1.45:
                        push = (ovy * 0.55) + 0.6
                        sgn = -1.0 if dy <= 0 else 1.0
                        disps[i][1] += sgn * push
                        disps[j][1] -= sgn * push
                        # Tiny horizontal jitter to escape vertical wall pinning
                        if it > 40:
                            hsgn = -1.0 if dx <= 0 else 1.0
                            disps[i][0] += hsgn * 0.8
                            disps[j][0] -= hsgn * 0.8
                    else:
                        push = (ovx * 0.55) + 0.6
                        sgn = -1.0 if dx <= 0 else 1.0
                        disps[i][0] += sgn * push
                        disps[j][0] -= sgn * push

        # Repulsion from fixed obstacles
        for i in range(n):
            xi, yi = placed_coords[i]
            wi, hi = box_dims[i]
            cxi, cyi = xi + wi * 0.5, yi + hi * 0.5
            for obx, oby, obw, obh in extra_obstacles:
                ovx, ovy = _rect_overlap(xi, yi, wi, hi, obx, oby, obw, obh, pad=half_pad)
                if ovx > 0.0 and ovy > 0.0:
                    max_pen = max(max_pen, min(ovx, ovy))
                    if ovy <= ovx:
                        sgn = -1.0 if cyi < oby + obh * 0.5 else 1.0
                        disps[i][1] += sgn * (ovy + 1.0)
                    else:
                        sgn = -1.0 if cxi < obx + obw * 0.5 else 1.0
                        disps[i][0] += sgn * (ovx + 1.0)

        # Gentle marker clearance (only if no severe box-box overlap remains)
        if max_pen < 2.0:
            for i in range(n):
                xi, yi = placed_coords[i]
                wi, hi = box_dims[i]
                cxi, cyi = xi + wi * 0.5, yi + hi * 0.5
                for ax, ay, ar in all_anchors:
                    d, _, _ = _point_to_rect_dist(ax, ay, xi, yi, wi, hi)
                    if d < ar - 1.5:
                        vx = cxi - ax
                        vy = cyi - ay
                        norm = math.hypot(vx, vy) or 1.0
                        push = (ar - d) * 0.45
                        disps[i][0] += (vx / norm) * push
                        disps[i][1] += (vy / norm) * push

        if max_pen <= 1e-6 and all(abs(d[0]) < 0.05 and abs(d[1]) < 0.05 for d in disps):
            break

        for i in range(n):
            wi, hi = box_dims[i]
            nx, ny = _clamp(placed_coords[i][0] + disps[i][0], placed_coords[i][1] + disps[i][1], wi, hi)
            placed_coords[i][0] = nx
            placed_coords[i][1] = ny

    results: list[PlacedLabel] = []
    for i, sp in enumerate(specs):
        lx, ly = placed_coords[i]
        w, h = box_dims[i]
        dist, tx, ty = _point_to_rect_dist(sp.anchor_x, sp.anchor_y, lx, ly, w, h)
        results.append(
            PlacedLabel(
                spec=sp,
                x=lx,
                y=ly,
                width=w,
                height=h,
                leader_line=(dist > sp.marker_radius + 7.5),
                leader_target_x=tx,
                leader_target_y=ty,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Color Interpolation Helpers (Heatmaps & Tints)
# ---------------------------------------------------------------------------

def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{max(0, min(255, r)):02X}{max(0, min(255, g)):02X}{max(0, min(255, b)):02X}"


def lerp_color(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = hex_to_rgb(c1)
    r2, g2, b2 = hex_to_rgb(c2)
    return rgb_to_hex(
        round(r1 + (r2 - r1) * t),
        round(g1 + (g2 - g1) * t),
        round(b1 + (b2 - b1) * t),
    )


def heatmap_color(score_0_100: float) -> tuple[str, str]:
    """Return (cell_fill_hex, text_ink_hex) on a crisp Artificial Analysis indigo-slate ramp."""
    t = max(0.0, min(1.0, score_0_100 / 100.0))
    stops = [
        (0.00, "#F1F5F9"),
        (0.35, "#E0E7FF"),
        (0.60, "#A5B4FC"),
        (0.80, "#6366F1"),
        (1.00, "#312E81"),
    ]
    fill = stops[-1][1]
    for idx in range(len(stops) - 1):
        t0, c0 = stops[idx]
        t1, c1 = stops[idx + 1]
        if t <= t1:
            local = (t - t0) / max(t1 - t0, 1e-9)
            fill = lerp_color(c0, c1, local)
            break
    # Relative luminance for contrast-safe label ink
    r, g, b = hex_to_rgb(fill)
    lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    ink = "#FFFFFF" if lum < 0.56 else "#0F172A"
    return fill, ink


# ---------------------------------------------------------------------------
# SVG Card Canvas Builder
# ---------------------------------------------------------------------------

@dataclass
class SVGCanvas:
    """Publication-grade Artificial Analysis-style pure vector SVG card builder."""

    width: int
    height: int
    title: str
    subtitle: str
    direction_badge: str = ""
    footer: str = METHODOLOGY_FOOTER
    top_right_tag: str = "Single 1× A100 80GB · vLLM"
    elements: list[str] = field(default_factory=list)
    extra_defs: list[str] = field(default_factory=list)

    def add(self, snippet: str) -> None:
        if snippet:
            self.elements.append(snippet)

    def add_def(self, snippet: str) -> None:
        if snippet:
            self.extra_defs.append(snippet)

    def add_plot_surface(self, x: float, y: float, w: float, h: float, rx: float = 6.0) -> None:
        self.add(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'rx="{rx:.1f}" fill="{COLORS["plot_bg"]}" stroke="none"/>'
        )

    def add_axes_l_spines(self, x: float, y: float, w: float, h: float) -> None:
        """Draw clean bottom + left axes only (zero top/right box spines)."""
        self.add(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x:.2f}" y2="{y + h:.2f}" '
            f'stroke="{COLORS["axis"]}" stroke-width="1.25"/>'
        )
        self.add(
            f'<line x1="{x:.2f}" y1="{y + h:.2f}" x2="{x + w:.2f}" y2="{y + h:.2f}" '
            f'stroke="{COLORS["axis"]}" stroke-width="1.25"/>'
        )

    def add_gridline_h(self, x1: float, x2: float, y: float, major: bool = True) -> None:
        opacity = "1.0" if major else "0.5"
        dash = ' stroke-dasharray="3,3"' if major else ' stroke-dasharray="1.5,3"'
        self.add(
            f'<line x1="{x1:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y:.2f}" '
            f'stroke="{COLORS["grid"]}" stroke-width="1"{dash} opacity="{opacity}"/>'
        )

    def add_gridline_v(self, x: float, y1: float, y2: float, major: bool = True) -> None:
        opacity = "1.0" if major else "0.45"
        dash = ' stroke-dasharray="3,3"' if major else ' stroke-dasharray="1.5,3"'
        self.add(
            f'<line x1="{x:.2f}" y1="{y1:.2f}" x2="{x:.2f}" y2="{y2:.2f}" '
            f'stroke="{COLORS["grid"]}" stroke-width="1"{dash} opacity="{opacity}"/>'
        )

    def add_pill(
        self,
        x: float,
        y: float,
        text: str,
        bg: str = COLORS["pareto_pill_bg"],
        border: str = COLORS["pareto_pill_border"],
        ink: str = COLORS["pareto_pill_ink"],
        font_size: float = 10.5,
        mono: bool = False,
        anchor: str = "start",
    ) -> tuple[float, float, float, float]:
        """Draw a crisp rounded pill badge and return its bounding box (bx, by, bw, bh)."""
        tw = estimate_text_width(text, font_size, mono=mono)
        bw = tw + 16.0
        bh = font_size + 10.0
        bx = x if anchor == "start" else (x - bw if anchor == "end" else x - bw * 0.5)
        by = y
        cls = "mono" if mono else "sans"
        self.add(
            f'<g>'
            f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bw:.2f}" height="{bh:.2f}" '
            f'rx="{bh * 0.5:.2f}" fill="{bg}" stroke="{border}" stroke-width="1"/>'
            f'<text x="{bx + bw * 0.5:.2f}" y="{by + bh * 0.5 + font_size * 0.35:.2f}" '
            f'text-anchor="middle" class="{cls}" font-size="{font_size:.1f}" font-weight="600" '
            f'fill="{ink}">{xml_escape(text)}</text>'
            f'</g>'
        )
        return bx, by, bw, bh

    def add_arch_legend(self, x: float, y: float, include_pareto: bool = True, include_ri_whisker: bool = False) -> float:
        """Render a compact horizontal legend bar and return the ending X position."""
        cx = x
        items = [
            (ARCH_DENSE, "Dense"),
            (ARCH_SPARSE_MOE, "Sparse MoE"),
            (ARCH_LOOPED_MOE, "Looped MoE"),
            (ARCH_QUANTIZED_100B_MOE, "Quantized 100B+ MoE (W4A16)"),
        ]
        for arch, label in items:
            self.add(svg_marker(cx + 6.0, y - 3.5, arch, "#475569", size=5.0))
            self.add(
                f'<text x="{cx + 16.0:.2f}" y="{y:.2f}" class="sans" font-size="10.5" '
                f'fill="{COLORS["ink_secondary"]}">{xml_escape(label)}</text>'
            )
            cx += 30.0 + estimate_text_width(label, 10.5) * 1.04

        if include_pareto:
            self.add(
                f'<line x1="{cx + 4.0:.2f}" y1="{y - 3.5:.2f}" x2="{cx + 24.0:.2f}" y2="{y - 3.5:.2f}" '
                f'stroke="{COLORS["pareto_line"]}" stroke-width="2" stroke-dasharray="5,3"/>'
            )
            lbl = "Pareto frontier"
            self.add(
                f'<text x="{cx + 30.0:.2f}" y="{y:.2f}" class="sans" font-size="10.5" '
                f'font-weight="600" fill="{COLORS["pareto_line"]}">{lbl}</text>'
            )
            cx += 44.0 + estimate_text_width(lbl, 10.5) * 1.04

        if include_ri_whisker:
            self.add(
                f'<line x1="{cx + 4.0:.2f}" y1="{y - 3.5:.2f}" x2="{cx + 22.0:.2f}" y2="{y - 3.5:.2f}" '
                f'stroke="{COLORS["ink_muted"]}" stroke-width="1.6"/>'
                f'<line x1="{cx + 4.0:.2f}" y1="{y - 7.0:.2f}" x2="{cx + 4.0:.2f}" y2="{y:.2f}" '
                f'stroke="{COLORS["ink_muted"]}" stroke-width="1.6"/>'
                f'<circle cx="{cx + 22.0:.2f}" cy="{y - 3.5:.2f}" r="3.2" fill="{COLORS["ink_muted"]}"/>'
            )
            lbl = "3-Yr RI ← PAYG @ 50% util"
            self.add(
                f'<text x="{cx + 30.0:.2f}" y="{y:.2f}" class="sans" font-size="10.5" '
                f'fill="{COLORS["ink_muted"]}">{xml_escape(lbl)}</text>'
            )
            cx += 38.0 + estimate_text_width(lbl, 10.5)

        return cx

    def add_lab_legend(self, labs: Iterable[str], x: float, y: float, max_width: float) -> float:
        """Render wrapping compact lab color swatches and return bottom Y."""
        seen: list[str] = []
        for lab in labs:
            c = canonical_lab(lab)
            if c not in seen:
                seen.append(c)
        cx = x
        cy = y
        for lab in seen:
            col = get_lab_color(lab)
            item_w = 16.0 + estimate_text_width(lab, 10.5) + 12.0
            if cx + item_w > x + max_width and cx > x:
                cx = x
                cy += 18.0
            self.add(
                f'<circle cx="{cx + 4.5:.2f}" cy="{cy - 3.5:.2f}" r="4.0" fill="{col}"/>'
                f'<text x="{cx + 13.0:.2f}" y="{cy:.2f}" class="sans" font-size="10.5" '
                f'fill="{COLORS["ink_secondary"]}">{xml_escape(lab)}</text>'
            )
            cx += item_w
        return cy

    def render(self) -> str:
        """Serialize complete standalone SVG document."""
        w, h = self.width, self.height
        footer_y = h - 18.0
        divider_y = h - 38.0

        badge_svg = ""
        if self.direction_badge:
            bw = estimate_text_width(self.direction_badge, 10.5) + 16.0
            bx = w - 32.0 - bw
            by = 22.0
            badge_svg = (
                f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bw:.2f}" height="22.0" rx="11.0" '
                f'fill="{COLORS["plot_bg"]}" stroke="{COLORS["card_border"]}" stroke-width="1"/>'
                f'<text x="{bx + bw * 0.5:.2f}" y="{by + 14.5:.2f}" text-anchor="middle" '
                f'class="sans" font-size="10.5" font-weight="600" fill="{COLORS["ink_secondary"]}">'
                f'{xml_escape(self.direction_badge)}</text>'
            )
        elif self.top_right_tag:
            bw = estimate_text_width(self.top_right_tag, 10.5) + 16.0
            bx = w - 32.0 - bw
            by = 22.0
            badge_svg = (
                f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bw:.2f}" height="22.0" rx="11.0" '
                f'fill="{COLORS["plot_bg"]}" stroke="{COLORS["card_border"]}" stroke-width="1"/>'
                f'<text x="{bx + bw * 0.5:.2f}" y="{by + 14.5:.2f}" text-anchor="middle" '
                f'class="sans" font-size="10.5" font-weight="600" fill="{COLORS["ink_muted"]}">'
                f'{xml_escape(self.top_right_tag)}</text>'
            )

        extra_defs_str = "\n    ".join(self.extra_defs)
        body_str = "\n  ".join(self.elements)

        return (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-label="{xml_escape(self.title)}">\n'
            f'  <defs>\n'
            f'    <style><![CDATA[\n'
            f'      .sans {{ font-family: {FONT_SANS}; }}\n'
            f'      .mono {{ font-family: {FONT_MONO}; font-variant-numeric: tabular-nums; }}\n'
            f'      .title {{ font-family: {FONT_SANS}; font-size: 20px; font-weight: 700; fill: {COLORS["ink_primary"]}; letter-spacing: -0.02em; }}\n'
            f'      .subtitle {{ font-family: {FONT_SANS}; font-size: 13px; font-weight: 400; fill: {COLORS["ink_muted"]}; }}\n'
            f'      .section-title {{ font-family: {FONT_SANS}; font-size: 13px; font-weight: 700; fill: {COLORS["ink_primary"]}; }}\n'
            f'      .axis-title {{ font-family: {FONT_SANS}; font-size: 11.5px; font-weight: 600; fill: {COLORS["ink_secondary"]}; }}\n'
            f'      .tick {{ font-family: {FONT_MONO}; font-size: 10.5px; font-variant-numeric: tabular-nums; fill: {COLORS["ink_muted"]}; }}\n'
            f'      .footer {{ font-family: {FONT_SANS}; font-size: 10.5px; fill: {COLORS["ink_muted"]}; }}\n'
            f'    ]]></style>\n'
            f'    <pattern id="hatch-infeasible" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">\n'
            f'      <rect width="6" height="6" fill="#F8FAFC"/>\n'
            f'      <line x1="0" y1="0" x2="0" y2="6" stroke="#CBD5E1" stroke-width="2"/>\n'
            f'    </pattern>\n'
            f'    {extra_defs_str}\n'
            f'  </defs>\n'
            f'  <!-- Outer Pure-White Card -->\n'
            f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" ry="12" '
            f'fill="{COLORS["card_bg"]}" stroke="{COLORS["card_border"]}" stroke-width="1"/>\n'
            f'  <!-- Header -->\n'
            f'  <text x="32" y="40" class="title">{xml_escape(self.title)}</text>\n'
            f'  <text x="32" y="61" class="subtitle">{xml_escape(self.subtitle)}</text>\n'
            f'  {badge_svg}\n'
            f'  <!-- Plot Content -->\n'
            f'  {body_str}\n'
            f'  <!-- Methodology Footer Stamp -->\n'
            f'  <line x1="32" y1="{divider_y:.2f}" x2="{w - 32}" y2="{divider_y:.2f}" '
            f'stroke="{COLORS["card_border"]}" stroke-width="1"/>\n'
            f'  <text x="32" y="{footer_y:.2f}" class="footer">{xml_escape(self.footer)}</text>\n'
            f'  <text x="{w - 32}" y="{footer_y:.2f}" text-anchor="end" class="mono" font-size="10" '
            f'fill="{COLORS["ink_subtle"]}">open-weight · single-GPU envelope</text>\n'
            f'</svg>\n'
        )
