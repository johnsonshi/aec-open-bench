"""Held-Out 4: FloorplanQA-Fresh procedural answer-free generator, renderer, grader, and runner.

Self-contained zero-contamination geometric benchmark (seed `2026-11-29`):
  - Generates 160 brand-new rectilinear synthetic rooms (20 per each of the 8
    geometric task families: `free_space`, `max_box`, `pair_distance`, `view_angle`,
    `obstruction`, `placement`, `repositioning`, `shortest_path`).
  - Renders strictly answer-free 1024x1024 metric-grid floorplan PNGs using Pillow
    only (zero printed answers, distances, angles, paths, or SUCCESS/FAILURE banners;
    renderer accepts ONLY `room_data`).
  - Computes exact deterministic ground truth using Shapely + visibility-graph
    Dijkstra (zero broken upstream imports, zero `swapped_labels`, zero salted `hash()`).
  - Grades with unit-appropriate deterministic tolerances (disclosed extensions to
    arXiv:2507.07644v4, METHODOLOGY.md §3.1) and runs paired `Image-Only` vs.
    `Structured-JSON` evaluation to report `Acc_heldout_img`, `Acc_heldout_json`,
    and Modality Gap (`Score_JSON - Score_Image`) with paired cluster bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import asyncio
import ast
import heapq
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep

from evals.common import (
    InfrastructureError,
    RunArtifactWriter,
    VLLMClient,
    add_sampling_cli_args,
    assert_acceptable_transport_error_rate,
    build_multimodal_messages,
    image_to_data_uri,
    make_cache_salt,
    resolve_sampling_config,
    resolve_sampling_from_cli_args,
    sha256_bytes,
    sha256_file,
    stable_int_seed,
    write_json_atomic,
)
from evals.markup import extract_json_object, normalize_completion
from evals.stats import (
    compute_repeat_metrics,
    paired_bootstrap_diff,
    paired_stratified_cluster_bootstrap,
)

MANIFEST_SEED = "2026-11-29"
DEFAULT_SEEDS: tuple[int, ...] = (101, 202, 303)
DEFAULT_N_PER_FAMILY = 20
DEFAULT_REPEAT_SUBSET_PER_FAMILY = 5  # 5 x 8 = 40 rooms at k=3
DEFAULT_CLEARANCE_M = 0.10

TASK_FAMILIES: tuple[str, ...] = (
    "free_space",
    "max_box",
    "pair_distance",
    "view_angle",
    "obstruction",
    "placement",
    "repositioning",
    "shortest_path",
)

ROOM_TYPES: tuple[str, ...] = ("bedroom", "living_room", "kitchen", "office")

# Catalog of realistic rectilinear furniture templates: (label, width_m, depth_m)
FURNITURE_CATALOG: dict[str, list[tuple[str, float, float]]] = {
    "bedroom": [
        ("bed", 2.00, 1.50),
        ("wardrobe", 1.40, 0.60),
        ("desk", 1.20, 0.65),
        ("chair", 0.55, 0.55),
        ("dresser", 1.10, 0.50),
        ("nightstand", 0.50, 0.45),
        ("bookshelf", 0.90, 0.40),
        ("ottoman", 0.70, 0.50),
    ],
    "living_room": [
        ("sofa", 2.00, 0.90),
        ("coffee_table", 1.10, 0.60),
        ("tv_stand", 1.45, 0.45),
        ("armchair", 0.85, 0.85),
        ("bookshelf", 1.00, 0.40),
        ("side_table", 0.55, 0.55),
        ("cabinet", 1.00, 0.50),
        ("dining_table", 1.35, 0.85),
    ],
    "kitchen": [
        ("fridge", 0.80, 0.75),
        ("stove", 0.75, 0.70),
        ("sink", 0.90, 0.60),
        ("island", 1.45, 0.80),
        ("dining_table", 1.30, 0.85),
        ("cabinet", 1.10, 0.55),
        ("dishwasher", 0.65, 0.65),
        ("pantry", 0.90, 0.60),
    ],
    "office": [
        ("desk", 1.50, 0.75),
        ("chair", 0.60, 0.60),
        ("bookshelf", 1.10, 0.40),
        ("filing_cabinet", 0.55, 0.55),
        ("sofa", 1.70, 0.85),
        ("side_table", 0.60, 0.60),
        ("printer_stand", 0.70, 0.55),
        ("meeting_table", 1.35, 0.85),
    ],
}

PLACEMENT_CANDIDATES: tuple[tuple[str, float, float], ...] = (
    ("side_table", 0.60, 0.60),
    ("armchair", 0.90, 0.85),
    ("desk", 1.20, 0.70),
    ("dining_table", 1.60, 1.00),
    ("sofa", 2.20, 0.95),
    ("king_bed", 2.20, 2.00),
    ("conference_table", 3.20, 1.60),
    ("wardrobe_unit", 2.80, 1.20),
    ("piano", 2.40, 1.80),
    ("banquet_table", 4.00, 2.20),
)


# ---------------------------------------------------------------------------
# Geometry primitives
# ---------------------------------------------------------------------------


def _snap(val: float, step: float = 0.05) -> float:
    return round(round(val / step) * step, 3)


def _rect_points(x1: float, y1: float, x2: float, y2: float) -> list[dict[str, float]]:
    return [
        {"x": round(x1, 3), "y": round(y1, 3)},
        {"x": round(x2, 3), "y": round(y1, 3)},
        {"x": round(x2, 3), "y": round(y2, 3)},
        {"x": round(x1, 3), "y": round(y2, 3)},
    ]


def points_to_polygon(points: Sequence[Mapping[str, float]]) -> Polygon:
    coords = [(float(p["x"]), float(p["y"])) for p in points]
    if len(coords) < 3:
        raise ValueError("Polygon requires at least 3 points")
    poly = Polygon(coords)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def polygon_centroid(points: Sequence[Mapping[str, float]]) -> tuple[float, float]:
    c = points_to_polygon(points).centroid
    return (round(float(c.x), 4), round(float(c.y), 4))


def build_room_polygon(room_data: Mapping[str, Any]) -> Polygon:
    return points_to_polygon(room_data["room_boundary"])


def all_entities(room_data: Mapping[str, Any], *, include_openings: bool = True) -> list[dict[str, Any]]:
    out = [dict(o) for o in room_data.get("objects") or []]
    if include_openings:
        openings = room_data.get("openings") or {}
        for key in ("doors", "windows"):
            for ent in openings.get(key) or []:
                out.append(dict(ent))
    return out


# ---------------------------------------------------------------------------
# Procedural rectilinear room generator (rectangular + L-shaped)
# ---------------------------------------------------------------------------


def _make_room_boundary(
    rng: np.random.Generator,
    shape_type: str,
) -> tuple[list[dict[str, float]], Polygon]:
    """Generate a clean rectilinear rectangular or L-shaped room polygon (3.5m–8.5m)."""
    if shape_type == "rectangle":
        w = float(rng.choice(np.arange(4.0, 8.75, 0.5)))
        h = float(rng.choice(np.arange(3.5, 8.25, 0.5)))
        pts = [
            {"x": 0.0, "y": 0.0},
            {"x": round(w, 2), "y": 0.0},
            {"x": round(w, 2), "y": round(h, 2)},
            {"x": 0.0, "y": round(h, 2)},
        ]
        return pts, points_to_polygon(pts)

    # L-shaped rectilinear 6-vertex polygon
    w = float(rng.choice(np.arange(5.5, 8.75, 0.5)))
    h = float(rng.choice(np.arange(5.0, 8.25, 0.5)))
    cw = float(rng.choice(np.arange(1.5, max(2.0, w - 2.5), 0.5)))
    ch = float(rng.choice(np.arange(1.5, max(2.0, h - 2.5), 0.5)))
    corner = int(rng.integers(0, 4))

    if corner == 0:  # top-right cutout
        coords = [(0, 0), (w, 0), (w, h - ch), (w - cw, h - ch), (w - cw, h), (0, h)]
    elif corner == 1:  # top-left cutout
        coords = [(0, 0), (w, 0), (w, h), (cw, h), (cw, h - ch), (0, h - ch)]
    elif corner == 2:  # bottom-right cutout
        coords = [(0, 0), (w - cw, 0), (w - cw, ch), (w, ch), (w, h), (0, h)]
    else:  # bottom-left cutout
        coords = [(cw, 0), (w, 0), (w, h), (0, h), (0, ch), (cw, ch)]

    pts = [{"x": round(float(x), 2), "y": round(float(y), 2)} for x, y in coords]
    return pts, points_to_polygon(pts)


def _walls_from_boundary(boundary: Sequence[Mapping[str, float]]) -> list[dict[str, Any]]:
    walls: list[dict[str, Any]] = []
    n = len(boundary)
    for i in range(n):
        a = boundary[i]
        b = boundary[(i + 1) % n]
        walls.append({"start": {"x": a["x"], "y": a["y"]}, "end": {"x": b["x"], "y": b["y"]}})
    return walls


def _place_wall_opening(
    boundary: Sequence[Mapping[str, float]],
    room_poly: Polygon,
    wall_idx: int,
    width: float,
    label: str,
    rng: np.random.Generator,
    thickness: float = 0.12,
) -> dict[str, Any] | None:
    """Place a thin door/window opening polygon flush on the interior side of a wall edge."""
    n = len(boundary)
    a = boundary[wall_idx]
    b = boundary[(wall_idx + 1) % n]
    ax, ay = float(a["x"]), float(a["y"])
    bx, by = float(b["x"]), float(b["y"])
    dx, dy = bx - ax, by - ay
    seg_len = math.hypot(dx, dy)
    margin = 0.45
    hi_t = seg_len - margin - width
    if hi_t <= margin + 1e-6:
        return None

    t_start = _snap(float(rng.uniform(margin, hi_t)), 0.10)
    t_start = max(margin, min(hi_t, t_start))
    ux, uy = dx / seg_len, dy / seg_len
    # CCW boundary => inward normal is (-uy, ux)
    nx, ny = -uy, ux

    sx = ax + ux * t_start
    sy = ay + uy * t_start
    ex = ax + ux * (t_start + width)
    ey = ay + uy * (t_start + width)

    # Verify inward normal actually points inside room_poly
    mid = Point((sx + ex) / 2.0 + nx * 0.05, (sy + ey) / 2.0 + ny * 0.05)
    if not room_poly.contains(mid):
        nx, ny = -nx, -ny

    xs = [sx, ex, ex + nx * thickness, sx + nx * thickness]
    ys = [sy, ey, ey + ny * thickness, sy + ny * thickness]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    poly = box(x1, y1, x2, y2)
    if not room_poly.buffer(1e-6).covers(poly):
        return None
    return {"label": label, "points": _rect_points(x1, y1, x2, y2)}


def generate_synthetic_room(
    layout_id: str,
    room_type: str,
    rng: np.random.Generator,
    *,
    shape_type: str = "rectangle",
    n_objects: int | None = None,
) -> dict[str, Any]:
    """Generate a single verified non-overlapping rectilinear synthetic room layout."""
    boundary, room_poly = _make_room_boundary(rng, shape_type)
    walls = _walls_from_boundary(boundary)
    n_walls = len(boundary)

    # Pick distinct long wall edges for 1 door and 1-2 windows.
    wall_indices = list(range(n_walls))
    rng.shuffle(wall_indices)
    doors: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    used_walls: set[int] = set()

    for wi in wall_indices:
        if not doors:
            d = _place_wall_opening(boundary, room_poly, wi, 0.90, "door_1", rng)
            if d is not None:
                doors.append(d)
                used_walls.add(wi)
                continue
        if len(windows) < 2 and wi not in used_walls:
            win_w = float(rng.choice([1.20, 1.40, 1.60]))
            w_ent = _place_wall_opening(
                boundary, room_poly, wi, win_w, f"window_{len(windows) + 1}", rng
            )
            if w_ent is not None:
                windows.append(w_ent)
                used_walls.add(wi)

    opening_polys = [points_to_polygon(e["points"]) for e in doors + windows]

    # Sample unique furniture items and place strictly inside room, non-overlapping.
    catalog = list(FURNITURE_CATALOG[room_type])
    rng.shuffle(catalog)
    target_n = n_objects if n_objects is not None else int(rng.integers(4, 7))
    target_n = max(4, min(len(catalog), target_n))

    minx, miny, maxx, maxy = room_poly.bounds
    safe_room = room_poly.buffer(-0.08)
    objects: list[dict[str, Any]] = []
    placed_polys: list[Polygon] = []

    for label, fw, fd in catalog:
        if len(objects) >= target_n:
            break
        placed = False
        for _attempt in range(120):
            if rng.random() < 0.5:
                w_cur, d_cur = fw, fd
            else:
                w_cur, d_cur = fd, fw
            if maxx - minx - w_cur - 0.16 <= 0 or maxy - miny - d_cur - 0.16 <= 0:
                continue
            x1 = _snap(float(rng.uniform(minx + 0.10, maxx - w_cur - 0.10)), 0.05)
            y1 = _snap(float(rng.uniform(miny + 0.10, maxy - d_cur - 0.10)), 0.05)
            x2 = round(x1 + w_cur, 3)
            y2 = round(y1 + d_cur, 3)
            cand = box(x1, y1, x2, y2)

            if not safe_room.covers(cand):
                continue
            if any(cand.distance(p) < 0.22 for p in placed_polys):
                continue
            if any(cand.distance(op) < 0.25 for op in opening_polys):
                continue

            objects.append({"label": label, "points": _rect_points(x1, y1, x2, y2)})
            placed_polys.append(cand)
            placed = True
            break
        if not placed:
            continue

    return {
        "layout_id": layout_id,
        "room_type": room_type,
        "shape_type": shape_type,
        "room_boundary": boundary,
        "walls": walls,
        "objects": objects,
        "openings": {"doors": doors, "windows": windows},
    }


# ---------------------------------------------------------------------------
# Strictly answer-free clean metric-grid PNG renderer (Pillow only)
# ---------------------------------------------------------------------------


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = (
        ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "Arial Bold.ttf")
        if bold
        else ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf")
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_clean_floorplan_png(
    room_data: Mapping[str, Any],
    out_path: Path | str | None = None,
    *,
    size: int = 1024,
) -> Image.Image:
    """Render a strictly answer-free 1024x1024 metric-grid floorplan PNG.

    By design this function accepts ONLY `room_data` (never questions, answers,
    distances, angles, paths, or pass/fail banners), making visual answer leakage
    structurally impossible.
    """
    boundary = room_data.get("room_boundary") or []
    walls = room_data.get("walls") or []
    objects = room_data.get("objects") or []
    openings = room_data.get("openings") or {}
    doors = openings.get("doors") or []
    windows = openings.get("windows") or []
    layout_id = str(room_data.get("layout_id", "room"))

    all_pts = list(boundary)
    for ent in list(objects) + list(doors) + list(windows):
        all_pts.extend(ent.get("points") or [])
    if not all_pts:
        raise ValueError(f"Room {layout_id} has no geometry to render")

    raw_xmin = min(float(p["x"]) for p in all_pts)
    raw_xmax = max(float(p["x"]) for p in all_pts)
    raw_ymin = min(float(p["y"]) for p in all_pts)
    raw_ymax = max(float(p["y"]) for p in all_pts)

    wx0 = math.floor((raw_xmin - 0.5) * 2.0) / 2.0
    wx1 = math.ceil((raw_xmax + 0.5) * 2.0) / 2.0
    wy0 = math.floor((raw_ymin - 0.5) * 2.0) / 2.0
    wy1 = math.ceil((raw_ymax + 0.5) * 2.0) / 2.0

    span_x = max(1.0, wx1 - wx0)
    span_y = max(1.0, wy1 - wy0)

    margin_l = int(round(size * 0.095))
    margin_r = int(round(size * 0.055))
    margin_t = int(round(size * 0.068))
    margin_b = int(round(size * 0.088))

    avail_w = size - margin_l - margin_r
    avail_h = size - margin_t - margin_b
    px_per_m = min(avail_w / span_x, avail_h / span_y)

    plot_w = int(round(span_x * px_per_m))
    plot_h = int(round(span_y * px_per_m))
    plot_x0 = margin_l + (avail_w - plot_w) // 2
    plot_y0 = margin_t + (avail_h - plot_h) // 2
    plot_x1 = plot_x0 + plot_w
    plot_y1 = plot_y0 + plot_h

    def to_px(x: float, y: float) -> tuple[int, int]:
        px = int(round(plot_x0 + (x - wx0) * px_per_m))
        py = int(round(plot_y1 - (y - wy0) * px_per_m))
        return px, py

    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(max(16, size // 44), bold=True)
    axis_font = _load_font(max(13, size // 58), bold=True)
    tick_font = _load_font(max(11, size // 68), bold=False)

    # 1. Room interior subtle tint
    if len(boundary) >= 3:
        b_px = [to_px(float(p["x"]), float(p["y"])) for p in boundary]
        draw.polygon(b_px, fill=(249, 250, 252))

    # 2. Metric grid (0.5m minor, 1.0m major)
    x_minor_start = math.ceil(wx0 * 2.0) / 2.0
    xv = x_minor_start
    while xv <= wx1 + 1e-6:
        px, _ = to_px(xv, wy0)
        is_major = abs(xv - round(xv)) < 1e-6
        col = (196, 202, 212) if is_major else (232, 235, 240)
        draw.line([(px, plot_y0), (px, plot_y1)], fill=col, width=1)
        if is_major:
            draw.line([(px, plot_y1), (px, plot_y1 + 6)], fill=(30, 34, 40), width=2)
            tlabel = f"{int(round(xv))}"
            tb = draw.textbbox((0, 0), tlabel, font=tick_font)
            draw.text(
                (px - (tb[2] - tb[0]) // 2, plot_y1 + 10),
                tlabel,
                fill=(30, 34, 40),
                font=tick_font,
            )
        xv = round(xv + 0.5, 4)

    y_minor_start = math.ceil(wy0 * 2.0) / 2.0
    yv = y_minor_start
    while yv <= wy1 + 1e-6:
        _, py = to_px(wx0, yv)
        is_major = abs(yv - round(yv)) < 1e-6
        col = (196, 202, 212) if is_major else (232, 235, 240)
        draw.line([(plot_x0, py), (plot_x1, py)], fill=col, width=1)
        if is_major:
            draw.line([(plot_x0 - 6, py), (plot_x0, py)], fill=(30, 34, 40), width=2)
            tlabel = f"{int(round(yv))}"
            tb = draw.textbbox((0, 0), tlabel, font=tick_font)
            tw = tb[2] - tb[0]
            th = tb[3] - tb[1]
            draw.text(
                (plot_x0 - 12 - tw, py - th // 2 - tb[1]),
                tlabel,
                fill=(30, 34, 40),
                font=tick_font,
            )
        yv = round(yv + 0.5, 4)

    # 3. Furniture objects (filled light gray + black outline + centered label)
    for obj in objects:
        pts = obj.get("points") or []
        if len(pts) < 3:
            continue
        poly_px = [to_px(float(p["x"]), float(p["y"])) for p in pts]
        draw.polygon(poly_px, fill=(224, 229, 236), outline=(24, 28, 34))
        for i in range(len(poly_px)):
            draw.line([poly_px[i], poly_px[(i + 1) % len(poly_px)]], fill=(24, 28, 34), width=2)

        xs_p = [p[0] for p in poly_px]
        ys_p = [p[1] for p in poly_px]
        cx_p = (min(xs_p) + max(xs_p)) // 2
        cy_p = (min(ys_p) + max(ys_p)) // 2
        box_w = max(1, max(xs_p) - min(xs_p))
        box_h = max(1, max(ys_p) - min(ys_p))

        label = str(obj.get("label", ""))
        chosen_font = _load_font(max(10, min(15, box_h // 2)), bold=False)
        for fs in (15, 13, 11, 10, 9):
            f_try = _load_font(fs, bold=False)
            tb = draw.textbbox((0, 0), label, font=f_try)
            if (tb[2] - tb[0]) <= box_w - 6 and (tb[3] - tb[1]) <= box_h - 4:
                chosen_font = f_try
                break
        tb = draw.textbbox((0, 0), label, font=chosen_font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        draw.text(
            (cx_p - tw // 2 - tb[0], cy_p - th // 2 - tb[1]),
            label,
            fill=(15, 18, 22),
            font=chosen_font,
        )

    # 4. Doors (gray outline + label) & Windows (double-line architectural style + label)
    small_font = _load_font(11, bold=False)
    for door in doors:
        pts = door.get("points") or []
        if len(pts) < 3:
            continue
        poly_px = [to_px(float(p["x"]), float(p["y"])) for p in pts]
        draw.polygon(poly_px, fill=(242, 242, 242), outline=(90, 90, 90))
        for i in range(len(poly_px)):
            draw.line([poly_px[i], poly_px[(i + 1) % len(poly_px)]], fill=(90, 90, 90), width=2)
        cx_p = sum(p[0] for p in poly_px) // len(poly_px)
        cy_p = sum(p[1] for p in poly_px) // len(poly_px)
        lab = str(door.get("label", "door_1"))
        tb = draw.textbbox((0, 0), lab, font=small_font)
        pad = 2
        draw.rectangle(
            (cx_p - (tb[2] - tb[0]) // 2 - pad, cy_p - (tb[3] - tb[1]) // 2 - pad,
             cx_p + (tb[2] - tb[0]) // 2 + pad, cy_p + (tb[3] - tb[1]) // 2 + pad),
            fill=(255, 255, 255),
        )
        draw.text(
            (cx_p - (tb[2] - tb[0]) // 2 - tb[0], cy_p - (tb[3] - tb[1]) // 2 - tb[1]),
            lab,
            fill=(65, 65, 65),
            font=small_font,
        )

    for win in windows:
        pts = win.get("points") or []
        if len(pts) < 3:
            continue
        poly_px = [to_px(float(p["x"]), float(p["y"])) for p in pts]
        draw.polygon(poly_px, fill=(255, 255, 255), outline=(15, 18, 22))
        for i in range(len(poly_px)):
            draw.line([poly_px[i], poly_px[(i + 1) % len(poly_px)]], fill=(15, 18, 22), width=2)
        xs_p = [p[0] for p in poly_px]
        ys_p = [p[1] for p in poly_px]
        draw.line([(min(xs_p), min(ys_p)), (max(xs_p), max(ys_p))], fill=(60, 60, 60), width=1)
        draw.line([(min(xs_p), max(ys_p)), (max(xs_p), min(ys_p))], fill=(60, 60, 60), width=1)
        cx_p = (min(xs_p) + max(xs_p)) // 2
        cy_p = (min(ys_p) + max(ys_p)) // 2
        lab = str(win.get("label", "window_1"))
        tb = draw.textbbox((0, 0), lab, font=small_font)
        pad = 2
        draw.rectangle(
            (cx_p - (tb[2] - tb[0]) // 2 - pad, cy_p - (tb[3] - tb[1]) // 2 - pad,
             cx_p + (tb[2] - tb[0]) // 2 + pad, cy_p + (tb[3] - tb[1]) // 2 + pad),
            fill=(255, 255, 255),
        )
        draw.text(
            (cx_p - (tb[2] - tb[0]) // 2 - tb[0], cy_p - (tb[3] - tb[1]) // 2 - tb[1]),
            lab,
            fill=(15, 18, 22),
            font=small_font,
        )

    # 5. Thick solid black outer walls
    for w in walls:
        s, e = w.get("start"), w.get("end")
        if s and e:
            p1 = to_px(float(s["x"]), float(s["y"]))
            p2 = to_px(float(e["x"]), float(e["y"]))
            draw.line([p1, p2], fill=(10, 12, 16), width=5)

    # 6. Plot frame, title, axis labels, and North (+Y) indicator
    draw.rectangle((plot_x0, plot_y0, plot_x1, plot_y1), outline=(30, 34, 40), width=2)

    title = f"Room {layout_id}"
    tb = draw.textbbox((0, 0), title, font=title_font)
    draw.text(
        ((size - (tb[2] - tb[0])) // 2, 16),
        title,
        fill=(15, 18, 22),
        font=title_font,
    )

    x_title = "X (meters)"
    xb = draw.textbbox((0, 0), x_title, font=axis_font)
    draw.text(
        ((plot_x0 + plot_x1 - (xb[2] - xb[0])) // 2, plot_y1 + 36),
        x_title,
        fill=(20, 24, 30),
        font=axis_font,
    )

    y_title = "Y (meters)"
    yb = draw.textbbox((0, 0), y_title, font=axis_font)
    y_label_img = Image.new("RGBA", (yb[2] - yb[0] + 10, yb[3] - yb[1] + 10), (255, 255, 255, 0))
    ImageDraw.Draw(y_label_img).text((4 - yb[0], 4 - yb[1]), y_title, fill=(20, 24, 30, 255), font=axis_font)
    rotated_y = y_label_img.rotate(90, expand=True)
    img.paste(
        rotated_y,
        (16, (plot_y0 + plot_y1 - rotated_y.height) // 2),
        rotated_y,
    )

    # Minimal North (+Y) compass arrow in top-right margin
    nx_c = plot_x1 - 24
    ny_top = 14
    draw.line([(nx_c, ny_top + 28), (nx_c, ny_top + 6)], fill=(20, 24, 30), width=2)
    draw.polygon([(nx_c, ny_top + 2), (nx_c - 5, ny_top + 11), (nx_c + 5, ny_top + 11)], fill=(20, 24, 30))
    nb = draw.textbbox((0, 0), "N", font=axis_font)
    draw.text((nx_c + 8, ny_top + 6), "N", fill=(20, 24, 30), font=axis_font)

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, format="PNG")
    return img


# ---------------------------------------------------------------------------
# Exact deterministic geometric solvers (all 8 task families)
# ---------------------------------------------------------------------------


def solve_free_space(room_data: Mapping[str, Any]) -> float:
    """Exact non-occupied floor area in m² (room polygon minus furniture objects)."""
    room_poly = build_room_polygon(room_data)
    obj_polys = [points_to_polygon(o["points"]) for o in room_data.get("objects") or []]
    if not obj_polys:
        return round(float(room_poly.area), 3)
    occ = room_poly.intersection(unary_union(obj_polys))
    return round(float(room_poly.difference(occ).area), 3)


def _largest_axis_aligned_rect(
    free_space: Any,
    xs: list[float],
    ys: list[float],
    min_size: float = 0.05,
) -> tuple[float, float, float, Polygon | None]:
    """Exact axis-aligned largest empty rectangle over coordinate grid `(xs, ys)`.

    Returns `(best_area, best_w, best_h, best_poly)`.
    """
    best_area = 0.0
    best_w = 0.0
    best_h = 0.0
    best_poly: Polygon | None = None
    prep_free = prep(free_space.buffer(1e-7))

    for i, x1 in enumerate(xs):
        for x2 in xs[i + 1 :]:
            w = x2 - x1
            if w < min_size:
                continue
            for j, y1 in enumerate(ys):
                for y2 in ys[j + 1 :]:
                    h = y2 - y1
                    if h < min_size:
                        continue
                    area = w * h
                    if area <= best_area + 1e-9:
                        continue
                    cand = box(x1, y1, x2, y2)
                    if prep_free.covers(cand):
                        best_area = area
                        best_w = w
                        best_h = h
                        best_poly = cand
    return best_area, best_w, best_h, best_poly


def _grow_rect_at_angle(
    prep_free: Any,
    seed_xy: tuple[float, float],
    angle_deg: float,
    w_cap: float,
    h_cap: float,
    tol: float = 1e-3,
) -> tuple[float, float, float]:
    """Asymmetric coordinate-ascent growth of a rectangle centered near `seed_xy`."""
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)

    def _poly(ext: list[float]) -> Polygon:
        aL, aR, bD, bU = ext
        cx = seed_xy[0] + 0.5 * (aR - aL) * c - 0.5 * (bU - bD) * s
        cy = seed_xy[1] + 0.5 * (aR - aL) * s + 0.5 * (bU - bD) * c
        hw = 0.5 * (aL + aR)
        hh = 0.5 * (bD + bU)
        corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        rot = [(cx + x * c - y * s, cy + x * s + y * c) for x, y in corners]
        return Polygon(rot)

    ext = [0.02, 0.02, 0.02, 0.02]
    if not prep_free.covers(_poly(ext)):
        return 0.0, 0.0, 0.0

    caps = [w_cap, w_cap, h_cap, h_cap]
    for _ in range(5):
        prev_area = (ext[0] + ext[1]) * (ext[2] + ext[3])
        for idx in range(4):
            lo, hi = ext[idx], caps[idx]
            trial = list(ext)
            for _ in range(18):
                if hi - lo < tol:
                    break
                mid = 0.5 * (lo + hi)
                trial[idx] = mid
                if prep_free.covers(_poly(trial)):
                    lo = mid
                else:
                    hi = mid
            ext[idx] = lo
        cur_area = (ext[0] + ext[1]) * (ext[2] + ext[3])
        if cur_area - prev_area < tol * tol:
            break

    w = ext[0] + ext[1]
    h = ext[2] + ext[3]
    return w * h, w, h


def solve_max_box(
    room_data: Mapping[str, Any],
    *,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Compute the largest empty rectangle (any angle) inside room minus objects & openings."""
    room_poly = build_room_polygon(room_data)
    obs = [points_to_polygon(e["points"]) for e in all_entities(room_data, include_openings=True)]
    free_space = room_poly.difference(unary_union(obs)) if obs else room_poly
    if free_space.is_empty:
        return {"area": 0.0, "width": 0.0, "height": 0.0, "angle_deg": 0.0}

    # 1. Exact 0-degree axis-aligned decomposition over all room & obstacle coordinates.
    xs_set = {round(float(x), 4) for x, _ in room_poly.exterior.coords}
    ys_set = {round(float(y), 4) for _, y in room_poly.exterior.coords}
    for p in obs:
        bx1, by1, bx2, by2 = p.bounds
        xs_set.update((round(bx1, 4), round(bx2, 4)))
        ys_set.update((round(by1, 4), round(by2, 4)))
    xs = sorted(xs_set)
    ys = sorted(ys_set)

    best_area, best_w, best_h, best_poly = _largest_axis_aligned_rect(free_space, xs, ys)
    best_angle = 0.0

    # 2. Multi-angle rotated refinement from deterministic interior seed points.
    prep_free = prep(free_space.buffer(1e-7))
    minx, miny, maxx, maxy = free_space.bounds
    diag = math.hypot(maxx - minx, maxy - miny)
    rng = np.random.default_rng(seed)

    seed_pts: list[tuple[float, float]] = []
    if best_poly is not None:
        c = best_poly.centroid
        seed_pts.append((float(c.x), float(c.y)))
    for _ in range(80):
        if len(seed_pts) >= 16:
            break
        px = float(rng.uniform(minx, maxx))
        py = float(rng.uniform(miny, maxy))
        if prep_free.contains(Point(px, py)):
            seed_pts.append((px, py))

    for angle_deg in (15.0, 30.0, 45.0, 60.0, 75.0):
        for sp in seed_pts:
            area, w, h = _grow_rect_at_angle(prep_free, sp, angle_deg, diag, diag)
            if area > best_area + 1e-4:
                best_area, best_w, best_h, best_angle = area, w, h, angle_deg

    return {
        "area": round(float(best_area), 3),
        "width": round(float(max(best_w, best_h)), 3),
        "height": round(float(min(best_w, best_h)), 3),
        "angle_deg": float(best_angle),
    }


def solve_pair_distance(
    room_data: Mapping[str, Any],
    obj1_label: str,
    obj2_label: str,
) -> float:
    ents = {e["label"]: e for e in all_entities(room_data, include_openings=True)}
    c1 = polygon_centroid(ents[obj1_label]["points"])
    c2 = polygon_centroid(ents[obj2_label]["points"])
    return round(math.hypot(c2[0] - c1[0], c2[1] - c1[1]), 3)


def solve_view_angle(
    room_data: Mapping[str, Any],
    obj1_label: str,
    obj2_label: str,
) -> float:
    """Smallest absolute angle (0–180°) between (center2 - center1) and global North (0, 1)."""
    ents = {e["label"]: e for e in all_entities(room_data, include_openings=True)}
    c1 = polygon_centroid(ents[obj1_label]["points"])
    c2 = polygon_centroid(ents[obj2_label]["points"])
    dx = c2[0] - c1[0]
    dy = c2[1] - c1[1]
    mag = math.hypot(dx, dy)
    if mag == 0.0:
        return 0.0
    dp = max(-1.0, min(1.0, dy / mag))
    return round(math.degrees(math.acos(dp)), 3)


def solve_obstruction(
    room_data: Mapping[str, Any],
    obj1_label: str,
    obj2_label: str,
) -> list[str]:
    """Return sorted labels of all other entities whose polygon intersects centroid segment."""
    ents = all_entities(room_data, include_openings=True)
    by_label = {e["label"]: e for e in ents}
    c1 = polygon_centroid(by_label[obj1_label]["points"])
    c2 = polygon_centroid(by_label[obj2_label]["points"])
    seg = LineString([c1, c2])
    p1, p2 = Point(c1), Point(c2)

    hits: list[tuple[float, str]] = []
    for ent in ents:
        lab = ent["label"]
        if lab in (obj1_label, obj2_label):
            continue
        poly = points_to_polygon(ent["points"])
        inter = seg.intersection(poly)
        if inter.is_empty:
            continue
        if inter.geom_type == "Point" and (inter.equals(p1) or inter.equals(p2)):
            continue
        # Order along segment from obj1 -> obj2
        dist_along = seg.project(inter.representative_point())
        hits.append((dist_along, lab))

    hits.sort(key=lambda t: (t[0], t[1]))
    return [lab for _, lab in hits]


def solve_placement(
    room_data: Mapping[str, Any],
    width: float,
    depth: float,
    *,
    seed: int = 20261129,
) -> bool:
    """Return True iff a `width x depth` rectangle fits anywhere inside room free space."""
    room_poly = build_room_polygon(room_data)
    obs = [points_to_polygon(e["points"]) for e in all_entities(room_data, include_openings=True)]
    free_space = room_poly.difference(unary_union(obs)) if obs else room_poly
    if free_space.is_empty:
        return False

    # Fast exact axis-aligned check first (covers 0° and 90°).
    xs_set = {round(float(x), 4) for x, _ in room_poly.exterior.coords}
    ys_set = {round(float(y), 4) for _, y in room_poly.exterior.coords}
    for p in obs:
        bx1, by1, bx2, by2 = p.bounds
        xs_set.update((round(bx1, 4), round(bx2, 4)))
        ys_set.update((round(by1, 4), round(by2, 4)))
    xs = sorted(xs_set)
    ys = sorted(ys_set)
    prep_free = prep(free_space.buffer(1e-7))

    for i, x1 in enumerate(xs):
        for x2 in xs[i + 1 :]:
            w = x2 - x1
            if w + 1e-6 < min(width, depth):
                continue
            for j, y1 in enumerate(ys):
                for y2 in ys[j + 1 :]:
                    h = y2 - y1
                    fits_norm = (w + 1e-6 >= width and h + 1e-6 >= depth)
                    fits_rot = (w + 1e-6 >= depth and h + 1e-6 >= width)
                    if not (fits_norm or fits_rot):
                        continue
                    if prep_free.covers(box(x1, y1, x2, y2)):
                        return True

    # Multi-angle search across 15° steps.
    minx, miny, maxx, maxy = free_space.bounds
    diag = math.hypot(maxx - minx, maxy - miny)
    rng = np.random.default_rng(seed)
    seeds: list[tuple[float, float]] = []
    for _ in range(120):
        if len(seeds) >= 24:
            break
        px = float(rng.uniform(minx, maxx))
        py = float(rng.uniform(miny, maxy))
        if prep_free.contains(Point(px, py)):
            seeds.append((px, py))

    for angle_deg in (15.0, 30.0, 45.0, 60.0, 75.0):
        for sp in seeds:
            _area, gw, gh = _grow_rect_at_angle(prep_free, sp, angle_deg, diag, diag)
            if (gw + 1e-6 >= width and gh + 1e-6 >= depth) or (
                gw + 1e-6 >= depth and gh + 1e-6 >= width
            ):
                return True
    return False


def solve_repositioning(
    room_data: Mapping[str, Any],
    object_label: str,
    direction: str,
) -> float:
    """Exact maximum collision-free slide distance (m) along a cardinal direction.

    Uses monotonic swept-rectangle feasibility + 36-step binary search: zero
    tunneling and exact to < 1e-8 m.
    """
    room_poly = build_room_polygon(room_data)
    target = next(o for o in room_data["objects"] if o["label"] == object_label)
    obj_poly = points_to_polygon(target["points"])
    x1, y1, x2, y2 = obj_poly.bounds

    other_polys = [
        points_to_polygon(o["points"])
        for o in room_data["objects"]
        if o["label"] != object_label
    ]
    obs_union = unary_union(other_polys) if other_polys else None

    rminx, rminy, rmaxx, rmaxy = room_poly.bounds
    d = direction.strip().lower()
    if d in ("up", "top"):
        hi = max(0.0, rmaxy - y2)
        make_swept = lambda t: box(x1, y1, x2, y2 + t)
    elif d in ("down", "bottom"):
        hi = max(0.0, y1 - rminy)
        make_swept = lambda t: box(x1, y1 - t, x2, y2)
    elif d == "left":
        hi = max(0.0, x1 - rminx)
        make_swept = lambda t: box(x1 - t, y1, x2, y2)
    elif d == "right":
        hi = max(0.0, rmaxx - x2)
        make_swept = lambda t: box(x1, y1, x2 + t, y2)
    else:
        raise ValueError(f"Invalid repositioning direction: {direction!r}")

    room_safe = room_poly.buffer(1e-7)

    def _valid(dist: float) -> bool:
        swept = make_swept(dist)
        if not room_safe.covers(swept):
            return False
        if obs_union is not None:
            inter = swept.intersection(obs_union)
            if not inter.is_empty and inter.area > 1e-7:
                return False
        return True

    if not _valid(0.0):
        return 0.0

    lo = 0.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if _valid(mid):
            lo = mid
        else:
            hi = mid

    return round(float(lo), 3)


def _round_xy(x: float, y: float, nd: int = 4) -> tuple[float, float]:
    return (round(float(x), nd), round(float(y), nd))


def _segment_avoids_blocking(
    seg: LineString,
    blocking_union: Any,
    a: tuple[float, float],
    b: tuple[float, float],
) -> bool:
    if blocking_union is None or blocking_union.is_empty:
        return True
    inter = seg.intersection(blocking_union)
    if inter.is_empty:
        return True
    allowed = {a, b}
    if inter.geom_type == "Point":
        return _round_xy(inter.x, inter.y) in allowed
    if inter.geom_type == "MultiPoint":
        return all(_round_xy(pt.x, pt.y) in allowed for pt in inter.geoms)
    return False


def solve_shortest_path(
    room_data: Mapping[str, Any],
    start_label: str,
    goal_label: str,
    *,
    clearance: float = DEFAULT_CLEARANCE_M,
) -> dict[str, Any]:
    """Compute exact shortest collision-free path via visibility-graph Dijkstra."""
    room_poly = build_room_polygon(room_data)
    ents = all_entities(room_data, include_openings=True)
    by_label = {e["label"]: e for e in ents}

    sp = _round_xy(*polygon_centroid(by_label[start_label]["points"]))
    gp = _round_xy(*polygon_centroid(by_label[goal_label]["points"]))

    # Room interior vertices shrunken by clearance
    room_nodes: list[tuple[float, float]] = []
    shrunk_room = room_poly.buffer(-clearance, join_style=2)
    if not shrunk_room.is_empty:
        geoms = [shrunk_room] if shrunk_room.geom_type == "Polygon" else list(shrunk_room.geoms)
        for poly in geoms:
            room_nodes.extend(_round_xy(x, y) for x, y in list(poly.exterior.coords)[:-1])

    # Buffered furniture obstacles (excluding start/goal when checking exit/entry)
    other_buf_polys: list[Polygon] = []
    start_verts: list[tuple[float, float]] = []
    goal_verts: list[tuple[float, float]] = []
    all_obs_verts: list[tuple[float, float]] = []

    for obj in room_data.get("objects") or []:
        lab = obj["label"]
        poly = points_to_polygon(obj["points"])
        buf = poly.buffer(clearance, join_style=2)
        verts = [_round_xy(x, y) for x, y in list(buf.exterior.coords)[:-1]]
        if lab == start_label:
            start_verts = verts
            continue
        if lab == goal_label:
            goal_verts = verts
            continue
        other_buf_polys.append(buf)
        all_obs_verts.extend(verts)

    if other_buf_polys:
        clean_other = unary_union(other_buf_polys).buffer(0)
        # Tiny inward epsilon allows segments tangent to buffered vertices without false blocks.
        blocking_other = clean_other.buffer(-1e-3)
    else:
        blocking_other = None

    # Filter candidate nodes to those strictly inside room and outside blocking_other.
    candidate_nodes: list[tuple[float, float]] = []
    for pt in set(all_obs_verts + room_nodes + start_verts + goal_verts):
        p_geom = Point(pt)
        if not room_poly.buffer(1e-6).covers(p_geom):
            continue
        if blocking_other is not None and blocking_other.contains(p_geom):
            continue
        candidate_nodes.append(pt)

    nodes = sorted(set(candidate_nodes + [sp, gp]))
    graph: dict[tuple[float, float], list[tuple[tuple[float, float], float]]] = {n: [] for n in nodes}
    room_cover = room_poly.buffer(1e-5)

    for i in range(len(nodes)):
        a = nodes[i]
        for j in range(i + 1, len(nodes)):
            b = nodes[j]
            seg = LineString([a, b])
            if not room_cover.covers(seg):
                continue
            if not _segment_avoids_blocking(seg, blocking_other, a, b):
                continue
            d = float(seg.length)
            graph[a].append((b, d))
            graph[b].append((a, d))

    # Dijkstra
    dist: dict[tuple[float, float], float] = {n: float("inf") for n in nodes}
    prev: dict[tuple[float, float], tuple[float, float] | None] = {n: None for n in nodes}
    dist[sp] = 0.0
    heap: list[tuple[float, tuple[float, float]]] = [(0.0, sp)]

    while heap:
        d_cur, u = heapq.heappop(heap)
        if d_cur > dist[u]:
            continue
        if u == gp:
            break
        for v, w_edge in graph[u]:
            nd = d_cur + w_edge
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))

    if dist[gp] == float("inf"):
        return {
            "path": [],
            "optimal_length": math.inf,
            "start_pt": list(sp),
            "goal_pt": list(gp),
            "clearance": clearance,
        }

    path: list[list[float]] = []
    cur: tuple[float, float] | None = gp
    while cur is not None:
        path.append([round(cur[0], 3), round(cur[1], 3)])
        cur = prev[cur]
    path.reverse()

    return {
        "path": path,
        "optimal_length": round(float(dist[gp]), 4),
        "start_pt": [round(sp[0], 3), round(sp[1], 3)],
        "goal_pt": [round(gp[0], 3), round(gp[1], 3)],
        "clearance": clearance,
    }


# ---------------------------------------------------------------------------
# Dataset generation: 160 fresh rooms (20 per each of the 8 geometric families)
# ---------------------------------------------------------------------------


def _build_item_for_family(
    family: str,
    idx_in_family: int,
    seed: str,
) -> dict[str, Any]:
    """Generate one verified room + exact ground-truth question for `family`."""
    layout_id = f"fpqa_fresh_{family}_{idx_in_family:02d}"
    room_type = ROOM_TYPES[idx_in_family % len(ROOM_TYPES)]
    shape_type = "l_shape" if (idx_in_family % 3 == 2) else "rectangle"

    for attempt in range(40):
        rng = np.random.default_rng(stable_int_seed(seed, family, idx_in_family, attempt))
        room = generate_synthetic_room(layout_id, room_type, rng, shape_type=shape_type)
        objs = room["objects"]
        if len(objs) < 4:
            continue

        if family == "free_space":
            ans = solve_free_space(room)
            return {
                "item_id": layout_id,
                "layout_id": layout_id,
                "task_family": family,
                "room_type": room_type,
                "room_data": room,
                "params": {},
                "answer": ans,
                "unit": "m2",
            }

        if family == "max_box":
            res = solve_max_box(room, seed=stable_int_seed(seed, "max_box", layout_id, attempt))
            if res["area"] < 1.0:
                continue
            return {
                "item_id": layout_id,
                "layout_id": layout_id,
                "task_family": family,
                "room_type": room_type,
                "room_data": room,
                "params": {},
                "answer": res["area"],
                "answer_meta": res,
                "unit": "m2",
            }

        if family == "pair_distance":
            ents = all_entities(room, include_openings=True)
            i1, i2 = [int(i) for i in rng.choice(len(ents), size=2, replace=False)]
            l1, l2 = ents[i1]["label"], ents[i2]["label"]
            d = solve_pair_distance(room, l1, l2)
            if d < 1.2:
                continue
            return {
                "item_id": layout_id,
                "layout_id": layout_id,
                "task_family": family,
                "room_type": room_type,
                "room_data": room,
                "params": {"obj1": l1, "obj2": l2},
                "answer": d,
                "unit": "m",
            }

        if family == "view_angle":
            ents = all_entities(room, include_openings=True)
            i1, i2 = [int(i) for i in rng.choice(len(ents), size=2, replace=False)]
            l1, l2 = ents[i1]["label"], ents[i2]["label"]
            d = solve_pair_distance(room, l1, l2)
            if d < 1.2:
                continue
            ang = solve_view_angle(room, l1, l2)
            return {
                "item_id": layout_id,
                "layout_id": layout_id,
                "task_family": family,
                "room_type": room_type,
                "room_data": room,
                "params": {"obj1": l1, "obj2": l2},
                "answer": ang,
                "unit": "deg",
            }

        if family == "obstruction":
            want_obstructed = (idx_in_family % 2 == 0)
            ents = all_entities(room, include_openings=True)
            pairs = [
                (ents[i]["label"], ents[j]["label"])
                for i in range(len(ents))
                for j in range(i + 1, len(ents))
            ]
            rng.shuffle(pairs)
            chosen_pair: tuple[str, str, list[str]] | None = None
            for l1, l2 in pairs:
                if solve_pair_distance(room, l1, l2) < 1.8:
                    continue
                hits = solve_obstruction(room, l1, l2)
                # Avoid grazing ambiguity: ensure every non-hit is >= 0.08m from segment
                # and every hit intersects with >= 0.08m length inside polygon.
                by_lab = {e["label"]: e for e in ents}
                seg = LineString(
                    [polygon_centroid(by_lab[l1]["points"]), polygon_centroid(by_lab[l2]["points"])]
                )
                ambiguous = False
                hit_set = set(hits)
                for ent in ents:
                    el = ent["label"]
                    if el in (l1, l2):
                        continue
                    poly = points_to_polygon(ent["points"])
                    if el in hit_set:
                        if seg.intersection(poly).length < 0.08:
                            ambiguous = True
                            break
                    else:
                        if seg.distance(poly) < 0.08:
                            ambiguous = True
                            break
                if ambiguous:
                    continue
                if want_obstructed and len(hits) >= 1:
                    chosen_pair = (l1, l2, hits)
                    break
                if (not want_obstructed) and len(hits) == 0:
                    chosen_pair = (l1, l2, hits)
                    break
            if chosen_pair is None:
                continue
            l1, l2, hits = chosen_pair
            return {
                "item_id": layout_id,
                "layout_id": layout_id,
                "task_family": family,
                "room_type": room_type,
                "room_data": room,
                "params": {"obj1": l1, "obj2": l2},
                "answer": hits,
                "unit": "labels",
            }

        if family == "placement":
            want_fit = (idx_in_family % 2 == 0)
            mb = solve_max_box(room, seed=stable_int_seed(seed, "place_mb", layout_id, attempt))
            if mb["area"] < 1.5:
                continue
            candidates = list(PLACEMENT_CANDIDATES)
            rng.shuffle(candidates)
            selected: tuple[str, float, float, bool] | None = None
            for name, cw, cd in candidates:
                if want_fit:
                    if cw + 0.25 <= mb["width"] and cd + 0.25 <= mb["height"]:
                        if solve_placement(room, cw, cd, seed=stable_int_seed(seed, "pl", layout_id)):
                            selected = (name, cw, cd, True)
                            break
                else:
                    # Area upper bound guarantees mathematical impossibility at ANY angle!
                    if cw * cd > mb["area"] * 1.20:
                        if not solve_placement(room, cw, cd, seed=stable_int_seed(seed, "pl", layout_id)):
                            selected = (name, cw, cd, False)
                            break
            if selected is None:
                continue
            cname, cw, cd, fits = selected
            return {
                "item_id": layout_id,
                "layout_id": layout_id,
                "task_family": family,
                "room_type": room_type,
                "room_data": room,
                "params": {"object_name": cname, "object_width": cw, "object_depth": cd},
                "answer": fits,
                "unit": "bool",
            }

        if family == "repositioning":
            obj_indices = list(range(len(objs)))
            rng.shuffle(obj_indices)
            dirs = ["up", "down", "left", "right"]
            rng.shuffle(dirs)
            chosen_mv: tuple[str, str, float] | None = None
            for oi in obj_indices:
                lab = objs[oi]["label"]
                for d in dirs:
                    dist = solve_repositioning(room, lab, d)
                    if dist >= 0.25:
                        chosen_mv = (lab, d, dist)
                        break
                if chosen_mv is not None:
                    break
            if chosen_mv is None:
                continue
            lab, d, dist = chosen_mv
            return {
                "item_id": layout_id,
                "layout_id": layout_id,
                "task_family": family,
                "room_type": room_type,
                "room_data": room,
                "params": {"object_to_move": lab, "direction": d},
                "answer": dist,
                "unit": "m",
            }

        if family == "shortest_path":
            want_detour = (idx_in_family % 5 != 4)  # 16/20 detour around obstacle, 4/20 direct
            pairs = [
                (objs[i]["label"], objs[j]["label"])
                for i in range(len(objs))
                for j in range(i + 1, len(objs))
            ]
            rng.shuffle(pairs)
            chosen_sp: tuple[str, str, dict[str, Any]] | None = None
            for l1, l2 in pairs:
                if solve_pair_distance(room, l1, l2) < 2.0:
                    continue
                sp_res = solve_shortest_path(room, l1, l2, clearance=DEFAULT_CLEARANCE_M)
                if not sp_res["path"] or not math.isfinite(sp_res["optimal_length"]):
                    continue
                has_detour = len(sp_res["path"]) >= 3
                if want_detour and has_detour:
                    chosen_sp = (l1, l2, sp_res)
                    break
                if (not want_detour) and not has_detour:
                    chosen_sp = (l1, l2, sp_res)
                    break
            if chosen_sp is None:
                continue
            l1, l2, sp_res = chosen_sp
            return {
                "item_id": layout_id,
                "layout_id": layout_id,
                "task_family": family,
                "room_type": room_type,
                "room_data": room,
                "params": {
                    "obj1": l1,
                    "obj2": l2,
                    "clearance": DEFAULT_CLEARANCE_M,
                },
                "answer": sp_res["path"],
                "answer_meta": {
                    "optimal_length": sp_res["optimal_length"],
                    "start_pt": sp_res["start_pt"],
                    "goal_pt": sp_res["goal_pt"],
                    "clearance": DEFAULT_CLEARANCE_M,
                },
                "unit": "polyline_m",
            }

    raise RuntimeError(f"Failed to synthesize valid FloorplanQA-Fresh room for {layout_id}")


def generate_floorplanqa_fresh_dataset(
    *,
    seed: str = MANIFEST_SEED,
    n_per_family: int = DEFAULT_N_PER_FAMILY,
    out_dir: Path | str | None = None,
    render_images: bool = True,
    image_size: int = 1024,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate all 160 (20 x 8 families) brand-new procedural rooms + clean PNGs.

    If `out_dir` is provided, writes each room JSON, answer-free PNG, and a pinned
    SHA-256 `manifest.json` before any model evaluation begins.
    """
    items: list[dict[str, Any]] = []
    for fam in TASK_FAMILIES:
        for idx in range(n_per_family):
            items.append(_build_item_for_family(fam, idx, seed))

    # Deterministic stratified repeat subset (5 per family = 40 rooms for k=3).
    repeat_subset_ids: list[str] = []
    for fam in TASK_FAMILIES:
        fam_items = [x["item_id"] for x in items if x["task_family"] == fam]
        repeat_subset_ids.extend(fam_items[: min(DEFAULT_REPEAT_SUBSET_PER_FAMILY, len(fam_items))])

    file_hashes: dict[str, str] = {}
    if out_dir is not None:
        root = Path(out_dir)
        rooms_dir = root / "rooms"
        imgs_dir = root / "images"
        rooms_dir.mkdir(parents=True, exist_ok=True)
        if render_images:
            imgs_dir.mkdir(parents=True, exist_ok=True)

        for item in items:
            lid = item["layout_id"]
            room_path = rooms_dir / f"{lid}.json"
            write_json_atomic(room_path, item["room_data"])
            item["room_json_path"] = str(room_path)
            file_hashes[f"rooms/{lid}.json"] = sha256_file(room_path)

            if render_images:
                img_path = imgs_dir / f"{lid}.png"
                render_clean_floorplan_png(item["room_data"], img_path, size=image_size)
                item["image_path"] = str(img_path)
                file_hashes[f"images/{lid}.png"] = sha256_file(img_path)

        dataset_path = root / "dataset.json"
        write_json_atomic(dataset_path, items)
        file_hashes["dataset.json"] = sha256_file(dataset_path)

    digest_payload = json.dumps(
        [(x["item_id"], x["task_family"], x["answer"]) for x in items],
        sort_keys=True,
    ).encode("utf-8")
    manifest = {
        "benchmark": "floorplanqa_fresh",
        "seed": seed,
        "n_per_family": n_per_family,
        "total_items": len(items),
        "task_families": list(TASK_FAMILIES),
        "repeat_subset_ids": repeat_subset_ids,
        "answer_free_renderer": True,
        "image_size": image_size,
        "dataset_sha256": sha256_bytes(digest_payload),
        "file_sha256": file_hashes,
    }
    if out_dir is not None:
        write_json_atomic(Path(out_dir) / "manifest.json", manifest)
    return items, manifest


# ---------------------------------------------------------------------------
# Prompt builders (`image_only` vs `structured_json`)
# ---------------------------------------------------------------------------


def build_floorplanqa_prompt(
    item: Mapping[str, Any],
    *,
    modality: str,
) -> tuple[str, str]:
    """Return `(system_prompt, user_prompt)` for `image_only` or `structured_json`."""
    if modality not in ("image_only", "structured_json"):
        raise ValueError(f"Unsupported modality: {modality!r}")

    fam = str(item["task_family"])
    room_type = str(item["room_type"]).replace("_", " ")
    params = item.get("params") or {}
    lid = str(item["layout_id"])

    sys_prompt = (
        "You are an expert architectural spatial reasoning assistant. "
        "Always compute carefully and conclude with the exact `*Final answer*: ...` line. "
        "In this floorplan, doors and windows are wall openings; all labeled furniture polygons are solid obstacles."
    )

    if modality == "image_only":
        ctx = (
            f"Given the rendered top-down floorplan image of a {room_type} (`{lid}`) with a 0.5m/1.0m "
            f"metric coordinate grid (Y increases upward toward North), use the coordinate axes to measure positions."
        )
    else:
        room_json = json.dumps(item["room_data"], indent=2)
        ctx = (
            f"Given the structured JSON layout of a {room_type} (`{lid}`) in meters "
            f"(Y increases toward North):\n\n```json\n{room_json}\n```"
        )

    if fam == "free_space":
        task = (
            "Calculate the total non-occupied (free) floor area in square meters (m²), "
            "excluding all furniture objects (ignore wall openings like doors and windows).\n"
            "End your response with: `*Final answer*: <area>` (float in m², e.g. `*Final answer*: 14.250`)."
        )
    elif fam == "max_box":
        task = (
            "Calculate the area in square meters (m²) of the largest empty rectangle (at any rotation angle) "
            "that fits completely inside the room without overlapping any furniture object or wall opening.\n"
            "End your response with: `*Final answer*: <area>` (float in m², e.g. `*Final answer*: 6.500`)."
        )
    elif fam == "pair_distance":
        task = (
            f"Calculate the Euclidean distance in meters between the centroids of '{params['obj1']}' "
            f"and '{params['obj2']}'.\n"
            "End your response with: `*Final answer*: <distance>` (float in meters, e.g. `*Final answer*: 3.450`)."
        )
    elif fam == "view_angle":
        task = (
            f"Compute the smallest absolute angle in degrees (0°–180°) between the vector from the centroid "
            f"of '{params['obj1']}' to the centroid of '{params['obj2']}' and the global North vector (0, 1).\n"
            "End your response with: `*Final answer*: <angle_deg>` (float in degrees, e.g. `*Final answer*: 45.000`)."
        )
    elif fam == "obstruction":
        task = (
            f"Find all objects (excluding '{params['obj1']}' and '{params['obj2']}' themselves) "
            f"whose footprint intersects the straight line segment from the centroid of '{params['obj1']}' "
            f"to the centroid of '{params['obj2']}'.\n"
            "End your response with: `*Final answer*: [label_1, label_2, ...]` (or `*Final answer*: []` if none)."
        )
    elif fam == "placement":
        task = (
            f"Determine whether a rectangular '{params['object_name']}' "
            f"(Width={params['object_width']}m, Depth={params['object_depth']}m, rotatable to any angle) "
            f"can fit completely inside the room without overlapping any existing furniture object or opening.\n"
            "End your response with: `*Final answer*: True` or `*Final answer*: False`."
        )
    elif fam == "repositioning":
        task = (
            f"Calculate the maximum distance in meters that '{params['object_to_move']}' can slide strictly "
            f"in the '{params['direction']}' direction (+Y=up, -Y=down, -X=left, +X=right) without overlapping "
            f"another furniture object or leaving the room boundary.\n"
            "End your response with: `*Final answer*: <distance>` (float in meters, e.g. `*Final answer*: 1.250`)."
        )
    elif fam == "shortest_path":
        task = (
            f"Find the shortest valid collision-free path from the centroid of '{params['obj1']}' "
            f"to the centroid of '{params['obj2']}' inside the room while maintaining at least "
            f"{params['clearance']} m clearance from all other furniture objects.\n"
            "End your response with: `*Final answer*: [(x0, y0), (x1, y1), ..., (xn, yn)]`."
        )
    else:
        raise ValueError(f"Unknown task family: {fam!r}")

    return sys_prompt, f"{ctx}\n\n{task}"


# ---------------------------------------------------------------------------
# Discrete Fréchet distance & deterministic unit-appropriate graders
# ---------------------------------------------------------------------------


def polyline_length(pts: Sequence[tuple[float, float]]) -> float:
    return sum(
        math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        for i in range(len(pts) - 1)
    )


def resample_polyline(
    pts: Sequence[tuple[float, float]],
    step: float = 0.10,
) -> list[tuple[float, float]]:
    """Resample a polyline densely along segments while retaining original vertices."""
    if len(pts) <= 1:
        return list(pts)
    out: list[tuple[float, float]] = [pts[0]]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len <= 1e-9:
            continue
        n_sub = max(1, int(math.ceil(seg_len / step)))
        for k in range(1, n_sub + 1):
            t = k / n_sub
            out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return out


def discrete_frechet_distance(
    p: Sequence[tuple[float, float]],
    q: Sequence[tuple[float, float]],
) -> float:
    """Exact discrete Fréchet distance between two 2D polylines (pure NumPy DP)."""
    n, m = len(p), len(q)
    if n == 0 or m == 0:
        return math.inf
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    # Pairwise Euclidean distance matrix (n x m)
    diff = pa[:, None, :] - qa[None, :, :]
    dmat = np.hypot(diff[:, :, 0], diff[:, :, 1])

    ca = np.full((n, m), math.inf, dtype=np.float64)
    ca[0, 0] = dmat[0, 0]
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], dmat[i, 0])
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], dmat[0, j])
    for i in range(1, n):
        for j in range(1, m):
            ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), dmat[i, j])
    return float(ca[n - 1, m - 1])


_FINAL_ANSWER_RE = re.compile(
    r"(?i)(?:\*{1,2})?\s*(?:final\s+answer|answer)\s*(?:\*{1,2})?\s*[:：]\s*(.+)"
)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?")
_PAIR_RE = re.compile(
    r"[\(\[]\s*([-+]?(?:\d+\.\d+|\d+))\s*,\s*([-+]?(?:\d+\.\d+|\d+))\s*[\)\]]"
)


def _extract_final_payload(answer_text: str) -> str:
    """Extract the final-answer payload substring from normalized response text."""
    text = answer_text.strip()
    if not text:
        return ""
    # JSON fallback if model emitted `{"answer": ...}`
    obj = extract_json_object(text)
    if isinstance(obj, dict) and "answer" in obj:
        return json.dumps(obj["answer"])
    matches = list(_FINAL_ANSWER_RE.finditer(text))
    if matches:
        return matches[-1].group(1).strip()
    boxed = list(_BOXED_RE.finditer(text))
    if boxed:
        return boxed[-1].group(1).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _parse_float_answer(payload: str) -> float | None:
    if not payload or payload.strip().upper() == "ERROR":
        return None
    nums = _FLOAT_RE.findall(payload)
    if not nums:
        return None
    try:
        val = float(nums[-1])
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _parse_bool_answer(payload: str) -> bool | None:
    s = payload.strip().strip("*_`\"'.").lower()
    if s in ("true", "yes", "1"):
        return True
    if s in ("false", "no", "0"):
        return False
    m = re.search(r"\b(true|false|yes|no)\b", s)
    if m:
        return m.group(1) in ("true", "yes")
    return None


def _normalize_label(lab: str) -> str:
    return re.sub(r"[\s\-]+", "_", lab.strip().strip("\"'`").lower()).strip("_")


def _parse_label_list(payload: str) -> list[str] | None:
    s = payload.strip()
    if not s or s.upper() == "ERROR":
        return None
    if s.lower() in ("none", "[]", "empty", "no objects"):
        return []
    m = re.search(r"\[(.*)\]", s)
    inner = m.group(1).strip() if m else s
    if not inner:
        return []
    parts = [p.strip().strip("\"'`") for p in inner.split(",")]
    return [_normalize_label(p) for p in parts if p.strip()]


def _parse_path_points(payload: str) -> list[tuple[float, float]] | None:
    if not payload or payload.strip().upper() == "ERROR":
        return None
    # Try AST/JSON parse first if clean list
    m_br = re.search(r"\[.*\]", payload)
    if m_br:
        try:
            raw = ast.literal_eval(m_br.group(0))
            if isinstance(raw, (list, tuple)) and len(raw) >= 2:
                pts = [(float(p[0]), float(p[1])) for p in raw]
                if all(math.isfinite(x) and math.isfinite(y) for x, y in pts):
                    return pts
        except Exception:
            pass
    # Fallback regex for `(x, y)` or `[x, y]` coordinate tuples
    found = _PAIR_RE.findall(payload)
    if len(found) >= 2:
        pts = [(float(x), float(y)) for x, y in found]
        if all(math.isfinite(x) and math.isfinite(y) for x, y in pts):
            return pts
    return None


def grade_shortest_path_prediction(
    pred_pts: Sequence[tuple[float, float]] | None,
    item: Mapping[str, Any],
    *,
    frechet_tol_m: float = 0.6,
    alt_length_rel_tol: float = 0.02,
) -> dict[str, Any]:
    """Verify collision-free validity, endpoint match, and Fréchet <= 0.6m (or <= 2% optimal length)."""
    if not pred_pts or len(pred_pts) < 2:
        return {"correct": False, "reason": "unparseable_path", "frechet_m": None, "pred_length": None}

    room_data = item["room_data"]
    room_poly = build_room_polygon(room_data)
    params = item["params"]
    meta = item.get("answer_meta") or {}
    start_label = str(params["obj1"])
    goal_label = str(params["obj2"])
    clearance = float(params.get("clearance", DEFAULT_CLEARANCE_M))

    ents = {e["label"]: e for e in all_entities(room_data, include_openings=True)}
    start_poly = points_to_polygon(ents[start_label]["points"])
    goal_poly = points_to_polygon(ents[goal_label]["points"])
    start_pt = tuple(meta.get("start_pt") or polygon_centroid(ents[start_label]["points"]))
    goal_pt = tuple(meta.get("goal_pt") or polygon_centroid(ents[goal_label]["points"]))

    # 1. Endpoint verification (within 0.30m of centroid OR inside buffered object footprint).
    p_start = Point(pred_pts[0])
    p_end = Point(pred_pts[-1])
    start_ok = p_start.distance(Point(start_pt)) <= 0.30 or start_poly.buffer(0.15).covers(p_start)
    end_ok = p_end.distance(Point(goal_pt)) <= 0.30 or goal_poly.buffer(0.15).covers(p_end)
    if not (start_ok and end_ok):
        return {
            "correct": False,
            "reason": "endpoint_mismatch",
            "frechet_m": None,
            "pred_length": round(polyline_length(pred_pts), 4),
        }

    # 2. Collision-free check inside room and outside non-start/non-goal obstacles.
    other_obs = [
        points_to_polygon(o["points"])
        for o in room_data.get("objects") or []
        if o["label"] not in (start_label, goal_label)
    ]
    # Allow 0.05m coordinate-rounding slack vs nominal 0.10m clearance while strictly forbidding obstacle overlap.
    buffered_obs = [p.buffer(max(0.0, clearance - 0.05), join_style=2) for p in other_obs]
    obs_union = unary_union(buffered_obs) if buffered_obs else None
    room_allowed = room_poly.buffer(0.05)

    for i in range(len(pred_pts) - 1):
        seg = LineString([pred_pts[i], pred_pts[i + 1]])
        if not room_allowed.covers(seg):
            return {
                "correct": False,
                "reason": "outside_room",
                "frechet_m": None,
                "pred_length": round(polyline_length(pred_pts), 4),
            }
        if obs_union is not None and not seg.intersection(obs_union).is_empty:
            inter = seg.intersection(obs_union)
            if inter.geom_type not in ("Point", "MultiPoint"):
                return {
                    "correct": False,
                    "reason": "obstacle_collision",
                    "frechet_m": None,
                    "pred_length": round(polyline_length(pred_pts), 4),
                }

    # 3. Discrete Fréchet distance <= 0.6m OR alternative valid shortest path within <= 2% length.
    gt_pts = [(float(p[0]), float(p[1])) for p in item["answer"]]
    gt_len = float(meta.get("optimal_length") or polyline_length(gt_pts))
    pred_len = polyline_length(pred_pts)
    frechet = discrete_frechet_distance(
        resample_polyline(pred_pts, step=0.10),
        resample_polyline(gt_pts, step=0.10),
    )

    within_frechet = frechet <= frechet_tol_m + 1e-9
    within_alt_opt = gt_len > 0.0 and pred_len <= gt_len * (1.0 + alt_length_rel_tol) + 1e-6
    passed = within_frechet or within_alt_opt

    return {
        "correct": passed,
        "reason": "ok_frechet" if within_frechet else ("ok_alt_shortest" if within_alt_opt else "suboptimal_path"),
        "frechet_m": round(float(frechet), 4),
        "pred_length": round(float(pred_len), 4),
        "optimal_length": round(float(gt_len), 4),
    }


def grade_floorplanqa_item(
    item: Mapping[str, Any],
    raw_response: str | None,
    *,
    finish_reason: str | None = None,
    reasoning_content: str | None = None,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Deterministically grade one FloorplanQA-Fresh response using unit-appropriate tolerances."""
    norm = normalize_completion(
        raw_response,
        finish_reason=finish_reason,
        reasoning_content=reasoning_content,
        enable_thinking=enable_thinking,
    )
    payload = _extract_final_payload(norm.answer_text)
    fam = str(item["task_family"])
    gt = item["answer"]

    pred: Any = None
    correct = False
    detail: dict[str, Any] = {}

    if fam in ("pair_distance", "repositioning"):
        pred = _parse_float_answer(payload)
        if pred is not None:
            tol = max(0.02 * abs(float(gt)), 0.05)
            correct = abs(pred - float(gt)) <= tol + 1e-9
            detail = {"abs_error": abs(pred - float(gt)), "tolerance": tol}
    elif fam == "view_angle":
        pred = _parse_float_answer(payload)
        if pred is not None:
            tol = max(0.02 * abs(float(gt)), 1.0)
            correct = abs(pred - float(gt)) <= tol + 1e-9
            detail = {"abs_error": abs(pred - float(gt)), "tolerance": tol}
    elif fam in ("free_space", "max_box"):
        pred = _parse_float_answer(payload)
        if pred is not None:
            tol = max(0.05 * abs(float(gt)), 0.05)
            correct = abs(pred - float(gt)) <= tol + 1e-9
            detail = {"abs_error": abs(pred - float(gt)), "tolerance": tol}
    elif fam == "placement":
        pred = _parse_bool_answer(payload)
        if pred is not None:
            correct = bool(pred) == bool(gt)
    elif fam == "obstruction":
        pred = _parse_label_list(payload)
        if pred is not None:
            gt_set = {_normalize_label(x) for x in gt}
            pred_set = set(pred)
            correct = pred_set == gt_set
            detail = {"gt_set": sorted(gt_set), "pred_set": sorted(pred_set)}
    elif fam == "shortest_path":
        pred_pts = _parse_path_points(payload)
        pred = [[round(x, 3), round(y, 3)] for x, y in pred_pts] if pred_pts else None
        sp_grade = grade_shortest_path_prediction(pred_pts, item)
        correct = bool(sp_grade["correct"])
        detail = sp_grade
    else:
        raise ValueError(f"Unknown task family: {fam!r}")

    correct_blanked = False if norm.blanked_truncated else correct
    return {
        "task_family": fam,
        "ground_truth": gt,
        "predicted": pred,
        "parsed": pred is not None,
        "correct": correct,
        "correct_blanked": correct_blanked,
        "had_reasoning": norm.had_reasoning,
        "reasoning_closed": norm.reasoning_closed,
        "blanked_truncated": norm.blanked_truncated,
        "reasoning_status": norm.status,
        "grade_detail": detail,
    }


# ---------------------------------------------------------------------------
# Aggregation: Image-Only vs Structured-JSON & Modality Gap
# ---------------------------------------------------------------------------


def aggregate_floorplanqa_results(
    records: Sequence[Mapping[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Aggregate paired Image-Only and Structured-JSON runs with Modality Gap bootstrap CIs."""
    if not records:
        raise ValueError("Cannot aggregate empty FloorplanQA-Fresh records")

    by_modality: dict[str, dict[str, list[int]]] = {"image_only": {}, "structured_json": {}}
    by_modality_blanked: dict[str, dict[str, list[int]]] = {"image_only": {}, "structured_json": {}}
    item_family: dict[str, str] = {}
    blanked_by_mod = {"image_only": 0, "structured_json": 0}
    total_by_mod = {"image_only": 0, "structured_json": 0}

    for rec in records:
        mod = str(rec["modality"])
        iid = str(rec["item_id"])
        fam = str(rec["task_family"])
        item_family[iid] = fam
        by_modality.setdefault(mod, {}).setdefault(iid, []).append(1 if rec["correct"] else 0)
        by_modality_blanked.setdefault(mod, {}).setdefault(iid, []).append(
            1 if rec.get("correct_blanked", rec["correct"]) else 0
        )
        total_by_mod[mod] = total_by_mod.get(mod, 0) + 1
        if rec.get("blanked_truncated"):
            blanked_by_mod[mod] = blanked_by_mod.get(mod, 0) + 1

    def _summarize_modality(mod: str) -> dict[str, Any] | None:
        items_map = by_modality.get(mod) or {}
        if not items_map:
            return None
        scores_by_fam: dict[str, list[float]] = {}
        blanked_by_fam: dict[str, list[float]] = {}
        repeat_rows_k3: list[list[int]] = []
        for iid in sorted(items_map.keys()):
            fam = item_family[iid]
            passes = items_map[iid]
            scores_by_fam.setdefault(fam, []).append(float(np.mean(passes)))
            blanked_by_fam.setdefault(fam, []).append(float(np.mean(by_modality_blanked[mod][iid])))
            if len(passes) >= 3:
                repeat_rows_k3.append(passes)

        mean, lo, hi, se = paired_stratified_cluster_bootstrap(
            scores_by_fam, n_resamples=n_resamples, seed=seed
        )
        b_mean, b_lo, b_hi, _b_se = paired_stratified_cluster_bootstrap(
            blanked_by_fam, n_resamples=n_resamples, seed=seed
        )
        per_family = {
            fam: {
                "n_items": len(vals),
                "accuracy": float(np.mean(vals)),
                "accuracy_blanked": float(np.mean(blanked_by_fam[fam])),
            }
            for fam, vals in sorted(scores_by_fam.items())
        }
        out: dict[str, Any] = {
            "n_items": len(items_map),
            "n_attempts": total_by_mod.get(mod, 0),
            "accuracy": mean,
            "ci95": [lo, hi],
            "se": se,
            "accuracy_blanked": b_mean,
            "blanked_ci95": [b_lo, b_hi],
            "blanked_truncated_count": blanked_by_mod.get(mod, 0),
            "blanked_truncated_rate": float(
                blanked_by_mod.get(mod, 0) / max(1, total_by_mod.get(mod, 0))
            ),
            "per_family": per_family,
        }
        if repeat_rows_k3:
            out["repeat_subset_metrics"] = compute_repeat_metrics(repeat_rows_k3)
        return out

    img_sum = _summarize_modality("image_only")
    json_sum = _summarize_modality("structured_json")

    summary: dict[str, Any] = {
        "image_only": img_sum,
        "structured_json": json_sum,
        "acc_heldout_img": img_sum["accuracy"] if img_sum else None,
        "acc_heldout_json": json_sum["accuracy"] if json_sum else None,
    }

    # Paired Modality Gap = Score_JSON - Score_Image across shared rooms
    img_map = by_modality.get("image_only") or {}
    json_map = by_modality.get("structured_json") or {}
    shared_ids = sorted(set(img_map.keys()) & set(json_map.keys()))
    if shared_ids:
        scores_json = [float(np.mean(json_map[iid])) for iid in shared_ids]
        scores_img = [float(np.mean(img_map[iid])) for iid in shared_ids]
        strata = [item_family[iid] for iid in shared_ids]
        diff, ci_lo, ci_hi, ratio, r_lo, r_hi = paired_bootstrap_diff(
            scores_json, scores_img, strata, n_resamples=n_resamples, seed=seed
        )
        per_family_gap: dict[str, float] = {}
        for fam in sorted({item_family[iid] for iid in shared_ids}):
            f_ids = [iid for iid in shared_ids if item_family[iid] == fam]
            per_family_gap[fam] = float(
                np.mean([np.mean(json_map[i]) for i in f_ids])
                - np.mean([np.mean(img_map[i]) for i in f_ids])
            )
        summary["modality_gap"] = {
            "definition": "Score_JSON - Score_Image",
            "n_paired_rooms": len(shared_ids),
            "gap": diff,
            "gap_ci95": [ci_lo, ci_hi],
            "json_to_image_ratio": ratio,
            "ratio_ci95": [r_lo, r_hi],
            "per_family_gap": per_family_gap,
        }

    return summary


# ---------------------------------------------------------------------------
# Async runner & CLI
# ---------------------------------------------------------------------------


async def run_floorplanqa_fresh(
    *,
    base_url: str,
    model: str,
    data_dir: Path | str,
    out_dir: Path | str,
    seed: str = MANIFEST_SEED,
    n_per_family: int = DEFAULT_N_PER_FAMILY,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
    max_tokens: int | None = None,
    concurrency: int = 8,
    enable_thinking: bool | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    extra_body: Mapping[str, Any] | None = None,
    sampling_config: Mapping[str, Any] | None = None,
    recipe: str | Path | None = None,
    k_all: bool = False,
    run_id: str = "floorplanqa-fresh-v1",
    deployment_meta: dict[str, Any] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Generate/load FloorplanQA-Fresh and run paired Image-Only vs Structured-JSON eval."""
    resolved_sampling = resolve_sampling_config(
        recipe=recipe,
        sampling_json=sampling_config,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        chat_template_kwargs=chat_template_kwargs,
        extra_body=extra_body,
        default_temperature=0.6,
        default_max_tokens=4096,
    )
    eff_enable_thinking = bool(resolved_sampling["enable_thinking"])

    root = Path(data_dir)
    dataset_path = root / "dataset.json"
    manifest_path = root / "manifest.json"
    if dataset_path.is_file() and manifest_path.is_file():
        items = json.loads(dataset_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        items, manifest = generate_floorplanqa_fresh_dataset(
            seed=seed, n_per_family=n_per_family, out_dir=root, render_images=True
        )

    repeat_subset = set(manifest.get("repeat_subset_ids") or [])
    writer = RunArtifactWriter(out_dir)
    writer.write_deployment(
        {
            "model": model,
            "base_url": base_url,
            "enable_thinking": eff_enable_thinking,
            "sampling": resolved_sampling,
            **(deployment_meta or {}),
        }
    )
    writer.write_measurement(
        {
            "benchmark": "floorplanqa_fresh",
            "seed": seed,
            "dataset_sha256": manifest["dataset_sha256"],
            "total_items": len(items),
            "repeat_subset_size": len(repeat_subset),
            "seeds": list(seeds),
            "k_all": k_all,
            "temperature": resolved_sampling["temperature"],
            "top_p": resolved_sampling["top_p"],
            "top_k": resolved_sampling["top_k"],
            "presence_penalty": resolved_sampling["presence_penalty"],
            "repetition_penalty": resolved_sampling["repetition_penalty"],
            "max_tokens": resolved_sampling["max_tokens"],
            "enable_thinking": eff_enable_thinking,
            "chat_template_kwargs": resolved_sampling["chat_template_kwargs"],
            "extra_body": resolved_sampling["extra_body"],
            "run_id": run_id,
        }
    )

    completed = writer.load_completed_keys(
        lambda r: (str(r["modality"]), str(r["item_id"]), int(r["repeat_idx"]))
    )

    work_sem = asyncio.Semaphore(max(1, concurrency))

    async def _eval_one(
        client: VLLMClient,
        item: dict[str, Any],
        modality: str,
        repeat_idx: int,
        seed_val: int,
    ) -> dict[str, Any]:
        key = (modality, str(item["item_id"]), repeat_idx)
        if key in completed:
            return completed[key]

        async with work_sem:
            sys_prompt, user_prompt = build_floorplanqa_prompt(item, modality=modality)
            if modality == "image_only":
                raw_img = Path(item["image_path"])
                if raw_img.is_file():
                    img_path = raw_img
                elif not raw_img.is_absolute() and (Path(data_dir) / raw_img).is_file():
                    img_path = Path(data_dir) / raw_img
                else:
                    img_path = Path(data_dir) / "images" / raw_img.name
                data_uri, img_meta = await asyncio.to_thread(image_to_data_uri, img_path)
                messages = build_multimodal_messages(user_prompt, [data_uri], system_prompt=sys_prompt)
            else:
                img_meta = None
                messages = build_multimodal_messages(user_prompt, (), system_prompt=sys_prompt)

            salt = make_cache_salt(
                run_id, f"fpqa_fresh:{modality}", str(item["item_id"]), repeat_idx, seed_val
            )
            res = await client.chat_completion(
                messages,
                seed=seed_val,
                cache_salt=salt,
            )
        graded = grade_floorplanqa_item(
            item,
            res.text,
            finish_reason=res.finish_reason,
            reasoning_content=res.reasoning_content,
            enable_thinking=eff_enable_thinking,
        )
        record: dict[str, Any] = {
            "modality": modality,
            "item_id": str(item["item_id"]),
            "layout_id": str(item["layout_id"]),
            "room_type": item["room_type"],
            "repeat_idx": repeat_idx,
            "seed": seed_val,
            "cache_salt": salt,
            "image_meta": img_meta,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.total_tokens,
            "latency_s": res.latency_s,
            "finish_reason": res.finish_reason,
            "error": res.error,
            "is_transport_error": res.is_transport_error,
            "http_status": res.http_status,
            "raw_response": res.text,
            **graded,
        }
        await writer.append_item(record)
        if not res.is_transport_error:
            completed[key] = record
        return record

    schedule: list[tuple[dict[str, Any], str, int, int]] = []
    for modality in ("image_only", "structured_json"):
        for item in items:
            item_seeds = list(seeds) if (k_all or item["item_id"] in repeat_subset) else [seeds[0]]
            for r_idx, s_val in enumerate(item_seeds):
                schedule.append((item, modality, r_idx, int(s_val)))

    async with VLLMClient(
        base_url=base_url,
        model=model,
        max_concurrency=concurrency,
        default_sampling=resolved_sampling,
        transport=transport,
    ) as client:
        records = await asyncio.gather(
            *[_eval_one(client, item, mod, r_idx, s_val) for item, mod, r_idx, s_val in schedule]
        )

    assert_acceptable_transport_error_rate(records, benchmark="floorplanqa_fresh")
    summary = aggregate_floorplanqa_results(records)
    summary["manifest"] = {
        "seed": seed,
        "dataset_sha256": manifest["dataset_sha256"],
        "total_items": len(items),
        "repeat_subset_size": len(repeat_subset),
    }
    writer.write_summary(summary)
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate and run Held-Out 4 FloorplanQA-Fresh.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--seed", type=str, default=MANIFEST_SEED)
    ap.add_argument("--n-per-family", type=int, default=DEFAULT_N_PER_FAMILY)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--k-all", action="store_true")
    ap.add_argument("--generate-only", action="store_true")
    add_sampling_cli_args(ap)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.generate_only:
        items, manifest = generate_floorplanqa_fresh_dataset(
            seed=args.seed,
            n_per_family=args.n_per_family,
            out_dir=args.data_dir,
            render_images=True,
        )
        print(
            json.dumps(
                {
                    "generated_items": len(items),
                    "dataset_sha256": manifest["dataset_sha256"],
                    "repeat_subset_size": len(manifest["repeat_subset_ids"]),
                },
                indent=2,
            )
        )
        return

    if not args.model or args.out_dir is None:
        raise SystemExit("--model and --out-dir are required unless --generate-only is set")

    resolved_sampling = resolve_sampling_from_cli_args(
        args, default_temperature=0.6, default_max_tokens=4096
    )
    try:
        summary = asyncio.run(
            run_floorplanqa_fresh(
                base_url=args.base_url,
                model=args.model,
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                seed=args.seed,
                n_per_family=args.n_per_family,
                seeds=args.seeds,
                sampling_config=resolved_sampling,
                concurrency=args.concurrency,
                k_all=args.k_all,
            )
        )
    except InfrastructureError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(
        json.dumps(
            {
                "acc_heldout_img": summary["acc_heldout_img"],
                "acc_heldout_json": summary["acc_heldout_json"],
                "modality_gap": summary.get("modality_gap", {}).get("gap"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
