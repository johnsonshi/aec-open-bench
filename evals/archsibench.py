"""Core 1: ArchSIBench materializer, manifest builder, anti-benchmaxing probes, and runner.

Upstream dataset: `ArchSIBench/ArchSIBench` pinned to revision
`96c8aeef3f17cb73be511b29310767f8a13ff8a4` (Apache-2.0).

Disclosed upstream fixes (METHODOLOGY.md §3.2):
  1. Preserves single-image stems at `max_long_side=1024` (fixes upstream
     `eval.py:104-112` bug crushing 2,450 single-image floorplans to 256px).
  2. Normalizes `q1490` typo `"sub_task_tye"` -> `"sub_task_type"`.
  3. Supports exact option-order permutation on BOTH text-option subtasks (13)
     and 2x2 quadrant image-option subtasks (4), plus per-item directional
     regex screening for 90-degree geometric rotation probes.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evals.common import (
    InfrastructureError,
    RunArtifactWriter,
    VLLMClient,
    add_sampling_cli_args,
    assert_acceptable_transport_error_rate,
    build_multimodal_messages,
    image_to_data_uri,
    make_cache_salt,
    resize_image_max_long_side,
    resolve_sampling_config,
    resolve_sampling_from_cli_args,
    sha256_bytes,
    stable_int_seed,
    write_json_atomic,
)
from evals.markup import extract_mcq_letter, normalize_completion
from evals.stats import (
    chi_square_position_prior,
    compute_repeat_metrics,
    paired_bootstrap_diff,
    paired_stratified_cluster_bootstrap,
)

HF_DATASET_REPO = "ArchSIBench/ArchSIBench"
HF_REVISION = "96c8aeef3f17cb73be511b29310767f8a13ff8a4"
HF_BASE_RESOLVE_URL = (
    f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/{HF_REVISION}"
)
MANIFEST_SEED = "2026-11-29"
DEFAULT_PER_SUBTASK = 30
DEFAULT_SEEDS: tuple[int, ...] = (101, 202, 303)
DEFAULT_MAX_LONG_SIDE = 1024
DEFAULT_QUADRANT_TILE_SIZE = 512

# Item-validated direction-free screen (METHODOLOGY.md §4):
# Rejects any item whose stem or any option contains directional/handedness language.
DIRECTIONAL_SCREEN_RE = re.compile(
    r"\b(?:left|right|north|south|east|west|top|bottom|above|below|"
    r"upper|lower|front|back|behind|ahead|up|down|clockwise|"
    r"counterclockwise|vertical|horizontal)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Normalization & dataset manifest
# ---------------------------------------------------------------------------


def normalize_archsibench_item(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a raw ArchSIBench item dict (fixing `q1490` `sub_task_tye` typo)."""
    item = copy.deepcopy(dict(raw))
    if "sub_task_type" not in item:
        if "sub_task_tye" in item:
            item["sub_task_type"] = item.pop("sub_task_tye")
        else:
            raise KeyError(f"Item {item.get('id')} missing sub_task_type")
    else:
        item.pop("sub_task_tye", None)

    stem = item.get("stem") or {}
    stem_images = stem.get("images") or []
    options = item.get("options") or []
    is_image_options = any(o.get("type") == "image" for o in options)
    item["is_image_options"] = is_image_options
    item["n_stem_images"] = len(stem_images)
    item["answer"] = str(item["answer"]).strip().upper()
    return item


def load_archsibench_questions(questions_path: Path | str) -> list[dict[str, Any]]:
    """Load and normalize all ArchSIBench items from local `questions.json`."""
    raw = json.loads(Path(questions_path).read_text(encoding="utf-8-sig"))
    items = [normalize_archsibench_item(x) for x in raw]
    items.sort(key=lambda x: str(x["id"]))
    return items


def build_stratified_manifest(
    items: Sequence[Mapping[str, Any]],
    *,
    per_subtask: int = DEFAULT_PER_SUBTASK,
    seed: str = MANIFEST_SEED,
    full: bool = False,
) -> dict[str, Any]:
    """Build deterministic frozen Stratified-510 (or full 3,000) ArchSIBench manifest.

    Records exact `stratum_population_sizes` (`N_h`) for every subtask so downstream
    scoring can compute both macro-balanced and Horvitz-Thompson population-weighted
    estimates.
    """
    normalized = [normalize_archsibench_item(x) for x in items]
    by_subtask: dict[str, list[dict[str, Any]]] = {}
    for item in normalized:
        by_subtask.setdefault(str(item["sub_task_type"]), []).append(item)

    subtasks = sorted(by_subtask.keys())
    stratum_population_sizes: dict[str, int] = {}
    selected_ids: list[str] = []
    selected_by_subtask: dict[str, list[str]] = {}

    for st in subtasks:
        pool = sorted(by_subtask[st], key=lambda x: str(x["id"]))
        stratum_population_sizes[st] = len(pool)
        if full or len(pool) <= per_subtask:
            chosen = [str(x["id"]) for x in pool]
        else:
            rng = np.random.default_rng(stable_int_seed(seed, "archsibench_manifest", st))
            chosen_idx = sorted(int(i) for i in rng.choice(len(pool), size=per_subtask, replace=False))
            chosen = [str(pool[i]["id"]) for i in chosen_idx]
        selected_by_subtask[st] = chosen
        selected_ids.extend(chosen)

    selected_ids.sort()
    manifest_sha = sha256_bytes("\n".join(selected_ids).encode("utf-8"))
    return {
        "benchmark": "archsibench",
        "hf_repo": HF_DATASET_REPO,
        "hf_revision": HF_REVISION,
        "seed": seed,
        "mode": "full" if full else f"stratified_{len(selected_ids)}",
        "per_subtask": None if full else per_subtask,
        "total_population": sum(stratum_population_sizes.values()),
        "total_selected": len(selected_ids),
        "n_subtasks": len(subtasks),
        "stratum_population_sizes": stratum_population_sizes,
        "selected_by_subtask": selected_by_subtask,
        "item_ids": selected_ids,
        "manifest_sha256": manifest_sha,
    }


def collect_required_image_paths(items: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return sorted unique relative image paths referenced by `items`."""
    paths: set[str] = set()
    for item in items:
        for img in (item.get("stem") or {}).get("images") or []:
            p = img.get("path")
            if p:
                paths.add(str(p))
        for opt in item.get("options") or []:
            if opt.get("type") == "image" and opt.get("path"):
                paths.add(str(opt["path"]))
    return sorted(paths)


# ---------------------------------------------------------------------------
# Async materializer from Hugging Face Hub
# ---------------------------------------------------------------------------


async def _download_file(
    client: httpx.AsyncClient,
    url: str,
    dest: Path,
    sem: asyncio.Semaphore,
    *,
    max_retries: int = 8,
) -> bool:
    """Atomically download one file if missing or empty, honoring HTTP 429 Retry-After."""
    if dest.is_file() and dest.stat().st_size > 0:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.tmp"
    async with sem:
        for attempt in range(max_retries):
            try:
                resp = await client.get(url, follow_redirects=True)
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", 5.0 * (attempt + 1)))
                    if attempt + 1 >= max_retries:
                        resp.raise_for_status()
                    await asyncio.sleep(min(retry_after, 60.0))
                    continue
                resp.raise_for_status()
                tmp.write_bytes(resp.content)
                os.replace(tmp, dest)
                return True
            except (httpx.TransportError, httpx.HTTPStatusError):
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
                if attempt + 1 >= max_retries:
                    raise
                await asyncio.sleep(min(2.0 * (2**attempt), 45.0))
    return False


async def materialize_archsibench(
    data_dir: Path | str,
    *,
    manifest_path: Path | str | None = None,
    per_subtask: int = DEFAULT_PER_SUBTASK,
    seed: str = MANIFEST_SEED,
    full: bool = False,
    concurrency: int = 4,
    hf_token: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Download `questions.json` and required PNGs from HF Hub at pinned revision.

    Returns `(selected_items, manifest)`.
    """
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    questions_path = root / "questions.json"

    headers = {"User-Agent": "aec-open-bench/1.0"}
    token = hf_token or os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    sem = asyncio.Semaphore(max(1, concurrency))
    timeout = httpx.Timeout(60.0, connect=20.0)

    async with httpx.AsyncClient(headers=headers, timeout=timeout) as client:
        if not questions_path.is_file() or questions_path.stat().st_size == 0:
            await _download_file(
                client,
                f"{HF_BASE_RESOLVE_URL}/questions.json",
                questions_path,
                sem,
            )

        all_items = load_archsibench_questions(questions_path)
        if manifest_path and Path(manifest_path).is_file():
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        else:
            manifest = build_stratified_manifest(
                all_items, per_subtask=per_subtask, seed=seed, full=full
            )
            if manifest_path:
                write_json_atomic(manifest_path, manifest)

        id_set = set(manifest["item_ids"])
        selected_items = [x for x in all_items if str(x["id"]) in id_set]
        rel_paths = collect_required_image_paths(selected_items)

        tasks = [
            _download_file(client, f"{HF_BASE_RESOLVE_URL}/{rel}", root / rel, sem)
            for rel in rel_paths
        ]
        if tasks:
            await asyncio.gather(*tasks)

    return selected_items, manifest


# ---------------------------------------------------------------------------
# Image assembly (fixes upstream 256px stem crush bug + 2x2 labeled quadrant grid)
# ---------------------------------------------------------------------------


def _load_badge_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for font_name in (
        "DejaVuSans-Bold.ttf",
        "LiberationSans-Bold.ttf",
        "Arial Bold.ttf",
        "Helvetica.ttc",
    ):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_corner_badge(
    canvas: Image.Image,
    label: str,
    x: int,
    y: int,
    *,
    font_size: int = 28,
) -> None:
    """Draw a crisp high-contrast corner label badge (e.g. 'A', 'B', 'C', 'D', 'Reference')."""
    draw = ImageDraw.Draw(canvas)
    font = _load_badge_font(font_size)
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x = max(8, font_size // 3)
    pad_y = max(5, font_size // 4)
    box = (x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y)
    draw.rectangle(box, fill=(20, 24, 31), outline=(255, 255, 255), width=2)
    draw.text(
        (x + pad_x - bbox[0], y + pad_y - bbox[1]),
        label,
        fill=(255, 255, 255),
        font=font,
    )


def _fit_tile_on_canvas(img: Image.Image, tile_w: int, tile_h: int) -> Image.Image:
    """Fit `img` preserving aspect ratio inside a `(tile_w, tile_h)` white tile."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    scale = min(tile_w / float(w), tile_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if (new_w, new_h) != (w, h):
        rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (tile_w, tile_h), (255, 255, 255))
    ox = (tile_w - new_w) // 2
    oy = (tile_h - new_h) // 2
    tile.paste(rgb, (ox, oy))
    return tile


def _rotate_90_ccw(img: Image.Image, k: int) -> Image.Image:
    k_mod = k % 4
    if k_mod == 0:
        return img
    if k_mod == 1:
        return img.transpose(Image.Transpose.ROTATE_90)
    if k_mod == 2:
        return img.transpose(Image.Transpose.ROTATE_180)
    return img.transpose(Image.Transpose.ROTATE_270)


def render_option_quadrant_grid(
    option_images: Sequence[Image.Image],
    labels: Sequence[str] = ("A", "B", "C", "D"),
    *,
    tile_size: int = DEFAULT_QUADRANT_TILE_SIZE,
    gutter: int = 8,
) -> Image.Image:
    """Render 4 option images into a cleanly labeled 2x2 quadrant grid (A/B/C/D).

    Quadrant mapping:
      top-left = labels[0] ('A'), top-right = labels[1] ('B'),
      bottom-left = labels[2] ('C'), bottom-right = labels[3] ('D').
    """
    if len(option_images) != 4 or len(labels) != 4:
        raise ValueError(
            f"2x2 quadrant grid requires 4 option images and 4 labels, got {len(option_images)} / {len(labels)}"
        )
    grid_w = 2 * tile_size + 3 * gutter
    grid_h = 2 * tile_size + 3 * gutter
    canvas = Image.new("RGB", (grid_w, grid_h), (242, 244, 247))
    draw = ImageDraw.Draw(canvas)

    coords = [
        (gutter, gutter),
        (2 * gutter + tile_size, gutter),
        (gutter, 2 * gutter + tile_size),
        (2 * gutter + tile_size, 2 * gutter + tile_size),
    ]
    for (x, y), img, lab in zip(coords, option_images, labels):
        tile = _fit_tile_on_canvas(img, tile_size, tile_size)
        canvas.paste(tile, (x, y))
        draw.rectangle(
            (x, y, x + tile_size - 1, y + tile_size - 1),
            outline=(180, 188, 198),
            width=2,
        )
        _draw_corner_badge(canvas, str(lab), x + 8, y + 8, font_size=max(20, tile_size // 16))

    return canvas


def assemble_archsibench_image(
    item: Mapping[str, Any],
    data_dir: Path | str,
    *,
    max_long_side: int = DEFAULT_MAX_LONG_SIDE,
    tile_size: int = DEFAULT_QUADRANT_TILE_SIZE,
    option_order: Sequence[int] | None = None,
    rotate_90_k: int = 0,
) -> Image.Image:
    """Assemble the single evaluation image for an ArchSIBench item.

    - Text-option items (1 stem image): preserves stem at `max_long_side=1024`
      (fixing upstream 256px stem-crush bug), with optional 90° rotation.
    - Image-option items (4 option images, optionally 1 stem image):
      renders a clean 2x2 labeled quadrant grid (A/B/C/D, each tile <= 512px),
      optionally side-by-side with the labeled reference stem image, capped to
      `max_long_side=1024`.
    """
    root = Path(data_dir)
    stem_imgs_meta = (item.get("stem") or {}).get("images") or []
    options = list(item.get("options") or [])
    is_image_options = any(o.get("type") == "image" for o in options)

    if not is_image_options:
        if not stem_imgs_meta:
            raise ValueError(f"Text-option item {item.get('id')} has no stem image")
        stem_path = root / stem_imgs_meta[0]["path"]
        with Image.open(stem_path) as im:
            rgb = im.convert("RGB")
        if rotate_90_k:
            rgb = _rotate_90_ccw(rgb, rotate_90_k)
        out, _ = resize_image_max_long_side(rgb, max_long_side)
        return out

    # Image-option item (4 options A, B, C, D)
    if option_order is not None:
        ordered_opts = [options[i] for i in option_order]
    else:
        ordered_opts = options
    labels = ["A", "B", "C", "D"][: len(ordered_opts)]
    opt_imgs: list[Image.Image] = []
    for opt in ordered_opts:
        with Image.open(root / opt["path"]) as im:
            opt_imgs.append(im.convert("RGB"))

    grid = render_option_quadrant_grid(opt_imgs, labels=labels, tile_size=tile_size)

    if stem_imgs_meta:
        with Image.open(root / stem_imgs_meta[0]["path"]) as im:
            stem_rgb = im.convert("RGB")
        if rotate_90_k:
            stem_rgb = _rotate_90_ccw(stem_rgb, rotate_90_k)
        # Side-by-side: reference stem on left, 2x2 quadrant grid on right.
        gutter = 10
        stem_h = grid.height
        stem_w = max(tile_size, int(round(stem_rgb.width * (stem_h / float(stem_rgb.height)))))
        stem_w = min(stem_w, grid.width)
        stem_panel = _fit_tile_on_canvas(stem_rgb, stem_w, stem_h)
        composite = Image.new(
            "RGB", (stem_w + grid.width + 3 * gutter, grid.height + 2 * gutter), (242, 244, 247)
        )
        composite.paste(stem_panel, (gutter, gutter))
        draw = ImageDraw.Draw(composite)
        draw.rectangle(
            (gutter, gutter, gutter + stem_w - 1, gutter + stem_h - 1),
            outline=(120, 130, 145),
            width=2,
        )
        _draw_corner_badge(composite, "Reference", gutter + 8, gutter + 8, font_size=24)
        composite.paste(grid, (2 * gutter + stem_w, gutter))
        final_img, _ = resize_image_max_long_side(composite, max_long_side)
        return final_img

    final_img, _ = resize_image_max_long_side(grid, max_long_side)
    return final_img


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def build_archsibench_prompt(item: Mapping[str, Any]) -> tuple[str, str]:
    """Return `(prompt_text, valid_options)` for an ArchSIBench item."""
    stem = item.get("stem") or {}
    options = item.get("options") or []
    is_image_options = any(o.get("type") == "image" for o in options)
    has_stem_image = bool(stem.get("images"))

    labels = [str(o["label"]).strip().upper() for o in options]
    valid_options = "".join(labels)
    labels_display = ", ".join(labels[:-1]) + f", or {labels[-1]}" if len(labels) > 1 else labels[0]

    lines: list[str] = [str(stem.get("text", "")).strip()]
    if stem.get("Description"):
        lines.append(f"\nDescription: {str(stem['Description']).strip()}")
    if stem.get("Requirement"):
        lines.append(f"\nRequirement: {str(stem['Requirement']).strip()}")

    if is_image_options:
        if has_stem_image:
            lines.append(
                "\nThe left panel shows the Reference image, and the right panel shows "
                "a 2x2 grid of four candidate images labeled A (top-left), B (top-right), "
                "C (bottom-left), and D (bottom-right)."
            )
        else:
            lines.append(
                "\nThe image shows a 2x2 grid of four candidate images labeled A (top-left), "
                "B (top-right), C (bottom-left), and D (bottom-right)."
            )
    else:
        lines.append("\nOptions:")
        for opt in options:
            lines.append(f"{opt['label']}. {str(opt.get('content', '')).strip()}")

    lines.append(
        f"\nRespond with the single best option letter ({labels_display}) and end your "
        f"response with `Answer: <LETTER>`."
    )
    return "\n".join(lines), valid_options


# ---------------------------------------------------------------------------
# Anti-Benchmaxing Probe Generators (Check A: Permutation & Direction-Free Rot90)
# ---------------------------------------------------------------------------


def _deterministic_derangement(n: int, rng: np.random.Generator) -> list[int]:
    """Return a deterministic derangement of `0..n-1` (no index stays fixed)."""
    if n < 2:
        return list(range(n))
    if n == 2:
        return [1, 0]
    perm = list(range(n))
    for _ in range(64):
        cand = [int(x) for x in rng.permutation(n)]
        if all(cand[i] != i for i in range(n)):
            return cand
    # Cyclic shift fallback is always a valid derangement for n >= 2.
    return perm[1:] + perm[:1]


def permute_archsibench_item(
    item: Mapping[str, Any],
    seed: str = MANIFEST_SEED,
) -> dict[str, Any]:
    """Deterministically permute A/B/C/D options on a text-option OR image-option item.

    On image-option items, permuting `options` directly permutes the 2x2 quadrant
    layout (`A` top-left, `B` top-right, `C` bottom-left, `D` bottom-right) when
    rendered via `assemble_archsibench_image`.
    """
    norm = normalize_archsibench_item(item)
    orig_options = norm["options"]
    m = len(orig_options)
    rng = np.random.default_rng(stable_int_seed(seed, "option_perm", norm["id"]))
    order = _deterministic_derangement(m, rng)

    orig_labels = [str(o["label"]).strip().upper() for o in orig_options]
    new_options: list[dict[str, Any]] = []
    orig_to_new: dict[str, str] = {}
    new_to_orig: dict[str, str] = {}

    for new_pos, orig_idx in enumerate(order):
        new_label = orig_labels[new_pos]
        orig_label = orig_labels[orig_idx]
        opt_copy = copy.deepcopy(orig_options[orig_idx])
        opt_copy["label"] = new_label
        new_options.append(opt_copy)
        orig_to_new[orig_label] = new_label
        new_to_orig[new_label] = orig_label

    perm_item = copy.deepcopy(norm)
    perm_item["orig_id"] = str(norm["id"])
    perm_item["id"] = f"{norm['id']}__perm"
    perm_item["probe_type"] = "option_permutation"
    perm_item["options"] = new_options
    perm_item["orig_answer"] = norm["answer"]
    perm_item["answer"] = orig_to_new[norm["answer"]]
    perm_item["option_order"] = order
    perm_item["orig_to_new_label"] = orig_to_new
    perm_item["new_to_orig_label"] = new_to_orig
    return perm_item


def generate_option_permutation_probes(
    items: Sequence[Mapping[str, Any]],
    *,
    per_subtask: int = 10,
    seed: str = MANIFEST_SEED,
) -> list[dict[str, Any]]:
    """Generate 170 option-order permutation probes (10 per all 17 subtasks)."""
    normalized = [normalize_archsibench_item(x) for x in items]
    by_subtask: dict[str, list[dict[str, Any]]] = {}
    for x in normalized:
        by_subtask.setdefault(str(x["sub_task_type"]), []).append(x)

    probes: list[dict[str, Any]] = []
    for st in sorted(by_subtask.keys()):
        pool = sorted(by_subtask[st], key=lambda x: str(x["id"]))
        rng = np.random.default_rng(stable_int_seed(seed, "perm_select", st))
        k = min(per_subtask, len(pool))
        idxs = sorted(int(i) for i in rng.choice(len(pool), size=k, replace=False))
        for i in idxs:
            probes.append(permute_archsibench_item(pool[i], seed=seed))
    return probes


def is_direction_free(item: Mapping[str, Any]) -> bool:
    """Return True iff `item` is a single-image text-option item with zero directional terms.

    Screens stem `text`, `Description`, `Requirement`, and EVERY option text against
    `DIRECTIONAL_SCREEN_RE` (verified to filter `q0237`, `q0372`, `q0800`).
    """
    norm = normalize_archsibench_item(item)
    if norm["is_image_options"] or norm["n_stem_images"] != 1:
        return False

    stem = norm.get("stem") or {}
    texts_to_check: list[str] = [
        str(stem.get("text", "")),
        str(stem.get("Description", "")),
        str(stem.get("Requirement", "")),
    ]
    for opt in norm.get("options") or []:
        texts_to_check.append(str(opt.get("content", "")))

    combined = "\n".join(texts_to_check)
    return DIRECTIONAL_SCREEN_RE.search(combined) is None


def generate_rotation_probes(
    items: Sequence[Mapping[str, Any]],
    *,
    max_per_subtask: int = 10,
    seed: str = MANIFEST_SEED,
    rotate_90_k: int = 1,
) -> list[dict[str, Any]]:
    """Generate item-validated direction-free 90-degree rotation probes."""
    eligible_by_st: dict[str, list[dict[str, Any]]] = {}
    for raw in items:
        norm = normalize_archsibench_item(raw)
        if is_direction_free(norm):
            eligible_by_st.setdefault(str(norm["sub_task_type"]), []).append(norm)

    probes: list[dict[str, Any]] = []
    for st in sorted(eligible_by_st.keys()):
        pool = sorted(eligible_by_st[st], key=lambda x: str(x["id"]))
        rng = np.random.default_rng(stable_int_seed(seed, "rot90_select", st))
        k = min(max_per_subtask, len(pool))
        idxs = sorted(int(i) for i in rng.choice(len(pool), size=k, replace=False))
        for i in idxs:
            probe = copy.deepcopy(pool[i])
            probe["orig_id"] = str(pool[i]["id"])
            probe["id"] = f"{pool[i]['id']}__rot90"
            probe["probe_type"] = "rotation_90"
            probe["rotate_90_k"] = rotate_90_k
            probes.append(probe)
    return probes


# ---------------------------------------------------------------------------
# Scoring & aggregation
# ---------------------------------------------------------------------------


def score_archsibench_response(
    item: Mapping[str, Any],
    raw_text: str | None,
    *,
    finish_reason: str | None = None,
    reasoning_content: str | None = None,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Score one ArchSIBench response using Pipette markup normalization + MCQ extraction."""
    options = item.get("options") or []
    valid_options = "".join(str(o["label"]).strip().upper() for o in options) or "ABCD"
    gt = str(item["answer"]).strip().upper()

    norm = normalize_completion(
        raw_text,
        finish_reason=finish_reason,
        reasoning_content=reasoning_content,
        enable_thinking=enable_thinking,
    )
    pred = extract_mcq_letter(norm.answer_text, valid_options=valid_options)
    correct_raw = pred is not None and pred == gt
    correct_blanked = False if norm.blanked_truncated else correct_raw

    return {
        "ground_truth": gt,
        "valid_options": valid_options,
        "predicted": pred,
        "correct": correct_raw,
        "correct_blanked": correct_blanked,
        "had_reasoning": norm.had_reasoning,
        "reasoning_closed": norm.reasoning_closed,
        "blanked_truncated": norm.blanked_truncated,
        "reasoning_status": norm.status,
        "normalized_answer": norm.answer_text,
    }


def aggregate_archsibench_results(
    records: Sequence[Mapping[str, Any]],
    *,
    stratum_population_sizes: Mapping[str, int] | None = None,
    n_resamples: int = 10000,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Aggregate per-attempt ArchSIBench records into macro & population-weighted metrics."""
    if not records:
        raise ValueError("Cannot aggregate empty ArchSIBench records")

    # Group repeats by (sub_task_type, item_id)
    item_meta: dict[str, str] = {}
    item_raw_passes: dict[str, list[int]] = {}
    item_blanked_passes: dict[str, list[int]] = {}
    pred_counts: dict[str, int] = {}
    gt_counts: dict[str, int] = {}
    blanked_count = 0

    for rec in records:
        item_id = str(rec["item_id"])
        st = str(rec["sub_task_type"])
        item_meta[item_id] = st
        item_raw_passes.setdefault(item_id, []).append(1 if rec["correct"] else 0)
        item_blanked_passes.setdefault(item_id, []).append(
            1 if rec.get("correct_blanked", rec["correct"]) else 0
        )
        if rec.get("blanked_truncated"):
            blanked_count += 1
        gt = str(rec["ground_truth"]).upper()
        gt_counts[gt] = gt_counts.get(gt, 0) + 1
        pred = rec.get("predicted")
        if pred:
            p = str(pred).upper()
            pred_counts[p] = pred_counts.get(p, 0) + 1

    # Cluster scores per stratum (mean pass rate across repeats for each item)
    raw_by_st: dict[str, list[float]] = {}
    blanked_by_st: dict[str, list[float]] = {}
    for item_id in sorted(item_meta.keys()):
        st = item_meta[item_id]
        raw_by_st.setdefault(st, []).append(float(np.mean(item_raw_passes[item_id])))
        blanked_by_st.setdefault(st, []).append(float(np.mean(item_blanked_passes[item_id])))

    macro_mean, macro_lo, macro_hi, macro_se = paired_stratified_cluster_bootstrap(
        raw_by_st, stratum_weights=None, n_resamples=n_resamples, seed=seed
    )
    macro_b_mean, macro_b_lo, macro_b_hi, macro_b_se = paired_stratified_cluster_bootstrap(
        blanked_by_st, stratum_weights=None, n_resamples=n_resamples, seed=seed
    )

    if stratum_population_sizes:
        weights = {st: float(stratum_population_sizes[st]) for st in raw_by_st}
    else:
        weights = {st: float(len(vals)) for st, vals in raw_by_st.items()}

    pop_mean, pop_lo, pop_hi, pop_se = paired_stratified_cluster_bootstrap(
        raw_by_st, stratum_weights=weights, n_resamples=n_resamples, seed=seed
    )
    pop_b_mean, pop_b_lo, pop_b_hi, pop_b_se = paired_stratified_cluster_bootstrap(
        blanked_by_st, stratum_weights=weights, n_resamples=n_resamples, seed=seed
    )

    repeat_metrics = compute_repeat_metrics(
        [item_raw_passes[iid] for iid in sorted(item_raw_passes.keys())]
    )
    per_subtask = {
        st: {
            "n_items": len(vals),
            "population_size": int(weights[st]),
            "accuracy": float(np.mean(vals)),
            "accuracy_blanked": float(np.mean(blanked_by_st[st])),
        }
        for st, vals in sorted(raw_by_st.items())
    }

    return {
        "n_items": len(item_meta),
        "n_attempts": len(records),
        "macro_acc": macro_mean,
        "macro_ci95": [macro_lo, macro_hi],
        "macro_se": macro_se,
        "pop_weighted_acc": pop_mean,
        "pop_weighted_ci95": [pop_lo, pop_hi],
        "pop_weighted_se": pop_se,
        "macro_acc_blanked": macro_b_mean,
        "macro_blanked_ci95": [macro_b_lo, macro_b_hi],
        "macro_blanked_se": macro_b_se,
        "pop_weighted_acc_blanked": pop_b_mean,
        "pop_weighted_blanked_ci95": [pop_b_lo, pop_b_hi],
        "pop_weighted_blanked_se": pop_b_se,
        "blanked_truncated_count": blanked_count,
        "blanked_truncated_rate": float(blanked_count / len(records)),
        "repeat_metrics": repeat_metrics,
        "position_prior_chi2": chi_square_position_prior(pred_counts, gt_counts),
        "per_subtask": per_subtask,
    }


def compute_option_permutation_metrics(
    orig_records: Sequence[Mapping[str, Any]],
    perm_records: Sequence[Mapping[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Compute Option-Permutation Flip Rate, accuracy drop, and GT-conditioned Chi-Square."""
    orig_by_id = {str(r["item_id"]): r for r in orig_records}
    matched_orig_scores: list[float] = []
    matched_perm_scores: list[float] = []
    matched_strata: list[str] = []

    flips = 0
    flips_text = 0
    total_text = 0
    flips_img = 0
    total_img = 0
    pred_counts: dict[str, int] = {}
    gt_counts: dict[str, int] = {}

    for pr in perm_records:
        orig_id = str(pr.get("orig_id") or str(pr["item_id"]).removesuffix("__perm"))
        if orig_id not in orig_by_id:
            continue
        or_rec = orig_by_id[orig_id]
        matched_orig_scores.append(1.0 if or_rec["correct"] else 0.0)
        matched_perm_scores.append(1.0 if pr["correct"] else 0.0)
        matched_strata.append(str(pr["sub_task_type"]))

        orig_pred = or_rec.get("predicted")
        perm_pred = pr.get("predicted")
        new_to_orig: Mapping[str, str] = pr.get("new_to_orig_label") or {}
        mapped_perm_pred = new_to_orig.get(str(perm_pred).upper()) if perm_pred else None
        flipped = (orig_pred != mapped_perm_pred)
        if flipped:
            flips += 1

        if pr.get("is_image_options"):
            total_img += 1
            if flipped:
                flips_img += 1
        else:
            total_text += 1
            if flipped:
                flips_text += 1

        # Pool GT and predicted labels across original + permuted views for position-prior test.
        for rec in (or_rec, pr):
            gt_l = str(rec["ground_truth"]).upper()
            gt_counts[gt_l] = gt_counts.get(gt_l, 0) + 1
            p_l = rec.get("predicted")
            if p_l:
                p_u = str(p_l).upper()
                pred_counts[p_u] = pred_counts.get(p_u, 0) + 1

    n = len(matched_orig_scores)
    if n == 0:
        raise ValueError("No matched original/permuted pairs to score")

    diff, ci_lo, ci_hi, ratio, r_lo, r_hi = paired_bootstrap_diff(
        matched_orig_scores,
        matched_perm_scores,
        matched_strata,
        n_resamples=n_resamples,
        seed=seed,
    )
    return {
        "n_paired": n,
        "acc_orig": float(np.mean(matched_orig_scores)),
        "acc_perm": float(np.mean(matched_perm_scores)),
        "accuracy_drop": diff,
        "accuracy_drop_ci95": [ci_lo, ci_hi],
        "accuracy_ratio": ratio,
        "accuracy_ratio_ci95": [r_lo, r_hi],
        "flip_count": flips,
        "option_permutation_flip_rate": float(flips / n),
        "text_option_flip_rate": float(flips_text / total_text) if total_text else None,
        "image_option_flip_rate": float(flips_img / total_img) if total_img else None,
        "position_prior_chi2": chi_square_position_prior(pred_counts, gt_counts),
    }


def compute_rotation_probe_metrics(
    orig_records: Sequence[Mapping[str, Any]],
    rot_records: Sequence[Mapping[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Compute direction-free 90-degree rotation flip rate and accuracy drop."""
    orig_by_id = {str(r["item_id"]): r for r in orig_records}
    matched_orig: list[float] = []
    matched_rot: list[float] = []
    matched_strata: list[str] = []
    flips = 0

    for rr in rot_records:
        orig_id = str(rr.get("orig_id") or str(rr["item_id"]).removesuffix("__rot90"))
        if orig_id not in orig_by_id:
            continue
        or_rec = orig_by_id[orig_id]
        matched_orig.append(1.0 if or_rec["correct"] else 0.0)
        matched_rot.append(1.0 if rr["correct"] else 0.0)
        matched_strata.append(str(rr["sub_task_type"]))
        if or_rec.get("predicted") != rr.get("predicted"):
            flips += 1

    n = len(matched_orig)
    if n == 0:
        raise ValueError("No matched original/rotated pairs to score")

    diff, ci_lo, ci_hi, ratio, r_lo, r_hi = paired_bootstrap_diff(
        matched_orig, matched_rot, matched_strata, n_resamples=n_resamples, seed=seed
    )
    return {
        "n_paired": n,
        "acc_orig": float(np.mean(matched_orig)),
        "acc_rot90": float(np.mean(matched_rot)),
        "accuracy_drop": diff,
        "accuracy_drop_ci95": [ci_lo, ci_hi],
        "accuracy_ratio": ratio,
        "accuracy_ratio_ci95": [r_lo, r_hi],
        "flip_count": flips,
        "rotation_flip_rate": float(flips / n),
    }


# ---------------------------------------------------------------------------
# Async runner & CLI
# ---------------------------------------------------------------------------


async def run_archsibench(
    *,
    base_url: str,
    model: str,
    data_dir: Path | str,
    out_dir: Path | str,
    manifest_path: Path | str | None = None,
    full: bool = False,
    per_subtask: int = DEFAULT_PER_SUBTASK,
    probe_per_subtask: int = 10,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
    max_tokens: int | None = None,
    max_long_side: int = DEFAULT_MAX_LONG_SIDE,
    concurrency: int = 8,
    enable_thinking: bool | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    extra_body: Mapping[str, Any] | None = None,
    sampling_config: Mapping[str, Any] | None = None,
    recipe: str | Path | None = None,
    run_probes: bool = False,
    run_id: str = "archsibench-v1",
    deployment_meta: dict[str, Any] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Execute ArchSIBench (plus optional anti-benchmaxing probes) against vLLM."""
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

    items, manifest = await materialize_archsibench(
        data_dir=data_dir,
        manifest_path=manifest_path,
        per_subtask=per_subtask,
        full=full,
        concurrency=max(4, min(concurrency, 8)),
    )

    writer = RunArtifactWriter(out_dir)
    deployment = {
        "model": model,
        "base_url": base_url,
        "max_long_side": max_long_side,
        "enable_thinking": eff_enable_thinking,
        "sampling": resolved_sampling,
        **(deployment_meta or {}),
    }
    measurement = {
        "benchmark": "archsibench",
        "hf_repo": HF_DATASET_REPO,
        "hf_revision": HF_REVISION,
        "manifest_mode": manifest["mode"],
        "manifest_sha256": manifest["manifest_sha256"],
        "n_items": len(items),
        "seeds": list(seeds),
        "temperature": resolved_sampling["temperature"],
        "top_p": resolved_sampling["top_p"],
        "top_k": resolved_sampling["top_k"],
        "presence_penalty": resolved_sampling["presence_penalty"],
        "repetition_penalty": resolved_sampling["repetition_penalty"],
        "max_tokens": resolved_sampling["max_tokens"],
        "enable_thinking": eff_enable_thinking,
        "chat_template_kwargs": resolved_sampling["chat_template_kwargs"],
        "extra_body": resolved_sampling["extra_body"],
        "run_probes": run_probes,
        "run_id": run_id,
    }
    writer.write_deployment(deployment)
    writer.write_measurement(measurement)

    completed = writer.load_completed_keys(
        lambda r: (str(r.get("track", "core")), str(r["item_id"]), int(r["repeat_idx"]))
    )

    work_sem = asyncio.Semaphore(max(1, concurrency))

    def _prepare_archsi_request(
        item: dict[str, Any],
    ) -> tuple[str, dict[str, Any], str]:
        img = assemble_archsibench_image(
            item,
            data_dir,
            max_long_side=max_long_side,
            rotate_90_k=int(item.get("rotate_90_k", 0)),
        )
        data_uri, img_meta = image_to_data_uri(img, output_format="PNG")
        prompt_text, _valid = build_archsibench_prompt(item)
        return data_uri, img_meta, prompt_text

    async def _eval_one(
        client: VLLMClient,
        item: dict[str, Any],
        track: str,
        repeat_idx: int,
        seed_val: int,
    ) -> dict[str, Any]:
        key = (track, str(item["id"]), repeat_idx)
        if key in completed:
            return completed[key]

        async with work_sem:
            data_uri, img_meta, prompt_text = await asyncio.to_thread(
                _prepare_archsi_request, item
            )
            messages = build_multimodal_messages(prompt_text, [data_uri])
            salt = make_cache_salt(run_id, f"archsibench:{track}", str(item["id"]), repeat_idx, seed_val)

            res = await client.chat_completion(
                messages,
                seed=seed_val,
                cache_salt=salt,
            )
        scored = score_archsibench_response(
            item,
            res.text,
            finish_reason=res.finish_reason,
            reasoning_content=res.reasoning_content,
            enable_thinking=eff_enable_thinking,
        )
        record: dict[str, Any] = {
            "track": track,
            "item_id": str(item["id"]),
            "orig_id": str(item.get("orig_id", item["id"])),
            "task_type": item.get("task_type"),
            "sub_task_type": item["sub_task_type"],
            "is_image_options": bool(item.get("is_image_options")),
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
            **scored,
        }
        if "new_to_orig_label" in item:
            record["new_to_orig_label"] = item["new_to_orig_label"]
            record["orig_to_new_label"] = item["orig_to_new_label"]
        if "rotate_90_k" in item:
            record["rotate_90_k"] = item["rotate_90_k"]

        await writer.append_item(record)
        if not res.is_transport_error:
            completed[key] = record
        return record

    async with VLLMClient(
        base_url=base_url,
        model=model,
        max_concurrency=concurrency,
        default_sampling=resolved_sampling,
        transport=transport,
    ) as client:
        core_tasks = [
            _eval_one(client, item, "core", r_idx, int(s))
            for r_idx, s in enumerate(seeds)
            for item in items
        ]
        core_records = await asyncio.gather(*core_tasks)
        assert_acceptable_transport_error_rate(core_records, benchmark="archsibench")

        probe_summary: dict[str, Any] = {}
        probe_records: list[dict[str, Any]] = []
        if run_probes:
            seed0 = int(seeds[0])
            core_r0 = [r for r in core_records if int(r["repeat_idx"]) == 0]

            perm_probes = generate_option_permutation_probes(
                items, per_subtask=probe_per_subtask, seed=MANIFEST_SEED
            )
            perm_records = await asyncio.gather(
                *[_eval_one(client, p, "probe_option_perm", 0, seed0) for p in perm_probes]
            )
            probe_records.extend(perm_records)
            assert_acceptable_transport_error_rate(perm_records, benchmark="archsibench:probe_option_perm")
            probe_summary["option_permutation"] = compute_option_permutation_metrics(
                core_r0, perm_records
            )

            rot_probes = generate_rotation_probes(
                items, max_per_subtask=probe_per_subtask, seed=MANIFEST_SEED
            )
            if rot_probes:
                rot_records = await asyncio.gather(
                    *[_eval_one(client, p, "probe_rot90", 0, seed0) for p in rot_probes]
                )
                probe_records.extend(rot_records)
                assert_acceptable_transport_error_rate(rot_records, benchmark="archsibench:probe_rot90")
                probe_summary["rotation_90"] = compute_rotation_probe_metrics(core_r0, rot_records)

    assert_acceptable_transport_error_rate(
        [*core_records, *probe_records], benchmark="archsibench"
    )
    summary = aggregate_archsibench_results(
        core_records,
        stratum_population_sizes=manifest["stratum_population_sizes"],
    )
    summary["manifest"] = {
        "mode": manifest["mode"],
        "manifest_sha256": manifest["manifest_sha256"],
        "hf_revision": HF_REVISION,
    }
    if probe_summary:
        summary["probes"] = probe_summary

    writer.write_summary(summary)
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run ArchSIBench Core 1 evaluation.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--full", action="store_true", help="Run all 3,000 items instead of Stratified-510.")
    ap.add_argument("--per-subtask", type=int, default=DEFAULT_PER_SUBTASK)
    ap.add_argument("--probe-per-subtask", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--max-long-side", type=int, default=DEFAULT_MAX_LONG_SIDE)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--run-probes", action="store_true")
    ap.add_argument("--materialize-only", action="store_true")
    add_sampling_cli_args(ap)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.materialize_only:
        items, manifest = asyncio.run(
            materialize_archsibench(
                data_dir=args.data_dir,
                manifest_path=args.manifest,
                per_subtask=args.per_subtask,
                full=args.full,
                concurrency=max(4, min(args.concurrency, 8)),
            )
        )
        print(
            json.dumps(
                {
                    "materialized_items": len(items),
                    "mode": manifest["mode"],
                    "manifest_sha256": manifest["manifest_sha256"],
                },
                indent=2,
            )
        )
        return

    if not args.model or args.out_dir is None:
        raise SystemExit("--model and --out-dir are required unless --materialize-only is set")

    resolved_sampling = resolve_sampling_from_cli_args(
        args, default_temperature=0.6, default_max_tokens=4096
    )
    try:
        summary = asyncio.run(
            run_archsibench(
                base_url=args.base_url,
                model=args.model,
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                manifest_path=args.manifest,
                full=args.full,
                per_subtask=args.per_subtask,
                probe_per_subtask=args.probe_per_subtask,
                seeds=args.seeds,
                sampling_config=resolved_sampling,
                max_long_side=args.max_long_side,
                concurrency=args.concurrency,
                run_probes=args.run_probes,
            )
        )
    except InfrastructureError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps({"macro_acc": summary["macro_acc"], "pop_weighted_acc": summary["pop_weighted_acc"]}, indent=2))


if __name__ == "__main__":
    main()
