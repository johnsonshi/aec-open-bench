"""Convert publication-grade SVGs into crisp 2x Retina PNGs via headless Google Chrome.

Pure Python stdlib. Writes temporary HTML wrappers strictly inside the target output
directory (never /tmp) and cleans them up deterministically.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

DEFAULT_CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
)


def find_chrome_binary(explicit: str | None = None) -> str:
    """Locate a headless-capable Chrome or Chromium binary."""
    if explicit:
        p = Path(explicit)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        found = shutil.which(explicit)
        if found:
            return found
        raise FileNotFoundError(f"Specified Chrome binary not found or not executable: {explicit}")

    env_bin = os.environ.get("CHROME_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin

    for cand in DEFAULT_CHROME_CANDIDATES:
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand

    for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(name)
        if found:
            return found

    raise FileNotFoundError(
        "Google Chrome / Chromium not found. Set CHROME_BIN or install Google Chrome."
    )


def parse_svg_dimensions(svg_path: Path) -> tuple[int, int]:
    """Extract logical (width, height) pixels from SVG viewBox or width/height attributes."""
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    vb = root.attrib.get("viewBox")
    if vb:
        parts = [float(p) for p in vb.replace(",", " ").split() if p]
        if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
            return int(math.ceil(parts[2])), int(math.ceil(parts[3]))

    def _parse_len(raw: str | None, fallback: int) -> int:
        if not raw:
            return fallback
        cleaned = raw.strip().rstrip("px").strip()
        try:
            return int(math.ceil(float(cleaned)))
        except ValueError:
            return fallback

    return _parse_len(root.attrib.get("width"), 1200), _parse_len(root.attrib.get("height"), 675)


def read_png_dimensions(png_path: Path) -> tuple[int, int]:
    """Validate PNG magic bytes & IHDR header and return (pixel_width, pixel_height)."""
    data = png_path.read_bytes()
    if len(data) < 24 or data[:8] != PNG_MAGIC:
        raise ValueError(f"Invalid PNG magic bytes in {png_path}")
    if data[12:16] != b"IHDR":
        raise ValueError(f"Missing IHDR chunk in {png_path}")
    width, height = struct.unpack(">II", data[16:24])
    if width <= 0 or height <= 0:
        raise ValueError(f"Non-positive PNG dimensions ({width}x{height}) in {png_path}")
    return width, height


def render_svg_to_png(
    svg_path: Path,
    png_path: Path,
    scale: int = 2,
    chrome_bin: str | None = None,
    timeout_s: float = 45.0,
) -> tuple[int, int]:
    """Render a single SVG file to a crisp Retina PNG using headless Chrome.

    Returns the verified (pixel_width, pixel_height) of the rendered PNG.
    """
    chrome = find_chrome_binary(chrome_bin)
    width, height = parse_svg_dimensions(svg_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    svg_markup = svg_path.read_text(encoding="utf-8")
    # Strip optional XML declaration so inline HTML5 parses cleanly
    if svg_markup.lstrip().startswith("<?xml"):
        idx = svg_markup.find("?>")
        if idx != -1:
            svg_markup = svg_markup[idx + 2 :].lstrip()

    html_doc = (
        "<!DOCTYPE html>\n"
        "<html><head><meta charset=\"utf-8\"><style>"
        "html,body{margin:0;padding:0;background:transparent;overflow:hidden;"
        f"width:{width}px;height:{height}px;}}"
        f"svg{{display:block;width:{width}px;height:{height}px;}}"
        "</style></head><body>"
        f"{svg_markup}"
        "</body></html>\n"
    )

    # Scratch wrapper inside output directory (never /tmp)
    wrapper_html = png_path.parent / f".render_{svg_path.stem}_{os.getpid()}.html"
    tmp_png = png_path.parent / f".render_{svg_path.stem}_{os.getpid()}.png"
    try:
        wrapper_html.write_text(html_doc, encoding="utf-8")
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--default-background-color=00000000",
            f"--force-device-scale-factor={scale}",
            f"--window-size={width},{height}",
            f"--screenshot={tmp_png.resolve()}",
            wrapper_html.resolve().as_uri(),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not tmp_png.is_file():
            raise RuntimeError(
                f"Headless Chrome failed for {svg_path.name} (rc={proc.returncode}): "
                f"{proc.stderr.strip()[:500]}"
            )
        px_w, px_h = read_png_dimensions(tmp_png)
        os.replace(tmp_png, png_path)
        return px_w, px_h
    finally:
        for leftover in (wrapper_html, tmp_png):
            try:
                if leftover.exists():
                    leftover.unlink()
            except OSError:
                pass


def render_directory(
    in_dir: Path,
    out_dir: Path | None = None,
    scale: int = 2,
    chrome_bin: str | None = None,
    filenames: list[str] | None = None,
) -> dict[str, tuple[Path, int, int]]:
    """Render every .svg in `in_dir` (or specified `filenames`) to Retina PNGs."""
    target_dir = out_dir or in_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    svg_files = (
        [in_dir / f for f in filenames]
        if filenames
        else sorted(p for p in in_dir.glob("*.svg") if p.is_file())
    )
    results: dict[str, tuple[Path, int, int]] = {}
    for svg_fp in svg_files:
        png_fp = target_dir / f"{svg_fp.stem}.png"
        px_w, px_h = render_svg_to_png(
            svg_fp,
            png_fp,
            scale=scale,
            chrome_bin=chrome_bin,
        )
        results[svg_fp.name] = (png_fp, px_w, px_h)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render report SVGs to 2x Retina PNGs via headless Chrome.")
    parser.add_argument("--in-dir", type=Path, default=Path("report/charts"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--chrome-bin", type=str, default=None)
    parser.add_argument("--files", nargs="*", default=None)
    args = parser.parse_args(argv)

    rendered = render_directory(
        in_dir=args.in_dir,
        out_dir=args.out_dir,
        scale=args.scale,
        chrome_bin=args.chrome_bin,
        filenames=args.files,
    )
    for name, (png_path, w, h) in rendered.items():
        print(f"Rendered {name} -> {png_path.name} ({w}x{h}px)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
