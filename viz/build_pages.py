"""Zero-dependency GitHub Pages static site builder for aec-open-bench.

Publishes `report/ARTICLE.md` as the site homepage (`_site/index.html`), while
serving the interactive dashboard (`report/index.html`) at `_site/explorer.html`,
the in-depth technical report (`report/TECHNICAL_REPORT.md`) at
`_site/technical-report.html`, and the normative methodology (`METHODOLOGY.md`)
at `_site/methodology.html`.

Pure Python 3 stdlib (zero external pip installs required in GitHub Actions).

Usage:
    python3 -m viz.build_pages --out-dir _site
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
GITHUB_REPO_URL = "https://github.com/johnsonshi/aec-open-bench"
PAGES_BASE_URL = "https://johnsonshi.com/aec-open-bench/"


# ---------------------------------------------------------------------------
# Lightweight Math & Markdown -> HTML Renderer (Zero External Dependencies)
# ---------------------------------------------------------------------------

_LATEX_SYMBOLS: list[tuple[str, str]] = [
    (r"\\times", "×"),
    (r"\\pm", "±"),
    (r"\\le\b", "≤"),
    (r"\\ge\b", "≥"),
    (r"\\approx", "≈"),
    (r"\\neq", "≠"),
    (r"\\in\b", "∈"),
    (r"\\rho\b", "ρ"),
    (r"\\Delta\b", "Δ"),
    (r"\\sigma\b", "σ"),
    (r"\\mu\b", "μ"),
    (r"\\cdot", "·"),
    (r"\\ldots", "…"),
    (r"\\to\b", "→"),
    (r"\\rightarrow", "→"),
    (r"\\$", "$"),
]


def _render_tex_fragment(tex: str) -> str:
    """Convert simple LaTeX expressions in our benchmark docs into clean HTML."""
    s = tex.strip()
    # Handle \frac{num}{den} cleanly as (num) / (den)
    for _ in range(4):
        m = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
        if not m:
            break
        s = s[: m.start()] + f"({m.group(1)}) / ({m.group(2)})" + s[m.end() :]
    # Unwrap \text{...} and \mathrm{...}
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]+)\}", r"\1", s)
    # Replace common Greek/math symbols
    for pat, repl in _LATEX_SYMBOLS:
        s = re.sub(pat, repl, s)
    # Clean spacing commands
    s = re.sub(r"\\[,;! ]", " ", s)
    s = html.escape(s)
    # Render _{...} and ^{...} subscripts / superscripts
    s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9]+)", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9]+)", r"<sup>\1</sup>", s)
    return s


def _slugify(text: str) -> str:
    plain = re.sub(r"`([^`]+)`", r"\1", text)
    plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plain)
    plain = re.sub(r"[^a-zA-Z0-9\s-]", "", plain).strip().lower()
    return re.sub(r"[\s-]+", "-", plain) or "section"


def _rewrite_href(href: str, *, source_page: str) -> str:
    """Rewrite repository-relative Markdown links to GitHub Pages routes."""
    href = href.strip()
    if href.startswith(("http://", "https://", "mailto:", "#")):
        return href

    path_part, sep, frag = href.partition("#")
    suffix = f"#{frag}" if sep else ""
    if path_part.startswith("./"):
        norm = path_part[2:]
    else:
        norm = path_part

    # Normalize links originating from report/ vs repo root
    if norm in ("index.html", "report/index.html"):
        return f"explorer.html{suffix}"
    if norm in ("TECHNICAL_REPORT.md", "report/TECHNICAL_REPORT.md"):
        return f"technical-report.html{suffix}"
    if norm in ("ARTICLE.md", "report/ARTICLE.md"):
        return f"./{suffix}" if suffix else "./"
    if norm in ("../METHODOLOGY.md", "METHODOLOGY.md"):
        return f"methodology.html{suffix}"
    if norm.startswith("../"):
        repo_rel = norm[3:]
        if repo_rel.endswith("/"):
            return f"{GITHUB_REPO_URL}/tree/main/{repo_rel.rstrip('/')}{suffix}"
        return f"{GITHUB_REPO_URL}/blob/main/{repo_rel}{suffix}"
    if source_page == "methodology" and norm.endswith((".py", ".yaml", ".json", ".md", "/")):
        if norm.endswith("/"):
            return f"{GITHUB_REPO_URL}/tree/main/{norm.rstrip('/')}{suffix}"
        return f"{GITHUB_REPO_URL}/blob/main/{norm}{suffix}"
    return href


def _render_inline(text: str, *, source_page: str) -> str:
    """Render inline Markdown (code, math, images, links, bold, italic) safely."""
    tokens: list[str] = []

    def stash(fragment: str) -> str:
        idx = len(tokens)
        tokens.append(fragment)
        return f"\x00TOK{idx}\x00"

    # 1. Inline code spans (`...`)
    def repl_code(m: re.Match[str]) -> str:
        return stash(f"<code>{html.escape(m.group(1))}</code>")

    s = re.sub(r"`([^`]+)`", repl_code, text)

    # 2. Inline images (![alt](src))
    def repl_img(m: re.Match[str]) -> str:
        alt = html.escape(m.group(1), quote=True)
        src = html.escape(m.group(2).strip(), quote=True)
        return stash(f'<img src="{src}" alt="{alt}" loading="lazy"/>')

    s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", repl_img, s)

    # 3. Links ([label](href)) — format bold/italic in label while preserving outer stashed tokens
    def repl_link(m: re.Match[str]) -> str:
        lbl = html.escape(m.group(1))
        lbl = re.sub(r"\*\*\*([^*]+)\*\*\*", r"<strong><em>\1</em></strong>", lbl)
        lbl = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", lbl)
        lbl = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", lbl)
        target = _rewrite_href(m.group(2), source_page=source_page)
        extra = ' target="_blank" rel="noopener"' if target.startswith("https://") else ""
        return stash(f'<a href="{html.escape(target, quote=True)}"{extra}>{lbl}</a>')

    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, s)

    # 4. Inline math ($...$) — avoid matching currency like "$2.21 and $0.82"
    def repl_math(m: re.Match[str]) -> str:
        inner = m.group(1)
        if re.match(r"^\d", inner) or " " in inner and "\\" not in inner and "=" not in inner and "_" not in inner:
            return m.group(0)
        return stash(f'<span class="math-inline">{_render_tex_fragment(inner)}</span>')

    s = re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)", repl_math, s)

    # 5. Escape raw HTML in remaining text
    s = html.escape(s)

    # 6. Bold + italic, bold, italic
    s = re.sub(r"\*\*\*([^*]+)\*\*\*", r"<strong><em>\1</em></strong>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", s)

    # 7. Restore stashed HTML tokens (iteratively in case links wrapped code)
    for _ in range(4):
        if "\x00TOK" not in s:
            break
        s = re.sub(r"\x00TOK(\d+)\x00", lambda m: tokens[int(m.group(1))], s)
    return s


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_table_sep(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped:
        return False
    cells = _split_table_row(stripped)
    return bool(cells) and all(re.match(r"^:?-{2,}:?$", c) for c in cells)


def _table_alignments(sep_line: str) -> list[str]:
    aligns: list[str] = []
    for c in _split_table_row(sep_line):
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def markdown_to_html(md_text: str, *, source_page: str) -> tuple[str, str, list[tuple[int, str, str]]]:
    """Convert Markdown text into clean editorial HTML.

    Returns (page_title, body_html, toc_headings).
    """
    lines = md_text.splitlines()
    n = len(lines)
    i = 0
    out: list[str] = []
    toc: list[tuple[int, str, str]] = []
    used_slugs: dict[str, int] = {}
    page_title = "AEC Open Bench"

    def unique_slug(raw: str) -> str:
        base = _slugify(raw)
        count = used_slugs.get(base, 0)
        used_slugs[base] = count + 1
        return base if count == 0 else f"{base}-{count}"

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^-{3,}$", stripped) or re.match(r"^\*{3,}$", stripped):
            out.append("<hr/>")
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # consume closing fence
            lang_cls = f' class="language-{html.escape(lang, quote=True)}"' if lang else ""
            out.append(f"<pre><code{lang_cls}>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Display math block ($$...$$)
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                tex = stripped[2:-2].strip()
                i += 1
            else:
                math_lines = [stripped[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                if i < n:
                    math_lines.append(lines[i].strip()[:-2])
                    i += 1
                tex = "\n".join(math_lines).strip()
            out.append(f'<div class="math-block">{_render_tex_fragment(tex)}</div>')
            continue

        # Headings (# .. ####)
        hm = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if hm:
            level = len(hm.group(1))
            raw_h = hm.group(2).strip()
            slug = unique_slug(raw_h)
            rendered = _render_inline(raw_h, source_page=source_page)
            plain_heading = html.unescape(re.sub(r"<[^>]+>", "", rendered))
            if level == 1 and page_title == "AEC Open Bench":
                page_title = plain_heading
            if level in (2, 3):
                toc.append((level, slug, plain_heading))
            out.append(f'<h{level} id="{slug}">{rendered}</h{level}>')
            i += 1
            continue

        # Standalone figure image line: ![alt](src)
        im_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if im_m:
            alt_raw = im_m.group(1).strip()
            src_raw = im_m.group(2).strip()
            alt_esc = html.escape(alt_raw, quote=True)
            src_esc = html.escape(src_raw, quote=True)
            cap = f"<figcaption>{html.escape(alt_raw)}</figcaption>" if alt_raw else ""
            out.append(
                f'<figure class="chart-figure">'
                f'<img src="{src_esc}" alt="{alt_esc}" loading="lazy" data-zoomable="1"/>'
                f"{cap}</figure>"
            )
            i += 1
            continue

        # Pipe Table
        if "|" in stripped and i + 1 < n and _is_table_sep(lines[i + 1]):
            headers = _split_table_row(lines[i])
            aligns = _table_alignments(lines[i + 1])
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                rows.append(_split_table_row(lines[i]))
                i += 1
            ths = "".join(
                f'<th style="text-align:{aligns[c] if c < len(aligns) else "left"}">'
                f"{_render_inline(h, source_page=source_page)}</th>"
                for c, h in enumerate(headers)
            )
            trs: list[str] = []
            for row in rows:
                tds = "".join(
                    f'<td style="text-align:{aligns[c] if c < len(aligns) else "left"}">'
                    f"{_render_inline(cell, source_page=source_page)}</td>"
                    for c, cell in enumerate(row)
                )
                trs.append(f"<tr>{tds}</tr>")
            out.append(
                '<div class="table-wrap"><table>'
                f"<thead><tr>{ths}</tr></thead>"
                f'<tbody>{"".join(trs)}</tbody>'
                "</table></div>"
            )
            continue

        # Blockquote
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f"<blockquote><p>{_render_inline(' '.join(q_lines), source_page=source_page)}</p></blockquote>")
            continue

        # Unordered or ordered list (with support for 1-level indented sublists)
        ul_m = re.match(r"^(\s*)[-*]\s+(.+)$", line)
        ol_m = re.match(r"^(\s*)\d+\.\s+(.+)$", line)
        if ul_m or ol_m:
            list_tag = "ul" if ul_m else "ol"
            items_html: list[str] = []
            while i < n:
                cur = lines[i]
                if not cur.strip():
                    break
                cur_ul = re.match(r"^(\s*)[-*]\s+(.+)$", cur)
                cur_ol = re.match(r"^(\s*)\d+\.\s+(.+)$", cur)
                if cur_ul and len(cur_ul.group(1)) == 0 and list_tag == "ul":
                    items_html.append(f"<li>{_render_inline(cur_ul.group(2), source_page=source_page)}")
                    i += 1
                    # Collect any indented sub-bullets
                    sub_items: list[str] = []
                    while i < n:
                        sub_ul = re.match(r"^(\s+)[-*]\s+(.+)$", lines[i])
                        if not sub_ul:
                            break
                        sub_items.append(f"<li>{_render_inline(sub_ul.group(2), source_page=source_page)}</li>")
                        i += 1
                    if sub_items:
                        items_html[-1] += f"<ul>{''.join(sub_items)}</ul>"
                    items_html[-1] += "</li>"
                elif cur_ol and len(cur_ol.group(1)) == 0 and list_tag == "ol":
                    items_html.append(f"<li>{_render_inline(cur_ol.group(2), source_page=source_page)}")
                    i += 1
                    sub_items = []
                    while i < n:
                        sub_ul = re.match(r"^(\s+)[-*]\s+(.+)$", lines[i])
                        if not sub_ul:
                            break
                        sub_items.append(f"<li>{_render_inline(sub_ul.group(2), source_page=source_page)}</li>")
                        i += 1
                    if sub_items:
                        items_html[-1] += f"<ul>{''.join(sub_items)}</ul>"
                    items_html[-1] += "</li>"
                else:
                    break
            out.append(f"<{list_tag}>{''.join(items_html)}</{list_tag}>")
            continue

        # Standard paragraph (preserve trailing two-space Markdown hard line breaks)
        para_raw_lines: list[str] = [line]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if (
                not nxt_s
                or nxt_s.startswith(("#", "```", "$$", ">", "---", "***"))
                or re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", nxt_s)
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or ("|" in nxt_s and i + 1 < n and _is_table_sep(lines[i + 1]))
            ):
                break
            para_raw_lines.append(nxt)
            i += 1
        rendered_parts: list[str] = []
        for idx_l, raw_l in enumerate(para_raw_lines):
            hard_br = raw_l.endswith("  ") and idx_l < len(para_raw_lines) - 1
            rendered_parts.append(_render_inline(raw_l.strip(), source_page=source_page))
            if hard_br:
                rendered_parts.append("<br/>")
            elif idx_l < len(para_raw_lines) - 1:
                rendered_parts.append(" ")
        out.append(f"<p>{''.join(rendered_parts)}</p>")

    return page_title, "\n".join(out), toc


# ---------------------------------------------------------------------------
# Editorial HTML Shell & Top Navigation Bar
# ---------------------------------------------------------------------------

def _nav_bar_html(*, active: str, prefix: str = "") -> str:
    links = [
        ("article", f"{prefix}./", "Article"),
        ("explorer", f"{prefix}explorer.html", "Interactive Explorer"),
        ("technical", f"{prefix}technical-report.html", "Technical Report"),
        ("methodology", f"{prefix}methodology.html", "Methodology"),
    ]
    items = []
    for key, href, label in links:
        cls = "site-nav-link active" if key == active else "site-nav-link"
        items.append(f'<a class="{cls}" href="{href}">{label}</a>')
    items.append(
        f'<a class="site-nav-link site-nav-ext" href="{GITHUB_REPO_URL}" target="_blank" rel="noopener">GitHub ↗</a>'
    )
    return (
        '<header class="site-nav" role="banner">'
        '<div class="site-nav-inner">'
        f'<a class="site-brand" href="{prefix}./">AEC Open Bench</a>'
        f'<nav class="site-nav-links" aria-label="Primary">{"".join(items)}</nav>'
        "</div></header>"
    )


_SHARED_NAV_CSS = """
.site-nav {
  position: sticky; top: 0; z-index: 900;
  background: rgba(255, 255, 255, 0.94);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  border-bottom: 1px solid #E5E7EB;
  font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
}
.site-nav-inner {
  max-width: 1120px; margin: 0 auto; padding: 12px 24px;
  display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
}
.site-brand {
  font-family: Georgia, 'Iowan Old Style', 'Times New Roman', Times, serif;
  font-size: 18px; font-weight: 400; color: #111827; text-decoration: none; letter-spacing: -0.01em;
}
.site-nav-links { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.site-nav-link {
  font-size: 13.5px; font-weight: 500; color: #4B5563; text-decoration: none;
  padding: 6px 12px; border-radius: 7px; transition: background 0.15s ease, color 0.15s ease;
}
.site-nav-link:hover { background: #F3F4F6; color: #111827; }
.site-nav-link.active { background: #111827; color: #FFFFFF; }
.site-nav-ext { color: #1D4ED8; }
@media (max-width: 640px) {
  .site-nav-inner { padding: 10px 14px; }
  .site-nav-link { font-size: 12.5px; padding: 5px 9px; }
}
"""


def _og_meta_tags(
    *,
    title: str,
    description: str,
    canonical_url: str,
    og_type: str = "article",
) -> str:
    og_img = f"{PAGES_BASE_URL}og-preview.png"
    og_alt = "AEC Open Bench: 21 open-weight multimodal AI models benchmarked on architecture, engineering, and construction tasks"
    t_esc = html.escape(title, quote=True)
    d_esc = html.escape(description, quote=True)
    u_esc = html.escape(canonical_url, quote=True)
    i_esc = html.escape(og_img, quote=True)
    a_esc = html.escape(og_alt, quote=True)
    return "\n".join(
        [
            f'<link rel="canonical" href="{u_esc}"/>',
            f'<meta property="og:site_name" content="AEC Open Bench"/>',
            f'<meta property="og:type" content="{html.escape(og_type, quote=True)}"/>',
            f'<meta property="og:url" content="{u_esc}"/>',
            f'<meta property="og:title" content="{t_esc}"/>',
            f'<meta property="og:description" content="{d_esc}"/>',
            f'<meta property="og:image" content="{i_esc}"/>',
            f'<meta property="og:image:secure_url" content="{i_esc}"/>',
            f'<meta property="og:image:type" content="image/png"/>',
            f'<meta property="og:image:width" content="1200"/>',
            f'<meta property="og:image:height" content="630"/>',
            f'<meta property="og:image:alt" content="{a_esc}"/>',
            f'<meta name="twitter:card" content="summary_large_image"/>',
            f'<meta name="twitter:title" content="{t_esc}"/>',
            f'<meta name="twitter:description" content="{d_esc}"/>',
            f'<meta name="twitter:image" content="{i_esc}"/>',
        ]
    )


def _render_editorial_page(
    *,
    title: str,
    description: str,
    canonical_url: str,
    body_html: str,
    active_nav: str,
    wide_mode: bool = False,
    toc: Sequence[tuple[int, str, str]] = (),
    prefix: str = "",
) -> str:
    max_col = "880px" if wide_mode else "820px"
    fig_col = "1040px"
    social_meta = _og_meta_tags(
        title=f"{title} · AEC Open Bench",
        description=description,
        canonical_url=canonical_url,
        og_type="article",
    )

    h2_items = [(slug, txt) for lvl, slug, txt in toc if lvl == 2]
    has_toc = wide_mode and len(h2_items) >= 3
    toc_sidebar_html = ""
    if has_toc:
        toc_links = "".join(
            f'<li><a class="toc-link" href="#{slug}">{html.escape(txt)}</a></li>'
            for slug, txt in h2_items
        )
        toc_sidebar_html = (
            '<aside class="doc-toc" aria-label="On this page">'
            '<div class="doc-toc-inner">'
            '<div class="doc-toc-title">On this page</div>'
            f'<ul class="doc-toc-list">{toc_links}</ul>'
            "</div></aside>"
        )

    main_block = (
        f'<div class="doc-shell">{toc_sidebar_html}<main class="editorial doc-main">{body_html}</main></div>'
        if has_toc
        else f'<main class="editorial">{body_html}</main>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)} · AEC Open Bench</title>
<meta name="description" content="{html.escape(description, quote=True)}"/>
{social_meta}
<style>
*, *::before, *::after {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; scroll-padding-top: 76px; }}
body {{
  margin: 0; background: #FFFFFF; color: #1F2937;
  font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
  font-size: 17px; line-height: 1.72; -webkit-font-smoothing: antialiased;
}}
{_SHARED_NAV_CSS}
.doc-shell {{
  max-width: 1220px; margin: 0 auto; padding: 40px 24px 88px;
  display: grid; grid-template-columns: 260px minmax(0, 1fr); gap: 48px; align-items: start;
}}
.doc-toc {{
  position: sticky; top: 76px; max-height: calc(100vh - 96px); overflow-y: auto;
  padding-right: 12px;
}}
.doc-toc-title {{
  font-size: 11.5px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
  color: #6B7280; margin: 0 0 12px; padding-left: 12px;
}}
.doc-toc-list {{
  list-style: none; margin: 0; padding: 0; border-left: 1px solid #E5E7EB;
  display: flex; flex-direction: column; gap: 2px;
}}
.doc-toc-list li {{ margin: 0; }}
.toc-link {{
  display: block; padding: 6px 10px 6px 12px; margin-left: -1px;
  border-left: 2px solid transparent;
  font-size: 13.2px; line-height: 1.4; font-weight: 500;
  color: #4B5563; text-decoration: none;
  transition: color 0.15s ease, border-color 0.15s ease, background 0.15s ease;
}}
.toc-link:hover {{ color: #111827; border-left-color: #9CA3AF; background: #F9FAFB; border-radius: 0 6px 6px 0; }}
.toc-link.active {{ color: #111827; font-weight: 650; border-left-color: #111827; background: #F9FAFB; border-radius: 0 6px 6px 0; }}
main.editorial {{
  max-width: {max_col}; margin: 0 auto; padding: 44px 24px 88px;
}}
main.editorial.doc-main {{
  max-width: {max_col}; width: 100%; margin: 0; padding: 0; min-width: 0;
}}
main.editorial h1 {{
  font-family: Georgia, 'Iowan Old Style', 'Times New Roman', Times, serif;
  font-size: clamp(2rem, 4vw, 2.75rem); font-weight: 400; line-height: 1.18;
  letter-spacing: -0.02em; color: #111827; margin: 0 0 22px;
}}
main.editorial h2 {{
  font-family: Georgia, 'Iowan Old Style', 'Times New Roman', Times, serif;
  font-size: clamp(1.45rem, 2.5vw, 1.8rem); font-weight: 400; line-height: 1.28;
  color: #111827; margin: 44px 0 14px; padding-top: 8px;
}}
main.editorial h3 {{
  font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  font-size: 1.12rem; font-weight: 700; color: #111827; margin: 28px 0 10px;
}}
main.editorial h4 {{
  font-size: 1rem; font-weight: 700; color: #374151; margin: 20px 0 8px;
}}
main.editorial p {{ margin: 0 0 18px; color: #1F2937; }}
main.editorial a {{ color: #1D4ED8; text-decoration: underline; text-decoration-color: rgba(29, 78, 216, 0.35); text-underline-offset: 3px; }}
main.editorial a:hover {{ text-decoration-color: #1D4ED8; }}
main.editorial ul, main.editorial ol {{ margin: 0 0 20px; padding-left: 24px; }}
main.editorial li {{ margin: 0 0 9px; }}
main.editorial li > ul {{ margin-top: 8px; margin-bottom: 4px; }}
main.editorial strong {{ color: #111827; font-weight: 650; }}
main.editorial hr {{ border: none; border-top: 1px solid #E5E7EB; margin: 36px 0; }}
main.editorial code {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 0.87em; background: #F3F4F6; color: #111827; padding: 2px 6px; border-radius: 5px;
}}
main.editorial pre {{
  background: #0F172A; color: #F8FAFC; padding: 16px 20px; border-radius: 10px;
  overflow-x: auto; font-size: 13.5px; line-height: 1.55; margin: 20px 0;
}}
main.editorial pre code {{ background: transparent; color: inherit; padding: 0; font-size: inherit; }}
main.editorial blockquote {{
  border-left: 3px solid #D1D5DB; margin: 20px 0; padding: 4px 18px; color: #4B5563;
}}
.math-block {{
  background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px;
  padding: 14px 18px; margin: 20px 0; text-align: center;
  font-family: Georgia, 'Times New Roman', serif; font-size: 1.05rem; color: #111827;
  overflow-x: auto;
}}
.math-inline {{ font-family: Georgia, 'Times New Roman', serif; font-style: italic; }}
figure.chart-figure {{
  margin: 30px calc(50% - min(49vw, {fig_col} / 2));
  max-width: min(98vw, {fig_col});
  padding: 12px; background: #FFFFFF; border: 1px solid #F1F5F9; border-radius: 12px;
  box-shadow: 0 2px 14px rgba(15, 23, 42, 0.04); text-align: center;
}}
main.doc-main figure.chart-figure {{
  margin: 28px 0; max-width: 100%;
}}
figure.chart-figure img {{
  display: block; width: 100%; height: auto; border-radius: 6px; cursor: zoom-in;
}}
figure.chart-figure figcaption {{
  margin-top: 10px; font-size: 13px; color: #6B7280; line-height: 1.45;
}}
.table-wrap {{
  width: 100%; overflow-x: auto; margin: 24px 0;
  border: 1px solid #E5E7EB; border-radius: 10px;
}}
table {{
  width: 100%; border-collapse: collapse; font-size: 14px; line-height: 1.48;
}}
thead th {{
  background: #F9FAFB; color: #111827; font-weight: 600; padding: 11px 13px;
  border-bottom: 1px solid #E5E7EB; white-space: nowrap;
}}
tbody td {{
  padding: 10px 13px; border-bottom: 1px solid #F3F4F6; color: #1F2937; vertical-align: top;
}}
tbody tr:last-child td {{ border-bottom: none; }}
tbody tr:hover {{ background: #FAFAFA; }}
footer.site-footer {{
  border-top: 1px solid #E5E7EB; margin-top: 64px; padding: 28px 24px 44px;
  text-align: center; font-size: 13.5px; color: #6B7280;
}}
footer.site-footer a {{ color: #374151; text-decoration: none; margin: 0 8px; }}
footer.site-footer a:hover {{ text-decoration: underline; }}
/* Lightbox zoom overlay */
#lightbox {{
  position: fixed; inset: 0; background: rgba(15, 23, 42, 0.88);
  display: none; align-items: center; justify-content: center;
  z-index: 2000; padding: 24px; cursor: zoom-out;
}}
#lightbox.open {{ display: flex; }}
#lightbox img {{
  max-width: 96vw; max-height: 92vh; background: #FFFFFF; border-radius: 10px;
  box-shadow: 0 18px 48px rgba(0, 0, 0, 0.45);
}}
@media (max-width: 1080px) {{
  .doc-shell {{
    grid-template-columns: 1fr; gap: 28px; padding: 28px 20px 64px;
  }}
  .doc-toc {{
    position: static; max-height: none; overflow: visible; padding: 16px 18px;
    background: #F9FAFB; border: 1px solid #E5E7EB; border-radius: 10px;
  }}
  .doc-toc-title {{ padding-left: 0; margin-bottom: 8px; }}
  main.editorial.doc-main {{ max-width: 100%; }}
}}
@media (max-width: 720px) {{
  body {{ font-size: 16px; }}
  main.editorial {{ padding: 28px 16px 64px; }}
  .doc-shell {{ padding: 20px 16px 56px; }}
  figure.chart-figure {{ margin: 22px -6px; padding: 8px; }}
  main.doc-main figure.chart-figure {{ margin: 22px 0; }}
}}
</style>
</head>
<body>
{_nav_bar_html(active=active_nav, prefix=prefix)}
{main_block}
<footer class="site-footer">
  AEC Open Bench (2026) by Johnson Shi
</footer>
<div id="lightbox" role="dialog" aria-label="Enlarged chart preview"><img src="" alt=""/></div>
<script>
(function() {{
  const lb = document.getElementById("lightbox");
  const lbImg = lb.querySelector("img");
  document.querySelectorAll('img[data-zoomable="1"]').forEach(img => {{
    img.addEventListener("click", () => {{
      lbImg.src = img.src;
      lbImg.alt = img.alt;
      lb.classList.add("open");
    }});
  }});
  lb.addEventListener("click", () => lb.classList.remove("open"));
  document.addEventListener("keydown", e => {{ if (e.key === "Escape") lb.classList.remove("open"); }});

  // Highlight active section in vertical TOC on scroll
  const tocLinks = Array.from(document.querySelectorAll(".toc-link"));
  if (tocLinks.length) {{
    const sections = tocLinks
      .map(a => document.getElementById(a.getAttribute("href").slice(1)))
      .filter(Boolean);
    const updateActive = () => {{
      let current = sections[0];
      const y = window.scrollY + 110;
      for (const sec of sections) {{
        if (sec.offsetTop <= y) current = sec;
      }}
      tocLinks.forEach(a => a.classList.toggle("active", current && a.getAttribute("href") === "#" + current.id));
    }};
    window.addEventListener("scroll", updateActive, {{ passive: true }});
    updateActive();
  }}
}})();
</script>
</body>
</html>
"""


def _wrap_explorer_html(raw_html: str, *, prefix: str = "", canonical_url: str = "") -> str:
    """Inject Open Graph metadata + matching site navigation bar into report/index.html."""
    og_tags = _og_meta_tags(
        title="AEC Open Bench · Interactive Explorer",
        description="Interactive leaderboard, Pareto frontier explorer, and self-hosted cost calculator for 21 open-weight multimodal AI models on AEC tasks.",
        canonical_url=canonical_url or f"{PAGES_BASE_URL}explorer.html",
        og_type="website",
    )
    nav_style = f"<style>{_SHARED_NAV_CSS}</style>\n"
    nav_html = _nav_bar_html(active="explorer", prefix=prefix) + "\n"
    out = raw_html.replace("</title>", f"</title>\n{og_tags}", 1)
    out = out.replace("</head>", f"{nav_style}</head>", 1)
    out = out.replace("<body>", f"<body>\n{nav_html}", 1)
    return out


def build_pages_site(
    *,
    repo_root: Path = REPO_ROOT,
    out_dir: Path,
) -> dict[str, Path]:
    """Build complete GitHub Pages artifact directory `_site/`."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Disable Jekyll processing so static assets & filenames are served verbatim
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    # 2. Copy chart directories and social preview image
    article_charts_src = repo_root / "report" / "article_charts"
    if article_charts_src.is_dir():
        shutil.copytree(article_charts_src, out_dir / "article_charts")
    tech_charts_src = repo_root / "report" / "charts"
    if tech_charts_src.is_dir():
        shutil.copytree(tech_charts_src, out_dir / "charts")
    og_src = repo_root / "report" / "og-preview.png"
    if og_src.is_file():
        shutil.copy2(og_src, out_dir / "og-preview.png")

    written: dict[str, Path] = {}

    # 3. Homepage (`index.html`) = report/ARTICLE.md
    article_md = (repo_root / "report" / "ARTICLE.md").read_text(encoding="utf-8")
    art_title, art_body, art_toc = markdown_to_html(article_md, source_page="article")
    art_html = _render_editorial_page(
        title=art_title,
        description="21 open-weight multimodal AI models benchmarked on architecture, engineering, and construction tasks across 13 labs.",
        canonical_url=PAGES_BASE_URL,
        body_html=art_body,
        active_nav="article",
        wide_mode=False,
        toc=art_toc,
    )
    index_path = out_dir / "index.html"
    index_path.write_text(art_html, encoding="utf-8")
    written["index.html"] = index_path

    # 4. Interactive Explorer (`explorer.html` + fallback mirror at `report/index.html`)
    explorer_src = repo_root / "report" / "index.html"
    if explorer_src.is_file():
        raw_explorer = explorer_src.read_text(encoding="utf-8")
        explorer_path = out_dir / "explorer.html"
        explorer_path.write_text(
            _wrap_explorer_html(raw_explorer, prefix="", canonical_url=f"{PAGES_BASE_URL}explorer.html"),
            encoding="utf-8",
        )
        written["explorer.html"] = explorer_path

        # Mirror at report/index.html so direct repo-style paths also resolve cleanly on Pages
        report_mirror = out_dir / "report"
        report_mirror.mkdir(parents=True, exist_ok=True)
        (report_mirror / "index.html").write_text(
            _wrap_explorer_html(raw_explorer, prefix="../", canonical_url=f"{PAGES_BASE_URL}explorer.html"),
            encoding="utf-8",
        )

    # 5. In-Depth Technical Report (`technical-report.html`)
    tech_md = (repo_root / "report" / "TECHNICAL_REPORT.md").read_text(encoding="utf-8")
    tech_title, tech_body, tech_toc = markdown_to_html(tech_md, source_page="technical")
    tech_html = _render_editorial_page(
        title=tech_title,
        description="In-depth technical report covering 21 open-weight multimodal AI model profiles on a single NVIDIA A100 80GB GPU with vLLM.",
        canonical_url=f"{PAGES_BASE_URL}technical-report.html",
        body_html=tech_body,
        active_nav="technical",
        wide_mode=True,
        toc=tech_toc,
    )
    tech_path = out_dir / "technical-report.html"
    tech_path.write_text(tech_html, encoding="utf-8")
    written["technical-report.html"] = tech_path

    # 6. Full Benchmark Methodology (`methodology.html`)
    meth_md = (repo_root / "METHODOLOGY.md").read_text(encoding="utf-8")
    meth_title, meth_body, meth_toc = markdown_to_html(meth_md, source_page="methodology")
    meth_html = _render_editorial_page(
        title=meth_title,
        description="Normative v1.0 benchmark methodology for open-weight physical architecture and AEC multimodal evaluation.",
        canonical_url=f"{PAGES_BASE_URL}methodology.html",
        body_html=meth_body,
        active_nav="methodology",
        wide_mode=True,
        toc=meth_toc,
    )
    meth_path = out_dir / "methodology.html"
    meth_path.write_text(meth_html, encoding="utf-8")
    written["methodology.html"] = meth_path

    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build GitHub Pages site with ARTICLE.md as homepage.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "_site", help="Output site directory")
    args = parser.parse_args(argv)
    written = build_pages_site(repo_root=REPO_ROOT, out_dir=args.out_dir)
    print(f"Built GitHub Pages site in {args.out_dir} ({', '.join(sorted(written.keys()))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
