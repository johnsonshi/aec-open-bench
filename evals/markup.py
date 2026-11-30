"""Reasoning-markup normalization and deterministic answer extraction.

Implements Liquid AI Pipette (`scoring.md` §7) reasoning-markup normalization
across open-weight VLM families plus Artificial Analysis / Pipette deterministic
MCQ and JSON answer extraction (zero LLM judge, no silent rescue parsers).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

# Stop reasons indicating generation was cut before completion finished naturally.
CUT_FINISH_REASONS: frozenset[str] = frozenset(
    {"length", "truncated", "doom_loop", "repetition"}
)

# Inkling 2 uses <|end_message|> to close both reasoning and answer sections;
# only one following <|content_thinking|> closes reasoning.
_INKLING2_THOUGHT_RE = re.compile(
    r"<\|content_thinking\|>(.*?)(<\|end_message\|>|\Z)", re.DOTALL
)

# Ministral-3-Reasoning writes <thinking>...</thinking> alongside [THINK]...[/THINK].
_THINKING_TAG_RE = re.compile(r"<(/?)thinking>", re.IGNORECASE)

# Canonical reasoning tags after family-specific rewrite.
_CANONICAL_TAG_RE = re.compile(
    r"<think>|</think>|\[THINK\]|\[/THINK\]", re.IGNORECASE
)

# GPT-OSS Harmony channel transition & trailing markers.
_HARMONY_FINAL_RE = re.compile(
    r"(?:<\|start\|>)?assistant(?:<\|channel\|>)?final(?:<\|message\|>)?"
)
_HARMONY_END_RE = re.compile(r"<\|(?:end|return)\|>\s*$")

# Chat-format outer wrappers around answer text (not answer payload).
_ORPHAN_CLOSES = (
    re.compile(r"</think>", re.IGNORECASE),
    re.compile(r"\[/THINK\]", re.IGNORECASE),
)
_SECTION_WRAPPERS = tuple(
    (
        re.compile(r"\s*(" + re.escape(opener) + r")", re.IGNORECASE),
        re.compile(re.escape(closer) + r"\s*\Z", re.IGNORECASE),
    )
    for opener, closer in (
        ("<response>", "</response>"),
        ("<answer>", "</answer>"),
        ("<|START_TEXT|>", "<|END_TEXT|>"),
        ("<|content_text|>", "<|end_message|>"),
    )
)
_ANSWER_TAG_RE = re.compile(r"<answer>|</answer>", re.IGNORECASE)
_RESPONSE_TAG_RE = re.compile(r"<response>|</response>", re.IGNORECASE)

_MAX_WRAPPER_PEELS = 16


@dataclass(frozen=True)
class NormalizedCompletion:
    """Structured result of normalizing reasoning markup from a completion."""

    answer_text: str
    had_reasoning: bool
    reasoning_closed: bool
    blanked_truncated: bool
    reasoning_text: str = ""
    status: str = "no_reasoning"


def _gemma4_thought_to_think(text: str) -> str:
    """Rewrite Gemma 4 `<|channel>thought...<channel|>` blocks into `<think>`."""
    if "<|channel>" not in text and "<channel|>" not in text:
        return text
    *closed, tail = text.split("<channel|>")
    out: list[str] = []
    for part in closed:
        head, opened, thought = part.partition("<|channel>")
        if opened:
            out.append(head + "<think>" + thought.replace("<|channel>", "") + "</think>")
        else:
            out.append(part)
    head, opened, thought = tail.partition("<|channel>")
    if opened:
        out.append(head + "<think>" + thought.replace("<|channel>", ""))
    else:
        out.append(tail)
    return "".join(out)


def _inkling2_thought_to_think(text: str) -> str:
    """Rewrite Inkling 2 `<|content_thinking|>...<|end_message|>` into `<think>`."""
    return _INKLING2_THOUGHT_RE.sub(
        lambda m: "<think>" + m.group(1) + ("</think>" if m.group(2) else ""),
        text,
    )


def _peel_section_wrappers(text: str, max_peels: int = _MAX_WRAPPER_PEELS) -> str:
    """Peel outer chat-format answer wrappers at section boundaries in linear time."""
    passes = 0
    peeled = True
    while peeled and passes < max_peels:
        passes += 1
        peeled = False
        for opener, closer in _SECTION_WRAPPERS:
            close = next((m for c in _ORPHAN_CLOSES if (m := c.search(text))), None)
            section_starts = (0, close.end()) if close else (0,)
            spans = [m.span(1) for s in section_starts if (m := opener.match(text, s))]
            if not spans:
                continue
            for begin, end in reversed(spans):
                text = text[:begin] + text[end:]
            text = closer.sub("", text)
            peeled = True
    return text


def _peel_outer_tag_pair(text: str, tag_name: str) -> str:
    """Drop an outer `<tag>...</tag>` wrapper spanning the stripped answer."""
    open_tag = f"<{tag_name}>"
    close_tag = f"</{tag_name}>"
    cur = text.strip()
    for _ in range(_MAX_WRAPPER_PEELS):
        low = cur.lower()
        if not low.startswith(open_tag):
            break
        inner = cur[len(open_tag) :].rstrip()
        if inner.lower().endswith(close_tag):
            inner = inner[: -len(close_tag)]
        cur = inner.strip()
    return cur


def _last_wrapped_content(text: str, tag_re: re.Pattern[str]) -> str | None:
    """Return content of the last complete `<answer>...</answer>` or `<response>...</response>`."""
    opened: int | None = None
    found: tuple[int, int] | None = None
    for m in tag_re.finditer(text):
        if m.group()[1] != "/":
            opened = m.end()
        elif opened is not None:
            found = (opened, m.start())
            opened = None
    return text[found[0] : found[1]].strip() if found else None


def rewrite_reasoning_markup(text: str) -> str:
    """Rewrite all supported model-specific reasoning dialects into `<think>`/`</think>`."""
    if not text:
        return ""
    text = _gemma4_thought_to_think(text)
    text = text.replace("<|START_THINKING|>", "<think>").replace(
        "<|END_THINKING|>", "</think>"
    )
    text = text.replace("<ifm|think>", "<think>").replace("</ifm|think>", "</think>")
    text = _inkling2_thought_to_think(text)
    text = text.replace("◁think▷", "<think>").replace("◁/think▷", "</think>")
    # Z.ai GLM-4.6V wraps final answers in <|begin_of_box|>...<|end_of_box|> special delimiters.
    text = text.replace("<|begin_of_box|>", "").replace("<|end_of_box|>", "")
    text = _THINKING_TAG_RE.sub(lambda m: "</think>" if m.group(1) else "<think>", text)
    return _peel_section_wrappers(text)


def normalize_completion(
    text: str | None,
    *,
    finish_reason: str | None = None,
    reasoning_content: str | None = None,
    enable_thinking: bool = False,
    opens_reasoning: bool = False,
) -> NormalizedCompletion:
    """Normalize a raw model completion following Pipette `scoring.md` §7.

    Args:
        text: Raw assistant `message.content` text (may be empty/None if a reasoning
            parser routed all tokens to `reasoning_content`).
        finish_reason: Server finish/stop reason (e.g. `"stop"`, `"length"`, `"doom_loop"`).
        reasoning_content: Optional separated reasoning string from vLLM `--reasoning-parser`.
        enable_thinking: Whether thinking mode was enabled on the request.
        opens_reasoning: Whether the prompt/template prefilled a reasoning opener out of sight.

    Returns:
        NormalizedCompletion with stripped `answer_text`, reasoning presence/closure flags,
        and `blanked_truncated=True` whenever generation was cut (`length`/`truncated`/
        `doom_loop`/`repetition`) while reasoning opened without closing.
    """
    raw_content = text or ""
    raw_reasoning = reasoning_content or ""
    cut = (finish_reason or "").strip().lower() in CUT_FINISH_REASONS

    rewritten = rewrite_reasoning_markup(raw_content)

    blocks: list[tuple[int, int]] = []
    orphan_closes: list[tuple[int, int]] = []
    in_block = False
    block_start = 0
    visible_open = False
    any_close = False

    for m in _CANONICAL_TAG_RE.finditer(rewritten):
        tok = m.group()
        is_close = tok.startswith("</") or tok.startswith("[/")
        if is_close:
            any_close = True
        else:
            visible_open = True
        if in_block:
            if is_close:
                blocks.append((block_start, m.end()))
                in_block = False
        elif is_close:
            orphan_closes.append((m.start(), m.end()))
        else:
            in_block = True
            block_start = m.start()

    unclosed_open_block = in_block
    if in_block:
        blocks.append((block_start, len(rewritten)))

    def _visible(start: int, end: int) -> str:
        out: list[str] = []
        at = start
        for b_start, b_end in blocks:
            if b_end <= start or b_start >= end:
                continue
            out.append(rewritten[at : max(b_start, at)])
            at = max(at, b_end)
        out.append(rewritten[at:end])
        return "".join(out)

    # Orphan-close rule: cut through the first </think>, else the first [/THINK].
    cut_at = next(
        (end for start, end in orphan_closes if rewritten[start] == "<"),
        orphan_closes[0][1] if orphan_closes else 0,
    )
    answer = _visible(cut_at, len(rewritten))
    before = _visible(0, orphan_closes[0][0]) if orphan_closes else ""

    # Collect reasoning slices for diagnostics.
    reasoning_parts: list[str] = []
    if raw_reasoning.strip():
        reasoning_parts.append(raw_reasoning.strip())
    if cut_at > 0:
        reasoning_parts.append(rewritten[:cut_at].strip())
    for b_start, b_end in blocks:
        if b_start >= cut_at:
            reasoning_parts.append(rewritten[b_start:b_end].strip())

    harmony_match = _HARMONY_FINAL_RE.search(answer)
    if harmony_match:
        reasoning_parts.append(answer[: harmony_match.start()].strip())
        answer = answer[harmony_match.end() :]
    has_harmony_close = _HARMONY_FINAL_RE.search(rewritten) is not None
    any_close = any_close or has_harmony_close

    # Strip trailing harmony markers and outer <answer>/<response> wrappers.
    answer = _HARMONY_END_RE.sub("", answer).strip()
    answer = _peel_outer_tag_pair(answer, "response")
    answer = _peel_outer_tag_pair(answer, "answer")
    answer = _peel_outer_tag_pair(answer, "response")

    has_server_reasoning = bool(raw_reasoning.strip())
    known_open = opens_reasoning or enable_thinking or has_server_reasoning
    had_reasoning = known_open or visible_open or any_close

    if not had_reasoning:
        reasoning_closed = False
        status = "no_reasoning"
    elif unclosed_open_block:
        # A reasoning tag opened in the text and never closed before EOF.
        reasoning_closed = False
        status = "unclosed_cut" if cut else "unclosed_stop"
    elif any_close:
        reasoning_closed = True
        orphan_first = bool(orphan_closes) and (
            not blocks or orphan_closes[0][0] < blocks[0][0]
        )
        status = (
            "orphan_close"
            if not known_open and (orphan_first or not visible_open)
            else "closed"
        )
    elif has_server_reasoning:
        # Server reasoning parser split reasoning out: closed iff answer text was emitted.
        reasoning_closed = bool(answer.strip())
        if reasoning_closed:
            status = "closed"
        else:
            status = "unclosed_cut" if cut else "unclosed_stop"
    else:
        # Thinking/opener was active, no closing marker appeared in raw text.
        reasoning_closed = False
        status = "unclosed_cut" if cut else "unclosed_stop"

    # Pipette answer-before-close fallback for Ministral-style `yes[/THINK][THINK]...`
    if (
        status == "orphan_close"
        and orphan_closes
        and (not blocks or orphan_closes[0][0] < blocks[0][0])
        and not has_harmony_close
        and not answer
        and len(before.split()) == 1
        and any(b_start >= orphan_closes[0][1] for b_start, _ in blocks)
    ):
        answer = before.strip()

    # Pipette unclosed_stop <answer>...</answer> extraction (only when NOT cut).
    if status == "unclosed_stop" and not answer and (opens_reasoning or visible_open):
        wrapped = _last_wrapped_content(rewritten, _ANSWER_TAG_RE)
        if wrapped is None:
            wrapped = _last_wrapped_content(rewritten, _RESPONSE_TAG_RE)
        if wrapped is not None:
            answer = wrapped

    has_any_text = bool(raw_content.strip() or raw_reasoning.strip())
    blanked_truncated = bool(
        had_reasoning and not reasoning_closed and cut and has_any_text
    )

    return NormalizedCompletion(
        answer_text=answer.strip(),
        had_reasoning=had_reasoning,
        reasoning_closed=reasoning_closed,
        blanked_truncated=blanked_truncated,
        reasoning_text="\n".join(p for p in reasoning_parts if p),
        status=status,
    )


# ---------------------------------------------------------------------------
# Deterministic MCQ letter extraction (AA / Pipette methodology)
# ---------------------------------------------------------------------------

# Primary pattern: "Answer: X" / "**Final Answer**: **B**" / `"answer": "C"`
_MCQ_COLON_PATTERN = re.compile(
    r"(?i)(?:[*_`\"']{0,3}(?:(?:final|correct|best)\s+)?"
    r"(?:answer|option|choice)[*_`\"']{0,3}\s*[:：]\s*"
    r"(?:>\s*)?[*_`\"'(\[]*\s*)([A-Za-z])(?![A-Za-z0-9])"
)

# LaTeX \boxed{X}, \boxed{\text{B}}, \boxed{(C)}
_MCQ_BOXED_PATTERN = re.compile(
    r"\\boxed\{\s*(?:\\text\{\s*)?[\(\[]?\s*([A-Za-z])\s*[\)\]]?\.?\s*\}?\s*\}"
)
_MCQ_BOXED_EMBEDDED_PATTERN = re.compile(
    r"\\boxed\{[^}]*\b([A-Z])\b[^}]*\}"
)

# Natural-language statements ("the answer is B", "option (C) is correct", "D is the correct answer")
_MCQ_FALLBACK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)\b(?:final\s+answer|correct\s+answer|best\s+answer|correct\s+option|"
            r"correct\s+choice|answer|option|choice)\s+(?:is|would\s+be|should\s+be)\s+"
            r"[*_`\"'(\[]*([A-Z])(?![A-Za-z0-9])"
        ),
        "answer_is_upper",
    ),
    (
        re.compile(
            r"(?i)\b(?:answer|option|choice)\s+is\s*\(\s*([A-Za-z])\s*\)"
        ),
        "answer_is_paren",
    ),
    (
        re.compile(
            r"\b([A-Z])\s+is\s+the\s+(?:correct|best|right)\s+(?:answer|option|choice)\b",
            re.IGNORECASE,
        ),
        "explicit_subject",
    ),
    (
        re.compile(r"(?i)\b(?:option|choice)\s+[*_`\"'(\[]*([A-Z])(?![A-Za-z0-9])"),
        "option_label",
    ),
)

_SINGLE_LETTER_LINE_RE = re.compile(
    r"^[\s*_`>\"'“‘(\[]*([A-Za-z])[\s*_`\"'”’)\].:!]*$"
)
_LEADING_CHOICE_LINE_RE = re.compile(
    r"^[\s*_`>]*\(?([A-Z])(?:\)|\.|:|\*\*)\s*\S*"
)
_STANDALONE_END_RE = re.compile(
    r"(?:^|[\n:;(\[\s])[*_`\"']*([A-Z])[*_`\"']*\s*[.)]?\s*$"
)


def _is_valid_colon_match(text: str, match: re.Match[str], valid_set: set[str]) -> bool:
    """Reject accidental lowercase English article 'a' before another word (e.g. 'Answer: a big room')."""
    letter = match.group(1)
    if letter.upper() not in valid_set:
        return False
    if letter.islower():
        trailing = text[match.end() :]
        if re.match(r"\s+[a-zA-Z]", trailing):
            return False
    return True


def extract_mcq_letter(
    text: str | None,
    valid_options: str = "ABCD",
) -> str | None:
    """Extract a single MCQ option letter from normalized answer text.

    Follows Artificial Analysis / Pipette deterministic regex precedence,
    taking the LAST match to handle self-correction. Returns `None` if
    unparseable or outside `valid_options`.
    """
    if not text:
        return None
    cleaned = text.strip()
    if not cleaned:
        return None

    valid_set = {ch.upper() for ch in valid_options if ch.isalpha()}
    if not valid_set:
        return None

    # 1. Exact single-letter response (with optional markdown/quotes/parens/period).
    m_single = _SINGLE_LETTER_LINE_RE.match(cleaned)
    if m_single:
        cand = m_single.group(1).upper()
        return cand if cand in valid_set else None

    # 2. Primary pattern: "Answer: X" (markdown-tolerant, last match).
    colon_matches = [
        m.group(1).upper()
        for m in _MCQ_COLON_PATTERN.finditer(cleaned)
        if _is_valid_colon_match(cleaned, m, valid_set)
    ]
    if colon_matches:
        return colon_matches[-1]

    # 3. LaTeX \boxed{X} (last match).
    boxed_matches = [
        m.group(1).upper()
        for m in _MCQ_BOXED_PATTERN.finditer(cleaned)
        if m.group(1).upper() in valid_set
    ]
    if boxed_matches:
        return boxed_matches[-1]
    boxed_embedded = [
        m.group(1).upper()
        for m in _MCQ_BOXED_EMBEDDED_PATTERN.finditer(cleaned)
        if m.group(1).upper() in valid_set
    ]
    if boxed_embedded:
        return boxed_embedded[-1]

    # 4. Natural-language commitment fallbacks (last match).
    for pattern, _name in _MCQ_FALLBACK_PATTERNS:
        hits = [
            m.group(1).upper()
            for m in pattern.finditer(cleaned)
            if m.group(1).upper() in valid_set
        ]
        if hits:
            return hits[-1]

    # 5. Last non-empty line is a standalone letter (e.g. "**B**", "(C)", "D.").
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        m_last = _SINGLE_LETTER_LINE_RE.match(lines[-1])
        if m_last and m_last.group(1).upper() in valid_set:
            # Require uppercase if preceded by prose lines so lowercase words aren't matched.
            if len(lines) == 1 or m_last.group(1).isupper():
                return m_last.group(1).upper()

        # Check if response opens with a single option line ("B. Room 2") without walking others.
        choice_letters = set()
        first_letter: str | None = None
        for idx, ln in enumerate(lines):
            m_choice = _LEADING_CHOICE_LINE_RE.match(ln)
            if m_choice and m_choice.group(1) in valid_set:
                choice_letters.add(m_choice.group(1))
                if idx == 0:
                    first_letter = m_choice.group(1)
        if first_letter is not None and len(choice_letters) == 1:
            return first_letter

        # Standalone uppercase letter at end of final line (avoid matching "I" / English "A" mid-clause).
        last_line = lines[-1]
        m_end = _STANDALONE_END_RE.search(last_line)
        if m_end and m_end.group(1) in valid_set:
            # Only trust trailing uppercase letter if preceded by punctuation/start/short clause
            prefix = last_line[: m_end.start(1)].rstrip("*_`\"' ")
            if not prefix or prefix[-1] in ":;(-[=→>":
                return m_end.group(1)

    return None


# ---------------------------------------------------------------------------
# Deterministic JSON object extraction
# ---------------------------------------------------------------------------

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def extract_json_object(text: str | None) -> dict[str, Any] | None:
    """Extract a structured JSON object (`dict`) from model output.

    Tries in order:
      1. Exact JSON parse of the whole trimmed string.
      2. Last fenced ```` ```json ... ``` ```` (or ```` ``` ... ``` ````) block.
      3. Last balanced `{...}` JSON object decoded via `json.JSONDecoder.raw_decode`.

    Returns `None` if no valid JSON object can be parsed.
    """
    if not text:
        return None
    cleaned = text.strip()
    if not cleaned:
        return None

    # 1. Exact JSON object.
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    # 2. Last fenced code block containing a valid JSON object.
    blocks = list(_FENCED_JSON_RE.finditer(cleaned))
    for block in reversed(blocks):
        candidate = block.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            continue

    # 3. Last balanced JSON object embedded in prose.
    decoder = json.JSONDecoder()
    brace_positions = [i for i, ch in enumerate(cleaned) if ch == "{"]
    for pos in reversed(brace_positions):
        try:
            obj, _end = decoder.raw_decode(cleaned, pos)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            continue

    return None
