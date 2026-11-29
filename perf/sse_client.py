"""Direct HTTP/1.1 zero-in-loop-parsing SSE client (`direct-sse-no-retry-v1`).

Design invariants (METHODOLOGY.md §2.3 & §6.2):
  - Uses `httpx.AsyncClient(http2=False, follow_redirects=False, trust_env=False)` with
    `accept-encoding: identity` so `aiter_raw()` captures raw uncompressed SSE frames.
  - Zero JSON parsing while the stream is open: the hot loop records ONLY
    `(time.monotonic_ns(), chunk_bytes)`.
  - Post-close decoding separates reasoning tokens from visible answer tokens across both
    structured deltas (`delta.reasoning_content`, `delta.reasoning`) and inline reasoning
    delimiters (`<think>...</think>`, `<|channel>thought...<channel|>`,
    `◁think▷...◁/think▷`, `<|content_thinking|>...<|end_message|>`, `[THINK]...[/THINK]`),
    computing exact `ttft_s`, `ttfa_s`, `decode_tps`, `output_tps`, `e2e_s`, `finish_reason`,
    and server `usage` token counts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from perf import json_dumps_bytes, json_loads

CLIENT_ID = "direct-sse-no-retry-v1"
DEFAULT_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_CONNECTIONS = 64

LINE_FEED = b"\n"
CARRIAGE_RETURN = b"\r"
CRLF = b"\r\n"
EVENT_SEPARATOR = b"\n\n"

# Supported inline reasoning tag pairs: (style_id, open_tag, close_tag)
INLINE_REASONING_TAGS: tuple[tuple[str, str, str], ...] = (
    ("xml_think", "<think>", "</think>"),
    ("gemma4_channel", "<|channel>thought", "<channel|>"),
    ("kimi_triangle_think", "◁think▷", "◁/think▷"),
    ("inkling_content_thinking", "<|content_thinking|>", "<|end_message|>"),
    ("mistral_think", "[THINK]", "[/THINK]"),
)

# Non-content wrapper markers emitted by models like Inkling 2 when switching to answer channel.
VISIBLE_CHANNEL_MARKERS: tuple[str, ...] = (
    "<|content_text|>",
    "<|end_message|>",
)


@dataclass(frozen=True)
class DecodedSSEEvent:
    """One decoded SSE JSON chunk stamped with its raw arrival monotonic_ns."""

    monotonic_ns: int
    data: dict[str, Any]


@dataclass(frozen=True)
class SSERequestResult:
    """Complete post-close decoded timings, channel texts, and server usage."""

    client_id: str
    request_start_ns: int
    request_end_ns: int
    first_byte_ns: int | None
    first_token_ns: int | None
    first_answer_ns: int | None
    last_token_ns: int | None
    ttft_s: float | None
    ttfa_s: float | None
    e2e_s: float
    generation_s: float | None
    decode_tps: float | None
    output_tps: float | None
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int | None
    reasoning_text: str
    answer_text: str
    raw_content_text: str
    tool_calls: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    inline_reasoning_styles: tuple[str, ...] = field(default_factory=tuple)
    structured_reasoning_present: bool = False
    raw_chunk_count: int = 0
    sse_event_count: int = 0
    http_status: int = 200
    error: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "ttft_s": self.ttft_s,
            "ttfa_s": self.ttfa_s,
            "e2e_s": self.e2e_s,
            "generation_s": self.generation_s,
            "decode_tps": self.decode_tps,
            "output_tps": self.output_tps,
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "structured_reasoning_present": self.structured_reasoning_present,
            "inline_reasoning_styles": list(self.inline_reasoning_styles),
            "tool_call_count": len(self.tool_calls),
            "raw_chunk_count": self.raw_chunk_count,
            "sse_event_count": self.sse_event_count,
            "http_status": self.http_status,
            "error": self.error,
        }


def detect_inline_reasoning_tags(text: str) -> list[str]:
    """Return all inline reasoning tag styles present in raw content text."""
    found: list[str] = []
    for style, open_tag, close_tag in INLINE_REASONING_TAGS:
        if open_tag in text or close_tag in text:
            found.append(style)
    return found


class _LineTerminatorNormalizer:
    """Normalize CR and CRLF line terminators across raw chunk boundaries."""

    def __init__(self) -> None:
        self._pending_cr = False

    def feed(self, data: bytes) -> bytes:
        prefix = b""
        if self._pending_cr:
            self._pending_cr = False
            prefix = LINE_FEED
            if data.startswith(LINE_FEED):
                data = data[1:]
        if CARRIAGE_RETURN not in data:
            return prefix + data
        if data.endswith(CARRIAGE_RETURN):
            self._pending_cr = True
            data = data[:-1]
        return prefix + data.replace(CRLF, LINE_FEED).replace(CARRIAGE_RETURN, LINE_FEED)

    def flush(self) -> bytes:
        if self._pending_cr:
            self._pending_cr = False
            return LINE_FEED
        return b""


def _extract_event_data(block: bytes) -> bytes | None:
    data_lines: list[bytes] = []
    for line in block.split(LINE_FEED):
        if not line or line.startswith(b":"):
            continue
        if line == b"data":
            data_lines.append(b"")
        elif line.startswith(b"data:"):
            val = line[5:]
            if val.startswith(b" "):
                val = val[1:]
            data_lines.append(val)
    if not data_lines:
        return None
    return LINE_FEED.join(data_lines)


def decode_raw_sse_reads(reads: list[tuple[int, bytes]]) -> list[DecodedSSEEvent]:
    """Decode raw `(monotonic_ns, chunk_bytes)` pairs after stream close."""
    if not reads:
        return []
    normalizer = _LineTerminatorNormalizer()
    buf = bytearray()
    events: list[DecodedSSEEvent] = []

    def drain(ts_ns: int) -> None:
        while (sep_idx := buf.find(EVENT_SEPARATOR)) >= 0:
            block = bytes(buf[:sep_idx])
            del buf[: sep_idx + len(EVENT_SEPARATOR)]
            payload = _extract_event_data(block)
            if payload is None or not payload or payload.strip() == b"[DONE]":
                continue
            parsed = json_loads(payload)
            if isinstance(parsed, dict):
                events.append(DecodedSSEEvent(monotonic_ns=ts_ns, data=parsed))

    for ts_ns, raw_bytes in reads:
        buf.extend(normalizer.feed(raw_bytes))
        drain(ts_ns)

    last_ts = reads[-1][0]
    buf.extend(normalizer.flush())
    drain(last_ts)

    rem = bytes(buf).strip()
    if rem:
        payload = _extract_event_data(rem)
        if payload is not None and payload and payload.strip() != b"[DONE]":
            parsed = json_loads(payload)
            if isinstance(parsed, dict):
                events.append(DecodedSSEEvent(monotonic_ns=last_ts, data=parsed))

    return events


def _trailing_prefix_len(text: str, candidates: tuple[str, ...]) -> int:
    """Return length of longest suffix of `text` that is a proper prefix of any candidate."""
    max_len = 0
    for cand in candidates:
        limit = min(len(text), len(cand) - 1)
        for k in range(limit, max_len, -1):
            if text.endswith(cand[:k]):
                max_len = k
                break
    return max_len


class _InlineReasoningSplitter:
    """Incremental chunk-boundary-safe splitter separating inline reasoning from visible answer."""

    def __init__(self) -> None:
        self._buf = ""
        self._active_close: str | None = None
        self._open_tags = tuple(tag for _, tag, _ in INLINE_REASONING_TAGS)
        self._all_normal_tokens = self._open_tags + VISIBLE_CHANNEL_MARKERS
        self._open_to_spec = {open_tag: (style, close_tag) for style, open_tag, close_tag in INLINE_REASONING_TAGS}
        self.reasoning_parts: list[str] = []
        self.answer_parts: list[str] = []
        self.observed_styles: list[str] = []
        self.first_answer_ns: int | None = None
        self._has_visible_answer = False

    def _emit_answer(self, text: str, ts_ns: int) -> None:
        if not text:
            return
        self.answer_parts.append(text)
        if not self._has_visible_answer and text.strip():
            self._has_visible_answer = True
            self.first_answer_ns = ts_ns

    def feed(self, text: str, ts_ns: int) -> None:
        if not text:
            return
        self._buf += text
        while self._buf:
            if self._active_close is not None:
                close_tag = self._active_close
                idx = self._buf.find(close_tag)
                if idx >= 0:
                    if idx > 0:
                        self.reasoning_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(close_tag) :]
                    self._active_close = None
                    continue
                hold = _trailing_prefix_len(self._buf, (close_tag,))
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    self.reasoning_parts.append(self._buf[:emit_len])
                    self._buf = self._buf[emit_len:]
                break

            # State: NORMAL — find earliest inline open tag or wrapper marker.
            earliest_idx = -1
            earliest_tok = ""
            for tok in self._all_normal_tokens:
                pos = self._buf.find(tok)
                if pos >= 0 and (earliest_idx < 0 or pos < earliest_idx):
                    earliest_idx = pos
                    earliest_tok = tok

            if earliest_idx >= 0:
                if earliest_idx > 0:
                    self._emit_answer(self._buf[:earliest_idx], ts_ns)
                self._buf = self._buf[earliest_idx + len(earliest_tok) :]
                if earliest_tok in self._open_to_spec:
                    style, close_tag = self._open_to_spec[earliest_tok]
                    if style not in self.observed_styles:
                        self.observed_styles.append(style)
                    self._active_close = close_tag
                continue

            hold = _trailing_prefix_len(self._buf, self._all_normal_tokens)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                self._emit_answer(self._buf[:emit_len], ts_ns)
                self._buf = self._buf[emit_len:]
            break

    def finish(self, last_ts_ns: int) -> None:
        if not self._buf:
            return
        if self._active_close is not None:
            self.reasoning_parts.append(self._buf)
        else:
            self._emit_answer(self._buf, last_ts_ns)
        self._buf = ""


def _parse_int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    return None


def analyze_sse_reads(
    reads: list[tuple[int, bytes]],
    *,
    request_start_ns: int,
    request_end_ns: int,
    http_status: int = 200,
    error: str | None = None,
) -> SSERequestResult:
    """Decode raw reads post-close and compute TTFT, TTFA, TPS, and token counts."""
    events = decode_raw_sse_reads(reads)
    first_byte_ns = reads[0][0] if reads else None

    first_token_ns: int | None = None
    last_token_ns: int | None = None
    first_tool_call_ns: int | None = None
    finish_reason: str | None = None

    structured_reasoning_parts: list[str] = []
    raw_content_parts: list[str] = []
    splitter = _InlineReasoningSplitter()

    # Reconstruct streamed OpenAI tool_calls by index.
    tool_acc: dict[int, dict[str, Any]] = {}

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None

    for ev in events:
        data = ev.data
        usage = data.get("usage")
        if isinstance(usage, dict):
            pt = _parse_int_or_none(usage.get("prompt_tokens"))
            ct = _parse_int_or_none(usage.get("completion_tokens"))
            if pt is not None:
                prompt_tokens = pt
            if ct is not None:
                completion_tokens = ct
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                cached = _parse_int_or_none(details.get("cached_tokens"))
                if cached is not None:
                    cached_tokens = cached

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict):
            continue
        fr = choice.get("finish_reason")
        if isinstance(fr, str) and fr:
            finish_reason = fr

        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue

        # 1. Structured reasoning fields (vLLM parsers emit `reasoning_content` or `reasoning`).
        r_piece = delta.get("reasoning_content")
        if not isinstance(r_piece, str) or not r_piece:
            r_piece = delta.get("reasoning")
        if isinstance(r_piece, str) and r_piece:
            structured_reasoning_parts.append(r_piece)
            if first_token_ns is None:
                first_token_ns = ev.monotonic_ns
            last_token_ns = ev.monotonic_ns

        # 2. Content field (may contain inline reasoning tags if no server parser strips them).
        c_piece = delta.get("content")
        if isinstance(c_piece, str) and c_piece:
            raw_content_parts.append(c_piece)
            if first_token_ns is None:
                first_token_ns = ev.monotonic_ns
            last_token_ns = ev.monotonic_ns
            splitter.feed(c_piece, ev.monotonic_ns)

        # 3. Tool calls delta.
        tc_list = delta.get("tool_calls")
        if isinstance(tc_list, list) and tc_list:
            if first_token_ns is None:
                first_token_ns = ev.monotonic_ns
            if first_tool_call_ns is None:
                first_tool_call_ns = ev.monotonic_ns
            last_token_ns = ev.monotonic_ns
            for tc in tc_list:
                if not isinstance(tc, dict):
                    continue
                idx = int(tc.get("index", 0))
                slot = tool_acc.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if isinstance(tc.get("id"), str) and tc["id"]:
                    slot["id"] = tc["id"]
                if isinstance(tc.get("type"), str) and tc["type"]:
                    slot["type"] = tc["type"]
                fn = tc.get("function")
                if isinstance(fn, dict):
                    if isinstance(fn.get("name"), str):
                        slot["function"]["name"] += fn["name"]
                    if isinstance(fn.get("arguments"), str):
                        slot["function"]["arguments"] += fn["arguments"]

    if last_token_ns is not None:
        splitter.finish(last_token_ns)

    first_answer_ns = splitter.first_answer_ns
    if first_answer_ns is None and first_tool_call_ns is not None:
        first_answer_ns = first_tool_call_ns

    e2e_s = max(0.0, (request_end_ns - request_start_ns) / 1e9)
    ttft_s = (first_token_ns - request_start_ns) / 1e9 if first_token_ns is not None else None
    ttfa_s = (first_answer_ns - request_start_ns) / 1e9 if first_answer_ns is not None else None
    generation_s = (
        (last_token_ns - first_token_ns) / 1e9
        if first_token_ns is not None and last_token_ns is not None
        else None
    )

    decode_tps: float | None = None
    output_tps: float | None = None
    if completion_tokens is not None and completion_tokens > 0:
        if e2e_s > 0:
            output_tps = completion_tokens / e2e_s
        if generation_s is not None and generation_s > 0:
            if completion_tokens > 1:
                decode_tps = (completion_tokens - 1) / generation_s
            else:
                decode_tps = completion_tokens / generation_s

    structured_reasoning = "".join(structured_reasoning_parts)
    inline_reasoning = "".join(splitter.reasoning_parts)
    combined_reasoning = (
        structured_reasoning
        if not inline_reasoning
        else (inline_reasoning if not structured_reasoning else f"{structured_reasoning}\n{inline_reasoning}")
    )

    tool_calls = tuple(tool_acc[i] for i in sorted(tool_acc))

    return SSERequestResult(
        client_id=CLIENT_ID,
        request_start_ns=request_start_ns,
        request_end_ns=request_end_ns,
        first_byte_ns=first_byte_ns,
        first_token_ns=first_token_ns,
        first_answer_ns=first_answer_ns,
        last_token_ns=last_token_ns,
        ttft_s=ttft_s,
        ttfa_s=ttfa_s,
        e2e_s=e2e_s,
        generation_s=generation_s,
        decode_tps=decode_tps,
        output_tps=output_tps,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        reasoning_text=combined_reasoning,
        answer_text="".join(splitter.answer_parts),
        raw_content_text="".join(raw_content_parts),
        tool_calls=tool_calls,
        inline_reasoning_styles=tuple(splitter.observed_styles),
        structured_reasoning_present=bool(structured_reasoning),
        raw_chunk_count=len(reads),
        sse_event_count=len(events),
        http_status=http_status,
        error=error,
    )


class DirectSSEClient:
    """Direct HTTP/1.1 non-retrying SSE streaming client (`direct-sse-no-retry-v1`)."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._chat_url = f"{self.base_url}/chat/completions"
        self._models_url = f"{self.base_url}/models"
        headers = {
            "accept": "text/event-stream",
            "accept-encoding": "identity",
            "content-type": "application/json",
            "user-agent": f"aec-open-bench/{CLIENT_ID}",
        }
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_connections,
            keepalive_expiry=None,
        )
        self._client = httpx.AsyncClient(
            headers=headers,
            http2=False,
            limits=limits,
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=False,
            trust_env=False,
        )

    async def get_models(self) -> tuple[int, dict[str, Any] | None, str | None]:
        """Query GET /v1/models without retries."""
        try:
            resp = await self._client.get(
                self._models_url,
                headers={"accept": "application/json"},
            )
            if resp.status_code != 200:
                return resp.status_code, None, resp.text[:512]
            parsed = json_loads(resp.content)
            return resp.status_code, parsed if isinstance(parsed, dict) else None, None
        except Exception as exc:
            return 0, None, str(exc)

    async def post_chat_completion(
        self,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any] | None, str | None]:
        """Execute a non-streaming POST /v1/chat/completions request without retries."""
        req_body = dict(payload)
        req_body["stream"] = False
        encoded = json_dumps_bytes(req_body)
        headers = {"content-type": "application/json", "accept": "application/json"}
        if extra_headers:
            headers.update(extra_headers)
        try:
            resp = await self._client.post(self._chat_url, content=encoded, headers=headers)
            if resp.status_code != 200:
                return resp.status_code, None, resp.text[:512]
            parsed = json_loads(resp.content)
            return resp.status_code, parsed if isinstance(parsed, dict) else None, None
        except Exception as exc:
            return 0, None, f"{type(exc).__name__}: {exc}"

    async def stream_chat_completion(
        self,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> SSERequestResult:
        """Stream one `/v1/chat/completions` request with zero JSON parsing while open."""
        req_body = dict(payload)
        req_body["stream"] = True
        req_body.setdefault("stream_options", {"include_usage": True})
        encoded = json_dumps_bytes(req_body)

        reads: list[tuple[int, bytes]] = []
        start_ns = time.monotonic_ns()
        http_status = 0
        error: str | None = None

        try:
            async with self._client.stream(
                "POST",
                self._chat_url,
                content=encoded,
                headers=extra_headers,
            ) as response:
                http_status = response.status_code
                if not response.is_success:
                    err_bytes = await response.aread()
                    error = f"HTTP {http_status}: {err_bytes[:512].decode('utf-8', errors='replace')}"
                else:
                    # Hot loop: zero JSON parsing — append raw (monotonic_ns, bytes) only.
                    async for chunk in response.aiter_raw():
                        if chunk:
                            reads.append((time.monotonic_ns(), chunk))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        end_ns = time.monotonic_ns()
        if error is not None:
            return analyze_sse_reads(
                [],
                request_start_ns=start_ns,
                request_end_ns=end_ns,
                http_status=http_status,
                error=error,
            )
        try:
            return analyze_sse_reads(
                reads,
                request_start_ns=start_ns,
                request_end_ns=end_ns,
                http_status=http_status,
            )
        except Exception as exc:
            return SSERequestResult(
                client_id=CLIENT_ID,
                request_start_ns=start_ns,
                request_end_ns=end_ns,
                first_byte_ns=reads[0][0] if reads else None,
                first_token_ns=None,
                first_answer_ns=None,
                last_token_ns=None,
                ttft_s=None,
                ttfa_s=None,
                e2e_s=max(0.0, (end_ns - start_ns) / 1e9),
                generation_s=None,
                decode_tps=None,
                output_tps=None,
                finish_reason=None,
                prompt_tokens=None,
                completion_tokens=None,
                cached_tokens=None,
                reasoning_text="",
                answer_text="",
                raw_content_text="",
                raw_chunk_count=len(reads),
                http_status=http_status,
                error=f"sse_decode_error: {exc}",
            )

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> DirectSSEClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()
