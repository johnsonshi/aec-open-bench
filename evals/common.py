"""Shared async vLLM client, recipe sampling config, magic-byte image encoding, and atomic artifact writer."""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import hashlib
import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import httpx
import orjson
from PIL import Image


# ---------------------------------------------------------------------------
# Magic-byte MIME detection & image utilities
# ---------------------------------------------------------------------------

_FORMAT_TO_MIME: dict[str, str] = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "JPG": "image/jpeg",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}


def detect_image_mime(data: bytes) -> str:
    """Detect image MIME type strictly from magic bytes (never file extension).

    Fixes upstream dataset bugs such as AECV-Bench WebP files named `.jpg`.
    """
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if len(data) >= 6 and data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"

    # Fallback via Pillow header inspection for uncommon valid image bytes.
    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            if fmt in _FORMAT_TO_MIME:
                return _FORMAT_TO_MIME[fmt]
    except Exception as exc:
        raise ValueError("Unrecognized image bytes (not PNG/JPEG/WebP/GIF)") from exc
    raise ValueError("Unsupported image format in magic-byte inspection")


def resize_image_max_long_side(
    image: Image.Image,
    max_long_side: int | None,
) -> tuple[Image.Image, bool]:
    """Resize `image` preserving aspect ratio so `max(w, h) <= max_long_side`.

    Never upscales. Returns `(image_or_resized, was_resized)`.
    """
    if max_long_side is None or max_long_side <= 0:
        return image, False
    w, h = image.size
    long_side = max(w, h)
    if long_side <= max_long_side:
        return image, False
    scale = max_long_side / float(long_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return resized, True


def image_to_data_uri(
    source: Path | str | bytes | Image.Image,
    *,
    max_long_side: int | None = None,
    output_format: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Encode an image path, raw bytes, or PIL Image to a base64 `data:` URI.

    When `source` is a file path or raw bytes and no resize/re-encode is required,
    the native bytes are sent verbatim with MIME detected from magic bytes.

    Returns:
        `(data_uri, meta)` where `meta` records `orig_width`, `orig_height`,
        `width`, `height`, `mime`, `resized`, and `n_bytes`.
    """
    if isinstance(source, (Path, str)):
        raw_bytes: bytes | None = Path(source).read_bytes()
        pil_img: Image.Image | None = None
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        pil_img = None
    elif isinstance(source, Image.Image):
        raw_bytes = None
        pil_img = source
    else:
        raise TypeError(f"Unsupported image source type: {type(source).__name__}")

    if raw_bytes is not None:
        orig_mime = detect_image_mime(raw_bytes)
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            orig_w, orig_h = opened.size
            needs_resize = (
                max_long_side is not None
                and max_long_side > 0
                and max(orig_w, orig_h) > max_long_side
            )
            if not needs_resize and output_format is None:
                b64 = base64.b64encode(raw_bytes).decode("ascii")
                meta = {
                    "orig_width": orig_w,
                    "orig_height": orig_h,
                    "width": orig_w,
                    "height": orig_h,
                    "mime": orig_mime,
                    "resized": False,
                    "n_bytes": len(raw_bytes),
                }
                return f"data:{orig_mime};base64,{b64}", meta

            pil_img = opened.copy()
            if output_format is None:
                output_format = (opened.format or "PNG").upper()
    else:
        assert pil_img is not None
        orig_w, orig_h = pil_img.size
        if output_format is None:
            output_format = "PNG"

    resized_img, was_resized = resize_image_max_long_side(pil_img, max_long_side)
    fmt = output_format.upper()
    if fmt == "JPG":
        fmt = "JPEG"
    if fmt == "JPEG" and resized_img.mode not in ("RGB", "L"):
        resized_img = resized_img.convert("RGB")

    buf = io.BytesIO()
    save_kwargs: dict[str, Any] = {}
    if fmt == "JPEG":
        save_kwargs["quality"] = 95
    elif fmt == "PNG":
        save_kwargs["optimize"] = False
    resized_img.save(buf, format=fmt, **save_kwargs)
    encoded_bytes = buf.getvalue()
    mime = detect_image_mime(encoded_bytes)
    b64 = base64.b64encode(encoded_bytes).decode("ascii")
    w, h = resized_img.size
    meta = {
        "orig_width": orig_w,
        "orig_height": orig_h,
        "width": w,
        "height": h,
        "mime": mime,
        "resized": was_resized,
        "n_bytes": len(encoded_bytes),
    }
    return f"data:{mime};base64,{b64}", meta


# ---------------------------------------------------------------------------
# Deterministic hashing & cache_salt helpers
# ---------------------------------------------------------------------------


def stable_int_seed(*parts: Any) -> int:
    """Derive a deterministic 32-bit unsigned integer seed via SHA-256."""
    joined = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(joined).digest()[:4], "big")


def make_cache_salt(
    run_id: str,
    benchmark: str,
    item_id: str,
    repeat_idx: int,
    seed: int,
) -> str:
    """Create a deterministic per-request `cache_salt` preventing cross-run KV leakage."""
    payload = f"{run_id}|{benchmark}|{item_id}|{repeat_idx}|{seed}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Atomic run artifact writer (METHODOLOGY.md §7)
# ---------------------------------------------------------------------------


def write_json_atomic(path: Path | str, payload: Any) -> Path:
    """Atomically write deterministic pretty-printed JSON with fsync in the target dir."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.tmp"
    raw = orjson.dumps(
        payload,
        option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS | orjson.OPT_APPEND_NEWLINE,
    )
    with tmp_path.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target)
    return target


class RunArtifactWriter:
    """Deterministic atomic artifact writer for benchmark runs.

    Writes:
      - `deployment.json` (model, container, image cap, launch config)
      - `measurement.json` (benchmark version, manifest SHA-256, seeds, params)
      - `items.jsonl` (incrementally streamed, resumable)
      - `summary.json` (atomically written & fsynced LAST)
    """

    def __init__(self, out_dir: Path | str) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.deployment_path = self.out_dir / "deployment.json"
        self.measurement_path = self.out_dir / "measurement.json"
        self.items_path = self.out_dir / "items.jsonl"
        self.summary_path = self.out_dir / "summary.json"
        self._lock = asyncio.Lock()

    def write_deployment(self, payload: dict[str, Any]) -> Path:
        return write_json_atomic(self.deployment_path, payload)

    def write_measurement(self, payload: dict[str, Any]) -> Path:
        return write_json_atomic(self.measurement_path, payload)

    def append_item_sync(self, record: dict[str, Any], *, fsync: bool = False) -> None:
        line = orjson.dumps(record, option=orjson.OPT_SORT_KEYS) + b"\n"
        with self.items_path.open("ab") as f:
            f.write(line)
            f.flush()
            if fsync:
                os.fsync(f.fileno())

    async def append_item(self, record: dict[str, Any], *, fsync: bool = False) -> None:
        async with self._lock:
            self.append_item_sync(record, fsync=fsync)

    def load_items(self) -> list[dict[str, Any]]:
        if not self.items_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with self.items_path.open("rb") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                rows.append(orjson.loads(raw))
        return rows

    def load_completed_keys(
        self,
        key_fn: Callable[[dict[str, Any]], Any],
        *,
        skip_transport_errors: bool = True,
    ) -> dict[Any, dict[str, Any]]:
        out: dict[Any, dict[str, Any]] = {}
        for row in self.load_items():
            if skip_transport_errors and is_transport_failure_record(row):
                continue
            out[key_fn(row)] = row
        return out

    def write_summary(self, payload: dict[str, Any]) -> Path:
        return write_json_atomic(self.summary_path, payload)


# ---------------------------------------------------------------------------
# Recipe Sampling Configuration & Transport Error Guard
# ---------------------------------------------------------------------------


class InfrastructureError(RuntimeError):
    """Raised when an evaluation run experiences systemic transport/5xx failures."""


_TRANSPORT_ERROR_RE = re.compile(
    r"(?:HTTP\s+(?:429|5\d\d)\b|ConnectError|ConnectTimeout|ReadTimeout|WriteTimeout|"
    r"PoolTimeout|TimeoutException|TransportError|RemoteProtocolError|NetworkError|"
    r"Connection refused|Server disconnected)",
    re.IGNORECASE,
)


def is_transport_failure_record(record: Mapping[str, Any]) -> bool:
    """Return True if an evaluation item/trial record failed due to transport/5xx error."""
    if record.get("is_transport_error") is True:
        return True
    err = record.get("error") or record.get("error_detail")
    if isinstance(err, str) and err.strip():
        if _TRANSPORT_ERROR_RE.search(err):
            return True
    return False


def assert_acceptable_transport_error_rate(
    records: Sequence[Mapping[str, Any]],
    *,
    max_error_rate: float = 0.5,
    benchmark: str = "",
) -> dict[str, Any]:
    """Raise `InfrastructureError` if >50% of requests failed with transport/5xx errors.

    Prevents eval runners from writing misleading 0.0-scored "successful" summaries when
    vLLM is down, OOM-crashing, or returning 5xx responses.
    """
    total = len(records)
    if total == 0:
        return {"total": 0, "transport_errors": 0, "transport_error_rate": 0.0}
    failed = sum(1 for r in records if is_transport_failure_record(r))
    rate = failed / float(total)
    if rate > max_error_rate:
        label = benchmark or "eval"
        raise InfrastructureError(
            f"{label}: {failed}/{total} ({rate * 100.0:.1f}%) requests failed with "
            f"transport/5xx errors (> {max_error_rate * 100.0:.0f}% threshold); "
            "aborting without writing summary.json."
        )
    return {
        "total": total,
        "transport_errors": failed,
        "transport_error_rate": round(rate, 6),
    }


def sampling_dict_from_recipe(recipe: Any) -> dict[str, Any]:
    """Extract the complete vLLM sampling config dict from a `ModelRecipe` (or recipe path)."""
    if isinstance(recipe, (str, Path)):
        from recipes.loader import load_recipe

        recipe = load_recipe(recipe)

    sampling = recipe.sampling
    params: dict[str, Any] = dict(sampling.to_request_params())
    params["enable_thinking"] = bool(sampling.enable_thinking)
    send_ctk = bool(getattr(sampling, "send_chat_template_kwargs", True))
    params["send_chat_template_kwargs"] = send_ctk
    if send_ctk:
        ctk = dict(params.get("chat_template_kwargs") or {})
        ctk.setdefault("enable_thinking", bool(sampling.enable_thinking))
        params["chat_template_kwargs"] = ctk
    else:
        params.pop("chat_template_kwargs", None)

    # Preserve optional fields (presence_penalty, max_tokens, extra_body, extra chat_template_kwargs)
    # if specified on the sampling object or in the source recipe YAML.
    for attr in ("presence_penalty", "repetition_penalty", "max_tokens"):
        val = getattr(sampling, attr, None)
        if val is not None and attr not in params:
            params[attr] = val

    source_path = getattr(recipe, "source_path", None)
    if source_path is not None and Path(source_path).is_file():
        import yaml

        raw = yaml.safe_load(Path(source_path).read_text(encoding="utf-8")) or {}
        raw_sampling = raw.get("sampling") if isinstance(raw, dict) else None
        if isinstance(raw_sampling, dict):
            for key in ("presence_penalty", "repetition_penalty", "max_tokens"):
                if raw_sampling.get(key) is not None and key not in params:
                    params[key] = raw_sampling[key]
            if isinstance(raw_sampling.get("chat_template_kwargs"), dict):
                merged_ctk = dict(params.get("chat_template_kwargs") or {})
                merged_ctk.update(raw_sampling["chat_template_kwargs"])
                params["chat_template_kwargs"] = merged_ctk
            if isinstance(raw_sampling.get("extra_body"), dict):
                params["extra_body"] = copy.deepcopy(raw_sampling["extra_body"])

    return params


def load_sampling_from_recipe(recipe_path_or_id: str | Path) -> dict[str, Any]:
    """Load complete sampling configuration from a recipe YAML path or catalog profile_id."""
    return sampling_dict_from_recipe(recipe_path_or_id)


_KNOWN_SAMPLING_KEYS = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "presence_penalty",
        "repetition_penalty",
        "max_tokens",
        "enable_thinking",
        "send_chat_template_kwargs",
        "chat_template_kwargs",
        "extra_body",
    }
)


def _merge_sampling_layer(target: dict[str, Any], layer: Mapping[str, Any]) -> None:
    """Merge a sampling mapping layer into *target*, preserving nested dicts cleanly."""
    if "send_chat_template_kwargs" in layer and isinstance(layer["send_chat_template_kwargs"], bool):
        target["send_chat_template_kwargs"] = layer["send_chat_template_kwargs"]
        if not target["send_chat_template_kwargs"]:
            target["chat_template_kwargs"] = {}
    for k, v in layer.items():
        if v is None or k == "send_chat_template_kwargs":
            continue
        if k == "chat_template_kwargs":
            if isinstance(v, Mapping):
                if target.get("send_chat_template_kwargs", True):
                    ctk = dict(target.get("chat_template_kwargs") or {})
                    ctk.update(v)
                    target["chat_template_kwargs"] = ctk
                if "enable_thinking" in v and isinstance(v["enable_thinking"], bool):
                    target["enable_thinking"] = v["enable_thinking"]
        elif k == "extra_body":
            if isinstance(v, Mapping):
                eb = dict(target.get("extra_body") or {})
                for ek, ev in v.items():
                    if ek == "chat_template_kwargs" and isinstance(ev, Mapping):
                        if target.get("send_chat_template_kwargs", True):
                            ctk = dict(target.get("chat_template_kwargs") or {})
                            ctk.update(ev)
                            target["chat_template_kwargs"] = ctk
                        if "enable_thinking" in ev and isinstance(ev["enable_thinking"], bool):
                            target["enable_thinking"] = ev["enable_thinking"]
                    else:
                        eb[ek] = copy.deepcopy(ev)
                target["extra_body"] = eb
        elif k in _KNOWN_SAMPLING_KEYS:
            target[k] = v
            if k == "enable_thinking" and isinstance(v, bool) and target.get("send_chat_template_kwargs", True):
                ctk = dict(target.get("chat_template_kwargs") or {})
                ctk["enable_thinking"] = v
                target["chat_template_kwargs"] = ctk
        else:
            eb = dict(target.get("extra_body") or {})
            eb[k] = copy.deepcopy(v)
            target["extra_body"] = eb


DEFAULT_THINKING_MAX_TOKENS = 12288


def resolve_sampling_config(
    *,
    recipe: str | Path | None = None,
    sampling_json: str | Mapping[str, Any] | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
    max_tokens: int | None = None,
    enable_thinking: bool | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    extra_body: Mapping[str, Any] | None = None,
    default_temperature: float = 0.6,
    default_max_tokens: int = 4096,
) -> dict[str, Any]:
    """Resolve complete sampling config with precedence: defaults < recipe < sampling_json < explicit args."""
    resolved: dict[str, Any] = {
        "temperature": float(default_temperature),
        "top_p": None,
        "top_k": None,
        "presence_penalty": None,
        "repetition_penalty": None,
        "max_tokens": None,
        "enable_thinking": False,
        "send_chat_template_kwargs": True,
        "chat_template_kwargs": {},
        "extra_body": {},
    }

    if recipe is not None:
        _merge_sampling_layer(resolved, load_sampling_from_recipe(recipe))

    if sampling_json is not None:
        if isinstance(sampling_json, str):
            parsed = json.loads(sampling_json)
            if not isinstance(parsed, dict):
                raise ValueError("--sampling-json must decode to a JSON object")
            _merge_sampling_layer(resolved, parsed)
        elif isinstance(sampling_json, Mapping):
            _merge_sampling_layer(resolved, sampling_json)
        else:
            raise TypeError(f"Unsupported sampling_json type: {type(sampling_json).__name__}")

    explicit_layer: dict[str, Any] = {}
    if temperature is not None:
        explicit_layer["temperature"] = float(temperature)
    if top_p is not None:
        explicit_layer["top_p"] = float(top_p)
    if top_k is not None:
        explicit_layer["top_k"] = int(top_k)
    if presence_penalty is not None:
        explicit_layer["presence_penalty"] = float(presence_penalty)
    if repetition_penalty is not None:
        explicit_layer["repetition_penalty"] = float(repetition_penalty)
    if max_tokens is not None:
        explicit_layer["max_tokens"] = int(max_tokens)
    if enable_thinking is not None:
        explicit_layer["enable_thinking"] = bool(enable_thinking)
    if extra_body is not None:
        explicit_layer["extra_body"] = dict(extra_body)
    if chat_template_kwargs is not None:
        explicit_layer["chat_template_kwargs"] = dict(chat_template_kwargs)

    _merge_sampling_layer(resolved, explicit_layer)

    # Ensure chat_template_kwargs reflects enable_thinking unless tokenizer rejects chat_template_kwargs
    # (e.g. Mistral Tekken tokenizer in vLLM).
    if resolved.get("send_chat_template_kwargs", True):
        ctk = dict(resolved.get("chat_template_kwargs") or {})
        if "enable_thinking" not in ctk:
            ctk["enable_thinking"] = bool(resolved["enable_thinking"])
        resolved["chat_template_kwargs"] = ctk
        resolved["enable_thinking"] = bool(ctk["enable_thinking"])
    else:
        resolved["chat_template_kwargs"] = {}
        resolved["enable_thinking"] = bool(resolved.get("enable_thinking", False))

    # Thinking models routinely spend 4K-10K reasoning tokens on dense architectural blueprints;
    # automatically provision 12288 tokens unless caller/recipe explicitly set max_tokens.
    if resolved.get("max_tokens") is None:
        resolved["max_tokens"] = (
            max(int(default_max_tokens), DEFAULT_THINKING_MAX_TOKENS)
            if resolved["enable_thinking"]
            else int(default_max_tokens)
        )
    else:
        resolved["max_tokens"] = int(resolved["max_tokens"])
    return resolved


def build_sampling_request_fields(resolved: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a resolved sampling config dict into vLLM `/v1/chat/completions` JSON fields."""
    fields: dict[str, Any] = {}
    if resolved.get("temperature") is not None:
        fields["temperature"] = float(resolved["temperature"])
    if resolved.get("max_tokens") is not None:
        fields["max_tokens"] = int(resolved["max_tokens"])
    if resolved.get("top_p") is not None:
        fields["top_p"] = float(resolved["top_p"])
    if resolved.get("top_k") is not None:
        fields["top_k"] = int(resolved["top_k"])
    if resolved.get("presence_penalty") is not None:
        fields["presence_penalty"] = float(resolved["presence_penalty"])
    if resolved.get("repetition_penalty") is not None:
        fields["repetition_penalty"] = float(resolved["repetition_penalty"])

    ctk = dict(resolved.get("chat_template_kwargs") or {})
    eb = resolved.get("extra_body")
    if isinstance(eb, Mapping):
        for k, v in eb.items():
            if k == "chat_template_kwargs" and isinstance(v, Mapping):
                merged = dict(v)
                merged.update(ctk)
                ctk = merged
            else:
                fields[k] = copy.deepcopy(v)

    if ctk:
        fields["chat_template_kwargs"] = ctk
    return fields


def add_sampling_cli_args(parser: argparse.ArgumentParser) -> None:
    """Attach unified recipe & full sampling CLI arguments to an eval runner parser."""
    parser.add_argument(
        "--recipe",
        type=str,
        default=None,
        help="Path to recipe YAML or profile_id to load complete sampling configuration.",
    )
    parser.add_argument(
        "--sampling-json",
        type=str,
        default=None,
        help="JSON object specifying full sampling config (temperature, top_p, top_k, presence_penalty, max_tokens, chat_template_kwargs, extra_body).",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--presence-penalty", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        action="store_true",
        default=None,
        help="Enable thinking mode (`chat_template_kwargs.enable_thinking = true`).",
    )
    parser.add_argument(
        "--no-enable-thinking",
        dest="enable_thinking",
        action="store_false",
        help="Explicitly disable thinking mode (`chat_template_kwargs.enable_thinking = false`).",
    )
    parser.add_argument(
        "--extra-body-json",
        type=str,
        default=None,
        help="Optional JSON object merged into vLLM request body (including chat_template_kwargs).",
    )


def resolve_sampling_from_cli_args(
    args: argparse.Namespace,
    *,
    default_temperature: float = 0.6,
    default_max_tokens: int = 4096,
) -> dict[str, Any]:
    """Resolve complete sampling config from parsed CLI args created with `add_sampling_cli_args`."""
    extra_body: dict[str, Any] | None = None
    raw_extra = getattr(args, "extra_body_json", None)
    if raw_extra:
        parsed_extra = json.loads(raw_extra)
        if not isinstance(parsed_extra, dict):
            raise ValueError("--extra-body-json must decode to a JSON object")
        extra_body = parsed_extra

    return resolve_sampling_config(
        recipe=getattr(args, "recipe", None),
        sampling_json=getattr(args, "sampling_json", None),
        temperature=getattr(args, "temperature", None),
        top_p=getattr(args, "top_p", None),
        top_k=getattr(args, "top_k", None),
        presence_penalty=getattr(args, "presence_penalty", None),
        repetition_penalty=getattr(args, "repetition_penalty", None),
        max_tokens=getattr(args, "max_tokens", None),
        enable_thinking=getattr(args, "enable_thinking", None),
        extra_body=extra_body,
        default_temperature=default_temperature,
        default_max_tokens=default_max_tokens,
    )


# ---------------------------------------------------------------------------
# Async OpenAI-compatible vLLM chat-completions client
# ---------------------------------------------------------------------------


@dataclass
class CompletionResult:
    """Structured result from a single `/v1/chat/completions` call."""

    text: str
    reasoning_content: str | None
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_s: float
    model: str
    raw_usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    is_transport_error: bool = False
    http_status: int | None = None


class VLLMClient:
    """Async OpenAI-compatible vLLM `/v1/chat/completions` client over `httpx`."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        timeout_s: float = 900.0,
        max_concurrency: int = 8,
        max_retries: int = 3,
        retry_backoff_s: float = 1.5,
        default_sampling: Mapping[str, Any] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url = f"{self.base_url}/v1"
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self.default_sampling: dict[str, Any] = copy.deepcopy(dict(default_sampling)) if default_sampling else {}
        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> VLLMClient:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        timeout = httpx.Timeout(self.timeout_s, connect=30.0)
        limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
            limits=limits,
            transport=self._transport,
        )
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("VLLMClient must be used inside `async with VLLMClient(...)`")
        return self._client

    async def health_check(self) -> dict[str, Any]:
        """Query `/v1/models` and return server model list metadata."""
        client = self._require_client()
        resp = await client.get("/models")
        resp.raise_for_status()
        return resp.json()

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        repetition_penalty: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        cache_salt: str | None = None,
        response_format: dict[str, Any] | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> CompletionResult:
        """Execute a single chat-completion call with full sampling params & transport retries."""
        client = self._require_client()
        merged_sampling: dict[str, Any] = {}
        if self.default_sampling:
            _merge_sampling_layer(merged_sampling, self.default_sampling)

        call_layer: dict[str, Any] = {}
        if temperature is not None:
            call_layer["temperature"] = float(temperature)
        elif "temperature" not in merged_sampling:
            call_layer["temperature"] = 0.0
        if max_tokens is not None:
            call_layer["max_tokens"] = int(max_tokens)
        elif "max_tokens" not in merged_sampling:
            call_layer["max_tokens"] = 4096
        if top_p is not None:
            call_layer["top_p"] = float(top_p)
        if top_k is not None:
            call_layer["top_k"] = int(top_k)
        if presence_penalty is not None:
            call_layer["presence_penalty"] = float(presence_penalty)
        if repetition_penalty is not None:
            call_layer["repetition_penalty"] = float(repetition_penalty)
        if extra_body is not None:
            call_layer["extra_body"] = dict(extra_body)
        if chat_template_kwargs is not None:
            call_layer["chat_template_kwargs"] = dict(chat_template_kwargs)

        _merge_sampling_layer(merged_sampling, call_layer)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            **build_sampling_request_fields(merged_sampling),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if cache_salt is not None:
            payload["cache_salt"] = cache_salt
        if response_format is not None:
            payload["response_format"] = response_format

        async with self._sem:
            last_error: str | None = None
            last_is_transport = False
            last_status: int | None = None
            t0 = time.perf_counter()
            for attempt in range(self.max_retries):
                try:
                    t0 = time.perf_counter()
                    resp = await client.post("/chat/completions", json=payload)
                    latency_s = time.perf_counter() - t0
                    last_status = resp.status_code
                    if resp.status_code == 429 or 500 <= resp.status_code < 600:
                        last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                        last_is_transport = True
                        if attempt + 1 < self.max_retries:
                            await asyncio.sleep(self.retry_backoff_s * (2**attempt))
                            continue
                        return CompletionResult(
                            text="",
                            reasoning_content=None,
                            finish_reason="error",
                            prompt_tokens=0,
                            completion_tokens=0,
                            total_tokens=0,
                            latency_s=latency_s,
                            model=self.model,
                            error=last_error,
                            is_transport_error=True,
                            http_status=resp.status_code,
                        )
                    resp.raise_for_status()
                    body = resp.json()
                    choices = body.get("choices") or []
                    if not choices:
                        return CompletionResult(
                            text="",
                            reasoning_content=None,
                            finish_reason="error",
                            prompt_tokens=0,
                            completion_tokens=0,
                            total_tokens=0,
                            latency_s=latency_s,
                            model=body.get("model", self.model),
                            error="Empty choices array in server response",
                            is_transport_error=False,
                            http_status=resp.status_code,
                        )
                    choice = choices[0]
                    msg = choice.get("message") or {}
                    content = msg.get("content")
                    if isinstance(content, list):
                        # Handle segmented content parts if returned by an OpenAI-compatible server.
                        content = "".join(
                            part.get("text", "")
                            for part in content
                            if isinstance(part, dict)
                        )
                    reasoning = msg.get("reasoning_content")
                    if reasoning is None:
                        reasoning = msg.get("reasoning")
                    usage = body.get("usage") or {}
                    return CompletionResult(
                        text=content or "",
                        reasoning_content=reasoning,
                        finish_reason=choice.get("finish_reason"),
                        prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                        completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                        total_tokens=int(usage.get("total_tokens", 0) or 0),
                        latency_s=latency_s,
                        model=body.get("model", self.model),
                        raw_usage=usage,
                        http_status=resp.status_code,
                    )
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    last_is_transport = True
                    last_status = None
                    if attempt + 1 < self.max_retries:
                        await asyncio.sleep(self.retry_backoff_s * (2**attempt))
                        continue
                except httpx.HTTPStatusError as exc:
                    latency_s = time.perf_counter() - t0
                    last_status = exc.response.status_code
                    last_error = f"HTTP {last_status}: {exc.response.text[:300]}"
                    last_is_transport = last_status == 429 or 500 <= last_status < 600
                    break
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    last_error = f"ParseError: {exc}"
                    last_is_transport = False
                    break

            return CompletionResult(
                text="",
                reasoning_content=None,
                finish_reason="error",
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                latency_s=time.perf_counter() - t0,
                model=self.model,
                error=last_error or "Unknown request error",
                is_transport_error=last_is_transport,
                http_status=last_status,
            )


def build_multimodal_messages(
    prompt_text: str,
    image_data_uris: Iterable[str] = (),
    *,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Build standard OpenAI/vLLM multimodal `messages` payload."""
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    uris = list(image_data_uris)
    if not uris:
        messages.append({"role": "user", "content": prompt_text})
    else:
        content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for uri in uris:
            content_parts.append({"type": "image_url", "image_url": {"url": uri}})
        messages.append({"role": "user", "content": content_parts})
    return messages
