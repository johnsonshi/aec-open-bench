"""Three-layer vLLM performance, SSE streaming, qualification, and telemetry suite."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover - fallback when orjson is absent
    _orjson = None


def json_dumps_bytes(obj: Any, *, indent: bool = False) -> bytes:
    """Serialize an object to UTF-8 JSON bytes using orjson when available."""
    if _orjson is not None:
        opt = _orjson.OPT_INDENT_2 if indent else 0
        return _orjson.dumps(obj, option=opt)
    if indent:
        return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def json_loads(data: bytes | str) -> Any:
    """Parse JSON bytes or string using orjson when available."""
    if _orjson is not None:
        return _orjson.loads(data)
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return json.loads(data)


def write_json_atomic(path: Path, payload: Any, *, indent: bool = True) -> Path:
    """Atomically write and fsync a JSON file using a sibling temporary file (never /tmp)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    raw = json_dumps_bytes(payload, indent=indent)
    if not raw.endswith(b"\n"):
        raw += b"\n"
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


__all__ = ["json_dumps_bytes", "json_loads", "write_json_atomic"]
