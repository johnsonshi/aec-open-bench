"""Background 1 Hz nvidia-smi telemetry collector and post-phase power reducer.

Modeled on Artificial Analysis's `aa-agentperf-local` NVIDIA telemetry pipeline:
  - Queries `utilization.gpu,memory.used,temperature.gpu,power.draw.average,
    clocks.current.graphics,clocks.current.memory` at 1 Hz (1000 ms default).
  - Automatically falls back to `power.draw` on older drivers rejecting `power.draw.average`.
  - Stamps every sample with `time.monotonic_ns()` outside the inference hot loop.
  - Writes `telemetry.jsonl` (header + samples + footer) and reduced `power.json`.
"""

from __future__ import annotations

import csv
import math
import queue
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np

from perf import json_dumps_bytes, json_loads, write_json_atomic

TELEMETRY_VERSION = 2
COLLECTOR_ID = "aec-nvidia-smi-v1"
DEFAULT_INTERVAL_MS = 1000
STOP_CHECK_SECONDS = 0.2
PROCESS_SHUTDOWN_TIMEOUT_SECONDS = 5.0
READ_CHUNK_BYTES = 64 * 1024
MAX_STDERR_BYTES = 4096
NANOSECONDS_PER_MILLISECOND = 1_000_000
NANOSECONDS_PER_SECOND = 1_000_000_000

POWER_FIELD = "power.draw.average"
LEGACY_POWER_FIELD = "power.draw"
INVALID_FIELD_MESSAGE = "is not a valid field"

NVIDIA_FIELDS: tuple[str, ...] = (
    "utilization.gpu",
    "memory.used",
    "temperature.gpu",
    POWER_FIELD,
    "clocks.current.graphics",
    "clocks.current.memory",
)
LEGACY_NVIDIA_FIELDS: tuple[str, ...] = tuple(
    LEGACY_POWER_FIELD if field == POWER_FIELD else field for field in NVIDIA_FIELDS
)
NORMALIZED_FIELDS: tuple[str, ...] = (
    "gpu_utilization_percent",
    "memory_used_mib",
    "temperature_c",
    "power_w",
    "graphics_clock_mhz",
    "memory_clock_mhz",
)
MISSING_VALUES = frozenset(
    {
        "",
        "n/a",
        "[n/a]",
        "not supported",
        "[not supported]",
        "[unknown error]",
        "[insufficient permissions]",
    }
)


@dataclass(frozen=True)
class TelemetrySample:
    """One normalized nvidia-smi sample stamped with monotonic_ns."""

    monotonic_ns: int
    gpu_utilization_percent: float | None = None
    memory_used_mib: float | None = None
    temperature_c: float | None = None
    power_w: float | None = None
    graphics_clock_mhz: float | None = None
    memory_clock_mhz: float | None = None

    @classmethod
    def all_missing(cls, monotonic_ns: int) -> TelemetrySample:
        return cls(monotonic_ns=monotonic_ns)

    @property
    def missing_value_count(self) -> int:
        vals = (
            self.gpu_utilization_percent,
            self.memory_used_mib,
            self.temperature_c,
            self.power_w,
            self.graphics_clock_mhz,
            self.memory_clock_mhz,
        )
        return sum(v is None for v in vals)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "kind": "telemetry_sample",
            "monotonic_ns": self.monotonic_ns,
            "gpu_utilization_percent": self.gpu_utilization_percent,
            "memory_used_mib": self.memory_used_mib,
            "temperature_c": self.temperature_c,
            "power_w": self.power_w,
            "graphics_clock_mhz": self.graphics_clock_mhz,
            "memory_clock_mhz": self.memory_clock_mhz,
        }


@dataclass(frozen=True)
class PowerSummary:
    """Reduced GPU power, energy, and memory metrics for one measured phase."""

    phase_id: str
    duration_s: float
    interval_ms: int
    sample_count: int
    valid_power_samples: int
    mean_power_w: float | None
    p95_power_w: float | None
    max_power_w: float | None
    energy_joules: float | None
    max_memory_mib: float | None
    mean_gpu_util_pct: float | None
    max_temperature_c: float | None
    coverage_ratio: float
    power_field_used: str
    graceful: bool
    failure_code: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_optional_float(raw: str) -> float | None:
    text = raw.strip()
    if text.lower() in MISSING_VALUES:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"non-numeric nvidia-smi field: {text!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"invalid numeric nvidia-smi field: {value!r}")
    return value


def parse_nvidia_csv_line(line: str, *, monotonic_ns: int) -> TelemetrySample:
    """Parse one `nvidia-smi --format=csv,noheader,nounits` row."""
    rows = list(csv.reader((line,)))
    if len(rows) != 1 or len(rows[0]) != len(NVIDIA_FIELDS):
        raise ValueError(f"expected {len(NVIDIA_FIELDS)} CSV columns, got {len(rows[0]) if rows else 0}")
    parsed = tuple(_parse_optional_float(cell) for cell in rows[0])
    if parsed[0] is not None and parsed[0] > 100.0:
        raise ValueError(f"gpu utilization exceeds 100%: {parsed[0]}")
    return TelemetrySample(
        monotonic_ns=monotonic_ns,
        gpu_utilization_percent=parsed[0],
        memory_used_mib=parsed[1],
        temperature_c=parsed[2],
        power_w=parsed[3],
        graphics_clock_mhz=parsed[4],
        memory_clock_mhz=parsed[5],
    )


def build_nvidia_smi_command(
    fields: tuple[str, ...],
    *,
    device_ordinal: int = 0,
    interval_ms: int = DEFAULT_INTERVAL_MS,
    executable: str = "nvidia-smi",
) -> list[str]:
    """Return the allowlisted nvidia-smi streaming query command."""
    return [
        executable,
        f"--id={device_ordinal}",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
        f"--loop-ms={interval_ms}",
    ]


def _rejected_power_query(stderr_text: str) -> bool:
    low = stderr_text.lower()
    return POWER_FIELD in low or INVALID_FIELD_MESSAGE in low


def _read_pipe(stream: IO[bytes], deliver: Callable[[bytes], None]) -> None:
    with stream:
        try:
            while chunk := stream.read(READ_CHUNK_BYTES):
                deliver(chunk)
        finally:
            deliver(b"")


def _stream_lines(stdout_chunks: queue.Queue[bytes], stop_event: threading.Event) -> Iterator[str]:
    pending = bytearray()
    while True:
        if stop_event.is_set():
            return
        try:
            chunk = stdout_chunks.get(timeout=STOP_CHECK_SECONDS)
        except queue.Empty:
            continue
        if not chunk:
            break
        pending.extend(chunk)
        while (idx := pending.find(b"\n")) >= 0:
            line = bytes(pending[:idx])
            del pending[: idx + 1]
            yield line.decode("utf-8", errors="replace")
    if pending:
        yield bytes(pending).decode("utf-8", errors="replace")


def _finish_process(proc: subprocess.Popen[bytes], intentional_stop: bool) -> int:
    if proc.poll() is None and intentional_stop:
        proc.terminate()
    try:
        return proc.wait(timeout=PROCESS_SHUTDOWN_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.wait(timeout=PROCESS_SHUTDOWN_TIMEOUT_SECONDS)


def _coverage_ratio(
    valid_timestamps_ns: Sequence[int],
    *,
    start_ns: int,
    end_ns: int,
    interval_ms: int,
) -> float:
    duration_ns = end_ns - start_ns
    if duration_ns <= 0 or not valid_timestamps_ns:
        return 0.0
    half_ns = (interval_ms * NANOSECONDS_PER_MILLISECOND) // 2
    windows = sorted(
        (max(start_ns, ts - half_ns), min(end_ns, ts + half_ns))
        for ts in valid_timestamps_ns
        if ts + half_ns > start_ns and ts - half_ns < end_ns
    )
    if not windows:
        return 0.0
    covered_ns = 0
    cur_start, cur_end = windows[0]
    for w_start, w_end in windows[1:]:
        if w_start <= cur_end:
            cur_end = max(cur_end, w_end)
        else:
            covered_ns += cur_end - cur_start
            cur_start, cur_end = w_start, w_end
    covered_ns += cur_end - cur_start
    return min(1.0, max(0.0, covered_ns / duration_ns))


def _trapezoidal_mean_and_integral(
    points: Sequence[tuple[int, float]],
    *,
    start_ns: int,
    end_ns: int,
    max_gap_ns: int,
) -> tuple[float | None, float | None]:
    """Integrate (monotonic_ns, value) over [start_ns, end_ns] via linear interpolation."""
    if len(points) < 2 or end_ns <= start_ns:
        return None, None
    area_val_ns = 0.0
    integrated_ns = 0
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t1 <= t0 or (t1 - t0) > max_gap_ns:
            continue
        seg_start = max(start_ns, t0)
        seg_end = min(end_ns, t1)
        if seg_end <= seg_start:
            continue
        frac0 = (seg_start - t0) / (t1 - t0)
        frac1 = (seg_end - t0) / (t1 - t0)
        val0 = v0 + frac0 * (v1 - v0)
        val1 = v0 + frac1 * (v1 - v0)
        dt = seg_end - seg_start
        area_val_ns += 0.5 * (val0 + val1) * dt
        integrated_ns += dt
    if integrated_ns <= 0:
        return None, None
    return area_val_ns / integrated_ns, area_val_ns / NANOSECONDS_PER_SECOND


def reduce_telemetry_samples(
    samples: Sequence[TelemetrySample],
    *,
    start_ns: int | None = None,
    end_ns: int | None = None,
    interval_ms: int = DEFAULT_INTERVAL_MS,
    phase_id: str = "measured",
    power_field_used: str = POWER_FIELD,
    graceful: bool = True,
    failure_code: str | None = None,
) -> PowerSummary:
    """Reduce TelemetrySample records over [start_ns, end_ns] into a PowerSummary."""
    ordered = sorted(samples, key=lambda s: s.monotonic_ns)
    if start_ns is None:
        start_ns = ordered[0].monotonic_ns if ordered else 0
    if end_ns is None:
        end_ns = ordered[-1].monotonic_ns if ordered else start_ns
    if end_ns <= start_ns and ordered:
        end_ns = start_ns + interval_ms * NANOSECONDS_PER_MILLISECOND
    duration_s = max(0.0, (end_ns - start_ns) / NANOSECONDS_PER_SECOND)

    in_phase = [s for s in ordered if start_ns <= s.monotonic_ns <= end_ns]
    valid_power_all = [(s.monotonic_ns, s.power_w) for s in ordered if s.power_w is not None]
    valid_power_in_phase = [s.power_w for s in in_phase if s.power_w is not None]
    valid_mem_in_phase = [s.memory_used_mib for s in in_phase if s.memory_used_mib is not None]
    valid_util_in_phase = [s.gpu_utilization_percent for s in in_phase if s.gpu_utilization_percent is not None]
    valid_temp_in_phase = [s.temperature_c for s in in_phase if s.temperature_c is not None]

    max_gap_ns = max(3 * interval_ms * NANOSECONDS_PER_MILLISECOND, NANOSECONDS_PER_SECOND)
    tw_mean, energy_j = _trapezoidal_mean_and_integral(
        valid_power_all,
        start_ns=start_ns,
        end_ns=end_ns,
        max_gap_ns=max_gap_ns,
    )

    if valid_power_in_phase:
        arr = np.asarray(valid_power_in_phase, dtype=np.float64)
        mean_power = float(tw_mean) if tw_mean is not None else float(np.mean(arr))
        p95_power = float(np.percentile(arr, 95))
        max_power = float(np.max(arr))
        if energy_j is None and duration_s > 0.0:
            energy_j = mean_power * duration_s
    elif tw_mean is not None:
        mean_power = float(tw_mean)
        p95_power = float(tw_mean)
        max_power = float(tw_mean)
    else:
        mean_power = None
        p95_power = None
        max_power = None

    cov = _coverage_ratio(
        [ts for ts, _ in valid_power_all],
        start_ns=start_ns,
        end_ns=end_ns,
        interval_ms=interval_ms,
    )

    return PowerSummary(
        phase_id=phase_id,
        duration_s=duration_s,
        interval_ms=interval_ms,
        sample_count=len(in_phase),
        valid_power_samples=len(valid_power_in_phase),
        mean_power_w=mean_power,
        p95_power_w=p95_power,
        max_power_w=max_power,
        energy_joules=energy_j,
        max_memory_mib=float(max(valid_mem_in_phase)) if valid_mem_in_phase else None,
        mean_gpu_util_pct=float(np.mean(valid_util_in_phase)) if valid_util_in_phase else None,
        max_temperature_c=float(max(valid_temp_in_phase)) if valid_temp_in_phase else None,
        coverage_ratio=cov,
        power_field_used=power_field_used,
        graceful=graceful,
        failure_code=failure_code,
    )


def load_telemetry_jsonl(path: Path) -> tuple[dict[str, Any], list[TelemetrySample], dict[str, Any] | None]:
    """Read a telemetry.jsonl written by NvidiaTelemetryCollector."""
    lines = [ln for ln in path.read_bytes().splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"telemetry file is empty: {path}")
    header = json_loads(lines[0])
    if not isinstance(header, dict) or header.get("kind") != "telemetry_header":
        raise ValueError(f"missing telemetry_header in {path}")
    samples: list[TelemetrySample] = []
    footer: dict[str, Any] | None = None
    for raw_line in lines[1:]:
        rec = json_loads(raw_line)
        kind = rec.get("kind")
        if kind == "telemetry_sample":
            samples.append(
                TelemetrySample(
                    monotonic_ns=int(rec["monotonic_ns"]),
                    gpu_utilization_percent=rec.get("gpu_utilization_percent"),
                    memory_used_mib=rec.get("memory_used_mib"),
                    temperature_c=rec.get("temperature_c"),
                    power_w=rec.get("power_w"),
                    graphics_clock_mhz=rec.get("graphics_clock_mhz"),
                    memory_clock_mhz=rec.get("memory_clock_mhz"),
                )
            )
        elif kind == "telemetry_footer":
            footer = rec
    return header, samples, footer


class NvidiaTelemetryCollector:
    """Background 1 Hz nvidia-smi collector writing telemetry.jsonl and power.json."""

    def __init__(
        self,
        output_path: Path,
        *,
        device_ordinal: int = 0,
        interval_ms: int = DEFAULT_INTERVAL_MS,
        executable: str = "nvidia-smi",
        command_builder: Callable[[tuple[str, ...]], Sequence[str]] | None = None,
        run_id: str | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.device_ordinal = device_ordinal
        self.interval_ms = interval_ms
        self.executable = executable
        self.command_builder = command_builder
        self.run_id = run_id

        self._stop_event = threading.Event()
        self._first_sample_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._samples: list[TelemetrySample] = []
        self._unparseable_lines = 0
        self._missing_values = 0
        self._power_field_used = POWER_FIELD
        self._graceful = False
        self._failure_code: str | None = None
        self._started_ns: int | None = None
        self._stopped_ns: int | None = None

    @property
    def samples(self) -> list[TelemetrySample]:
        with self._lock:
            return list(self._samples)

    @property
    def power_field_used(self) -> str:
        return self._power_field_used

    @property
    def graceful(self) -> bool:
        return self._graceful

    @property
    def failure_code(self) -> str | None:
        return self._failure_code

    def _build_cmd(self, fields: tuple[str, ...]) -> list[str]:
        if self.command_builder is not None:
            return list(self.command_builder(fields))
        return build_nvidia_smi_command(
            fields,
            device_ordinal=self.device_ordinal,
            interval_ms=self.interval_ms,
            executable=self.executable,
        )

    def _run_attempt(
        self,
        fields: tuple[str, ...],
        handle: IO[bytes],
    ) -> tuple[int, int, int, str | None, bool]:
        cmd = self._build_cmd(fields)
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError:
            return 0, 0, 0, "collector_start_failed", False

        if proc.stdout is None or proc.stderr is None:
            _finish_process(proc, intentional_stop=True)
            return 0, 0, 0, "collector_pipe_failed", False

        stdout_chunks: queue.Queue[bytes] = queue.Queue()
        stderr_buf = bytearray()

        def keep_stderr(chunk: bytes) -> None:
            if len(stderr_buf) < MAX_STDERR_BYTES:
                stderr_buf.extend(chunk[: MAX_STDERR_BYTES - len(stderr_buf)])

        readers = (
            threading.Thread(target=_read_pipe, args=(proc.stdout, stdout_chunks.put), daemon=True),
            threading.Thread(target=_read_pipe, args=(proc.stderr, keep_stderr), daemon=True),
        )
        for reader in readers:
            reader.start()

        sample_count = 0
        missing_count = 0
        unparseable_count = 0
        last_ns = 0
        power_na_fallback = False

        try:
            for line in _stream_lines(stdout_chunks, self._stop_event):
                if not line or line.isspace():
                    continue
                now_ns = max(time.monotonic_ns(), last_ns + 1)
                try:
                    sample = parse_nvidia_csv_line(line, monotonic_ns=now_ns)
                except ValueError:
                    unparseable_count += 1
                    sample = TelemetrySample.all_missing(now_ns)
                # On NVIDIA A100 PCIe (driver 580+), power.draw.average is accepted as a valid
                # query field name but reports [N/A] on every sample while power.draw reports Watts.
                if (
                    sample_count == 0
                    and fields == NVIDIA_FIELDS
                    and sample.power_w is None
                    and (
                        sample.gpu_utilization_percent is not None
                        or sample.memory_used_mib is not None
                        or sample.temperature_c is not None
                    )
                ):
                    power_na_fallback = True
                    break
                last_ns = now_ns
                with self._lock:
                    self._samples.append(sample)
                handle.write(json_dumps_bytes(sample.to_json_dict()) + b"\n")
                handle.flush()
                sample_count += 1
                missing_count += sample.missing_value_count
                if not self._first_sample_event.is_set():
                    self._first_sample_event.set()
            intentional = self._stop_event.is_set() or power_na_fallback
            exit_code = _finish_process(proc, intentional_stop=intentional)
        except BaseException:
            _finish_process(proc, intentional_stop=True)
            raise
        finally:
            for reader in readers:
                reader.join(timeout=STOP_CHECK_SECONDS)

        stderr_text = bytes(stderr_buf).decode("utf-8", errors="replace")
        rejected = power_na_fallback or (
            sample_count == 0 and exit_code != 0 and _rejected_power_query(stderr_text)
        )
        failure_code = None if (self._stop_event.is_set() or exit_code == 0 or power_na_fallback) else "collector_process_failed"
        return sample_count, missing_count, unparseable_count, failure_code, rejected

    def _worker(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        header = {
            "kind": "telemetry_header",
            "version": TELEMETRY_VERSION,
            "collector_id": COLLECTOR_ID,
            "run_id": self.run_id,
            "device_ordinal": self.device_ordinal,
            "requested_interval_ms": self.interval_ms,
            "fields": list(NORMALIZED_FIELDS),
        }
        with open(self.output_path, "wb") as handle:
            handle.write(json_dumps_bytes(header) + b"\n")
            handle.flush()

            self._power_field_used = POWER_FIELD
            count, missing, unparseable, failure_code, rejected = self._run_attempt(NVIDIA_FIELDS, handle)
            if rejected and not self._stop_event.is_set():
                self._power_field_used = LEGACY_POWER_FIELD
                count, missing, unparseable, failure_code, _ = self._run_attempt(LEGACY_NVIDIA_FIELDS, handle)

            parsed_count = count - unparseable
            if parsed_count == 0 and failure_code is None:
                failure_code = "no_samples"
            graceful = failure_code is None and parsed_count > 0
            self._unparseable_lines = unparseable
            self._missing_values = missing
            self._graceful = graceful
            self._failure_code = failure_code

            footer = {
                "kind": "telemetry_footer",
                "sample_count": count,
                "missing_value_count": missing,
                "unparseable_line_count": unparseable,
                "power_field_used": self._power_field_used,
                "graceful": graceful,
                "failure_code": failure_code,
            }
            handle.write(json_dumps_bytes(footer) + b"\n")
            handle.flush()

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("NvidiaTelemetryCollector already started")
        self._started_ns = time.monotonic_ns()
        self._thread = threading.Thread(target=self._worker, name="nvidia-telemetry", daemon=True)
        self._thread.start()

    def wait_for_first_sample(self, timeout_s: float = 5.0) -> bool:
        return self._first_sample_event.wait(timeout=timeout_s)

    def stop(self, join_timeout_s: float = 10.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=join_timeout_s)
        self._stopped_ns = time.monotonic_ns()

    def reduce(
        self,
        *,
        start_ns: int | None = None,
        end_ns: int | None = None,
        phase_id: str = "measured",
    ) -> PowerSummary:
        return reduce_telemetry_samples(
            self.samples,
            start_ns=start_ns if start_ns is not None else self._started_ns,
            end_ns=end_ns if end_ns is not None else self._stopped_ns,
            interval_ms=self.interval_ms,
            phase_id=phase_id,
            power_field_used=self._power_field_used,
            graceful=self._graceful,
            failure_code=self._failure_code,
        )

    def write_power_json(
        self,
        power_path: Path,
        *,
        start_ns: int | None = None,
        end_ns: int | None = None,
        phase_id: str = "measured",
        phases: Sequence[PowerSummary] | None = None,
    ) -> PowerSummary:
        overall = self.reduce(start_ns=start_ns, end_ns=end_ns, phase_id=phase_id)
        payload = overall.to_json_dict()
        payload["telemetry_file"] = self.output_path.name
        if phases is not None:
            payload["phases"] = [p.to_json_dict() for p in phases]
        write_json_atomic(power_path, payload, indent=True)
        return overall

    def __enter__(self) -> NvidiaTelemetryCollector:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
