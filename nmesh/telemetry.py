from __future__ import annotations

import json
import math
import os
import statistics
import threading
from dataclasses import dataclass
from pathlib import Path

from nmesh import persist
from nmesh.paths import nmesh_home

COMPARABLE_PROMPT_TOKENS = 1024
"""Real-token ceiling for live samples comparable to the bench reference.

Bench uses a nominal 512-token prefill parameter that tokenises to about 336
real prompt tokens. Live samples through 1024 real tokens measured within 2%
of that rung (0.985 / 0.981), while about 1520 fell 7% and about 2005 fell
12%, outside this host's 6.4% healthy noise band. This is a real token count,
not bench's nominal parameter; the two differ by roughly 1.5x.
"""

@dataclass(frozen=True)
class Sample:
    service: str
    key: str
    decode_tps: float | None
    ttft_s: float | None
    total_s: float
    completion_tokens: int
    at: float
    approximate: bool = True
    prefill_tps: float | None = None
    in_flight: int | None = None
    prompt_tokens: int | None = None


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError("telemetry rate must be a number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("telemetry rate must be a finite non-negative number")
    return result


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise TypeError("telemetry count must be an integer")
    result = int(value)
    if result < 0:
        raise ValueError("telemetry count must be non-negative")
    return result


def _finite_sample(sample: Sample) -> bool:
    rates = (sample.decode_tps, sample.ttft_s, sample.prefill_tps)
    return (
        all(value is None or (math.isfinite(value) and value >= 0)
            for value in rates)
        and math.isfinite(sample.total_s)
        and sample.total_s >= 0
        and math.isfinite(sample.at)
        and sample.at >= 0
        and sample.completion_tokens >= 0
        and (sample.in_flight is None or sample.in_flight >= 0)
        and (sample.prompt_tokens is None or sample.prompt_tokens >= 0)
    )


def _parse_sample(item: object) -> Sample | None:
    if not isinstance(item, dict):
        return None
    try:
        service = item["service"]
        key = item["key"]
        if not isinstance(service, str) or not isinstance(key, str):
            return None
        raw_total = item["total_s"]
        raw_at = item["at"]
        raw_tokens = item["completion_tokens"]
        if (
            isinstance(raw_total, bool)
            or isinstance(raw_at, bool)
            or isinstance(raw_tokens, bool)
        ):
            return None
        total_s = float(raw_total)
        at = float(raw_at)
        completion_tokens = int(raw_tokens)
        if (
            not math.isfinite(total_s)
            or total_s < 0
            or not math.isfinite(at)
            or at < 0
            or completion_tokens < 0
        ):
            return None
        sample = Sample(
            service=service,
            key=key,
            decode_tps=_optional_float(item.get("decode_tps")),
            ttft_s=_optional_float(item.get("ttft_s")),
            total_s=total_s,
            completion_tokens=completion_tokens,
            at=at,
            approximate=bool(item.get("approximate", True)),
            prefill_tps=_optional_float(item.get("prefill_tps")),
            in_flight=_optional_int(item.get("in_flight")),
            prompt_tokens=_optional_int(item.get("prompt_tokens")),
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return sample if _finite_sample(sample) else None


@dataclass(frozen=True)
class OverlayReport:
    values: dict[str, float]
    under_load: int
    off_reference: int
    unknown_depth: int


class Telemetry:
    def __init__(self, path: Path | None = None,
                 max_samples: int = 200) -> None:
        self._path = path
        self.max_samples = max_samples
        self._lock = threading.Lock()
        self._cached: list[Sample] | None = None
        self._cached_stamp: tuple[int, int] | None = None

    @property
    def path(self) -> Path:
        return self._path or nmesh_home() / "telemetry.json"

    def _stamp(self) -> tuple[int, int] | None:
        try:
            stat = self.path.stat()
        except OSError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def _load(self) -> list[Sample]:
        stamp = self._stamp()
        if stamp is not None and stamp == self._cached_stamp and self._cached is not None:
            return list(self._cached)
        loaded = self._read()
        self._cached = loaded
        self._cached_stamp = self._stamp()
        return list(loaded)

    def _read(self) -> list[Sample]:
        payload = persist.read_json_file(self.path)
        if payload is None:
            return []
        if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
            persist._warn(self.path)
            return []
        samples = (_parse_sample(item) for item in payload["samples"])
        return [item for item in samples if item is not None]

    def record(self, sample: Sample) -> None:
        if not _finite_sample(sample):
            return
        with self._lock:
            samples = self._load()
            samples.append(sample)
            by_key: dict[str, list[Sample]] = {}
            for item in samples:
                by_key.setdefault(item.key, []).append(item)
            samples = [item for values in by_key.values() for item in values[-self.max_samples:]]
            payload = json.dumps({"samples": [vars(item) for item in samples]},
                                 ensure_ascii=False)
            temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_text(payload, encoding="utf-8")
                os.replace(temporary, self.path)
                self._cached = list(samples)
                self._cached_stamp = self._stamp()
            except OSError:
                try:
                    temporary.unlink()
                except OSError:
                    pass

    def samples(self) -> list[Sample]:
        with self._lock:
            return self._load()

    @staticmethod
    def _summarize(values: list[Sample]) -> dict[str, float]:
        item: dict[str, float] = {"samples": float(len(values))}
        decode = [value.decode_tps for value in values if value.decode_tps is not None]
        prefill = [value.prefill_tps for value in values if value.prefill_tps is not None]
        ttft = [value.ttft_s for value in values if value.ttft_s is not None]
        total = [value.total_s for value in values]
        if decode:
            item["decode_tps_median"] = statistics.median(decode)
        if prefill:
            item["prefill_tps_median"] = statistics.median(prefill)
        if ttft:
            ordered = sorted(ttft)
            item["ttft_s_median"] = statistics.median(ordered)
            item["ttft_s_p95"] = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
        if total:
            item["total_s_median"] = statistics.median(total)
        return item

    def summary(self) -> dict[str, dict[str, float]]:
        groups: dict[str, list[Sample]] = {}
        for sample in self.samples():
            groups.setdefault(sample.service, []).append(sample)
        return {
            service: self._summarize(values)
            for service, values in groups.items()
        }

    def summary_by_approximate(self) -> dict[str, dict[bool, dict[str, float]]]:
        groups: dict[str, dict[bool, list[Sample]]] = {}
        for sample in self.samples():
            groups.setdefault(sample.service, {}).setdefault(sample.approximate, []).append(sample)
        return {
            service: {
                approximate: self._summarize(values)
                for approximate, values in grouped.items()
            }
            for service, grouped in groups.items()
        }

    def bench_overlay(self, min_samples: int = 5) -> dict[str, float]:
        """Return the single-stream decode overlay.

        One CPU machine measured Qwen2.5-1.5B-Instruct-Q4_K_M at 46.20 tok/s
        alone with N=4, 46.26 tok/s alone with N=8, 36.64 tok/s with 4 requests
        in flight, and 23.30 tok/s with 8 requests in flight, using one
        llama.cpp server, ``-t 8``, ``-np N``, ``-c 4096*N``, ``/completions``,
        ``n_predict=128``, ``temperature=0``, ``top_k=1``, ``cache_prompt=false``,
        and nonce-prefixed prompts. Aggregate server throughput rose while the
        per-request rate fell. This is one model on one CPU machine with
        llama.cpp and does not generalize.
        """
        return self.overlay_report(min_samples).values

    def overlay_report(self, min_samples: int = 5) -> OverlayReport:
        exact: dict[str, list[float]] = {}
        approximate: dict[str, list[float]] = {}
        under_load = 0
        off_reference = 0
        unknown_depth = 0
        for sample in self.samples():
            if sample.decode_tps is not None:
                if sample.in_flight != 1:
                    under_load += 1
                    continue
                if sample.prompt_tokens is None:
                    unknown_depth += 1
                    continue
                if sample.prompt_tokens > COMPARABLE_PROMPT_TOKENS:
                    off_reference += 1
                    continue
                groups = approximate if sample.approximate else exact
                groups.setdefault(sample.key, []).append(sample.decode_tps)
        selected: dict[str, list[float]] = {}
        for key, values in exact.items():
            if len(values) >= min_samples or key not in approximate:
                selected[key] = values
            else:
                selected[key] = approximate[key]
        for key, values in approximate.items():
            selected.setdefault(key, values)
        return OverlayReport(
            values={
                key: statistics.median(values)
                for key, values in selected.items() if len(values) >= min_samples
            },
            under_load=under_load,
            off_reference=off_reference,
            unknown_depth=unknown_depth,
        )


_default = Telemetry()


def record(sample: Sample) -> None:
    _default.record(sample)


def summary() -> dict[str, dict[str, float]]:
    return _default.summary()


def summary_by_approximate() -> dict[str, dict[bool, dict[str, float]]]:
    return _default.summary_by_approximate()


def bench_overlay(min_samples: int = 5) -> dict[str, float]:
    return _default.bench_overlay(min_samples)


def overlay_report(min_samples: int = 5) -> OverlayReport:
    return _default.overlay_report(min_samples)


__all__ = [
    "COMPARABLE_PROMPT_TOKENS",
    "OverlayReport",
    "Sample",
    "Telemetry",
    "bench_overlay",
    "overlay_report",
    "record",
    "summary",
    "summary_by_approximate",
]
