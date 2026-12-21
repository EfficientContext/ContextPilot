"""Zero-dependency thread-safe telemetry, latency percentiles, and health reporting."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Tuple


class HealthStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass(frozen=True)
class HealthReport:
    status: HealthStatus
    uptime_seconds: float
    components: Dict[str, Dict[str, Any]]
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "uptime_seconds": round(self.uptime_seconds, 3),
            "components": self.components,
            "warnings": list(self.warnings),
        }


class LatencyReservoir:
    """Thread-safe bounded ring buffer for exact recent latency percentiles."""

    def __init__(self, max_samples: int = 2048) -> None:
        self._samples: Deque[float] = deque(maxlen=max_samples)
        self._count: int = 0
        self._sum_ms: float = 0.0
        self._max_ms: float = 0.0
        self._lock = threading.Lock()

    def observe(self, duration_ms: float) -> None:
        val = max(0.0, float(duration_ms))
        with self._lock:
            self._samples.append(val)
            self._count += 1
            self._sum_ms += val
            if val > self._max_ms:
                self._max_ms = val

    def summary(self) -> Dict[str, float]:
        with self._lock:
            if not self._samples:
                return {
                    "count": 0,
                    "mean_ms": 0.0,
                    "p50_ms": 0.0,
                    "p95_ms": 0.0,
                    "p99_ms": 0.0,
                    "max_ms": 0.0,
                }
            ordered = sorted(self._samples)
            n = len(ordered)

            def _pct(p: float) -> float:
                idx = min(n - 1, max(0, int(math.ceil(p * n)) - 1))
                return round(ordered[idx], 4)

            return {
                "count": self._count,
                "mean_ms": round(self._sum_ms / self._count, 4),
                "p50_ms": _pct(0.50),
                "p95_ms": _pct(0.95),
                "p99_ms": _pct(0.99),
                "max_ms": round(self._max_ms, 4),
            }


class MetricsRegistry:
    """Thread-safe counters, gauges, and bounded latency reservoirs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._counters: Dict[str, int] = {}
        self._gauges: Dict[str, float] = {}
        self._latencies: Dict[str, LatencyReservoir] = {}
        self._created_at = time.monotonic()

    @property
    def uptime_seconds(self) -> float:
        return time.monotonic() - self._created_at

    def inc(self, name: str, amount: int = 1) -> int:
        with self._lock:
            val = self._counters.get(name, 0) + amount
            self._counters[name] = val
            return val

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = float(value)

    def observe_latency(self, name: str, duration_ms: float) -> None:
        with self._lock:
            res = self._latencies.get(name)
            if res is None:
                res = LatencyReservoir()
                self._latencies[name] = res
        res.observe(duration_ms)

    def get_counter(self, name: str) -> int:
        with self._lock:
            return self._counters.get(name, 0)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "uptime_seconds": round(self.uptime_seconds, 3),
                "counters": dict(self._counters),
                "gauges": {k: round(v, 4) for k, v in self._gauges.items()},
                "latencies_ms": {k: v.summary() for k, v in self._latencies.items()},
            }

    def to_prometheus(self, prefix: str = "contextpilot_v1") -> str:
        snap = self.snapshot()
        lines: List[str] = []
        for k, v in sorted(snap["counters"].items()):
            metric = f"{prefix}_{k}"
            lines.append(f"# TYPE {metric} counter")
            lines.append(f"{metric} {v}")
        for k, v in sorted(snap["gauges"].items()):
            metric = f"{prefix}_{k}"
            lines.append(f"# TYPE {metric} gauge")
            lines.append(f"{metric} {v}")
        for k, stats in sorted(snap["latencies_ms"].items()):
            metric = f"{prefix}_{k}_ms"
            lines.append(f"# TYPE {metric} summary")
            lines.append(f'{metric}{{quantile="0.5"}} {stats["p50_ms"]}')
            lines.append(f'{metric}{{quantile="0.95"}} {stats["p95_ms"]}')
            lines.append(f'{metric}{{quantile="0.99"}} {stats["p99_ms"]}')
            lines.append(f"{metric}_count {stats['count']}")
        return "\n".join(lines) + ("\n" if lines else "")

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._latencies.clear()
