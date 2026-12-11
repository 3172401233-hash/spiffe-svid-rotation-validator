"""Bounded metrics: latency percentiles and rotation throughput accounting.

Latency samples live in a fixed-capacity ring buffer, so even a long-running
process has a hard memory ceiling for metrics. The collector computes the
rotation SLOs from the same structure: convergence within 3s, steady-state
throughput >= 80% of baseline and P99 latency growth <= 10%.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass


class BoundedRingBuffer:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._data: deque[float] = deque(maxlen=capacity)
        self._lock = threading.RLock()

    @property
    def capacity(self) -> int:
        return self._capacity

    def add(self, sample: float) -> None:
        with self._lock:
            self._data.append(sample)

    def snapshot(self) -> list[float]:
        with self._lock:
            return list(self._data)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


def percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


@dataclass
class ThroughputWindow:
    baseline_rps: float
    observed_rps: float

    @property
    def ratio(self) -> float:
        if self.baseline_rps <= 0:
            return 1.0
        return self.observed_rps / self.baseline_rps

    def meets_slo(self, min_ratio: float = 0.80) -> bool:
        return self.ratio >= min_ratio


@dataclass
class RotationSLO:
    convergence_seconds: float
    convergence_limit_seconds: float
    p99_baseline_ms: float
    p99_rotation_ms: float
    throughput: ThroughputWindow

    @property
    def converges_in_time(self) -> bool:
        return self.convergence_seconds <= self.convergence_limit_seconds

    @property
    def p99_growth_ratio(self) -> float:
        if self.p99_baseline_ms <= 0:
            return 0.0
        return self.p99_rotation_ms / self.p99_baseline_ms

    def p99_meets_slo(self, max_growth: float = 0.10) -> bool:
        return self.p99_growth_ratio <= 1.0 + max_growth

    def all_satisfied(self) -> bool:
        return (
            self.converges_in_time
            and self.p99_meets_slo()
            and self.throughput.meets_slo()
        )


class MetricsCollector:
    def __init__(
        self,
        latency_capacity: int = 10_000,
        convergence_limit_seconds: float = 3.0,
    ) -> None:
        self._latency = BoundedRingBuffer(latency_capacity)
        self._convergence_limit = convergence_limit_seconds
        self._lock = threading.RLock()
        self._rotation_events = 0
        self._last_convergence_seconds: float | None = None

    def record_latency_ms(self, latency_ms: float) -> None:
        self._latency.add(latency_ms)

    def record_rotation(self, convergence_seconds: float) -> None:
        with self._lock:
            self._rotation_events += 1
            self._last_convergence_seconds = convergence_seconds

    def p99_latency_ms(self) -> float:
        return percentile(self._latency.snapshot(), 99.0)

    def evaluate(
        self,
        baseline_p99_ms: float,
        baseline_rps: float,
        observed_rps: float,
    ) -> RotationSLO:
        with self._lock:
            convergence = (
                self._last_convergence_seconds
                if self._last_convergence_seconds is not None
                else float("inf")
            )
        return RotationSLO(
            convergence_seconds=convergence,
            convergence_limit_seconds=self._convergence_limit,
            p99_baseline_ms=baseline_p99_ms,
            p99_rotation_ms=self.p99_latency_ms(),
            throughput=ThroughputWindow(
                baseline_rps=baseline_rps, observed_rps=observed_rps
            ),
        )

    @property
    def rotation_events(self) -> int:
        return self._rotation_events

    @property
    def sample_count(self) -> int:
        return len(self._latency)
