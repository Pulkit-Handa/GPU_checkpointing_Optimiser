"""
Online competitive ratio tracker.

Tracks cumulative wasted compute under our adaptive policy and the regret
bound ε(K) = O(sqrt(log(K)/K)) — we don't need the offline-optimal sequence
for this (it's unknowable online anyway), just the empirical waste and the
theoretical bound from the posterior mixing-time result.

Records live in a bounded deque (maxlen=10,000 by default) rather than a
plain list, so cumulative_waste_minutes() only reflects the most recent
`maxlen` records on a long run. If you need the full history, persist
WasteRecords externally (on_decision on the scheduler, or subscribe to
record_checkpoint_cost/record_failure_loss yourself).

Note this is a different surface than
AdaptiveCheckpointScheduler.total_wasted_compute_minutes() — the scheduler
keeps its own unbounded running totals for dashboards/metrics(), while this
class keeps windowed per-event records for the regret bound and for anyone
who wants to export individual events. They'll drift apart on long runs
since one windows and the other doesn't; use the scheduler for a lifetime
total and this for per-event analysis.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict


@dataclass
class WasteRecord:
    step: int
    c_block_minutes: float
    c_io_minutes: float
    progress_lost_minutes: float  # replay cost after a failure

    @property
    def total_minutes(self) -> float:
        return self.c_block_minutes + self.c_io_minutes + self.progress_lost_minutes


class CompetitiveRatioTracker:
    """
    Maintains a running account of wasted compute and the ε(K) regret bound.
    Thread-safe.
    """

    def __init__(self, maxlen: int = 10_000) -> None:
        if maxlen <= 0:
            raise ValueError("maxlen must be positive")
        self._records: Deque[WasteRecord] = deque(maxlen=maxlen)
        self._observation_count: int = 0
        self._lock = threading.Lock()

    def record_checkpoint_cost(
        self,
        step: int,
        c_block_minutes: float,
        c_io_minutes: float,
    ) -> None:
        with self._lock:
            self._records.append(WasteRecord(step, c_block_minutes, c_io_minutes, 0.0))

    def record_failure_loss(self, step: int, progress_lost_minutes: float) -> None:
        with self._lock:
            self._records.append(WasteRecord(step, 0.0, 0.0, progress_lost_minutes))

    def record_observation(self) -> None:
        with self._lock:
            self._observation_count += 1

    def cumulative_waste_minutes(self) -> float:
        with self._lock:
            return sum(r.total_minutes for r in self._records)

    def cumulative_waste_hours(self) -> float:
        return self.cumulative_waste_minutes() / 60.0

    def epsilon_bound(self) -> float:
        """ε(K) upper bound on competitive ratio gap."""
        with self._lock:
            k = self._observation_count
        if k == 0:
            return 1.0
        return min(1.0, math.sqrt(math.log(max(k, 2)) / k))

    def metrics(self) -> Dict[str, float]:
        with self._lock:
            record_count = len(self._records)
        return {
            "cumulative_wasted_compute_hours": self.cumulative_waste_hours(),
            "competitive_ratio_epsilon_bound": self.epsilon_bound(),
            "total_waste_records": float(record_count),
        }
