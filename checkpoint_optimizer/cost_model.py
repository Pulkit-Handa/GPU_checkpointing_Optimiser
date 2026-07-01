"""
Empirical checkpoint cost model.

Measures two cost components at every checkpoint:
  C_block — GPU blocking time (synchronous state-copy, GPU → CPU pinned RAM).
  C_io    — Background I/O congestion cost (slowdown on subsequent training steps
             caused by the async write competing for CPU/network bandwidth).

Total cost for the Daly formula: C = C_block + C_io  (both in minutes).

Thread safety: all mutable timing state (_block_start, _block_end, and the
rolling sample window) is guarded by self._lock. Background I/O-congestion
measurement threads are cancellable via close() so that a process shutting
down mid-measurement does not leave dangling daemon threads sleeping on a
partially torn-down object.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

logger = logging.getLogger(__name__)

# Default fallback constants (conservative, for a 70B-scale model)
_DEFAULT_C_BLOCK_SECONDS = 30.0
_DEFAULT_C_IO_SECONDS = 45.0


@dataclass
class CheckpointCostSample:
    timestamp: float
    c_block_seconds: float
    c_io_seconds: float

    @property
    def total_seconds(self) -> float:
        return self.c_block_seconds + self.c_io_seconds

    @property
    def total_minutes(self) -> float:
        return self.total_seconds / 60.0


class StepLatencyTracker:
    """
    Tracks per-step training latencies so we can isolate the I/O
    congestion penalty in the N steps following a checkpoint.
    """

    def __init__(self, baseline_window: int = 50, io_steps: int = 10) -> None:
        self._baseline_window = baseline_window
        self._io_steps = io_steps

        self._baseline_latencies: Deque[float] = deque(maxlen=baseline_window)
        self._post_ckpt_latencies: Deque[float] = deque(maxlen=io_steps)

        self._step_start: Optional[float] = None
        self._steps_until_baseline: int = 0  # steps to skip after checkpoint
        self._collecting_post_ckpt: int = 0  # remaining post-ckpt steps
        self._lock = threading.Lock()

    def step_start(self) -> None:
        with self._lock:
            self._step_start = time.perf_counter()

    def step_end(self) -> None:
        with self._lock:
            if self._step_start is None:
                return
            elapsed = time.perf_counter() - self._step_start
            self._step_start = None

            if self._collecting_post_ckpt > 0:
                self._post_ckpt_latencies.append(elapsed)
                self._collecting_post_ckpt -= 1
            elif self._steps_until_baseline <= 0:
                self._baseline_latencies.append(elapsed)
            else:
                self._steps_until_baseline -= 1

    def notify_checkpoint_written(self) -> None:
        """Call immediately after an async write begins."""
        with self._lock:
            self._post_ckpt_latencies.clear()
            self._collecting_post_ckpt = self._io_steps
            # Skip a few steps before resuming baseline tracking
            self._steps_until_baseline = self._io_steps + 2

    def baseline_step_seconds(self) -> Optional[float]:
        with self._lock:
            if len(self._baseline_latencies) < 5:
                return None
            return float(sorted(self._baseline_latencies)[len(self._baseline_latencies) // 2])

    def post_ckpt_mean_step_seconds(self) -> Optional[float]:
        with self._lock:
            if len(self._post_ckpt_latencies) < 3:
                return None
            return float(sum(self._post_ckpt_latencies) / len(self._post_ckpt_latencies))

    def io_congestion_seconds(self) -> float:
        """
        Estimated C_io: total extra latency over the io_steps window due to I/O.
        Returns 0.0 if insufficient data.
        """
        baseline = self.baseline_step_seconds()
        post = self.post_ckpt_mean_step_seconds()
        if baseline is None or post is None:
            return 0.0
        congestion_per_step = max(0.0, post - baseline)
        return congestion_per_step * self._io_steps


class CheckpointCostModel:
    """
    Maintains rolling estimates of C_block and C_io over recent checkpoints.

    Usage:
        ctx = model.begin_block_timing()
        # ... perform GPU → CPU state copy ...
        model.end_block_timing()
        # ... kick off async storage write ...
        model.notify_write_started()

        # After N training steps:
        cost = model.total_cost_minutes()

        # On shutdown:
        model.close()
    """

    def __init__(
        self,
        measurement_window: int = 5,
        io_steps: int = 10,
    ) -> None:
        self._window = measurement_window
        self._io_steps = io_steps
        self._samples: Deque[CheckpointCostSample] = deque(maxlen=measurement_window)
        self._step_tracker = StepLatencyTracker(baseline_window=100, io_steps=io_steps)
        self._lock = threading.Lock()

        # Mutable timing state for the in-progress checkpoint.
        # Guarded by self._lock (fix for race condition between concurrent
        # begin/end/notify calls racing each other).
        self._block_start: Optional[float] = None
        self._block_end: Optional[float] = None

        # Cancellation event for background I/O-measurement threads, so
        # they don't keep sleeping/writing after the model (or the process)
        # is being torn down.
        self._stop_event = threading.Event()
        self._pending_threads: list[threading.Thread] = []

    # Step latency hooks (call every training step)

    def step_start(self) -> None:
        self._step_tracker.step_start()

    def step_end(self) -> None:
        self._step_tracker.step_end()

    # Checkpoint timing hooks

    def begin_block_timing(self) -> None:
        """Call immediately before the GPU→CPU state copy begins."""
        with self._lock:
            self._block_start = time.perf_counter()

    def end_block_timing(self) -> None:
        """Call immediately after the GPU→CPU state copy completes."""
        with self._lock:
            if self._block_start is None:
                logger.warning("end_block_timing called without begin_block_timing")
                return
            self._block_end = time.perf_counter()

    def notify_write_started(self) -> None:
        """
        Call after the async storage write thread is launched.
        Records the C_block sample and starts tracking C_io.
        """
        with self._lock:
            if self._block_start is None or self._block_end is None:
                c_block = _DEFAULT_C_BLOCK_SECONDS
            else:
                c_block = self._block_end - self._block_start
            self._block_start = None
            self._block_end = None

        self._step_tracker.notify_checkpoint_written()

        # C_io will be measured over next io_steps steps; schedule a deferred sample
        def _record_io_cost() -> None:
            # Sleep long enough for io_steps to complete (rough estimate).
            # Use the cancellable stop_event instead of time.sleep() so
            # close() can wake this thread up immediately on shutdown
            # rather than leaving it dangling for up to io_steps * 1.5s.
            cancelled = self._stop_event.wait(timeout=max(5.0, self._io_steps * 1.5))
            if cancelled:
                logger.debug("I/O cost measurement cancelled by close().")
            else:
                c_io = self._step_tracker.io_congestion_seconds()
                sample = CheckpointCostSample(
                    timestamp=time.time(),
                    c_block_seconds=c_block,
                    c_io_seconds=c_io,
                )
                with self._lock:
                    self._samples.append(sample)
                logger.debug(
                    "Cost sample: C_block=%.1fs, C_io=%.1fs, total=%.1fs",
                    c_block,
                    c_io,
                    sample.total_seconds,
                )
            # Remove self from the pending list so the list doesn't grow
            # unboundedly over a long training run (one entry per checkpoint).
            with self._lock:
                try:
                    self._pending_threads.remove(threading.current_thread())
                except ValueError:
                    pass  # already removed by close()

        t = threading.Thread(target=_record_io_cost, daemon=True)
        with self._lock:
            self._pending_threads.append(t)
        t.start()

    def close(self, join_timeout: float = 5.0) -> None:
        """
        Cancel any in-flight I/O-cost measurement threads and release
        resources. Safe to call multiple times. Call this when shutting
        down the training process or when the model is no longer needed.
        """
        self._stop_event.set()
        with self._lock:
            threads = list(self._pending_threads)
            self._pending_threads.clear()
        for t in threads:
            t.join(timeout=join_timeout)

    # Cost accessors

    def c_block_seconds(self) -> float:
        """Rolling mean of C_block over recent checkpoints."""
        with self._lock:
            if not self._samples:
                return _DEFAULT_C_BLOCK_SECONDS
            return float(sum(s.c_block_seconds for s in self._samples) / len(self._samples))

    def c_io_seconds(self) -> float:
        """Rolling mean of C_io over recent checkpoints."""
        with self._lock:
            if not self._samples:
                return _DEFAULT_C_IO_SECONDS
            return float(sum(s.c_io_seconds for s in self._samples) / len(self._samples))

    def total_cost_seconds(self) -> float:
        return self.c_block_seconds() + self.c_io_seconds()

    def total_cost_minutes(self) -> float:
        return self.total_cost_seconds() / 60.0

    def sample_count(self) -> int:
        with self._lock:
            return len(self._samples)

    def metrics(self) -> Dict[str, float]:
        return {
            "checkpoint_cost_block_seconds": self.c_block_seconds(),
            "checkpoint_cost_io_seconds": self.c_io_seconds(),
            "checkpoint_cost_total_seconds": self.total_cost_seconds(),
            "checkpoint_cost_sample_count": float(self.sample_count()),
            "step_baseline_latency_ms": (
                (self._step_tracker.baseline_step_seconds() or 0.0) * 1000
            ),
        }
