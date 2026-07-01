"""
Adaptive checkpoint scheduler.

Implements the extended Daly formula:

    I*(t) = sqrt(2·C / λ(t))

where:
  C    = C_block + C_io  (empirical, in minutes)
  λ(t) = E[λ | telemetry, history]  (Bayesian posterior mean, failures/minute)

Hard bounds enforce:
  I*(t) ∈ [min_interval_minutes, max_interval_minutes]

The floor accounts for sudden-death failures invisible to telemetry.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional

from .bayesian_estimator import BayesianFailureEstimator
from .cost_model import CheckpointCostModel

# Type alias for an injectable monotonic clock. Defaults to time.monotonic
# in production. Tests and fast-forward simulations (which compress hours
# of simulated training into milliseconds of wall-clock execution) can
# inject a fake clock instead, since elapsed-time comparisons against
# real wall-clock time would otherwise never reach min_interval_minutes.
ClockFn = Callable[[], float]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScheduleDecision:
    """Immutable record of a scheduling decision at a given step."""

    step: int
    should_checkpoint: bool
    optimal_interval_minutes: float
    lambda_estimate: float  # failures/hour
    c_total_minutes: float
    time_since_last_checkpoint_minutes: float
    reason: str  # human-readable justification


class AdaptiveCheckpointScheduler:
    """
    Decides when to checkpoint based on the current failure rate posterior
    and empirically measured checkpoint cost.

    Thread-safe.

    Elapsed time since the last checkpoint is measured against an
    injectable monotonic clock (``clock`` constructor arg, defaults to
    ``time.monotonic``). Production code should leave this at its default;
    tests and fast-forward simulations that compress hours of simulated
    training into milliseconds of real execution should inject a fake/
    advanceable clock instead — otherwise elapsed_minutes is computed from
    real wall-clock time and a checkpoint may never appear to be due.
    """

    def __init__(
        self,
        estimator: BayesianFailureEstimator,
        cost_model: CheckpointCostModel,
        min_interval_minutes: float = 5.0,
        max_interval_minutes: float = 120.0,
        on_decision: Optional[Callable[[ScheduleDecision], None]] = None,
        clock: ClockFn = time.monotonic,
    ) -> None:
        """
        Args:
            estimator:             Bayesian λ(t) estimator.
            cost_model:            Empirical C_block + C_io tracker.
            min_interval_minutes:  Hard lower bound on checkpoint interval.
            max_interval_minutes:  Hard upper bound (sudden-death safety floor).
            on_decision:           Optional callback invoked on every ScheduleDecision.
            clock:                 Source of monotonic time, in seconds. Defaults to
                                    time.monotonic. Override with a fake/advanceable
                                    clock for deterministic unit tests or fast-forward
                                    Monte Carlo simulations — using real wall-clock
                                    time there would mean elapsed_minutes never
                                    reaches min_interval_minutes within the test's
                                    actual runtime.
        """
        if min_interval_minutes <= 0:
            raise ValueError("min_interval_minutes must be positive")
        if max_interval_minutes < min_interval_minutes:
            raise ValueError("max_interval_minutes must be >= min_interval_minutes")

        self._estimator = estimator
        self._cost_model = cost_model
        self._min = min_interval_minutes
        self._max = max_interval_minutes
        self._on_decision = on_decision
        self._clock = clock

        self._last_checkpoint_time: float = self._clock()
        self._last_checkpoint_step: int = -1
        self._checkpoint_count: int = 0

        # Cumulative wasted-compute accounting, in minutes. Two
        # components are tracked separately and summed on read:
        #   - checkpoint overhead actually paid (C_block + C_io per
        #     checkpoint taken, recorded in record_checkpoint())
        #   - progress lost to failures/restarts (recorded via
        #     record_failure(progress_lost_minutes=...))
        # This was previously a single dead field that was never
        # updated.
        self._cumulative_checkpoint_cost_minutes: float = 0.0
        self._cumulative_progress_lost_minutes: float = 0.0

        self._lock = threading.RLock()

        logger.info(
            "AdaptiveCheckpointScheduler: interval bounds [%.0f, %.0f] minutes",
            min_interval_minutes,
            max_interval_minutes,
        )

    # Core scheduling logic

    def optimal_interval_minutes(self) -> float:
        """
        Compute I*(t) = sqrt(2·C / λ(t)), clamped to [min, max].

        λ(t) is in failures/minute; C is total cost in minutes.
        """
        lambda_per_hour = self._estimator.posterior_mean_lambda()
        lambda_per_minute = lambda_per_hour / 60.0
        C_minutes = self._cost_model.total_cost_minutes()

        if lambda_per_minute <= 0:
            return self._max

        I_star = math.sqrt(2.0 * C_minutes / lambda_per_minute)
        clamped = max(self._min, min(self._max, I_star))
        return clamped

    def should_checkpoint(self, step: int) -> ScheduleDecision:
        """
        Evaluate whether a checkpoint should be triggered at `step`.

        Returns a ScheduleDecision. Does NOT mutate internal state —
        call `record_checkpoint()` if you act on the decision.
        """
        with self._lock:
            now = self._clock()
            elapsed_minutes = (now - self._last_checkpoint_time) / 60.0
            I_star = self.optimal_interval_minutes()
            lambda_est = self._estimator.posterior_mean_lambda()
            C_total = self._cost_model.total_cost_minutes()

            # First checkpoint: take it if we've waited at least min_interval
            if self._last_checkpoint_step == -1:
                checkpoint = elapsed_minutes >= self._min
                reason = "initial checkpoint" if checkpoint else "waiting for min_interval"
            else:
                checkpoint = elapsed_minutes >= I_star
                reason = (
                    f"elapsed {elapsed_minutes:.1f}m >= I*={I_star:.1f}m"
                    if checkpoint
                    else f"elapsed {elapsed_minutes:.1f}m < I*={I_star:.1f}m"
                )

            decision = ScheduleDecision(
                step=step,
                should_checkpoint=checkpoint,
                optimal_interval_minutes=I_star,
                lambda_estimate=lambda_est,
                c_total_minutes=C_total,
                time_since_last_checkpoint_minutes=elapsed_minutes,
                reason=reason,
            )

        if self._on_decision:
            try:
                self._on_decision(decision)
            except Exception:
                logger.exception("on_decision callback raised an exception")

        if decision.should_checkpoint:
            logger.info(
                "step=%d → CHECKPOINT  I*=%.1fmin λ=%.4f/hr C=%.1fmin  [%s]",
                step,
                I_star,
                lambda_est,
                C_total,
                reason,
            )
        else:
            logger.debug(
                "step=%d → skip  I*=%.1fmin elapsed=%.1fmin  [%s]",
                step,
                I_star,
                elapsed_minutes,
                reason,
            )

        return decision

    def record_checkpoint(self, step: int) -> None:
        """
        Record that a checkpoint was taken at `step`.
        Must be called after the checkpoint write completes (or begins for async).

        Also accumulates the checkpoint's measured cost (C_block + C_io)
        into the running wasted-compute total, see total_wasted_compute_minutes().

        Note on C_io timing: the I/O congestion cost for the *current* checkpoint
        is measured asynchronously (in a background thread that wakes after
        io_steps complete). At the moment this method is called, that measurement
        is still in flight. The value added here therefore reflects the rolling
        average C_io from *previous* checkpoints. In steady state this is a good
        approximation; for the first few checkpoints it falls back to the built-in
        default constant (_DEFAULT_C_IO_SECONDS) until real samples accumulate.
        """
        with self._lock:
            self._cumulative_checkpoint_cost_minutes += self._cost_model.total_cost_minutes()
            self._last_checkpoint_time = self._clock()
            self._last_checkpoint_step = step
            self._checkpoint_count += 1

    def record_failure(
        self,
        observation_hours: float = 1.0,
        progress_lost_minutes: float = 0.0,
    ) -> None:
        """
        Record one failure event and update the Bayesian posterior.

        Args:
            observation_hours:     Window over which the failure was observed
                                    (passed through to the estimator).
            progress_lost_minutes: Training time lost to this failure (i.e. time
                                    since the last successful checkpoint that had
                                    to be replayed). Accumulated into
                                    total_wasted_compute_minutes(). Defaults to
                                    0.0 for backward compatibility with callers
                                    that only want the posterior update.
        """
        self._estimator.observe(failures=1, observation_hours=observation_hours)
        if progress_lost_minutes > 0:
            with self._lock:
                self._cumulative_progress_lost_minutes += progress_lost_minutes

    def record_survival(self, observation_hours: float) -> None:
        """Record a survival observation (zero failures over a window)."""
        self._estimator.observe(failures=0, observation_hours=observation_hours)

    # Expected / cumulative waste computation (for monitoring)

    def expected_waste_per_hour(self) -> float:
        """
        E[waste(I)] = C/I + λ·(I/2)    (restart overhead R excluded here)

        Units: minutes of wasted compute per hour of training.
        """
        I = self.optimal_interval_minutes()
        C = self._cost_model.total_cost_minutes()
        lam_per_min = self._estimator.posterior_mean_lambda() / 60.0
        if I <= 0:
            return 0.0
        return (C / I + lam_per_min * I / 2.0) * 60.0  # scale to per-hour

    def total_wasted_compute_minutes(self) -> float:
        """
        Cumulative wasted compute actually incurred so far, in minutes:
        sum of checkpoint overhead paid (from record_checkpoint) plus
        progress lost to failures (from record_failure).
        """
        with self._lock:
            return self._cumulative_checkpoint_cost_minutes + self._cumulative_progress_lost_minutes

    # Metrics

    def metrics(self) -> Dict[str, float]:
        with self._lock:
            return {
                "optimal_interval_minutes": self.optimal_interval_minutes(),
                "checkpoint_count": float(self._checkpoint_count),
                "minutes_since_last_checkpoint": (
                    (self._clock() - self._last_checkpoint_time) / 60.0
                ),
                "expected_waste_per_hour_minutes": self.expected_waste_per_hour(),
                "total_wasted_compute_minutes": self.total_wasted_compute_minutes(),
                "competitive_ratio_epsilon": self._estimator.regret_epsilon(),
            }
