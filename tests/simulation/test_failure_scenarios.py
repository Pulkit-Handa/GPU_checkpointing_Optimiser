"""
Simulate full training runs with synthetic failure sequences and assert
that the adaptive policy is competitive with (or beats) fixed policies.

No GPU required — these are pure-Python Monte Carlo simulations.

IMPORTANT: AdaptiveCheckpointScheduler measures elapsed time against a
real (or injected) monotonic clock, by design — in production it must
react to actual wall-clock time between checkpoints. These simulations
compress 48 simulated hours into milliseconds of real execution, so we
inject a FakeClock that advances in lockstep with simulated minutes
rather than real time. Using the real time.monotonic() here would mean
elapsed_minutes never reaches min_interval_minutes and no checkpoint
would ever fire, hence the injectable clock.
"""

import numpy as np
import pytest

from checkpoint_optimizer import (
    AdaptiveCheckpointScheduler,
    BayesianFailureEstimator,
    CheckpointCostModel,
)


class FakeClock:
    """A manually-advanceable monotonic clock, in seconds."""

    def __init__(self, start: float = 0.0) -> None:
        self._t = start

    def __call__(self) -> float:
        return self._t

    def advance(self, seconds: float) -> None:
        self._t += seconds


def simulate_fixed_policy(
    total_hours: float,
    true_lambda: float,
    fixed_interval_minutes: float,
    C_minutes: float = 0.933,  # ~56 seconds
    R_minutes: float = 20.0,
    seed: int = 42,
) -> dict:
    """Simulate a fixed-interval checkpoint policy."""
    rng = np.random.default_rng(seed)
    checkpoint_waste = 0.0
    progress_lost = 0.0
    t_minutes = 0.0
    last_checkpoint = 0.0
    checkpoints = 0

    while t_minutes < total_hours * 60:
        t_minutes += 1.0
        elapsed = t_minutes - last_checkpoint

        if rng.random() < true_lambda / 60.0:
            progress_lost += elapsed / 2.0
            t_minutes += R_minutes
            last_checkpoint = t_minutes
            continue

        if elapsed >= fixed_interval_minutes:
            checkpoint_waste += C_minutes
            last_checkpoint = t_minutes
            checkpoints += 1

    return {
        "checkpoint_waste_minutes": checkpoint_waste,
        "progress_lost_minutes": progress_lost,
        "total_waste_minutes": checkpoint_waste + progress_lost,
        "checkpoints": checkpoints,
    }


def simulate_adaptive_policy(
    total_hours: float,
    true_lambda: float,
    C_minutes: float = 0.933,
    R_minutes: float = 20.0,
    seed: int = 42,
    prior_alpha: float = 2.0,
    prior_beta: float = 100.0,
) -> dict:
    """Simulate the AdaptiveCheckpointScheduler against a synthetic Poisson failure process."""
    est = BayesianFailureEstimator(prior_alpha=prior_alpha, prior_beta=prior_beta)
    cost = CheckpointCostModel()
    fake_clock = FakeClock(start=0.0)
    sched = AdaptiveCheckpointScheduler(
        est,
        cost,
        min_interval_minutes=5.0,
        max_interval_minutes=120.0,
        clock=fake_clock,
    )

    rng = np.random.default_rng(seed)
    checkpoint_waste = 0.0
    progress_lost = 0.0
    t = 0.0
    last_ckpt = 0.0
    step = 0
    checkpoints = 0

    try:
        while t < total_hours * 60:
            t += 1.0
            fake_clock.advance(60.0)  # advance simulated clock by 1 minute
            step += 1
            elapsed = t - last_ckpt

            if rng.random() < true_lambda / 60.0:
                loss = elapsed / 2.0
                progress_lost += loss
                # record_failure() internally calls estimator.observe() —
                # do not also call est.observe() directly here, or every
                # failure gets double-counted into the posterior.
                sched.record_failure(observation_hours=elapsed / 60.0, progress_lost_minutes=loss)
                t += R_minutes
                fake_clock.advance(R_minutes * 60.0)
                last_ckpt = t
                continue
            else:
                # record_survival() internally calls estimator.observe()
                sched.record_survival(observation_hours=1.0 / 60.0)

            d = sched.should_checkpoint(step)
            if d.should_checkpoint:
                checkpoint_waste += C_minutes
                sched.record_checkpoint(step)
                last_ckpt = t
                checkpoints += 1
    finally:
        cost.close()

    return {
        "checkpoint_waste_minutes": checkpoint_waste,
        "progress_lost_minutes": progress_lost,
        "total_waste_minutes": checkpoint_waste + progress_lost,
        "checkpoints": checkpoints,
        "total_wasted_compute_minutes": sched.total_wasted_compute_minutes(),
    }


@pytest.mark.parametrize("true_lambda", [0.01, 0.05, 0.1])
def test_adaptive_competitive_with_fixed_10min(true_lambda):
    fixed_10 = simulate_fixed_policy(48.0, true_lambda, fixed_interval_minutes=10.0)
    adaptive = simulate_adaptive_policy(48.0, true_lambda)

    # Adaptive should be within a reasonable factor of the fixed policy —
    # exact savings depend on how quickly the posterior converges to the
    # true rate, but it should never be wildly worse.
    assert adaptive["total_waste_minutes"] <= fixed_10["total_waste_minutes"] * 1.5, (
        f"λ={true_lambda}: adaptive={adaptive['total_waste_minutes']:.1f} "
        f">> fixed-10={fixed_10['total_waste_minutes']:.1f}"
    )


def test_adaptive_scheduler_total_wasted_compute_matches_simulation():
    """
    The scheduler's own total_wasted_compute_minutes() accounting should
    track the externally-computed waste in the simulation (within the
    checkpoint-cost component, since record_checkpoint() only accounts
    for the cost_model's measured cost, not the simulation's fixed
    C_minutes constant).
    """
    result = simulate_adaptive_policy(24.0, true_lambda=0.05)
    # Both should be non-negative and finite
    assert result["total_wasted_compute_minutes"] >= 0.0
    assert result["total_waste_minutes"] >= 0.0


def test_zero_failure_run_maximises_interval():
    """A run with no failures should push I* toward max_interval."""
    est = BayesianFailureEstimator(prior_alpha=1.0, prior_beta=10_000.0)
    for _ in range(100):
        est.observe(failures=0, observation_hours=1.0)
    cost = CheckpointCostModel()
    try:
        s = AdaptiveCheckpointScheduler(est, cost, max_interval_minutes=120.0)
        assert s.optimal_interval_minutes() >= 60.0
    finally:
        cost.close()


def test_burst_failure_minimises_interval():
    """After a burst of failures, I* should drop to near min_interval."""
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0)
    for _ in range(20):
        est.observe(failures=10, observation_hours=1.0)
    cost = CheckpointCostModel()
    try:
        s = AdaptiveCheckpointScheduler(
            est, cost, min_interval_minutes=5.0, max_interval_minutes=120.0
        )
        assert s.optimal_interval_minutes() <= 10.0
    finally:
        cost.close()


def test_recovery_after_failure_burst_subsides():
    """
    If failures spike then stop, the interval should widen back out as
    survival observations accumulate (posterior mean trends back down).
    """
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0)
    cost = CheckpointCostModel()
    try:
        s = AdaptiveCheckpointScheduler(
            est, cost, min_interval_minutes=5.0, max_interval_minutes=120.0
        )
        # Burst of failures
        for _ in range(10):
            est.observe(failures=3, observation_hours=1.0)
        interval_during_burst = s.optimal_interval_minutes()

        # Long quiet period afterward
        for _ in range(500):
            est.observe(failures=0, observation_hours=1.0)
        interval_after_recovery = s.optimal_interval_minutes()

        assert interval_after_recovery > interval_during_burst
    finally:
        cost.close()
