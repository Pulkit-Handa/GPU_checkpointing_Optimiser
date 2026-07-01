"""Tests for AdaptiveCheckpointScheduler."""

import time

import pytest

from checkpoint_optimizer import (
    AdaptiveCheckpointScheduler,
    BayesianFailureEstimator,
    CheckpointCostModel,
)


def make_scheduler(**kw):
    est = BayesianFailureEstimator()
    cost = CheckpointCostModel()
    sched = AdaptiveCheckpointScheduler(est, cost, **kw)
    return sched, est, cost


def test_invalid_bounds_raise():
    with pytest.raises(ValueError):
        make_scheduler(min_interval_minutes=0.0)
    with pytest.raises(ValueError):
        make_scheduler(min_interval_minutes=60.0, max_interval_minutes=30.0)


def test_initial_checkpoint_fires_after_min_interval():
    s, _, cost = make_scheduler(min_interval_minutes=0.001)
    time.sleep(0.1)
    d = s.should_checkpoint(step=0)
    assert d.should_checkpoint
    cost.close()


def test_no_checkpoint_before_min_interval():
    s, _, cost = make_scheduler(min_interval_minutes=999.0, max_interval_minutes=2000.0)
    d = s.should_checkpoint(step=0)
    assert not d.should_checkpoint
    cost.close()


def test_optimal_interval_clamped_to_max_when_lambda_is_tiny():
    """Near-zero failure rate → I* = infinity → clamped to max."""
    est = BayesianFailureEstimator(prior_alpha=1.0, prior_beta=1_000_000.0)
    cost = CheckpointCostModel()
    s = AdaptiveCheckpointScheduler(est, cost, max_interval_minutes=90.0)
    assert s.optimal_interval_minutes() == pytest.approx(90.0)
    cost.close()


def test_optimal_interval_clamped_to_min_when_lambda_is_huge():
    """Very high failure rate → I* near zero → clamped to min."""
    est = BayesianFailureEstimator(prior_alpha=1_000.0, prior_beta=1.0)
    cost = CheckpointCostModel()
    s = AdaptiveCheckpointScheduler(est, cost, min_interval_minutes=5.0)
    assert s.optimal_interval_minutes() == pytest.approx(5.0)
    cost.close()


def test_record_checkpoint_resets_elapsed_time():
    s, _, cost = make_scheduler(min_interval_minutes=0.001)
    time.sleep(0.05)
    s.record_checkpoint(step=0)
    time.sleep(0.001)
    d = s.should_checkpoint(step=1)
    assert not d.should_checkpoint or d.time_since_last_checkpoint_minutes < 0.1
    cost.close()


def test_on_decision_callback_invoked():
    calls = []
    s, _, cost = make_scheduler(min_interval_minutes=0.001, on_decision=calls.append)
    time.sleep(0.1)
    s.should_checkpoint(step=0)
    assert len(calls) == 1
    cost.close()


def test_on_decision_callback_exception_does_not_crash_scheduler():
    def bad_callback(d):
        raise RuntimeError("boom")

    s, _, cost = make_scheduler(min_interval_minutes=0.001, on_decision=bad_callback)
    time.sleep(0.1)
    d = s.should_checkpoint(step=0)  # should not propagate the exception
    assert d is not None
    cost.close()


def test_expected_waste_per_hour_is_non_negative():
    s, _, cost = make_scheduler()
    assert s.expected_waste_per_hour() >= 0.0
    cost.close()


# total_wasted_compute_minutes


def test_total_wasted_compute_starts_at_zero():
    s, _, cost = make_scheduler()
    assert s.total_wasted_compute_minutes() == pytest.approx(0.0)
    cost.close()


def test_record_checkpoint_accumulates_checkpoint_cost():
    s, _, cost = make_scheduler(min_interval_minutes=0.001)
    time.sleep(0.05)
    c_before = s.total_wasted_compute_minutes()
    s.record_checkpoint(step=0)
    c_after = s.total_wasted_compute_minutes()
    assert c_after > c_before  # checkpoint overhead (default 75s) was added
    cost.close()


def test_record_failure_with_progress_lost_accumulates():
    s, _, cost = make_scheduler()
    assert s.total_wasted_compute_minutes() == pytest.approx(0.0)
    s.record_failure(observation_hours=1.0, progress_lost_minutes=12.5)
    assert s.total_wasted_compute_minutes() == pytest.approx(12.5)
    cost.close()


def test_record_failure_without_progress_lost_does_not_accumulate():
    s, _, cost = make_scheduler()
    s.record_failure(observation_hours=1.0)  # default progress_lost_minutes=0.0
    assert s.total_wasted_compute_minutes() == pytest.approx(0.0)
    cost.close()


def test_total_wasted_compute_sums_both_components():
    s, _, cost = make_scheduler(min_interval_minutes=0.001)
    time.sleep(0.05)
    s.record_checkpoint(step=0)
    checkpoint_cost = s.total_wasted_compute_minutes()
    s.record_failure(observation_hours=1.0, progress_lost_minutes=5.0)
    total = s.total_wasted_compute_minutes()
    assert total == pytest.approx(checkpoint_cost + 5.0)
    cost.close()


def test_metrics_includes_total_wasted_compute_minutes():
    s, _, cost = make_scheduler()
    m = s.metrics()
    assert "total_wasted_compute_minutes" in m
    cost.close()


def test_record_survival_does_not_affect_waste():
    s, _, cost = make_scheduler()
    s.record_survival(observation_hours=5.0)
    assert s.total_wasted_compute_minutes() == pytest.approx(0.0)
    cost.close()


# Injectable clock — lets the simulation tests fast-forward hours of
# training without real sleeps.


class FakeClock:
    """A manually-advanceable monotonic clock, in seconds."""

    def __init__(self, start: float = 0.0) -> None:
        self._t = start

    def __call__(self) -> float:
        return self._t

    def advance(self, seconds: float) -> None:
        self._t += seconds


def test_default_clock_is_time_monotonic():
    """Without an explicit clock, the scheduler should default to time.monotonic."""
    s, _, cost = make_scheduler()
    assert s._clock is time.monotonic
    cost.close()


def test_fake_clock_deterministic_no_checkpoint_before_min_interval():
    clock = FakeClock(start=0.0)
    s, _, cost = make_scheduler(min_interval_minutes=5.0, clock=clock)
    clock.advance(4 * 60.0)  # 4 simulated minutes — under the 5-minute floor
    d = s.should_checkpoint(step=0)
    assert not d.should_checkpoint
    cost.close()


def test_fake_clock_deterministic_checkpoint_after_min_interval():
    clock = FakeClock(start=0.0)
    s, _, cost = make_scheduler(min_interval_minutes=5.0, clock=clock)
    clock.advance(5 * 60.0)  # exactly 5 simulated minutes
    d = s.should_checkpoint(step=0)
    assert d.should_checkpoint
    assert d.time_since_last_checkpoint_minutes == pytest.approx(5.0)
    cost.close()


def test_fake_clock_record_checkpoint_resets_elapsed_exactly():
    clock = FakeClock(start=0.0)
    s, _, cost = make_scheduler(min_interval_minutes=5.0, clock=clock)
    clock.advance(10 * 60.0)
    s.record_checkpoint(step=0)
    clock.advance(1 * 60.0)  # only 1 minute since the (simulated) checkpoint
    d = s.should_checkpoint(step=1)
    assert not d.should_checkpoint
    assert d.time_since_last_checkpoint_minutes == pytest.approx(1.0)
    cost.close()


def test_fake_clock_compressed_multi_hour_run_in_microseconds():
    """
    The whole point of clock injection: simulate a long run without
    actually sleeping for that long. This would hang (or simply never
    checkpoint) with the real wall clock.
    """
    clock = FakeClock(start=0.0)
    s, _, cost = make_scheduler(min_interval_minutes=10.0, max_interval_minutes=60.0, clock=clock)
    checkpoints = 0
    for minute in range(1, 24 * 60):  # simulate a 24-hour run, 1 minute/step
        clock.advance(60.0)
        d = s.should_checkpoint(step=minute)
        if d.should_checkpoint:
            s.record_checkpoint(step=minute)
            checkpoints += 1
    # Over 24 simulated hours with interval bounds [10, 60] minutes, we
    # expect somewhere between 24 (all at max=60min) and 144 (all at
    # min=10min) checkpoints.
    assert 24 <= checkpoints <= 144
    cost.close()
