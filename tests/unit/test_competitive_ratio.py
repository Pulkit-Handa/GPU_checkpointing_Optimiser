"""Tests for CompetitiveRatioTracker."""

import pytest

from checkpoint_optimizer import CompetitiveRatioTracker


def test_invalid_maxlen_raises():
    with pytest.raises(ValueError):
        CompetitiveRatioTracker(maxlen=0)
    with pytest.raises(ValueError):
        CompetitiveRatioTracker(maxlen=-1)


def test_cumulative_waste_minutes_empty():
    t = CompetitiveRatioTracker()
    assert t.cumulative_waste_minutes() == pytest.approx(0.0)


def test_record_checkpoint_cost_accumulates():
    t = CompetitiveRatioTracker()
    t.record_checkpoint_cost(step=0, c_block_minutes=1.0, c_io_minutes=2.0)
    t.record_checkpoint_cost(step=1, c_block_minutes=0.5, c_io_minutes=0.5)
    assert t.cumulative_waste_minutes() == pytest.approx(4.0)


def test_record_failure_loss_accumulates():
    t = CompetitiveRatioTracker()
    t.record_failure_loss(step=0, progress_lost_minutes=10.0)
    assert t.cumulative_waste_minutes() == pytest.approx(10.0)


def test_epsilon_bound_at_zero_observations():
    t = CompetitiveRatioTracker()
    assert t.epsilon_bound() == 1.0


def test_epsilon_bound_decreases_with_observations():
    t = CompetitiveRatioTracker()
    for _ in range(1000):
        t.record_observation()
    assert t.epsilon_bound() < 1.0


# regression test for the unbounded-list memory growth we used to have


def test_records_deque_respects_maxlen():
    """
    Inserting more records than maxlen should not grow memory unboundedly —
    older records should be evicted (deque semantics), unlike the old
    unbounded list implementation.
    """
    t = CompetitiveRatioTracker(maxlen=100)
    for i in range(1000):
        t.record_checkpoint_cost(step=i, c_block_minutes=1.0, c_io_minutes=0.0)
    m = t.metrics()
    assert m["total_waste_records"] <= 100


def test_cumulative_waste_reflects_only_retained_window():
    """
    With a small maxlen, cumulative_waste_minutes() reflects only the most
    recent records — this is an explicit, documented tradeoff of bounding
    memory (vs. the old unbounded-but-leaky behavior).
    """
    t = CompetitiveRatioTracker(maxlen=10)
    for i in range(100):
        t.record_checkpoint_cost(step=i, c_block_minutes=1.0, c_io_minutes=0.0)
    # Only the last 10 records (each contributing 1.0 minute) are retained
    assert t.cumulative_waste_minutes() == pytest.approx(10.0)


def test_default_maxlen_handles_large_realistic_run():
    """Default maxlen=10,000 should comfortably handle a long training run
    without raising or silently dropping data prematurely."""
    t = CompetitiveRatioTracker()
    for i in range(10_000):
        t.record_checkpoint_cost(step=i, c_block_minutes=0.1, c_io_minutes=0.05)
    assert t.cumulative_waste_minutes() == pytest.approx(10_000 * 0.15, rel=1e-6)


def test_metrics_keys():
    t = CompetitiveRatioTracker()
    t.record_checkpoint_cost(step=0, c_block_minutes=1.0, c_io_minutes=1.0)
    t.record_observation()
    m = t.metrics()
    for key in (
        "cumulative_wasted_compute_hours",
        "competitive_ratio_epsilon_bound",
        "total_waste_records",
    ):
        assert key in m
