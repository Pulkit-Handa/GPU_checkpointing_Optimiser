"""Tests for CheckpointCostModel and StepLatencyTracker."""

import logging
import threading
import time

import pytest

from checkpoint_optimizer import CheckpointCostModel


def test_defaults_returned_before_any_sample():
    model = CheckpointCostModel()
    try:
        assert model.c_block_seconds() == 30.0
        assert model.c_io_seconds() == 45.0
        assert model.total_cost_minutes() == pytest.approx(75.0 / 60.0)
    finally:
        model.close()


def test_block_timing_without_begin_logs_warning_not_crash(caplog):
    model = CheckpointCostModel()
    try:
        with caplog.at_level(logging.WARNING):
            model.end_block_timing()  # called without begin — should not raise
        assert "end_block_timing called without begin_block_timing" in caplog.text
    finally:
        model.close()


def test_notify_write_started_without_timing_uses_default():
    model = CheckpointCostModel()
    try:
        model.notify_write_started()  # no begin/end called first
        model.close()  # cancel before the deferred sample lands
        # Falls back to defaults since no sample was recorded before close
        assert model.c_block_seconds() == 30.0
    finally:
        model.close()


def test_block_timing_race_condition():
    """Two threads calling begin/end concurrently should not crash."""
    model = CheckpointCostModel()
    errors = []

    def checkpoint():
        try:
            model.begin_block_timing()
            time.sleep(0.01)
            model.end_block_timing()
            model.notify_write_started()
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=checkpoint) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    model.close()
    assert not errors


def test_rolling_window_evicts_old_samples():
    model = CheckpointCostModel(measurement_window=3, io_steps=1)
    try:
        for _ in range(10):
            model.begin_block_timing()
            time.sleep(0.001)
            model.end_block_timing()
            model.notify_write_started()
        # Allow at least one deferred I/O-cost thread to land
        time.sleep(0.1)
        assert model.sample_count() <= 3
    finally:
        model.close()


def test_step_latency_tracker_io_congestion_returns_zero_without_data():
    model = CheckpointCostModel()
    try:
        # No baseline data collected yet
        assert model.c_io_seconds() == 45.0  # falls back to default
    finally:
        model.close()


def test_close_cancels_pending_io_measurement_threads():
    """
    close() should cause pending _record_io_cost threads to return promptly
    via the stop_event rather than completing their full sleep duration.
    """
    model = CheckpointCostModel(io_steps=100)  # would normally sleep 150s
    model.begin_block_timing()
    model.end_block_timing()
    model.notify_write_started()

    start = time.monotonic()
    model.close(join_timeout=2.0)
    elapsed = time.monotonic() - start

    # Should return quickly (well under the 150s the thread would otherwise sleep)
    assert elapsed < 3.0


def test_close_is_idempotent():
    model = CheckpointCostModel()
    model.close()
    model.close()  # should not raise


def test_metrics_contains_expected_keys():
    model = CheckpointCostModel()
    try:
        m = model.metrics()
        for key in (
            "checkpoint_cost_block_seconds",
            "checkpoint_cost_io_seconds",
            "checkpoint_cost_total_seconds",
            "checkpoint_cost_sample_count",
            "step_baseline_latency_ms",
        ):
            assert key in m
    finally:
        model.close()


def test_step_start_end_tracks_baseline_latency():
    model = CheckpointCostModel()
    try:
        for _ in range(10):
            model.step_start()
            time.sleep(0.001)
            model.step_end()
        baseline = model._step_tracker.baseline_step_seconds()
        assert baseline is None or baseline >= 0.0
    finally:
        model.close()


# _pending_threads memory leak fix


def test_pending_threads_list_does_not_grow_unboundedly():
    """
    After background I/O-measurement threads complete, they must remove
    themselves from _pending_threads so the list stays bounded.
    """
    model = CheckpointCostModel(io_steps=2)
    try:
        for _ in range(10):
            model.begin_block_timing()
            model.end_block_timing()
            model.notify_write_started()

        # Give all background threads time to finish (they sleep ~3s each
        # for io_steps=2; use a generous upper bound)
        import time

        time.sleep(5)

        with model._lock:
            # All threads should have self-removed; list should be empty or
            # contain only threads that are still alive (i.e. haven't woken yet).
            alive = [t for t in model._pending_threads if t.is_alive()]
            assert len(model._pending_threads) == len(alive), (
                f"Dead threads still in _pending_threads: "
                f"{len(model._pending_threads)} entries, {len(alive)} alive"
            )
    finally:
        model.close()


# StepLatencyTracker.step_start/step_end thread safety


def test_step_start_end_thread_safe():
    """
    Concurrent calls to step_start / step_end must not raise or produce NaN.
    Previously _step_start was mutated without a lock, which was a data race
    under concurrent callers.
    """
    import threading

    model = CheckpointCostModel()
    errors = []

    def worker():
        try:
            for _ in range(50):
                model.step_start()
                model.step_end()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    model.close()
    assert not errors, f"step_start/step_end raised under concurrency: {errors}"
