"""
Unit tests for checkpoint_optimizer.telemetry.

NvidiaSmiTelemetry and DCGMTelemetry tests that require actual hardware
are marked @pytest.mark.gpu and skipped by default. The tests below cover
construction-time validation (the fixed gpu_indices check) and the
TelemetrySample feature-extraction logic, none of which require a GPU.
"""

import shutil

import pytest

from checkpoint_optimizer.telemetry import (
    NullTelemetrySource,
    PollingTelemetryThread,
    TelemetrySample,
)
from checkpoint_optimizer.telemetry.nvidia_smi import NvidiaSmiTelemetry

# TelemetrySample.to_feature_dict


def test_empty_sample_produces_empty_features():
    sample = TelemetrySample()
    features = sample.to_feature_dict()
    assert features == {}


def test_ecc_correctable_rate_computed_from_delta():
    prev = TelemetrySample(gpu_ecc_correctable_errors_total=100)
    curr = TelemetrySample(gpu_ecc_correctable_errors_total=150)
    features = curr.to_feature_dict(prev_sample=prev, delta_hours=1.0)
    assert features["ecc_correctable_rate"] == pytest.approx(50.0)


def test_ecc_correctable_rate_never_negative():
    """A counter reset (curr < prev) should clamp to 0, not go negative."""
    prev = TelemetrySample(gpu_ecc_correctable_errors_total=500)
    curr = TelemetrySample(gpu_ecc_correctable_errors_total=10)  # counter reset
    features = curr.to_feature_dict(prev_sample=prev, delta_hours=1.0)
    assert features["ecc_correctable_rate"] == pytest.approx(0.0)


def test_temperature_under_threshold_produces_zero():
    sample = TelemetrySample(gpu_temperature_max_c=70.0)
    features = sample.to_feature_dict()
    assert features["temperature_over_threshold"] == pytest.approx(0.0)


def test_temperature_over_threshold_computed():
    sample = TelemetrySample(gpu_temperature_max_c=95.0)
    features = sample.to_feature_dict()
    assert features["temperature_over_threshold"] == pytest.approx(10.0)


def test_both_maintenance_flags_stack_additively():
    """
    Both cloud maintenance flags can fire on the same sample; the raw
    feature value stacks (15.0), but downstream TelemetryCovariateMapper
    is responsible for capping the resulting posterior shift — see
    test_bayesian_estimator.py::test_covariate_mapper_caps_delta_alpha.
    """
    sample = TelemetrySample(
        scheduled_maintenance_imminent=True,
        live_migration_imminent=True,
    )
    features = sample.to_feature_dict()
    assert features["ecc_uncorrectable_count"] == pytest.approx(15.0)


def test_extra_features_pass_through():
    sample = TelemetrySample(extra={"custom_signal": 42.0})
    features = sample.to_feature_dict()
    assert features["custom_signal"] == pytest.approx(42.0)


# NullTelemetrySource


def test_null_telemetry_source_returns_empty_sample():
    source = NullTelemetrySource()
    sample = source.sample()
    assert sample.gpu_ecc_correctable_errors_total is None
    assert source.name == "null"


# NvidiaSmiTelemetry gpu_indices validation (needs a real nvidia-smi binary)


@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="nvidia-smi not installed")
def test_nvidia_smi_rejects_non_integer_gpu_indices():
    with pytest.raises(ValueError):
        NvidiaSmiTelemetry(gpu_indices=["0; rm -rf /"])


@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="nvidia-smi not installed")
def test_nvidia_smi_rejects_negative_gpu_indices():
    with pytest.raises(ValueError):
        NvidiaSmiTelemetry(gpu_indices=[-1])


@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="nvidia-smi not installed")
def test_nvidia_smi_rejects_bool_as_index():
    """bool is a subclass of int in Python; should still be rejected explicitly."""
    with pytest.raises(ValueError):
        NvidiaSmiTelemetry(gpu_indices=[True])


def test_nvidia_smi_raises_without_binary(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError):
        NvidiaSmiTelemetry()


# PollingTelemetryThread


def test_polling_thread_start_stop_does_not_hang():
    calls = []
    source = NullTelemetrySource()
    thread = PollingTelemetryThread(source, calls.append, poll_interval_seconds=0.01)
    thread.start()
    import time

    time.sleep(0.05)
    thread.stop()
    assert len(calls) >= 1


def test_polling_thread_survives_callback_exception():
    def bad_callback(sample):
        raise RuntimeError("boom")

    source = NullTelemetrySource()
    thread = PollingTelemetryThread(source, bad_callback, poll_interval_seconds=0.01)
    thread.start()
    import time

    time.sleep(0.05)
    thread.stop()  # should not hang or raise
