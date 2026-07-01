"""
Abstract base class and data structures for telemetry sources.

Each telemetry backend (nvidia-smi, DCGM, AWS CloudWatch, etc.) implements
TelemetrySource and produces TelemetrySample objects consumed by the
BayesianFailureEstimator via the TelemetryAggregator.

Note on the cloud-maintenance feature bump below (scheduled_maintenance_imminent
/ live_migration_imminent): the raw additive bump applied here can stack if both
flags fire on the same sample. The resulting per-observation posterior shift is
bounded downstream in TelemetryCovariateMapper.compute_adjustments() via
max_delta_alpha / max_delta_beta, so a misconfigured or noisy cloud signal
cannot single-handedly collapse the scheduler into minimum-interval
checkpointing. See bayesian_estimator.py.
"""

from __future__ import annotations

import abc
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class TelemetrySample:
    """
    Normalised telemetry snapshot from any backend.

    All fields are Optional; backends fill in only what they can observe.
    The aggregator handles missing fields gracefully.
    """

    timestamp: float = field(default_factory=time.time)

    # GPU health (per-device averages across all GPUs on the node)
    gpu_ecc_correctable_errors_total: Optional[int] = None
    gpu_ecc_uncorrectable_errors_total: Optional[int] = None
    gpu_temperature_max_c: Optional[float] = None
    gpu_temperature_mean_c: Optional[float] = None
    gpu_utilization_max_pct: Optional[float] = None
    gpu_memory_used_max_pct: Optional[float] = None
    nvlink_error_count: Optional[int] = None

    # Cloud maintenance signals
    scheduled_maintenance_imminent: bool = False
    live_migration_imminent: bool = False

    # Node-level
    cpu_utilization_pct: Optional[float] = None
    system_load_1m: Optional[float] = None

    # Raw pass-through for custom backends
    extra: Dict[str, float] = field(default_factory=dict)

    def to_feature_dict(
        self,
        prev_sample: Optional["TelemetrySample"] = None,
        delta_hours: float = 1.0,
    ) -> Dict[str, float]:
        """
        Convert to the feature dict expected by TelemetryCovariateMapper.

        Args:
            prev_sample:  Previous sample for rate-of-change features.
            delta_hours:  Time window between this and prev_sample (hours).
        """
        features: Dict[str, float] = {}

        # ECC correctable error rate (errors / hour)
        if self.gpu_ecc_correctable_errors_total is not None:
            prev_ecc = (
                prev_sample.gpu_ecc_correctable_errors_total
                if prev_sample and prev_sample.gpu_ecc_correctable_errors_total is not None
                else 0
            )
            delta = max(0, self.gpu_ecc_correctable_errors_total - prev_ecc)
            features["ecc_correctable_rate"] = delta / max(delta_hours, 1e-6)

        # Uncorrectable ECC errors — immediate danger signal
        if self.gpu_ecc_uncorrectable_errors_total is not None:
            prev_ue = (
                prev_sample.gpu_ecc_uncorrectable_errors_total
                if prev_sample and prev_sample.gpu_ecc_uncorrectable_errors_total is not None
                else 0
            )
            features["ecc_uncorrectable_count"] = max(
                0, self.gpu_ecc_uncorrectable_errors_total - prev_ue
            )

        # Temperature overshoot above 85°C
        if self.gpu_temperature_max_c is not None:
            features["temperature_over_threshold"] = max(0.0, self.gpu_temperature_max_c - 85.0)

        # NVLink errors
        if self.nvlink_error_count is not None:
            prev_nvl = (
                prev_sample.nvlink_error_count
                if prev_sample and prev_sample.nvlink_error_count is not None
                else 0
            )
            features["nvlink_error_rate"] = max(0, self.nvlink_error_count - prev_nvl) / max(
                delta_hours, 1e-6
            )

        # Near-max GPU utilization (% above 95)
        if self.gpu_utilization_max_pct is not None:
            features["gpu_utilization_near_max"] = max(0.0, self.gpu_utilization_max_pct - 95.0)

        # Maintenance signals → high synthetic failure rate. Both flags may
        # fire simultaneously (e.g. scheduled maintenance during a live
        # migration window); the combined bump is intentionally left
        # additive here because the downstream TelemetryCovariateMapper
        # clamps the resulting Δα/Δβ to a configurable ceiling, so this
        # cannot produce an unbounded single-step posterior shift.
        if self.scheduled_maintenance_imminent:
            features["ecc_uncorrectable_count"] = features.get("ecc_uncorrectable_count", 0) + 10.0
        if self.live_migration_imminent:
            features["ecc_uncorrectable_count"] = features.get("ecc_uncorrectable_count", 0) + 5.0

        # Pass-through extras
        features.update(self.extra)

        return features


class TelemetrySource(abc.ABC):
    """Abstract base for all telemetry backends."""

    @abc.abstractmethod
    def sample(self) -> TelemetrySample:
        """Collect and return a fresh telemetry snapshot. Must be non-blocking."""
        ...

    def close(self) -> None:
        """Release any held resources (sockets, file handles). Default: no-op."""
        pass

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Human-readable backend name for logging."""
        ...


class NullTelemetrySource(TelemetrySource):
    """
    Fallback when no telemetry is available.
    Returns an empty sample; the Bayesian estimator falls back to the prior.
    """

    @property
    def name(self) -> str:
        return "null"

    def sample(self) -> TelemetrySample:
        return TelemetrySample()


class PollingTelemetryThread:
    """
    Background thread that polls a TelemetrySource at a fixed interval
    and pushes samples to a callback.
    """

    def __init__(
        self,
        source: TelemetrySource,
        callback,  # Callable[[TelemetrySample], None]
        poll_interval_seconds: float = 30.0,
    ) -> None:
        self._source = source
        self._callback = callback
        self._interval = poll_interval_seconds
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name=f"telemetry-{source.name}"
        )

    def start(self) -> None:
        self._thread.start()
        logger.info(
            "Telemetry polling started: source=%s interval=%.0fs", self._source.name, self._interval
        )

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5.0)
        self._source.close()

    def _run(self) -> None:
        while not self._stop_event.wait(self._interval):
            try:
                sample = self._source.sample()
                self._callback(sample)
            except Exception:
                logger.exception("Telemetry poll failed (source=%s)", self._source.name)
