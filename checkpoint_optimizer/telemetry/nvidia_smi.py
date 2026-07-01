"""
NVIDIA nvidia-smi telemetry backend.

Polls GPU ECC errors, temperature, utilization, NVLink error counters.
Works on any Linux host with nvidia-smi in PATH; no special drivers required.

For enterprise clusters, prefer DCGMTelemetry (lower overhead, richer signals).
"""

from __future__ import annotations

import csv
import io
import logging
import shutil
import subprocess
from typing import Optional

from .base import TelemetrySample, TelemetrySource

logger = logging.getLogger(__name__)

_QUERY_FIELDS = [
    "gpu_uuid",
    "ecc.errors.corrected.volatile.total",
    "ecc.errors.uncorrected.volatile.total",
    "temperature.gpu",
    "utilization.gpu",
    "memory.used",
    "memory.total",
]

_NVLINK_QUERY = "nvlink.replay_error_count.total"


class NvidiaSmiTelemetry(TelemetrySource):
    """
    Collects GPU telemetry via nvidia-smi CSV output.

    Aggregates across all visible GPUs on the local node.
    """

    def __init__(self, gpu_indices: Optional[list] = None) -> None:
        """
        Args:
            gpu_indices: List of GPU indices to monitor. None = all GPUs.
                         Must be non-negative integers; validated eagerly
                         so a malformed value (e.g. a string containing
                         shell metacharacters) fails fast at construction
                         time with a clear error rather than silently
                         producing an empty telemetry sample at runtime.
        """
        if shutil.which("nvidia-smi") is None:
            raise RuntimeError(
                "nvidia-smi not found in PATH. "
                "Install NVIDIA drivers or use NullTelemetrySource."
            )
        if gpu_indices is not None:
            if not all(
                isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in gpu_indices
            ):
                raise ValueError(
                    "gpu_indices must be a list of non-negative integers, " f"got {gpu_indices!r}"
                )
        self._gpu_indices = gpu_indices
        self._has_nvlink = self._probe_nvlink()

    @property
    def name(self) -> str:
        return "nvidia-smi"

    def sample(self) -> TelemetrySample:
        try:
            return self._collect()
        except Exception:
            logger.exception("nvidia-smi sample failed")
            return TelemetrySample()

    def _collect(self) -> TelemetrySample:
        rows = self._run_query(_QUERY_FIELDS)
        if not rows:
            return TelemetrySample()

        ecc_corr_total = 0
        ecc_uncorr_total = 0
        temps: list = []
        utils: list = []
        mem_pcts: list = []

        for row in rows:
            ecc_corr_total += self._int(row.get("ecc.errors.corrected.volatile.total"))
            ecc_uncorr_total += self._int(row.get("ecc.errors.uncorrected.volatile.total"))
            t = self._float(row.get("temperature.gpu"))
            if t is not None:
                temps.append(t)
            u = self._float(row.get("utilization.gpu"))
            if u is not None:
                utils.append(u)
            mem_used = self._float(row.get("memory.used"))
            mem_total = self._float(row.get("memory.total"))
            if mem_used is not None and mem_total and mem_total > 0:
                mem_pcts.append(100.0 * mem_used / mem_total)

        nvlink_errors: Optional[int] = None
        if self._has_nvlink:
            nvl_rows = self._run_nvlink_query()
            if nvl_rows is not None:
                nvlink_errors = sum(nvl_rows)

        return TelemetrySample(
            gpu_ecc_correctable_errors_total=ecc_corr_total,
            gpu_ecc_uncorrectable_errors_total=ecc_uncorr_total,
            gpu_temperature_max_c=max(temps) if temps else None,
            gpu_temperature_mean_c=sum(temps) / len(temps) if temps else None,
            gpu_utilization_max_pct=max(utils) if utils else None,
            gpu_memory_used_max_pct=max(mem_pcts) if mem_pcts else None,
            nvlink_error_count=nvlink_errors,
        )

    def _run_query(self, fields: list) -> list:
        cmd = [
            "nvidia-smi",
            "--query-gpu=" + ",".join(fields),
            "--format=csv,noheader,nounits",
        ]
        if self._gpu_indices:
            cmd += ["-i", ",".join(str(i) for i in self._gpu_indices)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            logger.warning("nvidia-smi query failed: %s", result.stderr.strip())
            return []
        reader = csv.DictReader(
            io.StringIO(result.stdout.strip()),
            fieldnames=[f.strip() for f in fields],
        )
        return [{k.strip(): v.strip() for k, v in row.items()} for row in reader]

    def _run_nvlink_query(self) -> Optional[list]:
        cmd = [
            "nvidia-smi",
            "nvlink",
            "--query-nvlink=" + _NVLINK_QUERY,
            "--format=csv,noheader,nounits",
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if result.returncode != 0:
                return None
            values = []
            for line in result.stdout.strip().splitlines():
                v = self._int(line.strip())
                if v is not None:
                    values.append(v)
            return values
        except Exception:
            return None

    def _probe_nvlink(self) -> bool:
        try:
            result = subprocess.run(
                ["nvidia-smi", "nvlink", "--status"], capture_output=True, text=True, timeout=5
            )
            return result.returncode == 0
        except Exception:
            return False

    @staticmethod
    def _int(value: Optional[str]) -> int:
        try:
            v = str(value or "").replace(",", "").strip()
            return int(float(v))
        except (ValueError, TypeError):
            return 0

    @staticmethod
    def _float(value: Optional[str]) -> Optional[float]:
        try:
            v = str(value or "").replace(",", "").strip()
            return float(v)
        except (ValueError, TypeError):
            return None
