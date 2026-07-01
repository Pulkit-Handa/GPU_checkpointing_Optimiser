"""
NVIDIA DCGM telemetry backend (enterprise).

Requires:
    pip install "checkpoint-optimizer[dcgm]"
    The DCGM daemon (nv-hostengine) must be running and reachable at `dcgm_host`.

Provides richer, lower-overhead telemetry than nvidia-smi polling.
Falls back gracefully if pydcgm is not installed.
"""

from __future__ import annotations

import logging
from typing import Optional

from .base import TelemetrySample, TelemetrySource

logger = logging.getLogger(__name__)


class DCGMTelemetry(TelemetrySource):
    """
    Collects GPU telemetry via the NVIDIA DCGM Python bindings (pydcgm).

    Falls back to NvidiaSmiTelemetry automatically if DCGM is unavailable.
    """

    def __init__(
        self,
        group_id: Optional[int] = None,
        dcgm_host: str = "127.0.0.1",
    ) -> None:
        """
        Args:
            group_id:  Optional DCGM group id (reserved for future use).
            dcgm_host: Address of the DCGM daemon (nv-hostengine). Defaults to
                       localhost -- pass the management host's address on
                       multi-node clusters where DCGM runs elsewhere.
        """
        self._dcgm_host = dcgm_host
        try:
            import dcgm_fields  # type: ignore
            import dcgm_structs  # type: ignore
            import pydcgm  # type: ignore

            self._dcgm = pydcgm
            self._structs = dcgm_structs
            self._fields = dcgm_fields
            self._handle = pydcgm.DcgmHandle(ipAddress=dcgm_host)
            self._group = pydcgm.DcgmGroup(
                self._handle,
                groupName="ckopt",
                groupType=dcgm_structs.DCGM_GROUP_DEFAULT,
            )
            self._field_group = pydcgm.DcgmFieldGroup(
                self._handle,
                "ckopt_fields",
                [
                    dcgm_fields.DCGM_FI_DEV_ECC_SBE_VOL_TOTAL,
                    dcgm_fields.DCGM_FI_DEV_ECC_DBE_VOL_TOTAL,
                    dcgm_fields.DCGM_FI_DEV_GPU_TEMP,
                    dcgm_fields.DCGM_FI_DEV_GPU_UTIL,
                    dcgm_fields.DCGM_FI_DEV_MEM_COPY_UTIL,
                    dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_TOTAL,
                ],
            )
            self._watcher = pydcgm.DcgmFieldGroupWatcher(
                self._handle,
                self._group,
                self._field_group,
                dcgm_structs.DCGM_OPERATION_MODE_AUTO,
                maxKeepAge=30.0,
                maxKeepSamples=10,
                updateFreq=10_000_000,  # 10 seconds in microseconds
                maxSamplesPerGpu=5,
            )
            self._available = True
            logger.info("DCGM telemetry backend initialised (host=%s)", dcgm_host)
        except ImportError:
            logger.warning(
                "pydcgm not installed. Falling back to nvidia-smi. "
                "Install with: pip install 'checkpoint-optimizer[dcgm]'"
            )
            self._available = False
            from .nvidia_smi import NvidiaSmiTelemetry

            self._fallback = NvidiaSmiTelemetry()
        except Exception:
            logger.exception("DCGM init failed (host=%s); falling back to nvidia-smi", dcgm_host)
            self._available = False
            from .nvidia_smi import NvidiaSmiTelemetry

            self._fallback = NvidiaSmiTelemetry()

    @property
    def name(self) -> str:
        return "dcgm" if self._available else "dcgm→nvidia-smi"

    def sample(self) -> TelemetrySample:
        if not self._available:
            return self._fallback.sample()
        try:
            return self._collect_dcgm()
        except Exception:
            logger.exception("DCGM sample failed; using fallback")
            return self._fallback.sample() if hasattr(self, "_fallback") else TelemetrySample()

    def _collect_dcgm(self) -> TelemetrySample:
        fields = self._watcher.GetAllGpuValuesAsFieldNameDict()
        fi = self._fields

        def _agg(field_id, agg="sum"):
            vals = [
                gpu_data[field_id].value
                for gpu_data in fields.values()
                if field_id in gpu_data
                and gpu_data[field_id].value is not None
                and gpu_data[field_id].value != self._structs.DCGM_INT64_BLANK
            ]
            if not vals:
                return None
            return sum(vals) if agg == "sum" else max(vals)

        return TelemetrySample(
            gpu_ecc_correctable_errors_total=_agg(fi.DCGM_FI_DEV_ECC_SBE_VOL_TOTAL),
            gpu_ecc_uncorrectable_errors_total=_agg(fi.DCGM_FI_DEV_ECC_DBE_VOL_TOTAL),
            gpu_temperature_max_c=_agg(fi.DCGM_FI_DEV_GPU_TEMP, "max"),
            gpu_utilization_max_pct=_agg(fi.DCGM_FI_DEV_GPU_UTIL, "max"),
            nvlink_error_count=_agg(fi.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_TOTAL),
        )

    def close(self) -> None:
        if self._available:
            try:
                self._handle.Shutdown()
            except Exception:
                pass
